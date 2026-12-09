"""Exact diffusion (Yuan et al. 2019, Alg. 1) for economic dispatch: the bus actor, its parameters
and the benchmark wiring (``setup``; algorithm interface: :mod:`.algorithms`).

Design: ``docs/design.md`` §2.5 (S8b, D-248–D-257). The generic algorithm is DRO's
``ExactDiffusionAlgorithm`` (adapt, correct, combine with Ā = (I + A)/2, Hastings weights). Here it
runs on the economic-dispatch dual (He, Wang & Wu 2020 §III-C form, D-481): every bus agent holds a price
vector λ (€/MWh per hour) and J_k(λ) = −min_P [C_k(P) − λP] − λD_k is its (negated) dual over the
horizon, so by Danskin

    ∇J_k(λ) = P_k(λ) − D_k

= the bus's price response (its units' cheapest answer to λ, clipped to their limits,
storage = P3 over the horizon, ``_Prices``): λ rises while demand exceeds supply. Set up like S8a's diffusion for comparison: Hastings
weights = S8a's, one μ, start 0, no stop rule. The schedule is the answer to the final λ.
"""

from __future__ import annotations

import numpy as np
from distributed_resource_optimization import (
    ExactDiffusionActor,
    ExactDiffusionAlgorithm,
    PeerCoordinator,
)
from distributed_resource_optimization.carrier.mango_carrier import (
    CoordinatorRole,
    DistributedOptimizationRole,
)
from mango_energy_environments import LOAD, STORAGE, Network

from ..outputs import IterationTrace, Outcome
from ..problem import storage
from ..problem.rules import predispatched
from ..world import hop_delay, leader, longest_hops
from .bus import read_bus, unit_cost

#: 2026-11-26 D-254: esb-tune grid, 32 μ = g / the largest bus sensitivity Σ 1/(2c₂) (MW per
#: €/MWh), g log-spaced 0.01…1.9 — μ·σ² < 2 by analogy with Yuan Part II Lemma 6 (a 2-agent
#: equal-Hessian example, no general bound; review 2026-11-26)
SWEEP_G = tuple(np.geomspace(0.01, 1.9, 32))
#: 2026-11-27 D-261 (level 2, Choi et al. 2019 §4): esb-tune's pilot tries 16 μ·σ² over four
#: decades and puts the grid under the largest stable one (the bound above is only an analogy)
PILOT_KEY = "mu"
PILOT_G = tuple(np.geomspace(0.01, 100, 16))
#: no stop rule to switch off (D-255) and no divergence abort (as diffusion, D-247)
SWEEP_RUN = {}
#: one variant (esb-tune: candidates[i].get(None))
VARIANT = None


def sweep_grid(
    network: Network,
    full: Network,
    topology: str,
    top: dict | None = None,
    pilot: bool = False,
) -> tuple[list[dict], str]:
    """esb-tune candidates (μ) and a note on their scale. *pilot*: the 16 pilot values (D-261);
    *top*: ``{None: the pilot's largest stable μ}``, the grid's 32 μ then keep ``SWEEP_G``'s
    shape under it."""
    # the largest bus sensitivity Σ 1/(2c₂) over the units that answer λ (D-280: own copy)
    per_bus: dict[str, float] = {}
    for c in network.components.values():
        if c.kind != LOAD and not predispatched(c.kind, c.cost[0]):
            per_bus[c.bus] = per_bus.get(c.bus, 0.0) + 1 / (2 * c.cost[1])
    sens = max(per_bus.values())

    def r(v: float) -> float:
        return float(f"{v:.4g}")

    if top is not None and None in top:  # D-266: no top → bound-scaled
        mus = [top[None] * g / SWEEP_G[-1] for g in SWEEP_G]
        note = f"μ grid ≤ the pilot's largest stable μ {top[None]:.4g} (bound 1/{sens:.4g})"
    else:
        mus = [g / sens for g in (PILOT_G if pilot else SWEEP_G)]
        note = f"μ grid × 1/{sens:.4g} MW per €/MWh"
    return [{"mu": r(mu)} for mu in mus], note


# 2026-11-30 D-280: exact diffusion's own price response (no import from consensus): the units'
# cheapest answer to λ (generators clipped, storage = P3 over the horizon) − the bus's net load
class _Prices:
    """All components at one bus, seen through MEE's copper-plate behaviour."""

    def __init__(self, behavior, aid: str, steps: int, trace: IterationTrace) -> None:
        self.behavior, self.aid, self.trace, self.k = behavior, aid, trace, 0
        self.load, self.fixed, self.fixed_cost, self.units = read_bus(
            behavior, aid, steps
        )
        self.respond = {}
        for cid, c in self.units.items():
            if c.kind == STORAGE:
                self.respond[cid] = storage.response(c)
                continue
            c1, c2 = c.cost
            if c2 <= 0:
                raise ValueError(
                    f"{cid}: exact diffusion needs c2 > 0 (prepare with a curvature band)"
                )
            # argmin c₁p + c₂p² − λp on [p_min, p_max] = clip((λ − c₁)/(2c₂))
            self.respond[cid] = lambda lam, c1=c1, c2=c2, lo=c.p_min, hi=c.p_max: (
                np.clip((lam - c1) / (2 * c2), lo, hi)
            )
        self.p: dict | None = None

    def innovation(self, lam: np.ndarray) -> np.ndarray:
        self.p = {cid: f(lam) for cid, f in self.respond.items()}
        mismatch = sum(self.p.values(), np.zeros_like(lam)) - self.load
        if self.trace is not None:
            cost = self.fixed_cost + sum(
                unit_cost(self.units[cid], p) for cid, p in self.p.items()
            )
            self.trace.add(self.k, mismatch, cost, lam)
        self.k += 1
        return mismatch

    def finish(self) -> None:
        for cid, p in (self.fixed | (self.p or {})).items():
            self.behavior.act(self.aid, "set_schedule", p, cid)


class BusActor(ExactDiffusionActor):
    """All components at one bus: its price response seen as J_k (plan §4)."""

    def __init__(self, behavior, aid: str, steps: int, trace: IterationTrace) -> None:
        # 2026-11-26 D-253: units clipped inside the λ-response (no He 2020 Step 7 loop, D-481); D-256: no λ floor
        self.bus = _Prices(behavior, aid, steps, trace)
        self.steps, self.diverged = steps, False
        self.algorithm: ExactDiffusionAlgorithm | None = None

    def start(self) -> np.ndarray:
        return np.zeros(self.steps)  # 2026-11-26 D-252: λ⁰ = 0 (Yuan: w_{−1} arbitrary)

    def gradient(self, lam: np.ndarray) -> np.ndarray:
        # 2026-11-26 D-249/D-257: local ∇J_k = P_k(λ) − D_k, not He 2020 eq. (26)'s global mismatch (D-481)
        try:
            if not np.all(np.isfinite(lam)):
                raise RuntimeError(f"{self.bus.aid}: λ not finite (diverged)")
            return self.bus.innovation(lam)
        except RuntimeError:  # incl. a storage QP that gives up at extreme λ
            self.diverged = True
            raise

    def finish(self) -> None:
        # review 2026-11-26: the units' answer to the final λ, also as the trace's last row (the
        # last gradient was at the round before; as consensus D-243)
        self.gradient(self.algorithm.w)
        self.bus.finish()


def setup(params: dict, network: Network, full: Network, args):
    """Benchmark wiring (algorithm interface, :mod:`.algorithms`): bus agents as peers on the
    topology (Hastings weights from the degrees in the packets), the first one also hosts the
    coordinator (start, ``max_iter``); the grid exchange takes no part (C5); returns
    ``(behavior, agents, routes) -> outcome``."""
    steps_n, delay_s = len(network.time_index), hop_delay(args.loss_rate)

    def add_roles(behavior, agents, routes):
        buses, host = list(agents.values()), leader(agents)
        aids = [a.aid for a in buses]
        # round deadline t0 + (k+1)·2·delay_s (as consensus C8); resend: wait for all (D-403)
        lossy = args.loss_rate > 0 and not args.resend
        coordinator = PeerCoordinator(
            [a.addr for a in buses],
            (),  # no λ⁰ here: the actor's start (D-252) sets the periods
            start_latency=longest_hops(routes, aids, host.aid) * delay_s
            if lossy
            else 0.0,
        )
        host.add_role(
            CoordinatorRole(
                coordinator,
                include_self=True,
                routes=routes[host.aid],
                addresses={a.aid: a.addr for a in agents.values()},
            )
        )
        trace = IterationTrace(len(buses), lambda: host.context.current_timestamp)
        algorithms = []
        for agent in buses:
            actor = BusActor(behavior, agent.aid, steps_n, trace)
            # 2026-11-26 D-251: one μ for all (Hastings: uniform Perron vector, Yuan eq. 13)
            algorithm = ExactDiffusionAlgorithm(
                lambda alg, carrier: alg.actor.finish(),
                actor,
                step=params["mu"],
                max_iter=params["max_iter"],
                round_timeout=2 * delay_s if lossy else None,
            )
            actor.algorithm = algorithm
            algorithms.append(algorithm)
            agent.add_role(
                DistributedOptimizationRole(algorithm, routes=routes[agent.aid])
            )

        def outcome() -> Outcome:
            r = coordinator.result
            counts = {
                "rounds_by_deadline": sum(a.rounds_by_deadline for a in algorithms),
                "missing_edges": sum(a.missing_edges for a in algorithms),
            }
            if r is not None:
                return Outcome(
                    r.stop_reason, r.iterations, counts, r.time, trace.frame()
                )
            stop = (
                "diverged" if any(a.actor.diverged for a in algorithms) else "stalled"
            )
            return Outcome(stop, None, counts, None, trace.frame())

        return outcome

    return add_roles
