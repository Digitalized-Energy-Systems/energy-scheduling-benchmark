"""Consensus + innovations for economic dispatch: the bus actor, its step parameters and the
benchmark wiring (``setup``; algorithm interface: :mod:`.algorithms`, audit 2026-11-12 Q-A4).

Design: ``docs/design.md`` §2.1 (I1–I10). The generic algorithm is DRO's
``ConsensusInnovationsAlgorithm``; here each bus agent answers a price vector λ (€/MWh per hour)
with the cheapest schedule of every unit at its bus (HKW15 eq. 19/29) and reports its innovation
= Σ unit injections − its own net load (KH12 eq. 24, HKW15 eq. 28). Net load = load − the bus's
pre-dispatched units at p_max (KH12 eq. 27 fixed infeed; S1 plan D3).
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from distributed_resource_optimization import (
    ConsensusActor,
    ConsensusInnovationsAlgorithm,
    PeerCoordinator,
    power_step,
)
from distributed_resource_optimization.carrier.mango_carrier import (
    CoordinatorRole,
    DistributedOptimizationRole,
)
from mango_energy_environments import LOAD, STORAGE, Network

from ..outputs import IterationTrace, Outcome
from ..problem import storage
from ..problem.rules import predispatched
from ..world import hop_delay, leader, longest_hops, settle_s, topology_graph
from .bus import read_bus, unit_cost

#: Floor on λ (€/MWh) = the marginal cost of the pre-dispatched renewables: in a surplus hour
#: nobody can absorb, λ would fall without bound; at 0 renewables are the marginal unit, so 0 is
#: the clearing price (S1 plan D4, deviation C9; KH12/HKW15 have no bound).
LAM_MIN = 0.0


def steps(p: dict):
    """``(alpha, beta)`` schedules: decaying (HKW15 eq. 32 form) or constant (KH12 eq. 43)."""
    if p["steps"] == "decaying":
        return power_step(p["alpha0"], p["alpha_exp"]), power_step(
            p["beta0"], p["beta_exp"]
        )
    if p["steps"] == "constant":
        return power_step(p["kappa"], 0), power_step(p["kappa"] * p["gamma"], 0)
    raise ValueError(f"steps must be 'decaying' or 'constant', got {p['steps']!r}")


AGENT_SCALES = ("none", "capacity")


def agent_factors(network: Network, agent_scale: str) -> dict[str, float]:
    """Per-bus step factor s_j: each bus agent runs with s_j·α_i and s_j·β_i (S3,
    D-089, deviation C2b — KH12/HKW15 use one α, β for all agents).

    "capacity": s_j = median / Σ p_nom of bus j's dispatchable units (not pre-dispatched), so the
    median bus keeps the tuned values; buses without such units get the median factor. α and β
    are scaled together: scaling α alone moves the fixed point off the power balance (plan §2).
    "none": every bus 1 (the papers' update; the default and the paper route)."""
    if agent_scale not in AGENT_SCALES:
        raise ValueError(
            f"agent_scale must be one of {AGENT_SCALES}, got {agent_scale!r}"
        )
    buses = {c.bus for c in network.components.values()}
    if agent_scale == "none":
        return dict.fromkeys(buses, 1.0)
    cap: dict[str, float] = {}
    for c in network.components.values():
        if c.kind != LOAD and not predispatched(c.kind, c.cost[0]):
            cap[c.bus] = cap.get(c.bus, 0.0) + c.params["p_nom"]
    median = float(np.median(list(cap.values())))
    factors = {b: median / v for b, v in cap.items()}
    rest = float(np.median(list(factors.values())))
    return {b: factors.get(b, rest) for b in buses}


def max_sensitivity(network, agent_scale: str = "none", full=None) -> float:
    """Largest bus price sensitivity Σ 1/(2c₂) (MW per €/MWh) over the units that answer λ (not
    the pre-dispatched ones), times the bus's step factor s_j (:func:`agent_factors`): constant
    steps need s_j·α < 2 / it at that bus, so the α₀ / κ grids are factors of its inverse (S3
    Q-A4). The factors come from *full* (the network with storage, as in the runs; default
    *network*)."""
    factors = agent_factors(full or network, agent_scale)
    per_bus: dict[str, float] = {}
    for c in network.components.values():
        if c.kind != LOAD and not predispatched(c.kind, c.cost[0]):
            per_bus[c.bus] = per_bus.get(c.bus, 0.0) + 1 / (2 * c.cost[1])
    return max(factors[b] * v for b, v in per_bus.items())


def laplacian_max(
    network: Network, topology: str, factors: dict[str, float] | None = None
) -> float:
    """Largest eigenvalue of the bus agents' Laplacian L — with per-bus step *factors* s_j of
    S·L (S = diag(s_j)): bus j's consensus step is s_j·β, so the term is stable only for
    β < 2 / it. 1 for a one-bus network (its spectrum is 0)."""
    graph = topology_graph(network, topology)
    if factors is None:
        return float(nx.laplacian_spectrum(graph).max()) or 1.0
    # 2026-11-27 D-265: S·L is similar to S^½ L S^½ (symmetric, the same eigenvalues)
    nodes = list(graph.nodes)
    lap = nx.laplacian_matrix(graph, nodelist=nodes).toarray().astype(float)
    r = np.sqrt([factors[b] for b in nodes])
    return float(np.linalg.eigvalsh(r[:, None] * lap * r[None, :]).max()) or 1.0


#: esb-tune grid (audit 2026-11-12, Q-A1 T5/T6; 32 candidates per algorithm, Q-A5): α₀ and κ are
#: factors of 1 / max_sensitivity, β₀ and β = κ·γ factors of 1 / laplacian_max — of S·L with the
#: per-bus factors (2026-11-27 D-265, plan T1 level 1: was λ_max(L), 4–36× too large; Sivaprasad et
#: al. 2020 §4.2).
#: decaying α₀; 2026-12-11 D-563: shifted up, every 2026-12 winner sat at the old top 1.5 (Choi App. E)
SWEEP_ALPHA = (1.5, 3.0, 6.0, 12.0)
#: 2026-12-02 D-373: the constant grid shifted towards its winners (8 of 9 at the smallest κ and the
#: largest β of the 2026-11-30 re-sweep; Choi App. E), still 16 candidates; β up to 1.9 as D-181;
#: 2026-12-11 D-563: one step up, both constant 2026-12 winners sat at the top 0.3
SWEEP_ALPHA_CONSTANT = (0.03, 0.1, 0.3, 1.0)
SWEEP_BETA_CONSTANT = (0.3, 1.0, 1.5, 1.9)
SWEEP_BETA_DECAYING = (0.3, 1.0)
#: decaying α exponents: the paper's 0.98 and a slower 0.6 (0.98 ended −100 % on synthetic_10
#: with 3000 iterations, T5); both > 0.5, so Σα² < ∞ (KH12 Theorem 5).
SWEEP_ALPHA_EXP = (0.6, 0.98)
#: settings of every sweep run (not stored in the tuned set): stop rule off (2026-11-23 D-196:
#: ε 0 never meets the strict "<"; esb-tune measures the target itself),
#: divergence abort at the grid import price (T4)
SWEEP_RUN = {"eps_lambda": 0.0, "eps_p": 0.0, "lam_abort": 4000.0}
#: esb-tune compares candidates per variant and notes the best of each
VARIANT = "steps"


def sweep_grid(
    network: Network, full: Network, topology: str
) -> tuple[list[dict], str]:
    """esb-tune candidates (per-agent steps, S3 Q-A3) and a note on their scaling; *full* = the
    network with storage (per-agent factors)."""
    sens = max_sensitivity(network, "capacity", full)
    lmax = laplacian_max(network, topology, agent_factors(full, "capacity"))  # D-265

    def r(v: float) -> float:
        return float(f"{v:.4g}")

    base = {"agent_scale": "capacity"}
    decaying = [
        base
        | {"steps": "decaying", "alpha0": r(a / sens), "beta0": r(g / lmax)}
        | {"alpha_exp": e}
        for a in SWEEP_ALPHA
        for g in SWEEP_BETA_DECAYING
        for e in SWEEP_ALPHA_EXP
    ]
    # β = κ·γ (KH12 eq. 43): γ = β / κ keeps the tuned-set format
    constant = [
        base
        | {
            "steps": "constant",
            "kappa": r(a / sens),
            "gamma": r(g / lmax / r(a / sens)),
        }
        for a in SWEEP_ALPHA_CONSTANT
        for g in SWEEP_BETA_CONSTANT
    ]
    note = f"α grid × 1/{sens:.4g} MW per €/MWh, β grid × 1/λ_max(S·L) = 1/{lmax:.4g}"
    return decaying + constant, note


class BusActor(ConsensusActor):
    """All components at one bus, seen through MEE's copper-plate behaviour.

    *lam_abort*: sweep-only divergence abort (audit 2026-11-12, T4): once |λ| exceeds it the actor
    marks itself ``diverged`` and raises, which ends a lossless run at once. *trace*: an
    :class:`~.outputs.IterationTrace` the actor feeds once per iteration (λ as its vector)."""

    def __init__(
        self,
        behavior,
        aid: str,
        eps_p: float,
        lam_abort: float,
        trace: IterationTrace,
    ) -> None:
        self.behavior, self.aid, self.lam_abort = behavior, aid, lam_abort
        self.diverged = False
        self.trace, self.k = trace, 0
        steps = len(behavior.network.time_index)
        self.load, self.fixed, self.fixed_cost, self.units = read_bus(
            behavior, aid, steps
        )
        self.tol = {cid: eps_p * c.params["p_nom"] for cid, c in self.units.items()}
        self.respond = {
            cid: storage.response(c)
            if c.kind == STORAGE
            else _generator(cid, c.cost, c.p_min, c.p_max)
            for cid, c in self.units.items()
        }
        self.p: dict | None = None
        self.prev: dict | None = None

    def innovation(self, lam: np.ndarray) -> np.ndarray:
        if np.max(np.abs(lam)) > self.lam_abort:
            self.diverged = True
            raise RuntimeError(f"{self.aid}: |λ| > {self.lam_abort} €/MWh (diverged)")
        self.prev, self.p = self.p, {cid: f(lam) for cid, f in self.respond.items()}
        mismatch = sum(self.p.values(), np.zeros_like(lam)) - self.load
        if self.trace is not None:
            cost = self.fixed_cost + sum(
                unit_cost(self.units[cid], p) for cid, p in self.p.items()
            )
            self.trace.add(self.k, mismatch, cost, lam)
        self.k += 1
        return mismatch

    def converged(self) -> bool:
        return self.prev is not None and all(
            np.max(np.abs(self.p[cid] - self.prev[cid])) < tol
            for cid, tol in self.tol.items()
        )

    def finish(self) -> None:
        for cid, p in (self.fixed | (self.p or {})).items():
            self.behavior.act(self.aid, "set_schedule", p, cid)


def _generator(cid, cost, p_min, p_max):
    """argmin c₁p + c₂p² − λp on [p_min, p_max] = clip((λ − c₁)/(2c₂)) (HKW15 eq. 19)."""
    c1, c2 = cost
    if c2 <= 0:
        raise ValueError(
            f"{cid}: consensus needs c2 > 0 (prepare with a curvature band)"
        )
    return lambda lam: np.clip((lam - c1) / (2 * c2), p_min, p_max)


def setup(params: dict, network: Network, full: Network, args):
    """Benchmark wiring (algorithm interface, :mod:`.algorithms`): returns
    ``(behavior, agents, routes) -> outcome`` that adds the roles — bus agents, the first one also the leader; the grid
    exchange takes no part (plan Q6) — and ``outcome() -> Outcome``.

    *full*: the network with storage — the per-agent factors come from it also in a
    ``--no-storage`` run, as the one tuned set (tuned with storage) serves both (review 2026-11-11:
    without storage the factors moved up to 14× on PyPSA-Eur)."""
    steps_n, delay_s = len(network.time_index), hop_delay(args.loss_rate)

    def add_roles(behavior, agents, routes):
        alpha, beta = steps(params)
        factors = agent_factors(full, params["agent_scale"])
        buses, host = list(agents.values()), leader(agents)
        aids = [a.aid for a in buses]
        # lossy links (S5): a round ends for everyone at t0 + (k+1)·2·delay_s (Q-L1); t0 after the
        # slowest start message. Lossless runs keep waiting for every λ (unchanged baseline).
        lossy = args.loss_rate > 0 and not args.resend  # resend: wait for all (D-403)
        coordinator = PeerCoordinator(
            [a.addr for a in buses],
            np.zeros(steps_n),
            settle_s=settle_s(routes, aids, host.aid, delay_s),
            start_latency=longest_hops(routes, aids, host.aid) * delay_s
            if lossy
            else 0.0,
        )
        # full addresses: the agents may live in several (real) containers (audit Q-A8)
        addresses = {a.aid: a.addr for a in agents.values()}
        # include_self: the host is a participant too and needs its own end-of-run message
        host.add_role(
            CoordinatorRole(
                coordinator,
                include_self=True,
                routes=routes[host.aid],
                addresses=addresses,
            )
        )
        algorithms = []
        # every agent's clock is the world's simulated clock (audit Q-A3)
        trace = IterationTrace(len(buses), lambda: host.context.current_timestamp)
        for agent in buses:
            actor = BusActor(
                behavior, agent.aid, params["eps_p"], params["lam_abort"], trace
            )
            s = factors[agent.aid]  # agent ids are the bus names (world.build_world)
            algorithm = ConsensusInnovationsAlgorithm(
                lambda alg, carrier: alg.actor.finish(),
                actor,
                lambda i, s=s: s * alpha(i),
                lambda i, s=s: s * beta(i),
                params["eps_lambda"],
                params["max_iter"],
                LAM_MIN,
                round_timeout=2 * delay_s if lossy else None,
            )
            algorithms.append(algorithm)
            agent.add_role(
                DistributedOptimizationRole(algorithm, routes=routes[agent.aid])
            )

        def outcome() -> Outcome:
            r = coordinator.result
            # KH12 §IV: how often a round ended by deadline and how many λ were missing (Q-L5)
            counts = {
                "rounds_by_deadline": sum(a.rounds_by_deadline for a in algorithms),
                "missing_edges": sum(a.missing_edges for a in algorithms),
            }
            if r is not None:
                # sim time of the coordinator's stop = time to solution (Q-A3)
                return Outcome(
                    r.stop_reason, r.iterations, counts, r.time, trace.frame()
                )
            # sweep abort (audit T4), else a run that never stopped
            stop = (
                "diverged" if any(a.actor.diverged for a in algorithms) else "stalled"
            )
            return Outcome(stop, None, counts, None, trace.frame())

        return outcome

    return add_roles
