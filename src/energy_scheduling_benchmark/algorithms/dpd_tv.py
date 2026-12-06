"""DPD-TV (Camisa et al. 2021) for economic dispatch: the bus actor, its parameters and the
benchmark wiring (``setup``; algorithm interface: :mod:`.algorithms`).

Design: ``docs/design.md`` §2.7 (S8d, D-365–D-372). The generic algorithm is DRO's
``DPDTVAlgorithm`` (allocation update y_i += α^t Σ_j (μ_i − μ_j), eq. 3). Here every bus agent
solves eq. (2) over the horizon: its units in their limits, storage P3, a scalar relaxation ρ ≥ 0
at cost M·ρ, and one coupling row per hour

    net load_h − Σ P_h ≤ y_h + ρ        (supply ≥ demand, D-365)

whose duals are μ (€/MWh). Buses without dispatchable units take part with ρ only (D-366). Start
y = 0 (D-367); M = ``m_factor`` · T · the largest marginal cost of the run network (D-368); no stop
rule (D-370). The schedule is the last local solution.
"""

from __future__ import annotations

import cvxpy as cp
import networkx as nx
import numpy as np
from distributed_resource_optimization import (
    DPDTVActor,
    DPDTVAlgorithm,
    PeerCoordinator,
)
from distributed_resource_optimization.carrier.mango_carrier import (
    CoordinatorRole,
    DistributedOptimizationRole,
)
from mango_energy_environments import LOAD, STORAGE, Network

from ..outputs import IterationTrace, Outcome
from ..problem import storage
from ..problem.qp import QP
from ..problem.rules import GRID_IMPORT_PRICE, predispatched
from ..world import hop_delay, leader, longest_hops, topology_graph
from .bus import read_bus, unit_cost

#: 2026-12-02 D-369: esb-tune grid, 32 α₀ = g / (κ · λ_max(L)) — κ the stiffest bus curvature
#: (€/MWh per MW), λ_max(L) of the topology: the allocation step acts like a consensus gain on μ
#: (dμ/dy ≈ κ), stable below 2 / (κ λ_max) for a constant step; g log-spaced 0.01…1.9
SWEEP_G = tuple(np.geomspace(0.01, 1.9, 32))
#: esb-tune's pilot (D-261): 16 values over four decades, the grid under the largest stable one
PILOT_KEY = "step0"
PILOT_G = tuple(np.geomspace(0.01, 100, 16))
#: no stop rule to switch off (D-370)
SWEEP_RUN = {}
#: one variant (esb-tune: candidates[i].get(None))
VARIANT = None


def _dispatchable(network: Network) -> list:
    return [
        c
        for c in network.components.values()
        if c.kind != LOAD and not predispatched(c.kind, c.cost[0])
    ]


def penalty(network: Network, factor: float) -> float:
    """M = *factor* · T · max(c₁ + 2c₂·p_nom) over the dispatchable units (D-368): an hourly price
    exceeds the dearest unit's marginal cost only where storage sets it in a scarce hour, so M >
    ‖μ*‖₁ (Theorem 2.5) — measured 2026-12-02 on spring standard days: M ≥ 1.8 × ‖μ*‖₁."""
    top = max(
        (c.cost[0] + 2 * c.cost[1] * c.params["p_nom"] for c in _dispatchable(network)),
        default=GRID_IMPORT_PRICE,
    )
    return factor * len(network.time_index) * top


def sweep_grid(
    network: Network,
    full: Network,
    topology: str,
    top: dict | None = None,
    pilot: bool = False,
) -> tuple[list[dict], str]:
    """esb-tune candidates (α₀) and a note on their scale. *pilot*: the 16 pilot values (D-261);
    *top*: ``{None: the pilot's largest stable α₀}``, the grid's 32 values then keep
    ``SWEEP_G``'s shape under it."""
    sens: dict[str, float] = {}
    for c in _dispatchable(network):
        sens[c.bus] = sens.get(c.bus, 0.0) + 1 / (2 * c.cost[1])
    kappa = 1 / min(sens.values())  # the stiffest bus
    lmax = float(nx.laplacian_spectrum(topology_graph(network, topology)).max()) or 1.0
    scale = 1 / (kappa * lmax)

    def r(v: float) -> float:
        return float(f"{v:.4g}")

    if top is not None and None in top:  # D-266: no top → bound-scaled
        steps = [top[None] * g / SWEEP_G[-1] for g in SWEEP_G]
        note = f"α₀ grid ≤ the pilot's largest stable α₀ {top[None]:.4g} (scale {scale:.4g})"
    else:
        steps = [g * scale for g in (PILOT_G if pilot else SWEEP_G)]
        note = f"α₀ grid × 1/(κ λ_max(L)) = 1/({kappa:.4g} · {lmax:.4g})"
    return [{"step0": r(s)} for s in steps], note


class BusActor(DPDTVActor):
    """All components at one bus: eq. (2) as one QP over the horizon (plan §4)."""

    def __init__(
        self, behavior, aid: str, steps: int, m: float, trace: IterationTrace
    ) -> None:
        self.behavior, self.aid, self.steps, self.trace = behavior, aid, steps, trace
        self.load, self.fixed, self.fixed_cost, self.units = read_bus(
            behavior, aid, steps
        )
        self.diverged, self.k = False, 0
        self.p: dict[str, np.ndarray] = {}
        cost, supply, cons, var = 0, 0, [], {}
        for cid, c in self.units.items():
            if c.kind == STORAGE:
                p_c, p_d = cp.Variable(steps), cp.Variable(steps)
                cons += storage.constraints(c, p_c, p_d)
                cost += c.cost[0] * cp.sum(p_d) + c.cost[1] * cp.sum_squares(p_d - p_c)
                supply += p_d - p_c
                var[cid] = [(p_d, 1.0), (p_c, -1.0)]
            else:
                p = cp.Variable(steps)
                cons += [p >= c.p_min, p <= c.p_max]
                cost += c.cost[0] * cp.sum(p) + c.cost[1] * cp.sum_squares(p)
                supply += p
                var[cid] = [(p, 1.0)]
        rho = cp.Variable(nonneg=True)
        self._y = cp.Parameter(steps, value=np.zeros(steps))
        # eq. (2): μ : g(x) ≤ y + ρ1 with g = net load − supply (D-365)
        cons.append(self.load - supply - rho <= self._y)
        self._qp = QP(
            cp.Problem(cp.Minimize(cost + m * rho), cons),
            f"{aid}: DPD-TV bus QP",
            # 2026-12-07 D-412: Clarabel's AlmostSolved (its 200-iteration limit, residuals ~1e-14 /
            # 1e-9 on synthetic_50 bus23) is a solution; rejecting it ended 12 runs as "diverged"
            almost=True,
        )
        self._cols = [
            (cid, [(self._qp.col[v.id], sign) for v, sign in vs])
            for cid, vs in var.items()
        ]
        # the coupling rows of b and their scale (μ = z·coef there, as FDGDM's balance rows)
        db = self._qp.b_for({self._y.id: np.ones(steps)}) - self._qp.b_for(
            {self._y.id: np.zeros(steps)}
        )
        self._rows = np.nonzero(db)[0]
        self._coef = db[self._rows]

    def start(self) -> np.ndarray:
        return np.zeros(self.steps)  # 2026-12-02 D-367: y⁰ = 0

    def local(self, y: np.ndarray) -> np.ndarray:
        try:
            x = self._qp.solve(self._qp.q0, b=self._qp.b_for({self._y.id: y}))
        except RuntimeError:  # the solver gives up: a divergence
            self.diverged = True
            raise
        mu = self._qp.z[self._rows] * self._coef
        s = self.steps
        self.p = {
            cid: sum(sign * x[i : i + s] for i, sign in cols)
            for cid, cols in self._cols
        }
        supply = sum(self.p.values(), np.zeros(s))
        cost = self.fixed_cost + sum(
            unit_cost(self.units[c], v) for c, v in self.p.items()
        )
        # 2026-12-02 D-352: row k = the state after k updates (local is called once per update)
        self.trace.add(self.k, supply - self.load, cost, mu)
        self.k += 1
        return mu

    def finish(self) -> None:
        for cid, p in (self.fixed | self.p).items():
            self.behavior.act(self.aid, "set_schedule", p, cid)


def setup(params: dict, network: Network, full: Network, args):
    """Benchmark wiring (algorithm interface, :mod:`.algorithms`): every bus agent a DPD-TV peer
    on the topology (D-366), the first one also hosts the coordinator (start, ``max_iter``); the
    grid exchange takes no part (C5); returns ``(behavior, agents, routes) -> outcome``."""
    steps_n, delay_s = len(network.time_index), hop_delay(args.loss_rate)
    m = penalty(network, params["m_factor"])  # 2026-12-02 D-368

    def add_roles(behavior, agents, routes):
        buses, host = list(agents.values()), leader(agents)
        aids = [a.aid for a in buses]
        # round deadline t0 + (k+1)·2·delay_s (C8, D-371); resend: wait for all (D-403)
        lossy = args.loss_rate > 0 and not args.resend
        coordinator = PeerCoordinator(
            [a.addr for a in buses],
            (),  # no start data: y⁰ = 0 is each actor's own (D-367)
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
            actor = BusActor(behavior, agent.aid, steps_n, m, trace)
            algorithm = DPDTVAlgorithm(
                lambda alg, carrier: alg.actor.finish(),
                actor,
                step=params["step0"],
                max_iter=params["max_iter"],
                round_timeout=2 * delay_s if lossy else None,
            )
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
