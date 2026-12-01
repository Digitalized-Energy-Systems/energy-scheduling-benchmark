"""FDGDM (Bai et al. 2022) for economic dispatch: the bus actor, the leader's start split and the
benchmark wiring (``setup``; algorithm interface: :mod:`.algorithms`).

Plan: ``docs/fdgdm-plan.md`` (S8c, D-267–D-275). The generic algorithm is DRO's
``FDGDMAlgorithm`` (eq. 9 with the eq. 15 weights, eq. 16 projection, eq. 24 stop). Here every
bus with dispatchable units holds x_i = its dispatchable total per hour, F_i = its exact local
dispatch cost (units + storage P3 over the horizon, its own bus QPs ``_BusQP``), so

    ∇F_i(x) = λ(x̄),   x̄ = Π_i(x) = the bus total closest to x it can produce,

the marginal cost of that dispatch; u_i = the largest 2c₂ of its units. Buses without dispatchable
units only relay: FDGDM's neighbours are bridged through them. The leader gathers every bus's
net load and thermal capacity and hands out a start that meets the residual load (eq. 7); hours
the pre-dispatched units cover are held at 0, the grid exchange exports their surplus (Bai's
PCC). No tuning: eq. (15) fixes every weight. The schedule is the dispatch at the final x.
"""

from __future__ import annotations

import cvxpy as cp
import networkx as nx
import numpy as np
from distributed_resource_optimization import (
    FDGDMActor,
    FDGDMAlgorithm,
    FDGDMCoordinator,
)
from distributed_resource_optimization.carrier.mango_carrier import (
    CoordinatorRole,
    DistributedOptimizationRole,
)
from mango_energy_environments import LOAD, STORAGE, Component, Network

from ..outputs import IterationTrace, Outcome
from ..problem import storage
from ..problem.qp import QP
from ..problem.rules import predispatched
from ..world import DELAY_S, leader, longest_hops, settle_s, topology_graph

#: 2026-11-27 D-276: share of the way from x̄ to an interior point at which ∇F is taken (see project)
INWARD = 1e-6


def bridged_peers(graph: nx.Graph, active: set) -> dict:
    """Active node → the active nodes joined to it directly or through inactive nodes only."""
    # 2026-11-27 D-267: Bai §3.1 needs a connected graph of the controllable agents
    peers = {}
    for a in active:
        seen, stack, peers[a] = {a}, [a], set()
        while stack:
            for y in graph[stack.pop()]:
                if y not in seen:
                    seen.add(y)
                    (peers[a].add if y in active else stack.append)(y)
    return peers


def split(shares: dict) -> dict:
    """The leader's start (eq. 7): share = [net load, thermal p_max] per hour; each bus gets
    D·cap_i/Σcap, storage idle; hours with D ≤ 0 are held at 0 (second row = 1)."""
    # 2026-11-27 D-268: capacity split, not the paper's equal D/n (31–76 % of bus-hours would start
    # above their limit); D-269: surplus hours at 0, the grid exchange takes the surplus (PCC)
    load = sum(s[0] for s in shares.values())
    cap = sum(s[1] for s in shares.values())
    held = load <= 0
    frac = np.divide(load, cap, out=np.zeros_like(load), where=(cap > 0) & ~held)
    return {p: np.vstack([frac * s[1], held]) for p, s in shares.items()}


# 2026-11-30 D-280: FDGDM's own bus QPs (no import from another algorithm): parse the bus, projection QP (eq. 16), dispatch QP (∇F, schedule)
class _BusQP:
    """The bus's dispatchable units, its net load and pre-dispatched units, and two cached QPs."""

    def __init__(self, behavior, aid: str, steps: int, trace=None):
        self.behavior, self.aid, self.trace = behavior, aid, trace
        self.diverged = False
        observe = behavior.observe
        self.load, self.fixed, self.fixed_cost = 0.0, {}, 0.0
        self.units: dict[str, Component] = {}
        for cid in observe(aid, "components"):
            s = observe(aid, "statics", cid)
            if s["kind"] == LOAD:
                self.load = self.load + observe(aid, "demand", cid)
                continue
            p_min, p_max = observe(aid, "p_min", cid), observe(aid, "p_max", cid)
            if predispatched(s["kind"], s["cost"][0]):
                self.fixed[cid] = p_max
                self.load = self.load - p_max
                c1, c2 = s["cost"]
                self.fixed_cost += float(np.sum(c1 * p_max + c2 * p_max**2))
                continue
            params = {k: v for k, v in s.items() if k not in ("kind", "bus", "cost")}
            self.units[cid] = Component(
                s["kind"], s["bus"], p_min, p_max, s["cost"], params
            )
        self.load = np.zeros(steps) + self.load  # a bus without loads: 0 per hour
        self.p: dict[str, np.ndarray] = {}
        if self.units:
            self._build(steps)
        # a bus without dispatchable units only relays: a constant trace share (as D-237)
        elif trace is not None:
            trace.add_fixed(-self.load, self.fixed_cost)

    def _build(self, steps: int, held: np.ndarray | None = None) -> None:
        """The projection QP (min ‖w − Σu‖², w in q) and the dispatch QP (min cost, Σu = w̄ as
        the right-hand side), both over the units' bounds and the storage P3 set. *held*: hours
        whose bus total the projection keeps at 0 (surplus hours, D-269)."""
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
        # projection at w = 0: the w-dependent part −2wᵀΣu is added to q per solve. Also
        # without storage not np.clip: w̄ exactly on a limit makes the balance dual (λ)
        # non-unique (audit 2026-11-24: λ̄ −1424 instead of 50 €/MWh at w = 0 on the toy coal bus)
        hold = (
            []
            if held is None or not held.any()
            else [supply[np.flatnonzero(held)] == 0]
        )
        self._proj = QP(
            cp.Problem(cp.Minimize(cp.sum_squares(supply)), cons + hold),
            self.aid,
            almost=True,
        )
        self._w_bar = cp.Parameter(steps, value=np.zeros(steps))
        self._disp = QP(
            cp.Problem(cp.Minimize(cost), [supply == self._w_bar, *cons]),
            self.aid,
            almost=True,  # D-233: w̄ sits on the producible set's edge outside the limits
        )
        self._cols = {
            qp: [
                (cid, [(qp.col[v.id], sign) for v, sign in vs])
                for cid, vs in var.items()
            ]
            for qp in (self._proj, self._disp)
        }
        # the balance rows of b (λ = −z·coef there; checked by finite differences)
        db = self._disp.b_for({self._w_bar.id: np.ones(steps)}) - self._disp.b_for(
            {self._w_bar.id: np.zeros(steps)}
        )
        self._rows = np.nonzero(db)[0]
        self._coef = db[self._rows]

    def _schedules(self, qp: QP, x: np.ndarray, steps: int) -> dict[str, np.ndarray]:
        return {
            cid: sum(sign * x[i : i + steps] for i, sign in cols)
            for cid, cols in self._cols[qp]
        }

    def _project(self, w: np.ndarray) -> np.ndarray:
        """w̄: the producible bus total closest to w (projection QP)."""
        steps = len(w)
        q = self._proj.q0.copy()
        for _, cols in self._cols[self._proj]:
            for i, sign in cols:
                q[i : i + steps] -= sign * 2 * w
        return sum(self._schedules(self._proj, self._proj.solve(q), steps).values())

    def _dispatch_at(self, w_bar: np.ndarray):
        """(schedules, λ): the exact dispatch of the producible total w̄ (dispatch QP)."""
        b = self._disp.b_for({self._w_bar.id: w_bar})
        x = self._disp.solve(self._disp.q0, b=b)
        lam = -self._disp.z[self._rows] * self._coef
        return self._schedules(self._disp, x, len(w_bar)), lam

    def _cost(self, p: dict) -> float:
        return self.fixed_cost + sum(
            storage.cost(self.units[cid], v)
            if self.units[cid].kind == STORAGE
            else float(
                np.sum(self.units[cid].cost[0] * v + self.units[cid].cost[1] * v**2)
            )
            for cid, v in p.items()
        )


class BusActor(FDGDMActor):
    """All components at one bus, through its projection and dispatch QPs (plan §4)."""

    def __init__(self, behavior, aid: str, steps: int, eps_ratio: float, trace) -> None:
        # penalty 0: the projection is eq. (16) (D-270), not de Azevedo's eq. (23)
        self.bus = _BusQP(behavior, aid, steps, trace=trace)
        self.trace, self.steps = trace, steps
        self.algorithm: FDGDMAlgorithm | None = None
        units = self.bus.units.values()
        # 2026-11-27 D-272: u = the largest 2c₂ (storage: its band) — an upper bound of F_i''
        # (2026-12-01 D-327: not with storage, whose F_i' jumps; it swings, a result, provisional)
        self.curvature = max((2 * c.cost[1] for c in units), default=1.0)
        # 2026-11-27 D-274: eq. (24)'s ε = 0.01 on the paper's 45 kW box, relative to the bus
        self.eps = eps_ratio * sum(c.params["p_nom"] for c in units)
        self.held = np.zeros(steps, dtype=bool)
        storage = [c for c in units if c.kind == STORAGE]
        # an interior point of the producible set: thermal units at half output, storage charging
        # at 1 % of p_nom — idle sits on the edge E_T ≥ E_0, where a storage-only bus got
        # ~230 €/MWh instead of 0 (2026-11-27 D-277, review fix 1)
        self._inner = 0.5 * self.share()[1] - sum(
            0.01 * c.params["p_nom"] for c in storage
        )
        # D-277 (review fix 3): without storage the bus totals are a box per hour, eq. (16) a clip
        self._box = (
            None
            if storage
            else [
                sum((getattr(c, b) for c in units), np.zeros(steps))
                for b in ("p_min", "p_max")
            ]
        )
        self._last = None  # (x̄, λ, schedules) of the last projection

    @property
    def diverged(self) -> bool:
        return self.bus.diverged

    def share(self) -> np.ndarray:
        cap = sum(
            (c.p_max for c in self.bus.units.values() if c.kind != STORAGE),
            np.zeros(self.steps),
        )
        return np.vstack([self.bus.load, cap])

    def start(self, data: np.ndarray) -> np.ndarray:
        self.held = data[1] > 0.5
        if self.bus.units and self.held.any():
            self._inner[self.held] = 0.0
            if self._box is None:
                self.bus._build(self.steps, self.held)
            else:
                self._box = [np.where(self.held, 0.0, b) for b in self._box]
        return data[0]

    def project(self, x: np.ndarray) -> np.ndarray:
        if not self.bus.units:
            return np.zeros(self.steps)
        try:
            # eq. (16) on the bus total (D-270); 2026-12-01 D-326: where limits bind at the optimum the
            # clip deletes ΣP each round (Bai's optimum is interior) — a result, provisional
            x_bar = (
                self.bus._project(x) if self._box is None else np.clip(x, *self._box)
            )
            # ∇F at x̄ = the marginal cost from inside, as Bai's 2αP + β at a clipped P: on the
            # set's edge the dispatch QP's balance dual is not unique and grows with the distance
            # of x (toy coal bus: 601 instead of 61 €/MWh at x = 200 MW), so λ is taken a factor
            # INWARD towards an interior point
            p, lam = self.bus._dispatch_at(x_bar + INWARD * (self._inner - x_bar))
        except RuntimeError:  # the solver gives up: a divergence
            self.bus.diverged = True
            raise
        self._last = (x_bar, lam, p)
        return x_bar

    def gradient(self, x: np.ndarray) -> np.ndarray:
        if not self.bus.units:
            return np.zeros(self.steps)
        if self._last is None or self._last[0] is not x:
            self.project(x)  # the start x[0]: not projected by the algorithm
        _, lam, p = self._last
        lam = np.where(self.held, 0.0, lam)  # no ED in a held hour (D-269)
        k = self.algorithm.k if self.algorithm is not None else 0
        # the mismatch of the iterate itself (Σ x is what FDGDM keeps)
        self.trace.add(k, x - self.bus.load, self.bus._cost(p), lam)
        return lam

    def finish(self) -> None:
        alg = self.algorithm
        if self.bus.units and alg is not None and alg.x is not None:
            self.bus.p = self.bus._dispatch_at(alg.x)[0]  # the dispatch at the final x
        for cid, p in (self.bus.fixed | self.bus.p).items():
            self.bus.behavior.act(self.bus.aid, "set_schedule", p, cid)


def setup(params: dict, network: Network, full: Network, args):
    """Benchmark wiring (algorithm interface, :mod:`.algorithms`): every bus agent takes part
    (the ones without dispatchable units alone, as relays), the first one also hosts the
    coordinator (start split, stop flags, ``settle_s``); the grid exchange takes no part (C5);
    returns ``(behavior, agents, routes) -> outcome``."""
    steps_n, delay_s = len(network.time_index), DELAY_S
    graph = topology_graph(network, args.topology)
    active = {
        c.bus
        for c in network.components.values()
        if c.kind != LOAD and not predispatched(c.kind, c.cost[0])
    }
    peers = bridged_peers(graph, active)

    def add_roles(behavior, agents, routes):
        buses, host = list(agents.values()), leader(agents)
        aids = [a.aid for a in buses]
        lossy = args.loss_rate > 0
        # a relayed packet travels several hops: the round deadline covers the longest (C8)
        hops = max(
            (nx.shortest_path_length(graph, a, b) for a in peers for b in peers[a]),
            default=1,
        )
        coordinator = FDGDMCoordinator(
            [a.addr for a in buses],
            split,
            settle_s=settle_s(routes, aids, host.aid, delay_s),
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
        # the active buses report per iteration, the relays once (``add_fixed``, as D-237)
        trace = IterationTrace(len(active), lambda: host.context.current_timestamp)
        algorithms = []
        for agent in buses:
            actor = BusActor(behavior, agent.aid, steps_n, params["eps_ratio"], trace)
            algorithm = FDGDMAlgorithm(
                lambda alg, carrier: alg.actor.finish(),
                actor,
                curvature=actor.curvature,
                eps=actor.eps,
                max_iter=params["max_iter"],
                peers=[agents[b].addr for b in sorted(peers.get(agent.aid, ()))],
                round_timeout=2 * hops * delay_s if lossy else None,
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
