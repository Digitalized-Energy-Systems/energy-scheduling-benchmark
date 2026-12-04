"""mango world for a benchmark run: copper-plate behaviour, communication topology, lossy links.

Agents: one per bus, owning all components at it incl. its load (KH12 §III-C). The first bus
(sorted) also carries the leader role (start, stop, collecting reports, :func:`leader`); there is no
separate leader agent (Q-B7, Jonas 2026-11-13). The leader role knows no demand beyond its own
bus; it only learns it from the bus agents' messages. The grid exchange (``--grid-exchange``) is
no agent: it takes the remaining imbalance after the run (``outputs.write_run``; audit 2026-11-12
Q-A6).
"""

from __future__ import annotations

import random

import networkx as nx
from distributed_resource_optimization import ControlMessage, next_hops, unwrap
from mango import RoleAgent, auto_assign, graph_topology, topology_to_aid_graph
from mango.simulation.communication import (
    CommunicationSimulationResult,
    PackageResult,
    SimpleCommunicationSimulation,
)
from mango.simulation.environment import DefaultEnvironment
from mango.simulation.world import create_world
from mango_energy_environments import (
    CopperPlateBehavior,
    Network,
    RetransmitCommunication,
)

TOPOLOGIES = ("grid", "complete", "ring")


def _control(message) -> bool:
    """A DRO ``ControlMessage`` (start, stop, reports), also inside a routed envelope."""
    return isinstance(unwrap(message.content[0]), ControlMessage)  # (content, meta)


class CountingCommunication(SimpleCommunicationSimulation):
    """mango's loss/delay simulation that also counts sent and lost messages (per hop), and never
    loses a DRO ``ControlMessage`` (start, stop, converged reports; also inside a routed
    envelope). Only the algorithms' own messages (their exchanges, ADMM's scatter and replies, dummy offers) are lossy — the
    benchmark measures the algorithm under lossy links (KH12 §IV), not our self-made protocol (S5
    Q-L2, Jonas 2026-11-11; deviation from M4 "all messages lossy", deviations.md C8). The DRO
    marker replaced a hard-coded list of message classes (audit 2026-11-12 Q-A4).

    Kept (decision 2026-11-09, TODO 14d): mango counts only delivered messages
    (``world.messages_delivered_count``); sent/lost exist only as trace events, and tracing
    is a debugging option (``esb-run --trace``), too slow for benchmark runs.
    """

    sent = 0
    lost = 0

    def calculate_communication(self, current_time, messages):
        result = super().calculate_communication(current_time, messages)
        for i, (message, r) in enumerate(zip(messages, result.package_results)):
            if not r.reached and _control(message):
                result.package_results[i] = PackageResult(True, r.delay_s)
        self.sent += len(messages)
        self.lost += sum(not r.reached for r in result.package_results)
        return result


class CountingResend(RetransmitCommunication):
    """The resend scenario (S5b, D-399): MEE's TCP-like model — a lost message is resent — for
    the algorithms' messages. A ``ControlMessage`` travels on its own reliable channel: one delay,
    never lost, neither waits for nor holds back a link's resent messages (2026-12-04 D-404).
    ``sent`` counts every transmission (messages + resends), ``lost`` the lost attempts (D-406),
    so sent = delivered + lost as in the drop scenario."""

    sent = 0

    @property
    def lost(self) -> int:
        return self.resends

    def calculate_communication(self, current_time, messages):
        resends, results = self.resends, []
        for message in messages:
            if _control(message):
                results.append(PackageResult(True, self.default_delay_s))
            else:
                model = super().calculate_communication(current_time, [message])
                results.append(model.package_results[0])
        self.sent += len(messages) + self.resends - resends
        return CommunicationSimulationResult(results)


def topology_graph(network: Network, kind: str) -> nx.Graph:
    """Agent graph over the buses: the named topology, nothing else (the leader role sits on the
    first bus, :func:`leader`)."""
    buses = sorted({c.bus for c in network.components.values()})
    if kind == "complete":
        return nx.complete_graph(buses)
    if kind == "ring":
        graph = nx.cycle_graph(buses)
        graph.remove_edges_from(list(nx.selfloop_edges(graph)))  # a one-bus network
    elif kind == "grid":
        graph = nx.Graph()
        graph.add_nodes_from(buses)
        graph.add_edges_from(network.lines)
        if not nx.is_connected(graph) or len(graph) != len(buses):
            # unroutable agents would be reached directly, bypassing the topology
            raise ValueError(
                "grid topology is disconnected or has buses without components"
            )
    else:
        raise ValueError(f"unknown topology {kind!r}, expected one of {TOPOLOGIES}")
    return graph


#: 2026-12-01 D-332: simulated delay per hop, s, for every lossless run
DELAY_S = 0.01
#: 2026-12-04 D-398: lossy runs: 1 s per hop, exact in binary — with 0.01 a deadline tie broke
#: by float rounding and moved lossy results (toy consensus: 10937 vs 11479 at 1/64, 0.5, 1, 2 s)
LOSSY_DELAY_S = 1.0


def hop_delay(loss_rate: float) -> float:
    """Simulated delay per hop, s: :data:`LOSSY_DELAY_S` for a lossy run, else :data:`DELAY_S`."""
    return LOSSY_DELAY_S if loss_rate > 0 else DELAY_S


def build_world(
    network: Network,
    topology: str = "grid",
    loss_rate: float = 0.0,
    seed: int = 0,
    trace=None,
    resend: bool = False,
):
    """Create the world with one ``RoleAgent`` per topology node; callers add the roles.

    Returns ``(world, behavior, agents, communication, routes)``; ``agents`` maps node id →
    agent, ``routes`` maps aid → its routing table for the DRO roles (``routes=routes[aid]``).
    """
    behavior = CopperPlateBehavior(network)
    # 2026-12-04 D-400: lost algorithm messages resent (TCP-like, MEE) or dropped (mango)
    communication = (CountingResend if resend else CountingCommunication)(
        loss_percent=loss_rate,
        default_delay_s=hop_delay(loss_rate),
        rng=random.Random(seed),
    )
    world = create_world(
        start_time=0.0,
        communication_sim=communication,
        environment=DefaultEnvironment(behavior=behavior),
        # no per-message log (memory grew ~4 MB/iteration on PyPSA-Eur);
        # world.messages_delivered_count is kept either way
        record_messages=False,
        trace=trace,  # mango tracing (a trace file path) for debugging, off by default
    )
    graph = topology_graph(network, topology)
    agents = {}
    for node in graph.nodes:
        agents[node] = world.register(RoleAgent(), suggested_aid=str(node), bus=node)
    topo = graph_topology(graph)
    # agents are in graph-node order: one per node
    auto_assign(topo, list(agents.values()))
    routes = next_hops(topology_to_aid_graph(topo))
    return world, behavior, agents, communication, routes


def leader(agents: dict):
    """The agent with the leader role: the first bus (sorted; agent ids are the bus names). It also
    iterates as a bus agent; its messages to itself go through mango's communication simulation
    like any other (delayed, counted; start/stop/reports are never lost) — Q-B7, 2026-11-13."""
    return agents[min(agents)]


def longest_hops(routes: dict, buses: list[str], leader: str) -> int:
    """Most hops between the leader and a bus agent (start messages and reports travel them)."""

    def hops(aid: str) -> int:
        n = 0
        while aid != leader:
            aid, n = routes[aid][leader], n + 1
        return n

    return max((hops(b) for b in buses), default=1)


def settle_s(routes: dict, buses: list[str], leader: str, delay_s: float) -> float:
    """Longest report delay to the leader (hops × *delay_s*) for a coordinator's stop; 0 when
    every bus is a neighbour (equal delays). Without it a late "not converged" report on a longer
    route could be overtaken by a near "converged" one and the leader would stop on a stale
    snapshot (audit 2026-11-11; LS2025 ring: up to 34 hops)."""
    longest = longest_hops(routes, buses, leader)
    return 0.0 if longest <= 1 else longest * delay_s
