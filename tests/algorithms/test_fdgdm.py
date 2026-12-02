"""FDGDM after Bai et al. 2022 (S8c, docs/design.md §2.6) against central dispatch: bridged relays,
the leader's start split, surplus hours held at 0, and eq. (16) at a binding limit (the toy)."""

import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from mango_energy_environments import (
    LOAD,
    RENEWABLE,
    STORAGE,
    THERMAL,
    Component,
    Network,
    save_network,
)

from energy_scheduling_benchmark.algorithms import fdgdm
from energy_scheduling_benchmark.outputs import IterationTrace
from energy_scheduling_benchmark.run import main


def _meta(root, network: str, algorithm: str, topology: str) -> dict:
    (path,) = root.glob(f"{network}/{algorithm}/{topology}_*/meta.json")
    return json.loads(path.read_text())


def test_bridged_peers_skip_relays():
    # D-267: a–r–b–c, r without units: a and b become peers through r; c's only path is via b
    graph = nx.Graph([("a", "r"), ("r", "b"), ("b", "c")])
    peers = fdgdm.bridged_peers(graph, {"a", "b", "c"})
    assert peers == {"a": {"b"}, "b": {"a", "c"}, "c": {"b"}}


def test_split_meets_the_residual_load_and_holds_surplus_hours():
    # D-268: D·cap_i/Σcap, storage idle; D-269: an hour with D ≤ 0 is held at 0 on every bus
    shares = {
        "a": np.array([[10.0, 2.0], [30.0, 30.0]]),  # net load, thermal p_max per hour
        "b": np.array([[5.0, -9.0], [10.0, 10.0]]),
        "r": np.array([[0.0, 1.0], [0.0, 0.0]]),  # storage only / no units: cap 0
    }
    starts = fdgdm.split(shares)
    np.testing.assert_allclose(starts["a"], [[11.25, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(starts["b"], [[3.75, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(starts["r"], [[0.0, 0.0], [0.0, 1.0]])


class _Battery:
    """observe() of a bus with one battery only (ageing c₁ on discharge, band c₂, P3)."""

    def observe(self, aid, what, cid=None):
        if what == "components":
            return ["bat"]
        if what == "statics":
            return {
                "kind": STORAGE,
                "bus": "s",
                "cost": (11.0, 0.025),
                "p_nom": 20.0,
                "max_hours": 2.0,
                "efficiency_store": 0.9,
                "efficiency_dispatch": 0.9,
                "state_of_charge_initial": 20.0,
            }
        return {"p_min": np.full(24, -20.0), "p_max": np.full(24, 20.0)}[what]


def test_storage_only_bus_prices_from_inside():
    # review 2026-11-27 (D-276): idle sits on the edge E_T ≥ E_0; asked to discharge all day, a
    # storage-only bus answered ~230 €/MWh — from inside its marginal cost is ~0 (c₁ on discharge)
    actor = fdgdm.BusActor(_Battery(), "s", 24, 2.2e-4, IterationTrace(1, lambda: 0.0))
    x_bar = actor.project(np.full(24, 5.0))
    assert np.abs(x_bar).max() < 1e-3  # a day of net discharge is not producible
    assert np.abs(actor.gradient(x_bar)).max() < 1.0


def _chain(tmp_path) -> str:
    """a (c₁ 10, c₂ 0.1) – r (load + wind) – b (c₁ 12, c₂ 0.2): inside Bai's scope (no limit binds
    on the way, unequal d·u); hour 2's wind covers the load (surplus 3 MWh)."""
    a = lambda *v: np.array(v, dtype=float)  # noqa: E731
    gen = {"p_nom": 40.0}
    comps = {
        "ga": Component(THERMAL, "a", a(0, 0, 0), a(40, 40, 40), (10.0, 0.1), gen),
        "gb": Component(THERMAL, "b", a(0, 0, 0), a(40, 40, 40), (12.0, 0.2), gen),
        "load": Component(LOAD, "r", a(30, 36, 5), a(30, 36, 5)),
        "wind": Component(
            RENEWABLE, "r", a(0, 0, 0), a(0, 0, 8), (0.0, 0.0), {"p_nom": 8.0}
        ),
    }
    path = tmp_path / "chain.nc"
    idx = pd.date_range("2024-01-01", periods=3, freq="h")
    save_network(Network(idx, comps, [("a", "r"), ("r", "b")]), path)
    return str(path)


@pytest.mark.parametrize("topology", ["grid", "ring", "complete"])
def test_chain_reaches_central(tmp_path, topology):
    common = ["--network", _chain(tmp_path), "--hours", "3", "--topology", topology]
    common += ["--out", str(tmp_path)]
    main(["--algorithm", "central", *common])
    main(["--algorithm", "fdgdm", "--tuning", "paper", *common])
    central = _meta(tmp_path, "chain", "central", topology)
    run = _meta(tmp_path, "chain", "fdgdm", topology)
    assert run["stop_reason"] == "converged"  # eq. (24) per bus (D-274)
    # on grid the stop reaches a and b through r at different times: they end rounds apart,
    # so Σx misses by about the last step (< ε = 0.009 MW per bus; measured 0.0016 MWh)
    assert run["total_cost"] == pytest.approx(central["total_cost"], rel=1e-4)
    assert run["imbalance"]["shortfall_mwh"] < 0.01
    # the held hour's surplus goes to the grid exchange, as central's (Bai's PCC, D-269)
    assert run["imbalance"]["surplus_mwh"] == pytest.approx(3.0, abs=1e-3)


def test_untuned_algorithm_takes_the_paper_route_silently(tmp_path, capsys):
    # D-275: nothing to tune, so no "no tuned set" warning on every run (review 2026-11-27)
    common = ["--network", _chain(tmp_path), "--hours", "3", "--topology", "complete"]
    main(["--algorithm", "fdgdm", *common, "--out", str(tmp_path)])
    assert "warning" not in capsys.readouterr().err
    assert len(list(tmp_path.glob("chain/fdgdm/complete_*_paper"))) == 1


def test_toy_clipping_creates_power(tmp_path):
    # eq. (16) as printed (D-270): the first eq. (15) step moves ~120 MW from coal to gas, past
    # both limits; the clip at 0 creates 45 MW per hour that nothing removes — a result. ∇F stays
    # the marginal cost from inside (no runaway dual on the limit)
    common = ["--network", "toy", "--hours", "24", "--topology", "grid"]
    common += ["--set", "max_iter=200", "--out", str(tmp_path)]
    main(["--algorithm", "fdgdm", "--tuning", "paper", *common])
    run = _meta(tmp_path, "toy", "fdgdm", "grid")
    assert run["stop_reason"] == "max_iter" and run["iterations"] == 200
    assert run["imbalance"]["surplus_mwh"] == pytest.approx(1080.0, rel=1e-3)
    trace = pd.read_csv(next(tmp_path.glob("toy/fdgdm/grid_*/trace.csv")))
    assert trace["imbalance_mwh"].iloc[0] < 1e-6  # the leader's start meets eq. (7)
    assert trace["lambda_mean"].between(30, 70).all()
