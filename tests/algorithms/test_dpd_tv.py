"""DPD-TV after Camisa et al. 2021 (S8d, docs/design.md §2.7) against central dispatch."""

import json
import types

import clarabel
import numpy as np
import pandas as pd
import pytest

from energy_scheduling_benchmark import datasets
from energy_scheduling_benchmark.algorithms import dpd_tv
from energy_scheduling_benchmark.compare import LIMIT_TOL
from energy_scheduling_benchmark.outputs import IterationTrace
from energy_scheduling_benchmark.run import load_network, main


def _meta(root, algorithm: str) -> dict:
    return json.loads(next(root.glob(f"toy/{algorithm}/*/meta.json")).read_text())


class _Observe:
    """The bits of MEE's copper-plate behaviour a bus actor reads."""

    def __init__(self, net, bus):
        self.c = {cid: c for cid, c in net.components.items() if c.bus == bus}

    def observe(self, aid, what, cid=None):
        if what == "components":
            return list(self.c)
        c = self.c[cid]
        if what == "statics":
            return {"kind": c.kind, "bus": c.bus, "cost": c.cost, **c.params}
        return {"p_min": c.p_min, "p_max": c.p_max, "demand": c.p_max}[what]


def test_sweep_grid():
    # D-509, D-510: no pilot, 32 α₀ over four decades
    net = load_network(datasets.prepared_path("toy"))
    grid, _ = dpd_tv.sweep_grid(net, net, "grid")
    steps = [c["step0"] for c in grid]
    assert len(grid) == 32 and set(grid[0]) == {"step0"} and steps == sorted(steps)
    assert steps[-1] / steps[0] == pytest.approx(1e4, rel=1e-2)
    assert not hasattr(dpd_tv, "PILOT_KEY")


def test_penalty_bounds_every_hourly_price():
    # D-368: M = 1.1 · T · max(c₁ + 2c₂·p_nom) — toy: coal at 60 MW, 50 + 2·0.0917·60 = 61 €/MWh
    net = load_network(datasets.prepared_path("toy"))
    top = 50 + 2 * net.components["coal"].cost[1] * 60
    # T = the network's hours (the prepared toy has 48; a run's window has its own)
    assert dpd_tv.penalty(net, 1.1) == pytest.approx(1.1 * len(net.time_index) * top)


def test_mu_is_the_marginal_cost_of_the_cover():
    # eq. (2) at y = 0: bus1 must cover its own load with coal, μ = c₁ + 2c₂·p (binding row);
    # with an allocation above its load the row is slack, coal stays off, μ = 0
    net = load_network(datasets.prepared_path("toy"))
    steps = len(net.time_index)
    actor = dpd_tv.BusActor(
        _Observe(net, "bus1"), "bus1", steps, 1e4, IterationTrace(1, lambda: 0.0)
    )
    load = net.components["load1"].p_max
    c1, c2 = net.components["coal"].cost
    mu = actor.local(np.zeros(steps))
    np.testing.assert_allclose(actor.p["coal"], load, atol=1e-6)
    np.testing.assert_allclose(mu, c1 + 2 * c2 * load, rtol=1e-5)
    mu = actor.local(load + 5.0)
    np.testing.assert_allclose(mu, 0.0, atol=1e-6)
    np.testing.assert_allclose(actor.p["coal"], 0.0, atol=1e-6)


def test_toy_approaches_central(tmp_path):
    common = ["--hours", "24", "--out", str(tmp_path)]
    main(["--algorithm", "central", *common])
    main(
        [
            "--algorithm",
            "dpd_tv",
            *common,
            "--set",
            "step0=0.1",
            "--set",
            "max_iter=2000",
        ]
    )
    central, run = _meta(tmp_path, "central"), _meta(tmp_path, "dpd_tv")
    assert run["stop_reason"] == "max_iter" and run["iterations"] == 2000
    assert (
        abs(run["total_cost"] / central["total_cost"] - 1) < 0.06
    )  # sublinear (Prop. 5.3)
    # within the solver tolerance (unequilibrated QP, D-561: ~5e-11 MW), as compare's check (D-325)
    assert max(run["limit_violation_mw"], run["soc_violation_mwh"]) < LIMIT_TOL
    trace = pd.read_csv(next(tmp_path.glob("toy/dpd_tv/*/trace.csv")))
    assert list(trace.iteration) == list(range(2001))  # row k = after k updates (D-352)
    assert trace.imbalance_mwh.iloc[-1] < trace.imbalance_mwh.iloc[100] / 5


def test_lossy_run_finishes_and_repeats(tmp_path):
    common = [
        "--algorithm",
        "dpd_tv",
        "--hours",
        "24",
        "--loss-rate",
        "0.2",
        "--seed",
        "1",
    ]
    sets = ["--set", "max_iter=200"]
    main([*common, *sets, "--out", str(tmp_path / "a")])
    main([*common, *sets, "--out", str(tmp_path / "b")])
    a, b = _meta(tmp_path / "a", "dpd_tv"), _meta(tmp_path / "b", "dpd_tv")
    assert a["stop_reason"] == "max_iter" and a["total_cost"] == b["total_cost"]
    assert a["messages"]["rounds_by_deadline"] > 0 and a["messages"]["lost"] > 0


def test_almost_solved_is_a_solution():
    # D-412: Clarabel's AlmostSolved (iteration limit, tiny residuals) is no divergence — it ended
    # 12 cluster runs as "diverged" (synthetic_50 bus23, pypsa DE0 74AC …) while the trace was smooth
    net = load_network(datasets.prepared_path("toy"))
    steps = len(net.time_index)
    actor = dpd_tv.BusActor(
        _Observe(net, "bus1"), "bus1", steps, 1e4, IterationTrace(1, lambda: 0.0)
    )
    solved = actor.local(np.zeros(steps))

    class AlmostSolved:  # the real solver, reporting AlmostSolved
        def __init__(self, solver):
            self.solver = solver

        def is_data_update_allowed(self):
            return True

        def update(self, **data):
            self.solver.update(**data)

        def solve(self):
            s = self.solver.solve()
            return types.SimpleNamespace(
                status=clarabel.SolverStatus.AlmostSolved, x=s.x, z=s.z
            )

    actor._qp._solver = AlmostSolved(actor._qp._solver)
    np.testing.assert_allclose(actor.local(np.zeros(steps)), solved)
    assert not actor.diverged


def test_bus_qp_solves_large_allocations():
    # D-561: with Clarabel's defaults the bus QP hit its 200-it. limit or a false PrimalInfeasible
    # (the QP is always feasible: ρ ≥ 0) and the sweep read it as "diverged"; toy bus0 at |y| ~ 2e5
    # fails so in 13 of 20 draws with the defaults
    net = load_network(datasets.prepared_path("toy"))
    steps = len(net.time_index)
    m = dpd_tv.penalty(net, 1.1)
    actor = dpd_tv.BusActor(
        _Observe(net, "bus0"), "bus0", steps, m, IterationTrace(1, lambda: 0.0)
    )
    rng = np.random.default_rng(0)
    for _ in range(10):
        actor.local(2e5 * rng.standard_normal(steps))
    assert not actor.diverged
