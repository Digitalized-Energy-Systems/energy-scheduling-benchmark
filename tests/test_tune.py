import json
import shutil
import tempfile
import tomllib

import pandas as pd
import pytest

from energy_scheduling_benchmark import datasets, parameters, tune
from energy_scheduling_benchmark.algorithms import admm, consensus, deed_admm


def test_write_section_replaces_only_its_table(tmp_path, monkeypatch):
    path = tmp_path / "p.toml"
    shutil.copy(parameters.PARAMETERS, path)
    monkeypatch.setattr(parameters, "PARAMETERS", path)
    name = "consensus.toy.ring.sweep"
    tune.write_section(name, {"steps": "constant", "kappa": 0.01, "note": "a"})
    path.write_text(path.read_text() + "# a comment after the section\n")
    tune.write_section(name, {"steps": "constant", "kappa": 0.02, "note": "b"})
    table = tomllib.loads(path.read_text())["consensus"]
    assert table["toy"]["ring"]["sweep"] == {
        "steps": "constant",
        "kappa": 0.02,
        "note": "b",
    }
    assert table["toy"]["ring"]["manual"]["kappa"] == 0.03  # neighbours untouched
    assert table["alpha0"] == 0.055
    text = path.read_text()
    assert text.count(f"[{name}]") == 1
    assert text.index("# a comment after") > text.index('note = "b"')  # kept, in place


def _args(**kw):
    defaults = dict(
        algorithm="consensus", network="toy", topology="ring", start=None, hours=6,
        max_iter=1000, jobs=2, write=False, storage=True, out=tempfile.mkdtemp(),
        replace=False,
    )  # fmt: skip
    return tune.argparse.Namespace(**defaults | kw)


def _grid(monkeypatch, alpha, beta, decaying=True):
    """A small consensus grid; decaying candidates (if kept) use the paper exponent."""
    monkeypatch.setattr(consensus, "SWEEP_ALPHA", alpha)
    monkeypatch.setattr(consensus, "SWEEP_ALPHA_CONSTANT", alpha)
    monkeypatch.setattr(consensus, "SWEEP_BETA_CONSTANT", beta)
    monkeypatch.setattr(consensus, "SWEEP_BETA_DECAYING", (0.3,) if decaying else ())
    monkeypatch.setattr(consensus, "SWEEP_ALPHA_EXP", (0.98,))


def test_sweep_picks_a_converged_candidate(monkeypatch, capsys):
    # toy max scaled bus dP/dλ = 0.75 · 35.15 (bus0, S3) → κ = 1.2/26.36 stable, 8/26.36 oscillates
    # ring of 4 buses: β = 0.73/λ_max(S·L) (D-265: per-bus factors s_j, was λ_max(L) = 4);
    # β = 4.8/λ_max(S·L) > 2/λ_max diverges → λ abort (T4)
    _grid(monkeypatch, (1.2, 8), (0.73, 4.8))
    best = tune.sweep(_args())
    assert best["steps"] == "constant" and best["agent_scale"] == "capacity"
    assert best["kappa"] == pytest.approx(1.2 / (0.75 * 35.15), rel=1e-3)
    toy = datasets.load("toy")
    lsl = consensus.laplacian_max(toy, "ring", consensus.agent_factors(toy, "capacity"))
    assert best["gamma"] * best["kappa"] == pytest.approx(0.73 / lsl, rel=1e-3)
    assert "best: constant" in best["note"]
    assert "diverged" in capsys.readouterr().out


def test_sweep_keeps_existing_records_unless_replace(tmp_path):
    # D-154: earlier records are never deleted unasked
    store = tmp_path / "consensus" / "toy" / "ring_storage"
    store.mkdir(parents=True)
    (store / "sweep.csv").write_text("old")
    with pytest.raises(SystemExit, match="--replace"):
        tune.sweep(_args(out=tmp_path))
    assert (store / "sweep.csv").read_text() == "old"


def test_sweep_prunes_without_changing_the_winner(monkeypatch, capsys, tmp_path):
    # the good candidate first: the two tiny-step ones score worse on window 1 and are cut
    _grid(monkeypatch, (1.2, 0.05, 0.02), (0.73,), decaying=False)
    starts = ["2024-01-01 00:00", "2024-01-01 06:00", "2024-01-01 12:00"]
    best = tune.sweep(_args(start=starts, max_iter=300, jobs=1, out=tmp_path))
    assert best["kappa"] == pytest.approx(1.2 / (0.75 * 35.15), rel=1e-3)
    assert "2 pruned" in capsys.readouterr().out
    assert best["solved"] is True and "solved (ε 0.001)" in best["note"]  # D-199
    # S4b records (D-147/D-148/D-150): one row per candidate × day, pruned days skipped
    store = tmp_path / "consensus" / "toy" / "ring_storage"
    table = pd.read_csv(store / "sweep.csv")
    assert len(table) == 3 * 3
    # D-196: the sweep runs with the stop rule off — every run uses the whole budget
    assert (table[table.status == "ok"].stop_reason == "max_iter").all()
    assert list(table.groupby("candidate")["status"].apply(list)) == [
        ["ok"] * 3,
        ["ok", "skipped", "skipped"],
        ["ok", "skipped", "skipped"],
    ]
    # 2026-12-11 D-565: with a process per run every window runs at once — same winner, all recorded
    live, peak = set(), [0]

    class Counting(tune.ProcessPoolExecutor):
        def submit(self, *a, **kw):
            future = super().submit(*a, **kw)
            live.add(future)
            peak[0] = max(peak[0], len(live))
            future.add_done_callback(live.discard)
            return future

    monkeypatch.setattr(tune, "ProcessPoolExecutor", Counting)
    wide = tune.sweep(_args(start=starts, max_iter=300, jobs=9, out=tmp_path / "wide"))
    assert peak[0] == 9  # depth first alone: one window per candidate, 3
    assert {k: wide[k] for k in ("kappa", "gamma", "solved")} == {
        k: best[k] for k in ("kappa", "gamma", "solved")
    }
    wide_table = pd.read_csv(tmp_path / "wide" / "consensus/toy/ring_storage/sweep.csv")
    assert (wide_table.status == "ok").all()
    for folder in table["folder"].dropna():
        assert (store / folder / "meta.json").exists()
        trace = pd.read_csv(store / folder / "trace.csv")
        assert len(trace) > 1  # convergence curve
        # D-196: the split by sign sums to the imbalance; the last row is the run's end
        split = trace.shortfall_mwh + trace.surplus_mwh
        assert split.to_numpy() == pytest.approx(trace.imbalance_mwh.to_numpy())
        meta = json.loads((store / folder / "meta.json").read_text())
        assert trace.shortfall_mwh.iloc[-1] == pytest.approx(
            meta["imbalance"]["shortfall_mwh"], abs=1e-6
        )
        assert trace.surplus_mwh.iloc[-1] == pytest.approx(
            meta["imbalance"]["surplus_mwh"], abs=1e-6
        )
    record = json.loads((store / "sweep.json").read_text())
    assert record["chosen"] == best and len(record["central"]) == 3
    for c in record["central"].values():
        assert (store / c["folder"] / "meta.json").exists()


@pytest.mark.parametrize("algorithm", ["admm", "deed_admm"])
def test_admm_sweeps_run_with_the_stop_rule_off(algorithm, monkeypatch, tmp_path):
    # D-196: ε_abs −inf, ε_rel 0 must never stop a sweep run; both converge on toy well within
    # 400 it. with their run stop rule, so an early stop would show here
    # two candidates at the grid centre (×10^0), where both converge fast
    monkeypatch.setattr(admm, "SWEEP_CANDIDATES", 2)
    monkeypatch.setattr(admm, "SWEEP_DECADES", 0)
    monkeypatch.setattr(deed_admm, "SWEEP_G", (1.0,))
    monkeypatch.setattr(deed_admm, "SWEEP_GAMMAS", 2)
    monkeypatch.setattr(deed_admm, "SWEEP_DECADES", 0)
    tune.sweep(_args(algorithm=algorithm, max_iter=400, out=tmp_path))
    store = tmp_path / algorithm / "toy" / "ring_storage"
    table = pd.read_csv(store / "sweep.csv")
    assert len(table) == 2 and (table.stop_reason == "max_iter").all()


def test_parameter_routes(capsys):
    import pytest

    assert (
        parameters.parameters("consensus", "toy", "ring")["tuning"] == "manual"
    )  # default if present
    # Q-A10: no manual set → the sweep set (synthetic_10 complete has one)
    swept = parameters.parameters("consensus", "synthetic_10", "complete")
    assert swept["tuning"] == "sweep" and swept["agent_scale"] == "capacity"
    paper = parameters.parameters("consensus", "toy", "ring", "paper")
    assert (paper["steps"], paper["alpha0"]) == ("decaying", 0.055)
    assert "warning" not in capsys.readouterr().err  # explicit/tuned routes are quiet
    assert (
        parameters.parameters("consensus", "base_s_1_elec_2019", "grid")["tuning"]
        == "paper"
    )
    assert (
        "no tuned consensus set for base_s_1_elec_2019/grid" in capsys.readouterr().err
    )
    with pytest.raises(ValueError):
        parameters.parameters("consensus", "base_s_1_elec_2019", "grid", "sweep")
    assert (
        parameters.parameters("consensus", "toy", "ring", overrides={"kappa": 1.0})[
            "kappa"
        ]
        == 1.0
    )
    with pytest.raises(ValueError, match="kapa"):
        parameters.parameters(
            "consensus", "toy", "ring", overrides={"kapa": 1.0}
        )  # typo


def test_sweep_writes_nothing_if_no_candidate_runs_through(tmp_path, monkeypatch):
    # 2026-12-02 D-353: a copy, so a regression cannot change the committed tuned sets
    path = tmp_path / "p.toml"
    shutil.copy(parameters.PARAMETERS, path)
    monkeypatch.setattr(parameters, "PARAMETERS", path)
    _grid(monkeypatch, (8,), (4.8,), decaying=False)
    before = parameters.PARAMETERS.read_text()
    assert tune.sweep(_args(max_iter=500, write=True)) is None  # β > 2/λ_max diverges
    assert parameters.PARAMETERS.read_text() == before


def test_sweep_writes_the_best_whatever_its_gap(tmp_path, monkeypatch):
    path = tmp_path / "p.toml"
    shutil.copy(parameters.PARAMETERS, path)
    monkeypatch.setattr(parameters, "PARAMETERS", path)
    _grid(monkeypatch, (0.26,), (0.16,), decaying=False)  # κ ≈ 0.01
    best = tune.sweep(_args(max_iter=20, write=True))  # λ barely moves → gap far from 0
    gap = float(best["note"].split(": ")[-1].split("%")[0])
    assert abs(gap) > 1  # once (--max-gap 1 %) this was not written
    written = tomllib.loads(path.read_text())["consensus"]["toy"]["ring"]["sweep"]
    assert written["kappa"] == best["kappa"] and written["note"] == best["note"]
    # D-199: an unsolved set says so and still loads and runs like any tuned set
    assert written["solved"] is False and "unsuccessful" in best["note"]
    assert parameters.parameters("consensus", "toy", "ring", "sweep")["solved"] is False


def test_score_zero_cost_window_and_unavoidable_surplus():
    # a window the renewables cover at 0 €/MWh: central and run both cost 0 → gap 0, no crash
    covered = {"stop_reason": "renewables_cover", "total_cost": 0.0}
    covered["imbalance"] = {"shortfall_mwh": 0.0, "surplus_mwh": 5.0}
    assert (
        tune.score(covered, covered, 100.0) == 0.0
    )  # central's surplus is not penalised
    run = {**covered, "stop_reason": "max_iter"}
    run["imbalance"] = {
        "shortfall_mwh": 0.0,
        "surplus_mwh": 3.0,
    }  # 2 MWh off the optimum
    assert tune.score(run, covered, 100.0) == pytest.approx(0.02)


def test_select_by_tiers():
    # D-197: solved beats unsolved however small its gap; fewest iterations among the solved
    assert tune.select(
        {0: (None, 0.0, 0.0), 1: (900, 5e-4, 5e-4), 2: (200, 9e-4, 9e-4)}
    ) == (2, 1)
    # equal iterations → the smaller gap, then the earlier candidate (T7)
    assert tune.select({0: (200, 2e-4, 0.0), 1: (200, 1e-4, 0.0)}) == (1, 1)
    assert tune.select({3: (200, 1e-4, 0.0), 1: (200, 1e-4, 0.0)}) == (1, 1)
    # none solved: smallest gap among the feasible (imbalance ≤ EPS), even if another is cheaper
    assert tune.select({0: (None, 0.4, 0.15), 1: (None, 0.6, 5e-4)}) == (1, 2)
    # none feasible: smallest imbalance (the lower_saxony_2025 grid case: −47 % at 13 % short)
    assert tune.select({0: (None, 0.47, 0.13), 1: (None, 0.53, 0.01)}) == (1, 3)
    # D-562: imbalances within TIE count as equal → the smaller gap (diffusion NI-67 complete)
    assert tune.select({0: (None, 0.325, 0.0044), 1: (None, 0.0028, 0.0045)}) == (1, 3)
    assert tune.select({0: (None, 0.325, 0.0044), 1: (None, 0.0028, 0.0049)}) == (0, 3)
    # … and gaps within TIE too → the smaller imbalance (exact diffusion NI-67: equal worst days)
    assert tune.select({0: (None, 0.21, 0.0043), 1: (None, 0.20, 0.0042)}) == (1, 3)
    assert tune.select({0: (None, 0.20, 0.0042), 1: (None, 0.21, 0.0043)}) == (0, 3)


def test_solved_at_counts_from_the_last_entry_into_the_target():
    central = {"total_cost": 100.0, "imbalance": {"surplus_mwh": 2.0}}
    trace = pd.DataFrame(
        {
            "iteration": [0, 1, 2, 3, 4],
            "cost": [50.0, 100.05, 103.0, 100.02, 100.01],  # in, out (+3 %), back in
            "shortfall_mwh": [10.0, 0.0, 0.0, 0.0, 0.0],
            # central's own surplus is not penalised
            "surplus_mwh": [2.0, 2.05, 2.0, 2.0, 2.0],
        }
    )
    assert tune.solved_at(trace, central, demand_mwh=100.0) == 3
    trace.loc[4, "shortfall_mwh"] = 1.0  # the last row misses the balance target
    assert tune.solved_at(trace, central, demand_mwh=100.0) is None


def test_pilot_stability_and_top():
    # D-261: stable = the whole budget used and the imbalance not grown
    trace = pd.DataFrame({"imbalance_mwh": [100.0, 40.0, 5.0]})
    assert tune.stable({"stop_reason": "max_iter"}, trace)
    assert not tune.stable({"stop_reason": "max_iter"}, trace[::-1].reset_index())
    assert not tune.stable({"stop_reason": "diverged"}, trace)
    # the largest step up to which every step is stable; a step in several candidates (both
    # μ_IS) counts only if all are stable; none stable → the smallest step
    runs = [("a", 1.0, True), ("a", 2.0, True), ("a", 4.0, False), ("a", 8.0, True)]
    runs += [("b", 1.0, True), ("b", 2.0, True), ("b", 2.0, False), ("c", 3.0, False)]
    assert tune.pilot_top(runs) == {"a": 2.0, "b": 1.0, "c": 3.0}
    # D-279: unstable steps below the first stable one are slow, the scan starts there
    runs = [("d", 1.0, False), ("d", 2.0, False), ("d", 4.0, True), ("d", 8.0, True)]
    assert tune.pilot_top(runs + [("d", 16.0, False)]) == {"d": 8.0}


def test_grid_edges_flags_a_range_end():
    # D-262 (Choi et al. 2019 App. E): only parameters with ≥ 3 values form a range
    grid = [
        {"mu": m, "mu_is": s, "penalty": 1.0} for s in (0.0, 0.5) for m in (1, 2, 3)
    ]
    assert tune.grid_edges(grid, 0, "penalty") == ["mu"]
    assert tune.grid_edges(grid, 1, "penalty") == []


def test_pilot_tops_the_exact_diffusion_grid(tmp_path):
    # D-261: 16 pilot runs on day 1, the 32 candidates lie under the largest stable step
    argv = ["--algorithm", "exact_diffusion", "--network", "toy", "--topology", "ring"]
    argv += ["--hours", "3", "--max-iter", "30", "--pilot-iter", "30", "--jobs", "4"]
    tune.main(argv + ["--no-write", "--out", str(tmp_path)])
    store = tmp_path / "exact_diffusion" / "toy" / "ring_storage"
    pilot = pd.read_csv(store / "pilot.csv")
    record = json.loads((store / "sweep.json").read_text())
    top = record["pilot"]["top"]["None"]
    assert len(pilot) == 16 and record["pilot"]["iterations"] == 30
    assert (
        top
        == tune.pilot_top([(None, m, ok) for m, ok in zip(pilot.mu, pilot.stable)])[
            None
        ]
    )
    assert pd.read_csv(store / "sweep.csv").mu.max() == pytest.approx(top, rel=1e-3)


def test_pilot_without_information_keeps_the_bound_grid(tmp_path):
    # D-266: a run that never iterated (diffusion's information sharing longer than the pilot)
    # gives no information instead of crashing the job (cluster job 21549940); a variant without any
    # informative run keeps its bound-scaled grid
    empty = tmp_path / "trace.csv"
    empty.write_text("")
    assert (
        tune.read_trace(empty) is None
        and tune.read_trace(tmp_path / "none.csv") is None
    )
    assert tune.stable({"stop_reason": "is_not_converged"}, None) is None
    assert tune.stable({"stop_reason": "diverged"}, None) is False
    runs = [("a", 1.0, None), ("a", 2.0, True), ("b", 1.0, None)]
    assert tune.pilot_top(runs) == {"a": 2.0}
    argv = ["--algorithm", "diffusion", "--network", "toy", "--topology", "ring"]
    argv += ["--hours", "3", "--max-iter", "5", "--pilot-iter", "3", "--jobs", "4"]
    tune.main(argv + ["--no-write", "--out", str(tmp_path / "sweeps")])
    store = tmp_path / "sweeps" / "diffusion" / "toy" / "ring_storage"
    record = json.loads((store / "sweep.json").read_text())
    assert record["pilot"]["top"] == {}  # no information at 3 it.
    assert "L_eff" in record["grid_note"]  # the bound-scaled grid


def test_sweep_survives_a_raising_candidate(monkeypatch, tmp_path, capsys):
    # 2026-12-01 D-330: a candidate whose run raises (here: an unknown --set key) is a failed row
    # and an unstable pilot run; the sweep goes on and still picks the good one
    _grid(monkeypatch, (1.2,), (0.73,), decaying=False)
    grid = consensus.sweep_grid

    def with_a_bad_one(*a, **kw):
        cands, note = grid(*a, **kw)
        return [{**cands[0], "kapa": 1.0}, *cands], note

    monkeypatch.setattr(consensus, "sweep_grid", with_a_bad_one)
    best = tune.sweep(_args(max_iter=300, out=tmp_path))
    assert best is not None and "kapa" not in best
    store = tmp_path / "consensus" / "toy" / "ring_storage"
    bad = pd.read_csv(store / "sweep.csv").iloc[0]
    assert bad.status == "failed" and bad.stop_reason == tune.ERROR
    if (store / "pilot.csv").exists():
        assert not pd.read_csv(store / "pilot.csv").stable.iloc[0]
    assert "ValueError" in capsys.readouterr().out


def test_sweep_stops_if_the_central_is_not_optimal(monkeypatch, tmp_path):
    # 2026-12-01 D-330: no optimum to tune against — stop before any candidate runs
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(
        tune, "ProcessPoolExecutor", ThreadPoolExecutor
    )  # _meta patchable
    monkeypatch.setattr(
        tune,
        "_meta",
        lambda argv: ({"stop_reason": "infeasible", "total_cost": None}, "c"),
    )
    with pytest.raises(SystemExit, match="not optimal \\(infeasible\\)"):
        tune.sweep(_args(out=tmp_path))
