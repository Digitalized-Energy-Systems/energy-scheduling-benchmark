from energy_scheduling_benchmark.compare import compare, load_runs, main
from energy_scheduling_benchmark.run import main as esb_run


def test_compare_pairs_runs_with_central(tmp_path, capsys):
    common = ["--network", "toy", "--topology", "complete", "--out", str(tmp_path)]
    esb_run([*common, "--algorithm", "central", "--hours", "24"])
    esb_run([*common, "--algorithm", "dummy", "--hours", "24"])
    esb_run([*common, "--algorithm", "dummy", "--hours", "6"])  # no central for 6 h
    # same central on another topology (esb-run's default grid): one setting, not "missing"
    grid = ["--network", "toy", "--out", str(tmp_path), "--hours", "24"]
    esb_run([*grid, "--algorithm", "central"])

    rows, missing = compare(load_runs(tmp_path))
    assert len(rows) == 1  # the 24 h dummy; the 6 h one is skipped
    assert set(rows.variant) == {""}
    row = rows.iloc[0]
    assert row.start == "2024-01-01 00:00:00" and row.hours == 24
    assert row.gap_pct == (row.total_cost / row.central_cost - 1) * 100
    assert (
        row.gap_pct >= -1e-6
    )  # dummy cannot beat the optimum (up to Clarabel's ~1e-8 rel.)
    assert any("no central run" in m and "6h" in m for m in missing)
    assert any(
        m.startswith("toy central any_loss0_seed0:") and " 6 h " in m for m in missing
    )
    assert not any("central grid" in m or "central complete" in m for m in missing)

    capsys.readouterr()
    main(["--root", str(tmp_path)])
    out = capsys.readouterr()
    assert "| toy | dummy |" in out.out and "missing:" in out.err
    assert (tmp_path / "compare.csv").read_text().startswith("network,algorithm,")


def test_solved_rule(tmp_path):
    # 2026-12-01 D-321: a negative gap from unserved demand is not solved; solved_at from trace.csv
    import pandas as pd

    from energy_scheduling_benchmark.compare import compare

    window = dict(network="n", start="s", hours=24, storage=True, grid_exchange=False)
    setting = dict(variant="", topology="grid", loss_rate=0.0, seed=0, iterations=3)
    run = lambda alg, cost, short, folder, stop="max_iter": {  # noqa: E731
        **window, **setting, "algorithm": alg, "total_cost": cost, "shortfall_mwh": short,
        "surplus_mwh": 0.0, "demand_mwh": 100.0, "run": str(tmp_path / folder),
        "stop_reason": stop, "limit_violation_mw": 0.0, "soc_violation_mwh": 0.0,
    }  # fmt: skip
    (tmp_path / "traced").mkdir()
    pd.DataFrame(
        {"iteration": [1, 2, 3], "cost": [120.0, 100.0, 100.0],
         "shortfall_mwh": [0.0, 0.0, 0.0], "surplus_mwh": [0.0, 0.0, 0.0]}
    ).to_csv(tmp_path / "traced" / "trace.csv", index=False)  # fmt: skip
    runs = pd.DataFrame(
        [
            run("central", 100.0, 0.0, "c"),
            run("cheap", 90.0, 5.0, "x"),  # −10 %, 5 % of the demand unserved
            run("traced", 100.0, 0.0, "traced"),
            run(
                "off_at_end", 100.0, 5.0, "traced"
            ),  # its trace is fine, its result is not
            run(
                "failed", 100.0, 0.0, "f", stop="stalled"
            ),  # values fine, the run failed
        ]
    )
    runs.loc[len(runs)] = run("off_limits", 100.0, 0.0, "l") | {
        "limit_violation_mw": 0.5
    }
    # 2026-12-08 D-440: a window where central spills 4 MWh; the run spills 1 → 3 % off
    s2 = {"start": "s2"}
    runs.loc[len(runs)] = run("central", 100.0, 0.0, "c2") | s2 | {"surplus_mwh": 4.0}
    runs.loc[len(runs)] = run("spills", 100.0, 0.0, "y") | s2 | {"surplus_mwh": 1.0}
    rows = compare(runs)[0].set_index("algorithm")
    assert rows.imbalance_pct[["cheap", "traced", "spills"]].tolist() == [5.0, 0.0, 3.0]
    assert rows.loc["cheap"].gap_pct < 0 and not rows.loc["cheap"].solved
    assert rows.loc["traced"].solved and rows.loc["traced"].solved_at == 2
    assert not rows.loc["off_at_end"].solved
    assert not rows.loc["failed"].solved
    assert pd.isna(rows.loc["failed"].gap_pct)  # 2026-12-11 D-564: no cost
    assert not rows.loc["off_limits"].solved  # 2026-12-01 D-325: outside a unit limit
    # 2026-12-07 D-421: only the limit keeps it unsolved; a wrong cost is no limit-only miss
    assert rows.limit_only.to_dict() == {
        "cheap": False, "traced": False, "off_at_end": False, "failed": False, "off_limits": True,
        "spills": False,
    }  # fmt: skip
