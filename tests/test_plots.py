import pytest

# the [plot] extra; the cluster's venv has no kaleido (plots run locally)
pytest.importorskip("kaleido")

from energy_scheduling_benchmark import plots, tune  # noqa: E402
from energy_scheduling_benchmark.algorithms import admm, deed_admm  # noqa: E402
from energy_scheduling_benchmark.run import main as esb_run  # noqa: E402

from .test_tune import _args, _grid  # noqa: E402


def _written(folder, *names):
    """Each figure's HTML; its PDF only for a paper figure (2026-12-14 C14 D-581)."""
    for name in names:
        assert (folder / f"{name}.html").stat().st_size > 0, f"{name}.html"
        assert (folder / f"{name}.pdf").exists() == (name in plots.PAPER), f"{name}.pdf"


def test_sweep_plots(monkeypatch, tmp_path):
    # consensus: a stable, a pruned (tiny step) and a diverging (β > 2/λ_max) candidate + one
    # decaying; admm: 4 ρ; deed_admm: 2 β × 2 γ — all variants of the grid figure, failed/pruned
    # rows included
    _grid(monkeypatch, (1.2, 0.02), (0.73, 4.8))
    monkeypatch.setattr(admm, "SWEEP_CANDIDATES", 4)
    monkeypatch.setattr(deed_admm, "SWEEP_G", (1.0, 1.9))
    monkeypatch.setattr(deed_admm, "SWEEP_GAMMAS", 2)
    starts = ["2024-01-01 00:00", "2024-01-01 06:00"]
    algs = ("consensus", "admm", "deed_admm")
    for alg in algs:
        tune.sweep(_args(algorithm=alg, start=starts, max_iter=300, out=tmp_path))
    seen, lines, save = {}, {}, plots.save

    def spy(fig, path, *a, **kw):
        lines[path.name] = sorted(
            t.meta for t in fig.data if getattr(t, "mode", None) == "lines"
        )
        seen[path.parent.parent.parts[-3], path.name] = {t.meta for t in fig.data}
        save(fig, path, *a, **kw)

    monkeypatch.setattr(plots, "save", spy)
    monkeypatch.setattr(plots, "BATCH_NETWORKS", ("toy",))  # D-436: only batch networks
    # 2026-12-01 D-330: an empty trace.csv of a non-chosen candidate gets no curve, no crash
    store = tmp_path / "consensus" / "toy" / "ring_storage"
    table = plots.pd.read_csv(store / "sweep.csv")
    chosen = plots.chosen(plots.json.loads((store / "sweep.json").read_text()))
    other = table[(table.candidate != chosen) & table.folder.notna()].folder.iloc[0]
    (store / other / "trace.csv").write_text("")
    out = tmp_path / "figs"  # 2026-12-14 C15 D-596: the summary figures go to --out
    plots.main(["sweeps", str(tmp_path), "--out", str(out)])
    assert not (tmp_path / "plots").exists()
    for alg in algs:
        _written(
            tmp_path / alg / "toy" / "ring_storage" / "plots", "convergence", "grid"
        )
        record = plots.json.loads(
            (tmp_path / alg / "toy" / "ring_storage" / "sweep.json").read_text()
        )
        # D-159: every candidate that ran, the chosen set among them
        curves = seen[alg, "convergence"]
        assert plots.chosen(record) in curves and len(curves) > 1
    _written(out, "winners_convergence")
    # 2026-12-14 C14 D-583: no overview_<algorithm> (tuning shows the same chosen sets)
    assert not list((out).glob("overview_*"))
    # D-435: every algorithm's chosen set is in the winners figure (spy key = root's parts[-3])
    assert seen[tmp_path.parts[-3], "winners_convergence"] == set(algs)
    # 2026-12-08 D-442: one curve per sweep (its worst day) instead of one per tuning day
    _written(out, "winners_worst_day")
    assert lines["winners_worst_day"] == sorted(algs)
    _written(out, "winners_best_day")  # 2026-12-08 D-460
    assert lines["winners_best_day"] == sorted(algs)
    assert len(lines["winners_convergence"]) == len(starts) * len(algs)
    _written(out, "tuning")  # 2026-12-11 D-555
    # 2026-12-14 C14 D-589: every candidate's runs, HTML only
    _written(out, "tuning_all", "tuning_all_violin")


def test_rank_days_as_select():
    # 2026-12-08 D-443, D-460: solved first (by solved_at), then unsolved (by |gap|), a failed
    # day (no gap) last — the best day is the first, the worst the last
    nan = float("nan")
    days = plots.pd.DataFrame(
        {
            "day": ["b", "c", "failed", "a", "d"],
            "solved_at": [50, nan, nan, 10, nan],
            "gap": [0, -0.01, nan, 0, 0.002],
        }
    )
    assert list(plots.rank_days(days).day) == ["a", "b", "d", "c", "failed"]


def test_sweep_grid_of_an_unknown_algorithm(tmp_path):
    # 2026-12-02 D-338: other parameter names get the line plot vs. the first numeric one (was a
    # KeyError 'steps', which stopped esb-plot sweeps for every sweep)
    table = plots.pd.DataFrame(
        {
            "candidate": [0, 0, 1, 1],
            "flag": [True] * 4,  # not numeric: never the x axis
            "alpha": [0.1, 0.1, 1.0, 1.0],
            "day": ["2024-01-01 00:00", "2024-01-02 00:00"] * 2,
            "status": "ok",
            "iterations": [10, 12, 20, 22],
            "gap": [1e-4, 2e-4, 3e-4, 1e-4],
            "score": [1.0, 2.0, 3.0, 4.0],
        }
    )
    args = {"algorithm": "new", "network": "toy", "topology": "ring", "storage": True}
    record = {"chosen_candidate": 0, "args": args}
    plots.sweep_grid(tmp_path, table, record, plots.candidates(table, record))
    _written(tmp_path / "plots", "grid")


def test_candidates_status_and_chosen(monkeypatch, tmp_path):
    _grid(monkeypatch, (1.2, 0.05, 0.02), (0.73,), decaying=False)
    starts = ["2024-01-01 00:00", "2024-01-01 06:00", "2024-01-01 12:00"]
    best = tune.sweep(_args(start=starts, max_iter=300, jobs=1, out=tmp_path))
    store = tmp_path / "consensus" / "toy" / "ring_storage"
    table = plots.pd.read_csv(store / "sweep.csv")
    record = plots.json.loads((store / "sweep.json").read_text())
    cands = plots.candidates(table, record)
    # the same picture as test_tune's pruning test: candidate 0 wins, 1 and 2 are cut
    assert list(cands.status) == ["ok", "pruned", "pruned"]
    assert plots.chosen(record) == 0 and cands.kappa[0] == best["kappa"]
    assert cands.label[0].startswith("constant, kappa=")


def test_colors_per_algorithm():
    # 2026-12-01 D-333: every compared algorithm its own non-grey colour, dummy grey
    algs = [a for a in plots.ALGORITHMS if a not in ("central", "dummy")]
    colors = [plots.color(a) for a in algs]
    assert len(set(colors)) == len(algs) and "#7f7f7f" not in colors
    assert plots.color("dummy") == "#7f7f7f"


def test_run_plots(monkeypatch, tmp_path):
    figs, save = {}, plots.save

    def spy(fig, path, *a, **kw):
        figs[path.name] = fig
        save(fig, path, *a, **kw)

    monkeypatch.setattr(plots, "save", spy)
    # 2026-12-14 C14 D-580: only the DISPATCH cases are drawn — here the toy run's
    toy = "dispatch_toy_20240101_storage"
    monkeypatch.setattr(plots, "DISPATCH", (toy,))
    monkeypatch.setattr(plots, "PAPER", plots.PAPER | {toy})
    common = ["--network", "toy", "--topology", "complete", "--hours", "6"]
    common += ["--out", str(tmp_path)]
    for alg in ("central", "consensus", "admm", "dummy"):  # dummy: no trace.csv
        # admm gets one iteration (its trace is emptied below)
        one = ["--set", "max_iter=1"] if alg == "admm" else []
        esb_run([*common, "--algorithm", alg, *one])
    esb_run(
        [*common, "--algorithm", "consensus", "--loss-rate", "0.1"]
    )  # 2026-12-07 D-433
    # 2026-12-01 D-330: a run that never iterated leaves an empty trace.csv: no curve, no crash
    next(tmp_path.glob("toy/admm/*/trace.csv")).write_text("")
    plots.main(["runs", str(tmp_path)])
    # 2026-12-14 C14 D-583: no gap, effort, convergence_* (D-161)
    for name in ("gap", "effort", "convergence_toy_20240101_storage"):
        assert not (tmp_path / "plots" / f"{name}.html").exists()
    _written(
        tmp_path / "plots",
        "accuracy",
        "messages",
        "anytime",
        "feasibility",
        "loss",
        "quality",
        "loss_convergence",
        "storage",
        "days",
    )  # D-419, D-433, D-516, D-520; 2026-12-11 D-549: no anytime_messages, D-550, D-556, D-558; C17
    assert not (tmp_path / "plots" / "anytime_messages.pdf").exists()
    # 2026-12-11 D-548: iterations, messages, simulated time in one row
    titles = [a.title.text for a in figs["anytime"].select_xaxes()]
    assert titles == [
        "iteration",
        "messages sent (every hop)",
        "simulated time [hop delays]",
    ]
    # D-550: one point per lossless run with a gap, ● / ▼ by its sign, hollow = a bound broken
    points = [t for t in figs["feasibility"].data if t.x[0] is not None]
    assert sum(len(t.x) for t in points) == 3  # central and the lossy run are not drawn
    assert all(
        str(sym).split("-")[0] in ("circle", "triangle")
        for t in points
        for sym in t.marker.symbol
    )
    # 2026-12-08 D-439–D-441
    _written(
        tmp_path / "plots", "iterations", "sim_time", "wall_time", "balance", "scaling"
    )
    # 2026-12-09 D-515: no pass/fail figure
    assert not (tmp_path / "plots" / "failures.pdf").exists()
    # 2026-12-15 D-617: bars, a panel per network; "≤ 10⁻⁴" exactly where the median is at the floor
    for t in figs["accuracy"].data:
        assert [bool(s) for s in t.text] == [v <= 1e-4 for v in t.customdata]
    # the toy network's 4 bus agents, not its units; consensus on complete: ≥ 4 · 3 per iteration
    consensus = next(t for t in figs["scaling"].data if t.name == "consensus")
    assert list(consensus.x) == [4] and consensus.y[0] >= 12
    # 2026-12-08 D-461: the toy runs start 2024-01-01 (winter, storage); admm's trace is empty,
    # dummy has none, the lossy run is left out: one curve
    lines = [
        t.meta for t in figs["winners_day_winter_storage"].data if t.mode == "lines"
    ]
    assert lines == ["consensus"]
    # 2026-12-14 D-608: the run figure at the runs' 10⁻⁴ floor
    winners = figs["winners_day_winter_storage"]
    assert min(min(t.y) for t in winners.data if t.mode == "lines") >= 1e-4
    assert winners.layout.yaxis.ticktext[0] == "≤ " + plots._pow10(-4)
    # 2026-12-10 D-530–D-533: central + one panel per lossless complete run, ALGORITHMS order; the
    # bands from the network: wind (carrier onwind, pre-dispatched) → renewables, coal, battery
    _written(tmp_path / "plots", "dispatch_toy_20240101_storage")
    fig = figs["dispatch_toy_20240101_storage"]
    titles = [a.text for a in fig.layout.annotations]
    assert titles == [
        "central",
        "consensus",
        "ADMM (coordinator)",  # 2026-12-15 C19 D-631: the reference after the peers
        "dummy",
        "GW",
    ]  # 2026-12-14 D-604: one y title
    names = {t.name for t in fig.data}
    assert {"renewables", "lignite, coal", "storage", "demand"} <= names
    assert "wind" not in names


def test_anytime(monkeypatch, tmp_path):
    # 2026-12-09 D-516, D-519: median |gap| per budget; a stopped run keeps its last value, a run
    # before its first trace row (no schedule yet) counts as ∞
    import pandas as pd

    figs = {}
    monkeypatch.setattr(
        plots, "save", lambda fig, path, **kw: figs.setdefault(path.name, fig)
    )
    traces = {  # iterations → cost, central cost 1
        "stops": ([1, 2], [2.0, 1.5]),  # 100 %, then 50 % carried on
        "steady": (range(1, 11), [1.1] * 10),  # 10 %
        "late": (range(5, 11), [1.01] * 6),  # nothing before it. 5, then 1 %
    }
    for name, (it, cost) in traces.items():
        (tmp_path / name).mkdir()
        it = list(it)
        pd.DataFrame(
            {"iteration": it, "sim_time_s": [i / 100 for i in it], "cost": cost}
        ).to_csv(tmp_path / name / "trace.csv", index=False)
    rows = pd.DataFrame(
        {"algorithm": "admm", "central_cost": 1.0, "stop_reason": "converged",
         "run": [str(tmp_path / n) for n in traces], "iterations": [2, 10, 10],
         "messages_sent": [20, 100, 60], "loss_rate": 0.0}
    )  # fmt: skip
    plots.anytime(rows, tmp_path / "anytime")
    curve = figs["anytime"].data[0]  # the iterations panel
    y = dict(zip(curve.x, curve.y, strict=True))
    # it. 1: 100 / 10 / ∞ → 100; it. 2–4: 50 / 10 / ∞ → 50; it. 5 on: 50 / 10 / 1 → 10
    assert y[1] == pytest.approx(100) and y[10] == pytest.approx(10)
    assert pytest.approx(50) == [v for x, v in y.items() if 2 <= x < 5][0]
    # 2026-12-09 D-520: messages pro-rated (10 per iteration, "late" 6): 10 … 100 messages
    plots.anytime(rows, tmp_path / "msg", {"messages": "messages"})
    curve = figs["msg"].data[0]
    assert curve.x[0] == 10 and curve.x[-1] == 100
    assert curve.y[0] == pytest.approx(100) and curve.y[-1] == pytest.approx(10)
    # 2026-12-14 D-599: the time panel in hop delays (0.01 s each, lossless): 1 … 10
    curve = figs["anytime"].data[-1]
    assert figs["anytime"].layout.xaxis3.title.text == "simulated time [hop delays]"
    assert curve.x[0] == pytest.approx(1) and curve.x[-1] == pytest.approx(10)


def test_run_plots_skip_lossy_only(tmp_path, capsys):
    common = ["--network", "toy", "--hours", "6", "--out", str(tmp_path)]
    esb_run([*common, "--algorithm", "central"])
    esb_run([*common, "--algorithm", "dummy", "--loss-rate", "0.1"])
    plots.main(["runs", str(tmp_path)])
    assert "no lossless runs" in capsys.readouterr().out
    assert not (tmp_path / "plots").exists()  # no empty figures


def test_legend_on_first_curve_of_each_group():
    # a run missing in the first column (e.g. failed there) still gets its legend entry
    fig = plots.make_subplots(rows=2, cols=2)
    trace = plots.pd.DataFrame(
        {"iteration": [0, 1], "cost": [2.0, 1.0], "shortfall_mwh": [1.0, 0.0],
         "surplus_mwh": [0.0, 3.0]}
    )  # fmt: skip
    central = {"total_cost": 1.0, "surplus_mwh": 2.0}
    for group, col in (("a", 1), ("b", 2), ("a", 2)):
        plots.add_curves(fig, trace, central, 10.0, col, name=group, legendgroup=group,
                         line=dict(color="#000000"))  # fmt: skip
    shown = [t.legendgroup for t in fig.data if t.showlegend]
    assert shown == ["a", "b"]
    # 2026-12-09 D-497: shortfall + |surplus − central's|, % of the demand: (1 + 2), then 1 of 10
    assert list(fig.data[2].y) == pytest.approx([30.0, 10.0])


def test_gap_pct_edges():
    g = plots.gap_pct([0.0, 2.0, 1.0], 1.0)
    assert list(g) == [-100.0, 100.0, 0.0]
    assert plots.gap_pct([0.0], 0.0)[0] == 0.0  # renewables cover: equal costs, gap 0
    assert plots.np.isnan(plots.gap_pct([1.0], 0.0)[0])


def test_tick_text():
    # 2026-12-10 D-525: powers of ten as 10ⁿ (plotly's power format)
    assert [plots._pow10(k) for k in (-4, 0, 1, 2.9999999)] == [
        "10<sup>−4</sup>",
        "1",
        "10",
        "10<sup>3</sup>",
    ]


def test_loss_figure(monkeypatch, tmp_path):
    # 2026-12-07 D-426–D-433: gap under drop (a diverged run = ∞), resend time ÷ lossless in hops
    import pandas as pd

    figs = {}
    monkeypatch.setattr(
        plots, "save", lambda fig, path, **kw: figs.setdefault(path.name, fig)
    )
    run = dict(
        network="n",
        algorithm="admm",
        variant="",
        start="s",
        storage=True,
        topology="complete",
    )
    ok = dict(stop_reason="converged")
    rows = pd.DataFrame(
        [
            run | ok | dict(loss_rate=0.0, resend=False, gap_pct=0.1, sim_time_s=2.0),  # 200 hops
            run | ok | dict(loss_rate=0.01, resend=False, gap_pct=-0.2, sim_time_s=400.0),
            run | ok | dict(loss_rate=0.01, resend=False, gap_pct=0.4, sim_time_s=400.0),
            run | dict(loss_rate=0.01, resend=False, gap_pct=None, stop_reason="diverged", sim_time_s=None),
            run | ok | dict(loss_rate=0.01, resend=True, gap_pct=0.1, sim_time_s=300.0),
        ]
    )  # fmt: skip
    plots.loss(rows, tmp_path / "loss")
    t = {tr.meta: tr for tr in figs["loss"].data}
    # 2026-12-11 D-558: boxes on log₁₀; drop at 1 %: |gap| 0.2, 0.4, ∞ → ∞ one decade above 0.4
    gap = t["1 admm"]
    assert list(gap.x) == ["0 %", "1 %", "1 %", "1 %"]
    assert list(gap.y) == pytest.approx(
        [-1, plots.np.log10(0.2), plots.np.log10(0.4), 1]
    )
    y = figs["loss"].layout.yaxis
    assert list(y.tickvals) == [-1, 0, 1] and y.ticktext[-1] == "∞ diverged"
    # resend: 300 hops ÷ 200 hops; drop's median line, the diverged run has no time
    assert list(t["2 admm"].y) == pytest.approx([0, plots.np.log10(1.5)])
    assert list(t["2 drop"].y) == pytest.approx([0, plots.np.log10(2)])


def test_tuning_markers(monkeypatch, tmp_path):
    # 2026-12-14 C14 D-584: one marker per algorithm × network × topology at the median of the chosen
    # set's days, a bar over their range; equal on every topology → one ◆; failed = ∞; floor 1e-8 %
    import pandas as pd

    figs = {}
    monkeypatch.setattr(
        plots, "save", lambda fig, path, **kw: figs.setdefault(path.name, fig)
    )

    def sweep(alg, network, topology, gaps, status=None, tier=1):
        table = pd.DataFrame(
            {"candidate": [1] * len(gaps) + [0], "gap": [*gaps, 0.5],
             "status": [*(status or ["ok"] * len(gaps)), "ok"]}
        )  # fmt: skip
        args = {"algorithm": alg, "network": network, "topology": topology}
        return None, {"args": args, "chosen_candidate": 1, "tier": tier}, table, None

    same = [1e-9, 3e-9, 1e-8]  # |gap| 1e-7, 3e-7, 1e-6 %
    plots.tuning(
        [sweep("admm", "synthetic_50", "complete", same),
         sweep("admm", "synthetic_50", "ring", same),
         sweep("consensus", "synthetic_50", "complete", [1e-3, -1e-2, 1e-12]),
         sweep("consensus", "synthetic_50", "ring", [1e-3, None], ["ok", "failed"], tier=3),
         sweep("consensus", "toy", "ring", [0.5])],  # D-436: not a batch network
        tmp_path / "t",
    )  # fmt: skip
    fig = figs["t"]
    admm = next(t for t in fig.data if t.meta == "admm")
    assert list(admm.marker.symbol) == ["diamond"]
    assert list(admm.y) == pytest.approx([plots.np.log10(3e-7)])
    consensus = next(t for t in fig.data if t.meta == "consensus")
    # 2026-12-15 D-639: tier 3 (no candidate kept the balance) hollow
    assert list(consensus.marker.symbol) == ["circle", "triangle-up-open"]
    # complete: 0.1 %, 1 % and 1e-10 % at the 1e-8 floor → median 0.1 %, range 1e-8 … 1 %
    assert consensus.y[0] == pytest.approx(-1)
    assert consensus.error_y.arrayminus[0] == pytest.approx(7)
    assert consensus.error_y.array[0] == pytest.approx(1)
    # ring: 0.1 % and a failed run, ∞ one decade above the largest finite value (10⁰ → 10¹)
    assert consensus.y[1] == pytest.approx(0)  # the median of 10⁻¹ and the cap 10¹
    assert (
        consensus.error_y.array[1]
        == consensus.error_y.arrayminus[1]
        == pytest.approx(1)
    )
    assert fig.layout.yaxis.ticktext[0] == "≤ " + plots._pow10(-8)
    assert fig.layout.yaxis.ticktext[-1] == "∞ diverged"
    assert list(fig.layout.xaxis.ticktext) == ["SYN-50"]
    legend = [t.name for t in fig.data if t.x == (None,)]
    assert legend == [
        "consensus", "ADMM (coordinator)", "complete", "ring", "all topologies", "balance not kept (tier 3)",
    ]  # fmt: skip
    # D-639: an algorithm's legend entry filled, whatever its first point
    assert (
        next(
            t for t in fig.data if t.name == "consensus" and t.x == (None,)
        ).marker.symbol
        == "circle"
    )
    assert fig.layout.shapes[0].y0 == pytest.approx(plots.np.log10(plots.EPS * 100))


def test_tuning_all(monkeypatch, tmp_path):
    # 2026-12-14 C14 D-586–D-588: every candidate × day that ran (skipped left out, failed = ∞), as
    # markers (D-588) and as one violin per algorithm × network with the diverged runs counted (D-587)
    import pandas as pd

    figs = {}
    monkeypatch.setattr(
        plots, "save", lambda fig, path, **kw: figs.setdefault(path.name, fig)
    )
    table = pd.DataFrame(
        {"candidate": [0, 0, 1, 1, 2], "status": ["ok", "ok", "ok", "failed", "skipped"],
         "gap": [1e-3, 1e-2, 1e-4, None, None]}
    )  # fmt: skip
    args = {"algorithm": "consensus", "network": "synthetic_50", "topology": "ring"}
    sweeps = [(None, {"args": args, "chosen_candidate": 0}, table, None)]
    plots.tuning(sweeps, tmp_path / "chosen")
    plots.tuning(sweeps, tmp_path / "every", every=True)
    plots.tuning_violin(sweeps, tmp_path / "violin")
    chosen = next(t for t in figs["chosen"].data if t.meta == "consensus")
    every = next(t for t in figs["every"].data if t.meta == "consensus")
    # chosen: 0.1 % and 1 % → median 10^-0.5; every: 0.01 %, 0.1 %, 1 % and ∞ (cap 10¹) → median 10^-0.5
    assert chosen.y[0] == pytest.approx(-0.5)
    assert every.error_y.array[0] == pytest.approx(1.5)  # up to the cap
    assert every.error_y.arrayminus[0] == pytest.approx(1.5)  # down to 0.01 %
    (violin,) = [t for t in figs["violin"].data if t.type == "violin"]
    assert sorted(violin.y) == pytest.approx(
        [-2, -1, 0]
    )  # the finite runs, no skipped day
    assert violin.box.visible
    (bad,) = [t for t in figs["violin"].data if t.meta == "consensus diverged"]
    assert list(bad.text) == ["1"] and bad.y[0] == pytest.approx(1)
    assert figs["violin"].layout.yaxis.ticktext[-1] == "∞ diverged"


def test_loss_convergence(monkeypatch, tmp_path):
    # 2026-12-11 D-558: x in hop delays (lossless 0.01 s, lossy 1 s); 2026-12-14 D-607: no 0 % column,
    # the lossless median a grey line in both rows
    import pandas as pd

    figs = {}
    monkeypatch.setattr(
        plots, "save", lambda fig, path, **kw: figs.setdefault(path.name, fig)
    )
    runs = {"lossless": ([0.01, 0.02], 0.0), "drop": ([1.0, 2.0, 3.0], 0.05)}
    for name, (time, _) in runs.items():
        (tmp_path / name).mkdir()
        pd.DataFrame({"iteration": range(1, len(time) + 1), "sim_time_s": time,
                      "cost": [2.0] * len(time)}).to_csv(tmp_path / name / "trace.csv", index=False)  # fmt: skip
    rows = pd.DataFrame(
        {"algorithm": "admm", "topology": "complete", "central_cost": 1.0, "resend": False,
         "stop_reason": "converged", "run": [str(tmp_path / n) for n in runs],
         "loss_rate": [r for _, r in runs.values()]}
    )  # fmt: skip
    plots.loss_convergence(rows, tmp_path / "lc")
    lines = figs["lc"].data
    # one column (5 %): drop row = grey lossless, then the drop run; resend row = grey lossless only
    assert [(t.xaxis, t.yaxis, t.name) for t in lines] == [
        ("x", "y", "lossless"),
        ("x", "y", "ADMM (coordinator)"),
        ("x2", "y2", "lossless"),
    ]
    assert [t.showlegend for t in lines] == [True, True, False]
    assert lines[0].line.color == "#bbbbbb"
    assert lines[0].x[0] == pytest.approx(1) and lines[0].x[-1] == pytest.approx(3)
    assert lines[1].y[-1] == pytest.approx(100)  # |gap| 100 %


def test_bars_merge_equal_rows(monkeypatch, tmp_path):
    # 2026-12-14 D-606, 2026-12-15 D-617: algorithms with the same value in every cell share one grey
    # block, named by all of them
    import pandas as pd

    figs = {}
    monkeypatch.setattr(
        plots, "save", lambda fig, path, **kw: figs.setdefault(path.name, fig)
    )
    v = pd.Series(
        [5.0, 7.0, 9.0, 7.0, 9.0, 7.0, 9.0],
        index=pd.MultiIndex.from_tuples(
            [("admm", "n", "ring")]
            + [(a, "n", tp) for a in ("diffusion", "exact_diffusion", "dpd_tv") for tp in ("complete", "ring")],
            names=["algorithm", "network", "topology"],
        ),
    )  # fmt: skip
    plots.bars(v, tmp_path / "m", "messages", merge=True)
    bar = figs["m"].data[0]
    assert (
        list(bar.y[0])
        == ["diffusion<br>exact diffusion<br>DPD-TV"] * 2 + ["ADMM (coordinator)"] * 2
    )
    assert list(bar.y[1]) == ["complete", "ring"] * 2
    assert list(bar.marker.color) == ["#999", "#999", "#000000", "#000000"]


def test_quality_budget_line(monkeypatch, tmp_path):
    # 2026-12-14 D-605: the runs that used up their iteration budget — a dotted line at their simulated time
    import pandas as pd

    figs = {}
    monkeypatch.setattr(
        plots, "save", lambda fig, path, **kw: figs.setdefault(path.name, fig)
    )
    rows = pd.DataFrame(
        {"network": "n", "algorithm": ["admm", "consensus"], "gap_pct": [0.1, 1.0],
         "stop_reason": ["converged", "max_iter"], "iterations": [30, 10000],
         "sim_time_s": [0.6, 100.0], "loss_rate": 0.0}
    )  # fmt: skip
    plots.quality(rows, tmp_path / "q")
    (line,) = figs["q"].layout.shapes
    assert line.y0 == pytest.approx(4)  # 100 s ÷ 0.01 s = 10⁴ hop delays, on log₁₀
    assert figs["q"].layout.annotations[0].text == "budget: 10 000 iterations"


def test_storage_figure(monkeypatch, tmp_path):
    # 2026-12-15 plan C17 D-618–D-623: per algorithm "no storage" (light) / "storage" bars, median |gap| (floor
    # text) in the first panel group, runs with a broken unit or storage bound in the second
    import pandas as pd

    figs = {}
    monkeypatch.setattr(
        plots, "save", lambda fig, path, **kw: figs.setdefault(path.name, fig)
    )
    rows = pd.DataFrame(
        {"network": "n", "algorithm": ["admm", "admm", "deed_admm", "deed_admm"],
         "storage": [False, True, False, True], "gap_pct": [0.01, 0.02, 1e-6, 0.5],
         "stop_reason": "converged", "limit_violation_mw": [0.0, 0.0, 2.0, 0.0],
         "soc_violation_mwh": [0.0, 0.0, 0.0, 0.5]}
    )  # fmt: skip
    plots.storage_bars(rows, tmp_path / "s")
    gap, count = figs["s"].data
    # 2026-12-15 C19 D-631: ADMM, the reference, last
    assert list(gap.y[0]) == ["DEED-ADMM"] * 2 + ["ADMM (coordinator)"] * 2
    assert list(gap.y[1]) == ["no storage", "storage"] * 2
    assert list(gap.marker.opacity) == [0.4, 1.0, 0.4, 1.0]
    assert [bool(t) for t in gap.text] == [
        True,
        False,
        False,
        False,
    ]  # 1e-6 % at the floor
    # a unit bound without storage, a storage bound with it
    assert list(count.x) == [1, 1, 0, 0]


def test_standard_days(monkeypatch, tmp_path):
    # 2026-12-15 plan C18 D-624–D-629: a line per algorithm over the days in season order (winter before summer,
    # whatever the input order), the tick = season, date, renewable share; median over the runs, failed = ∞
    import json

    import pandas as pd

    figs = {}
    monkeypatch.setattr(
        plots, "save", lambda fig, path, **kw: figs.setdefault(path.name, fig)
    )
    for d, re_ in (("jun", 30.0), ("jan", 20.0)):
        (tmp_path / d).mkdir()
        (tmp_path / d / "meta.json").write_text(
            json.dumps({"renewable_available_mwh": re_, "demand_mwh": 100.0})
        )
    rows = pd.DataFrame(
        {"network": "n", "algorithm": "admm",
         "start": ["2025-06-13T00:00"] * 2 + ["2025-01-14T00:00"] * 3,
         "central_run": [str(tmp_path / "jun")] * 2 + [str(tmp_path / "jan")] * 3,
         "gap_pct": [0.1, -0.3, 1e-6, 1e-6, None],
         "stop_reason": ["converged"] * 4 + ["error"]}
    )  # fmt: skip
    plots.standard_days(rows, tmp_path / "d")
    (line,) = figs["d"].data
    assert list(line.x) == ["winter 14 Jan<br>20% RE", "summer 13 Jun<br>30% RE"]
    # January: the median of 1e-6, 1e-6, ∞ = the floor 10⁻⁴; June: median |gap| 0.2 %
    assert list(line.customdata) == [1e-6, 0.2]
    assert list(line.y) == [-4, pytest.approx(-0.699, abs=1e-3)]


def test_network_maps(monkeypatch, tmp_path):
    # 2026-12-11 D-544–D-547, D-551: one panel per batch network, every bus drawn once, SYN-50 schematic
    figs = {}
    monkeypatch.setattr(
        plots, "save", lambda fig, path, **kw: figs.setdefault(path.name, fig)
    )
    plots.main(["networks", str(tmp_path)])
    # 2026-12-14 plan C16 D-612, D-613: Table 2 next to the maps; no runs under ROOT → the run columns "–"
    import pandas as pd

    table = pd.read_csv(
        tmp_path / "plots" / "networks_table.csv", index_col=0, dtype=str
    )
    assert list(table.columns) == [
        "SYN-50",
        "NI-67",
        "DE-100",
    ]  # D-616: a column per network
    assert list(table.loc["agents"]) == ["50", "67", "100"]
    assert list(table.loc["grid edges"]) == ["75", "79", "197"]
    assert set(table.loc["peak load (GW)"]) == {"–"}
    fig = figs["networks"]
    titles = [a.text for a in fig.layout.annotations]
    assert titles[:3] == ["SYN-50 (schematic)", "NI-67", "DE-100"]
    # D-553: the legend = one line of text after the titles, every band of the pies in it
    assert len(titles) == 4 and not fig.layout.showlegend
    # the hover markers: every bus once
    buses = {t.xaxis: len(t.x) for t in fig.data if t.mode == "markers"}
    assert buses == {"x": 50, "x2": 67, "x3": 100}
    # D-551: a pie per bus — one filled trace per band and panel, closed wedges (centre … centre, gap)
    pies = [t for t in fig.data if t.fill == "toself"]
    assert {t.name for t in pies} <= set(plots.BANDS) | {"no units"}
    assert "renewables" in {t.name for t in pies}
    assert all(f"</span> {t.name}" in titles[3] for t in pies)
    for t in pies:
        assert t.x[-1] is None
        wedge = []
        for x in t.x:
            if x is not None:
                wedge.append(x)
                continue
            assert wedge[0] == wedge[-1] and len(wedge) >= 4
            wedge = []


def test_networks_table_from_central_runs(monkeypatch, tmp_path):
    # 2026-12-14 plan C16 D-613, D-614: peak, demand and C* over the central runs' days; the .tex escaped
    import pandas as pd
    from mango_energy_environments import LOAD, load_network

    from energy_scheduling_benchmark import datasets

    net = load_network(datasets.prepared_path("synthetic_50"))
    day = [str(net.time_index[0]), str(net.time_index[24])]
    runs = pd.DataFrame(
        {"network": "synthetic_50", "algorithm": ["central", "central", "central", "consensus"],
         "start": [day[0], day[1], day[0], day[0]], "hours": 24, "storage": [False, False, True, True],
         "demand_mwh": [100e3, 200e3, 100e3, 1.0], "total_cost": [1e6, 2e6, 3e6, 0.0]}
    )  # fmt: skip
    monkeypatch.setattr(plots, "load_runs", lambda root: runs)
    plots.networks_table(tmp_path, tmp_path)
    syn = pd.read_csv(tmp_path / "networks_table.csv", index_col=0, dtype=str)["SYN-50"]
    load = sum(c.p_max for c in net.components.values() if c.kind == LOAD)
    assert float(syn["peak load (GW)"]) == pytest.approx(
        load[:48].max() / 1e3, abs=0.05
    )
    assert (
        syn["demand per day (GWh)"] == "100.0–200.0"
    )  # the consensus run is not central
    assert (syn["C* without storage (M€)"], syn["C* with storage (M€)"]) == (
        "1.00–2.00",
        "3.00–3.00",
    )
    tex = (tmp_path / "networks_table.tex").read_text()
    assert r"\toprule" in tex and r"$C^\ast$" in tex and r"(M\texteuro{})" in tex
    assert "100.0--200.0" in tex and "–" not in tex
