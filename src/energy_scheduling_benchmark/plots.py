"""esb-plot: figures from sweep records and benchmark runs (plan B4, D-157–D-163).

Every figure is written twice, ``<name>.html`` (interactive; plotly.js from the CDN) and
``<name>.pdf`` (kaleido + a Chrome: ``plotly_get_chrome`` installs one), next to its data. Needs
the optional extra ``[plot]``. Convergence curves run over iteration (D-162); gap per iteration =
trace ``cost`` / central ``total_cost`` − 1 (D-152), drawn as |gap| on a log axis — plotly has no
symlog — with the sign at the end marker (filled = above the optimum, open = below). The trace
cost is the units' cost only: in ``--grid-exchange`` runs the import added after the run is in
``total_cost`` (the gap bars) but not in the curve, so the curve can end below its bar.

Usage::

    esb-plot sweeps [ROOT]   # every sweep.json under ROOT (default outputs/sweeps) → <sweep>/plots/
                             # + ROOT/plots/overview_<algorithm>, winners_convergence,
                             #   winners_worst_day, winners_best_day
    esb-plot runs [ROOT]     # esb-run folders under ROOT (default outputs) → ROOT/plots/

``runs`` also draws the paper figures of plan C4 (D-419–D-425): ``accuracy`` and ``messages``
(heatmaps algorithm × network/topology) and ``profiles`` (Dolan–Moré performance profiles); and of
plan C5 (D-426–D-433): ``loss`` (gap under drop, time under resend vs. loss rate); the heatmaps
``iterations``, ``sim_time``, ``wall_time`` and ``balance`` and the ``scaling`` figure (messages per
iteration vs. bus agents) (D-439–D-441); ``winners_day_<season>_[no]storage`` (every algorithm's
tuned run per season, D-461); ``failures`` (how each run ends, plan C8, D-489–D-491). Every other
run figure is lossless only (D-410).
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from mango_energy_environments import load_network
from plotly.subplots import make_subplots

from . import datasets
from .algorithms import ALGORITHMS
from .compare import FAILED, WINDOW, compare, load_runs
from .datasets import BATCH_NETWORKS
from .tune import EPS, read_trace
from .world import hop_delay, topology_graph

# 2026-12-01 D-333: colour-blind safe, one per algorithm in ALGORITHMS order (a new one gets the next);
# dummy (a test baseline) keeps the grey fallback
_ALGS = [a for a in ALGORITHMS if a not in ("central", "dummy")]
COLORS = dict(zip(_ALGS, px.colors.qualitative.Safe, strict=False))
#: chosen set + this many best others in a sweep's PDF convergence figure (D-159)
PDF_BEST = 5


def color(algorithm: str) -> str:
    return COLORS.get(algorithm, "#7f7f7f")


#: sweep.csv columns that are not candidate parameters (esb-tune, D-148)
RESULT = {"candidate", "day", "status", "stop_reason", "iterations", "total_cost", "gap",
          "score", "sim_time_s", "wall_time_s", "folder",
          "solved_at", "imbalance"}  # fmt: skip  # 2026-11-23 D-196


def save(
    fig: go.Figure, path: Path, width=1000, height=600, pdf_only=None, pdf_layout=None
) -> None:
    """``<path>.html`` + ``<path>.pdf``; *pdf_only*: the trace ``meta`` values the PDF keeps;
    *pdf_layout*: a layout update for the PDF only (2026-12-09 D-494)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.update_layout(template="plotly_white")
    fig.write_html(path.with_suffix(".html"), include_plotlyjs="cdn")
    if pdf_only is not None:
        fig.data = [t for t in fig.data if t.meta in pdf_only]
    if pdf_layout:
        fig.update_layout(pdf_layout)
    fig.write_image(path.with_suffix(".pdf"), width=width, height=height)


def gap_pct(cost, central_cost: float):
    """Relative gap in % (0 when equal, as ``tune.gap``; NaN when central costs 0)."""
    cost = np.asarray(cost, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(cost == central_cost, 0.0, (cost / central_cost - 1) * 100)
    return np.where(np.isfinite(g), g, np.nan)


def add_curves(
    fig, trace: pd.DataFrame, central: dict, demand_mwh: float, col: int, **line
) -> None:
    """|gap| (row 1) and imbalance (row 2) vs. iteration of one run into column *col*; *central* =
    the central run's ``total_cost`` and ``surplus_mwh``."""
    # float32: half the HTML size (a 32-candidate sweep at full resolution ~9 MB with float64)
    g = gap_pct(trace["cost"], central["total_cost"]).astype(np.float32)
    # 2026-12-09 D-497: the solved rule's imbalance (D-468), not the raw MWh (floor = the surplus)
    off = trace.shortfall_mwh + (trace.surplus_mwh - central["surplus_mwh"]).abs()
    imbalance = (off / demand_mwh * 100).to_numpy(np.float32)
    # the end point as its own marker: size-0 markers on every point bloated the PDF (9.8 MB)
    symbol = "circle" if g[-1] >= 0 else "circle-open"
    end = dict(
        mode="markers", marker=dict(symbol=symbol, size=8, color=line["line"]["color"])
    )
    # legend on the group's first curve: a run missing in the first column keeps its label
    first = line["legendgroup"] not in {t.legendgroup for t in fig.data}
    for row, y in ((1, np.abs(g)), (2, imbalance)):
        fig.add_trace(
            go.Scatter(
                x=trace["iteration"], y=y, mode="lines", showlegend=row == 1 and first,
                customdata=g, hovertemplate="%{y:.4g}<br>gap %{customdata:+.4g} %", **line,
            ),
            row=row, col=col,
        )  # fmt: skip
        args = {k: v for k, v in line.items() if k != "line"}
        fig.add_trace(
            go.Scatter(
                x=trace["iteration"].iloc[-1:],
                y=y[-1:],
                showlegend=False,
                **end,
                **args,
            ),
            row=row,
            col=col,
        )


def convergence_layout(fig) -> None:
    fig.update_yaxes(type="log", exponentformat="power")
    fig.update_yaxes(title_text="|gap| [%]", row=1, col=1)
    fig.update_yaxes(title_text="imbalance [% of demand]", row=2, col=1)  # D-497
    fig.update_xaxes(title_text="iteration", row=2)  # D-162
    fig.add_hline(y=EPS * 100, line_dash="dot", line_color="#555", line_width=1)


# ── sweeps ────────────────────────────────────────────────────────────────────────────────────


def candidates(table: pd.DataFrame, record: dict) -> pd.DataFrame:
    """One row per candidate: its parameters, ``label``, ``status`` (ok / failed / pruned),
    ``key`` (its worst window's score, as esb-tune, None unless ok on every day)."""
    # a variant's own parameters (κ, γ) come after the result fields when an earlier variant
    # lacks them (pandas column order = first row's keys)
    params = [c for c in table.columns if c not in RESULT]
    rows = []
    for i, runs in table.groupby("candidate"):
        first = runs.iloc[0]
        values = {p: first[p] for p in params if pd.notna(first[p])}
        status = (
            "failed" if (runs.status == "failed").any()
            else "pruned" if (runs.status == "skipped").any() else "ok"
        )  # fmt: skip
        key = None
        if status == "ok":
            key = runs.score.max()
        label = ", ".join(
            f"{v}"
            if p == "steps"
            else f"{p}={v:.4g}"
            if isinstance(v, float)
            else f"{p}={v}"
            for p, v in values.items()
            if p != "agent_scale"
        )
        rows.append(
            {"candidate": i, **values, "label": label, "status": status, "key": key}
        )
    return pd.DataFrame(rows).set_index("candidate", drop=False)


def chosen(record: dict) -> int | None:
    """Index of the set esb-tune picked (2026-11-18 D-182)."""
    return record["chosen_candidate"]


def sweep_convergence(store: Path, table: pd.DataFrame, record: dict, cands) -> None:
    """D-159: HTML every candidate that ran (failed dashed), PDF chosen + the PDF_BEST best."""
    days = list(record["central"])
    best = chosen(record)
    fig = make_subplots(
        rows=2, cols=len(days), shared_xaxes=True, column_titles=[d[:10] for d in days],
        vertical_spacing=0.06, horizontal_spacing=0.03,
    )  # fmt: skip
    colors = px.colors.qualitative.Dark24
    # D-497: each day's central cost, demand and surplus (its run's meta.json), the solved rule's
    central = {}
    for d, c in record["central"].items():
        meta = json.loads((store / c["folder"] / "meta.json").read_text())
        central[d] = c | {"surplus_mwh": meta["imbalance"]["surplus_mwh"]}
    for _, r in table[table.status != "skipped"].iterrows():
        c = cands.loc[r.candidate]
        # 2026-12-01 D-330: a run that raised has no folder, one that never iterated an empty trace
        trace = (
            None if pd.isna(r.folder) else read_trace(store / r.folder / "trace.csv")
        )
        if trace is None:
            continue
        add_curves(
            fig, trace, central[r.day], central[r.day]["demand_mwh"], days.index(r.day) + 1,
            name=f"{'★ ' if r.candidate == best else ''}{c.label}",
            legendgroup=str(r.candidate),
            line=dict(
                color=colors[r.candidate % len(colors)],
                width=3 if r.candidate == best else 1,
                dash="dash" if c.status == "failed" else "solid",
            ),
            meta=int(r.candidate),
        )  # fmt: skip
    a = record["args"]
    fig.update_layout(
        title=f"{a['algorithm']} sweep — {a['network']}, {a['topology']}, "
        f"{'' if a['storage'] else 'no '}storage"
    )
    convergence_layout(fig)
    ranked = sorted(cands.key.dropna().items(), key=lambda ik: (ik[1], ik[0]))
    keep = {i for i, _ in ranked[: PDF_BEST + 1]} | (
        {best} if best is not None else set()
    )
    save(fig, store / "plots" / "convergence", 1400, 700, pdf_only=keep)


def sweep_grid(store: Path, table: pd.DataFrame, record: dict, cands) -> None:
    """D-160: consensus = heatmap of the worst-window score per step variant; admm = per day
    iterations and gap vs. ρ; deed_admm = the same vs. γ, one column per β (D-180, D-185);
    diffusion and exact diffusion = the same vs. μ (S8a, S8b); any other algorithm = the same vs.
    its first numeric parameter (D-338). Pruned days have no point."""
    best = chosen(record)
    if "steps" not in cands:  # 2026-12-02 D-338: the heatmap is consensus's only
        # shortcut: diffusion's ηα and μ_IS variants share one column; split them if the
        # thesis figure needs it
        x = next(
            c
            for c in ("rho", "mu", "gamma", *cands.columns[1:])
            if c in cands and cands[c].dtype.kind in "fi"
        )
        xname = {"rho": "ρ", "mu": "μ", "gamma": "γ"}.get(x, x)
        betas = sorted(cands.beta.unique()) if "beta" in cands else [None]
        ok = table[table.status == "ok"].sort_values(x)
        days = sorted(ok.day.str[:10].unique())
        fig = make_subplots(
            rows=2, cols=len(betas), shared_xaxes=True, vertical_spacing=0.06,
            column_titles=None if betas == [None] else [f"β = {b:.4g}" for b in betas],
        )  # fmt: skip
        for col, b in enumerate(betas, 1):
            sub = ok if b is None else ok[ok.beta == b]
            for day, runs in sub.groupby(sub.day.str[:10]):
                for row, y in ((1, runs.iterations), (2, runs.gap * 100)):
                    fig.add_trace(
                        go.Scatter(x=runs[x], y=y, name=day, legendgroup=day,
                                   mode="lines+markers", showlegend=row == 1 and col == 1,
                                   line_color=px.colors.qualitative.Plotly[days.index(day)]),
                        row=row, col=col,
                    )  # fmt: skip
        if best is not None:  # the chosen ρ / γ, in the chosen β's column
            c = 1 if betas == [None] else betas.index(cands.loc[best, "beta"]) + 1
            fig.add_vline(x=cands.loc[best, x], line_dash="dot", col=c)
        fig.update_xaxes(type="log")
        fig.update_xaxes(title_text=xname, row=2)
        fig.update_yaxes(title_text="iterations", type="log", row=1, col=1)
        fig.update_yaxes(type="log", row=1)
        fig.update_yaxes(title_text="gap [%]", row=2, col=1)
    else:
        panels = []  # (title, candidates, x column, x title, y column)
        for steps, cs in cands.groupby("steps"):
            if steps == "constant":
                cs = cs.assign(beta=cs.kappa * cs.gamma)
                panels.append(("constant", cs, "beta", "β = κγ", "kappa"))
            else:
                for e, ce in cs.groupby("alpha_exp"):
                    panels.append(
                        (f"decaying, α exp {e:g}", ce, "beta0", "β₀", "alpha0")
                    )
        fig = make_subplots(
            rows=1, cols=len(panels), subplot_titles=[p[0] for p in panels],
            horizontal_spacing=0.08,
        )  # fmt: skip
        gaps = (
            table.dropna(subset=["gap"])
            .groupby("candidate")
            .apply(
                lambda r: "<br>".join(f"{d}: {g:+.3%}" for d, g in zip(r.day, r.gap)),
                include_groups=False,
            )
        )
        mark = {"failed": "×", "pruned": "·", "ok": ""}
        for col, (_, cs, x, xtitle, y) in enumerate(panels, 1):
            z = np.log10(cs.key.astype(float))
            text = [
                "★" if i == best else mark[s] for i, s in zip(cs.candidate, cs.status)
            ]
            fig.add_trace(
                go.Heatmap(
                    x=[f"{v:.3g}" for v in cs[x]], y=[f"{v:.3g}" for v in cs[y]],
                    z=z, text=text, texttemplate="%{text}", textfont_size=18,
                    customdata=[gaps.get(i, "") for i in cs.candidate],
                    hovertemplate="%{customdata}<extra>log10 score %{z:.2f}</extra>",
                    coloraxis="coloraxis",
                ),
                row=1, col=col,
            )  # fmt: skip
            fig.update_xaxes(title_text=xtitle, type="category", row=1, col=col)
            fig.update_yaxes(title_text=y, type="category", row=1, col=col)
        fig.update_layout(
            coloraxis=dict(colorscale="Viridis_r", colorbar_title="log10 score")
        )
    a = record["args"]
    fig.update_layout(
        title=f"{a['algorithm']} sweep result — {a['network']}, {a['topology']}, "
        f"{'' if a['storage'] else 'no '}storage "
        + (
            f"(dotted: chosen {xname})"
            if "steps" not in cands
            else "(★ chosen, × failed, · pruned)"
        )
    )
    save(fig, store / "plots" / "grid", width=1100, height=550)


def overview(root: Path, summary: pd.DataFrame) -> None:
    """D-160: per algorithm, the chosen set's mean tuning-day gap per network × topology;
    2026-12-09 D-496: colour log₁₀ |gap| clipped at 1e-4 % (a ±max scale made 4e-7 % look large),
    text the signed gap, batch networks only (as D-436)."""
    summary = summary[summary.network.isin(BATCH_NETWORKS)]
    for alg, s in summary.groupby("algorithm"):
        gap = (
            s.pivot_table(
                index="network", columns=["storage", "topology"], values="gap_pct",
                dropna=False,
            ).rename(columns={True: "storage", False: "no storage"}, level=0)
            .pipe(lambda p: p.set_axis([f"{a} {b}" for a, b in p.columns], axis=1))
        )  # fmt: skip
        fig = px.imshow(
            np.log10(gap.abs().clip(lower=1e-4)), color_continuous_scale="Blues",
            range_color=(-4, 2), aspect="auto", labels={"color": "log₁₀ |gap| [%]"},
        )  # fmt: skip
        fig.update_traces(
            text=gap.map(lambda v: "" if pd.isna(v) else f"{v:.3g}").to_numpy(),
            texttemplate="%{text}",
        )
        fig.update_layout(
            title=f"{alg} sweeps — chosen set, mean 24 h gap on the tuning days"
        )
        save(fig, root / "plots" / f"overview_{alg}", width=900, height=500)


def rank_days(days: pd.DataFrame) -> pd.DataFrame:
    """2026-12-08 D-443, D-460: a set's tuning days (sweep.csv rows), best first: solved before
    unsolved, as ``tune.select``; among solved days by ``solved_at``, among unsolved ones by |gap|
    (what the winners figures show; select's tiers also weigh the imbalance); a failed day (no
    gap) last."""
    k = days.solved_at.fillna(days.gap.abs())
    return days.assign(unsolved=days.solved_at.isna(), k=k).sort_values(
        ["unsolved", "k"]
    )


def _winners(curves: list[dict], title: str, path: Path) -> None:
    """D-435–D-438: |gap| vs. iteration of *curves* (network, col, algorithm, trace, central_cost,
    solved_at, hover) in one figure, rows = network, columns = *col*, ◆ = solved (gap and
    imbalance, D-195). Each curve is the worst |gap| per log-spaced bin (~400 points)."""
    if not curves:
        return
    algs = list(ALGORITHMS)
    curves.sort(key=lambda c: algs.index(c["algorithm"]))  # legend order
    present = {c["network"] for c in curves}
    nets = [n for n in BATCH_NETWORKS if n in present] + sorted(
        present - set(BATCH_NETWORKS)
    )
    cols = sorted({c["col"] for c in curves})
    fig = make_subplots(
        rows=len(nets), cols=len(cols), shared_xaxes=True, shared_yaxes=True,
        row_titles=nets, column_titles=cols, vertical_spacing=0.05, horizontal_spacing=0.03,
    )  # fmt: skip
    shown = set()
    for c in curves:
        alg, it = c["algorithm"], c["trace"]["iteration"].to_numpy()
        rc = dict(row=nets.index(c["network"]) + 1, col=cols.index(c["col"]) + 1)
        g = np.abs(gap_pct(c["trace"]["cost"], c["central_cost"]))
        # 2026-12-08 D-437: the upper envelope keeps oscillations visible at 1 MB instead of 30
        idx = np.unique(np.geomspace(1, len(g), 400).astype(int) - 1)
        fig.add_trace(
            go.Scatter(
                x=it[idx], y=np.fmax.reduceat(g, idx), mode="lines", name=alg, legendgroup=alg,
                showlegend=alg not in shown, meta=alg,
                line=dict(color=color(alg), dash=DASHES.get(alg), width=1.5),  # D-494: grayscale
                hovertemplate=f"{c['hover']}<br>it %{{x}}: |gap| %{{y:.3g}} %<extra></extra>",
            ),
            **rc,
        )  # fmt: skip
        shown.add(alg)
        # 2026-12-08 D-438: the imbalance only through this marker
        if pd.notna(c["solved_at"]):
            s = int(c["solved_at"])
            y = g[min(np.searchsorted(it, s), len(g) - 1)]  # run traces skip iterations
            fig.add_trace(
                go.Scatter(
                    x=[s], y=[y], mode="markers", legendgroup=alg, showlegend=False,
                    marker=dict(symbol="diamond", size=8, color=color(alg),
                                line=dict(width=1, color="white")),
                    meta=alg, hovertemplate=f"{c['hover']}<br>solved at it {s}<extra></extra>",
                ),
                **rc,
            )  # fmt: skip
    fig.add_hline(y=EPS * 100, line_dash="dot", line_color="#555", line_width=1)
    fig.update_xaxes(type="log", exponentformat="power")
    # below 1e-7 % is numerically zero (ADMM floors at ~1e-10 %) and would squash the rest
    fig.update_yaxes(
        type="log", exponentformat="power", autorange="max", range=[-7, None]
    )
    for row in range(1, len(nets) + 1):
        fig.update_yaxes(title_text="|gap| [%]", row=row, col=1)
    fig.update_xaxes(title_text="iteration", row=len(nets))
    fig.update_annotations(font_size=11)  # the row / column titles
    fig.update_layout(
        title=f"{title} (dotted: solved threshold {EPS * 100:g} %; ◆: solved, gap and imbalance)",
        title_font_size=14, font_size=11,
        legend=dict(orientation="h", y=-0.1, yanchor="top", x=0.5, xanchor="center"),
    )  # fmt: skip
    # 2026-12-09 D-494: the PDF at full text width (≈ 506 pt), its title in the caption
    save(
        fig, path, width=680, height=180 * len(nets) + 90,
        pdf_layout=dict(title_text="", margin=dict(l=10, r=10, t=30, b=10)),
    )  # fmt: skip
    print(path)


def winners(root: Path, sweeps: list, day: str | None = None) -> None:
    """2026-12-08 D-435–D-438: every batch-network sweep's chosen set on its tuning days →
    ``winners_convergence``; *day* ``"worst"`` (D-442) or ``"best"`` (D-460): one curve per sweep,
    that day only (:func:`rank_days`) → ``winners_<day>_day``."""
    curves = []
    for store, record, table, cands in sweeps:
        a, best = record["args"], chosen(record)
        if a["network"] not in BATCH_NETWORKS:  # D-436
            continue
        tier = f"tier {record['tier']}, {'solved' if record['solved'] else 'unsolved'}"
        days = rank_days(table[table.candidate == best])
        if day:
            days = days.head(1) if day == "best" else days.tail(1)
        for r in days.itertuples():
            trace = (
                None
                if pd.isna(r.folder)
                else read_trace(store / r.folder / "trace.csv")
            )
            if trace is not None:
                curves.append(
                    dict(network=a["network"], algorithm=a["algorithm"], trace=trace,
                         col=a["topology"] + ("" if a["storage"] else ", no storage"),
                         central_cost=record["central"][r.day]["total_cost"],
                         solved_at=r.solved_at,
                         hover=f"{a['algorithm']} · {r.day[:10]}<br>"
                         f"{cands.loc[best, 'label']}<br>{tier}")
                )  # fmt: skip
    what = f"its {day} tuning day" if day else "the tuning days"
    name = f"winners_{day}_day" if day else "winners_convergence"
    _winners(
        curves, f"Chosen set of every sweep — |gap| vs. iteration on {what}",
        root / "plots" / name,
    )  # fmt: skip


def plot_sweeps(root: Path) -> None:
    summary, sweeps = [], []
    for path in sorted(root.rglob("sweep.json")):
        store, record = path.parent, json.loads(path.read_text())
        table = pd.read_csv(store / "sweep.csv")
        cands = candidates(table, record)
        sweeps.append((store, record, table, cands))
        sweep_convergence(store, table, record, cands)
        sweep_grid(store, table, record, cands)
        best, a = chosen(record), record["args"]
        summary.append(
            {k: a[k] for k in ("algorithm", "network", "topology", "storage")}
            | {"gap_pct": None if best is None
               else table[table.candidate == best].gap.mean() * 100}
        )  # fmt: skip
        print(f"{store}/plots/")
    if not summary:
        raise SystemExit(f"no sweep.json under {root}")
    overview(root, pd.DataFrame(summary))
    print(f"{root}/plots/overview_*")
    winners(root, sweeps)
    winners(root, sweeps, day="worst")  # 2026-12-08 D-442
    winners(root, sweeps, day="best")  # 2026-12-08 D-460


# ── runs ──────────────────────────────────────────────────────────────────────────────────────


def plot_runs(root: Path) -> None:
    """D-161: gap and effort per network × standard day, convergence per network/day; the heatmaps,
    profiles, loss and scaling figures of the module docstring (C4, C5, D-439–D-441)."""
    runs = load_runs(root)
    if runs.empty:
        raise SystemExit(f"no runs under {root}/<network>/<algorithm>/<run>/")
    rows, _ = compare(runs)
    # 2026-12-09 D-497: the central run's surplus per window, the solved rule's reference (as compare)
    central = runs[runs.algorithm == "central"].drop_duplicates(WINDOW)
    central = central[[*WINDOW, "surplus_mwh"]].rename(
        columns={"surplus_mwh": "central_surplus_mwh"}
    )
    rows = rows.merge(central, on=WINDOW, how="left")
    lossy = rows[rows.loss_rate > 0]
    # 2026-12-04 D-410: lossless figures; the loss dimension has its own figure (2026-12-07 D-433)
    rows = rows[rows.loss_rate == 0].copy()
    if rows.empty:  # e.g. an S5 batch folder: say so instead of writing empty figures
        print(f"no lossless runs with a central run under {root}: no figures")
        return
    if not lossy.empty:
        loss(pd.concat([rows, lossy]), root / "plots" / "loss")
    rows["label"] = rows.algorithm + rows.variant.map(lambda v: f"[{v}]" if v else "")
    rows["case"] = (
        rows.network + " " + pd.to_datetime(rows.start).dt.strftime("%m-%d")
        + rows.storage.map({True: "", False: " no st."})
    )  # fmt: skip
    rows = rows.sort_values(["network", "start", "storage", "label"])
    # 2026-12-01 D-321: an unsolved run is hatched; effort = up to solved_at (unsolved: the whole
    # run), messages pro-rated (trace.csv has no message count)
    rows["status"] = rows.solved.map({True: "solved", False: "unsolved"})
    k = rows.solved_at.astype(float).where(rows.solved, rows.iterations)
    share = (k / rows.iterations).where(rows.iterations > 0, 1.0)
    rows["messages"] = rows.messages_sent * share
    # 2026-12-08 D-439: wall time pro-rated as the messages
    rows["wall_time"] = rows.wall_time_s * share
    # 2026-12-08 D-441: the communication pattern alone (whole run), for the scaling figure
    rows["per_iteration"] = rows.messages_sent / rows.iterations.replace(0, np.nan)
    rows["iterations"] = k
    common = dict(
        x="case", color="label", barmode="group", facet_col="topology",
        hover_data=["stop_reason", "solved_at", "run"],
        # colour by algorithm (a label adds the tuning route, e.g. "admm[sweep]")
        color_discrete_map={r.label: color(r.algorithm) for r in rows.itertuples()},
        pattern_shape="status", pattern_shape_map={"solved": "", "unsolved": "/"},
    )  # fmt: skip
    fig = px.bar(rows, y="gap_pct", **common, labels={"gap_pct": "gap [%]"})
    fig.update_layout(title="cost gap vs. central dispatch")
    save(fig, root / "plots" / "gap", width=1400, height=500)
    effort = rows.melt(
        id_vars=["case", "label", "topology", "status", "stop_reason", "solved_at", "run"],
        value_vars=["iterations", "messages"], var_name="metric", value_name="n",
    )  # fmt: skip
    fig = px.bar(effort, y="n", facet_row="metric", **common)
    fig.update_yaxes(type="log", matches=None, title_text="")
    fig.update_layout(title="effort until solved (hatched: unsolved, whole run)")
    save(fig, root / "plots" / "effort", width=1400, height=700)
    # 2026-12-07 D-390, D-421–D-424: one-column heatmaps for the paper
    # shortcut: one variant per algorithm (as run_all.sh runs them), group by label to compare variants
    rows["sim_time"] = [_sim_time_at(r) for r in rows.itertuples()]
    cells = rows.groupby(["algorithm", "network", "topology"])
    n_lim, n_solved = cells.limit_only.sum(), cells.solved.sum()
    # 2026-12-09 D-492: "*" = the median run misses the power balance (> EPS of the demand)
    off = (cells.imbalance_pct.median() > 100 * EPS).map({True: "*", False: ""})
    heatmap(
        cells.gap_pct.agg(lambda g: g.abs().median()),
        n_solved.astype(str) + n_lim.map(lambda n: f" +{n}" if n else "") + off,
        root / "plots" / "accuracy", "median |gap| [%]", floor=1e-4,
    )  # fmt: skip
    # 2026-12-08 D-439: every effort metric until solved as the messages heatmap (D-423)
    for col, title in (
        ("messages", "messages"), ("iterations", "iterations"),
        ("sim_time", "simulated time [s]"), ("wall_time", "wall time [s]"),
    ):  # fmt: skip
        v = cells[col].median()
        # 2026-12-09 D-495: (…) = no run of the cell solved, the value is the whole budget
        text = v.map(_si).where(n_solved > 0, "(" + v.map(_si) + ")")
        heatmap(v, text, root / "plots" / col, title)
    # 2026-12-08 D-440: text = instances within the solved rule's imbalance (EPS of the demand)
    heatmap(
        cells.imbalance_pct.median(),
        cells.imbalance_pct.agg(lambda s: (s <= 100 * EPS).sum()).astype(str),
        root / "plots" / "balance", "median imbalance [% of demand]", floor=1e-4,
    )  # fmt: skip
    profiles(rows, root / "plots" / "profiles")
    failures(rows, root / "plots" / "failures")  # 2026-12-09 D-489
    for (network, start, storage), case in rows.groupby(
        ["network", "start", "storage"]
    ):
        topologies = sorted(case.topology.unique())
        fig = make_subplots(
            rows=2, cols=len(topologies), shared_xaxes=True, column_titles=topologies,
            vertical_spacing=0.06,
        )  # fmt: skip
        for _, r in case.iterrows():
            # none for non-iterative algorithms (dummy), empty for a run that never iterated
            trace = read_trace(Path(r.run) / "trace.csv")  # 2026-12-01 D-330
            if trace is not None:
                add_curves(
                    fig, trace,
                    {"total_cost": r.central_cost, "surplus_mwh": r.central_surplus_mwh},
                    r.demand_mwh, topologies.index(r.topology) + 1, name=r.label,
                    legendgroup=r.label, line=dict(color=color(r.algorithm)),
                )  # fmt: skip
        day = pd.Timestamp(start).strftime("%Y%m%d")
        st = "storage" if storage else "nostorage"
        fig.update_layout(title=f"convergence — {network}, {start}, {st}")
        convergence_layout(fig)
        fig.update_xaxes(type="log")  # D-497: as the winners figures
        save(fig, root / "plots" / f"convergence_{network}_{day}_{st}", width=1200)
    # 2026-12-08 D-461: per season × storage every algorithm's tuned set, the winners layout;
    # shortcut: a season with two days per network (e.g. standard + tuning runs) draws both
    season = {m: s for s, months in datasets.SEASONS.items() for m in months}
    rows["season"] = pd.to_datetime(rows.start).dt.month.map(season)
    for (s, storage), runs in rows.groupby(["season", "storage"]):
        st = "storage" if storage else "nostorage"
        curves = [
            dict(network=r.network, col=r.topology, algorithm=r.algorithm, trace=trace,
                 central_cost=r.central_cost, solved_at=r.solved_at,
                 hover=f"{r.label} · {r.network} {r.start[:10]}<br>{r.stop_reason}")
            for r in runs.itertuples()
            if (trace := read_trace(Path(r.run) / "trace.csv")) is not None
        ]  # fmt: skip
        _winners(
            curves, f"Tuned set of every algorithm — |gap| vs. iteration on each network's {s} "
            f"day, {'with' if storage else 'without'} storage",
            root / "plots" / f"winners_day_{s}_{st}",
        )  # fmt: skip
    # last: it needs the prepared network files
    scaling(rows, root / "plots" / "scaling")
    print(f"{root}/plots/")


def _sim_time_at(r) -> float:
    """Simulated time at ``solved_at`` from ``trace.csv``; the run's own when unsolved or when only
    its final values solve it (D-321)."""
    trace = read_trace(Path(r.run) / "trace.csv") if r.solved else None
    at = [] if trace is None else trace.sim_time_s[trace.iteration == r.solved_at]
    return at.iloc[0] if len(at) else r.sim_time_s


#: 2026-12-07: a dash per algorithm (ALGORITHMS order), so the profiles read in grayscale too
DASHES = dict(
    zip(_ALGS, ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"])
)


def _ordered(algorithms) -> list[str]:
    """``ALGORITHMS`` order (as ``COLORS``), others (e.g. dummy) after them."""
    return [a for a in COLORS if a in set(algorithms)] + sorted(
        set(algorithms) - set(COLORS)
    )


def _si(v: float) -> str:
    """1.58M, 228k, 950 — the cell text of the message heatmap (D-423)."""
    for d, s in ((1e6, "M"), (1e3, "k")):
        if v >= d:
            return f"{v / d:.3g}{s}"
    return f"{v:.3g}"


def heatmap(
    value: pd.Series, text: pd.Series, path: Path, title: str, floor=None
) -> None:
    """D-424: rows = algorithms, columns = network × topology; colour = log₁₀ *value* (clipped at
    *floor*, D-422), *text* in the cells."""
    v = value.unstack(["network", "topology"])
    v = v.loc[_ordered(v.index)]
    # a cell of 0 (e.g. no messages) has no log: drawn empty, its text stays
    z = np.log10(v.clip(lower=floor) if floor else v).replace(-np.inf, np.nan)
    ticks = np.arange(np.floor(np.nanmin(z)), np.ceil(np.nanmax(z)) + 1)
    low = np.log10(floor) if floor else -np.inf
    fig = go.Figure(
        go.Heatmap(
            z=z.to_numpy(float), y=list(v.index), customdata=v.to_numpy(float),
            # network names wrap at "_" (lines ≤ 13 characters) to fit over their three cells
            x=[["<br>".join(textwrap.wrap(n.replace("_", "_ "), 13)).replace(" ", "")
                for n, _ in v.columns],
               [tp for _, tp in v.columns]],
            text=text.unstack(["network", "topology"]).loc[v.index, v.columns],
            texttemplate="%{text}", hovertemplate="%{y} · %{x}: %{customdata:.3g}<extra></extra>",
            colorscale="Blues", xgap=2, ygap=2,
            colorbar=dict(
                title=dict(text=title, side="top"), orientation="h", y=1.02, yanchor="bottom",
                thickness=10, tickvals=ticks,
                ticktext=[("≤ " if k <= low else "") + f"1e{k:.0f}" for k in ticks],
            ),
        )
    )  # fmt: skip
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-90)
    fig.update_layout(font_size=11, margin=dict(l=10, r=10, t=10, b=10))
    save(fig, path, width=340, height=330)


def profiles(rows: pd.DataFrame, path: Path) -> None:
    """D-391, D-425: Dolan & Moré performance profiles of the effort until solved, topologies
    pooled — ratio to the best algorithm per problem, unsolved = ∞, ρ over log₂ τ."""
    problem = [rows[c] for c in ("network", "start", "storage", "topology")]
    n = rows.groupby(problem).ngroups
    metrics = {
        "iterations": "iterations",
        "simulated time": "sim_time",
    }  # 2026-12-09 D-493: messages dropped, its panel repeated the iterations one
    fig = make_subplots(
        rows=len(metrics), cols=1, subplot_titles=list(metrics), vertical_spacing=0.14
    )
    for i, col in enumerate(metrics.values(), 1):
        t = rows[col].astype(float).where(rows.solved, np.inf)
        best = t.groupby(problem).transform("min")
        with np.errstate(divide="ignore", invalid="ignore"):
            r = pd.Series(np.where(t == best, 0.0, np.log2(t / best)), index=rows.index)
        r = r.where(np.isfinite(t), np.inf)
        end = max(1.0, r[np.isfinite(r)].max() * 1.05)
        for alg in _ordered(rows.algorithm):
            ra = np.sort(r[rows.algorithm == alg].to_numpy())
            ra = ra[np.isfinite(ra)]
            fig.add_scatter(
                x=np.r_[0, ra, end], y=np.r_[0, np.arange(1, len(ra) + 1), len(ra)] / n,
                mode="lines", line=dict(color=color(alg), dash=DASHES.get(alg), shape="hv", width=2),
                name=alg, legendgroup=alg, showlegend=i == 1, row=i, col=1,
            )  # fmt: skip
    fig.update_yaxes(range=[0, 1.02], title_text="ρ")
    fig.update_xaxes(title_text="log₂ τ", row=len(metrics), col=1)
    fig.update_annotations(font_size=11)  # the panel titles
    fig.update_layout(
        font_size=11, margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=-0.18, x=0),
    )  # fmt: skip
    save(fig, path, width=340, height=380)


#: 2026-12-09 D-490: failure kinds in drawing order, a blue ramp (grayscale-safe, not the
#: algorithm colours); "failed" (a FAILED stop reason) is drawn only when present
KINDS = {
    "solved": "#08306b", "bounds only": "#2171b5", "own stop rule": "#6baed6",
    "budget-limited": "#c6dbef", "stalled": "#f7fbff", "failed": "#7f7f7f",
}  # fmt: skip


def failure_kind(r) -> str:
    """D-490: how a run ends, first match wins — solved (D-321), bounds only (D-421), failed, its
    own stop rule off the optimum, budget-limited (D-491), stalled. *r*: a ``plot_runs`` row."""
    if r.solved:
        return "solved"
    if r.limit_only:
        return "bounds only"
    if r.stop_reason in FAILED:
        return "failed"
    if r.stop_reason == "converged":
        return "own stop rule"
    # a grid-exchange trace has neither its import cost nor its balancing (as compare._solved_at)
    trace = None if r.grid_exchange else read_trace(Path(r.run) / "trace.csv")
    if trace is None:
        return "stalled"
    # D-491: the miss (|gap| or imbalance, % as the solved rule) falls over the last quarter and,
    # at that log-linear rate, reaches EPS within one more run of the same length
    off = trace.shortfall_mwh + (trace.surplus_mwh - r.central_surplus_mwh).abs()
    m = np.fmax(np.abs(gap_pct(trace.cost, r.central_cost)), off / r.demand_mwh * 100)
    m, it = np.asarray(m), trace.iteration.to_numpy()
    k = np.searchsorted(it, 0.75 * it[-1], side="right") - 1
    falling = m[-1] < m[k]
    if falling and m[-1] * (m[-1] / m[k]) ** (it[-1] / (it[-1] - it[k])) <= 100 * EPS:
        return "budget-limited"
    return "stalled"


def failures(rows: pd.DataFrame, path: Path) -> None:
    """2026-12-09 D-489, D-490: one stacked bar per algorithm over its runs by
    :func:`failure_kind`; hatched = the power balance off by more than EPS of the demand."""
    kind = pd.Series([failure_kind(r) for r in rows.itertuples()], index=rows.index)
    counts = pd.crosstab([kind, rows.imbalance_pct > 100 * EPS], rows.algorithm)
    algs = _ordered(rows.algorithm)
    fig = go.Figure()
    for k, colour in KINDS.items():
        for off in (False, True):
            if (k, off) not in counts.index:
                continue
            fig.add_bar(
                x=counts.loc[(k, off)].reindex(algs, fill_value=0), y=algs, orientation="h",
                name=k, legendgroup=k, showlegend=not any(t.name == k for t in fig.data),
                marker=dict(color=colour, line=dict(color="#444", width=0.5),
                            pattern_shape="/" if off else ""),
            )  # fmt: skip
    fig.add_bar(  # a legend entry for the hatch
        x=[None], y=[algs[0]], orientation="h", name=f"balance off (> {EPS * 100:g} %)",
        marker=dict(color="white", line=dict(color="#444", width=0.5), pattern_shape="/"),
    )  # fmt: skip
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="runs")
    fig.update_layout(
        barmode="stack", font_size=11, margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", y=-0.25, x=0),
    )  # fmt: skip
    save(fig, path, width=340, height=300)


def scaling(rows: pd.DataFrame, path: Path) -> None:
    """D-441: median messages per iteration (whole run) vs. the network's bus agents, log–log, one
    panel per topology, one line per algorithm."""
    # one agent per bus with a component, as world.build_world; shortcut: counted with storage — a
    # network whose storage-only buses drop out without storage would need a count per storage flag
    agents = {
        n: len(topology_graph(load_network(datasets.prepared_path(n)), "complete"))
        for n in rows.network.unique()
    }
    per = rows.groupby(["topology", "algorithm", "network"]).per_iteration.median()
    per = per.reset_index().assign(agents=lambda d: d.network.map(agents))
    per = per.sort_values("agents")
    topologies = sorted(per.topology.unique())
    fig = make_subplots(
        rows=len(topologies), cols=1, shared_xaxes=True, subplot_titles=topologies,
        vertical_spacing=0.08,
    )  # fmt: skip
    for i, tp in enumerate(topologies, 1):
        for alg in _ordered(per.algorithm):
            s = per[(per.topology == tp) & (per.algorithm == alg)]
            fig.add_scatter(
                x=s.agents, y=s.per_iteration, mode="lines+markers",
                line=dict(color=color(alg), dash=DASHES.get(alg), width=1.5),
                name=alg, legendgroup=alg, showlegend=i == 1, row=i, col=1,
            )  # fmt: skip
    fig.update_xaxes(type="log", tickvals=sorted(set(agents.values())))
    fig.update_xaxes(title_text="bus agents", row=len(topologies), col=1)
    fig.update_yaxes(type="log", title_text="messages / iteration")
    fig.update_annotations(font_size=11)  # the panel titles
    fig.update_layout(
        font_size=11, margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=-0.15, x=0),
    )  # fmt: skip
    save(fig, path, width=340, height=560)


def _quartiles(s: pd.Series) -> pd.Series:
    """Quartiles without interpolation, so a failed run's ∞ stays ∞ (D-429)."""
    q = np.quantile(s, [0.25, 0.5, 0.75], method="inverted_cdf")
    return pd.Series(q, index=["q1", "median", "q3"])


def loss(rows: pd.DataFrame, path: Path) -> None:
    """D-426–D-433: |gap| under drop (top) and simulated time under resend ÷ the lossless run
    (bottom) vs. loss rate; complete topology, networks pooled; median + interquartile whiskers."""
    c = rows[rows.topology == "complete"].copy()
    failed = c.stop_reason.isin(FAILED) | c.gap_pct.isna()
    c["gap"] = c.gap_pct.abs().clip(lower=1e-4).where(~failed, np.inf)  # D-429, D-430
    # D-432: simulated time in hop delays (D-398) ÷ the same instance's lossless run
    c["hops"] = c.sim_time_s / c.loss_rate.map(hop_delay)
    key = ["network", "algorithm", "variant", "start", "storage"]
    c = c.join(c[c.loss_rate == 0].set_index(key).hops.rename("base"), on=key)
    c["time"] = c.hops / c.base
    by = ["algorithm", "loss_rate"]
    gap = c[~c.resend].groupby(by).gap.apply(_quartiles).unstack()
    time = c[c.resend | (c.loss_rate == 0)].dropna(subset="time")
    time = time.groupby(by).time.apply(_quartiles).unstack()
    # ∞ at the top edge, one decade above the largest finite value (D-429)
    cap = 10.0 ** (np.ceil(np.log10(gap.replace(np.inf, np.nan).max().max())) + 1)
    gap = gap.replace(np.inf, cap)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06)
    rates, algs = sorted(c.loss_rate.unique()), _ordered(c.algorithm)
    for k, alg in enumerate(algs):
        # 2026-12-07 D-434: interquartile whiskers, dodged per algorithm (bands overlapped)
        dx = 0.08 * (k - (len(algs) - 1) / 2)
        for row, stats in ((1, gap), (2, time)):
            if alg not in stats.index:
                continue
            s = stats.loc[alg]
            fig.add_scatter(
                x=[rates.index(r) + dx for r in s.index], y=s["median"], meta=f"{row} {alg}",
                error_y=dict(array=s.q3 - s["median"], arrayminus=s["median"] - s.q1,
                             width=0, thickness=1.5, color=color(alg)),
                mode="lines+markers", line=dict(color=color(alg), dash=DASHES.get(alg), width=1.5),
                marker_symbol=["x" if v >= cap else "circle" for v in s["median"]],
                name=alg, legendgroup=alg, showlegend=row == 1, row=row, col=1,
            )  # fmt: skip
    drop = c[~c.resend].groupby("loss_rate").time.median()
    fig.add_scatter(
        x=[rates.index(r) for r in drop.index], y=drop, meta="2 drop", name="drop (all)",
        mode="lines", line=dict(color="#7f7f7f", width=1.5), row=2, col=1,
    )  # fmt: skip
    # D-431: the rates evenly spaced, as categories
    fig.update_xaxes(
        tickvals=list(range(len(rates))), ticktext=[f"{100 * r:g} %" for r in rates],
        range=[-0.5, len(rates) - 0.5],
    )  # fmt: skip
    ticks = 10.0 ** np.arange(-4, np.log10(cap))
    fig.update_yaxes(
        type="log", row=1, col=1, title_text="|gap| [%], drop",
        range=[-4.3, np.log10(cap) + 0.3], tickvals=[*ticks, cap],
        ticktext=["≤ 1e-4", *[f"1e{k:.0f}" for k in np.log10(ticks[1:])], "∞ diverged"],
    )  # fmt: skip
    fig.update_yaxes(
        type="log",
        row=2,
        col=1,
        title_text="time ÷ lossless",
        tickvals=[1, 2, 5, 10, 20, 50, 100],
    )
    fig.update_xaxes(title_text="message loss", row=2, col=1)
    fig.update_layout(
        font_size=11, margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", y=-0.15, x=0),
    )  # fmt: skip
    save(fig, path, width=340, height=560)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    sub.add_parser("sweeps", help="esb-tune records").add_argument(
        "root", nargs="?", default="outputs/sweeps"
    )
    sub.add_parser("runs", help="esb-run folders").add_argument(
        "root", nargs="?", default="outputs"
    )
    args = parser.parse_args(argv)
    (plot_sweeps if args.what == "sweeps" else plot_runs)(Path(args.root))


if __name__ == "__main__":
    main()
