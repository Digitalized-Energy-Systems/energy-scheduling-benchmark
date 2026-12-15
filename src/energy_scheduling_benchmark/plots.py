"""esb-plot: figures from sweep records and benchmark runs (plan B4, D-157–D-163).

Every figure is written as ``<name>.html`` (interactive; plotly.js from the CDN), a paper figure
(``PAPER``, plan C14) also as ``<name>.pdf`` (kaleido + a Chrome: ``plotly_get_chrome`` installs one),
next to its data. Needs
the optional extra ``[plot]``. Convergence curves run over iteration (D-162); gap per iteration =
trace ``cost`` / central ``total_cost`` − 1 (D-152), drawn as |gap| on a log axis — plotly has no
symlog — with the sign at the end marker (filled = above the optimum, open = below). The trace
cost is the units' cost only: in ``--grid-exchange`` runs the import added after the run is in
``total_cost`` but not in the curve, so the curve can end off the final gap.

Usage::

    esb-plot sweeps [ROOT]   # every sweep.json under ROOT (default outputs/sweeps) → <sweep>/plots/
                             # + ROOT/plots/winners_convergence, winners_worst_day,
                             #   winners_best_day, tuning (plan C13, D-555),
                             #   tuning_all, tuning_all_violin (plan C14, D-586–D-589)
    esb-plot runs [ROOT]     # esb-run folders under ROOT (default outputs) → ROOT/plots/
    esb-plot networks [ROOT] # the batch networks as maps → ROOT/plots/networks (plan C12, D-544)
    esb-plot … --out DIR     # the ROOT/plots figures into DIR instead; per-sweep <sweep>/plots/ stay (C15, D-596)

``runs`` also draws the paper figures of plan C4 (D-419–D-425): ``accuracy`` and ``messages``
(horizontal bars per algorithm × topology, a panel per network, D-617); of plan C5 (D-426–D-433): ``loss`` (gap under drop, time
under resend vs. loss rate); the same bars for ``iterations``, ``sim_time``, ``wall_time`` and ``balance``
and the ``scaling`` figure (messages per iteration vs. bus agents) (D-439–D-441);
``winners_day_<season>_[no]storage`` (every algorithm's tuned run per season, D-461); ``anytime``
(median |gap| vs. iterations, messages and simulated time, plan C10, D-516, D-520; one row, plan C12,
D-548); ``feasibility`` (|gap| vs. power-balance error per run, plan C12, D-550); ``dispatch_<network>_<day>_<[no]storage>`` (one day's schedule per algorithm, complete
topology, plan C11, D-530–D-533; only the ``DISPATCH`` cases, plan C14); plan C13 (D-554–D-558): ``quality`` (boxes of |gap| and simulated time),
``loss_convergence`` (median |gap| vs. simulated time per loss rate, drop / resend), ``loss`` as boxes.
Every other run figure is lossless
only (D-410). The run figures compare gaps to the optimum and between algorithms; the 0.1 % rule
(``EPS``) is the tuning target and appears only in the sweep figures (2026-12-09 D-514).
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pypsa
from mango_energy_environments import LOAD, RENEWABLE, STORAGE, THERMAL, load_network
from plotly.subplots import make_subplots

from . import datasets
from .algorithms import ALGORITHMS
from .compare import FAILED, LIMIT_TOL, WINDOW, compare, load_runs
from .datasets import BATCH_NETWORKS, SHORT_NAMES
from .problem.rules import predispatched
from .run import window
from .tune import EPS, read_trace
from .world import hop_delay, topology_graph

# 2026-12-01 D-333: colour-blind safe, one per algorithm in ALGORITHMS order (a new one gets the next);
# dummy (a test baseline) keeps the grey fallback
_ALGS = [a for a in ALGORITHMS if a not in ("central", "dummy")]
COLORS = dict(zip(_ALGS, px.colors.qualitative.Safe, strict=False))
# 2026-12-15 plan C19 D-630, D-631: exchange ADMM, the coordinated reference, black and last (the order of _ordered)
COLORS = {a: c for a, c in COLORS.items() if a != "admm"} | {"admm": "#000000"}
#: 2026-12-10 D-524: the names the figures show — the paper's short forms; 2026-12-15 plan C19 D-632: exchange
#: ADMM as "ADMM (coordinator)"
LABELS = {
    "admm": "ADMM (coordinator)", "deed_admm": "DEED-ADMM", "exact_diffusion": "exact diffusion",
    "dpd_tv": "DPD-TV",
}  # fmt: skip
#: 2026-12-14 C14 D-580: the dispatch cases drawn (the paper's, D-531); another case = one line
DISPATCH = ("dispatch_pypsa_eur_germany_100_20250303_storage",)
#: 2026-12-14 C14 D-581: the figures written as PDF too — the paper's (main text and appendix, root
#: paper-figures.sh); every other figure is HTML only
PAPER = {
    "networks", "feasibility", "anytime", "quality", "loss", "loss_convergence", "accuracy",
    "messages", "tuning", "winners_day_winter_storage", *DISPATCH,
    "tuning_all_violin",  # 2026-12-14 C14 D-591: paper appendix
    "storage",  # 2026-12-15 plan C17 D-622: main text
    "days",  # 2026-12-15 plan C18 D-628: appendix
}  # fmt: skip


def color(algorithm: str) -> str:
    return COLORS.get(algorithm, "#7f7f7f")


def label(algorithm: str) -> str:
    return LABELS.get(algorithm, algorithm)


def _pow10(k: float) -> str:
    """1, 10, 10², 10⁻³ — plotly's power format, for ticks set by hand (2026-12-10 D-525)."""
    k = round(k)
    return {0: "1", 1: "10"}.get(k, f"10<sup>{k}</sup>".replace("-", "−"))


#: sweep.csv columns that are not candidate parameters (esb-tune, D-148)
RESULT = {"candidate", "day", "status", "stop_reason", "iterations", "total_cost", "gap",
          "score", "sim_time_s", "wall_time_s", "folder",
          "solved_at", "imbalance"}  # fmt: skip  # 2026-11-23 D-196


def save(fig: go.Figure, path: Path, width=1000, height=600, pdf_layout=None) -> None:
    """``<path>.html``, + ``<path>.pdf`` for a ``PAPER`` figure (C14 D-581); *pdf_layout*: a layout
    update for the PDF only (2026-12-09 D-494)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.update_layout(template="plotly_white")
    fig.write_html(path.with_suffix(".html"), include_plotlyjs="cdn")
    if path.name not in PAPER:
        return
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
    """D-159: every candidate that ran (failed dashed), the chosen set bold (HTML only, C14 D-581)."""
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
    # the tuning target (D-514: only in the sweep figures)
    fig.add_hline(y=EPS * 100, line_dash="dot", line_color="#555", line_width=1)
    save(fig, store / "plots" / "convergence", 1400, 700)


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


def rank_days(days: pd.DataFrame) -> pd.DataFrame:
    """2026-12-08 D-443, D-460: a set's tuning days (sweep.csv rows), best first: solved before
    unsolved, as ``tune.select``; among solved days by ``solved_at``, among unsolved ones by |gap|
    (what the winners figures show; select's tiers also weigh the imbalance); a failed day (no
    gap) last."""
    k = days.solved_at.fillna(days.gap.abs())
    return days.assign(unsolved=days.solved_at.isna(), k=k).sort_values(
        ["unsolved", "k"]
    )


def _winners(curves: list[dict], title: str, path: Path, target: bool = True) -> None:
    """D-435–D-438: |gap| vs. iteration of *curves* (network, col, algorithm, trace, central_cost,
    hover, sweeps also solved_at) in one figure, rows = network, columns = *col*; *target* (sweeps):
    the tuning target's line and ◆ = solved (gap and imbalance, D-195), not in the run figures
    (D-514). Each curve is the worst |gap| per log-spaced bin (~400 points)."""
    if not curves:
        return
    algs = _ordered(
        {c["algorithm"] for c in curves}
    )  # 2026-12-15 C19 D-631: as every figure
    curves.sort(key=lambda c: algs.index(c["algorithm"]))  # legend order
    present = {c["network"] for c in curves}
    nets = [n for n in BATCH_NETWORKS if n in present] + sorted(
        present - set(BATCH_NETWORKS)
    )
    cols = sorted({c["col"] for c in curves})
    # 2026-12-10 D-523: horizontal_spacing 0.03 ran a column's 10⁴ into the next column's 1
    fig = make_subplots(
        rows=len(nets), cols=len(cols), shared_xaxes=True, shared_yaxes=True,
        row_titles=[SHORT_NAMES.get(n, n) for n in nets], column_titles=cols, vertical_spacing=0.05, horizontal_spacing=0.05,
    )  # fmt: skip
    shown, top = set(), 1e-4
    for c in curves:
        alg, it = c["algorithm"], c["trace"]["iteration"].to_numpy()
        rc = dict(row=nets.index(c["network"]) + 1, col=cols.index(c["col"]) + 1)
        g = np.abs(gap_pct(c["trace"]["cost"], c["central_cost"]))
        # 2026-12-08 D-437: the upper envelope keeps oscillations visible at 1 MB instead of 30
        idx = np.unique(np.geomspace(1, len(g), 400).astype(int) - 1)
        # 2026-12-14 D-608: the run figures at the runs' 10⁻⁴ floor (D-517) — the dips where the gap
        # changes sign end there
        y = np.fmax(np.fmax.reduceat(g, idx), 0 if target else 1e-4)
        top = np.nanmax([top, *y])
        fig.add_trace(
            go.Scatter(
                x=it[idx], y=y, mode="lines", name=label(alg), legendgroup=alg,
                showlegend=alg not in shown, meta=alg,
                line=dict(color=color(alg), dash=DASHES.get(alg), width=1.5),  # D-494: grayscale
                hovertemplate=f"{c['hover']}<br>it %{{x}}: |gap| %{{y:.3g}} %<extra></extra>",
            ),
            **rc,
        )  # fmt: skip
        shown.add(alg)
        # 2026-12-08 D-438: the imbalance only through this marker
        if target and pd.notna(c["solved_at"]):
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
    if target:
        fig.add_hline(y=EPS * 100, line_dash="dot", line_color="#555", line_width=1)
    fig.update_xaxes(type="log", exponentformat="power")
    if target:
        # below 1e-7 % is numerically zero (ADMM floors at ~1e-10 %) and would squash the rest
        fig.update_yaxes(
            type="log", exponentformat="power", autorange="max", range=[-7, None]
        )
    else:
        fig.update_yaxes(**_floor_log(top))
    # 2026-12-14 D-604: one y title (middle row) and one x title (middle column)
    fig.update_yaxes(title_text="|gap| [%]", row=(len(nets) + 1) // 2, col=1)
    fig.update_xaxes(title_text="iteration", row=len(nets), col=(len(cols) + 1) // 2)
    fig.update_annotations(font_size=11)  # the row / column titles
    note = f" (dotted: tuning target {EPS * 100:g} %; ◆: solved, gap and imbalance)"
    fig.update_layout(
        title=title + (note if target else ""),
        title_font_size=14, font_size=11,
        legend=dict(orientation="h", y=-0.1, yanchor="top", x=0.5, xanchor="center"),
    )  # fmt: skip
    # 2026-12-09 D-494: the PDF at full text width (≈ 506 pt), its title in the caption
    save(
        fig, path, width=680, height=180 * len(nets) + 90,
        pdf_layout=dict(title_text="", margin=dict(l=10, r=10, t=30, b=10)),
    )  # fmt: skip
    print(path)


def winners(out: Path, sweeps: list, day: str | None = None) -> None:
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
        out / name,
    )  # fmt: skip


def plot_sweeps(root: Path, out: Path | None = None) -> None:
    out = (
        out or root / "plots"
    )  # 2026-12-14 C15 D-596: --out (the workspace passes docs/plots/sweeps)
    sweeps = []
    for path in sorted(root.rglob("sweep.json")):
        store, record = path.parent, json.loads(path.read_text())
        table = pd.read_csv(store / "sweep.csv")
        cands = candidates(table, record)
        sweeps.append((store, record, table, cands))
        sweep_convergence(store, table, record, cands)
        sweep_grid(store, table, record, cands)
        print(f"{store}/plots/")
    if not sweeps:
        raise SystemExit(f"no sweep.json under {root}")
    winners(out, sweeps)
    winners(out, sweeps, day="worst")  # 2026-12-08 D-442
    winners(out, sweeps, day="best")  # 2026-12-08 D-460
    tuning(sweeps, out / "tuning")  # 2026-12-11 D-555
    # 2026-12-14 C14 D-586–D-589: every candidate's runs, as markers and as violins (D-591: the violins in the paper)
    tuning(sweeps, out / "tuning_all", every=True)
    tuning_violin(sweeps, out / "tuning_all_violin")


# ── runs ──────────────────────────────────────────────────────────────────────────────────────


def plot_runs(root: Path, out: Path | None = None) -> None:
    """The run figures of the module docstring (C4, C5, C10–C13, D-439–D-441); 2026-12-14 C14 D-583:
    no ``gap``, ``effort``, ``convergence_*`` (D-161) — the bars, boxes and ``winners_day_*`` show them."""
    out = (
        out or root / "plots"
    )  # 2026-12-14 C15 D-596: --out (the workspace passes docs/plots/runs)
    runs = load_runs(root)
    if runs.empty:
        raise SystemExit(f"no runs under {root}/<network>/<algorithm>/<run>/")
    rows, _ = compare(runs)
    # 2026-12-09 D-497: the central run's surplus per window, the balance error's reference (as compare)
    central = runs[runs.algorithm == "central"].drop_duplicates(WINDOW)
    # 2026-12-10 D-533: and its folder, the dispatch figure's first panel
    central = central[[*WINDOW, "surplus_mwh", "run"]].rename(
        columns={"surplus_mwh": "central_surplus_mwh", "run": "central_run"}
    )
    rows = rows.merge(central, on=WINDOW, how="left")
    lossy = rows[rows.loss_rate > 0]
    # 2026-12-04 D-410: lossless figures; the loss dimension has its own figure (2026-12-07 D-433)
    rows = rows[rows.loss_rate == 0].copy()
    if rows.empty:  # e.g. an S5 batch folder: say so instead of writing empty figures
        print(f"no lossless runs with a central run under {root}: no figures")
        return
    if not lossy.empty:
        loss(pd.concat([rows, lossy]), out / "loss")
        # 2026-12-11 D-558
        loss_convergence(pd.concat([rows, lossy]), out / "loss_convergence")
    rows["label"] = rows.algorithm + rows.variant.map(lambda v: f"[{v}]" if v else "")
    rows = rows.sort_values(["network", "start", "storage", "label"])
    # 2026-12-09 D-516: effort = the whole run (its own stop rule or the budget), no pass/fail
    rows["messages"] = rows.messages_sent
    rows["wall_time"] = rows.wall_time_s
    rows["sim_time"] = rows.sim_time_s
    # 2026-12-08 D-441: the communication pattern alone, for the scaling figure
    rows["per_iteration"] = rows.messages_sent / rows.iterations.replace(0, np.nan)
    # 2026-12-07 D-390, D-421–D-424: one-column figures for the paper (bars since D-617)
    # shortcut: one variant per algorithm (as run_all.sh runs them), group by label to compare variants
    cells = rows.groupby(["algorithm", "network", "topology"])
    gap = cells.gap_pct.agg(lambda g: g.abs().median())
    bars(gap, out / "accuracy", "median |gap| [%]", floor=1e-4)
    feasibility(rows, out / "feasibility")  # 2026-12-11 D-550
    quality(rows, out / "quality")  # 2026-12-11 D-556
    storage_bars(rows, out / "storage")  # 2026-12-15 plan C17, D-618–D-623
    standard_days(rows, out / "days")  # 2026-12-15 plan C18, D-624–D-629
    # 2026-12-08 D-439: every effort metric as the messages figure (D-423), whole run (D-516)
    for col, title in (
        ("messages", "messages"), ("iterations", "iterations"),
        ("sim_time", "simulated time [s]"), ("wall_time", "wall time [s]"),
    ):  # fmt: skip
        bars(cells[col].median(), out / col, title, merge=col == "messages")  # D-606
    # 2026-12-08 D-440: the median imbalance
    bars(
        cells.imbalance_pct.median(), out / "balance", "median imbalance [% of demand]",
        floor=1e-4,
    )  # fmt: skip
    # 2026-12-09 D-516, D-520; 2026-12-11 D-548, D-549: iterations, messages and simulated time in one
    anytime(rows, out / "anytime")
    # 2026-12-08 D-461: per season × storage every algorithm's tuned set, the winners layout;
    # shortcut: a season with two days per network (e.g. standard + tuning runs) draws both
    season = {m: s for s, months in datasets.SEASONS.items() for m in months}
    rows["season"] = pd.to_datetime(rows.start).dt.month.map(season)
    for (s, storage), runs in rows.groupby(["season", "storage"]):
        st = "storage" if storage else "nostorage"
        curves = [
            dict(network=r.network, col=r.topology, algorithm=r.algorithm, trace=trace,
                 central_cost=r.central_cost,
                 hover=f"{r.label} · {r.network} {r.start[:10]}<br>{r.stop_reason}")
            for r in runs.itertuples()
            if (trace := read_trace(Path(r.run) / "trace.csv")) is not None
        ]  # fmt: skip
        _winners(
            curves, f"Tuned set of every algorithm — |gap| vs. iteration on each network's {s} "
            f"day, {'with' if storage else 'without'} storage",
            out / f"winners_day_{s}_{st}", target=False,  # D-514
        )  # fmt: skip
    # last: they need the prepared network files; 2026-12-10 D-530–D-533: one day's dispatch,
    # complete topology — 2026-12-14 C14 D-580: only the DISPATCH cases
    for (network, start, storage), case in rows[rows.topology == "complete"].groupby(
        ["network", "start", "storage"]
    ):
        st = "storage" if storage else "nostorage"
        path = out / f"dispatch_{network}_{pd.Timestamp(start):%Y%m%d}_{st}"
        if path.name in DISPATCH:
            dispatch(case, path)
    scaling(rows, out / "scaling")
    print(f"{out}/")


#: 2026-12-07: a dash per algorithm (ALGORITHMS order), so the line figures read in grayscale too
DASHES = dict(
    zip(_ALGS, ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"])
)


def _ordered(algorithms) -> list[str]:
    """``COLORS`` order (``ALGORITHMS``, exchange ADMM last: C19 D-631), others (e.g. dummy) after them."""
    return [a for a in COLORS if a in set(algorithms)] + sorted(
        set(algorithms) - set(COLORS)
    )


def bars(value: pd.Series, path: Path, title: str, floor=None, merge=False) -> None:
    """2026-12-15 D-617 (Rico; were heatmaps, D-424): horizontal bars of *value* (the median per
    algorithm × network × topology), one panel per network (D-526 order, D-527 short names), a block
    of complete / grid / ring rows per algorithm; log₁₀, clipped at *floor* (D-422) — a bar there is
    "≤ floor" as text; no numbers (the HTML hover has them). *merge* (2026-12-14 D-606): algorithms
    with the same value in every cell share one grey block, labelled with all their names."""
    algs = _ordered(value.index.unique("algorithm"))
    names = {a: label(a) for a in algs}
    if merge:
        key = value.unstack(["network", "topology"]).astype(str).agg(" ".join, axis=1)
        names = {
            a: "<br>".join(label(b) for b in algs if key[b] == key[a]) for a in algs
        }
        algs = [a for i, a in enumerate(algs) if key[a] not in set(key[algs[:i]])]
    # a value of 0 (e.g. no messages) has no log: no bar
    v, axis = _log_axis(value, floor, title)
    v, lo = v.replace(-np.inf, np.nan), axis["tickvals"][0]
    rank = {n: i for i, n in enumerate(BATCH_NETWORKS)}
    nets = sorted(
        value.index.unique("network"), key=lambda n: (rank.get(n, len(rank)), n)
    )
    rows = [(a, t) for a in algs for t in sorted(value.index.unique("topology"))]
    fig = make_subplots(
        rows=1, cols=len(nets), shared_yaxes=True, horizontal_spacing=0.04, x_title=title,
        subplot_titles=[SHORT_NAMES.get(n, n) for n in nets],
    )  # fmt: skip
    for col, net in enumerate(nets, 1):
        x = np.array([v.get((a, net, t), np.nan) for a, t in rows])
        fig.add_bar(
            row=1, col=col, orientation="h", base=lo, x=x - lo,
            y=[[names[a] for a, _ in rows], [t for _, t in rows]],
            marker_color=[color(a) if names[a] == label(a) else "#999" for a, _ in rows],
            text=["≤ " + _pow10(lo) if floor and e <= np.log10(floor) else "" for e in x],
            textposition="outside", textfont_size=9, cliponaxis=False,
            customdata=[value.get((a, net, t), np.nan) for a, t in rows],
            hovertemplate=f"%{{y}} · {SHORT_NAMES.get(net, net)}: %{{customdata:.3g}}<extra></extra>",
        )  # fmt: skip
    # every second decade, small and level: a panel is ~60 px wide; the floor's "≤" is in the bars' text
    ticks = axis["tickvals"][::2]
    fig.update_xaxes(
        tickvals=ticks, ticktext=[_pow10(k) for k in ticks], tickangle=0, tickfont_size=9,
        range=[lo, axis["range"][1]], showgrid=True,
    )  # fmt: skip
    fig.update_yaxes(autorange="reversed")
    fig.update_annotations(font_size=11)  # the network titles and the x title
    fig.update_layout(
        showlegend=False, font_size=11, margin=dict(l=10, r=10, t=20, b=55)
    )
    save(fig, path, width=340, height=100 + 16 * len(rows))


def storage_bars(rows: pd.DataFrame, path: Path) -> None:
    """2026-12-15 plan C17 (D-618–D-623): without vs. with storage per algorithm × network, days and topologies
    pooled — left the median |gap| (log, floor 10⁻⁴ %, failed = ∞ as ``quality``), right the runs that break a unit
    or storage bound (as ``feasibility``); one row of six panels, a block of "no storage" (light) / "storage" bars
    per algorithm in D-617's bar layout."""
    failed = rows.stop_reason.isin(FAILED) | rows.gap_pct.isna()
    cells = rows.assign(
        gap_abs=rows.gap_pct.abs().where(~failed, np.inf),
        broken=np.fmax(rows.limit_violation_mw, rows.soc_violation_mwh) > LIMIT_TOL,
        st=rows.storage.map({False: "no storage", True: "storage"}),
    ).groupby(["algorithm", "network", "st"])
    gap, broken = cells.gap_abs.median(), cells.broken.sum()
    v, axis = _log_axis(gap, 1e-4, "median |gap| [%]")
    lo = axis["tickvals"][0]
    rank = {n: i for i, n in enumerate(BATCH_NETWORKS)}
    nets = sorted(
        gap.index.unique("network"), key=lambda n: (rank.get(n, len(rank)), n)
    )
    bars_ = [
        (a, s)
        for a in _ordered(gap.index.unique("algorithm"))
        for s in ("no storage", "storage")
    ]
    style = dict(
        orientation="h", y=[[label(a) for a, _ in bars_], [s for _, s in bars_]],
        marker=dict(color=[color(a) for a, _ in bars_],
                    opacity=[1.0 if s == "storage" else 0.4 for _, s in bars_]),
    )  # fmt: skip
    n = len(nets)
    fig = make_subplots(
        rows=1, cols=2 * n, shared_yaxes=True, horizontal_spacing=0.02,
        subplot_titles=[SHORT_NAMES.get(net, net) for net in nets] * 2,
    )  # fmt: skip
    for i, net in enumerate(nets):
        x = np.array([v.get((a, net, s), np.nan) for a, s in bars_])
        name = SHORT_NAMES.get(net, net)
        fig.add_bar(
            row=1, col=i + 1, base=lo, x=x - lo, **style,
            text=["≤ " + _pow10(lo) if e <= -4 else "" for e in x],
            textposition="outside", textfont_size=9, cliponaxis=False,
            customdata=[gap.get((a, net, s), np.nan) for a, s in bars_],
            hovertemplate=f"%{{y}} · {name}: |gap| %{{customdata:.3g}} %<extra></extra>",
        )  # fmt: skip
        fig.add_bar(
            row=1, col=n + i + 1, x=[broken.get((a, net, s), np.nan) for a, s in bars_], **style,
            hovertemplate=f"%{{y}} · {name}: %{{x}} runs with a broken bound<extra></extra>",
        )  # fmt: skip
        ticks = axis["tickvals"][::2]
        fig.update_xaxes(
            tickvals=ticks, ticktext=[_pow10(k) for k in ticks], range=[lo, axis["range"][1]],
            row=1, col=i + 1,
        )  # fmt: skip
        fig.update_xaxes(range=[0, cells.size().max()], row=1, col=n + i + 1)
    fig.update_xaxes(title_text="median |gap| [%]", row=1, col=(n + 1) // 2)
    fig.update_xaxes(title_text="runs with a broken bound", row=1, col=n + (n + 1) // 2)
    fig.update_xaxes(tickangle=0, tickfont_size=9, showgrid=True)
    fig.update_yaxes(autorange="reversed")
    fig.update_annotations(font_size=11)
    fig.update_layout(
        showlegend=False, font_size=11, margin=dict(l=10, r=10, t=20, b=60)
    )
    save(fig, path, width=680, height=100 + 16 * len(bars_))  # full text width (D-623)


def standard_days(rows: pd.DataFrame, path: Path) -> None:
    """2026-12-15 plan C18 (D-624–D-629): the median |gap| per algorithm × network × day (topologies and storage
    pooled, D-626; failed = ∞ as ``quality``), a line per algorithm over the days in season order, a panel per
    network; a day's tick carries season, date and renewable share (available renewable energy / demand, from its
    central run, D-625)."""
    failed = rows.stop_reason.isin(FAILED) | rows.gap_pct.isna()
    of = {m: s for s, months in datasets.SEASONS.items() for m in months}
    meta = {
        r: json.loads((Path(r) / "meta.json").read_text())
        for r in rows.central_run.unique()
    }
    share = {r: m["renewable_available_mwh"] / m["demand_mwh"] for r, m in meta.items()}
    day = pd.to_datetime(rows.start)
    season = day.dt.month.map(of)
    # two lines, turned: three level lines of four days do not fit a ~90 px panel
    x = (season + " " + day.dt.strftime("%d %b").str.lstrip("0") + "<br>"
         + rows.central_run.map(share).map("{:.0%} RE".format))  # fmt: skip
    cells = rows.assign(
        gap_abs=rows.gap_pct.abs().where(~failed, np.inf),
        x=x,
        o=season.map(list(datasets.SEASONS).index),
    ).sort_values(["o", "start"])
    # sort=False: the days stay in season order
    gap = cells.groupby(["algorithm", "network", "x"], sort=False).gap_abs.median()
    v, axis = _log_axis(gap, 1e-4, "median |gap| [%]")
    title = axis.pop("title_text")
    lines = dict(
        list(pd.DataFrame({"v": v, "gap": gap}).groupby(level=["algorithm", "network"]))
    )
    rank = {n: i for i, n in enumerate(BATCH_NETWORKS)}
    nets = sorted(cells.network.unique(), key=lambda n: (rank.get(n, len(rank)), n))
    fig = make_subplots(
        rows=1, cols=len(nets), shared_yaxes=True, horizontal_spacing=0.03,
        subplot_titles=[SHORT_NAMES.get(n, n) for n in nets],
    )  # fmt: skip
    for i, net in enumerate(nets, 1):
        for alg in _ordered(cells.algorithm.unique()):
            if (line := lines.get((alg, net))) is None:
                continue
            fig.add_scatter(
                row=1, col=i, x=line.index.get_level_values("x"), y=line.v, mode="lines+markers",
                name=label(alg), legendgroup=alg, showlegend=i == 1,
                line=dict(color=color(alg), dash=DASHES.get(alg, "solid"), width=1.5), marker_size=5,
                customdata=line.gap,
                hovertemplate=f"{label(alg)} · %{{x}}: %{{customdata:.3g}} %<extra></extra>",
            )  # fmt: skip
        fig.update_xaxes(
            categoryorder="array",
            categoryarray=cells[cells.network == net].x.unique(),
            row=1,
            col=i,
        )
    fig.update_xaxes(tickangle=-90, tickfont_size=8)
    fig.update_yaxes(**axis, tickfont_size=9)
    fig.update_yaxes(title_text=title, col=1)
    fig.update_annotations(font_size=11)
    fig.update_layout(
        font_size=11, margin=dict(l=10, r=10, t=20, b=60),
        legend=dict(orientation="h", yref="container", y=0, yanchor="bottom", xref="container", x=0.03, font_size=9, entrywidth=85),
    )  # fmt: skip
    save(fig, path, width=340, height=360)  # one column (D-629)


def anytime(rows: pd.DataFrame, path: Path, axes: dict | None = None) -> None:
    """2026-12-09 D-516, D-519: median |gap| of the runs at every budget — one panel per trace
    column of *axes* (default iterations, messages (D-520), simulated time; one row, D-548),
    topologies pooled (as D-391). A stopped run keeps its last value; before its first trace row (no schedule yet) or
    after a failed stop it counts as ∞ (as D-429), and an ∞ median is not drawn. The HTML hover
    adds the quartiles."""
    # D-520: the trace has no message count — messages_sent pro-rated over the iterations;
    # 2026-12-14 D-599: simulated time in hop delays (D-398), as loss_convergence
    runs = [
        (r, t.assign(messages=t.iteration * r.messages_sent / max(r.iterations, 1),
                     hops=t.sim_time_s / hop_delay(r.loss_rate)))
        for r in rows.itertuples()
        if (t := read_trace(Path(r.run) / "trace.csv")) is not None
    ]  # fmt: skip
    if not runs:
        return
    axes = axes or {
        "iteration": "iteration", "messages": "messages sent (every hop)",
        "hops": "simulated time [hop delays]",
    }  # fmt: skip
    # 2026-12-11 D-548: one row, one shared y axis
    fig = make_subplots(
        rows=1, cols=len(axes), shared_yaxes=True, horizontal_spacing=0.03
    )
    top = 1e-4
    for i, col in enumerate(axes, 1):
        grid = _budgets(runs, col)
        for alg in _ordered({r.algorithm for r, _ in runs}):
            mine = [(r, t) for r, t in runs if r.algorithm == alg]
            med = _median_line(fig, mine, col, grid, alg, i == 1, row=1, col=i)
            top = np.nanmax([top, *med])
        # 2026-12-10 D-523: the x title under its panel
        fig.update_xaxes(title_text=axes[col], **_decades(grid), row=1, col=i)
    fig.update_yaxes(**_floor_log(top))
    fig.update_yaxes(title_text="median |gap| [%]", col=1)
    fig.update_layout(
        font_size=11, margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=-0.3, yanchor="top", x=0),
    )  # fmt: skip
    # 2026-12-11 D-548: full text width (as D-494)
    save(fig, path, width=680, height=280)


def _budgets(runs: list, col: str) -> np.ndarray:
    """200 log-spaced budgets of trace column *col* over *runs*' (row, trace) pairs."""
    lo = min(t[col][t[col] > 0].min() for _, t in runs)
    return np.geomspace(lo, max(t[col].iloc[-1] for _, t in runs), 200)


def _decades(grid: np.ndarray) -> dict:
    """A log x axis over *grid*, every decade a tick (2026-12-10 D-525)."""
    k = np.arange(np.floor(np.log10(grid[0])), np.ceil(np.log10(grid[-1])) + 1)
    return dict(type="log", tickvals=10.0**k, ticktext=[_pow10(e) for e in k])


def _median_line(
    fig, runs: list, key: str, grid, alg: str, legend: bool, **rc
) -> np.ndarray:
    """2026-12-09 D-516, D-519: the median |gap| of *runs* (one algorithm's (row, trace) pairs) at every
    *grid* value of trace column *key* as a line, quartiles in the hover; returns the median (NaN = ∞).
    A stopped run keeps its last value; before its first trace row or after a failed stop it is ∞."""
    ys = []
    for r, t in runs:
        g = np.abs(gap_pct(t.cost, r.central_cost))
        # index 0 = before the first row; a gap without a value (diverged) = ∞
        g = np.r_[np.inf, np.where(np.isnan(g), np.inf, g)]
        y = g[np.searchsorted(t[key], grid, side="right")]
        if r.stop_reason in FAILED:
            y[grid > t[key].iloc[-1]] = np.inf
        ys.append(y)
    q = np.quantile(ys, [0.25, 0.5, 0.75], axis=0, method="inverted_cdf")
    med = np.where(np.isinf(q[1]), np.nan, np.fmax(q[1], 1e-4))
    fig.add_scatter(
        x=grid, y=med, customdata=np.where(np.isinf(q), np.nan, q).T,
        hovertemplate=f"{alg}: %{{customdata[1]:.3g}} % (quartiles %{{customdata[0]:.3g}}"
        "–%{customdata[2]:.3g})<extra></extra>",
        mode="lines", line=dict(color=color(alg), dash=DASHES.get(alg), width=2),
        name=label(alg), legendgroup=alg, showlegend=legend, **rc,
    )  # fmt: skip
    return med


def loss_convergence(rows: pd.DataFrame, path: Path) -> None:
    """2026-12-11 D-558: median |gap| vs. simulated time in hop delays (D-432) on the complete topology —
    rows drop / resend, columns the loss rates; 2026-12-14 D-607: no 0 % column, the lossless medians as
    thin grey lines in every panel (one legend entry); networks, days, storage and seeds pooled (D-428)."""
    c = rows[rows.topology == "complete"]
    runs = [
        (r, t.assign(hops=t.sim_time_s / hop_delay(r.loss_rate)))
        for r in c.itertuples()
        if (t := read_trace(Path(r.run) / "trace.csv")) is not None
    ]  # fmt: skip
    if not runs:
        return
    rates, grid = sorted({r.loss_rate for r, _ in runs} - {0}), _budgets(runs, "hops")
    lossless = [(r, t) for r, t in runs if r.loss_rate == 0]
    top = 1e-4
    # 2026-12-14 D-604: one y title for both rows (x: under the middle column, below)
    fig = make_subplots(
        rows=2, cols=len(rates), shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.02,
        vertical_spacing=0.06, column_titles=[f"loss {100 * r:g} %" for r in rates],
        row_titles=["drop", "resend"], y_title="median |gap| [%]",
    )  # fmt: skip
    for row, resend in ((1, False), (2, True)):
        for i, rate in enumerate(rates, 1):
            here = [
                (r, t) for r, t in runs if r.loss_rate == rate and r.resend == resend
            ]
            for part, grey in (
                (lossless, True),
                (here, False),
            ):  # grey first: under the lossy lines
                algs = _ordered({r.algorithm for r, _ in part})
                for alg in algs:
                    mine = [(r, t) for r, t in part if r.algorithm == alg]
                    legend = row == 1 and i == 1 and (not grey or alg == algs[0])
                    med = _median_line(
                        fig, mine, "hops", grid, alg, legend, row=row, col=i
                    )
                    top = np.nanmax([top, *med])
                    if grey:
                        fig.data[-1].update(
                            line_color="#bbbbbb", line_width=1, name="lossless",
                            legendgroup="lossless", legendrank=2000,  # last in the legend
                        )  # fmt: skip
    fig.update_xaxes(**_decades(grid))
    fig.update_xaxes(
        title_text="sim. time [hop delays]", row=2, col=(len(rates) + 1) // 2
    )
    fig.update_yaxes(**_floor_log(top))
    fig.update_annotations(font_size=11)  # the row / column titles
    # the y title at the axis-title size (plotly: 1.2 × font), left of the widest tick label (≤ 10⁻⁴)
    fig.update_annotations(selector=dict(textangle=-90), font_size=13, xshift=-55)
    fig.update_layout(
        font_size=11, margin=dict(l=70, r=10, t=20, b=10),
        legend=dict(orientation="h", y=-0.2, yanchor="top", x=0),
    )  # fmt: skip
    save(fig, path, width=680, height=420)  # full text width (as D-494)


def _box_panel(fig, df: pd.DataFrame, value: str, title: str, order: list, row: int = 1,
               floor: float | None = None, points: str = "all") -> None:  # fmt: skip
    """2026-12-11 D-557, D-558: one box per algorithm side by side per ``df.x`` (*order*), on log₁₀ of
    column *value* clipped at *floor* — Tukey on the log values: plotly's whiskers on a log axis would use
    the linear IQR; ∞ (a diverged run, D-429) one decade above the largest finite value."""
    v, yaxis = _log_axis(df[value], floor, title)
    for alg in _ordered(df.algorithm.unique()):
        m = df.algorithm == alg
        fig.add_box(
            x=df["x"][m], y=v[m], name=label(alg), legendgroup=alg, showlegend=row == 1, meta=f"{row} {alg}",
            marker=dict(color=color(alg), size=3), line_width=1, boxpoints=points, jitter=0.3,
            pointpos=-1.6 if points == "all" else 0, row=row, col=1,
            offsetgroup=alg,  # 2026-12-14 D-574: boxmode="group" alone groups the boxes of all panels together
        )  # fmt: skip
    fig.update_yaxes(**yaxis, row=row, col=1)
    fig.update_xaxes(categoryorder="array", categoryarray=order, row=row, col=1)
    fig.update_layout(boxmode="group")


def _log_axis(
    values: pd.Series, floor: float | None, title: str
) -> tuple[pd.Series, dict]:
    """log₁₀ of *values* clipped at *floor*, ∞ (a diverged run, D-429) one decade above the largest
    finite value, and the y axis for it: a tick per decade, "≤" at the floor (D-557)."""
    v = np.log10(values.clip(lower=floor) if floor else values)
    finite = v[np.isfinite(v)]
    lo, hi = np.floor(finite.min()), np.ceil(finite.max())
    cap = hi + 1 if np.isinf(v).any() else None
    if cap is not None:
        v = v.replace(np.inf, cap)
    k = np.arange(lo, hi + 1)
    text = [_pow10(e) for e in k]
    if floor and lo <= np.log10(floor):
        text[0] = "≤ " + text[0]
    return v, dict(
        title_text=title, tickvals=[*k, *([] if cap is None else [cap])],
        ticktext=[*text, *([] if cap is None else ["∞ diverged"])],
        # 2026-12-14 D-603: the axis ends just above the data, not at the decade above it
        range=[lo - 0.3, finite.max() + 0.2 if cap is None else cap + 0.3],
    )  # fmt: skip


def _by_network(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """*df* with x = the network's short name (D-527), and the batch networks' order (D-526)."""
    order = [SHORT_NAMES.get(n, n) for n in BATCH_NETWORKS if n in set(df.network)]
    order += sorted(set(df.network) - set(BATCH_NETWORKS))
    return df.assign(x=df.network.map(lambda n: SHORT_NAMES.get(n, n))), order


def _box_layout(fig, path: Path, height: int) -> None:
    fig.update_layout(
        font_size=11, margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", y=-0.12, yanchor="top", x=0),
    )  # fmt: skip
    save(fig, path, width=680, height=height)  # full text width (as D-494)


#: 2026-12-14 C14 D-584: the tuning figure's marker per topology; "all" = the same result on every topology
TOPOLOGY_SYMBOLS = {
    "complete": "circle", "grid": "square", "ring": "triangle-up", "all topologies": "diamond",
}  # fmt: skip


def _tuning_rows(sweeps: list, every: bool) -> tuple[pd.DataFrame | None, list]:
    """The batch-network sweeps' rows (D-436) — the chosen set's, or *every* candidate's (2026-12-14 C14
    D-586: every candidate × tuning day that ran, no pilot runs) — without skipped days, with ``gap_abs``
    = |gap| in % (failed = ∞, D-429) and x = the network's short name."""
    rows = [
        (t if every else t[t.candidate == chosen(r)]).assign(
            algorithm=r["args"]["algorithm"], network=r["args"]["network"],
            topology=r["args"]["topology"], tier=r.get("tier"),  # 2026-12-15 D-639
        )
        for _, r, t, _ in sweeps
        if r["args"]["network"] in BATCH_NETWORKS
    ]  # fmt: skip
    if not rows:
        return None, []
    df = pd.concat(rows)
    df = df[df.status != "skipped"].copy()  # a pruned day did not run
    df["gap_abs"] = (df.gap.abs() * 100).where(
        (df.status != "failed") & df.gap.notna(), np.inf
    )
    return _by_network(df)


def _tuning_pos(order: list, x: str, i: int, n: int) -> float:
    """The x position of algorithm *i* of *n* at network *x*."""
    return order.index(x) + (i - (n - 1) / 2) * 0.15


def _tuning_layout(fig, order: list, yaxis: dict, path: Path) -> None:
    """The tuning figures' axes: networks at 0, 1, 2, the log |gap| axis, the target dotted (D-514)."""
    fig.add_hline(
        y=np.log10(EPS * 100), line_dash="dot", line_color="#555", line_width=1
    )
    fig.update_yaxes(**yaxis)
    fig.update_xaxes(
        tickvals=list(range(len(order))), ticktext=order, range=[-0.5, len(order) - 0.5],
        showgrid=False, zeroline=False,
    )  # fmt: skip
    _box_layout(fig, path, 340)


def tuning(sweeps: list, path: Path, every: bool = False) -> None:
    """|gap| of each batch-network sweep's chosen set on its tuning days (D-555, D-568; failed = ∞, D-429;
    the tuning target dotted, D-514); *every*: of every candidate that ran (2026-12-14 C14 D-586, D-588).
    2026-12-14 C14 D-584 (was boxes, D-557): one marker per algorithm × network × topology at the median
    of the runs, a bar over their range — a box pooled three tuned sets; an algorithm whose runs are equal
    (within 0.2 %) on every topology (exchange ADMM) drawn once; floor 10⁻⁸ % (the sweeps run the full
    budget with the stop rules off, D-196)."""
    df, order = _tuning_rows(sweeps, every)
    if df is None:
        return
    df["v"], yaxis = _log_axis(df.gap_abs, 1e-8, "|gap| [%]")
    algs = _ordered(df.algorithm.unique())
    fig, used, hollow_used = go.Figure(), set(), False
    for i, alg in enumerate(algs):
        cells = []  # (x position, topology, median, low, high, symbol)
        for x, net in df[df.algorithm == alg].groupby("x"):
            days = {top: sorted(g.v) for top, g in net.groupby("topology")}
            tiers = net.groupby("topology").tier.first()
            first = next(iter(days.values()))
            # equal within 0.2 % (log₁₀ 1e-3): exchange ADMM's topologies differ by rounding only
            if len(days) > 1 and all(
                len(d) == len(first) and np.allclose(d, first, atol=1e-3)
                for d in days.values()
            ):
                days = {"all topologies": first}
                tiers = {"all topologies": tiers.max()}
            for top, d in days.items():
                shift = {"complete": -0.04, "ring": 0.04}.get(top, 0.0)
                pos = _tuning_pos(order, x, i, len(algs)) + shift
                # 2026-12-15 D-639 (Rico: "some gaps look high"): hollow = tier 3, no candidate kept the balance
                hollow = not every and tiers[top] == 3
                symbol = TOPOLOGY_SYMBOLS[top] + ("-open" if hollow else "")
                cells.append((pos, top, np.median(d), min(d), max(d), symbol))
        pos, top, med, low, high, symbol = map(list, zip(*cells, strict=True))
        used.update(top)
        fig.add_scatter(
            x=pos, y=med, mode="markers", name=label(alg), legendgroup=alg, meta=alg, showlegend=False,
            marker=dict(color=color(alg), size=6, symbol=symbol),
            error_y=dict(type="data", symmetric=False, array=np.subtract(high, med),
                         arrayminus=np.subtract(med, low), width=0, thickness=1),
            customdata=[t + (", tier 3" if s.endswith("-open") else "") for t, s in zip(top, symbol, strict=True)],
            hovertemplate="%{customdata}: 10^%{y:.1f} %<extra></extra>",
        )  # fmt: skip
        hollow_used = hollow_used or any(s.endswith("-open") for s in symbol)
        # the legend takes the first point's symbol: its own entry, filled (D-639)
        fig.add_scatter(
            x=[None], y=[None], mode="markers", name=label(alg), legendgroup=alg,
            marker=dict(color=color(alg), size=6, symbol=symbol[0].removesuffix("-open")),
        )  # fmt: skip
    for top in [t for t in TOPOLOGY_SYMBOLS if t in used]:  # the symbol legend
        fig.add_scatter(
            x=[None], y=[None], mode="markers", name=top,
            marker=dict(color="#555", size=6, symbol=TOPOLOGY_SYMBOLS[top]),
        )  # fmt: skip
    if hollow_used:  # D-639
        fig.add_scatter(
            x=[None], y=[None], mode="markers", name="balance not kept (tier 3)",
            marker=dict(color="#555", size=6, symbol="circle-open"),
        )  # fmt: skip
    _tuning_layout(fig, order, yaxis, path)


def tuning_violin(sweeps: list, path: Path) -> None:
    """2026-12-14 C14 D-587: |gap| of every candidate × tuning day that ran (D-586), one violin per algorithm
    × network on log₁₀ |gap| clipped at 10⁻⁸ %, topologies pooled, a box of the quartiles inside; the
    diverged runs (∞, D-429) one ✕ on the "∞ diverged" row with their count. The final sweeps only: *sweeps* =
    the ``sweep.json`` under the ``esb-plot sweeps`` root (``hpc-results/sweeps``, not its ``archive/``, D-590)."""
    df, order = _tuning_rows(sweeps, every=True)
    if df is None:
        return
    df["v"], yaxis = _log_axis(df.gap_abs, 1e-8, "|gap| [%]")
    algs = _ordered(df.algorithm.unique())
    fig = go.Figure()
    for i, alg in enumerate(algs):
        for k, (x, net) in enumerate(df[df.algorithm == alg].groupby("x")):
            pos = _tuning_pos(order, x, i, len(algs))
            ok = net[np.isfinite(net.gap_abs)]
            fig.add_violin(
                x=[pos] * len(ok), y=ok.v, width=0.14, name=label(alg), legendgroup=alg,
                showlegend=k == 0, meta=alg, line=dict(color=color(alg), width=1),
                fillcolor=color(alg), opacity=0.7, points=False, spanmode="hard",
                box=dict(visible=True, width=0.35), meanline_visible=False,
            )  # fmt: skip
            bad = net.v[np.isinf(net.gap_abs)]
            if len(bad):
                fig.add_scatter(
                    x=[pos], y=[bad.iloc[0]], mode="markers+text", text=[str(len(bad))],
                    textposition="middle right", marker=dict(color=color(alg), symbol="x", size=6),
                    legendgroup=alg, showlegend=False, meta=f"{alg} diverged",
                )  # fmt: skip
    _tuning_layout(fig, order, yaxis, path)


def quality(rows: pd.DataFrame, path: Path) -> None:
    """2026-12-11 D-556, D-557: the lossless runs — |gap| of the final schedule (failed = ∞, D-429) and
    whole-run simulated time in hop delays (D-516, D-599), one box per algorithm per network, topologies pooled, every run a
    point."""
    failed = rows.stop_reason.isin(FAILED) | rows.gap_pct.isna()
    df, order = _by_network(
        rows.assign(
            gap_abs=rows.gap_pct.abs().where(~failed, np.inf),
            hops=rows.sim_time_s / rows.loss_rate.map(hop_delay),  # 2026-12-14 D-599
        )
    )
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06)
    _box_panel(fig, df, "gap_abs", "|gap| [%]", order, floor=1e-4)
    _box_panel(fig, df, "hops", "simulated time [hop delays]", order, row=2)
    # 2026-12-14 D-605: the runs that used up their iteration budget sit on one line — mark and name it
    budget = df[df.stop_reason == "max_iter"]
    if not budget.empty:
        fig.add_hline(
            y=np.log10(budget.hops.median()), line_dash="dot", line_color="#555", line_width=1,
            annotation_text=f"budget: {budget.iterations.max():,.0f} iterations".replace(",", " "),
            annotation_position="top right", annotation_font_color="#555", row=2, col=1,
        )  # fmt: skip
    _box_layout(fig, path, 520)


def _floor_log(top: float) -> dict:
    """A log axis from the 10⁻⁴ floor (D-517) to just above *top* (2026-12-14 D-603: not the decade
    above it), every decade a tick."""
    hi = max(np.log10(top), -3)
    ticks = 10.0 ** np.arange(-4, np.ceil(hi) + 1)
    return dict(
        type="log", range=[-4.3, hi + 0.2], tickvals=ticks,
        ticktext=["≤ " + _pow10(-4), *[_pow10(k) for k in np.log10(ticks[1:])]],
    )  # fmt: skip


def feasibility(rows: pd.DataFrame, path: Path) -> None:
    """2026-12-11 D-550: one point per run with a gap — |gap| vs. power-balance error, both clipped
    at 10⁻⁴; ● gap ≥ 0, ▼ gap < 0 (unserved demand makes a schedule cheaper), hollow = a unit or
    storage bound broken by more than ``LIMIT_TOL``; topologies pooled."""
    rows = rows.dropna(subset=["gap_pct", "imbalance_pct"])
    if rows.empty:
        return
    x, y = np.fmax(rows.gap_pct.abs(), 1e-4), np.fmax(rows.imbalance_pct, 1e-4)
    broken = np.fmax(rows.limit_violation_mw, rows.soc_violation_mwh) > LIMIT_TOL
    symbol = [
        ("triangle-down" if g < 0 else "circle") + ("-open" if b else "")
        for g, b in zip(rows.gap_pct, broken, strict=True)
    ]
    rows = rows.assign(x=x, y=y, symbol=symbol)
    fig = go.Figure()
    for alg in _ordered(rows.algorithm.unique()):
        r = rows[rows.algorithm == alg]
        fig.add_scatter(
            x=r.x, y=r.y, mode="markers", name=label(alg), customdata=r[["gap_pct", "imbalance_pct", "run"]],
            marker=dict(color=color(alg), symbol=r.symbol, size=6, line=dict(width=1, color=color(alg))),
            hovertemplate=f"{label(alg)}: gap %{{customdata[0]:.3g}} %, balance %{{customdata[1]:.3g}} %"
            "<br>%{customdata[2]}<extra></extra>", legendgroup=alg, showlegend=False,
        )  # fmt: skip
        # the legend key a filled circle: plotly would show the trace's first symbol
        fig.add_scatter(
            x=[None], y=[None], mode="markers", name=label(alg), legendgroup=alg,
            marker=dict(color=color(alg), symbol="circle", size=6),
        )  # fmt: skip
    for name, sym in (
        ("gap ≥ 0", "circle"),
        ("gap < 0", "triangle-down"),
        ("bound broken", "circle-open"),
    ):
        fig.add_scatter(
            x=[None], y=[None], mode="markers", name=name, marker=dict(color="#888888", symbol=sym, size=6),
            legend="legend2",
        )  # fmt: skip
    fig.update_xaxes(title_text="|gap| [%]", **_floor_log(x.max()))
    fig.update_yaxes(
        title_text="power-balance error [% of demand]", **_floor_log(y.max())
    )
    fig.update_layout(
        font_size=11, margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=-0.2, yanchor="top", x=0),
        # 2026-12-14 D-602: the marker keys inside the empty top-left corner — the legend took 40 % of the height
        legend2=dict(x=0.01, y=0.99, xanchor="left", yanchor="top", bgcolor="rgba(255,255,255,0.8)"),
    )  # fmt: skip
    save(fig, path, width=340, height=380)  # one column


def networks(root: Path, out: Path | None = None) -> None:
    """2026-12-11 D-544–D-547: the batch networks side by side — buses at the x, y of their PyPSA source
    (SYN-50 has none: a seeded spring layout, D-545), lines = the grid topology; a pie per bus, its area ∝
    the bus's peak demand within its network (D-546), its slices = the shares of the bus's capacity by band
    (D-532 colours, D-551)."""
    fig = make_subplots(rows=1, cols=len(BATCH_NETWORKS), horizontal_spacing=0.02)
    shown, titles = set(), []
    for i, name in enumerate(BATCH_NETWORKS, 1):
        net = load_network(datasets.prepared_path(name))
        comps = net.components
        buses = sorted(
            {c.bus for c in comps.values()} | {b for line in net.lines for b in line}
        )
        xy = pypsa.Network(datasets.NETWORKS[name]).buses.loc[buses, ["x", "y"]]
        schematic = not xy.abs().to_numpy().any()
        if schematic:  # D-545
            g = nx.Graph(net.lines)
            g.add_nodes_from(buses)
            xy = pd.DataFrame(nx.spring_layout(g, seed=0), index=["x", "y"]).T.loc[
                buses
            ]
        titles.append(SHORT_NAMES[name] + (" (schematic)" if schematic else ""))
        demand = pd.Series(0.0, index=buses)
        loads = pd.DataFrame({c.bus: c.p_max for c in comps.values() if c.kind == LOAD})
        demand.update(loads.T.groupby(level=0).sum().T.max())
        band = _bands(name)
        cap = pd.DataFrame(
            [(c.bus, band[cid], c.p_max.max()) for cid, c in comps.items() if c.kind != LOAD],
            columns=["bus", "band", "mw"],
        ).groupby(["bus", "band"]).mw.sum()  # fmt: skip
        # 2026-12-11 D-551: the shares of each bus's capacity by band, a bus without units one grey pie
        share = cap.unstack(fill_value=0.0).reindex(buses, fill_value=0.0)
        share = share.div(share.sum(axis=1), axis=0).fillna(0.0)
        share["no units"] = (share.sum(axis=1) == 0).astype(float)
        share = share[
            [b for b in BANDS if b in share] + sorted(set(share) - set(BANDS))
        ]
        lx, ly = [], []
        for a, b in net.lines:
            lx += [xy.x[a], xy.x[b], None]
            ly += [xy.y[a], xy.y[b], None]
        rc = dict(row=1, col=i)
        fig.add_scatter(
            x=lx, y=ly, mode="lines", line=dict(color="#bbbbbb", width=0.7), hoverinfo="skip",
            showlegend=False, **rc,
        )  # fmt: skip
        # equal distances: 1° of latitude spans 1 / cos(latitude) times a degree of longitude
        ratio = 1.0 if schematic else 1 / np.cos(np.radians(xy.y.mean()))
        # D-551: plotly has no pie markers — each slice a filled wedge in data units, y shrunk by the
        # ratio so the pie stays round; radius from the panel's span, area ∝ demand (D-546)
        span = max(np.ptp(xy.x), np.ptp(xy.y) * ratio)
        radius = span * (0.01 + 0.03 * np.sqrt(demand / demand.max()))
        wedges = {b: ([], []) for b in share}
        for bus, row in share.iterrows():
            x0, y0, r, a = xy.x[bus], xy.y[bus], radius[bus], 0.0
            for b, f in row[row > 0].items():
                t = np.pi / 2 - 2 * np.pi * np.linspace(
                    a, a + f, int(f * 32) + 2
                )  # clockwise from 12
                wedges[b][0].extend([x0, *(x0 + r * np.cos(t)), x0, None])
                wedges[b][1].extend([y0, *(y0 + r / ratio * np.sin(t)), y0, None])
                a += f
        for b, (wx, wy) in wedges.items():
            if wx:
                fig.add_scatter(
                    x=wx, y=wy, mode="lines", fill="toself", fillcolor=BANDS.get(b, ("#dddddd",))[0],
                    line=dict(width=0.3, color="white"), name=b, showlegend=False,
                    hoverinfo="skip", **rc,
                )  # fmt: skip
                shown.add(b)
        text = [
            f"{bus}: peak demand {demand[bus]:.0f} MW<br>"
            + "<br>".join(f"{b} {f:.0%}" for b, f in share.loc[bus].items() if f > 0)
            for bus in buses
        ]
        fig.add_scatter(
            x=xy.x, y=xy.y, mode="markers", marker=dict(size=8, opacity=0), text=text,
            hovertemplate="%{text}<extra></extra>", showlegend=False, **rc,
        )  # fmt: skip
        fig.update_xaxes(visible=False, **rc)
        fig.update_yaxes(
            visible=False,
            scaleanchor="x" if i == 1 else f"x{i}",
            scaleratio=ratio,
            **rc,
        )
    for i, t in enumerate(titles, 1):
        fig.add_annotation(
            text=t, xref=f"x{i if i > 1 else ''} domain", yref="paper", x=0.5, y=1.0, yanchor="bottom",
            showarrow=False, font_size=11,
        )  # fmt: skip
    # 2026-12-11 D-553: the legend as one line of text, so all bands fit in one row (plotly's legend
    # reserves 40 px per entry for its symbol); hence no interactive legend in the HTML
    bands = [b for b in BANDS if b in shown] + sorted(shown - set(BANDS))
    fig.add_annotation(
        text="\u2003".join(
            f'<span style="color:{BANDS.get(b, ("#dddddd",))[0]};font-size:15px">■</span> {b}' for b in bands
        ),
        xref="paper", yref="paper", x=0.5, y=-0.02, yanchor="top", showarrow=False, font_size=11,
    )  # fmt: skip
    fig.update_layout(
        font_size=11, margin=dict(l=10, r=10, t=25, b=40), showlegend=False
    )  # fmt: skip
    save(
        fig,
        (out or root / "plots") / "networks",
        width=680,
        height=280,  # 2026-12-14 C15 D-596: --out
    )  # D-547: full text width
    networks_table(
        root, out or root / "plots"
    )  # 2026-12-14 plan C16 D-609: the paper's Table 2


#: 2026-12-14 plan C16 D-613: Table 2's quantities, one row each (D-616: transposed, one value per cell — the
#: draft's 9 columns are 900 pt wide, acmart's text 506 pt); the run rows "–" without central runs
TABLE_ROWS = (
    "agents", "grid edges", "units dispatched", "units pre-dispatched", "thermal capacity (GW)",
    "renewable capacity (GW)", "storage capacity (GW)", "storage energy (GWh)", "peak load (GW)",
    "demand per day (GWh)", "C* without storage (M€)", "C* with storage (M€)",
)  # fmt: skip


def networks_table(root: Path, out: Path) -> None:
    """2026-12-14 plan C16 (D-609–D-614, D-616): the paper's Table 2, a column per batch network — the agents and
    edges of the grid topology (D-612), the units dispatched / pre-dispatched (P2), capacity by kind and storage
    energy from the prepared file; peak load, demand per day and C* without / with storage over ROOT's central runs
    (D-614: their days) → ``networks_table.csv`` and a booktabs ``networks_table.tex`` for ``\\input`` (D-610)."""
    runs = load_runs(root) if root.is_dir() else pd.DataFrame()
    central = runs[runs.algorithm == "central"] if len(runs) else pd.DataFrame()
    table = {}
    for name in BATCH_NETWORKS:
        net = load_network(datasets.prepared_path(name))
        grid = topology_graph(net, "grid")
        units = [c for c in net.components.values() if c.kind != LOAD]
        pre = sum(c.kind != STORAGE and predispatched(c.kind, c.cost[0]) for c in units)
        gw = [
            sum(c.params["p_nom"] for c in units if c.kind == k) / 1e3
            for k in (THERMAL, RENEWABLE, STORAGE)
        ]
        gwh = (
            sum(
                c.params["p_nom"] * c.params["max_hours"]
                for c in units
                if c.kind == STORAGE
            )
            / 1e3
        )
        col = dict.fromkeys(TABLE_ROWS, "–") | dict(zip(TABLE_ROWS, (
            grid.number_of_nodes(), grid.number_of_edges(), len(units) - pre, pre, *(f"{v:.1f}" for v in gw),
            f"{gwh:.1f}",
        )))  # fmt: skip
        mine = central[central.network == name] if len(central) else central
        if len(mine):
            days = mine.drop_duplicates(["start", "hours"]).itertuples()
            peak = max(
                sum(c.p_max for c in window(net, d.start, d.hours).components.values() if c.kind == LOAD).max()
                for d in days
            )  # fmt: skip
            col |= dict(zip(TABLE_ROWS[8:], (
                f"{peak / 1e3:.1f}", _span(mine.demand_mwh / 1e3, ".1f"),
                *(_span(mine.total_cost[mine.storage == s] / 1e6, ".2f") for s in (False, True)),
            )))  # fmt: skip
        table[SHORT_NAMES[name]] = col
    df = pd.DataFrame(table)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "networks_table.csv")
    lines = [["", *df.columns], *([n, *map(str, r)] for n, r in df.iterrows())]
    tex = [" & ".join(cells).replace("–", "--").replace("€", r"\texteuro{}").replace("C*", r"$C^\ast$") + r" \\"
           for cells in lines]  # fmt: skip
    (out / "networks_table.tex").write_text(
        "% esb-plot networks (plan C16, D-610): redrawn from the prepared networks and the central runs\n"
        f"\\begin{{tabular}}{{l{'r' * len(df.columns)}}}\n\\toprule\n{tex[0]}\n\\midrule\n"
        + "\n".join(tex[1:]) + "\n\\bottomrule\n\\end{tabular}\n"
    )  # fmt: skip
    print(out / "networks_table.tex")


def _span(values: pd.Series, fmt: str) -> str:
    """The range lo–hi of *values*; "–" without any."""
    return f"{values.min():{fmt}}–{values.max():{fmt}}" if len(values) else "–"


#: 2026-12-10 D-532: the dispatch figure's bands, bottom to top, and the carriers in each; renewables =
#: the pre-dispatched units (rules.predispatched), a carrier without a band is its own band (grey)
BANDS = {
    "renewables": ("#7fbf7b", ()),
    "biomass, waste": ("#b8a07a", ("biomass", "waste")),
    "lignite, coal": ("#6b6b6b", ("lignite", "coal")),
    "thermal": ("#8c8c8c", ("thermal",)),  # SYN-50's one carrier
    "gas (CCGT)": ("#e6ab02", ("CCGT",)),
    "gas (OCGT), oil": ("#d95f02", ("OCGT", "oil")),
    "storage": ("#7570b3", ("battery", "PHS")),
}


@functools.cache
def _bands(network: str) -> dict[str, str]:
    """Unit id → band of *network* (its prepared file)."""
    band = {c: b for b, (_, cs) in BANDS.items() for c in cs}
    return {
        cid: "renewables" if predispatched(c.kind, c.cost[0])
        else band.get(c.params.get("carrier"), c.params.get("carrier") or cid)
        for cid, c in load_network(datasets.prepared_path(network)).components.items()
    }  # fmt: skip


def dispatch(case: pd.DataFrame, path: Path) -> None:
    """2026-12-10 D-530–D-533: one day's schedule of every run of *case* (one network, day, storage
    and topology) next to central's — the bands stacked in GW (a negative part, e.g. charging, below
    0), demand as a black step line; four panels per row, the legend in the last cell."""
    order = _ordered(case.algorithm.unique())  # 2026-12-15 C19 D-631: as every figure
    case = case.sort_values(
        "algorithm", key=lambda a: a.map(order.index), kind="stable"
    )
    twice = case.algorithm.duplicated(keep=False)  # a variant's panel names it
    panels = [("central", case.central_run.iloc[0])] + [
        (label(r.algorithm) + (f" [{r.variant}]" if t else ""), r.run)
        for r, t in zip(case.itertuples(), twice, strict=True)
    ]
    cols, n = 4, len(panels)
    rows = n // cols + 1  # ≥ 1 empty cell at the end: the legend's
    # 2026-12-14 D-604: one y title, one x title (under the middle panel of the bottom row)
    fig = make_subplots(
        rows=rows, cols=cols, shared_yaxes="all", subplot_titles=[t for t, _ in panels],
        specs=[[{} if r * cols + c < n else None for c in range(cols)] for r in range(rows)],
        vertical_spacing=0.12, horizontal_spacing=0.02, y_title="GW",
    )  # fmt: skip
    mid = n - 1 - ((n - 1) % cols) // 2
    band, shown = _bands(case.network.iloc[0]), set()
    for k, (title, run) in enumerate(panels):
        s = pd.read_csv(Path(run) / "schedule.csv", index_col=0)
        units = s.drop(columns=["residual", *s.filter(like="soc:").columns]).fillna(0)
        gw = units.T.groupby(lambda c: band.get(c, c)).sum().T / 1e3
        demand = (units.sum(axis=1) - s.residual) / 1e3
        x = np.arange(len(s) + 1)  # hour steps, the last one drawn to its end
        rc = dict(row=k // cols + 1, col=k % cols + 1)
        for b in [b for b in BANDS if b in gw] + sorted(set(gw) - set(BANDS)):
            v = np.r_[gw[b], gw[b].iloc[-1]]
            for part, y in (("+", np.fmax(v, 0)), ("−", np.fmin(v, 0))):
                if part == "−" and not (y < 0).any():
                    continue
                fig.add_scatter(
                    x=x, y=y, stackgroup=part, mode="none", line_shape="hv",
                    fillcolor=BANDS.get(b, ("#bbbbbb",))[0], name=b, legendgroup=b,
                    showlegend=b not in shown, hovertemplate=f"{b}: %{{y:.3g}} GW<extra>{title}</extra>",
                    **rc,
                )  # fmt: skip
                shown.add(b)
        fig.add_scatter(
            x=x, y=np.r_[demand, demand.iloc[-1]], mode="lines", name="demand", legendgroup="demand",
            line=dict(color="black", width=1.5, shape="hv"), showlegend=k == 0,
            hovertemplate=f"demand: %{{y:.3g}} GW<extra>{title}</extra>", **rc,
        )  # fmt: skip
        # hour ticks under each column's lowest panel only (the last row has empty cells)
        fig.update_xaxes(
            range=[0, len(s)], tickvals=list(range(0, len(s), 6)),
            showticklabels=k + cols >= n, title_text="hour" if k == mid else None, **rc,
        )  # fmt: skip
    fig.update_annotations(font_size=11)  # the panel titles
    # the y title at the axis-title size (plotly: 1.2 × font), left of the tick labels
    fig.update_annotations(selector=dict(textangle=-90), font_size=13, xshift=-30)
    r = case.iloc[0]
    fig.update_layout(
        title=f"dispatch — {SHORT_NAMES.get(r.network, r.network)} {r.start[:10]}, "
        f"{'with' if r.storage else 'without'} storage, {r.topology}",
        # no gap between the legend groups: with it the legend outgrew its cell
        font_size=11,
        legend=dict(x=1, xanchor="right", y=0, yanchor="bottom", tracegroupgap=0),
    )  # fmt: skip
    # D-494: the PDF at full text width, its title in the caption
    save(
        fig, path, width=680, height=190 * rows + 50,
        pdf_layout=dict(title_text="", margin=dict(l=45, r=10, t=25, b=10)),  # D-604: l for the y title
    )  # fmt: skip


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
                name=label(alg), legendgroup=alg, showlegend=i == 1, row=i, col=1,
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


def loss(rows: pd.DataFrame, path: Path) -> None:
    """D-426–D-433: |gap| under drop (top) and simulated time under resend ÷ the lossless run
    (bottom) vs. loss rate; complete topology, networks pooled; 2026-12-11 D-558: one box per algorithm
    (supersedes D-434's whiskers), outliers as points."""
    c = rows[rows.topology == "complete"].copy()
    failed = c.stop_reason.isin(FAILED) | c.gap_pct.isna()
    c["gap"] = c.gap_pct.abs().where(~failed, np.inf)  # D-429, D-430
    # D-432: simulated time in hop delays (D-398) ÷ the same instance's lossless run
    c["hops"] = c.sim_time_s / c.loss_rate.map(hop_delay)
    key = ["network", "algorithm", "variant", "start", "storage"]
    c = c.join(c[c.loss_rate == 0].set_index(key).hops.rename("base"), on=key)
    c["time"] = c.hops / c.base
    # D-431: the rates evenly spaced, as categories
    c["x"] = c.loss_rate.map(lambda r: f"{100 * r:g} %")
    order = [f"{100 * r:g} %" for r in sorted(c.loss_rate.unique())]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06)
    # 2026-12-10 D-523: the mode in the axis titles
    drop = c[~c.resend]
    _box_panel(
        fig, drop, "gap", "|gap| [%] (drop)", order, floor=1e-4, points="outliers"
    )
    time = c[c.resend | (c.loss_rate == 0)].dropna(subset="time")
    title = "simulated time<br>÷ lossless (resend)"
    _box_panel(fig, time, "time", title, order, row=2, points="outliers")
    med = drop.groupby("x").time.median()
    fig.add_scatter(
        x=med.index, y=np.log10(med), meta="2 drop", name="drop (all)", mode="lines",
        line=dict(color="#7f7f7f", width=1.5), row=2, col=1, legend="legend2",
    )  # fmt: skip
    fig.update_xaxes(title_text="message loss", row=2, col=1)
    fig.update_layout(
        font_size=11, margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", y=-0.15, x=0),
        # 2026-12-14 D-602: the drop line's key inside the bottom panel's empty top-left corner (y: the
        # top of its domain, make_subplots' vertical_spacing 0.06) — the legend took 25 % of the height
        legend2=dict(x=0.01, y=0.47, xanchor="left", yanchor="top", bgcolor="rgba(255,255,255,0.8)"),
    )  # fmt: skip
    save(fig, path, width=340, height=505)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    sub.add_parser("sweeps", help="esb-tune records").add_argument(
        "root", nargs="?", default="outputs/sweeps"
    )
    sub.add_parser("runs", help="esb-run folders").add_argument(
        "root", nargs="?", default="outputs"
    )
    # 2026-12-11 D-544
    sub.add_parser("networks", help="maps of the batch networks").add_argument(
        "root", nargs="?", default="outputs"
    )
    for s in sub.choices.values():  # 2026-12-14 C15 D-596
        s.add_argument("--out", type=Path, help="figures folder (default: ROOT/plots)")
    args = parser.parse_args(argv)
    {"sweeps": plot_sweeps, "runs": plot_runs, "networks": networks}[args.what](
        Path(args.root), args.out
    )


if __name__ == "__main__":
    main()
