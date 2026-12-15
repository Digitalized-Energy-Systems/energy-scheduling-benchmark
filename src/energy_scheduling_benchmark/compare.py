"""esb-compare: cost gap of every run vs. its central optimum (TODO Next #10, decided 2026-11-09).

Read-only over ``<root>/<network>/<algorithm>/<run>/meta.json``. Each run is paired with the
central run of the same network, window (start, hours), storage and grid-exchange setting; one row per
non-central run goes into a CSV (default ``outputs/compare.csv``) and a printed markdown table.
``solved_at`` = the first iteration from which |gap| and imbalance/demand stay ≤ esb-tune's ``EPS``
to the end of the run (empty = ``solved`` false: a negative gap from unserved demand is no win); a
failed run or a schedule outside a unit / storage limit (> ``LIMIT_TOL``) is never solved;
``limit_only`` = unsolved, but solved if the limit check were left out. These three say whether a
test day still meets the tuning target — the tuning link only; results compare the gap, with no
pass/fail (2026-12-09 D-514, D-518).
Missing runs are reported, derived from what exists: a run without its central run (row
skipped), and per network every window an algorithm setting lacks that another run has.

Usage::

    esb-compare                       # outputs/ → outputs/compare.csv
    esb-compare --root runs --out runs/compare.csv
    esb-compare --root runs --compute  # traced runs (esb-run --trace) → runs/compute.csv (plan C21)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from .tune import read_trace, solved_at
from .world import DELAY_S


def load_runs(root: Path) -> pd.DataFrame:
    """One row per ``meta.json`` under *root* (network/algorithm from the folder names)."""
    rows = []
    for path in sorted(root.glob("*/*/*/meta.json")):
        meta = json.loads(path.read_text())
        i = meta["inputs"]
        network, algorithm, name = path.parts[-4:-1]
        # only runs of the current code: no fallbacks for older run folders (audit 2026-11-12
        # Q-A7) — rerun them
        rows.append(
            {
                "network": network,
                "algorithm": algorithm,
                # folder suffix after [no]storage: tuning route (+ --set hash), "" without
                "variant": name.partition("storage")[2].lstrip("_"),
                # 2026-11-23 D-199: did the tuned set reach esb-tune's target (None: no sweep set)
                "tuned_solved": (i.get(algorithm) or {}).get("solved"),
                "topology": i["topology"],
                "loss_rate": i["loss_rate"],
                "resend": i.get("resend", False),  # 2026-12-04 D-406: older runs = drop
                "seed": i["seed"],
                "start": i["start"],
                "hours": i["hours"],
                "storage": i["storage"],
                "grid_exchange": i["grid_exchange"],
                "total_cost": meta["total_cost"],
                "shortfall_mwh": meta["imbalance"]["shortfall_mwh"],
                "surplus_mwh": meta["imbalance"]["surplus_mwh"],
                "demand_mwh": meta["demand_mwh"],
                "limit_violation_mw": meta["limit_violation_mw"],
                "soc_violation_mwh": meta["soc_violation_mwh"],
                "iterations": meta["iterations"],
                "stop_reason": meta["stop_reason"],
                "messages_sent": meta["messages"]["sent"],
                "messages_delivered": meta["messages"]["delivered"],
                "messages_lost": meta["messages"]["lost"],
                "sim_time_s": meta["sim_time_s"],
                "wall_time_s": meta["wall_time_s"],
                "run": str(path.parent),
            }
        )
    return pd.DataFrame(rows)


WINDOW = ["network", "start", "hours", "storage", "grid_exchange"]
SETTING = ["algorithm", "variant", "topology", "loss_rate", "resend", "seed"]


def compare(runs: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Rows with ``central_cost``, ``gap_pct``, ``solved_at`` and ``solved``, and the missing-run
    notices."""
    missing = []
    settings = (
        runs.copy()
    )  # central does not depend on topology, loss or seed: one setting
    settings.loc[
        settings.algorithm == "central", ["topology", "loss_rate", "resend", "seed"]
    ] = ("any", 0.0, False, 0)
    for network, net_runs in settings.groupby("network"):
        windows = set(net_runs[WINDOW[1:]].itertuples(index=False))
        for (alg, variant, topology, loss, resend, seed), own in net_runs.groupby(
            SETTING
        ):
            label = (
                f"{network} {alg}{f'[{variant}]' if variant else ''} "
                f"{topology}_loss{loss:g}{'_resend' if resend else ''}_seed{seed}"
            )
            for w in sorted(windows - set(own[WINDOW[1:]].itertuples(index=False))):
                missing.append(f"{label}: {_window(w)}")
    central = runs[runs.algorithm == "central"].drop_duplicates(WINDOW)  # any topology
    rows = runs[runs.algorithm != "central"].merge(
        central[[*WINDOW, "total_cost", "surplus_mwh"]].rename(
            columns={"total_cost": "central_cost", "surplus_mwh": "central_surplus_mwh"}
        ),
        on=WINDOW,
        how="left",
        indicator=True,
    )
    for run in rows[rows._merge == "left_only"].run:
        missing.append(f"no central run for {run} (skipped)")
    rows = rows[rows._merge == "both"].drop(columns="_merge")
    # 2026-12-11 D-564: a failed run has no cost (a diverged one kept its renewables: 0, −100 %)
    rows["total_cost"] = rows.total_cost.mask(rows.stop_reason.isin(FAILED))
    rows.insert(
        rows.columns.get_loc("total_cost") + 1,
        "gap_pct",
        # NaN if a cost is null; 0 when equal (a window the renewables cover can cost 0 in both)
        (rows.total_cost / rows.central_cost - 1).mask(
            rows.total_cost == rows.central_cost, 0.0
        )
        * 100,
    )
    rows.insert(
        rows.columns.get_loc("total_cost"), "central_cost", rows.pop("central_cost")
    )
    # 2026-12-08 D-440: the power-balance error as the solved rule measures it (tune.solved_at):
    # shortfall + surplus beyond the central optimum's (renewables are never curtailed, P6)
    rows.insert(
        rows.columns.get_loc("shortfall_mwh"),
        "imbalance_pct",
        (rows.shortfall_mwh + (rows.surplus_mwh - rows.central_surplus_mwh).abs())
        / rows.demand_mwh
        * 100,
    )
    # 2026-12-01 D-321: solved = esb-tune's target (|gap| and imbalance/demand ≤ EPS) to the end
    rows["solved_at"] = pd.array(
        [_solved_at(r) for r in rows.itertuples()], dtype="Int64"
    )
    rows["solved"] = rows.solved_at.notna()
    # 2026-12-07 D-421: unsolved only by a broken limit (D-325), told apart in the accuracy heatmap
    rows["limit_only"] = [
        not r.solved
        and max(r.limit_violation_mw, r.soc_violation_mwh) > LIMIT_TOL
        and _solved_at(r, limits=False) is not None
        for r in rows.itertuples()
    ]
    return rows.drop(columns="central_surplus_mwh").reset_index(drop=True), missing


#: 2026-12-01 D-321: stop reasons of a failed run, never solved (as esb-tune's ``score``)
FAILED = ("stalled", "diverged", "is_not_converged")
#: 2026-12-01 D-325: a schedule further outside a unit / storage limit (MW, MWh) is not solved
LIMIT_TOL = 1e-3


def compute_time(root: Path) -> pd.DataFrame:
    """Computation per agent step from the traced runs under *root* (``esb-run --trace``): per algorithm × network
    the median and the slowest agent, in ms and in hop delays of the lossless runs (:data:`DELAY_S`).
    2026-12-15 plan C21 (D-649–D-653, Rico): a reported metric — ``sim_time_s`` stays communication only (D-112)."""
    rows = []
    for path in sorted(root.glob("*/*/*/mango_trace.jsonl")):
        busy, gaps, cost, last = defaultdict(float), Counter(), [], (None, 0.0, "")
        with path.open() as f:  # streamed: a trace is hundreds of MB
            for line in f:
                r = json.loads(line)
                if not r.get("sim_time"):  # t = 0: the setup, not a step
                    continue
                agent, t = (
                    r.get("agent"),
                    datetime.fromisoformat(r["timestamp"]).timestamp(),
                )
                # mango runs one agent at a time: a gap between two records of one agent is its work
                if agent is not None and agent == last[0]:
                    busy[agent] += t - last[1]
                    gaps[agent] += 1
                    if last[2] == "message.received" and r["event"] == "handler.called":
                        cost.append(
                            t - last[1]
                        )  # nothing runs here but tracing (≈ 14 µs per record)
                last = (agent, t, r["event"])
        tracing = pd.Series(cost).median()
        iterations = json.loads(path.with_name("meta.json").read_text())["iterations"]
        ms = pd.Series(
            {a: (busy[a] - gaps[a] * tracing) / iterations * 1e3 for a in busy}
        )
        network, algorithm = path.parts[-4:-2]
        rows.append(dict(algorithm=algorithm, network=network, agents=len(ms), iterations=iterations,
                         median_ms=ms.median(), max_ms=ms.max()))  # fmt: skip
    cols = ["algorithm", "network", "agents", "iterations", "median_ms", "max_ms"]
    df = pd.DataFrame(rows, columns=cols)  # columns also without traced runs
    return df.assign(
        median_hops=df.median_ms / (DELAY_S * 1e3), max_hops=df.max_ms / (DELAY_S * 1e3)
    )


def _solved_at(r, limits: bool = True) -> int | None:
    """``tune.solved_at`` on the run's ``trace.csv`` plus its final ``meta.json`` values as the
    last row (a solved run is solved in what it reports); the final values alone without a trace
    or with the grid exchange (the trace has neither its import cost nor its balancing)."""
    if (
        pd.isna(r.total_cost)
        or pd.isna(r.central_cost)
        or r.stop_reason in FAILED
        or (limits and max(r.limit_violation_mw, r.soc_violation_mwh) > LIMIT_TOL)
    ):
        return None
    trace = None if r.grid_exchange else read_trace(Path(r.run) / "trace.csv")
    last = 0 if trace is None else int(trace.iteration.iloc[-1])
    final = pd.DataFrame(
        {
            "iteration": [last if pd.isna(r.iterations) else int(r.iterations)],
            "cost": [r.total_cost],
            "shortfall_mwh": [r.shortfall_mwh],
            "surplus_mwh": [r.surplus_mwh],
        }
    )
    trace = final if trace is None else pd.concat([trace, final], ignore_index=True)
    central = {
        "total_cost": r.central_cost,
        "imbalance": {"surplus_mwh": r.central_surplus_mwh},
    }
    return solved_at(trace, central, r.demand_mwh)


def _window(w) -> str:
    start, hours, storage, grid = w
    return f"{start} {hours} h {'' if storage else 'no '}storage{' grid_exchange' if grid else ''}"


def markdown(df: pd.DataFrame) -> str:
    cols = ["network", "algorithm", "variant", "topology", "loss_rate", "resend", "start",
            "storage", "gap_pct", "solved", "solved_at", "shortfall_mwh", "surplus_mwh",
            "limit_violation_mw", "soc_violation_mwh", "iterations",
            "stop_reason",
            "messages_sent", "sim_time_s", "wall_time_s"]  # fmt: skip
    cells = df[cols].map(lambda v: f"{v:.4g}" if isinstance(v, float) else str(v))
    lines = [cols, ["---"] * len(cols), *cells.values.tolist()]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="outputs", help="run folders (esb-run --out)")
    parser.add_argument("--out", help="CSV path (default: <root>/compare.csv)")
    parser.add_argument(
        "--compute", action="store_true",
        help="computation per agent step from the traced runs (esb-run --trace) → <root>/compute.csv (plan C21)",
    )  # fmt: skip
    args = parser.parse_args(argv)
    if args.compute:  # 2026-12-15 plan C21 (D-651): its own CSV, compare.csv untouched
        df = compute_time(Path(args.root))
        if df.empty:
            raise SystemExit(
                f"no traced runs under {args.root}/<network>/<algorithm>/<run>/mango_trace.jsonl"
            )
        out = Path(args.out or Path(args.root) / "compute.csv")
        df.to_csv(out, index=False)
        print(df.to_string(index=False), f"\n→ {out}", sep="\n")
        return
    runs = load_runs(Path(args.root))
    if runs.empty:
        raise SystemExit(f"no runs under {args.root}/<network>/<algorithm>/<run>/")
    rows, missing = compare(runs)
    out = Path(args.out or Path(args.root) / "compare.csv")
    rows.to_csv(out, index=False)
    for line in missing:
        print(f"missing: {line}", file=sys.stderr)
    print(markdown(rows))
    print(f"\n{len(rows)} runs → {out}; {len(missing)} missing")


if __name__ == "__main__":
    main()
