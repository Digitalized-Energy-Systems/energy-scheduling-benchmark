"""Run outputs: one folder per run with ``schedule.csv``, ``meta.json`` (decided Q-B7/Q-B8/Q-B8b)
and, for iterative runs, ``trace.csv``.

The cost gap vs. the central optimum across runs: ``esb-compare`` (``compare.py``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from mango_energy_environments import LOAD, STORAGE, CopperPlateBehavior

from .problem import storage
from .problem.rules import GRID_IMPORT_PRICE, predispatched

#: schedule.csv column + meta block of the grid exchange (audit 2026-11-12 Q-A6)
GRID_EXCHANGE = "grid_exchange"

#: stop_reason of a run that needed no ED: pre-dispatched units cover the load in every hour
#: (S1 plan D7); a valid result for every algorithm, central included.
RENEWABLES_COVER = "renewables_cover"


@dataclass
class Outcome:
    """What a distributed algorithm reports after its run (algorithm interface, audit
    2026-11-12 Q-A4): *counts* join meta ``messages``, *sim_time_s* = simulated time of the stop
    (None without one), *trace* = per-iteration ``trace.csv`` (None for non-iterative ones)."""

    stop_reason: str
    iterations: int | None
    counts: dict = field(default_factory=dict)
    sim_time_s: float | None = None
    trace: pd.DataFrame | None = None


class IterationTrace:
    """Per-iteration convergence trace of one distributed run (``trace.csv``; audit 2026-11-12
    Q-A3: common columns + the algorithm's, recorded in the ESB actors, always
    on). Generic for every iterative algorithm (audit fix 5).

    Iteration k = the state after k updates (k = 0: the start). Every reporting actor (diffusion:
    the active buses; the uninformed ones once via :meth:`add_fixed`) adds its mismatch, its
    current cost and its copy of the shared *vector* the algorithm iterates on (consensus: λ);
    a row is kept only once all *n* reporting actors reached it (exchange ADMM under drop: a bus
    repeats its last answer for a round it missed, as the coordinator does; D-560). On sparse topologies the stop
    reaches the actors at different times, so they end 1–3 iterations apart and the final schedule
    can lie a little past the last row (toy grid: 2e-6 relative cost; 2026-11-13).
    ``sim_time_s`` = simulated time at which the last reporting actor got there (communication
    only: mango has no computation-time model)."""

    def __init__(self, n: int, now, vector: str = "lambda") -> None:
        self.n, self.now, self.vector = n, now, vector
        # k -> [count, Σ mismatch, Σ vector, min vector, max vector, Σ cost, latest time]
        self.rows: dict[int, list] = {}
        self.fixed_mismatch, self.fixed_cost = 0.0, 0.0

    def add_fixed(self, mismatch: np.ndarray, cost: float) -> None:
        """Before the run: a constant share of every row from an actor that does not report per
        iteration and is not among the *n* (diffusion's uninformed buses, 2026-11-24 D-237)."""
        self.fixed_mismatch = self.fixed_mismatch + mismatch
        self.fixed_cost += cost

    def add(
        self, k: int, mismatch: np.ndarray, cost: float, vector: np.ndarray, t=None
    ) -> None:
        """*t*: the actor's time for this row if not now (2026-12-11 D-560: a repeated answer)."""
        row = self.rows.setdefault(
            k,
            [0, self.fixed_mismatch, 0.0, np.inf, -np.inf, self.fixed_cost, -np.inf],
        )
        row[0] += 1
        row[1] = row[1] + mismatch
        row[2] = row[2] + vector
        row[3] = np.minimum(row[3], vector)
        row[4] = np.maximum(row[4], vector)
        row[5] += cost
        row[6] = max(row[6], self.now() if t is None else t)

    def frame(self) -> pd.DataFrame:
        """iteration, sim_time_s, imbalance_mwh (Σ_h |Σ_j mismatch|) = shortfall_mwh + surplus_mwh
        (the mismatch split by sign, as ``meta.json``'s imbalance; 2026-11-23 D-196: esb-tune's
        target test), cost (€, units without the grid exchange), <vector>_mean, <vector>_spread
        (max_h of max_j − min_j)."""
        return pd.DataFrame(
            [
                {
                    "iteration": k,
                    "sim_time_s": t,
                    "imbalance_mwh": float(np.abs(mis).sum()),
                    "shortfall_mwh": float(np.maximum(-mis, 0.0).sum()),
                    "surplus_mwh": float(np.maximum(mis, 0.0).sum()),
                    "cost": cost,
                    f"{self.vector}_mean": float(np.mean(v_sum) / count),
                    f"{self.vector}_spread": float(np.max(hi - lo)),
                }
                for k, (count, mis, v_sum, lo, hi, cost, t) in sorted(self.rows.items())
                if count == self.n
            ]
        )


def run_dir(
    root: Path | str,
    network: str,
    algorithm: str,
    topology: str,
    loss_rate: float,
    seed: int,
    start: pd.Timestamp,
    hours: int,
    storage: bool,
    variant: str = "",
    grid_exchange: bool = False,
    resend: bool = False,
) -> Path:
    """``<root>/<network>/<algorithm>/<topology>_loss<rate>[_resend]_seed<seed>_from<start>_<hours>h_
    [gridexchange_][no]storage[_<variant>]`` (reruns overwrite); *variant* tells algorithm settings
    apart; 2026-12-01 D-332: ``gridexchange_`` keeps a grid-exchange run from overwriting the
    islanded one (before ``storage``: esb-compare reads the variant after it); 2026-12-04 D-406:
    ``_resend`` marks the resend communication scenario."""
    name = (
        f"{topology}_loss{loss_rate:g}{'_resend' if resend else ''}_seed{seed}"
        f"_from{start:%Y%m%dT%H}_{hours}h_"
        f"{'gridexchange_' if grid_exchange else ''}{'' if storage else 'no'}storage"
    ) + (f"_{variant}" if variant else "")
    return Path(root) / network / algorithm / name


def write_run(
    out_dir: Path | str,
    behavior: CopperPlateBehavior,
    *,
    messages: dict[str, int],
    inputs: dict,
    network_file: Path | None,
    algorithm: str,
    iterations: int,
    stop_reason: str,
    wall_time_s: float,
    grid_exchange: bool = False,
    storage_simultaneous_mwh: float | None = None,
    sim_time_s: float | None = None,
    iteration_trace: pd.DataFrame | None = None,
    delay_s: float | None = None,
) -> None:
    """Write ``schedule.csv`` and ``meta.json`` (and ``trace.csv``) into *out_dir*.

    ``sim_time_s``: simulated time of the coordinator's stop = time to solution of a distributed
    run (``null`` for central, a covered window or a run without a stop). Communication only:
    mango's simulation has no computation-time model, agents compute in zero simulated time
    (audit 2026-11-12 Q-A3). ``trace.csv`` (*iteration_trace*, distributed iterative runs): one
    row per iteration, see :meth:`IterationTrace.frame`.

    ``schedule.csv``: time × non-load unit MW (empty = the unit never set a schedule), plus
    ``grid_exchange`` (import > 0 / export < 0 at the grid connection: it takes the remaining
    imbalance after the run, if enabled), ``residual`` = gen + grid exchange − demand and
    ``soc:<unit>`` (storage energy at the end of each hour, MWh).
    ``total_cost`` includes the grid import (also reported separately under ``grid_exchange``,
    with ``import_share`` = import / total demand); the costs and all ``grid_exchange`` fields are
    ``null`` (CSV ``grid_exchange`` empty) when the central solve is not optimal. Distributed runs
    report their cost also over only the units that got a schedule (``null`` if none did and there
    is no grid exchange); ``imbalance`` = shortfall /
    surplus MWh of the final ``residual`` (islanded: a renewable surplus stays there, it is never
    curtailed); ``renewable_available_mwh`` = energy of the pre-dispatched units; ``demand_mwh`` = total load;
    ``limit_violation_mw`` / ``soc_violation_mwh`` = the worst step outside a unit's [p_min, p_max] /
    a storage's energy range [0, p_nom·max_hours] or below its start at the end (0 = none);
    ``storage_simultaneous_mwh`` = MWh charged and discharged in the same hour (central only,
    expected 0; ``null`` elsewhere).
    ``messages``: sent / delivered / lost counts.
    ``inputs``: all CLI args incl. seed and network name, plus ``co2_price`` (€/t of the window's
    month, null for a network without one, D-309); ``network_file``: the prepared ``.nc``
    the run read (its SHA-256 goes into meta).
    """
    network = behavior.network
    units = [cid for cid, c in network.components.items() if c.kind != LOAD]
    schedule = pd.DataFrame(behavior.schedules, index=network.time_index).reindex(
        columns=units
    )
    failed = algorithm == "central" and stop_reason not in ("optimal", RENEWABLES_COVER)
    residual = behavior.balance()
    grid_p = -residual if grid_exchange and not failed else np.zeros_like(residual)
    if grid_exchange:
        schedule[GRID_EXCHANGE] = np.nan if failed else grid_p
    residual = residual + grid_p
    schedule["residual"] = residual
    for cid, c in network.components.items():
        if c.kind == STORAGE:
            p = behavior.schedules.get(cid)
            schedule[f"soc:{cid}"] = np.nan if p is None else storage.soc(c, p)
    schedule.index.name = "time"

    total_cost = limit_violation = soc_violation = 0.0
    for cid, p in behavior.schedules.items():
        c = network.components[cid]
        # 2026-12-01 D-325: worst step outside the unit limits (MW) / the storage energy range (MWh)
        limit_violation = max(
            limit_violation, float(np.max(np.maximum(p - c.p_max, c.p_min - p)))
        )
        if c.kind == STORAGE:
            total_cost += storage.cost(c, p)
            e, e0 = storage.soc(c, p), c.params["state_of_charge_initial"]
            e_max = c.params["p_nom"] * c.params["max_hours"]
            soc_violation = max(
                soc_violation, float(np.max(np.maximum(e - e_max, -e))), e0 - e[-1]
            )
        else:
            total_cost += float(np.sum(c.cost[0] * p + c.cost[1] * p**2))
    demand = sum(
        float(c.p_max.sum()) for c in network.components.values() if c.kind == LOAD
    )
    grid_import = float(np.maximum(grid_p, 0.0).sum())
    grid_meta = {
        "import_mwh": grid_import,
        "export_mwh": float(np.maximum(-grid_p, 0.0).sum()),
        "import_share": grid_import / demand if demand else 0.0,
        "cost": GRID_IMPORT_PRICE * grid_import,
    }
    total_cost += grid_meta["cost"]
    if failed or not (behavior.schedules or grid_exchange):
        # no valid result (failed solve, or no unit scheduled and no grid import): 0 would
        # look like the cheapest run
        total_cost = None
        grid_meta = dict.fromkeys(grid_meta)

    meta = {
        "inputs": inputs,
        "network_sha256": network_file
        and hashlib.sha256(Path(network_file).read_bytes()).hexdigest(),
        "algorithm": algorithm,
        "total_cost": total_cost,
        GRID_EXCHANGE: grid_meta,
        "imbalance": {
            "shortfall_mwh": float(np.maximum(-residual, 0.0).sum()),
            "surplus_mwh": float(np.maximum(residual, 0.0).sum()),
        },
        "limit_violation_mw": limit_violation,
        "soc_violation_mwh": soc_violation,
        "demand_mwh": demand,  # 2026-12-01 D-321: the denominator of esb-compare's solved rule
        "storage_simultaneous_mwh": storage_simultaneous_mwh,
        "renewable_available_mwh": sum(
            float(c.p_max.sum())
            for c in network.components.values()
            if c.kind != LOAD and predispatched(c.kind, c.cost[0])
        ),
        "messages": messages,
        "iterations": iterations,
        "stop_reason": stop_reason,
        "sim_time_s": sim_time_s,
        # 2026-12-04 D-406: the run's hop delay (D-398), so sim_time_s compares in hops
        "delay_s": delay_s,
        "wall_time_s": wall_time_s,
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    schedule.to_csv(out_dir / "schedule.csv")
    if iteration_trace is not None:
        iteration_trace.to_csv(out_dir / "trace.csv", index=False)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
