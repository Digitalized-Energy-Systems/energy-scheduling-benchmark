"""What every algorithm reads of its own bus, and the cost of one unit's schedule.

2026-12-02 D-334 (audit fix 9): shared by all algorithms (D-280's exception), was a copy in each;
D-336: the peer wiring (``setup`` / ``add_roles`` / ``outcome``) stays a copy in each algorithm.
"""

from __future__ import annotations

import numpy as np
from mango_energy_environments import LOAD, STORAGE, Component

from ..problem import storage
from ..problem.rules import predispatched


def read_bus(behavior, aid: str, steps: int):
    """``(load, fixed, fixed_cost, units)`` of bus *aid*, seen through MEE's copper-plate behaviour:
    the net load (own load − own pre-dispatched units, one value per hour), the pre-dispatched
    schedules (cid → p_max) and their constant cost, the dispatchable units (cid → Component; a
    storage keeps its params for :mod:`.problem.storage`), all in component order."""
    observe = behavior.observe
    load, fixed, fixed_cost, units = np.zeros(steps), {}, 0.0, {}
    for cid in observe(aid, "components"):
        s = observe(aid, "statics", cid)
        if s["kind"] == LOAD:
            load = load + observe(aid, "demand", cid)
            continue
        p_min, p_max = observe(aid, "p_min", cid), observe(aid, "p_max", cid)
        c1, c2 = s["cost"]
        if predispatched(s["kind"], c1):
            fixed[cid] = p_max
            load = load - p_max
            fixed_cost += float(np.sum(c1 * p_max + c2 * p_max**2))
            continue
        params = {k: v for k, v in s.items() if k not in ("kind", "bus", "cost")}
        units[cid] = Component(s["kind"], s["bus"], p_min, p_max, s["cost"], params)
    return load, fixed, fixed_cost, units


def unit_cost(c: Component, p: np.ndarray) -> float:
    """Cost of a dispatchable unit's schedule *p*, as central dispatch: c₁p + c₂p², storage
    :func:`.problem.storage.cost`."""
    if c.kind == STORAGE:
        return storage.cost(c, p)
    return float(np.sum(c.cost[0] * p + c.cost[1] * p**2))
