"""The algorithms of the benchmark: one module each, listed in :data:`ALGORITHMS`.

Algorithm interface (audit 2026-11-12 Q-A4, decided by Jonas: module convention): every
distributed algorithm is one module here with
``setup(params, network, full, args) -> (behavior, agents, routes) -> outcome`` that adds its mango
roles to the world's agents and returns ``outcome() -> outputs.Outcome``; its parameters are the
``[<algorithm>]`` section of ``resources/tuned_parameters.toml`` (``--tuning``, ``--set``); if it
can be tuned it also has ``sweep_grid``, ``SWEEP_RUN`` and ``VARIANT``
(``esb-tune``). Control messages (start, stop, reports) are marked with DRO's ``ControlMessage``
and never lost. Central dispatch (:mod:`.central`, the reference optimum) is the one case without
a world.
"""

# 2026-11-17 D-145: algorithms in their own subpackage, with the registry
from . import (
    admm,
    consensus,
    deed_admm,
    diffusion,
    dpd_tv,
    dummy,
    exact_diffusion,
    fdgdm,
)

#: name → algorithm module (None: central dispatch, no world). Add a new algorithm here.
ALGORITHMS = {
    "central": None,
    "consensus": consensus,
    "admm": admm,
    "deed_admm": deed_admm,
    "diffusion": diffusion,
    "exact_diffusion": exact_diffusion,
    "fdgdm": fdgdm,
    "dpd_tv": dpd_tv,
    "dummy": dummy,
}  # deed_admm: S6b; diffusion: S8a; exact_diffusion: S8b; fdgdm: S8c; dpd_tv: S8d
# fdgdm: out of the benchmark (2026-12-04 D-396/D-397), runs only with run_all.sh ALGORITHMS=fdgdm
