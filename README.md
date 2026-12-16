# energy-scheduling-benchmark

Benchmark of distributed economic-dispatch algorithms (running as mango agents) against the
central-dispatch optimum on copper-plate networks.

The package is built on top of:

* [mango-agents](https://github.com/OFFIS-DAI/mango) 2.4.0 (PyPI) — the agent framework
* [mango-energy-environments](../mango-energy-environments) — mango environment abstractions
* [distributed-resource-optimization](../distributed-resource-optimization) — the distributed algorithms (the benchmark runs consensus + innovations, exchange ADMM, DEED-ADMM, diffusion, exact diffusion and DPD-TV)
* [PyPSA](https://pypsa.org) and [pandapower](https://www.pandapower.org) (SimBench) — sources of the benchmark networks

## Scope of this package

This package is one of three with separate responsibilities:

- **mango-energy-environments** — simulation and representation of energy networks for mango, in
  two modes: **physical** (runs on the real frameworks — pandapower, monee — incl. their physical
  calculations) and **copper-plate** (physics skipped; lines only decide which agents are connected,
  energy moves freely between any actors; used by the benchmark). Networks, components, time series,
  observe/act, binding agents to network elements (one component or a whole bus), network sources (e.g. PyPSA) converted into backend networks,
  generic preparation steps. Existing functionality (monee restoration, pandapower scheduling) is
  kept. No distributed-algorithm or benchmark logic.
- **distributed-resource-optimization** — only the logic of the distributed algorithms, as generic
  as possible (usable for non-energy problems too) and built on mango as far as possible, including
  the generic mango carrier/role. No PyPSA, network or benchmark logic.
- **energy-scheduling-benchmark** — builds the benchmark from the other two: the economic-dispatch
  problem formulation, storage model, central-dispatch optimum, benchmark roles (leader, bus agents),
  concrete datasets, runs and comparisons.

Dependencies point one way only: energy-scheduling-benchmark → the other two; mango-energy-environments
and distributed-resource-optimization never import each other.

## How it works

The current state in one page (2026-12-02, audit fix 14, D-349); details in the sections below
and in `../docs/design.md`.

**One run.** `esb-prepare --network NAME` (once) converts a PyPSA `.nc` or pandapower JSON with
MEE's `from_pypsa` / `from_pandapower` into a `Network`, applies the preparation recipe (drop
unusable units, quadratic cost, storage defaults, CO₂ price) and saves `resources/prepared/NAME.nc`.
`esb-run` cuts a window (`--start`, `--hours`), builds the mango world (`world.build_world`: one
agent per bus, the topology and its routes, 0.01 s per hop — 1 s on lossy runs (D-398), seeded loss), lets the algorithm's
`setup` add its roles, starts the leader (the first bus), steps the discrete-event world until no
event is left and writes `schedule.csv`, `meta.json` and `trace.csv` (`outputs.write_run`).
`--algorithm central` solves the same problem as one cvxpy model: the reference optimum.
`esb-compare` pairs every run with its central run (`compare.csv`), `esb-plot` draws the figures,
`esb-tune` sweeps an algorithm's parameters on the tuning days.

**The Network (MEE).** `Network(time_index, components, lines)`; a `Component(kind, bus, p_min,
p_max, cost=(c₁, c₂), params)` holds one value per hour in MW, positive = injection. Kinds: `gen`
(thermal), `sgen` (renewable), `load` (`p_max` = its demand), `storage` (net power = discharge −
charge, `p_min` = −charge limit). `params`: `carrier` and `p_nom` (MW) on every generator and
storage; storage also `max_hours`, `efficiency_store`, `efficiency_dispatch`,
`state_of_charge_initial` (MWh); emitting generators `co2_emissions`, `efficiency`. Lines are bus
pairs: in the copper-plate model they only decide which agents talk to each other.

**observe / act (MEE `CopperPlateBehavior`).** Each agent is bound to all components of its bus.
`observe(aid, "components")` → its component ids; `observe(aid, "statics", cid)` → kind, bus,
cost and params; `observe(aid, "p_min" | "p_max" | "demand", cid)` → arrays per hour;
`act(aid, "set_schedule", p, cid)` sets a unit's schedule. `balance()` = injections − demand per
hour: the run's residual.

**An algorithm (ESB ↔ DRO).** A module in `algorithms/` with `setup(params, network, full, args)`
→ `add_roles(behavior, agents, routes)` → `outcome() -> Outcome(stop_reason, iterations, counts,
sim_time_s, trace)`. Its bus actor reads the bus with `bus.read_bus` (net load = load −
pre-dispatched units at `p_max` — renewables and thermal c₁ ≤ 0 —, the dispatchable units) and offers DRO a generic
interface (price response, gradient or local QP); DRO's algorithm runs in a
`DistributedOptimizationRole`, the leader's `CoordinatorRole` starts and stops it, and each bus
finally calls `act(…, "set_schedule", …)`. Checklist: [Adding an algorithm](#adding-an-algorithm).

**Metrics** (`meta.json`, `compare.csv`):

- gap = total cost / central optimum − 1 (`gap_pct`); imbalance = shortfall + surplus MWh of the
  per-hour residual;
- power-balance error = `imbalance_pct`: shortfall + |surplus − the central run's surplus|, % of
  the demand (D-440); bound violations `limit_violation_mw`, `soc_violation_mwh`;
- solved = esb-tune's target (|gap| and `imbalance_pct` ≤ 0.1 % to the end of the run, no unit /
  storage limit broken by more than 1e-3 MW / MWh, not failed) — the tuning target, used only to link
  tuning and test days; results compare the gap to the optimum and between algorithms, with no
  pass/fail (2026-12-09 D-514, D-518); `solved_at` = the first such iteration;
- iterations: trace row k = the state after k updates (k = 0: the start);
- messages: every hop of every message, control messages included; sent = delivered + lost, only
  the algorithms' own messages can be lost;
- `sim_time_s` = simulated time of the stop, communication only (agents compute in zero simulated
  time); `wall_time_s` = host time of the run, machine-dependent. The computation is reported on its own
  (`esb-compare --compute`, plan C21, D-649).

## Install

```bash
pip install -r requirements-lock.txt   # optional: the exact versions of the results (Python 3.14.4, D-658)
pip install -e ../mango-energy-environments -e ../distributed-resource-optimization -e .
pip install -e ".[plot]" && plotly_get_chrome   # esb-plot only: plotly + kaleido, Chrome for the PDFs
```

The two sibling packages (mango-energy-environments, distributed-resource-optimization) must come
from their checkouts next to this one: their PyPI releases (MEE 0.2.0, DRO 0.1.0, as of 2026-12-10)
lack modules the benchmark imports (`RetransmitCommunication`, DEED-ADMM, DPD-TV, …). uv reads the
same wiring from `tool.uv.sources` in `pyproject.toml`; plain pip ignores that table. mango-agents
comes from PyPI.

## Networks

Prepare once, run many times. `esb-prepare --network NAME` loads the raw network from
`resources/networks/` (PyPSA `.nc`, or pandapower `.json` for SimBench), converts it into an MEE `Network`, applies the benchmark's preparation recipe
(drop unusable units, quadratic cost incl. a curvature band for storage, storage defaults incl. a
battery ageing cost — Xu et al. 2018 eq. 5 with DEA's 2030 projection — and a PHS wear cost — Zakeri &
Syri 2015 variable O&M, `datasets.STORAGE_COST`) and saves it as NetCDF to
`resources/prepared/NAME.nc` (committed; the recipe is stored in the file's `meta` attribute). The
prepared file does not depend on the environment that runs it. lower_saxony_2025 and
pypsa_eur_germany_100 get a CO₂ price on their thermal c₁ per run window (`datasets.add_co2`: the 2025
German EUA auction price of the window's month, `datasets.CO2_PRICE`; design `../docs/design.md` §1.3). Names: `toy` (tiny built-in 4-bus
chain), `base_s_1_elec_2019`, `lower_saxony_2025` (PyPSA-Eur Germany unclustered,
2025 weather/demand, cut to Lower Saxony, built by `resources/networks/build_lower_saxony_2025.py`;
offshore wind dropped — it lands in Lower Saxony but serves all of Germany; replaces
`lower_saxony_2030` since 2026-11-11 — its EEG 2030 uplift left almost no dispatch), `synthetic_10`, `synthetic_50` (seeded networks
picked for balanced bus price sensitivities incl. renewables — since renewables are pre-dispatched
the dispatchable buses are not balanced any more; built once by `resources/networks/build_synthetic.py`),
`simbench_lower_saxony` (SimBench EHV cut to Lower Saxony, pandapower JSON, built by
`resources/networks/build_simbench_lower_saxony.py`), `pypsa_eur_germany_100` (PyPSA-Eur Germany, 100
clusters, 2025 weather/demand). Both PyPSA-Eur networks (since 2026-11-12, audit Q-A2): fleet in
service at the end of 2024, renewables topped up to the IRENA 2024 country totals (PV 89.9,
onshore 63.6, offshore 9.2 GW; before, solar was only the MaStR extract's 48.8 GW); PyPSA-Eur
spreads the top-up over the buses by a heuristic, so Lower Saxony gets 10.5 GW PV vs 8.8 GW in
the state's statistics (+20 %, `docs/deviations.md` P7). The PyPSA-Eur configs both PyPSA-Eur networks were built with
are kept next to them: `resources/networks/config.germany-100-2025.yaml`,
`config.lower-saxony-2025.yaml` (run them from a PyPSA-Eur checkout). Lower Saxony (`clusters: [all]`)
also needs `pypsa-eur-powerplant-bus-mapping.patch` (`git apply` in the checkout): upstream
drops every power plant when bus names are OSM ids. Re-run `esb-prepare` after changing the recipe;
`--k`, `--band` and `--out` write a variant (e.g. linear costs: `--k 0 --band 0`) to another file.

## Running

```bash
esb-prepare --network lower_saxony_2025          # once (files for all networks are committed)
esb-run --network lower_saxony_2025 --topology ring --start 2025-01-14 --hours 168 --seed 0
esb-run --network synthetic_10 --start 2019-01-16 # standard winter day (table below), 24 h
esb-run --network path/to/prepared.nc ...        # any prepared file
esb-run --algorithm consensus --tuning paper    # or manual / sweep; --set key=value overrides
esb-run --trace ...   # debugging: mango trace (mango_trace.jsonl + .html viewer) in the run folder; slow, large
esb-tune --network toy --topology ring --jobs 4   # sweep → [consensus.toy.ring.sweep]; --algorithm consensus (default)
esb-compare                      # all runs under outputs/ vs. their central run → outputs/compare.csv
esb-plot runs                    # figures of the runs under outputs/ → outputs/plots/ (HTML; PDF: paper figures)
esb-plot sweeps hpc-results/sweeps   # figures of every sweep record → <sweep>/plots/ + ROOT/plots/
esb-plot networks hpc-results/runs   # maps of the three batch networks → <root>/plots/networks (plan C12)
esb-plot runs ../hpc-results/runs --out ../docs/plots/runs   # --out DIR: the ROOT/plots figures into DIR (per-sweep <sweep>/plots/ stay; C15, D-596)
esb-run --help   # --algorithm, --loss-rate (fraction per hop, algorithm messages only), --resend, --grid-exchange, --no-storage, --set, --out, --trace, ...
```

### Standard and tuning days

Benchmark runs use 24 h on four **standard days** per network; parameters are tuned (`esb-tune
--start`) on four other **tuning days**, so tuning is not done on the evaluated days. Rule (per
network and meteorological season DJF / MAM / JJA / SON, full days only): the day whose daily
residual load (load − available pre-dispatched units, i.e. renewables + thermal c₁ ≤ 0, MWh — the
same rule as the runs) is closest to the season's median day is the
standard day, the second-closest is the tuning day. The dates live here, in `../run_all.sh`
(standard days, its defaults; a copy of the tuning days for `DAYS=tuning`, D-377) and in `../hpc_sweeps.sh` (tuning
days), not in code; `esb-prepare` prints
them ready to paste into all three after (re-)preparing a network (D-340).
Since 2026-11-18 only synthetic_50, lower_saxony_2025 and pypsa_eur_germany_100 are tuned (and
run, D-169) — D-193; the other rows stay for reference.

| network | | winter | spring | summer | autumn |
|---|---|---|---|---|---|
| synthetic_10 | standard | 2019-01-16 | 2019-04-25 | 2019-06-13 | 2019-10-09 |
| | tuning | 2019-01-09 | 2019-04-15 | 2019-06-24 | 2019-10-25 |
| synthetic_50 | standard | 2019-01-14 | 2019-03-05 | 2019-06-13 | 2019-09-20 |
| | tuning | 2019-01-15 | 2019-05-03 | 2019-07-02 | 2019-10-02 |
| lower_saxony_2025 | standard | 2025-12-02 | 2025-03-28 | 2025-06-27 | 2025-09-26 |
| | tuning | 2025-12-30 | 2025-04-20 | 2025-08-12 | 2025-11-02 |
| simbench_lower_saxony | standard | 2016-12-18 | 2016-03-15 | 2016-07-01 | 2016-11-04 |
| | tuning | 2016-12-30 | 2016-05-16 | 2016-08-24 | 2016-10-23 |
| pypsa_eur_germany_100 | standard | 2025-12-11 | 2025-03-03 | 2025-06-26 | 2025-09-28 |
| | tuning | 2025-12-27 | 2025-03-28 | 2025-07-12 | 2025-10-31 |
| base_s_1_elec_2019 | standard | 2019-01-28 | 2019-04-16 | 2019-06-26 | 2019-09-04 |
| | tuning | 2019-12-10 | 2019-03-24 | 2019-08-13 | 2019-09-13 |

Consensus is tuned with storage on; that set is used for runs with and without storage.

Each run writes `outputs/<network>/<algorithm>/<topology>_loss<rate>[_resend]_seed<seed>_from<start>_<hours>h_[no]storage[_<variant>]/`
(consensus: variant = tuning route, plus `_set<hash>` when `--set` is used)
with `schedule.csv` (time × unit MW, `grid_exchange`, `residual`, `soc:<storage>`) and `meta.json` (inputs incl.
`co2_price` (€/t, `null` without one), prepared-file SHA-256, total cost (`null` for a failed central solve or a run that scheduled
nothing without grid exchange), `grid_exchange` (import/export MWh, import share, import cost at
4000 €/MWh; with `--grid-exchange` it takes the remaining imbalance after the run — named `slack`
before 2026-11-12), imbalance shortfall/surplus, messages
sent/delivered/lost, iterations, stop reason, `sim_time_s` = simulated time of the stop (time to
solution of a distributed run; communication only — mango's simulation has no computation-time
model, agents compute in zero simulated time; `null` for central), `delay_s` (the run's hop delay: `sim_time_s / delay_s` = hops), wall time,
`renewable_available_mwh`, `demand_mwh` (total load), `limit_violation_mw` / `soc_violation_mwh` (worst step
outside a unit's [p_min, p_max] / a storage's [0, p_nom·max_hours] or below its start at the end, 0 = none, D-325), `storage_simultaneous_mwh` = MWh charged and discharged in the same
hour, central only, expected 0). Distributed runs also write `trace.csv`: one row per iteration k
(the state at λ after k updates) with `sim_time_s`, `imbalance_mwh` (Σ over hours of
|Σ agents' mismatch|) = `shortfall_mwh` + `surplus_mwh` (the mismatch split by sign, as in
`meta.json`; esb-tune's target test, D-196), `cost` (€ of the current schedules, grid exchange not included), `lambda_mean`,
`lambda_spread` (largest per-hour spread of λ across agents); only iterations every agent reached
— on grid/ring the stop reaches the agents at different times, so the final schedule can lie 1–3
iterations past the last row. With `--trace` also
`mango_trace.jsonl` and its HTML viewer `mango_trace.html`.

**Renewables are pre-dispatched** (decided 2026-11-10, `../docs/design.md` §1.1):
renewables and thermal units with c₁ ≤ 0 run at their available power p_max; every algorithm
(central included) only dispatches thermal units and storage against the residual load (each bus
agent: its own load minus its own renewables). Renewables are never curtailed: a surplus is
exported by the grid exchange (`--grid-exchange`) or stays in `residual` / `imbalance.surplus_mwh` (islanded).
Consensus keeps λ ≥ 0 (the renewables' marginal cost) so a surplus hour cannot drive λ down
without bound. A window whose renewables cover the load in every hour needs no ED: every
algorithm returns at once with `stop_reason = "renewables_cover"`.

### Algorithms and their parameters

| `--algorithm` | what | parameters |
|---|---|---|
| `central` | the reference optimum (cvxpy, no agents) | none |
| `consensus` | consensus + innovations, Kar & Hug 2012 / Hug, Kar & Wu 2015 (design `../docs/design.md` §2.1, deviations `../docs/deviations.md`) | `[consensus]` in `resources/tuned_parameters.toml`: step sizes, tolerances, `max_iter`, `agent_scale` |
| `admm` | exchange ADMM, Boyd et al. 2011 §7.3.2 with the surplus Σx ≥ 0 (design `../docs/design.md` §2.2, deviations E1–E6) | `[admm]`: ρ, adaptive ρ (μ, τ), stop tolerances `eps_abs` / `eps_rel`, `max_iter` |
| `deed_admm` | DEED-ADMM, Zhu et al. 2025 Algorithm 1, reduced to electricity: peers on the topology exchange (λ, ξ), each bus solves its units / storage / surplus sink (design `../docs/design.md` §2.3, deviations Z1–Z9) | `[deed_admm]`: β (W = I − βL), γ, stop tolerances `eps_abs` / `eps_rel`, `max_iter` |
| `diffusion` | diffusion, de Azevedo et al. 2017: every bus holds an estimate of all buses' outputs (combine-then-adapt + the eq. 21 nudge), the net demand by information sharing alongside; a bus's gradient = the marginal cost of its exact local dispatch (taken from just inside what it can produce, D-278) + the eq. 23 penalty outside it; no stop rule; a run whose information sharing never converged ends `stop_reason = "is_not_converged"` (design `../docs/design.md` §2.4, deviations AZ1–AZ11) | `[diffusion]`: μ, μ_IS, penalty ηα, `eps_is`, `max_iter` (defaults are placeholders: the paper gives none) |
| `exact_diffusion` | exact diffusion, Yuan et al. 2019 Algorithm 1 (adapt → correct → combine with Ā = (I + A)/2) on the economic-dispatch dual: every bus holds a price vector λ, its gradient = its units' answer to λ − its net load (the same price response as consensus's bus actor, its own copy, D-280); Hastings weights = diffusion's, one μ, λ⁰ = 0, no stop rule (design `../docs/design.md` §2.5, deviations XD1–XD7) | `[exact_diffusion]`: μ, `max_iter` (the μ default is a placeholder: Yuan gives none) |
| `fdgdm` | FDGDM, Bai et al. 2022 — out of the benchmark since 2026-12-04, DPD-TV kept (D-396) (eq. 9 step with the eq. 15 weights from degree × curvature bound, eq. 16 projection, eq. 24 stop): every bus with dispatchable units holds its total per hour, ∇F = its exact local dispatch's marginal cost (diffusion's bus QPs); buses without units only relay (FDGDM neighbours bridged through them); the leader splits the residual load by thermal capacity, surplus hours held at 0 (design `../docs/design.md` §2.6, deviations FD1–FD7) | `[fdgdm]`: `eps_ratio` (eq. 24's 0.01/45), `max_iter`; nothing to tune (D-275) |
| `dpd_tv` | DPD-TV, Camisa et al. 2021 (eqs. 2–3; S8d, kept over FDGDM after the comparison on the tuning days, D-396): every bus solves its relaxed local QP over the horizon (units, storage P3, ρ ≥ 0 at cost M·ρ) under the coupling net load − Σ P ≤ y + ρ per hour and sends the multipliers μ; neighbours move the allocation y_i += α^t Σ (μ_i − μ_j), α^t = α₀/(t + 1)^0.6; y⁰ = 0, buses without units are plain members, no stop rule; the bus QP runs without Clarabel's equilibration, infeasibility tolerances 1e-12 (D-561) (`../docs/design.md` §2.7, deviations DT1–DT3) | `[dpd_tv]`: `step0` (α₀; the paper route = Camisa §6.3's printed 0.1, D-474), `m_factor` (M = m_factor · T · the largest marginal cost), `max_iter` |
| `dummy` | merit order in the leader (first bus agent), a plumbing test | none |

Parameters come in **tuning routes**, one set per network × topology (`--set key=value` overrides
any value; the route and the values used are stored in `meta.json`):

| route | TOML section | when it is used |
|---|---|---|
| `paper` | `[<algorithm>]` — the papers' values, in MW / €/MWh as printed (admm: adaptive ρ eq. 3.13, Boyd gives no fixed ρ) | `--tuning paper`, or the fallback (with a warning on stderr) when no tuned set exists |
| `manual` | `[<algorithm>.<network>.<topology>.manual]` — hand-tuned, with a `note` | default when present |
| `sweep` | `[<algorithm>.<network>.<topology>.sweep]` — written by `esb-tune` | default when there is no manual set (decided 2026-11-12) |

`esb-tune --network N --topology T --start DAY … [--jobs N] [--no-write] [--replace] [--no-pilot] [--pilot-iter N]` sweeps the algorithm's
`sweep_grid` (32 candidates per algorithm; consensus: constant 4 κ × 4 β, decaying 4 α₀ ∈ {1.5, 3, 6, 12} (D-563) × 2 β₀ ×
α exponent {0.6, 0.98}; α × 1/max scaled bus sensitivity, β × 1/λ_max(S·L) of the bus topology
weighted by the per-bus factors (D-265);
admm: 32 fixed ρ, log-spaced over six decades around the median 2c₂ of the thermal units;
deed_admm: 4 β = g/λ_max(L), g ∈ {0.6, 1.0, 1.5, 1.9}, × 8 γ on admm's ρ scale, D-177, D-181;
diffusion: 8 μ = g / L_eff, L_eff = max(stiffest bus curvature, 2ηα), × ηα ∈ {1, 100} × max c₂ × μ_IS ∈ {0, 0.5},
D-224, D-260; exact_diffusion: 32 μ = g / the largest bus sensitivity, g log 0.01…1.9, D-254;
dpd_tv: 32 α₀ = g / (κ λ_max(L)), g log 0.01…100, no pilot, D-509, D-510) on
the same budget for every algorithm (`--max-iter`, default 10 000 = the runs', D-198) with the
algorithm's own stop rule off (D-196); a consensus sweep run ends as `diverged` once |λ| > 4000 €/MWh.
The winner follows the literature (S4d, `../docs/design.md` §3.1, D-194–D-199;
Beiranvand et al. 2017, Deb 2000): a window is *solved* once |gap| ≤ 1e-3 and imbalance/demand ≤ 1e-3
hold to the end of the run (from `trace.csv`), a candidate counts with its worst window; tier 1 the
solved candidate with the fewest iterations, tier 2 (none solved) the smallest |gap| among those with
imbalance ≤ 1e-3, tier 3 the smallest imbalance, where imbalance and then |gap| decide only beyond
10 % (D-562). Once a variant has a solved candidate, another one is
pruned after a window that is unsolved or slower; once every candidate has started, idle `--jobs` run a
candidate's later windows early (D-565; a window of a candidate pruned meanwhile is recorded, not used). The winner (it runs through every window) is written
whatever its gap, with `solved = true|false` and a `note` ("solved" or "unsuccessful … tier N", the
gap per window, and "at the grid edge in …" when the winner is the smallest or largest value of a
parameter with ≥ 3 values: Choi et al. 2019 App. E, D-262); nothing is written if every candidate fails.

**Pilot** (level 2 of design `../docs/design.md` §3.2, D-261; Choi et al. 2019 §4): algorithms with
`PILOT_KEY` (diffusion, exact_diffusion) first run 16 step values over four decades for `--pilot-iter`
(default 1000) iterations on the first tuning day; a run is stable when it uses that budget and its
imbalance has not grown. Per variant the largest step up to which every pilot step from the smallest stable
one on is stable (smaller steps that read unstable are only slow, D-279) tops the final grid (same shape below it). Pilot runs: `pilot_<i>/` and `pilot.csv` in the sweep folder, the
pilot's budget and tops in the note and `sweep.json`; `--no-pilot` keeps the bound-scaled grid. Use `--no-write` for trial sweeps and check
`git diff resources/tuned_parameters.toml` after a real one.

Every sweep run is kept for plots (S4b, D-147–D-152):
`<--out, default outputs/sweeps>/<algorithm>/<network>/<topology>_[no]storage/` (a re-sweep
replaces it only with `--replace`, else esb-tune stops — D-154; it also stops when a central run is not optimal, D-330) holds `central_<day>/` and `<candidate>_<day>/` (normal run output:
`meta.json` = end result, `trace.csv` = convergence curve), `sweep.csv` (one row per candidate ×
day: parameters, `status` ok / failed / skipped = not run after a failed or pruned day,
stop_reason (`error` = the run raised, no `folder`; the sweep goes on, D-330), iterations, `solved_at` (first iteration of the target, empty = not solved), total_cost,
gap, `imbalance` (/ demand), score (= |gap| + imbalance, for the figures), sim/wall time, `folder`) and
`sweep.json` (args, central cost per day, `eps`, best per variant, chosen set, `tier`, `solved`). Gap curve = trace `cost` / central
`total_cost` − 1. Sweeps run on the HPC cluster come back with `./hpc.sh pull` into `../hpc-results/sweeps/`.

Per-agent steps (`agent_scale`, decided 2026-11-11, S3, D-089, deviation C2b): `"none"`
(default, the paper route) = one α, β for all agents as in the papers; `"capacity"` (sweep sets) =
each bus runs with s_j·α and s_j·β, s_j = median / the bus's dispatchable capacity, so big buses
take smaller steps (both scaled together: the optimum stays the papers' one); the factors always
come from the network with storage, also in `--no-storage` runs, so one tuned set fits both.

`esb-compare [--root outputs] [--out FILE]` reads every `<root>/<network>/<algorithm>/<run>/meta.json`
(read-only), pairs each run with the central run of the same network, window, storage and grid-exchange
setting (only run folders of the current code: older ones are rerun, no fallbacks), and writes one row per run to `<root>/compare.csv` (signed cost gap in %, central cost,
imbalance shortfall/surplus, `imbalance_pct` = (shortfall + |surplus − the central run's surplus|) / demand in %,
the power-balance error, D-440; iterations, stop reason, messages, wall time, window start/hours,
`tuned_solved` = whether the tuned set reached esb-tune's target, empty without a sweep set, D-199;
`solved_at` = the first iteration from which |gap| and imbalance/demand stay ≤ esb-tune's `EPS` = 1e-3
to the end of `trace.csv` plus the final meta values, empty = `solved` false — a negative gap from
unserved demand is no win, and a stalled / diverged / is_not_converged run or a schedule more than 1e-3 MW / MWh
outside its limits is never solved, D-321, D-325; `limit_only` = unsolved, but solved if the limit check were left
out, D-421; these three say whether a test day still meets the tuning target, the tuning link only, D-518) plus
a printed markdown table. `esb-compare --compute` instead reads the traced runs under `--root` (`esb-run --trace`)
and writes `<root>/compute.csv`: computation per agent step per algorithm × network (median and slowest agent, in ms
and in lossless hop delays of 10 ms) — an agent's busy time = the wall-clock gaps between its consecutive trace records
(mango runs one agent at a time) less tracing's own cost per record, after the setup at t = 0, ÷ iterations (2026-12-15
plan C21, D-649–D-653; `sim_time_s` stays communication only, D-112). Its calibration runs (grid, the winter day,
storage on, 200 iterations; ≈ 100–300 MB of trace each, deleted after reading):

```bash
NETWORKS="synthetic_50 lower_saxony_2025 pypsa_eur_germany_100" SEASONS=winter STORAGE=on TOPOLOGIES=grid \
  ALGORITHMS="admm consensus deed_admm diffusion dpd_tv exact_diffusion" EXTRA="--trace --set max_iter=200" \
  REPORT=0 OUT=../hpc-results/compute ./run_all.sh   # serial (timing); OUT is relative to energy-scheduling-benchmark/
esb-compare --root hpc-results/compute --compute && find hpc-results/compute -name 'mango_trace.*' -delete  # workspace root
```

Missing runs go to stderr: runs without
their central run (skipped) and, per network, windows an algorithm setting lacks that other runs
have. The batch over the standard grid is `../run_all.sh` (workspace root): all `esb-run`s (central on
complete only, every other algorithm on every topology — admm too since D-380, D-167; fdgdm skipped since
D-397, DPD-TV kept, D-396) on synthetic_50,
lower_saxony_2025 and pypsa_eur_germany_100 (D-169; `NETWORKS=` for the others), then
`esb-compare` and `esb-plot runs` (D-164). `LOSS_RATES="0.01 0.05 0.2"` runs the lossy grid instead (default
0 = lossless): complete only, central skipped, each rate dropped with seeds 0 1 2 and resent (`--resend`)
with seed 0 (D-407, D-408; `SCENARIOS=drop` or `resend` narrows, `RESEND_SEEDS="1 2"` adds resend seeds, D-543); `esb-plot runs` draws the lossy runs in
`plots/loss` and `plots/loss_convergence` only, every other run figure from the lossless runs (D-410, D-433, D-558).

`esb-plot` (plan B4, D-157–D-163; extra `[plot]`) draws every figure as interactive HTML next to its
data, the paper figures (`plots.PAPER`, plan C14, D-581) also as PDF for print; convergence curves run over
iteration, |gap| on a log axis (the end marker shows the sign: filled = above the optimum, open = below). The
curves use the trace cost (units only): in `--grid-exchange` runs the import added after the run is in the final
gap but not in the curve, so a curve can end off it.
- `esb-plot sweeps [ROOT]` (default `outputs/sweeps`): per sweep `plots/convergence` (|gap| and
  imbalance in % of the demand as the solved rule, D-497, per tuning day; every candidate, failed dashed, the chosen set bold)
  and `plots/grid` (consensus: heatmap of the worst-day score per step variant, ★ chosen,
  × failed, · pruned; admm: iterations and gap per day vs. ρ; deed_admm: the same vs. γ, one
  column per β, D-185; diffusion: the same vs. μ, its ηα / μ_IS variants in one column; exact_diffusion: the same vs. μ); and
  `ROOT/plots/winners_convergence` (every batch-network sweep's chosen set only: |gap| per tuning day vs.
  iteration, network × topology, ◆ = solved; each curve its worst |gap| per log-spaced bin, D-435–D-438) and
  `ROOT/plots/winners_worst_day` and `winners_best_day` (the same, one curve per sweep: its worst / best tuning
  day — the days ranked solved before unsolved, then by `solved_at` or |gap|; D-442, D-443, D-460). The winners
  figures draw a dash per algorithm; their PDF has no title and full text width (680 px, D-494). For the paper
  (plan C13, D-554–D-557) `ROOT/plots/tuning`: |gap| of each sweep's chosen set on its tuning days (D-568; a failed
  run = ∞) of the batch-network sweeps — since plan C14 (D-584) one marker per algorithm × network × topology (● complete,
  ■ grid, ▲ ring) at the median of the days, a bar over their range, ◆ = equal on every topology (exchange ADMM), log
  axis clipped at 1e-8 % (the sweeps run the full budget with the stop rules off, D-196), the 0.1 % tuning target dotted;
  hollow = a tier-3 set (no candidate kept the power balance within 0.1 %, chosen for the balance first; D-639).
  `ROOT/plots/tuning_all` (the same over every candidate × tuning day that ran, no pilot runs, D-586, D-588) and
  `ROOT/plots/tuning_all_violin` (those runs as one violin per algorithm × network, topologies pooled, quartile box
  inside, the diverged runs as one ✕ with their count on the "∞ diverged" row, D-587) — `tuning_all` HTML only (D-589), `tuning_all_violin` also as PDF, in the
  paper appendix (D-591).
- `esb-plot networks [ROOT]` (default `outputs`; plan C12, D-544–D-547): `plots/networks`, the three batch
  networks side by side at full text width — buses at the x, y of their PyPSA source (SYN-50 has none: a seeded
  spring layout, titled "schematic"), grey lines = the grid topology, a pie per bus: area ∝ the bus's peak demand
  within its network, slices = the shares of its capacity by band (as `plots/dispatch_*`, D-551); and the paper's
  Table 2 (plan C16, D-609–D-614) as `plots/networks_table.csv` and `plots/networks_table.tex` (a booktabs `tabular`
  for `\input`), a column per network (D-616): the agents and grid-topology edges, units dispatched and pre-dispatched,
  thermal, renewable and storage capacity (GW), storage energy (GWh) from the prepared file; peak load, demand per day
  and the central cost C* without and with storage (ranges) over ROOT's central runs — "–" when ROOT has none.
- `esb-plot runs [ROOT]` (default `outputs`; lossless runs, except `plots/loss` and `plots/loss_convergence`; no pass/fail and no 0.1 % line —
  the run figures compare gaps to the optimum and between algorithms, D-514; no `gap`, `effort`,
  `convergence_*` since plan C14, D-583): for the paper (plan C4, one
  column, D-419–D-425) `plots/accuracy` (horizontal bars, D-617: a block of complete / grid / ring rows per algorithm, a panel per
  network; bar = median |gap|, log, clipped at 1e-4 % — a bar there reads "≤ 10⁻⁴"; no numbers, the HTML hover has
  them), `plots/messages` (same layout: median messages of the whole run, D-516; algorithms equal in every cell share
  one grey block, D-606), `plots/anytime` (plan C10, D-516, D-519; one row at full text width, plan C12, D-548: median |gap| of the
  runs at every budget of iterations, messages and simulated time in hop delays (D-599), topologies pooled; messages = `messages_sent`
  pro-rated over the iterations since the trace has no message count, D-520; a stopped run keeps its last value, a run
  before its first trace row or after a failed stop = ∞, not drawn; quartiles in the HTML hover) and
  `plots/feasibility` (plan C12, D-550: one point per lossless run, |gap| vs. power-balance error, log, clipped at
  1e-4; colour = algorithm, ● gap ≥ 0, ▼ gap < 0, hollow = a unit or storage bound broken by more than 1e-3; the
  marker keys in a second legend inside the plot, D-602) and
  `plots/quality` (plan C13, D-556, D-557: boxes of |gap| and of whole-run simulated time in hop delays (D-599) per algorithm × network,
  topologies pooled, every run a point beside its box; statistics on the log₁₀ values, a failed run = ∞; the runs that
  used up the iteration budget as a dotted "budget" line, D-605) and `plots/storage` (plan C17, D-618–D-623: without vs. with
  storage per algorithm × network, days and topologies pooled — the median |gap| and the runs that break a unit or
  storage bound, one row of six panels at full text width, "no storage" bars light, "storage" full colour) and `plots/days`
  (plan C18, D-624–D-629: the median |gap| per algorithm over each network's four standard days in season order,
  topologies and storage pooled, a tick per day with season, date and renewable share; one column); log axes end
  just above the data (D-603); for plan C5
  (D-426–D-433) `plots/loss` (complete topology, networks pooled, one box per algorithm vs. loss rate 0 / 1 / 5 / 20 %,
  outliers as points — D-558, was median + interquartile whiskers: top |gap| under drop, a failed run = ∞ at the
  top edge; bottom simulated time under resend ÷ the same instance's lossless run in hop delays, drop's median as one
  grey line, its key inside the panel, D-602) and `plots/loss_convergence` (plan C13, D-558: median |gap| vs. simulated
  time in hop delays, rows drop / resend, columns loss 1 / 5 / 20 %, the lossless medians as thin grey lines in every
  panel, D-607; networks, days, storage and seeds pooled, as
  `plots/anytime`; an ADMM bus that missed a round repeats its last answer in the trace, D-560). The other metrics (D-439–D-441), in the same bar
  layout: `plots/iterations`, `plots/sim_time` and `plots/wall_time` (median of the whole run as `plots/messages`),
  `plots/balance` (median `imbalance_pct`, clipped at 1e-4 %); and `plots/scaling` (median messages per iteration of the whole run vs.
  the network's bus agents, log–log, one panel per topology, one line per algorithm; agents counted from
  `resources/prepared/<network>.nc`); `plots/winners_day_<season>_[no]storage` (per season × storage: every
  algorithm's run with its tuned set on each network's day of that season, in the winners layout — network ×
  topology, without the tuning target's line and ◆, D-461, D-514; |gap| clipped at 1e-4 %, D-608); small multiples
  carry one x and one y title (D-604); `plots/dispatch_<network>_<day>_[no]storage` (plan
  C11, D-530–D-533: one day's schedule of the lossless complete-topology case, only the cases in `plots.DISPATCH`
  (plan C14, D-580; the paper's), central + one panel per algorithm, four per
  row, the legend in the last cell; bands stacked in GW — renewables = the pre-dispatched units, the rest by carrier
  from `resources/prepared/<network>.nc` —, charging below 0, demand as a step line). Labels in every run figure (D-523–D-527): the
  paper's algorithm short forms (`plots.LABELS`: DEED-ADMM, exact diffusion, DPD-TV; exchange ADMM, the coordinated
  reference, as "ADMM (coordinator)" in black and last in every figure — plan C19, D-630–D-633), the batch networks by
  `datasets.SHORT_NAMES` (SYN-50, NI-67, DE-100) in the bar and winners figures and in `BATCH_NETWORKS` order,
  powers of ten as 10ⁿ, each axis title under its own panel.

## Redraw the figures

Every figure, Table 2 and `compare.csv` come from the result archive alone (`hpc-results/`: `runs/` = the
standard-day runs, `runs/paper_route/` = the papers' printed settings, `sweeps/` = the tuning sweeps) with the exact package versions of `requirements-lock.txt`
(plan C22, D-657–D-659). In a folder with the three repositories side by side (branch `restructuring`) and the
archive:

```bash
uv venv --python 3.14.4 && source .venv/bin/activate       # uv fetches that Python if it is missing
uv pip install -r energy-scheduling-benchmark/requirements-lock.txt
uv pip install --no-deps -e ./mango-energy-environments -e ./distributed-resource-optimization -e ./energy-scheduling-benchmark
plotly_get_chrome -y                                       # Chrome for the PDF export, once
unzip -q hpc-results.zip                                   # → hpc-results/ (14 GB)
esb-compare --root hpc-results/runs                        # → hpc-results/runs/compare.csv
esb-compare --root hpc-results/runs/paper_route            # → its compare.csv: the papers' printed settings
esb-plot runs hpc-results/runs --out figures/runs          # run figures
esb-plot networks hpc-results/runs --out figures           # network maps + Table 2
esb-plot sweeps hpc-results/sweeps --out figures/sweeps    # tuning figures (also redraws each sweep's own plots/)
```

Every figure is drawn as HTML; the paper's also as PDF (the architecture and pipeline figures are drawn by hand):

| file in `figures/` | the paper's |
|---|---|
| `networks.pdf` | the three networks (maps) |
| `networks_table.tex` | Table 2, the three networks |
| `runs/feasibility.pdf` | gap and feasibility of every lossless run |
| `runs/quality.pdf` | quality and speed per network |
| `runs/storage.pdf` | without vs. with storage |
| `runs/anytime.pdf` | gap over effort |
| `runs/loss.pdf` | message loss |
| `runs/dispatch_pypsa_eur_germany_100_20250303_storage.pdf` | one day's dispatch (DE-100) |
| `runs/accuracy.pdf` | accuracy per topology |
| `runs/messages.pdf` | communication effort |
| `runs/loss_convergence.pdf` | convergence under message loss |
| `runs/winners_day_winter_storage.pdf` | convergence on each network's winter day with storage |
| `runs/days.pdf` | the four standard days |
| `sweeps/tuning.pdf` | the tuned step sizes |
| `sweeps/tuning_all_violin.pdf` | sensitivity to the step size |

## World

One mango agent per bus; it owns every component at its bus (units, storage and its load) and
reaches them through MEE's copper-plate behaviour (`register(..., bus=b)`). The first bus agent
(sorted) also carries the leader role — start, stop, collecting the converged reports; there is no
separate leader agent (2026-11-13), and its messages to itself go through mango's communication
simulation like any other. The grid exchange is no agent (it takes the remaining imbalance after the
run; the slack agent had no role and was removed 2026-11-12). The leader role knows no demand beyond its bus: it
only learns it from the bus agents' messages. Topologies: `grid` (buses joined by lines),
`ring` (over the buses), `complete`; non-neighbours are reached hop by hop, every hop counted.
`--loss-rate p` loses each hop of the **algorithms' own messages** (consensus λ, DEED-ADMM (λ, ξ), ADMM scatter and replies,
diffusion and exact-diffusion packets, DPD-TV μ, dummy offers) with probability p; control messages (start, stop, converged reports) always arrive (decided 2026-11-11,
`../docs/design.md` §4.1). Lossy runs of the peer algorithms (consensus, DEED-ADMM, diffusion, exact diffusion,
DPD-TV) end each round for every agent at t0 + (k+1)·2·`delay_s`: a neighbour's value missing by
then is a failed link of that round (Kar & Hug 2012 §IV; the others: the edge's weight stays with the
receiver, DEED-ADMM D-133; DPD-TV leaves the μ_j out of its sum, D-371); meta `messages` then also reports `rounds_by_deadline` and `missing_edges`. Lossy ADMM
runs end a coordinator round 4·max_hops·`delay_s` after its scatter (twice the longest round
trip; a reply due exactly at the deadline would tie with it): a bus whose reply is missing keeps its last
x (meta `missing_replies`). Lossless runs wait for every message as before.
With `--resend` (S5b, `../docs/design.md` §4.2) a lost message is not dropped but resent, TCP-like
(MEE's `RetransmitCommunication`: first timeout 2 × hop delay, doubled per further loss, in order per
link); the algorithms then wait for every message as in a lossless run, so gap and iterations equal
the lossless run and the loss shows in `sim_time_s` and the messages (`lost` = resends, sent =
delivered + lost). Control messages stay on their own reliable channel, never delayed.

The benchmark runs in mango's simulated world (discrete event, simulated delays and loss). The
same agents also run unchanged on real mango TCP containers: `tests/test_tcp.py` spreads the toy
network's consensus over three local containers (grid topology, routed messages, DRO
`json_codec()`) and reaches the simulated run's cost within 1e-4 (audit 2026-11-12 Q-A8). There
time is wall-clock and there is no loss model.

## Adding an algorithm

One module per algorithm in `algorithms/`, registered in `algorithms.ALGORITHMS` (decided
2026-11-12, audit Q-A4; subpackage since 2026-11-17, D-145):
`setup(params, network, full, args)` returns `(behavior, agents, routes) -> outcome` — it adds the
algorithm's mango roles (DRO `DistributedOptimizationRole` / `CoordinatorRole`) to the world's
agents and returns `outcome() -> outputs.Outcome` (stop reason, iterations, message counts,
`sim_time_s`, optional per-iteration trace). Its parameters are the `[<algorithm>]` section of
`resources/tuned_parameters.toml` (`--tuning`, `--set` work for every algorithm); with
`sweep_grid`, `SWEEP_RUN` and `VARIANT` it can be tuned by `esb-tune --algorithm <name>`. Its
start / stop / report messages subclass DRO's `ControlMessage`, so they stay reliable on lossy
links. `algorithms/consensus.py` is the worked example, `algorithms/dummy.py` the smallest one;
its tests go to `tests/algorithms/test_<name>.py`.

Checklist (audit fix 10, D-341):

1. `algorithms/<name>.py` with `setup`; each bus agent reads its bus with `bus.read_bus` and prices a
   schedule with `bus.unit_cost` (D-334); a peer algorithm copies the wiring of `consensus.py` (D-336).
2. Register it in `algorithms.ALGORITHMS`: `run_all.sh` then runs it on every topology (a
   `FIXED_TOPOLOGY` row there if its result does not depend on the topology, D-167) and `esb-plot`
   gives it the next colour (D-333), before exchange ADMM (last, C19 D-631).
3. A `[<name>]` section in `resources/tuned_parameters.toml` with its defaults, `max_iter` included.
4. Tunable: `sweep_grid`, `SWEEP_RUN`, `VARIANT` — `esb-tune`, `hpc.sh submit` and `hpc_sweeps.sh` then
   take it (D-339); `esb-plot sweeps` draws its grid against ρ / μ / γ, else its first numeric parameter (D-338).
5. Start / stop / report messages subclass DRO's `ControlMessage`.
6. Tests in `tests/algorithms/test_<name>.py`.
7. Docs: a row in the algorithm table (§ Running), its deviations in `../docs/deviations.md`, its
   design in `../docs/design.md`.

## Package layout

```
src/energy_scheduling_benchmark/
├── problem/
│   ├── rules.py      # rules shared by all: pre-dispatched units, grid import price, no-dispatch window
│   ├── storage.py    # shared storage model + price response (central dispatch + algorithms)
│   └── qp.py         # cvxpy QP canonicalised once, re-solved by Clarabel (storage response; ADMM, diffusion, FDGDM bus QPs)
├── datasets.py   # benchmark networks + preparation recipe; esb-prepare
├── parameters.py # algorithm parameters per route (tuned_parameters.toml)
├── algorithms/
│   ├── __init__.py   # ALGORITHMS registry + the algorithm interface
│   ├── central.py    # central dispatch: the reference optimum (cvxpy)
│   ├── bus.py        # shared by all: read_bus (net load, pre-dispatched, units), unit_cost (D-334)
│   ├── consensus.py  # consensus + innovations: bus actor, sweep grid, setup
│   ├── admm.py       # exchange ADMM: bus participant, sweep grid, setup
│   ├── deed_admm.py  # DEED-ADMM: bus participant (Algorithm 1 lines 5–11, 14), sweep grid, setup
│   ├── diffusion.py  # diffusion (de Azevedo 2017): bus actor (local dispatch, eq. 23), sweep grid, setup
│   ├── exact_diffusion.py  # exact diffusion (Yuan 2019 Alg. 1) on the dual: bus actor (own price response, D-280), sweep grid, setup
│   ├── fdgdm.py  # FDGDM (Bai 2022): bus actor (own bus QPs, D-280), bridged peers, start split, setup
│   ├── dpd_tv.py  # DPD-TV (Camisa 2021): bus actor (relaxed local QP, μ from its duals), M, sweep grid, setup
│   └── dummy.py      # dummy merit-order algorithm (test fixture), setup
├── tune.py       # esb-tune: parameter sweep for one algorithm × network × topology
├── compare.py    # esb-compare: cost gap of every run vs. its central run; --compute: computation per agent step
├── plots.py      # esb-plot: sweep + run figures (plotly, HTML; PDF for the paper figures)
├── world.py      # mango world: bus agents, topologies, counted lossy links, leader = first bus
├── run.py        # esb-run: one run end-to-end
└── outputs.py    # schedule.csv + meta.json + trace.csv; Outcome, IterationTrace
resources/
├── tuned_parameters.toml  # per-algorithm parameters
├── networks/     # raw inputs (PyPSA .nc, pandapower .json), build_*.py, PyPSA-Eur configs
└── prepared/     # prepared networks (esb-prepare), read by esb-run
```
