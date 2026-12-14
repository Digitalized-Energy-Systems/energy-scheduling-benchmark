# CLAUDE.md — energy-scheduling-benchmark (ESB)

Part of the energy scheduling benchmark workspace (`~/development/esb`, see its `CLAUDE.md` for
goal, rules and plan). Branch `restructuring`. Never `git push` unless Jonas asks.
Never commit or push in the workspace's Overleaf paper repo
(`~/development/esb/docs/paper/6aeb07ad93f2e4b33c762337/`) without asking Jonas first (D-317) — except
its `figures/`: those changes Claude commits locally without asking, never pushes (2026-12-09, D-507).
Whenever new code is written here, first invoke the ponytail skill (`ponytail:ponytail`, level full)
— smallest change that fully solves it.
After merging a feature into `restructuring`, run the `docs-sync` skill
(`.claude/skills/docs-sync/SKILL.md`) to check and update all docs, READMEs and the TODO.
Before a feature is planned, use the `feature-plan` skill (`.claude/skills/feature-plan/SKILL.md`):
plan skeleton in `docs/<feature>-plan.md`, then ask Jonas how. Small code changes Jonas asks for
(e.g. a plot's output, a CLI default, an obvious bug fix) need no plan: implement them directly
(2026-12-14, D-592; the limits: workspace `CLAUDE.md` § How we work).

## Scope (IMPORTANT — check every change against it)

- Owns: the benchmark — economic-dispatch problem formulation (costs incl. quadratic, power
  balance, bounds, storage model), central-dispatch reference optimum, mapping MEE networks onto
  DRO's generic problem interface, benchmark roles (leader, bus agents), concrete datasets
  (network set + build scripts, standard days), runs, CSV + meta outputs, comparison, figures (`esb-plot`).
- Must not contain: network representation/simulation (→ MEE) or generic algorithm logic (→ DRO).

Repo split (all three): see `README.md` § Scope of this package.
