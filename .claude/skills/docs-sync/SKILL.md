---
name: docs-sync
description: Check and update all documentation of the ESB workspace (~/development/esb) — the three READMEs and CLAUDE.md files, TODO.md, docs/*.md (plans, deviations, runbook, restart plan, docs/README.md index), DRO Sphinx pages and code docstrings/decision comments — so it matches the code. Use after merging a feature into `restructuring`, or when asked to check, sync or update the docs / README / TODO.
when_to_use: after a merge ("docs-sync", "check the docs", "update README and TODO", "are the docs up to date?")
argument-hint: "[base ref or feature name, optional]"
---

# docs-sync — keep every doc true after a merge

Goal: after a feature lands on `restructuring`, every document states what the code now does,
the TODO says exactly what is next, and every decision taken during the feature is logged.
Change docs only; code changes found necessary are **reported, not made** (ask Jonas).

## 0. Rules (from the workspace CLAUDE.md — they apply here too)

- Smallest edit that makes a statement true; keep each file's style, language (English) and
  structure. No rewrites, no new sections unless a fact has no home.
- Decision log rows are history: never edit old rows' content; mark them superseded in a new
  row. A new row is **one line** (date, next `D-nnn`, what + why, `where` = plan §, deviation
  id, commit or code comment that holds the how). Dates absolute (YYYY-MM-DD).
- Facts only from the code, a test run or git — never from memory or an old doc. Numbers that
  stay in a doc (sizes, gaps, costs) are re-measured, not copied; hashes and test counts are
  **not** written into TODO.md or CLAUDE.md (git and pytest hold them) — a plan's `Status:` line
  may name the merge commits.
- Repo split (CLAUDE.md "Architecture"): a doc in one repo must not describe another repo's
  internals; MEE/DRO docs never mention the benchmark specifics.
- Open decisions you find are **asked, not decided** (`❓ ASK FIRST` in TODO.md).
- Commit doc changes locally per repo (`Docs: …`); the workspace root (TODO.md, docs/,
  CLAUDE.md) is its own git repo (`master`, since 2026-11-12) — commit there too. **Never `git push`.** In a background session, edit repo files in a
  worktree on `restructuring` and fast-forward merge it back.
- **Overleaf repo** `~/development/esb/docs/paper/6aeb07ad93f2e4b33c762337/` (Jonas's Overleaf
  project, own git repo, D-317): **never commit or push there without asking Jonas** — not even
  doc fixes; report what looks out of date there instead. Exception `figures/` (D-507): run the
  workspace's `./paper-figures.sh` and commit what changed under `figures/` only (`Figures: …`); Jonas
  publishes it to Overleaf.

## 1. Find what changed

Per repo (`mango-energy-environments`, `distributed-resource-optimization`,
`energy-scheduling-benchmark`), with `BASE` = the argument, else the commit the merged plan's
`Status:` line names, else `ORIG_HEAD` after the merge. Skip repos the merge did not touch:

```bash
git -C <repo> log --oneline BASE..restructuring
git -C <repo> diff --stat BASE..restructuring
git -C <repo> diff BASE..restructuring -- '*.py' '*.toml' '*.sh'
```

From the diff, list the **changed facts**: new/renamed/removed CLI flags and entry points,
function signatures and defaults, constants with values (costs, bands, tolerances), meta.json /
schedule.csv fields, stop reasons, file and folder names, network list and their properties,
test counts, new dependencies, new plan documents. This list drives every check below.

## 2. Check each document against the changed facts

Grep every doc for each old name/value (`grep -rn "<old>" --include='*.md' --include='*.rst'`)
and read each section a fact touches. Per file:

| file | must state correctly |
|---|---|
| `~/development/esb/CLAUDE.md` | layout block (folders, root scripts, skills, hook); rules unchanged unless Jonas changed one; "What we decided" pointers still point at the right docs. **No status pointer** here (dropped 2026-11-13) |
| `~/development/esb/TODO.md` | **Start of next session** in its fixed shape — **State**: pushed yes/no, open branches/worktrees (no hashes, no test counts); **Next**: one item; **Then**: ordered, nothing already done (done items are deleted, the record is `docs/history.md`); **Open ❓** visible; **Facts** still true. Feature sections (S4…) marked done; **Known limits** still true; no decision log here (moved out 2026-11-17, D-155) |
| `docs/decisions.md` | the decision log: one one-line row per decision taken in the feature (compare with the plan doc's question table and the session), `where` filled; the next `D-nnn` is the highest id in the file + 1 |
| `docs/<feature>-plan.md` | `Status:` line = second paragraph (draft → planned → implemented and merged, with commits), every question answered or explicitly open, design matches what was built (note deviations from the plan) |
| `docs/design.md` | a plan whose steps are all done is merged here (D-283): its paper → code mapping, design and chosen answers verbatim as a new section (keep its ids, add a **Later** note for changes after its date), the plan removed (`git show <hash>:docs/<plan>.md` in `docs/README.md`), code headers and living docs repointed to the section |
| `docs/README.md` | index row per plan/record exists; its status column matches the plan's `Status:` line |
| `docs/paper/*.md` | updated **from** the Overleaf `.tex` files (D-320; read only, never write the `.tex`). First `GIT_TERMINAL_PROMPT=0 git -C ~/development/esb/docs/paper/6aeb07ad93f2e4b33c762337 pull --ff-only` (D-322); if it fails (no access, diverged history), stop and ask Jonas — no merge, no rebase. Then Jonas's text in `docs/paper/6aeb07ad93f2e4b33c762337/sections/<name>.tex` mirrored into `<name>.md` under the section heading (title, keywords: `main.tex` → `00-abstract.md`); Claude's `## Notes` parts kept (`docs/paper/README.md`). **Sources** (D-448, `docs/paper/README.md` § Sources): every key the `.tex` cites and every [Author Year] in the `.md` source lists is in `references.bib` (the Better BibTeX export of the Zotero collection "ESB Paper"), every top-level item is cited; Zotero read only from a copy of `zotero.sqlite` |
| `docs/deviations.md` | every paper deviation the feature added/removed/changed (P*, C*), with reason and decision reference; superseded entries marked |
| `docs/restart-plan.md` | §4 Progress: append the finished step (the "Next" bullet only points at TODO) |
| `docs/hpc-runbook.md`, root `hpc_sweeps.sh`, `run_all.sh`, `hpc-requirements.txt` | commands, flags, defaults, dates and file names still valid; header comments match |
| `docs/mango-evaluation.md` | only when mango usage changed (native features, gaps, not used, M1–M5) |
| other `docs/*.md` (research, reviews, agendas) | leave as dated records; fix only a pointer that is now wrong |
| each repo `README.md` | Scope section (repo split), install, usage/CLI examples (run one if cheap), outputs and meta fields, network list + properties, algorithm list, package layout tree |
| each repo `CLAUDE.md` | scope + "must not contain" still true |
| DRO `docs/source/**/*.rst` | algorithm parameters, API, examples match the code |
| code docstrings / module headers / decision comments | changed functions describe their new behaviour; every decision has a one-line comment with date + `D-nnn` at the code (CLAUDE.md "Log every decision once") |

Also grep all docs for stale markers: `not merged`, `branch`, `worktree`, `draft`, `open`,
`TODO`, `❓`, `on hold`, `placeholder`, `next:` — each must still be true.

## 3. Verify the state

Only for the repos the merge touched (`r` below):

```bash
cd ~/development/esb && source .venv/bin/activate
for r in <touched repos>; do
  (cd $r && pytest -q | tail -1 && ruff check . -q)
  git -C $r status -sb | head -1; git -C $r worktree list
done
```

The test run confirms the merge (report it); "pushed" (ahead/behind of origin) and open
worktrees go into TODO **State**. Hashes and counts are not written into TODO or CLAUDE.md.

## 4. Edit, commit, report

1. Edit the files (smallest change). Workspace-root files directly; repo files in their repo.
2. Per repo with changes: `git commit` — subject ≤ 72 chars (`Docs: <what> after <feature>`),
   details in the body — local only.
3. Report to Jonas: per file what was wrong and what it says now; facts you could not verify;
   code issues found (not fixed); new ❓ questions. End with the next step from TODO "Start".
