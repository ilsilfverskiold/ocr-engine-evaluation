# CLAUDE.md — engine-expansion worktree

Orientation for agents working in this tree. Read this before touching anything.

## What this tree is

- A **git worktree** of the published repo `ilsilfverskiold/ocr-engine-evaluation`, branch
  `engine-expansion`. The main checkout is `../ocr-benchmark` (branch `main`, which publishes the
  GitHub Pages viewer). Run git from inside this directory; never `cd` to the main checkout.
- **Several Claude sessions may edit this tree at once.** Check `git status` before anything
  destructive and leave files you did not create alone (e.g. `results-export-for-analysis.md`
  belongs to another session). The stash stack is shared across worktrees: never bare
  `git stash` / `git stash pop`.
- **No `.venv` here.** Use `../ocr-benchmark/.venv/bin/python` (Python 3.13).
  Tests: `python -m pytest tests/` — offline only; `conftest.py` strips every paid API key.

## Non-negotiable rules (same as the parent ocr-test project)

- **Never run benchmark, judge, engine or Modal commands unless the user explicitly says
  "run it"** — including free ones (`--check`, `--dry-run`, `--estimate`). Answer config
  questions from source. Before any paid call, print docs × calls × $ and the exact
  prompt/config, then wait.
- **No local model inference.** Anything model-shaped runs as a Modal app.
- **A newer model version is a new engine, never a `MODEL_ID` swap.** Changing a deployed
  app's model invalidates everything measured. Flag drift and stop.
- **Commits:** one verified change per commit, what + why message, **no AI/co-author
  trailers** — the repo is published as the user's own work. The user pushes.
- **Tone in README/public_docs:** plain and factual. Six legs; the LLM judge is a scoring
  method, the silver-page judged text an estimate, never a leg.
- A flaw is not a task: check whether fixing it changes a result before working on it.
  Do only what was asked. Account for every new/modified path before finishing
  (`git status --untracked-files=all`); scratch work goes in the session scratchpad, never here.
- Never add a parsing/matching rule after inspecting one engine's reply; format violations
  score as a pipeline would score them.

## Current state (2026-11-29)

- Published run: **20261129T182412Z** — 29 engines × 93 pages × 6 legs, every KV row settled.
  `results/runs/<TS>_results.jsonl.gz` + `_inference.jsonl` + `_run.json`; readers pick the
  newest complete scored run automatically.
- Scorer versions: kv `shared-fields-v10-container-keys-excluded`, schema `shared-fields-v2-…`,
  tables `gold-table-values-v9-…`, markdown `markdown-structure-v3-spans-reflow`, geometry v8.
- Rules of each leg: `public_docs/scoring-design.md` (read in full before auditing scores).
- Work log: **`docs/engine-expansion-changes.md`** (gitignored, stays local). Append an entry
  per piece of work: what was done, what was validated, what was *not* run. The current
  engine-candidate queue is in its latest entry.

## Adding an engine (the current task)

1. One `EngineSpec` in `engines.py` — the single registry everything derives from (CLI,
   `--check`, `--estimate`, deploy, costs, normalizer capabilities). Never restate engine
   lists elsewhere. Set `engine_type` (the viewer needs it) and `default=False`.
2. Fields that change scoring: `native_legs`, `prompted_legs`, `accepts_task`, `leg_prompts`
   (a model-card prompt overrides the generic leg prompt — cite the source), `table_format`,
   `schema_render`, `non_json_legs`.
3. A runner in `runners/<name>_runner.py` subclassing `OCRRunner`; self-hosted engines get
   `modal_apps/<name>_app.py` with a **pinned `MODEL_REVISION`**, authoritative `GPU_TYPE`
   in the app file, and one measured batch per container returning
   `{results, batch_gpu_seconds, gpu_type, startup_gpu_seconds, is_cold_start}`.
   GPU rates: `modal_apps/_shared.py`. GPU changes = edit the engine's own app and redeploy;
   never probe apps.
4. Hosted APIs: `required_env` keys, `default_limits` with a sourced basis, `cost_per_page`
   for `--estimate` with `cost_notes`.
5. Preflight tests are fine for **new** engines (never for engines with saved runs), but each
   Modal test bills a GPU container — state the cost first and wait for "run it".
6. Hosted engines get one retry per failed call, best attempt kept; Modal apps decode at
   temperature 0 and are not retried.

## Viewer

`python -m http.server 8000` in this directory → `localhost:8000/viewer/viewer.html`.
The Results view recomputes nothing; every cell is checked by
`viewer/checks/verify_results.py` (needs the served repo, Chrome and `websockets`; one
browser, one run — no broad sweeps for small tweaks).
