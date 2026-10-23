# GUI

Streamlit app, one file: `app.py`. Five screens, per masterplan §12.

```bash
make setup-gui   # one-time: uv venv --python 3.12 .venv + install extras
make gui         # .venv/bin/streamlit run app.py
make test-gui    # headless smoke test of every screen
```

**Why a separate interpreter:** the core pipeline is stdlib-only and runs on the system
`python3` (3.15). Streamlit has no 3.15 wheels yet, so the GUI lives in a 3.12 venv. The
venv is gitignored; `make setup-gui` recreates it.

## Screens

| Screen | Purpose |
|---|---|
| **Sources** | Adapter table with status light, capabilities, auth, quota used/limit and reset date. "Test connection" runs preflight only (no data fetched). |
| **Target cards** | Filter the catalog by set/rarity, see how many cards a scope yields, save it as a YAML preset in `config/presets/`. |
| **Job builder** | Form generated from the adapter's `config_schema`. Shows estimated calls, remaining budget and preflight result **before** running. Blocks a job that would exceed the quota. Dry run on by default. |
| **Run monitor** | Job states, per-run added/skipped/calls, call counts grouped by adapter and endpoint. |
| **Data browser** | Any entity, filtered by card / grade bucket / match confidence. Reverse-chronological, CSV download, raw JSON view per row. |

## Design rules encoded in the app

- **Dry run defaults to on.** A new job cannot spend quota by accident.
- **No delete controls anywhere.** `test_gui_app.py::test_no_delete_controls` enforces this
  mechanically — it fails if a button labelled delete/remove ever appears.
- **Over-budget jobs are blocked, not warned.** If `estimated_calls > remaining`, the run
  button is inert and the reason is printed.
- **The GUI is optional.** Every job is runnable from the CLI, so the pipeline stays
  scriptable and testable without a browser.

## Worker

The sidebar's "Worker: process queued jobs" drains the queue in-process. For long runs use
the standalone worker instead, so a closed tab cannot kill it:

```bash
make worker     # polls data/ops/jobs.jsonl
```
