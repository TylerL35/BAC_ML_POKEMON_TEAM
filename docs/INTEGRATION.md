# One branch, three parts: how they fit and how to run them

`integration/team-merge` is the single branch where the team's three parts meet:

```
frontend/  ──HTTP /v1──▶  cardlab.service  ──Python call──▶  pricing/ (pokeprice.hook)
(Lucas)                    (grader + API)                     (David)
```

The contract between them is two files, and only two:

- [`docs/api/result-v1.schema.json`](api/result-v1.schema.json) — the result document, schema **1.1**.
- [`docs/service/CONTRACT.md`](service/CONTRACT.md) — the `/v1` endpoints and the
  `price(card_id, p8, p9, p10) -> dict` calling convention.

The branch also carries an executable version of this page:
`tests/cardlab/test_service_integration_e2e.py` submits a photo job through the real
app, grades it with the GBM fallback, prices it with a fake pricing package, and
validates the whole document against the schema; a second test does the same with the
real `pokeprice.hook` and no pricing data and expects
`price: {"error": "FileNotFoundError"}` on a job that still ends `done`. If that file
is green, the three parts still agree.

## What came from where

| Part | Came from | What it is |
|---|---|---|
| Grader, capture, training, `docs/api/v1.md` | `cardlab-neural` @ `f01dcf9` | the base branch this integration branch was cut from |
| Service schema 1.1, pricing hook, contract, examples | `sdd/service-gradernet` @ `cee4c9f` | `cardlab/service/**`, `docs/service/CONTRACT.md`, `docs/api/result-v1.schema.json` |
| Slab example fix | `sdd/service-gradernet` @ `3359d0e` | holder and expected value in `docs/api/examples/done-slab-price.json` |
| Frontend | `origin/frontend` @ `44c9e3f` (Lucas) | `frontend/` only — React 19 + Vite, talks only to `/v1` |
| Pricing package | `origin/david` @ `c9bf82c` (David) | `pricing/` (subtree merge, his history kept): `pokeprice` + its own tests and `pyproject.toml` |
| Integration work on this branch | `integration/team-merge` | the merges below, plus the frontend's 1.1 reader and `pricing/pokeprice/hook.py` |
| GraderNet in the service (plan Tasks 2–4) | `sdd/gn-serve` (not merged yet) | `cardlab/gn_bundle.py`, `cardlab/gn_infer.py`, `cardlab/service/{runtime,runner,pictures}.py`, `cardlab gn-export`, `--gradernet-dir` |

The merge commits on the branch, oldest first:

| Merge | Brings in |
|---|---|
| `4f003d4` | service schema 1.1 (`sdd/service-gradernet` @ `cee4c9f`) |
| `35fd939` | frontend (`origin/frontend` @ `44c9e3f`) |
| `c9c53d9` | slab example fix (`sdd/service-gradernet` @ `3359d0e`) |
| `9251f54` | pricing package under `pricing/` (`origin/david` @ `c9bf82c`, subtree merge) |

On top of those, two commits are this branch's own: `0bed1ad`
*feat(frontend): read result schema 1.1 (attention list, grade.grade, price errors)* and
`682b82c` *feat(pricing): pokeprice under pricing/ with the service price() hook*.

Nothing of David's landed at the repository root: his package lives under `pricing/`,
with its own `pyproject.toml`, so the service installs it explicitly.

## How to run the three parts together

### 0. Install (Python 3.11+; the service image runs 3.12, which is what was tested)

From the branch root:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[service]"
pip install -e pricing/          # makes `pokeprice.hook` importable
```

### 1. The runtime bundle (grader, optional GraderNet, roster, references, SAM)

Not in git. Get the archive from the owner and unpack it so `manifest.json` sits
directly in `service/runtime/`:

```bash
mkdir -p service/runtime
tar -xzf ~/Downloads/runtime.tar.gz -C service/runtime --strip-components=1
ls service/runtime/manifest.json
```

To build one yourself from a data root: `cardlab export-runtime --out service/runtime`.

The bundle can also carry a **GraderNet** model, which the service then uses instead of
the GBM grader for every job:

```bash
cardlab export-runtime --out service/runtime \
    --grader models/grader-2026-11-18-b-align-dino \
    --gradernet-dir ~/gradernet-bundles/grader-net-A-ship-1130
```

`--gradernet-dir` takes either `cardlab gn-export`'s output (`model.pt`) or a
`train-grader-net` run directory as the pods write it (`final.pt` + `config.json`).
It is copied into the bundle as `gradernet/` and named in `manifest.json`
(`"gradernet": "gradernet"`, or `null` when the bundle has none):

```
service/runtime/
├── manifest.json          # files + sha256, plus "grader": ..., "gradernet": "gradernet"
├── gradernet/             # only with --gradernet-dir
│   ├── model.pt           # the full state dict, encoder weights included
│   ├── config.json        # variant + GraderNetConfig, n_measure + columns, input px,
│   │                      #   ring mm, beta, provenance, metrics
│   ├── encoder/           # the Hugging Face ConvNeXt config ONLY (no weights)
│   └── LICENSE-DINOv3     # DINOv3 attribution/notice
├── cardlab/models/…       # the GBM grader (refs.json) — the fallback
├── cardlab/pristine/…     # in-scope card references + centering references
├── silver/cards.jsonl     # the in-scope roster
└── hf/                    # SAM 2.1's checkpoint, when exported with --sam
```

The loader builds the encoder from `encoder/config.json` alone — never from a pretrained
checkpoint — so the service runs fully offline (`HF_HUB_OFFLINE=1`, no token) and the
weights always come from `model.pt`. A bundle **without** `gradernet/` behaves exactly as
before: the GBM grader, `model_kind: "gbm"`, `grade: null`, `attention: []`.

### 2. The service

Docker (what the frontend talks to by default):

```bash
cd service
docker compose up --build        # http://localhost:8000/docs
```

Compose already sets the two pricing variables and mounts the pricing data:

```yaml
CARDLAB_PRICING_MODULE: pokeprice.hook
POKEPRICE_DATA: /data/pricing
volumes: [ ./pricing-data:/data/pricing:ro ]
```

Without Docker, the same three variables on the command line (this is also the
fastest loop while editing the service):

```bash
export CARDLAB_PRICING_MODULE=pokeprice.hook
export POKEPRICE_DATA="$PWD/service/pricing-data"   # David's model, catalog, history
export HF_HOME="$PWD/service/runtime/hf" HF_HUB_OFFLINE=1
cardlab serve --data-root service/runtime --jobs service/jobs
```

#### Local demo with David's pricing

David's price model needs three files of his own — `model.joblib`, `catalog.parquet`,
`price_history.parquet` — in one folder (nothing else is read, nothing is written to it;
point `POKEPRICE_DATA` at it and leave it read-only). `pokeprice` lives under `pricing/`
on this branch, so put that on the path unless you `pip install -e pricing/` (which also
installs its dependencies, including `lightgbm`):

```bash
export PYTHONPATH="$PWD:$PWD/pricing"          # or: pip install -e pricing/
export CARDLAB_PRICING_MODULE=pokeprice.hook
export CARDLAB_PRICING_SUBPROCESS=1            # call pricing in its own interpreter (see below)
export POKEPRICE_DATA=~/pokeprice-data         # his model.joblib, catalog.parquet, price_history.parquet
export HF_HOME="$PWD/service/runtime/hf" HF_HUB_OFFLINE=1
cardlab serve --data-root service/runtime --jobs service/jobs
```

With that, a graded job's `price` block carries `price_psa8`, `price_psa9`, `price_psa10`,
`expected_value`, `currency` and `as_of`, and the page shows each grade's price and the
expected value. Two things to know:

- `CARDLAB_PRICING_SUBPROCESS=1` makes the pricing call run in a **fresh interpreter**
  (`cardlab/service/pricing_hook.py`), because pokeprice's LightGBM model and the grader's
  torch each ship their own OpenMP runtime and a process that loads LightGBM *after* torch
  segfaults inside `libomp` on macOS (three runtimes mapped: torch's, scikit-learn's and
  Homebrew's). Cost: about a second of extra import per priced job. Leave the variable unset
  to keep the in-process call — fine when the grader is running without torch (no
  GraderNet bundle), where LightGBM loads first and nothing clashes.
- If his files are missing or his package raises, the job still ends `done` with
  `price: {"error": "<ExceptionType>"}` — never a failed grading job.

`HF_HOME` is where SAM 2.1's checkpoint is cached (the bundle carries `hf/`);
`HF_HUB_OFFLINE=1` keeps the service from reaching Hugging Face. Leave
`CARDLAB_PRICING_MODULE` unset, the service looks for a package called `pricing`
(the old default name); this branch's implementation is `pokeprice.hook`, so set the
variable. With `pokeprice.hook` set and no data mounted, jobs still finish `done` with
`price: {"error": "FileNotFoundError"}`. With the variable unset, `pricing` resolves to
this repository's `pricing/` **directory** — a Python namespace package with no
`price()` in it — and the hook treats that as "no pricing package here": `price: null`,
job still `done`. A real module that has no `price` is still reported as an error, so a
mis-wired `CARDLAB_PRICING_MODULE` stays visible.

Grading with GraderNet pins torch to 4 intra-op threads (one listing is a small bag, and
torch's all-cores default spends most of its time synchronising: 44.8 s → 22.1 s wall on
the owner's Mac, same probabilities). Override with `CARDLAB_TORCH_THREADS=<n>` on the
service's environment.

### 3. The frontend dev server

Needs Node 20 or newer.

```bash
cd frontend
npm install
npm run dev                      # http://localhost:5180, proxies /v1 to :8000
```

The Vite dev server forwards `/v1/*` to `http://localhost:8000` (see
`frontend/vite.config.ts`), so the browser sees one origin and the service needs no
CORS settings. If the service runs elsewhere:

```bash
CARDLAB_API_URL=http://some-host:8000 npm run dev
```

No service at hand? `npm run dev:mock` replays the result files in `frontend/fixtures/`
through the same UI.

### 4. Pricing data mount

`POKEPRICE_DATA` is a directory of files that are **not in git**. The hook needs:

| File | Needed for |
|---|---|
| `catalog.parquet` | the card catalog — required, a missing one raises `FileNotFoundError` |
| `model.joblib` | the trained price model — required, a missing one raises `FileNotFoundError` |
| `price_history.parquet` | hold-time advice — optional, its absence is tolerated |

In Docker that directory is `service/pricing-data/` on the host, mounted read-only at
`/data/pricing`. For a local run it is whatever `POKEPRICE_DATA` points at.

## What is still missing

Two things are still missing; neither needs a code change on this branch:

1. **David's pricing files.** `model.joblib`, `catalog.parquet` and (if he has it)
   `price_history.parquet` go into `service/pricing-data/` — or anywhere you point
   `POKEPRICE_DATA` at. Until they arrive the contract test's second case is the real
   behaviour: the job ends `done` and the frontend says *Pricing unavailable
   (FileNotFoundError)*. The files are produced by his pipeline
   (`pokeprice catalog`, `collect`, `images`, `train`) and are never committed.
2. **The converged GraderNet bundle.** Tasks 2–4 of
   `docs/superpowers/plans/2026-12-01-cardlab-service-gradernet.md` are implemented on
   `sdd/gn-serve` (not merged here — the owner merges): `cardlab gn-export` writes the
   offline bundle (`model.pt`, `config.json`, `encoder/`, `LICENSE-DINOv3`),
   `cardlab/gn_infer.py` grades one listing on CPU from it, and
   `cardlab export-runtime --gradernet-dir <dir>` puts it in the runtime bundle as
   `gradernet/`, named in `manifest.json`. With it present every job reports
   `model_kind: "gradernet"`, a `grade.grade` of 8, 9 or 10, `p8/p9/p10`, an `attention`
   list capped at 12 and a `p<index>_attention.jpg` picture. What is still missing is the
   **converged model** itself: today's shipment
   (`data/cardlab/models/grader-net-A-ship-1130`, β untuned, epoch 1 of 40) is a
   placeholder. Swapping in the finished bundle is a file swap — no code change — and the
   frontend already reads those fields, so nothing on the frontend or the pricing side
   has to change when it arrives.

## How teammates update their part

- **Work in your own branch, PR into `integration/team-merge`.** Do not merge into
  `cardlab-neural` or `main`; the owner does that after his review. Never pull this
  branch onto a pod — training stays where it is.
- **Your commits stay yours.** Bring your part in as a merge (or a subtree merge, as
  `pricing/` did), not as a copy of files, so `git log` still shows who wrote what.
- **The contract is not yours to change alone.** If you need a new field or a new
  endpoint, change `docs/api/result-v1.schema.json` and `docs/service/CONTRACT.md` in the
  same PR and say who consumes it:
  - frontend changes read the document through `frontend/src/lib/read.ts` and
    `frontend/src/api/types.ts`;
  - the pricing side is behind `price(card_id, p8, p9, p10) -> dict` — the six keys
    `price_psa8`, `price_psa9`, `price_psa10`, `expected_value`, `currency`, `as_of`
    are what the frontend shows, extra keys are allowed, `null` means unknown, and a
    failure must be raised, never returned as a fake price. A missing pricing package
    or a broken one can only ever add an error entry to the result; it never fails a
    grading job.
- **Add a test file, never edit an existing one.** The cardlab suite is run with
  `PYTHONPATH="$PWD" .venv/bin/python -m pytest -q` from the branch root; the pricing
  package's own suite with `cd pricing && .venv/bin/python -m pytest -q`; the frontend
  with `cd frontend && npm test`. `tests/cardlab/test_service_integration_e2e.py` is the
  cross-part check — extend it (in a new file) if your change crosses a boundary.
