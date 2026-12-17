# cardlab: the card condition pipeline

> Reference for the `cardlab` pipeline, moved here from the old root README. Numbers are as of
> 2026-11-18 to 2026-11-29; see the [project README](../README.md) for the overview.

Estimate the condition of a Pokémon card from the photos in an eBay listing.

The project has three models:

1. **Condition**: how good is the card in these photos? (`cardlab/`)
2. **Pricing**: what is a card in that condition worth?
3. **Decision**: which listings are mispriced?

The condition work covers **Scarlet & Violet base set (sv01)**,
the 93 rare-and-above cards, and is aimed at telling **PSA 8, 9 and 10** apart. That range is where the
labelled data is, and it is the range that matters for pricing.

> **Status: experimental.** The grader is close to chance on cards it has never seen (balanced accuracy
> ≈ 0.37 across three grades). The data pipeline, card registration and centering measurement work; the
> grading accuracy does not yet. See [Current results](#current-results).

---

## Repository layout

```
cardprep/          Stage-1 image prep (older): sold-comps fetch, crop, center, blur check,
                   SigLIP embeddings, single-card filter
cardlab/           The condition pipeline: collection, registration, measurement, grading
  service/         Pieces of the local grading service (runtime bundle, on-disk job store)
tests/             pytest suite (tests/cardlab/ for cardlab, top level for cardprep)
docs/superpowers/  Design specs, implementation plans and live results for every stage
pyproject.toml     One package; installs the `cardlab` CLI
```

### What `cardlab` does

| Stage | Command | What it does |
|---|---|---|
| 0 | `collect`, `galleries`, `fetch` | Search the eBay Browse API for every in-scope card, fetch each listing's full photo gallery, download photos and the pristine card images |
| 1 | `ingest` | Join candidates to the fetch log → `corpus.parquet` |
| 2–5 | `process` | Find the card in each photo (rules, then a SAM 2.1 segmentation fallback), straighten it, measure it, cut out corner/edge regions, score photo quality |
| 6 | `dataset` | Group duplicate photos, split by card (so test cards are never seen in training), build labels and the training manifest |
| 9 | `embed` | Embed each region with a frozen DINOv3 ConvNeXt-Tiny (SigLIP 2 as a comparison) |
| 11 | `train-grader` | Train the 8 / 9 / 10 grader on top of the frozen features, comparing feature sets |
| — | `score` | Score one listing and print the result as JSON |
| — | `export-runtime` | Package the grader and reference data for the Docker service |

Centering (stage 3) adds `centering-refs`, `recenter` and `centering-check`. Diagnostics: `env-check`,
`smoke`, `qc`, `regcheck`, `slab-bench`, `centering-audit`. Run `cardlab --help` or
`cardlab <command> --help` for options.

---

## Setup

Requires **Python 3.11+**. PyTorch and Hugging Face models are downloaded on first use.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Add `.[service]` as well for the FastAPI service dependencies.

### Configuration

Settings are read from `.env` in the repo root or its parent directory, then from environment variables.

```bash
cp .env.example .env
```

| Variable | Used for |
|---|---|
| `EBAY_CLIENT_ID`, `EBAY_CLIENT_SECRET` | eBay Browse API (`cardlab` collection) |
| `SOLDCOMPS_API_KEY` | sold-comps API (`cardprep`) |
| `CARDLAB_DATA_ROOT` | Where data is written; defaults to `../data` (next to the repo) |

Any other field in [`cardlab/config.py`](../cardlab/config.py) can be overridden with a `CARDLAB_` prefix
(for example, `CARDLAB_REGISTRATION_RULES=v1`).

To check the keys are set without printing them:

```bash
cardlab env-check
```

`.env` and `data/` are git-ignored. Never commit them.

---

## Running the pipeline

Collection is limited by the eBay quota: the call ledger stops at 4,800 calls a day
(`CARDLAB_EBAY_DAILY_CALL_CAP`). A typical full run:

```bash
cardlab collect --graded       # graded listings first
cardlab collect
cardlab galleries
cardlab fetch --limit-per-card 25
cardlab ingest
cardlab process
cardlab dataset
cardlab embed
cardlab train-grader
```

Add `--refresh` to `collect` to pick up new listings after an earlier run. Score a single listing with
the newest saved model:

```bash
cardlab score --help
```

Outputs are written under `$CARDLAB_DATA_ROOT/cardlab/`, including the corpus, measurements,
embeddings, models, and HTML reports such as `dataset/centering_check.html`.

---

## Tests

```bash
pytest
```

The tests use synthetic cards and mocked HTTP (`respx`), so they need no API keys or network access.

---

## Current results

Numbers come from the live results files in `docs/superpowers/plans/` (as of 2026-11-18).

| Measure | Result |
|---|---|
| Usable PSA 8 / 9 / 10 listings | 2,001 (295 / 1,068 / 638) |
| Registered photos (quality ≥ 0.6) | 11,587 |
| Grader, held-out cards (balanced accuracy, 3 grades) | ≈ 0.37 (chance is 0.33) |
| Centering coverage | backs 88 %, fronts 43 % (target 70 %) |

The centering arithmetic is accurate on synthetic cards. On real photos, it is limited by two things:

1. **The `edge` fallback has no sanity check.** It causes most of the PSA 10 outliers.
2. **Registration errors on slabs.** The card outline sometimes snaps to the slab instead of the card
   inside it. About 0.5 mm of outline error is about 10 points of centering.

Which of these to fix first is still an open decision. See
[`2026-11-18-cardlab-centering-results.md`](superpowers/plans/2026-11-18-cardlab-centering-results.md).

**Neural steps 1–2 (code complete; live numbers pending).** The corner network
(`corner-label`, `corner-import`, `corner-synth`, `corner-train`, `corner-bench`), the
multi-set collector (`cards-sync`, `collect --sets/--grade`), the frozen sv01 folds and
the self-supervised adapter (`ssl-train`, `ssl-gate`) are implemented and covered by new
offline tests. No live training, benchmark labels or extra-set collection has been run
yet, so no before/after corner error or centering coverage is claimed here. The results
file records code status and what the next live run must produce:
[`2026-11-29-cardlab-neural-steps-1-2-results.md`](superpowers/plans/2026-11-29-cardlab-neural-steps-1-2-results.md).

---

## Roadmap

- **Local grading service (in progress).** A Docker container that teammates run locally. They submit
  photos or an eBay URL, get a job id, and poll for intermediate results (card outline, centering
  overlay, corner/edge close-ups) and the final score. The runtime bundle and job store are built; the
  HTTP API is next. Spec:
  [`2026-11-18-cardlab-local-service-design.md`](superpowers/specs/2026-11-18-cardlab-local-service-design.md).
- **Better registration on slabs**, so centering can be measured on the card inside the holder.
- **Neural step 1 live:** label the ~300-photo corner benchmark, train the corner network,
  and adopt `fallback`/`first` only if it beats the rules on median mm, rescues failures and
  keeps identity parity within 0.05.
- **Neural step 2 live:** collect grade-8-first listings from the chosen SV-era sets, freeze
  the sv01 folds, then run the SSL gate. The frozen DINOv3 stays the default until both
  probe metrics improve.
- **Stage 3 fine-tuning** once there are about 3,000 labelled cards.

## Design documents

| Document | Covers |
|---|---|
| [`specs/2026-11-14-condition-corpus-factory-design.md`](superpowers/specs/2026-11-14-condition-corpus-factory-design.md) | Overall condition model and data factory |
| [`specs/2026-11-17-cardlab-stage-2-design.md`](superpowers/specs/2026-11-17-cardlab-stage-2-design.md) | Stage 2: graded data, registration, 8/9/10 grader |
| [`specs/2026-11-18-cardlab-centering-design.md`](superpowers/specs/2026-11-18-cardlab-centering-design.md) | Centering measurement |
| [`specs/2026-11-18-cardlab-local-service-design.md`](superpowers/specs/2026-11-18-cardlab-local-service-design.md) | Docker grading service |
| [`specs/2026-11-29-cardlab-neural-steps-1-2-design.md`](superpowers/specs/2026-11-29-cardlab-neural-steps-1-2-design.md) | Corner network, multi-set data, self-supervised DINOv3 |
| [`plans/2026-11-29-cardlab-neural-steps-1-2.md`](superpowers/plans/2026-11-29-cardlab-neural-steps-1-2.md) | Implementation plan for neural steps 1–2 |
| [`STEERING.md`](superpowers/STEERING.md) | Running decisions and notes during the build |

## Model licences

The grader uses **DINOv3**, which has a custom licence: commercial use is allowed, and any
redistribution must include the licence. **SAM 2.1** and **SigLIP 2** are downloaded from Hugging Face
under their own licences.
