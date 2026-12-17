# CardLab: Pokémon card condition and value from eBay photos

**Grade a Pokémon card from the photos in an eBay listing, then estimate what it's worth.** CardLab finds the card in
each photo, flattens it, measures centering and wear on nine regions per side, and predicts the odds that PSA would
grade it 8, 9 or 10. A pricing model turns those odds into an expected value. A local web app shows every step.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-DINOv3%20%2B%20SAM%202.1-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/service-FastAPI%20%2B%20Docker-009688?logo=fastapi&logoColor=white">
  <img alt="React" src="https://img.shields.io/badge/frontend-React%2019%20%2B%20Vite-61DAFB?logo=react&logoColor=white">
  <img alt="Scope" src="https://img.shields.io/badge/scope-Scarlet%20%26%20Violet%20base%20(sv01)-ffcb05">
</p>

> **Status: in active development.** The pipeline, card registration and the service work end to end. GraderNet is
> being retrained: the current run reaches about 60% balanced accuracy on cards it never saw (chance is 33%) and hasn't
> converged yet (see [Results](#results)). The trained models are proprietary and are not included in this repository.

## How it works

```mermaid
flowchart LR
    A[eBay listings] -->|collect, fetch| B[Listing photos]
    B -->|register: rules → SAM 2.1| C[Flattened card<br/>1024×1430]
    C -->|measure| D[Centering, whitening,<br/>9 regions per side]
    D -->|DINOv3 features| E[Grader<br/>P8 / P9 / P10]
    E -->|pokeprice| F[Expected value,<br/>grade-or-sell]
    E --> G["/v1 API"]
    F --> G
    G --> H[Web app]
```

1. **Collect.** Search the eBay Browse API for every in-scope card, PSA-graded listings first, and download each
   listing's full photo gallery plus a pristine reference scan of the card.
2. **Register.** Find the card in each photo, including through sleeves, toploaders and PSA slabs. A geometric fit
   (flood-fill mask, sub-pixel edges, RANSAC lines) runs first, and SAM 2.1 rescues the failures. Each photo is then
   flattened and oriented against the reference.
3. **Measure.** Read the border widths relative to the reference artwork for centering, then cut corner, edge and
   surface regions and score photo quality.
4. **Grade.** Frozen DINOv3 features feed a gradient-boosted grader. **GraderNet** is a reference-paired attention
   network over the nine region tiles, trained with cross-validation on rented 8× A40 GPU pods.
5. **Price.** `pokeprice` (LightGBM on log price) gives the price at each grade, the expected value, and whether to
   grade before selling.

## What's in the repo

| Folder | What it is | Docs |
|---|---|---|
| [`cardlab/`](cardlab) | The condition pipeline and CLI: collection, registration, measurement, dataset, embeddings, graders, GraderNet | [pipeline reference](docs/CARDLAB.md) |
| [`cardlab/service/`](cardlab/service) + [`service/`](service) | Local grading service: a FastAPI `/v1` API in a CPU-only Docker image | [service README](service/README.md) · [API](docs/api/v1.md) |
| [`frontend/`](frontend) | Web app: submit photos or an eBay link, watch each step, see centering, close-ups, grade odds and value | [frontend README](frontend/README.md) |
| [`pricing/`](pricing) | `pokeprice`: card identification, condition, and price prediction with a range | [pricing README](pricing/README.md) |
| [`cardprep/`](cardprep) | Stage-1 image prep: sold-comps fetch, crop, center, blur check, SigLIP embeddings | |
| [`docs/`](docs) | How the parts connect, the API contract, design specs and live results | [integration guide](docs/INTEGRATION.md) |
| [`tests/`](tests) | pytest suite on synthetic cards with mocked HTTP, so it needs no keys or network | |

## Results

GraderNet's figure is from the current training run. The other numbers come from the committed results files in
[`docs/superpowers/plans/`](docs/superpowers/plans).

| Measure | Result |
|---|---|
| Listings seen / with downloaded photos | 36,090 / 5,011 across 93 cards |
| Usable PSA 8 / 9 / 10 listings | 2,001 (295 / 1,068 / 638) |
| Single-photo registration (rules v1 → v2 → + SAM) | 29.0% → 63.4% → **66.0%** |
| Slab photos registered | 10.3% → **69.9%** |
| Centering coverage, backs / fronts | 88% / 43% (target 70%) |
| **GraderNet, cards it never saw** (retraining, not yet converged) | **≈ 60% balanced accuracy** |
| Chance, or always answering "PSA 9" | 33% balanced accuracy (52.9% plain accuracy) |

Most PSA-graded photos are 9s, so always answering "9" is right about half the time while learning nothing. Balanced
accuracy averages the hit rate over PSA 8, 9 and 10, so that shortcut scores only 33%. Separating grades from listing photos is hard: median centering scores for PSA 8, 9 and 10 cards are
nearly identical (0.112 / 0.111 / 0.117). GraderNet compares each of the nine regions against a pristine reference scan
of the same card instead of judging the photo alone. [`docs/PROJECT_SUMMARY.md`](docs/PROJECT_SUMMARY.md) has
the full write-up.

## Quick start

**Run the grading service and web app** (Docker and Node 20+):
```bash
# 1. the service: needs the runtime bundle (models + references) in service/runtime/
cd service && docker compose up --build        # API docs at http://localhost:8000/docs

# 2. the web app, in another terminal
cd frontend && npm install && npm run dev       # http://localhost:5180
```
The runtime bundle (trained models and references) is proprietary and not in git. With your own data you can build
one with `cardlab export-runtime --out service/runtime`; see the [service README](service/README.md). To try the web app without the service, run `npm run dev:mock` in `frontend/`. It replays the bundled
example results.

**Work on the pipeline** (Python 3.11+):
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,service]"
cp .env.example .env            # eBay API keys; check them with: cardlab env-check
pytest                          # no keys or network needed
cardlab --help
```

## Team

| | Worked on |
|---|---|
| [Tyler Ly](https://github.com/TylerL35) | Condition pipeline (`cardlab`), GraderNet, grading service, integration |
| [Linson Lee](https://github.com/leelinson) | Project manager |
| [Lucas Ting](https://github.com/lucasting1220) | Frontend |
| [David Gu](https://github.com/davidgu826) | Pricing model (`pokeprice`) |
| Justin Elkareh | eBay data collector |

## Licences

The trained models and runtime bundles are proprietary. The code that uses them is here, but the weights are not.
The grader builds on **DINOv3**, which has its own licence: commercial use is allowed, and redistribution must include
the licence (shipped as `LICENSE-DINOv3` inside runtime bundles). **SAM 2.1** and **SigLIP 2** are downloaded from Hugging
Face under their own licences.
