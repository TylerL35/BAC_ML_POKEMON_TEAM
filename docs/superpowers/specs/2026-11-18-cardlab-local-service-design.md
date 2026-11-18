# cardlab — Local grading service in Docker (design)

**Date:** 2026-11-18
**Status:** Draft for the owner's approval.
**Builds on:** stage 2 and the centering work (`docs/superpowers/plans/2026-11-18-cardlab-centering-results.md`),
on branch `cardlab-stage-2`.
**Part of:** stage 3, pieces 2 and 3 (the output package and the way in), done before more accuracy work.

---

## 1. Intent

The owner's teammates are building a frontend. Frontend work is not the owner's job; his job is a
**clean, documented way to hand data to them**. They need to:

- submit a card (a set of photos, or an eBay listing);
- get the **in-between values while grading runs**, not only at the end;
- show **pictures**: the found card outline, the centering overlay, and the corner/edge close-ups;
- get the **final score**.

Accuracy work continues afterwards, so the handoff must stay stable while the models behind it
change. The grader today is near chance (balanced 0.37 on held-out cards), so every number it returns
is labelled experimental.

## 2. Decided by the owner (2026-11-18)

- Ship this **before** more optimisation, so teammates are unblocked.
- **Docker**, run locally by each teammate (a hosted server can come later, with the same container).
- **Both inputs**: uploaded photos and eBay listing URLs.
- **Background jobs** (approach 1 below): submit, get a job id, read results as each step finishes.
- Intermediate values must be saved and available to the frontend during grading.
- The frontend needs ingest, intermediate values, pictures of the outline, centering and sub-regions,
  and the final score.

## 3. Approaches considered

1. **Background jobs (chosen).** `POST` returns a job id at once; the service writes each finished
   step into the job's result; the frontend polls. Gives in-between values during grading and
   copes with slow runs (SAM on CPU in Docker: tens of seconds per listing).
2. One request, one answer. Simpler, but no partial results and long requests time out.
3. Command-line only, results folder. Simplest, but nothing for a frontend to call.

Hosting on Vercel was ruled out first: Python functions are capped at 500 MB, run on CPU only with
2–4 GB of memory and reject request bodies over 4.5 MB, which does not fit PyTorch + SAM and
multi-photo uploads.

## 4. Goals, non-goals, anti-goals

**Goals**

- A teammate with Docker gets a working service with: clone, download one runtime bundle, add
  their own eBay keys if they want URL input, `docker compose up`. Documented in one README.
- An HTTP API on `http://localhost:8000` (§5.2), with interactive docs at `/docs`.
- A versioned result schema (§5.3) with a JSON Schema file, a written guide, and **example result
  files** so the frontend can be built against fixtures without running any model.
- Every picture listed in §5.4 saved per job and served by URL.
- Every value either present or `null` with a reason; nothing silently missing.
- Works on Apple-silicon Macs and on x86-64 Linux/Windows (Docker images for `linux/arm64` and
  `linux/amd64`), CPU only.

**Non-goals**

- The frontend itself; cloud hosting; user accounts or auth; GPU support; DINOv3/SigLIP in the image
  (the saved grader does not use them); any accuracy change; fine-tuning.

**Anti-goals** (failures even if it runs)

- A grade or centering number presented as reliable. Every grade carries `experimental: true` and the
  model's measured accuracy.
- A schema that changes shape without a version bump.
- A teammate needing the training data, the owner's eBay keys, or the owner's Hugging Face login.
- Secrets inside the image or the repo.
- The stage 2 edge-search centering fallback producing numbers (it was the main source of wrong
  centering): the service runs with `centering_fallback = False`.

## 5. Design

### 5.1 What runs

One container: a small web app (FastAPI) plus **one background worker** that takes jobs one at a time
from an on-disk queue. A job runs the existing grading path (`score_listing.score_photos` /
`score_listing`), split into the steps below, and writes the job's `result.json` after each step:

1. `fetched`: photos received or downloaded from eBay; card resolved (title or `card_id`).
2. `registered`: per photo, outline found or not (method, holder, quality, front/back).
3. `centering`: per photo, the `ctr_*` values and overlay.
4. `regions`: per photo, the nine region close-ups (four corners, four edges, the art surface) with their measurements and whether each
   is gradable.
5. `graded`: the listing-level grade and probabilities, or "can't tell" with a reason.

Job state: `queued`, `running` (with the current step), `done`, `failed` (with a reason). Jobs live in
a mounted `jobs/` folder (one sub-folder per job) and are kept for 7 days.

### 5.2 API (v1)

| Method and path | Purpose |
|---|---|
| `GET /v1/health` | service, schema and model-bundle versions; whether eBay input is enabled |
| `GET /v1/cards` | the 93 in-scope cards (id, number, name, rarity, reference-image URL), for a picker |
| `POST /v1/jobs` | start a job: either multipart `photos[]` + `card_id`, or JSON `{"ebay_url": …}` |
| `GET /v1/jobs/{id}` | status, current step, and the result so far (same shape as the final result) |
| `GET /v1/jobs/{id}/files/{name}` | a picture from that job |

eBay input is enabled only when `EBAY_CLIENT_ID` and `EBAY_CLIENT_SECRET` are present in the
teammate's own `.env`; otherwise `POST` with `ebay_url` returns an error saying so. The service never
logs or returns key values.

### 5.3 Result schema v1 (outline)

`result.json`, with `schema_version: "1"`:

- `job`: id, status, step, timings per step, input kind.
- `card`: id, number, name, `in_scope`, `title_other_set` warning, how it was resolved.
- `photos[]`, one per photo, in input order:
  - `side` (front/back/unknown), `registered`, `register_method`, `holder`, `register_quality`,
    `reason` when not registered;
  - `images`: `original`, `outline` (photo with the found card outline drawn), `canon` (the
    flattened card);
  - `centering`: `lr`, `tb`, `psa_ratio_lr`, `psa_ratio_tb` (e.g. "57/43"), `borders_mm`,
    `confidence`, `method`, `reason` when not measured, `overlay` image;
  - `regions[]`, nine entries (`REGION_NAMES`): `name`, `gradable`, `reason`, `image` (the close-up), and the
    measurements (`whitening_frac`, `outline_dev_mm`, `sharpness`, `glare_frac`, `anomaly_border`,
    `anomaly_silhouette`).
- `centering`: the listing's chosen front and back centering (best-confidence photo of each side).
- `grade`: `score`, `p8`/`p9`/`p10`, `interval`, `can_tell`, `reason`, `experimental: true`,
  `model` (bundle id) and `model_accuracy` (held-out balanced accuracy and exact accuracy from the
  bundle's `metrics.json`).
- `warnings[]`: e.g. other-set title, lot listing, low resolution.

Pictures are referenced by name and fetched with `GET /v1/jobs/{id}/files/{name}`.

### 5.4 Pictures per photo

`original.jpg`, `outline.jpg`, `canon.jpg`, `centering.jpg` (when measured), and one close-up per
region (`region_<name>.jpg`). JPEG, longest side ≤ 1600 px for photos and ≤ 512 px for close-ups.

### 5.5 The runtime bundle

Everything the service needs that is not code, built by a new `cardlab export-runtime` command from
the owner's data, and published by the owner as one versioned archive (~200 MB):

- the grader bundle `cardlab` loads today (`models/grader-*`; currently `grader-2026-11-18-b-align`,
  0.6 MB);
- the card roster for the 93 cards;
- the 93 reference images and `centering_refs.json` + `back_reference.png` (~12 MB);
- the SAM 2.1 small checkpoint the registration fallback uses (`facebook/sam2.1-hiera-small` on
  Hugging Face, Apache-2.0, not gated; ~180 MB), stored as a Hugging Face cache folder so the
  container runs with `HF_HUB_OFFLINE=1`. The `sam2` package is installed in the image;
- `manifest.json`: bundle id, creation date, schema version, file list with SHA-256.

Teammates unpack it into `runtime/`, mounted read-only. No training data, photos, parquet tables or
embeddings are in it.

### 5.6 Docs for teammates

`service/README.md` (setup in five steps, troubleshooting), `docs/api/v1.md` (every field, every
reason value, how to poll), `docs/api/result-v1.schema.json`, and `docs/api/examples/` with at least
three real result files (a measured raw card, a slab with a back photo, a "can't tell" listing) and
their pictures.

## 6. How it is checked

- API tests with a fake segmenter and synthetic cards: job lifecycle, both inputs, each step appears
  in order, every result validates against the JSON Schema, every `null` has a reason.
- The example files validate against the schema (a test), so docs and code cannot drift.
- The owner builds and runs the image on his Mac, submits three real listings and one photo set, and
  records time per listing in the results file.
- A teammate (or the owner on a clean checkout) follows only the README and gets a result.

## 7. Constraints

- All stage 2 global constraints hold (writes only under `data/cardlab/` for the existing pipeline;
  no slice 1 test edits; never touch `.env`).
- The service reads only the runtime bundle and its own `jobs/` folder; it never writes into
  `data/cardlab/`.
- CPU-only PyTorch in the image to keep it small.
- The centering branch is merged first; the service builds on it.

## 8. Whose call was what

**The owner's:** ship before optimisation; Docker run locally; both inputs; background jobs; the frontend
needs ingest, intermediate values, pictures and the final score; clean documented handoff.

**The spec writer's (please check):**

- FastAPI, one worker processing jobs one at a time, on-disk job folders kept 7 days.
- Teammates use their own eBay keys; without keys, only photo input works.
- Photo uploads name the card with `card_id` from `/v1/cards` (automatic recognition later).
- DINOv3/SigLIP left out of the image; edge-search centering fallback off.
- Grades always marked experimental, with the model's measured accuracy attached.
- The runtime bundle as one downloadable archive the owner publishes (where to host it is open:
  a GitHub release or a shared drive).
- `linux/arm64` and `linux/amd64` images, CPU only.

**Settled by the spec writer after reading it as the builder:**

- **Where the service's data lives.** `score_listing` and `fetch_urls` read and write under
  `settings.data_root` (photos, fetch log). In the container `data_root` points at the service's own
  writable volume (`/data`), into which the runtime bundle is placed at start-up; the owner's real
  `data/cardlab/` is never mounted. Downloaded eBay photos go to the job's own folder.
- **Centering in the service result is the new `ctr_*` measurement**, not the stage 2 `centering_*`
  columns. `cardlab score`'s own JSON keeps its current `centering` block unchanged, because existing
  slice 1 tests pin it; the service builds its centering block from `ctr_*` itself.
- **Steps during grading.** `score_photos` runs everything in one call today; the builder adds a
  per-step callback (or splits the function) so the job file is updated after each step in §5.1. The
  final answer must equal what `cardlab score` returns for the same input (a test).
- **Timeouts.** A job that runs longer than 10 minutes is marked `failed` with reason `timeout`.

**Left to the builder:** code layout; how steps are split out of `score_listing`; picture drawing style;
JSON Schema tooling; the Dockerfile details.
