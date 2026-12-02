# cardlab — local grading service

A small HTTP service that grades a Pokémon card from a few photos or from an eBay
listing URL. You run it locally with Docker; nothing leaves your machine except
the eBay request when you submit a listing URL.

> **The grades are experimental.** The grader is a weak signal — expect the output to be
> close to chance, whichever model the runtime bundle serves. Each result reports the
> serving model's own held-out figures in `grade.model_accuracy` when the bundle records
> them, and `null` values when it does not; they are figures about that model, not a
> confidence for this card. Use the output to build and test your frontend, not to price
> a card.

The result format is versioned and stable; every value is either present or `null`
with a reason. The authoritative field list is
[`docs/api/v1.md`](../docs/api/v1.md) plus
[`docs/api/result-v1.schema.json`](../docs/api/result-v1.schema.json).

## Prerequisites

- Docker Desktop (macOS/Windows) or Docker Engine with Compose v2 (Linux).
- About **4 GB of free disk**: roughly 2 GB for the image (CPU PyTorch), 200 MB
  for the runtime bundle, and room for job pictures.
- No GPU. The service runs on CPU everywhere, including Apple silicon.

## Five steps

### 1. Clone the repository

```bash
git clone <repository-url> cardlab
cd cardlab
```

### 2. Get the runtime bundle

The models, the 93-card roster, the reference images and the SAM 2.1 checkpoint are
not in git. They ship as one archive the owner publishes (about 200 MB); ask him
for the current one (`runtime.tar.gz`, `cardlab-runtime-<date>.tar.gz`, …). Unpack
it so that `manifest.json` sits directly in `service/runtime/`:

```bash
mkdir -p service/runtime
tar -xzf ~/Downloads/runtime.tar.gz -C service/runtime --strip-components=1
ls service/runtime/manifest.json
```

The archive holds the bundle in a single top-level folder, which is what the
`--strip-components=1` unpacks away.

The service mounts `service/runtime/` read-only and copies it into its own Docker
volume on first start. You never need to edit it; to update the model, replace the
folder and restart (`docker compose up --build`).

### 3. (Optional) add your own eBay keys

Only listing-URL input needs eBay API keys; photo uploads work without them. This
step and the next one run from `service/`:

```bash
cd service
cp .env.example .env
# then edit .env and fill in your own EBAY_CLIENT_ID / EBAY_CLIENT_SECRET
```

`service/.env` is git-ignored. Use your own keys, never someone else's, and never
commit the file.

### 4. Start the service

From `service/` — the folder with `docker-compose.yml`; run `cd service` first if
you skipped step 3:

```bash
docker compose up --build
```

The first build takes several minutes (PyTorch and SAM 2.1 are large); later starts
take seconds. The container prints a line when it is listening on port 8000.

### 5. Open the interactive docs

<http://localhost:8000/docs> — FastAPI's Swagger UI lists every endpoint and lets
you upload photos from the browser.

## Calling it with curl

```bash
# is it up, and which bundle is loaded?
curl -s http://localhost:8000/v1/health

# the in-scope cards, for a picker
curl -s http://localhost:8000/v1/cards
```

### A job from photos

```bash
curl -s -X POST http://localhost:8000/v1/jobs \
  -F card_id=sv01-253 \
  -F photos=@front.jpg \
  -F photos=@back.jpg
# {"job_id": "…", "status_url": "/v1/jobs/…"}
```

Up to 12 photos, 20 MB each, JPEG or PNG. The server decodes every upload and
refuses a corrupt file before creating a job.

### A job from an eBay listing

```bash
curl -s -X POST http://localhost:8000/v1/jobs \
  -H 'content-type: application/json' \
  -d '{"ebay_url": "https://www.ebay.com/itm/366749903594"}'
```

Requires the keys from step 3; without them the API answers `ebay_keys_missing`.

### Reading the result

```bash
curl -s http://localhost:8000/v1/jobs/<job_id>       # poll every second
curl -s -o outline.jpg \
  http://localhost:8000/v1/jobs/<job_id>/files/p0_outline.jpg
```

Poll every second and stop at `done` or `failed`. The result is written after each
step, so `job.step` tells you how far it got: `fetched` → `registered` →
`centering` → `regions` → `graded`. A failed job keeps the step it was on. Jobs and
their pictures are kept for 7 days; a job that runs past 600 s is marked `failed`
with reason `timeout`.

Picture names are `p<index>_original.jpg`, `p<index>_outline.jpg`,
`p<index>_canon.jpg`, `p<index>_centering.jpg` and
`p<index>_region_<region>.jpg` (for example `p0_region_corner_tl.jpg`). Photos are
JPEG with a longest side of at most 1600 px; region close-ups at most 512 px.

## Troubleshooting

**`runtime bundle not found: unpack it into service/runtime/`** — step 2 did not
finish or unpacked into the wrong level. `service/runtime/manifest.json` must exist;
if the archive unpacked into `service/runtime/runtime/`, move its contents up one
level.

**`port is already allocated` / address already in use** — something else owns port
8000. Stop it, or change the host side of the mapping in `docker-compose.yml`
(`"8001:8000"`); the container always listens on 8000 internally.

**The first run is slow** — the image build downloads ~2 GB of CPU PyTorch and
several Python packages, and the first job loads the grader and, when registration
needs it, the SAM 2.1 checkpoint. Later runs reuse the Docker layer cache and the
`cardlab-data` volume.

**Apple silicon is slower than you expect** — everything runs on CPU, and ARM64
torch builds have fewer accelerated kernels than x86-64. A listing can take tens of
seconds; SAM segmentation is the slow part. That is expected, not a hang.

**`the /data volume is not writable`** — a previous volume was created by another
image. `docker compose down -v` deletes it, and the next start recreates it with the
right owner (this also deletes all jobs).

## Stopping and resetting

```bash
docker compose down        # stop; jobs in the volume survive
docker compose down -v     # stop and delete the volume (all jobs and pictures)
```

The owner's own data folder is never mounted, so nothing you do here can read or
change it.
