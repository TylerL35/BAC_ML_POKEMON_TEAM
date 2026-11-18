# cardlab Local Grading Service Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Docker image teammates run locally that grades a card from uploaded photos or an eBay URL as a background job, writes every in-between value and picture as it goes, and serves them over a documented, versioned HTTP API.

**Architecture:** A new package `cardlab/service/` wraps the existing `score_listing.score_photos` path. `score_photos` gains a `card_id` override and an `on_step` callback, so the service can save partial results without re-implementing grading. A FastAPI app accepts jobs into an on-disk store. One worker loop runs each job in a child process, with a 10-minute timeout, and writes `result.json` (schema v1) plus JPEG pictures after each step. Everything the service needs that isn't code ships as one "runtime bundle", exported from the owner's data and copied into the container's own volume at start-up.

**Tech Stack:** Python 3.12, FastAPI, uvicorn, python-multipart, OpenCV, existing `cardlab` code, CPU-only PyTorch and the `sam2` package (for the SAM fallback), Docker / docker compose, jsonschema (tests only), pytest.

**Spec:** `docs/superpowers/specs/2026-11-18-cardlab-local-service-design.md` (approved 2026-11-18). Read it first.

## Global Constraints

- Stage 2 global constraints hold. Never `git add -A`. Do not edit slice 1 test files. New behaviour goes in new test files. Never loosen or skip a test. Never read, print, copy or edit `.env`. Never log or return eBay key values.
- The service never reads or writes the owner's `data/cardlab/`. In the container, `data_root` is the service's own volume (`/data`).
- `cardlab score`'s JSON output stays exactly as it is today. Only the new `score_photos` keyword arguments are added, and both default to today's behaviour.
- The service runs with `centering_fallback = False`. DINOv3/SigLIP and `transformers` models are never loaded by the service.
- Every grade in a result carries `"experimental": true` and the model's held-out balanced and exact accuracy.
- `schema_version` is `"1"`. Any change to the result's shape means a new version.
- Pictures are JPEG, longest side ≤ 1600 px (photo-sized pictures) and ≤ 512 px (region close-ups).
- Jobs are kept 7 days. A job running over 600 s is `failed` with reason `timeout`.
- CPU-only Docker images for `linux/arm64` and `linux/amd64`.

## Review Focus

1. **A corrupt or non-image upload.** Expected: `400 {"error": "bad_image"}` at submit time, never a stuck job. Test in Task 5.
2. **The service restarts while a job is running.** Expected: that job becomes `failed` with reason `interrupted`, never stuck `running`. Test in Task 3.
3. **An eBay listing for a card outside the 93, or a lot.** Expected: the job is `done`, `card.in_scope` is false, the grade says can't tell with the existing reason, and nothing crashes. Test in Task 5.
4. **Several jobs submitted at once.** Expected: they run one at a time, oldest first, and a queued job's GET returns `status: "queued"` with empty sections that still validate. Tests in Tasks 3 and 4.
5. **No eBay keys in `.env`.** Expected: `/v1/health` shows `ebay_input: false`, an `ebay_url` submit returns `400 ebay_keys_missing`, and no key value appears in any response or log line. Test in Task 5.

---

## File Structure

| File | Responsibility |
|---|---|
| `cardlab/score_listing.py` (changed) | `score_photos(..., card_id=None, on_step=None)` |
| `cardlab/service/__init__.py` | empty |
| `cardlab/service/runtime.py` | export the runtime bundle; load it into a `RuntimeContext` |
| `cardlab/service/jobs.py` | on-disk job store: create, read, write, queue order, recovery, cleanup |
| `cardlab/service/pictures.py` | JPEG pictures for one photo |
| `cardlab/service/result.py` | builds schema-v1 result dicts from pipeline objects |
| `cardlab/service/runner.py` | runs one job: score with `on_step`, write pictures and result after each step |
| `cardlab/service/app.py` | FastAPI app factory and worker loop |
| `cardlab/cli.py` (changed) | `export-runtime`, `serve` commands |
| `pyproject.toml` (changed) | extra `service`; `jsonschema` in `dev` |
| `docs/api/v1.md`, `docs/api/result-v1.schema.json`, `docs/api/examples/` | teammate docs and fixtures |
| `service/Dockerfile`, `service/docker-compose.yml`, `service/entrypoint.sh`, `service/.env.example`, `service/README.md` | packaging |
| `tests/cardlab/service_fakes.py` | tiny synthetic runtime: grader bundle, 2 cards, references, fake segmenter |
| `tests/cardlab/test_service_*.py` | one file per task |

---

### Task 1: `score_photos` hooks

**Files:**
- Modify: `cardlab/score_listing.py`
- Test: `tests/cardlab/test_score_photos_hooks.py`

**Interfaces:**
- Produces: `score_photos(images, title, bundle, settings, cards, segmenter=None, encoder=None, strict_set=False, card_id: str | None = None, on_step: Callable[[str, dict], None] | None = None) -> dict`.
  - When `card_id` is given and appears in `cards["card_id"]`, it replaces `resolve_card(title, cards)`. An unknown `card_id` raises `ValueError(f"unknown card_id: {card_id}")`.
  - `on_step` is called in this order:
    - `("card", {"card_id": str | None, "in_scope": bool, "title_other_set": bool, "warning": str | None})`, right after card resolution;
    - `("registered", {"results": list[PhotoResult], "card_id": str | None})`, after the final `_tile_rows` (that is, after any identity-mismatch redo);
    - `("regions", {"tiles": pd.DataFrame})`, after `score_tiles`.
  - The return value is unchanged.

- [ ] **Step 1: Write the failing tests**

```python
def test_card_id_overrides_title(...):          # title says nothing; card_id="sv01-001" -> result["card_id"] == "sv01-001"
def test_unknown_card_id_raises(...):           # pytest.raises(ValueError, match="unknown card_id")
def test_on_step_order_and_payloads(...):       # names == ["card", "registered", "regions"];
                                                # len(payload["results"]) == number of images;
                                                # "anomaly_border" in payload["tiles"].columns
def test_defaults_unchanged(...):               # score_photos(...) with no new kwargs == today's output for the same input
```

Use the synthetic card, reference and grader helpers from `tests/cardlab/service_fakes.py`. That file is created in this task; Task 2 extends it. It holds: one synthetic card `sv01-001` (`render_miscut`), its reference written as `pristine/sv01/001.webp`, a `cards` frame, a tiny `GraderBundle` trained the way `tests/cardlab/test_grader.py` does it (copy the helper, don't import the test module), `REFS_SYN` from `centering_fakes`, and the existing `FakeSegmenter`.

- [ ] **Step 2: Run it and check it fails.** Run `pytest tests/cardlab/test_score_photos_hooks.py -v`. Expected: FAIL (unexpected keyword `card_id`).
- [ ] **Step 3: Implement the two keyword arguments in `score_photos`.** The `card` step fires even on the "no photos" early return.
- [ ] **Step 4: Run it and check it passes,** together with `tests/cardlab/test_score_listing*.py`, `test_score_rev3d.py` and the full suite. Expected: PASS.
- [ ] **Step 5: Commit**

```bash
git add cardlab/score_listing.py tests/cardlab/service_fakes.py tests/cardlab/test_score_photos_hooks.py
git commit -m "feat(service): score_photos card_id override and on_step hook"
```

---

### Task 2: Runtime bundle

**Files:**
- Create: `cardlab/service/__init__.py`, `cardlab/service/runtime.py`
- Modify: `cardlab/cli.py` (`export-runtime`), `pyproject.toml` (extra `service = ["fastapi>=0.110", "uvicorn>=0.29", "python-multipart>=0.0.9"]`; add `jsonschema>=4` to `dev`)
- Test: `tests/cardlab/test_service_runtime.py`

**Interfaces:**
- Produces:
  - `export_runtime(settings: Settings, out_dir: Path, grader_dir: Path | None = None, include_sam: bool = True) -> Path`. It writes into `out_dir/` a tree that mirrors a `data_root`:
    - `cardlab/models/<grader dir name>/` (copied);
    - `cardlab/pristine/<set>/*.webp` for the in-scope cards;
    - `cardlab/pristine/centering_refs.json` and `back_reference.png`;
    - `silver/cards.jsonl`, filtered to the in-scope cards;
    - `hf/`, a Hugging Face cache with `facebook/sam2.1-hiera-small`, only when `include_sam`;
    - `manifest.json`.

    It returns `out_dir`. The default `grader_dir` is the newest `models/grader-*` (the same rule as `cli._load_newest_bundle`). It refuses, with `RuntimeError`, when `centering_refs.json` is missing.
  - The manifest contains: `bundle_id` (`f"{grader dir name}+{YYYYMMDD}"`), `created`, `schema_version`, `grader`, `card_count`, `sam: bool`, and `files: [{path, bytes, sha256}]`.
  - `@dataclass RuntimeContext` with fields `settings`, `bundle: GraderBundle`, `cards: pd.DataFrame`, `manifest: dict`, and `ebay_enabled: bool`.
  - `load_runtime(data_root: Path) -> RuntimeContext`:
    - builds `Settings(data_root=data_root, centering_fallback=False)`; the eBay keys come from the environment through `Settings` as usual;
    - loads the grader named in the manifest with `GraderBundle.load`;
    - reads cards with `read_cards`;
    - sets `ebay_enabled = bool(settings.ebay_client_id and settings.ebay_client_secret)`.
  - CLI: `cardlab export-runtime --out DIR [--grader PATH] [--no-sam] [--tar]`. `--tar` also writes `DIR.tar.gz`. The command prints the bundle id and total size.

- [ ] **Step 1: Write the failing tests**

```python
def test_export_then_load_roundtrip(tmp_path):      # export from a synthetic data root (no SAM);
                                                    # load_runtime(out) -> ctx.bundle.version set,
                                                    # ctx.settings.centering_fallback is False, len(ctx.cards) == 1
def test_manifest_lists_every_file_with_sha256(tmp_path):  # every manifest path exists; sha256 matches hashlib
def test_export_refuses_without_centering_refs(tmp_path):  # pytest.raises(RuntimeError, match="centering-refs")
def test_ebay_enabled_follows_env(tmp_path, monkeypatch):  # delenv keys -> False; setenv dummy keys -> True;
                                                           # the dummy values never appear in repr(ctx)
```

- [ ] **Step 2: Run it and check it fails.** Run `pytest tests/cardlab/test_service_runtime.py -v`. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `runtime.py`, the CLI command and the `pyproject` extras.** Give `RuntimeContext` a `__repr__` that omits `settings`.
- [ ] **Step 4: Run it and check it passes,** plus the full suite.
- [ ] **Step 5: Commit**

```bash
git add cardlab/service/__init__.py cardlab/service/runtime.py cardlab/cli.py pyproject.toml tests/cardlab/test_service_runtime.py tests/cardlab/service_fakes.py
git commit -m "feat(service): runtime bundle export and load"
```

---

### Task 3: Job store

**Files:**
- Create: `cardlab/service/jobs.py`
- Test: `tests/cardlab/test_service_jobs.py`

**Interfaces:**
- Produces: `class JobStore(root: Path)`. Each job lives at `root/<job_id>/` with `input/`, `files/` and `result.json`. Job ids come from `uuid4().hex`. Methods:
  - `create(kind: Literal["photos", "ebay"], card_id: str | None, ebay_url: str | None, photos: list[tuple[str, bytes]]) -> str`. It writes the photos to `input/` and writes an initial result with status `queued` through a single `_initial_result` function. Until Task 4 exists, that function writes `{"schema_version": "1", "job": {...}}`; Task 4 replaces its body with `result.empty_result`.
  - `read(job_id) -> dict`, which raises `KeyError` when the job doesn't exist.
  - `write(job_id, result: dict) -> None`, which is atomic (write a temp file, then `os.replace`).
  - `next_queued() -> str | None`: the oldest `queued` job by `job.created`.
  - `set_status(job_id, status, step=None, reason=None) -> None`.
  - `recover_interrupted() -> int`: every `running` job becomes `failed` with reason `interrupted`; returns the count.
  - `cleanup(max_age_days: int = 7, now: datetime | None = None) -> int`: deletes job folders older than that and returns the count.
  - `input_paths(job_id) -> list[Path]`, `files_dir(job_id) -> Path`.
- The `job` block of a result has: `id`, `status` (`queued` | `running` | `done` | `failed`), `step` (`None` | `fetched` | `registered` | `centering` | `regions` | `graded`), `reason`, `created`, `updated`, `timings_s: dict[str, float]`, and `input: {kind, card_id, ebay_url, n_photos}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_create_read_roundtrip(tmp_path):            # status "queued", n_photos == 2, input files written
def test_next_queued_is_oldest_first(tmp_path):      # three jobs created in order; next_queued() returns the first;
                                                     # after set_status(first, "running") it returns the second
def test_recover_interrupted(tmp_path):              # a "running" job -> "failed", reason "interrupted"; returns 1
def test_cleanup_removes_only_old_jobs(tmp_path):    # created 8 days ago removed, 6 days ago kept
def test_write_is_atomic(tmp_path, monkeypatch):     # os.replace raising leaves the previous result.json readable
def test_unknown_job_raises_keyerror(tmp_path)
```

- [ ] **Step 2: Run it and check it fails.**
- [ ] **Step 3: Implement `jobs.py`.**
- [ ] **Step 4: Run it and check it passes,** plus the full suite.
- [ ] **Step 5: Commit**

```bash
git add cardlab/service/jobs.py tests/cardlab/test_service_jobs.py
git commit -m "feat(service): on-disk job store"
```

---

### Task 4: Pictures, result schema v1, runner

**Files:**
- Create: `cardlab/service/pictures.py`, `cardlab/service/result.py`, `cardlab/service/runner.py`, `docs/api/result-v1.schema.json`
- Modify: `cardlab/service/jobs.py` (`_initial_result` uses `empty_result`)
- Test: `tests/cardlab/test_service_runner.py`

**Interfaces:**
- Consumes: `score_photos` hooks (Task 1); `RuntimeContext` (Task 2); `JobStore` (Task 3); `CenteringResult`, `canon_warp`, `draw_centering_overlay`, `psa_ratio` (`cardlab.centering`); `cut_regions`, `REGION_NAMES` (`cardlab.regions`); `photo_columns` (`cardlab.pipeline`).
- Produces:
  - `pictures.write_photo_pictures(files_dir: Path, index: int, img: np.ndarray, result: PhotoResult, settings: Settings) -> dict`. It returns `{"original": name, "outline": name | None, "canon": name | None, "centering": name | None, "regions": {region_name: name}}` and writes the files `p{index}_original.jpg`, `p{index}_outline.jpg` (the `reg.quad` drawn on the photo), `p{index}_canon.jpg` (`canon_warp`), `p{index}_centering.jpg` (`draw_centering_overlay`, only when `result.ctr` is measured), and `p{index}_region_{name}.jpg` (from `cut_regions`). It downscales to the Global Constraints sizes.
  - `result.empty_result(job: dict) -> dict`: every top-level key present; `card`, `centering` and `grade` are `None`; `photos` and `warnings` are `[]`.
  - `result.card_block(card_id, cards, in_scope, title_other_set, warning, resolved_by: Literal["card_id", "title", "none"]) -> dict | None`.
  - `result.photo_block(index, columns: dict, ctr: CenteringResult | None, tiles: pd.DataFrame | None, pictures: dict) -> dict`, following the field list of spec §5.3. Every value is either present or `None` with a matching `*_reason` / `reason`. `psa_ratio_lr` and `psa_ratio_tb` use `psa_ratio`. `regions[]` follows `REGION_NAMES` order and takes the measurements from that photo's tile rows when `tiles` is given.
  - `result.listing_centering_block(tiles: pd.DataFrame) -> dict` uses `centering_listing.listing_centering`. It returns `{"front": {lr, tb, psa_ratio_lr, psa_ratio_tb, confidence, photo} | None, "back": {...} | None}`.
  - `result.grade_block(score_out: dict, bundle: GraderBundle) -> dict` returns:
    - `score`, `interval`, `p8`, `p9`, `p10`, `can_tell` and `reason`, copied from the `score_photos` output;
    - `experimental: true`;
    - `model: bundle.version`;
    - `model_accuracy: {"balanced": …, "exact": …}`, from `bundle.metrics["variants"][bundle.variant]`.
  - `runner.run_job(job_id: str, store: JobStore, ctx: RuntimeContext, segmenter=None, client=None) -> None`:
    - sets `running`;
    - step `fetched`: reads the input photos (or, for `ebay`, calls `client.get_item` then `image_urls` then downloads into the job's `input/` folder, never through `fetch_urls`);
    - calls `score_photos(..., card_id=..., on_step=...)`, where each `on_step` writes pictures and blocks, updates `step` and `timings_s`, and calls `store.write`. The `registered` hook writes `registered` and then `centering`;
    - on return, writes `grade` and `centering`, step `graded`, status `done`;
    - any exception becomes `failed` with reason `error: <ExceptionType>`. The message is never written, because it could carry a URL with credentials.
  - `docs/api/result-v1.schema.json`: JSON Schema draft 2020-12 for the full result, with `additionalProperties: false` on every object. The tests validate against it.

- [ ] **Step 1: Write the failing tests**

```python
def test_photo_job_runs_to_done_and_validates(tmp_path):
    # runtime from service_fakes; 2 photos (front miscut + back); card_id "sv01-001"; FakeSegmenter
    # -> job status "done", step "graded"; result validates against result-v1.schema.json;
    #    every listed picture file exists; photos[0]["centering"]["lr"] within 0.01 of the synthetic truth;
    #    len(photos[0]["regions"]) == len(REGION_NAMES); grade["experimental"] is True
def test_steps_written_in_order(tmp_path, monkeypatch):
    # wrap store.write to record job.step each time -> ["fetched","registered","centering","regions","graded"]
    # and each recorded intermediate result validates against the schema
def test_grade_equals_cardlab_score(tmp_path):
    # grade score/p8/p9/p10/can_tell == score_photos(...) output for the same images and card_id
def test_unregistered_photo_has_reasons(tmp_path):
    # a blank image -> photos[i]["registered"] False with a non-null "reason";
    # its centering and regions carry reasons, never bare nulls
def test_queued_result_validates(tmp_path):        # Review Focus 4: empty_result validates
def test_exception_marks_failed_without_message(tmp_path, monkeypatch):
    # score_photos raising RuntimeError("secret-url") -> status "failed", reason "error: RuntimeError";
    # "secret-url" not in json.dumps(result)
```

- [ ] **Step 2: Run it and check it fails.**
- [ ] **Step 3: Implement the four files and switch `_initial_result` over to `empty_result`.**
- [ ] **Step 4: Run it and check it passes,** plus the full suite.
- [ ] **Step 5: Commit**

```bash
git add cardlab/service/pictures.py cardlab/service/result.py cardlab/service/runner.py cardlab/service/jobs.py docs/api/result-v1.schema.json tests/cardlab/test_service_runner.py
git commit -m "feat(service): result schema v1, pictures and job runner"
```

---

### Task 5: HTTP API and worker

**Files:**
- Create: `cardlab/service/app.py`
- Modify: `cardlab/cli.py` (`serve`)
- Test: `tests/cardlab/test_service_app.py`

**Interfaces:**
- Consumes: Tasks 2–4.
- Produces:
  - `create_app(ctx: RuntimeContext, store: JobStore, start_worker: bool = True, job_timeout_s: int = 600) -> FastAPI`.
  - On startup it calls `store.recover_interrupted()` and `store.cleanup()`. When `start_worker` is set, it starts a daemon thread that loops:
    - take `store.next_queued()`;
    - run `runner.run_job` in a `multiprocessing` `spawn` child;
    - `join(job_timeout_s)`; if the child is still alive, terminate it and mark the job `failed` / `timeout`;
    - sleep 0.5 s when nothing is queued;
    - run `cleanup` once an hour.
  - Routes, per spec §5.2:
    - `GET /v1/health` returns `{"service": "cardlab", "schema_version": "1", "bundle_id": …, "model": …, "ebay_input": bool}`.
    - `GET /v1/cards` returns a list of `{card_id, number, name, rarity, reference_url}`. `reference_url` is `/v1/cards/{card_id}/reference` and serves the webp.
    - `POST /v1/jobs` takes either multipart (`photos` files plus a `card_id` form field) or JSON `{"ebay_url": str}`. It returns `202 {"job_id": …, "status_url": "/v1/jobs/{id}"}`.
    - `GET /v1/jobs/{id}` returns the result, or `404 {"error": "not_found"}`.
    - `GET /v1/jobs/{id}/files/{name}` returns `image/jpeg` or a 404. `name` must match `^p\d+_[a-z_]+\.jpg$`; anything else is a 404, which also blocks path traversal.
  - Errors are `400 {"error": code, "detail": text}` with these codes:
    - `no_photos`;
    - `too_many_photos` (more than 12);
    - `photo_too_large` (more than 20 MB);
    - `bad_image` (fails `cv2.imdecode`);
    - `unknown_card`;
    - `missing_card_id`;
    - `bad_url` (not an `ebay.com/itm/<digits>` URL);
    - `ebay_keys_missing`.
  - CLI: `cardlab serve --data-root PATH --jobs PATH --host 0.0.0.0 --port 8000`.

- [ ] **Step 1: Write the failing tests** (FastAPI `TestClient`, `start_worker=False`; jobs are run by calling `runner.run_job` directly)

```python
def test_health_and_cards(...):                 # ebay_input False without keys; cards has "sv01-001" and its reference_url returns 200 image/webp
def test_submit_photos_then_poll(...):          # 202 -> GET shows "queued"; run_job; GET shows "done" and validates
def test_bad_image_rejected_at_submit(...):     # Review Focus 1: b"not an image" -> 400 bad_image; no job folder created
def test_photo_limits(...):                     # 13 photos -> too_many_photos; no card_id -> missing_card_id; "sv01-999" -> unknown_card
def test_ebay_without_keys(...):                # Review Focus 5: 400 ebay_keys_missing; caplog has no key text
def test_ebay_url_validation(...):              # with dummy keys: "https://example.com/x" -> 400 bad_url
def test_ebay_out_of_scope_listing_done(...):   # Review Focus 3: fake client (get_item returns an other-set lot title + 1 photo)
                                                # -> job done, card.in_scope False, grade.can_tell False with a reason
def test_file_route_rejects_traversal(...):     # "../result.json" and "p0_x.png" -> 404
def test_worker_timeout_marks_failed(...):      # start_worker=True, job_timeout_s=1, run_job monkeypatched to sleep 5
                                                # -> within 10 s status "failed", reason "timeout"
def test_restart_recovers_running(...):         # Review Focus 2: a store with a "running" job; create_app -> that job is "failed"/"interrupted"
```

- [ ] **Step 2: Run it and check it fails.**
- [ ] **Step 3: Implement `app.py` and `serve`.** The `ebay` client is `cli._ebay_client(ctx.settings)`, created only when `ctx.ebay_enabled`.
- [ ] **Step 4: Run it and check it passes,** plus the full suite.
- [ ] **Step 5: Commit**

```bash
git add cardlab/service/app.py cardlab/cli.py tests/cardlab/test_service_app.py
git commit -m "feat(service): HTTP API and job worker"
```

---

### Task 6: Docker packaging and teammate docs

**Files:**
- Create: `service/Dockerfile`, `service/docker-compose.yml`, `service/entrypoint.sh`, `service/.env.example`, `service/README.md`, `docs/api/v1.md`
- Test: `tests/cardlab/test_service_packaging.py`

**Interfaces:**
- **`Dockerfile`:**
  - base image `python:3.12-slim`;
  - installs CPU PyTorch from `https://download.pytorch.org/whl/cpu`, then `pip install ".[service]"`, then `sam2`, matched to the version in the owner's `.venv`;
  - sets `ENV HF_HUB_OFFLINE=1 HF_HOME=/data/hf CARDLAB_DATA_ROOT=/data`;
  - creates a non-root user;
  - `EXPOSE 8000`; `ENTRYPOINT ["/app/service/entrypoint.sh"]`.
- **`entrypoint.sh`:** if `/runtime/manifest.json` differs from `/data/manifest.json`, copy `/runtime/.` into `/data/`. Then exec `cardlab serve --data-root /data --jobs /data/jobs --host 0.0.0.0 --port 8000`. If `/runtime/manifest.json` is missing, print "runtime bundle not found: unpack it into service/runtime/" and exit 2.
- **`docker-compose.yml`:**
  - service `cardlab`, build context `..` with dockerfile `service/Dockerfile`;
  - `ports: ["8000:8000"]`;
  - volumes `./runtime:/runtime:ro` and named volume `cardlab-data:/data`;
  - `env_file: [{path: .env, required: false}]`;
  - `restart: unless-stopped`.
- **`.env.example`:** only `EBAY_CLIENT_ID=` and `EBAY_CLIENT_SECRET=`, with a comment saying to use your own keys and that it's optional.
- **`service/README.md`:**
  - prerequisites (Docker Desktop, about 4 GB free);
  - five steps: clone, download and unpack the runtime bundle into `service/runtime/`, optionally `cp .env.example .env`, `docker compose up --build`, open `http://localhost:8000/docs`;
  - a curl example for each input;
  - troubleshooting (bundle missing, port in use, slow first run, Apple-silicon CPU speed);
  - a line saying grades are experimental, with the current accuracy.
- **`docs/api/v1.md`:**
  - every endpoint and error code;
  - every result field, with its type and its `null` reasons;
  - every `reason` value the code can produce (list them from `register`, `measure_centering` and `region_gradable`);
  - polling advice: every 1 s, stop at `done` or `failed`;
  - how `step` advances;
  - the versioning rule.

- [ ] **Step 1: Write the failing tests**

```python
def test_compose_mounts_runtime_read_only_and_never_data_cardlab():   # parse YAML: "./runtime:/runtime:ro" present;
                                                                      # no volume source contains "data/cardlab"
def test_env_example_has_no_values():          # every non-comment line ends with "="
def test_dockerfile_uses_cpu_torch_and_offline_hf():  # "download.pytorch.org/whl/cpu" and "HF_HUB_OFFLINE=1" in the file
def test_api_doc_lists_every_error_code():     # every code in app.ERROR_CODES appears in docs/api/v1.md
def test_api_doc_lists_every_schema_field():   # every property name in result-v1.schema.json appears in docs/api/v1.md
```

Expose `ERROR_CODES` in `app.py` for the error-code test.

- [ ] **Step 2: Run it and check it fails.**
- [ ] **Step 3: Write the files.**
- [ ] **Step 4: Run it and check it passes,** plus the full suite.
- [ ] **Step 5: Commit**

```bash
git add service/Dockerfile service/docker-compose.yml service/entrypoint.sh service/.env.example service/README.md docs/api/v1.md cardlab/service/app.py tests/cardlab/test_service_packaging.py
git commit -m "feat(service): Docker packaging and teammate docs"
```

---

### Task 7: Live check on the owner's Mac, examples, results

Write `docs/superpowers/plans/2026-11-18-cardlab-local-service-results.md` as you go.

- [ ] **Step 1: Export the runtime.** Run `cardlab export-runtime --out service/runtime --tar`. Record the bundle id, the size, and whether SAM is included. `service/runtime/` and the tarball must be git-ignored: add both to `.gitignore` and commit that.
- [ ] **Step 2: Build and start.** Run `cd service && docker compose up --build -d`, then `curl localhost:8000/v1/health`. Record the image size (`docker image ls`) and the start-up time. Then check that the image also builds for `linux/amd64` (`docker buildx build --platform linux/amd64 -f service/Dockerfile ..`) and record the result.
- [ ] **Step 3: Run real jobs.** Submit three real sv01 eBay listings (one raw card, one slab with a back photo, one listing the grader can't tell about), and one photo upload of a card's photos already on disk with its `card_id`. Poll each to `done`. Record per-step timings and total time per job, and check every result validates against the schema.
- [ ] **Step 4: Save examples.** Copy those four results and their pictures to `docs/api/examples/<name>/` (`result.json` plus the JPEGs). Re-run `test_service_packaging.py`, plus a new test `test_examples_validate` (in that file) asserting each example validates.
- [ ] **Step 5: Clean-checkout test.** In a fresh clone (`git clone . /tmp/cardlab-clean`), follow only `service/README.md`, using the tarball from Step 1. Record every place the README was unclear and fix it.
- [ ] **Step 6: Final checks and commit.** Run `pytest tests -q`, write the results file summary (what works, timings, image size, known limits: grades are experimental and at chance; centering coverage is 28% on fronts), then commit the results file, the examples and the test.

---

## Execution notes for the controller

- **Model tiers:** use the strongest model for Tasks 1, 4 and 5 (they change grading code, write the schema and handle concurrency). Tasks 2, 3 and 6 can use the standard tier. Task 7 is the controller's own job, on the owner's Mac.
- **Order:** Tasks 1–6 are sequential, with one implementer at a time. Give every implementer a timeout (45 min) and check `ps` before each dispatch.
- **Before Task 1:** confirm the centering branch's work is committed on `cardlab-stage-2` (it is, as of 08:30 ET) and build on top of it.
