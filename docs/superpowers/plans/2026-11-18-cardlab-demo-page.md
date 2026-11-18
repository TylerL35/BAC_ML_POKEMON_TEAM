# cardlab Demo Page Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One page served at `/` by the grading service. It submits a job, shows live progress, then shows the pictures, the centering and the experimental grade.

**Architecture:** A static `cardlab/service/demo/index.html` (no build step, no external assets) talks only to the v1 API on the same origin. `create_app` gains one `GET /` route returning that file.

**Tech Stack:** FastAPI `FileResponse`; plain HTML, CSS and ES2020 JavaScript (`fetch`, `FormData`).

**Spec:** `docs/superpowers/specs/2026-11-18-cardlab-demo-page-design.md`

## Global Constraints

- The page loads nothing from the internet: no CDN, no web fonts, no remote images.
- The page uses only these routes:
  - `/v1/health`, `/v1/cards`, `/v1/cards/{id}/reference`;
  - `POST /v1/jobs`, `GET /v1/jobs/{id}`, `/v1/jobs/{id}/files/{name}`.
- The grade is always shown with the "experimental" label and with `model_accuracy.exact` and `model_accuracy.balanced`.
- Do not change `ERROR_CODES`, the result schema, or any existing route.
- Leave the builder's Task 6 files alone (`service/*`, `docs/api/v1.md`, `tests/cardlab/test_service_packaging.py`).

## Review Focus

1. **A null field** (an unregistered photo, `card: null`, `grade.can_tell: false`): show the field's `reason`, never "null" or a crash.
2. **A 400 from `POST /v1/jobs`:** show its `error` and `detail` next to the form.
3. **A failed job:** stop polling, and show `job.reason` plus the step it stopped on.
4. **`?job=<id>` for an unknown ID (404):** show "job not found" and keep the form usable.
5. **eBay input when `health.ebay_input` is false:** disable the URL field, with a note saying why.

These are checked by hand against a stand-in server (Task 2). Their logic is in browser JavaScript, which pytest cannot run.

---

### Task 1: `GET /` serves the demo page

**Files:**
- Create: `cardlab/service/demo/index.html` (Task 2 replaces this placeholder)
- Modify: `cardlab/service/app.py` (inside `create_app`, before `return app`)
- Test: `tests/cardlab/test_service_demo.py`

**Interfaces:**
- Produces: `DEMO_PAGE: Path` (module constant in `app.py`, `Path(__file__).parent / "demo" / "index.html"`); route `GET /` → `FileResponse(DEMO_PAGE, media_type="text/html")`.

- [ ] **Step 1: Write the failing test** `test_root_serves_demo_page`. It builds the app as `test_service_app.py` does (`_runtime`-style helper with `write_fake_data_root` + `export_runtime(..., include_sam=False)` + `load_runtime`, `create_app(ctx, JobStore(tmp_path/"jobs"), start_worker=False)`), then:

```python
r = TestClient(app).get("/")
assert r.status_code == 200
assert r.headers["content-type"].startswith("text/html")
assert "/v1/jobs" in r.text
assert "http://" not in r.text and "https://" not in r.text.replace("https://www.ebay.com/itm/", "")
```

- [ ] **Step 2:** Run `pytest tests/cardlab/test_service_demo.py -q`. Expected: FAIL (404).
- [ ] **Step 3:** Add `DEMO_PAGE` and the route. The placeholder `index.html` contains a `fetch("/v1/jobs")` reference.
- [ ] **Step 4:** Run `pytest tests/cardlab/test_service_demo.py tests/cardlab/test_service_app.py -q`. Expected: PASS.

### Task 2: The page

**Files:**
- Modify: `cardlab/service/demo/index.html`
- Scratch (not in the repo): a stdlib stand-in server serving the page plus schema-v1-shaped canned responses.

**Interfaces:**
- Consumes: the v1 routes and the result schema `docs/api/result-v1.schema.json`. Picture file names come from `photos[i].images.*`, `photos[i].centering.overlay` and `photos[i].regions[j].image`.

The page has four parts, top to bottom:

1. **Header:** "cardlab grader — demo". `/v1/health` fills in the model version and an "experimental" badge.
2. **Submit:** two tabs.
   - **Photos:** a card search box filtering `/v1/cards` by name or number, a reference thumbnail, and a file input (multiple, image/*). Sends `FormData` with `card_id` and `photos`.
   - **eBay link:** a URL field. Sends JSON `{"ebay_url": …}`.
   - Below the tabs, an "Open job ID" field.
3. **Progress:**
   - The five steps as pills (done / current / waiting). Poll `GET /v1/jobs/{id}` every 1 s until `done` or `failed`.
   - Render the partial result on every poll.
   - Update the URL to `?job=<id>` with `history.replaceState`.
4. **Result:**
   - **Grade card:**
     - `score` with its `interval`;
     - the p8/p9/p10 bars;
     - the "experimental" label;
     - an accuracy line: "exact X% · balanced Y% on held-out cards";
     - when `can_tell` is false, its `reason` in place of the score.
   - **Card line:** name, number and reference image, plus any `warnings`.
   - **Listing centering:** the front and back `psa_ratio_lr` / `psa_ratio_tb` and their confidence.
   - **Per photo:**
     - the side and holder;
     - the outline, centering overlay and canon images, with the original as a fallback;
     - this photo's centering ratios;
     - a 3×3 region grid placed by position (`corner_tl edge_t corner_tr / edge_l surface_art edge_r / corner_bl edge_b corner_br`), each tile showing its image plus whitening, outline deviation and glare, or its `reason` if it isn't gradable.

- [ ] **Step 1:** Write the page.
- [ ] **Step 2:** Run the stand-in server and drive it with headless Chrome (Playwright). Screenshot three states and check each:
  - a mid-run poll at `step: centering`;
  - a done result;
  - a failed job.
- [ ] **Step 3:** Exercise Review Focus 1–5 against the stand-in, and fix anything that breaks.
- [ ] **Step 4:** Run `pytest tests/cardlab/test_service_demo.py -q` again. Expected: PASS.

### Task 3: Hand-off

- [ ] Write the four files into the owner's repo, uncommitted. They are:
  - `cardlab/service/demo/index.html`;
  - `cardlab/service/app.py`;
  - `tests/cardlab/test_service_demo.py`;
  - this spec and plan.
- [ ] Give the owner:
  - the run commands (`export-runtime`, `serve`, open `localhost:8000/`);
  - the pre-talk checklist (run 2–3 jobs and note their IDs);
  - the commit command, which lists explicit paths and never uses `-A`.
