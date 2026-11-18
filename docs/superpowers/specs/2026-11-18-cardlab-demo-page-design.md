# cardlab demo page — design (short)

Approved by the owner 2026-11-18 17:09 ET. Presentation is the same night (~9 h out).

## Intent

A simple frontend that shows where the grader is today, for a live
presentation. Someone gives the service a card (photos or an eBay link), watches
it work step by step, and sees the pictures and the grade. It only has to look
right for one demo, not survive heavy use.

## Goals

- Submit a job: pick an in-scope card (search by name or number) and upload photos, or paste an eBay link.
- Watch progress live: `fetched → registered → centering → regions → graded`, polling `GET /v1/jobs/{id}` every second; on `failed`, show the reason and the step it stopped on.
- Show the result:
  - the reference card;
  - each photo's outline and centering pictures, with the left/right and top/bottom ratios;
  - the 9 region close-ups and their values;
  - the listing-level front and back centering;
  - the grade.
- Show the grade honestly: labelled "experimental", with `model_accuracy` (exact and balanced) next to it.
- Reopen a finished job by its ID (an input box, or `?job=<id>`), so jobs run before the talk are a backup.

## Non-goals and anti-goals

- No accounts, no job history list, no styling framework, no build step.
- The page must not load anything from the internet; venue Wi-Fi must not matter.
- The page must not make the grade look more certain than it is.

## Approaches considered

- **A. One page served by the service at `/` (chosen).** One static HTML file
  plus a `GET /` route, so the page and the API share an origin and no CORS
  change is needed. It works the same under `cardlab serve` or Docker.
- B. A gallery of jobs run beforehand. Nothing can break live, but there is no
  live moment. A covers this with its reopen-by-ID backup.
- C. A Gradio or Streamlit app calling the grader directly. Dropped: it needs a
  new dependency and bypasses the API that was built.

## Design

- **The page:** `cardlab/service/demo/index.html`, one file of plain HTML, CSS and
  JavaScript that uses only the v1 API.
- **The route in `cardlab/service/app.py`:** `GET /` returns that file as
  `text/html`.
- **Test:** `tests/cardlab/test_service_demo.py` checks that `GET /` returns 200,
  HTML, and a page that calls `/v1/jobs`.
- **Running it, without Docker:**
  - `cardlab export-runtime --out <dir> --no-sam` (or with SAM);
  - then `cardlab serve --data-root <dir>/<bundle> --jobs <jobs dir>`;
  - then open `http://localhost:8000/`.

  The same page works under Docker once Task 6 lands.

## Calls left to the builder (Claude)

Layout and colours, how the region values are shown, and the polling backoff.
Claude writes these files directly. They stay uncommitted for the owner to
review, separate from the builder's Task 6 files.
