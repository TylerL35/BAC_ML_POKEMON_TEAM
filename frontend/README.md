# Cardlab frontend

The web page for the grading service: submit a card's photos or an eBay link, watch the grader work
step by step, then see the card, its centering, the nine close-ups, the PSA 8/9/10 odds and the
expected value.

It talks only to the grader's `/v1` API and reads result **schema 1.1**. It is built and tested against
the grader's own example results, copied unchanged into `fixtures/grader/` (`CONTRACT.md`, the JSON
schema and four examples). It needs no models, no API keys and no internet: fonts are bundled.

## Run it

Needs Node 20 or newer.

```bash
cd frontend
npm install
```

**Against the real grading service.** Start it first (`service/README.md`, `docker compose up`), then:

```bash
npm run dev            # http://localhost:5180
```

The dev server forwards `/v1/*` to `http://localhost:8000`, so the browser sees one origin and the
service needs no CORS settings. If the service runs somewhere else, copy `.env.example` to `.env`
and set `CARDLAB_API_URL`.

**Without the service (mock).** Replays the result files in `fixtures/` one step at a time, just like
a real job fills in:

```bash
npm run dev:mock       # http://localhost:5180
```

An upload of Sprigatito (`sv01-001`) plays the grader's `done-slab-price` example; Miraidon ex
(`sv01-253`) plays ours. Any eBay link plays `example-ebay-lot.json`. Open any result file as-is with
`?job=<file name>`:

| URL | Shows |
|---|---|
| <http://localhost:5180/?job=done-slab-price> | graded PSA 10, attention, a filled price |
| <http://localhost:5180/?job=done-pricing-error> | graded, but the pricing call failed (`{"error": "ValueError"}`) |
| <http://localhost:5180/?job=done-cant-tell> | no gradable photo: `can_tell: false`, no price |
| <http://localhost:5180/?job=running> | a job mid-flight at the close-ups step |
| <http://localhost:5180/?job=example-ebay-lot> | an eBay lot listing the grader refuses |

Pictures load from `fixtures/files/<name>` when you put real ones there (that folder is git-ignored).
Otherwise the mock draws a placeholder. A new result JSON dropped into `fixtures/` (or a newer copy
of the grader's examples in `fixtures/grader/examples/`) is picked up on the next request.

## Check it

```bash
npm test               # unit + component tests (Vitest), incl. every fixture against the grader's schema
npm run typecheck
npm run build          # production bundle in dist/
```

## What's where

| Path | What it does |
|---|---|
| `src/api/types.ts` | The result document (schema 1.1) as TypeScript types |
| `src/api/client.ts` | Calls to `/v1`, with a readable message for every API error code |
| `src/api/useJob.ts` | Polls `GET /v1/jobs/{id}` once a second and stops at `done`/`failed` |
| `src/lib/read.ts` | Everything derived from a result: the grade, the four price states, attention per photo and region, reason codes in plain English |
| `src/components/CardStage.tsx` | The card in a slab: the live outline, centering lines and the attention heatmap, drawn in millimetres on a 63×88 mm card |
| `src/components/ValuePanel.tsx` | Expected value, P(8/9/10) with prices, and the model's accuracy |
| `mock/` | The dev-only mock API (`npm run dev:mock`) |
| `fixtures/grader/` | The grader's contract, schema and example results, unchanged. Replace them when the grader updates them. |
| `fixtures/` | Our extra results (Miraidon ex, an eBay lot) and the card list, all valid against the schema |

## How the page reads a result

Following `fixtures/grader/CONTRACT.md`:

- **Grade.** `grade.grade` (8, 9 or 10) is the model's grade; that row is highlighted in the odds
  table. GraderNet results have no `score`. For an old-grader job (`model_kind: "gbm"`) the page
  rounds `score` instead. When `can_tell` is false the page explains why and shows no grade or price.
- **Price.** `price` arrives in one of four states, and each has its own message:
  - a price object with `expected_value`: shown as the expected value, with each grade's price;
  - a price object with null values: "no price for this card", plus the pricing `reason` if there is one. Null is shown as unknown, never as $0;
  - `{"error": "<Type>"}`: "the pricing step failed", and the grade odds stay up;
  - `null`: pricing isn't connected.

  The page never recomputes `expected_value` itself.
- **Attention.** `grade.attention` entries for the photo on stage are drawn as a heatmap on the card
  and as a bar on each close-up. The caption names the heaviest region on any photo (for example,
  "front top-left corner, 18%"). When the result has `grade.attention_image`, "Grader's overlay" swaps
  that picture in.
- **Honesty.** Every grade sits next to the "Experimental" note with the model's held-out exact and
  balanced accuracy from `grade.model_accuracy`. A result with `"example": true` says its numbers are
  made up.
