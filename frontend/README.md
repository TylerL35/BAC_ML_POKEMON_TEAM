# Cardlab frontend

The web page for the grading service: submit a card's photos or an eBay link, watch the grader work
step by step, then see the card, its centering, the nine close-ups, the PSA 8/9/10 odds and the
expected value.

It talks only to the grader's `/v1` API (`docs/api/v1.md` on the grader branch). It needs no models,
no API keys and no internet: fonts are bundled.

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

Any upload grades as the fixture for the chosen card (or the first photo fixture). Any eBay link
plays `example-ebay-lot.json`. Open a fixture directly with `?job=<its job.id>`, for example
<http://localhost:5180/?job=example-miraidon>. Pictures load from `fixtures/files/<name>` when you
put real ones there (that folder is git-ignored). Otherwise the mock draws a placeholder.

To add a result file from the grader, drop the JSON into `fixtures/`. It is picked up on the next
request, with no restart needed.

## Check it

```bash
npm test               # unit + component tests (Vitest)
npm run typecheck
npm run build          # production bundle in dist/
```

## What's where

| Path | What it does |
|---|---|
| `src/api/types.ts` | The v1 result document as TypeScript types. `price` and `attention` are optional: they are planned but not in schema v1 yet. |
| `src/api/client.ts` | Calls to `/v1`, with a readable message for every API error code |
| `src/api/useJob.ts` | Polls `GET /v1/jobs/{id}` once a second and stops at `done`/`failed` |
| `src/lib/read.ts` | Everything derived from a result: expected value, attention per region, reason codes in plain English. Every guess about the new `price`/attention fields lives here. |
| `src/components/CardStage.tsx` | The card in a slab: the live outline, centering lines and the attention heatmap, drawn in millimetres on a 63×88 mm card |
| `src/components/ValuePanel.tsx` | Expected value, P(8/9/10) with prices, and the model's accuracy |
| `mock/` | The dev-only mock API (`npm run dev:mock`) |
| `fixtures/` | Example result files for the mock and the tests |

## Notes for the merge

- **Price.** The page reads `result.price` with the fields from the pricing plan (`price_psa8/9/10`,
  `expected_value`, `currency`, `as_of`, and `reason` when there is no price). If the grader nests it
  somewhere else, change `readPrice()` in `src/lib/read.ts`. Without a price, the page still shows the
  grade odds and says pricing isn't connected.
- **Attention.** `attention()` in `src/lib/read.ts` accepts `grade.attention` as `{region: share}`
  (keys like `corner_tl`, `front.corner_tl` or `edge_top`), or `attention` on each
  `photos[].regions[]` entry. The heatmap and the "looked hardest at" line show only when one of
  these is present.
- **Honesty.** Every grade carries an "Experimental" tag and the model's held-out exact and balanced
  accuracy from `grade.model_accuracy`, as the team plan asks.
