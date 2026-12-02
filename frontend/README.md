# Cardlab frontend

The web page for the grading service: submit a card's photos or an eBay link, watch the grader work
step by step, then see the card, its centering, the nine close-ups, the PSA 8/9/10 odds and the
expected value.

It talks only to the grader's `/v1` API and reads result **schema 1.1**. It is built and tested against
the grader's own example results, copied unchanged into `fixtures/grader/` (`CONTRACT.md`, the JSON
schema and four examples). It needs no models and no API keys, and fonts are bundled.

**Cards.** The picker offers 72 cards: Scarlet & Violet base (sv01), Double Rare and higher
(`src/lib/roster.ts`). The grader's own list is wider (93, with the plain Rares), so the page shows the
cards in both. Each card's picture is the grader's reference image
(`/v1/cards/{id}/reference`). If the grader has none, the page loads the public picture from TCGdex,
then pokemontcg.io, with no key needed. Those fallbacks need internet.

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

Pick any of the 72 cards and upload any photo. The mock plays the grader's `done-slab-price` example,
relabelled as the card you picked (Miraidon ex `sv01-253` plays our own example). Every picture the
grader would produce is drawn from that card's real picture: the photo, the outline, the flattened
card, centering, the attention overlay and the nine close-ups. The close-ups are cut with the
grader's own geometry. Backs are a plain stand-in. Any eBay link plays `example-ebay-lot.json`. Open
any result file as-is with `?job=<file name>`:

| URL | Shows |
|---|---|
| <http://localhost:5180/?job=done-slab-price> | graded PSA 10, attention, a filled price |
| <http://localhost:5180/?job=done-pricing-error> | graded, but the pricing call failed (`{"error": "ValueError"}`) |
| <http://localhost:5180/?job=done-cant-tell> | no gradable photo: `can_tell: false`, no price |
| <http://localhost:5180/?job=running> | a job mid-flight at the close-ups step |
| <http://localhost:5180/?job=example-ebay-lot> | an eBay lot listing the grader refuses |

The mock downloads each card's picture once, from TCGdex or pokemontcg.io, and keeps it in
`fixtures/files/.cards/`. That folder is git-ignored, so after the first run the mock works offline.
To show a job's real pictures instead, put them in `fixtures/files/<name>`. A new result JSON dropped
into `fixtures/` (or a newer copy of the grader's examples in `fixtures/grader/examples/`) is picked
up on the next request.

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
| `src/lib/verdict.ts` | The buy-price range and the worth-grading verdict (grading fee and fair band live here) |
| `src/lib/recent.ts` | Recent results, saved in this browser (`localStorage`); the Recent results page is `?recent` |
| `src/lib/roster.ts` | The 72 cards the picker offers, and their public picture URLs |
| `src/components/CardImage.tsx` | A card's picture: the grader's reference image, then the public ones |
| `mock/` | The dev-only mock API (`npm run dev:mock`). `pictures.ts` draws every job picture from the card's picture. |
| `fixtures/grader/` | The grader's contract, schema and example results, unchanged. Replace them when the grader updates them. |
| `fixtures/` | Our extra results (Miraidon ex, an eBay lot), both valid against the schema |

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
- **Price check.** Under the expected value, the page shows what the card is worth paying for
  raw: expected graded value minus a $25 grading fee, with ±10% counting as fair ("Good buy under
  $67 · Fair $67–$81 · Overpriced above $81"). The grader can't see an eBay listing's asking price,
  so the page gives the range and leaves the comparison to whoever is reading it. Both numbers are
  constants in `src/lib/verdict.ts`.
- **Worth grading?** Once the pricing function also returns `price_raw`, the card's ungraded price
  (it's an extra key on the price object, so the grader passes it through unchanged), the page
  adds "Worth grading", "About even" or "Not worth grading". It compares the net graded value
  against `price_raw`, and ±10% of the raw price counts as about even. Without `price_raw` that
  line doesn't show.
- **Photo problems.** Photos the grader couldn't use, and a card outside what it supports
  (`card.in_scope: false`), are listed at the top of the result in plain English. Every API error
  code and reason code has its own message (`src/api/client.ts`, `src/lib/read.ts`).
- **Attention.** `grade.attention` entries for the photo on stage are drawn as a heatmap on the card
  and as a bar on each close-up. The caption names the heaviest region on any photo (for example,
  "front top-left corner, 18%"). When the result has `grade.attention_image`, "Grader's overlay" swaps
  that picture in.
- **Accuracy.** The model's grade carries "est." on the slab label and a short "right 43% of the time"
  beside it, from `grade.model_accuracy.exact`. There is no longer an "Experimental" paragraph, an
  example-data note or a site footer (team decision, 2026-12-02).
