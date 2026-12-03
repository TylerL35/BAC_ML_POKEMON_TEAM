# pokeprice

Two ways in, for Scarlet & Violet–series Pokémon cards:

* **From a Cardlab result** (`pokeprice value`): Cardlab has already identified the card and
  graded it (P(8), P(9), P(10), centering, nine regions per side). pokeprice returns the
  **expected value**, whether to **grade before selling** (after eBay fees and PSA's fee), and
  how long to **hold before selling at a profit**. See [docs/cardlab_format.md](docs/cardlab_format.md).
* **From a photo** (`pokeprice predict`): pokeprice identifies the card, reports condition,
  reads or estimates a PSA grade, and predicts the eBay price with a range.

See [CHANGELOG.md](CHANGELOG.md) for what changed in each version.

## How it works

```
photo ──► find card/slab outline, warp flat          vision/rectify.py
      ──► identify the card (OCR of "199/165" + image match against 3,595 reference scans)   identify.py
      ──► slab? read grader + grade from the label (OCR)          vision/ocr.py
      ──► measure condition: centering, corner/edge whitening, scratches, creases   vision/condition.py
      ──► raw card? estimate a PSA grade distribution            grade.py
      ──► price model (LightGBM on log price)                    model.py
```

Price model inputs: set, rarity, card number, secret-rare flag, card age, grade and grader,
variant flags from listing titles (reverse holo, Poké Ball / Master Ball pattern, stamped,
error), measured condition, photo quality, per-card market statistics (median raw / PSA 9 /
PSA 10 price of the same card, computed out-of-fold), and a compact embedding of the card art
so cards with few listings borrow from look-alikes. The predicted price can never go down
when the grade goes up. Output is a mean plus a 10th–90th percentile range.

For a raw card you get the raw price, the price at each PSA grade, the probability of each
grade, and the expected graded value.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
```

eBay keys (free): create a **Production** keyset at https://developer.ebay.com/my/keys, copy
`.env.example` to `.env`, and fill in `EBAY_CLIENT_ID` (App ID) and `EBAY_CLIENT_SECRET` (Cert ID).

If the `pokeprice` command is not found, use `python -m pokeprice` instead (same arguments).

## Workflow

```bash
pokeprice catalog            # card catalog (pokemon-tcg-data on GitHub)
pokeprice refs               # reference scans + embeddings, ~5 min on CPU
pokeprice collect            # eBay Buy It Now listings; resumable, 4,500 API calls per run
pokeprice images             # download listing photos, measure condition
pokeprice train              # clean data, cross-validate, train, save data/model.joblib
pokeprice predict card.jpg                 # raw card or slab
pokeprice predict card.jpg --grade 10      # grade known
pokeprice predict card.jpg --card-id sv3pt5-199   # override identification
pokeprice value card.json --paid 40   # Cardlab result -> value, decision, hold time
pokeprice serve              # web app + POST /predict and POST /value at http://127.0.0.1:8000
```

A full `collect` needs about 5,600 calls (one query per card, plus a "PSA" query for the
rarities people grade), so it takes two days at eBay's default 5,000 calls/day; chase cards
go first. Re-run `collect` → `images` → `train` periodically; prices move.

`train` prints two error estimates: **known_cards** (new listings of cards seen in training)
and **unseen_cards** (cards held out entirely), each next to a "median of the same card and
grade" baseline. Trust the model only as far as those numbers justify.

## Valuing a card from Cardlab

```bash
pokeprice value docs/cardlab_example.json                               # expected value only
pokeprice value card.json --paid 40                                     # + decision + hold time
pokeprice value card.json --paid 40 --raw-price 55                      # your own raw sale price
pokeprice value card.json --paid 40 --json                              # full machine-readable output
```

* `--paid`: what the card cost you. Adds profit figures and the hold-time estimate.
* `--raw-price`: what it sells for raw today (item + shipping). Used as the "sell raw now"
  option instead of the model's raw estimate. Graded prices always come from the model.
* The grade-or-sell-raw decision appears when either price is given.

The same is available over HTTP while `pokeprice serve` runs: `POST /value` with
`{"cardlab": {...}, "paid": 40, "raw_price": 55}`.

**Expected value if graded** = Σ P(grade) × predicted price at that PSA grade.

**Grade or sell raw.** Selling raw nets the raw price minus eBay fees. Grading nets, for each
possible grade, that grade's price minus eBay fees minus PSA's fee, weighted by Cardlab's
probabilities. The card is declared at its expected graded value; if a grade outcome is worth
more than that tier's cap, PSA's upcharge to the right tier is included. The recommendation
is "grade" when the expected gain is above `decision.min_expected_gain` (default $0). The
report also gives the worst case and the chance that grading beats selling raw.

**Hold time** = months until selling (raw, or graded) nets at least what you paid, at the
card's estimated price trend, with optimistic and pessimistic figures from the trend's 90%
range:

1. *Own price history* (preferred): each `collect` round is a dated snapshot. Once a card has
   3+ snapshots over 60+ days, its trend is fitted from them.
2. *Card-age curve* (rough, usable now): compares older and newer sets at the same rarity.
   Older sets also differ in popularity, so treat it as a rough guide.

To build price history, start a new round every month or so once the previous one finished:

```bash
pokeprice collect --new-round   # starts round N+1 (refuses if round N is unfinished)
pokeprice collect               # continue it on following days until "finished": true
pokeprice history               # rebuild data/price_history.parquet (train also does this)
```

Your existing listings count as round 0.

### Settings (fees)

Copy `settings.example.json` to `settings.json` in the project folder and edit. Any key you
leave out keeps its default.

* `ebay`: final value fee (13.25% up to $7,500, then 2.35%), per-order fee ($0.40, or $0.30 at
  ≤ $10), buyer sales tax rate (eBay's fee is charged on it; default 0), your shipping costs.
* `psa.tiers`: fee, declared-value cap, `enabled`, `turnaround_business_days` (null = unknown;
  then grading time is not added to hold time). Value is disabled by default because reports
  disagree on whether it is open.
* `psa.insurance_rate` (default 0; some 2026 reports say 2% of declared value above $499),
  `psa.shipping_and_handling_per_card` (default 0).

**The default fee figures came from third-party 2026 guides and were not checked against
eBay's or PSA's own pages. Verify them before relying on a decision.**

### Using the nine regions in the price model

The region results influence prices only once the model has learned from listings that have
Cardlab results. Run Cardlab on the training listings' photos, include `listing_item_id`, then:

```bash
pokeprice cardlab-import path/to/cardlab_results/
pokeprice train
```

Until then `value` says so in a warning; grade probabilities and front centering are used
either way.

## Data caveats — read before relying on a price

- **Asking prices, not sold prices.** The Browse API only exposes active listings, and unsold
  listings skew high. True sold prices need eBay's Marketplace Insights API (requires eBay
  approval); `ebay.py` is the only file that would change.
- **Condition from a photo is weak evidence.** Centering, whitening and creases are measured
  with classical image processing. It needs a sharp, front-on photo on a plain background at
  roughly 6+ px/mm, cannot see the back unless you photograph it, and cannot tell a PSA 9 from
  a 10. The grade estimate is a distribution for that reason, and the report lists what drove it.
- **The learned grade model** trains on photos of slabbed cards (grade from the title). It is
  blended in only to the extent it beats always guessing the most common grade.
- Listing photos are assumed upright; English cards only; titles decide the grade of training
  listings, so mislabeled listings add noise.
- **Cardlab's P(8) means "8 or lower"**, so that bucket is valued at the lower of the PSA 8
  price and the raw price (the card can always be sold raw instead); the per-grade PSA 8 price
  shown in the table is the model's own, but the expected value, the grade-or-sell-raw decision
  and the PSA grading cost use the capped figure. Without that cap the old rule overstates
  the value of a card that would grade below 8.
- **Predicted prices are typical prices** (the model predicts log price, so exp of it is close
  to the median), not averages; the expected value inherits that.
- **Hold time** ignores storage, the cost of money tied up, and future fee changes; the age
  curve is confounded by set popularity.

## Tests

```bash
pytest
```

Vision tests simulate photos from real card scans (downloaded on first run). Pipeline tests
train on **synthetic** prices purely to exercise the code; they say nothing about real values.
