# pokeprice

Photo of a Scarlet & Violet–series Pokémon card → which card it is, a condition report,
a PSA grade (read from the slab or estimated), and a predicted eBay price with a range.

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

eBay keys (free): create a **Production** keyset at https://developer.ebay.com/my/keys and export

```bash
export EBAY_CLIENT_ID=...      # App ID
export EBAY_CLIENT_SECRET=...  # Cert ID
```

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
pokeprice serve              # web app + POST /predict at http://127.0.0.1:8000
```

A full `collect` needs about 5,600 calls (one query per card, plus a "PSA" query for the
rarities people grade), so it takes two days at eBay's default 5,000 calls/day; chase cards
go first. Re-run `collect` → `images` → `train` periodically; prices move.

`train` prints two error estimates: **known_cards** (new listings of cards seen in training)
and **unseen_cards** (cards held out entirely), each next to a "median of the same card and
grade" baseline. Trust the model only as far as those numbers justify.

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

## Tests

```bash
pytest
```

Vision tests simulate photos from real card scans (downloaded on first run). Pipeline tests
train on **synthetic** prices purely to exercise the code; they say nothing about real values.
