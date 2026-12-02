# Changelog

All notable changes to pokeprice. Dates are when the change was made.

## [0.2.0] — 2026-12-01 — Cardlab integration, grading decision, hold time

### Summary

pokeprice can now take Cardlab's results as input instead of identifying and grading the card
itself, and outputs:

1. the card's **expected value** (raw, and if graded = Σ P(grade) × price at that PSA grade);
2. when given a price (`--paid` and/or `--raw-price`), **whether to grade before selling**,
   comparing eBay-fee-adjusted proceeds of selling raw now against grading with PSA and then
   selling, with PSA's fee chosen from a fee table by value;
3. when given what you paid, the **expected time to hold before selling at a profit**, from
   the card's own price history once enough exists, and from a rough card-age curve until then.

The photo path (`pokeprice predict`) is unchanged.

### Decisions taken (asked and answered before building)

| Question | Choice |
|---|---|
| How Cardlab output reaches pokeprice | pokeprice defines a JSON format (docs/cardlab_format.md); Cardlab writes it |
| What "the price of the card" means | Two optional inputs: `--paid` (purchase price) and `--raw-price` (raw sale price today) |
| How the grading cost is set | PSA fee table by declared value, in an editable settings file |
| How hold time is estimated | Track prices over time (collection rounds), plus a rough card-age curve until enough history exists |

### Added

- **`pokeprice/cardlab.py`** — Cardlab input format, schema version 1.
  - Required: `schema_version`, `card_id`, `grade_probabilities`. Optional: `card_name`,
    `listing_item_id`, `predicted_grade`, `centering` (front/back, larger-border %),
    `regions` (front/back × the nine regions `corner_tl/tr/bl/br`, `edge_top/bottom/left/right`,
    `surface_art`, each with `gradable`, `whitening`, `attention`), `extra`.
  - Accepts TCGdex card ids as Cardlab uses them (`sv01-199`) and maps them to catalog ids
    (`sv1-199`). The 18 Scarlet & Violet set mappings were verified against TCGdex's
    cards-database on 2026-12-01; leading zeros in card numbers are ignored.
  - Strict validation: unknown keys, out-of-range values, probabilities not summing to 1
    (±0.01), whitening on `surface_art`, values on non-gradable regions, attention shares
    summing above 1 (±0.02), and a `card_name` that does not match the catalog are all rejected
    with a message naming the field.
  - Reads a `.json` (object or list), a `.jsonl`, or a folder of them.
  - Converts a record into 48 `cl_*` price-model features: P(≤8), P(9), P(10), expected grade;
    front/back centering; per-region whitening and attention; gradable-region counts; worst
    corner and edge whitening per side.
- **`pokeprice/economics.py`** — eBay fees (final value fee on the total including buyer sales
  tax, with the threshold rate above $7,500, plus the per-order fee that is lower at ≤ $10), net
  proceeds, the sale price needed to net a target, PSA tier selection, expected PSA cost
  (declared at the expected graded value, with PSA's upcharge when an outcome exceeds the
  declared tier's cap), and the grade-or-sell-raw decision (expected net, expected profit, worst
  case, chance grading beats selling raw, per-grade breakdown).
- **`pokeprice/history.py`** — per-round price history (`data/price_history.parquet`): median
  sale total per card × bucket (raw, PSA 1–10) × collection round. Trend estimates from a card's
  own snapshots (Theil–Sen slope with 90% interval; needs 3+ snapshots over 60+ days with 2+
  listings each, all configurable) and from a cross-sectional card-age curve per rarity and pooled
  (Theil–Sen over set-level medians, 90% interval from resampling whole sets). Months to break
  even when selling raw and when grading first (grading cannot finish before PSA's turnaround,
  when set), with central / optimistic / pessimistic figures.
- **`pokeprice/value.py`** — `value_card()` and the text report: prices raw and at every grade
  Cardlab gave a probability for, expected value, decision, hold time and warnings.
- **`pokeprice/settings.py`, `pokeprice/default_settings.json`, `settings.example.json`** —
  editable settings: eBay fee rates, buyer sales tax rate, seller shipping costs, PSA tiers
  (fee, declared-value cap, enabled, turnaround), PSA insurance rate and shipping/handling,
  decision threshold, hold-time options. `settings.json` in the project folder overrides any
  key; unknown keys and invalid values are rejected.
- **Commands:**
  - `pokeprice value FILE [--paid X] [--raw-price Y] [--json]`
  - `pokeprice cardlab-import PATH` — stores Cardlab results for eBay listings in
    `data/cardlab_features.parquet` (merging with earlier imports; same item id → newest wins).
  - `pokeprice history` — rebuilds price history and lists the rounds.
  - `pokeprice collect --new-round` — starts the next dated price snapshot.
- **`POST /value`** in the web server: body `{"cardlab": {...}, "paid": 40, "raw_price": 55}`.
- **Docs:** `docs/cardlab_format.md` (the format, for the Cardlab team) and
  `docs/cardlab_example.json`.
- **Tests:** `tests/test_cardlab.py`, `tests/test_economics.py`, `tests/test_history.py`,
  `tests/test_value.py` (96 new tests). Fee and decision tests use numbers worked out by hand;
  trend tests check that a planted growth rate is recovered; an end-to-end test checks that a
  planted region effect (front bottom-left corner whitening lowering the raw price) is learned
  once Cardlab results are imported. All 138 tests pass.

### Changed

- **`pokeprice/ebay.py` — collection rounds.** Each full pass over the catalog is a numbered
  round. Every listing row now records its `round`. A listing still live in a later round is
  recorded again with its price then. `collect` continues the current round; `--new-round` is
  refused until the current round has finished. The state file gains `version`, `round`,
  `round_started` and `finished`, and is written atomically. **Existing data is kept:** a
  version 0.1.0 state file (`{"done": [...]}`) and listings without a `round` field are read as
  round 0.
- **`pokeprice/dataset.py`** — when the same eBay listing appears in several rounds, training
  uses its most recent price (undated rows never count as newest). `build_training_table`
  attaches imported Cardlab results by item id, skipping any whose card differs from the
  listing's card, and reports the counts. New helper `merge_cardlab`.
- **`pokeprice/model.py`** — the 48 `cl_*` Cardlab features are price-model inputs (101 features
  in total; NaN where a listing has no Cardlab result). Prediction uses the feature list stored
  in the trained model. `train` also fits the card-age curve and records how many training
  listings had Cardlab results.
- **`pokeprice/cli.py`** — the new commands above; `train` additionally prints Cardlab match
  counts and the age-curve fit, and rebuilds price history.
- **`pokeprice/config.py`** — new paths `HISTORY_PATH` and `CARDLAB_FEATURES_PATH`.
- **`pokeprice/server.py`** — `POST /value`.
- **`pyproject.toml`** — version 0.2.0; `scipy` listed as a dependency (it was already installed
  through scikit-learn); `default_settings.json` packaged.
- **`README.md`** — Cardlab workflow, decision and hold-time explanation, settings, caveats.

### Retrain required

Models trained with 0.1.0 do not have the Cardlab features or the age curve. Run
`pokeprice train` once after updating.

### Known limitations

- **Fee figures are unverified.** The eBay and PSA defaults come from third-party 2026 guides
  that disagree in places; they could not be checked against eBay's or PSA's own pages. The
  PSA Value tier is disabled by default because reports conflict on whether it is open. PSA
  insurance (some reports: 2% of declared value above $499), shipping to and from PSA, your own
  shipping costs, buyer sales tax and PSA turnaround times all default to 0 or unknown. Set
  them in `settings.json`.
- **P(8) from Cardlab means "8 or lower"** and is valued at the PSA 8 price, so the expected
  value is optimistic for cards that would grade below 8. If Cardlab adds probabilities for
  grades below 8, the format already accepts them.
- **Nine-region results affect prices only after training on listings with Cardlab results**
  (`cardlab-import` + `train`). Until then `value` prints a warning; grade probabilities and
  front centering are used either way.
- **Hold time** is a break-even estimate at the trend; it ignores storage, the cost of money
  tied up and fee changes. The card-age curve is confounded by set popularity. Price history
  needs at least 3 collection rounds over 60+ days before it is used.
- Prices remain eBay **asking** prices (Browse API), not sold prices.

## [0.1.0] — 2026-11-13

First version: photo → card identification, condition measurement, PSA grade from the slab
label or estimated, eBay price prediction; eBay Browse API collector; LightGBM price model.
