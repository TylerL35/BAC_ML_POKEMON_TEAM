# Cardlab → pokeprice input format (schema version 1)

Cardlab writes **one JSON object per physical card**. pokeprice reads it with
`pokeprice value <file>` (one card) or `pokeprice cardlab-import <file or folder>` (many cards,
for training). A complete example is in [`cardlab_example.json`](cardlab_example.json).

Files may be: a `.json` file holding one object or a list of objects, a `.jsonl` file with one
object per line, or a folder of such files.

## Fields

| Field | Required | Type | Meaning |
|---|---|---|---|
| `schema_version` | yes | `1` | Format version. Anything else is rejected. |
| `card_id` | yes | string | TCGdex id as Cardlab uses it (`"sv01-199"`, `"sv03.5-006"`, `"sv10.5b-001"`) or a pokeprice id (`"sv1-199"`). Leading zeros in the number are ignored. |
| `card_name` | no | string | If given, must match the catalog name for `card_id` (case, accents, quote style and spacing are ignored). A safety check against a wrong id. |
| `listing_item_id` | for `cardlab-import` | string | The eBay item id of the listing the photos came from (as in pokeprice's `listings.jsonl`). Not needed for `value`. |
| `grade_probabilities` | yes | object | Keys are whole grades `"1"`–`"10"`; values 0–1 summing to 1 (±0.01; normalised). Cardlab today sends `"8"`, `"9"`, `"10"`, where **P(8) means "PSA 8 or lower"**. |
| `predicted_grade` | no | integer 1–10 | Cardlab's `argmax(p + β)` prediction. Shown, not used in the math. |
| `centering` | no | object | `{"front": {"lr": 53.5, "tb": 56.0}, "back": {...}}`. Each value is the **share of the larger border in percent**: 50 = perfect, 55 means 55/45. Range 50–100; `null` if not measured. |
| `regions` | no | object | `{"front": {...}, "back": {...}}`, each holding any of the nine regions below. |
| `extra` | no | object | Anything else Cardlab wants to pass along. Stored, never used. |

Any other top-level key is an error, so a misspelled field is caught instead of silently ignored.

### The nine regions (per side)

`corner_tl`, `corner_tr`, `corner_bl`, `corner_br`, `edge_top`, `edge_bottom`, `edge_left`,
`edge_right`, `surface_art` — the same nine tiles Cardlab's `process` step cuts.

Each region is an object with:

| Field | Type | Meaning |
|---|---|---|
| `gradable` | bool, default `true` | `false` if Cardlab dropped the tile (blurred, glared, cut off). Then `whitening` and `attention` must be `null`. |
| `whitening` | 0–1 or `null` | Fraction of the region's border pixels that are whitened. Corners and edges only; must be `null` for `surface_art`. |
| `attention` | 0–1 or `null` | GraderNet's attention share on this region, summed over all photos. Across all regions of both sides the shares add up to at most 1 (±0.02). |

A region may be left out entirely; that is treated the same as "no data".

## How pokeprice uses each field

* **Grade probabilities** → the expected value if graded (Σ P(grade) × predicted price at that
  PSA grade), the PSA fee tier, and the grade-or-sell-raw decision. They are also price-model
  features (`cl_p_le8`, `cl_p9`, `cl_p10`, `cl_expected_grade`).
* **Front centering** → pokeprice's own `centering_lr` / `centering_tb` features (same
  convention), and `cl_center_*` features.
* **Regions** → `cl_{side}_{region}_whitening`, `cl_{side}_{region}_attention`, the number of
  gradable regions per side, and the worst corner / edge whitening per side.

The `cl_*` features only influence prices after the price model has been trained on listings
that have Cardlab results: run Cardlab on the training listings' photos, write results with
`listing_item_id`, then `pokeprice cardlab-import <folder>` and `pokeprice train`. A result whose
`card_id` differs from the listing's card is not attached (reported by `train`).

## Errors

Every rejection names the exact field, e.g.
`card.grade_probabilities: values sum to 1.3000, expected 1` or
`card.regions.front.corner_xx: unknown region(s) ['corner_xx']`.
