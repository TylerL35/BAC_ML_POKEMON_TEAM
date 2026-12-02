# cardlab grading service — merge contract (result schema 1.1)

One page for the frontend and pricing teammates. The authoritative field list is
[`docs/api/result-v1.schema.json`](../api/result-v1.schema.json); four example
documents are in [`docs/api/examples/`](../api/examples/). **Schema 1.1 only adds
fields** — every v1 field keeps its name, type and meaning, so a v1 reader keeps
working unchanged.

## The flow

```
frontend ──HTTP /v1──▶ grading service ──Python call──▶ pricing.price(card_id, p8, p9, p10)
                          │
                          └─ GraderNet (or the old grader if no GraderNet bundle)
                                 └─▶ p8, p9, p10, grade, attention
```

The frontend talks **only** to the `/v1` HTTP API: it never imports pricing and
never sees a Python object. The service calls the pricing package in-process and
copies its answer into the same result document (top-level `price`). Pricing is
extracted only after the job is graded, and a broken or missing pricing package
becomes an error entry on the result — **a pricing failure never fails a job**.

## Endpoints (`/v1`)

| Method and path | Purpose |
|---|---|
| `GET /v1/health` | is the service up; the `schema_version` it reports (`"1.1"`) |
| `GET /v1/cards` | the in-scope cards for a picker |
| `GET /v1/cards/{card_id}/reference` | one card's reference image (`image/webp`) |
| `POST /v1/jobs` | start a job — multipart `card_id` + `photos` parts, or JSON `{"ebay_url": …}` |
| `GET /v1/jobs/{job_id}` | the result document, so far or final (poll every 1 s) |
| `GET /v1/jobs/{job_id}/files/{name}` | one picture the job wrote, e.g. `p0_attention.jpg` |

A created job answers `202` with `{"job_id": …}`; read it with
`GET /v1/jobs/{job_id}`. `job.status` goes `queued` → `running` → `done`
(or `failed`, where `job.reason` carries the exception type only).

## Card ids

Card ids are TCGdex ids, `"<set>-<number>"`, for example `sv01-001`. Send that
exact string as the `card_id` form field and the pricing function receives it
unchanged. Unknown ids are refused at `POST /v1/jobs` with `400 unknown_card`.

## Fields new in 1.1

| Field | Type | Meaning |
|---|---|---|
| `grade.grade` | integer 8/9/10, or `null` | the decision `argmax(p + β)`; `null` when the grade cannot tell |
| `grade.model_kind` | `"gradernet"` or `"gbm"` | which model produced the grade (old grader = `"gbm"`) |
| `grade.attention` | array, at most 12 | `{photo_index, side, region, weight}`, heaviest first; `[]` for the old grader |
| `grade.attention_image` | string or `null` | picture name for the attention overlay, fetched from `/v1/jobs/{job_id}/files/{name}` |
| `price` | object or `null` | the pricing answer, `{"error": "<ExceptionType>"}` on failure, `null` when nothing was priced |
| `example` | boolean | fixture files under `docs/api/examples/` only — **absent in real results** |

Every v1 field is unchanged: top level `schema_version` (`"1.1"` now), `job`,
`card`, `photos`, `centering`, `grade`, `warnings`, plus the v1 `grade` fields
`score`, `interval`, `p8`, `p9`, `p10`, `can_tell`, `reason`, `experimental`,
`model`, `model_accuracy`. `grade.experimental` stays `true`: treat the grade as
experimental, not a verdict.

The file is still named `docs/api/result-v1.schema.json` (so existing links keep
working) while its `title` and `schema_version` say `1.1`; its `$id` is therefore
**not** a version identity. Key off the document's `schema_version` and the
schema's `title`, never the `$id`.

When `grade.model_kind` is `"gradernet"` the decision is in `grade.grade` (8, 9
or 10) and the v1 `grade.score` / `grade.interval` are `null` — GraderNet decides
from `p8`/`p9`/`p10`, not from the old regression. Read `can_tell` and
`grade.grade`, not `score`.

## The pricing function

The service imports the module named by the `CARDLAB_PRICING_MODULE` environment
variable (default `pricing`) and calls:

```python
price(card_id, p8, p9, p10) -> dict
```

with `card_id` a TCGdex string (`"sv01-001"`) and `p8`/`p9`/`p10` the grading
probabilities as floats. It is called **only** when `grade.can_tell` is `true`
and all three probabilities are present; otherwise `price` is `null` and the
function is not called.

The returned dict should carry (these keys are what the frontend reads):

| Key | Type | Meaning |
|---|---|---|
| `price_psa8` | number | market price of the card graded PSA 8 |
| `price_psa9` | number | market price of the card graded PSA 9 |
| `price_psa10` | number | market price of the card graded PSA 10 |
| `expected_value` | number | expected price given `p8`/`p9`/`p10` |
| `currency` | string | ISO 4217 code, e.g. `"USD"` |
| `as_of` | string | ISO-8601 date the prices are from, e.g. `"2026-12-01"` |

The implementation in this repository is `pokeprice.hook`, installed from `pricing/` and
selected with `CARDLAB_PRICING_MODULE=pokeprice.hook`. It builds a Cardlab record from the
card id and `p8`/`p9`/`p10`, hands it to David's pricing pipeline
(`pokeprice.value.value_card`), and returns the six keys above plus `price_raw` and
`warnings`; a number it cannot find is `null`, never NaN. The trained model, catalog and
history are not in git: they are mounted at `POKEPRICE_DATA` (in the container
`/data/pricing`), so when they are missing the hook raises and the service records, for
example, `{"error": "FileNotFoundError"}` while the grading job still finishes `done`.

The dict is copied into the result verbatim (extra keys are allowed). Amounts are
decimal **major units** of `currency`: `21.5` is USD 21.50, not 2150 cents. A
`null` inside the price object means the pricing package does not know that
value. The service does not complete or repair the dict: a present `price`
without the six keys is a **pricing bug** — treat a missing `price_psa*` as
unknown, never as free. `price` is
`null` only when there is nothing to price (no card id, a grade that cannot tell,
a probability missing) or when no pricing package is installed under the
configured name. A package that *is* installed but fails is an error entry, and
the grading job still finishes `done`:

| What failed | `price` |
|---|---|
| the package itself is not installed | `null` |
| it raises on import (its own missing dependency, a bad config) | `{"error": "<ExceptionType>"}` |
| it has no `price` function, or `price` raises | `{"error": "<ExceptionType>"}` |
| the name resolves to a *directory* on the import path, not a package (a Python namespace package, e.g. a vendored `pricing/` folder with no `__init__.py`) | `null` — same as not installed |
| `price` returns a non-dict | `{"error": "TypeError"}` |
| `price` returns a dict that is not JSON (an object, or a NaN/Infinity) | `{"error": "<ExcType>"}`, e.g. `{"error": "ValueError"}` for a NaN |

The exception's message is never recorded — only its type.

## Old jobs on disk

A job `result.json` written before schema 1.1 is **normalised when it is read**
(`JobStore.read` → `result.normalise_result`), so `GET /v1/jobs/{job_id}` always
serves the key set above. The store fills only what the old document already
implies and never invents a measurement:

| Key | Filled with | Why that is not a lie |
|---|---|---|
| `schema_version` | `"1.1"` | the shape below is now 1.1's |
| `price` | `null` | no pricing ran on that job |
| `grade.model_kind` | `"gbm"` | pre-1.1 results were written by the old grader only |
| `grade.attention` | `[]` | the old grader reported no attention |
| `grade.attention_image` | `null` | there is no overlay picture |
| `grade.grade` | `null` | no decision was recorded; read the v1 `grade.score` for an old job |

Everything the old document does say (`score`, `p8`/`p9`/`p10`, `can_tell`, the
photos, centering) is served unchanged. A document already at 1.1 is served
verbatim.

## Examples

| File | Shows |
|---|---|
| [`done-slab-price.json`](../api/examples/done-slab-price.json) | a graded slab card, GraderNet grade and a filled `price` |
| [`done-cant-tell.json`](../api/examples/done-cant-tell.json) | a listing with no gradable tile: `can_tell: false`, `grade: null`, `price: null` |
| [`running.json`](../api/examples/running.json) | a job mid-flight (`step: "regions"`): `grade` and `price` still `null` |
| [`done-pricing-error.json`](../api/examples/done-pricing-error.json) | a finished job whose pricing call failed: `price: {"error": "ValueError"}` |

Until the real GraderNet bundle is exported these files are fixtures: each
carries `"example": true` and plausible, not measured, values. The field shapes
will not change; only the numbers will.
