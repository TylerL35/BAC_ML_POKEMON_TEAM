# Training Data for the Card Condition Model

Oct 23, 2026

## Summary

Gather labeled photos of real, physical cards as the core dataset: PSA-graded listings, rubric-labeled raw listings, and near-mint examples. Add one official scan per card in scope as a reference set, plus a small team-shot photo set for robustness testing.

Official scans are digital renders, never printed or photographed, so they cannot stand in for real photos. How each dataset is used in modeling is out of scope here.

## Datasets to collect

| Dataset | Source | Label | Target volume | Priority |
| --- | --- | --- | --- | --- |
| PSA-graded listing photos | eBay Browse API | PSA grade via cert lookup | Up to ~3,000 certs/month (PSA lookup limit ~100/day) | Required |
| PSA official slab images | PSA Public API, same certs | Same PSA grade | One set per looked-up cert (only certs graded after Oct 2021) | Required |
| Raw listing photos | eBay Browse API | Team rubric labels | ~500 labeled, sampled across conditions | Required |
| Near-mint photos of real cards | PSA 10 listings + team-shot pack-fresh cards | "Near mint" | Kept separate for slab and raw | Required |
| Official card scans | tcgdex | Card identity only | One per card in scope (~150–250) | Required |
| Controlled team photo set | Team-owned cards | Hand grade, or real grade for a few | 30–50 cards, several shots each | Strongly recommended |
| eBay condition descriptors | Item specifics on raw listings | Seller's stated condition (weak, noisy) | Every raw listing, free | Nice to have |

## What to record for every listing and image

Keep the original files and raw API responses; never overwrite them with cleaned versions.

**Per listing**

- eBay item ID, title, price, shipping, seller, listing type, date first seen
- Set and card number (from item specifics and title)
- Grader, grade and certification number, if graded
- Seller's condition descriptor, if raw

**Per image**

- Content hash, source URL, position in the gallery
- Front, back, slab label or other
- Slab or raw
- Original resolution

**For train/test splitting later**

- Cert number for graded cards, and seller plus listing group for raw cards, so the same physical card is never in both sets

## Coverage targets

- **Full grade range.** Graded listings skew heavily to PSA 9–10, because low-grade modern cards are rarely slabbed and sold. Deliberately collect and label raw cards in worse condition to fill the bottom of the range.
- **Slab and raw, tracked separately.** Slab photos are shot through plastic; raw photos are what we will actually buy from. Collect enough of each to measure them separately.
- **Front and back.** PSA grades the back too. Prefer listings with both, and record which listings are front-only.
- **Every card in scope.** Aim for graded and raw examples of each of the ~150–250 target cards, not just the most-listed few.

## What to exclude or flag

Flag rather than delete, with a reason, so thresholds can be revisited.

- **Stock photos:** images near-identical to the official scan, or the same image reused across different listings ("example pictured")
- **Duplicate images:** the same photo across relists of one card
- **Unusable photos:** too small, blurry, heavy glare, or no full card in frame
- **Wrong subject:** lots with several cards, packaging, slab label only
- **Mismatched identity:** photo doesn't match the card named in the title

## Controlled photo set

This set answers research question 2: how much does photo quality alone change a condition estimate. Use 30–50 team-owned cards spanning a range of conditions.

- [ ] Shoot each card front and back, several times
- [ ] Vary lighting (daylight, indoor, direct lamp), angle (flat, tilted) and phone model
- [ ] Include some shots with deliberate glare
- [ ] Shoot pack-fresh cards the same way; these double as raw near-mint examples
- [ ] Grade each card once by hand with the rubric; send a few for real PSA grading if budget allows
- [ ] Record card, shot conditions and device for every photo

## Open questions

- Do we require back images, or accept front-only listings?
- How many near-mint examples do we need, and how many of them should be raw vs. slab?
- Who covers rubric labeling? ~500 labels at ~1 minute each is roughly 8–10 hours per person.
- What is the budget for sending controlled-set cards to PSA?
