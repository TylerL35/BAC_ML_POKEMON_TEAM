"""End-to-end: photo -> card identity, condition report, grade, predicted eBay price."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pandas as pd

from . import model as M
from .catalog import load_catalog, reference_profile
from .grade import grade_distribution
from .identify import identify
from .vision import ocr
from .vision.condition import condition_features
from .vision.rectify import load_bgr, rectify


def _clean(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def _money(row) -> dict:
    return {"price": round(float(row.price), 2), "low": round(float(row.low), 2), "high": round(float(row.high), 2)}


def predict_image(
    image,
    grade: float | None = None,
    grader: str = "PSA",
    card_id: str | None = None,
    raw_condition: int | None = None,
    bundle: dict | None = None,
) -> dict:
    """Analyse one photo.

    image:         path, bytes, or BGR array
    grade/grader:  supply if you know the grade (overrides anything read from a slab label);
                   pass grade=0 to force "ungraded"
    card_id:       override card identification (e.g. "sv3pt5-199")
    raw_condition: optional seller-style condition for raw cards, 1 (damaged) .. 5 (near mint)
    """
    img = image if isinstance(image, np.ndarray) else load_bgr(image)
    warnings: list[str] = []
    rect = rectify(img, scale=2)
    card = rect.card
    if not rect.found:
        warnings.append("Could not find the card outline; analysed the whole photo. A photo on a plain, contrasting background works best.")

    # --- which card is it?
    ident = None
    if card_id is None:
        ident = identify(card)
        card_id = ident["card_id"]
        if ident["rotated180"]:
            card = cv2.rotate(card, cv2.ROTATE_180)
        if ident["confidence"] == "low":
            warnings.append("Card identification is uncertain; check the candidates and pass card_id to override.")
    cat = load_catalog().set_index("card_id")
    if card_id not in cat.index:
        raise ValueError(f"Unknown card_id {card_id!r} (not a Scarlet & Violet series card in the catalog)")
    c = cat.loc[card_id]

    # --- graded slab?
    slab = {"grader": None, "grade": None, "cert": None}
    if rect.kind == "slab" and rect.label is not None:
        slab = ocr.parse_slab_label([t for t, conf in ocr.read_text(rect.label) if conf > 0.5])
    grade_source = None
    if grade is not None:
        final_grade, final_grader = (None, None) if grade == 0 else (float(grade), grader)
        grade_source = "user"
    elif slab["grade"] is not None:
        final_grade, final_grader, grade_source = slab["grade"], slab["grader"] or "PSA", "slab_label"
    else:
        final_grade, final_grader = None, None
        if rect.kind == "slab":
            warnings.append("This looks like a graded slab but the grade on the label could not be read; pass grade= to price it as graded.")

    # --- condition
    cond = condition_features(card, rect.px_per_mm, rect.found, reference_profile(card_id))
    if rect.px_per_mm < 6:
        warnings.append("Low photo resolution on the card; defect measurements are unreliable.")

    bundle = bundle if bundle is not None else M.load_bundle()
    result = {
        "card": {"card_id": card_id, "name": c["name"], "set": c["set_name"], "number": f"{c['number']}/{c['printed_total']}",
                 "rarity": c["rarity"]},
        "identification": ident,
        "photo": {"kind": rect.kind, "outline_found": rect.found, "px_per_mm": round(rect.px_per_mm, 1)},
        "slab_label": slab if rect.kind == "slab" else None,
        "condition": _clean(cond),
        "warnings": warnings,
    }

    base = {"card_id": card_id, **cond}
    if final_grade is not None:
        result["grade"] = {"grader": final_grader, "grade": final_grade, "source": grade_source}
        if bundle:
            # Through a slab, surface/edge measurements describe the plastic, not the card: drop them.
            row = {"card_id": card_id, "is_graded": 1.0, "grade": final_grade, "grader": final_grader,
                   "centering_lr": cond["centering_lr"], "centering_tb": cond["centering_tb"]}
            result["price"] = {**_money(M.predict_rows(bundle, pd.DataFrame([row])).iloc[0]),
                               "basis": f"{final_grader} {final_grade:g}"}
    else:
        gd = grade_distribution(cond, bundle.get("grade_model") if bundle else None)
        result["grade"] = {"grader": None, "grade": None, "source": "ungraded", "estimated_psa": gd}
        if bundle:
            rows = [{**base, "is_graded": 0.0, "grade": np.nan, "grader": None, "raw_condition": raw_condition}]
            rows += [{"card_id": card_id, "is_graded": 1.0, "grade": float(g), "grader": "PSA",
                      "centering_lr": cond["centering_lr"], "centering_tb": cond["centering_tb"]} for g in range(1, 11)]
            p = M.predict_rows(bundle, pd.DataFrame(rows))
            probs = gd["probabilities"]
            result["price"] = {**_money(p.iloc[0]), "basis": "ungraded (raw)"}
            result["if_graded"] = {
                "by_grade": {f"PSA {g}": {**_money(p.iloc[g]), "probability": probs[g]} for g in range(10, 5, -1)},
                "expected_value": round(float(sum(probs[g] * p.iloc[g].price for g in range(1, 11))), 2),
                "note": "Expected value ignores grading fees, shipping and turnaround time.",
            }
    if bundle:
        result["model"] = {"trained": bundle["trained"], "listings": bundle["n_listings"], "price_basis": bundle["price_basis"]}
        n = bundle["market"]["raw_n"].get(card_id, 0)
        if n == 0 and card_id not in bundle["market"]["all_med"]:
            warnings.append("No listings of this exact card were in the training data; the price is extrapolated from similar cards.")
    else:
        result["price"] = None
        warnings.append("No trained price model found. Run `pokeprice collect`, `pokeprice images` and `pokeprice train` first.")
    return result


def format_report(r: dict) -> str:
    c = r["card"]
    out = [f"Card:      {c['name']}  -  {c['set']} {c['number']}  ({c['rarity']})  [{c['card_id']}]"]
    if r.get("identification"):
        i = r["identification"]
        out.append(f"           identified by {i['method']}, confidence {i['confidence']} (similarity {i['similarity']})")
    out.append(f"Photo:     {r['photo']['kind']}, {r['photo']['px_per_mm']} px/mm")
    cd = r["condition"]

    def cen(v):
        return "n/a" if v is None else f"{v:.0f}/{100 - v:.0f}"

    out.append(f"Condition: centering L/R {cen(cd['centering_lr'])}, T/B {cen(cd['centering_tb'])}; "
               f"corner wear {cd['corner_wear_max']:.1%}; edge wear {cd['edge_wear_max']:.1%}; "
               f"off-axis surface lines {cd['scratch_lines']:.0f}")
    g = r["grade"]
    if g["grade"] is not None:
        out.append(f"Grade:     {g['grader']} {g['grade']:g} (from {g['source'].replace('_', ' ')})")
    else:
        e = g["estimated_psa"]
        top = sorted(e["probabilities"].items(), key=lambda kv: -kv[1])[:4]
        out.append("Grade:     ungraded; estimated PSA outcome " + ", ".join(f"{k}: {v:.0%}" for k, v in top))
        out += [f"           - {x}" for x in e["reasons"]]
    if r.get("price"):
        p = r["price"]
        out.append(f"Price:     ${p['price']:,.2f}  (likely range ${p['low']:,.2f} - ${p['high']:,.2f}) as {p['basis']}")
        if r.get("if_graded"):
            for k, v in r["if_graded"]["by_grade"].items():
                out.append(f"           {k}: ${v['price']:,.2f}  (chance {v['probability']:.0%})")
            out.append(f"           expected value if graded: ${r['if_graded']['expected_value']:,.2f} before grading fees")
    else:
        out.append("Price:     not available (no trained model yet)")
    out += [f"Warning:   {w}" for w in r["warnings"]]
    return "\n".join(out)
