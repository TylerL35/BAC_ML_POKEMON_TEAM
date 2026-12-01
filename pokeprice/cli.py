"""Command line: pokeprice <catalog|refs|collect|images|train|history|cardlab-import|value|predict|serve>."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pokeprice", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("catalog", help="download the Scarlet & Violet card catalog")
    sub.add_parser("refs", help="download reference scans and compute their embeddings (for card identification)")
    c = sub.add_parser("collect", help="collect eBay Buy It Now listings (needs EBAY_CLIENT_ID / EBAY_CLIENT_SECRET)")
    c.add_argument("--max-calls", type=int, default=4500, help="API call budget for this run (eBay default limit: 5000/day)")
    c.add_argument("--new-round", action="store_true",
                   help="start a new dated price snapshot (only after the current round has finished)")
    i = sub.add_parser("images", help="download listing photos and measure condition features")
    i.add_argument("--workers", type=int, default=4)
    t = sub.add_parser("train", help="build the training table and train the price model")
    t.add_argument("--no-eval", action="store_true", help="skip cross-validation")
    sub.add_parser("history", help="rebuild the per-round price history used for hold-time estimates")
    ci = sub.add_parser("cardlab-import", help="import Cardlab results for eBay listings (used by `train`)")
    ci.add_argument("path", help="a .json / .jsonl file or a folder of them")
    v = sub.add_parser("value", help="expected value, grade-or-sell-raw decision and hold time from a Cardlab result")
    v.add_argument("cardlab_json", help="Cardlab result for one card (.json)")
    v.add_argument("--paid", type=float, help="what you paid for the card, in dollars")
    v.add_argument("--raw-price", type=float, help="what the card sells for raw today, in dollars (item + shipping)")
    v.add_argument("--json", action="store_true")
    p = sub.add_parser("predict", help="predict the price of the card in a photo")
    p.add_argument("image")
    p.add_argument("--grade", type=float, help="known grade (e.g. 10); 0 = force ungraded")
    p.add_argument("--grader", default="PSA")
    p.add_argument("--card-id", help="override identification, e.g. sv3pt5-199")
    p.add_argument("--condition", type=int, choices=[1, 2, 3, 4, 5], help="raw condition: 1 damaged .. 5 near mint")
    p.add_argument("--json", action="store_true")
    s = sub.add_parser("serve", help="run the web app / HTTP API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    if a.cmd == "catalog":
        from .catalog import build_catalog

        df = build_catalog()
        print(f"{len(df)} cards in {df.set_id.nunique()} sets")
    elif a.cmd == "refs":
        from .catalog import download_reference_images
        from .identify import build_reference_embeddings

        download_reference_images()
        print(f"embedded {build_reference_embeddings()} reference cards")
    elif a.cmd == "collect":
        from .ebay import EbayError, collect

        try:
            print(json.dumps(collect(max_calls=a.max_calls, new_round=a.new_round)))
        except EbayError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    elif a.cmd == "images":
        from .dataset import compute_image_features
        from .ebay import download_listing_images

        print(f"downloaded {download_listing_images()} photos")
        print(f"{len(compute_image_features(a.workers))} photos have condition features")
    elif a.cmd == "train":
        from .dataset import build_training_table
        from .model import train

        df = build_training_table()
        print(f"{len(df)} clean listings across {df.card_id.nunique()} cards "
              f"({int(df.is_graded.sum())} graded, {int((~df.is_graded.astype(bool)).sum())} raw)")
        cl = df.attrs.get("cardlab")
        if cl is not None:
            print(f"Cardlab results: {cl['matched']} attached to listings, {cl['card_mismatch']} skipped (different "
                  f"card than the listing), {cl['not_in_listings']} for listings not in the clean data")
        b = train(df, do_eval=not a.no_eval)
        print(json.dumps(b["metrics"], indent=2))
        ac = b.get("age_curve") or {}
        print(f"card-age trend: fitted for {len(ac.get('by_rarity', {}))} rarities"
              + ("" if ac.get("pooled") else "; no pooled fit (too few sets)"))
        from .dataset import load_listings
        from .history import build_price_history

        h = build_price_history(load_listings())
        print(f"price history: {h['round'].nunique() if len(h) else 0} collection round(s)")
        if b["grade_model"]:
            g = b["grade_model"]
            print(f"grade model: cv accuracy {g['cv_accuracy']:.3f} vs majority {g['majority_rate']:.3f} (blend weight {g['weight']:.2f})")
    elif a.cmd == "history":
        from .dataset import load_listings
        from .history import build_price_history

        h = build_price_history(load_listings())
        if h.empty:
            print("no usable listings yet")
        else:
            per = h.groupby("round").agg(date=("date", "min"), cards=("card_id", "nunique"))
            for rnd, row in per.iterrows():
                print(f"round {rnd}: started {row.date:%Y-%m-%d}, {row.cards} cards")
            print("Trends need at least 3 rounds spread over 60+ days (settings: hold.*).")
    elif a.cmd == "cardlab-import":
        import pandas as pd

        from . import config
        from .cardlab import import_for_training
        from .catalog import load_catalog

        df, problems = import_for_training(a.path, load_catalog())
        for msg in problems:
            print(f"skipped: {msg}", file=sys.stderr)
        if config.CARDLAB_FEATURES_PATH.exists():
            old = pd.read_parquet(config.CARDLAB_FEATURES_PATH)
            df = pd.concat([old[~old.item_id.isin(df.item_id)], df], ignore_index=True)
        config.ensure_dirs()
        df.to_parquet(config.CARDLAB_FEATURES_PATH, index=False)
        print(f"{len(df)} Cardlab results stored ({len(problems)} problem(s)). Run `train` to use them.")
        return 1 if problems and len(df) == 0 else 0
    elif a.cmd == "value":
        from .cardlab import CardlabFormatError
        from .settings import SettingsError
        from .value import format_value_report, value_card

        try:
            r = value_card(a.cardlab_json, paid=a.paid, raw_price=a.raw_price)
        except (CardlabFormatError, SettingsError, FileNotFoundError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(json.dumps(r, indent=2, default=str) if a.json else format_value_report(r))
    elif a.cmd == "predict":
        from .predict import format_report, predict_image

        r = predict_image(a.image, grade=a.grade, grader=a.grader, card_id=a.card_id, raw_condition=a.condition)
        print(json.dumps(r, indent=2, default=str) if a.json else format_report(r))
    elif a.cmd == "serve":
        import uvicorn

        uvicorn.run("pokeprice.server:app", host=a.host, port=a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
