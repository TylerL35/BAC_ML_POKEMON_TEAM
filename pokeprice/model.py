"""Price model: gradient-boosted trees on card identity, grade, condition and market features.

Target is log(total price incl. shipping).  Three models are trained: the mean and the
10th / 90th percentile (for a price range).
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from . import config
from .cardlab import FEATURE_COLUMNS as CARDLAB_FEATURES
from .catalog import load_catalog
from .grade import to_class
from .history import fit_age_curve
from .settings import load_settings
from .vision.condition import FEATURES as CONDITION_FEATURES

CATEGORICAL = ["set_id", "rarity", "supertype", "grader"]
CARD_NUMERIC = ["number_int", "is_secret", "hp", "printed_total", "card_age_days", "is_ex", "is_tera", "is_trainer"]
LISTING_NUMERIC = [
    "grade", "is_graded", "raw_condition", "reverse_holo", "master_ball", "poke_ball", "stamped", "is_error",
    "seller_feedback_log", "seller_feedback_pct",
]
MARKET = ["mkt_card_raw", "mkt_card_raw_n", "mkt_card_g10", "mkt_card_g10_n", "mkt_card_g9", "mkt_card_all", "mkt_set_rarity"]
N_ART = 8
ART = [f"art_{i}" for i in range(N_ART)]
# CARDLAB_FEATURES: Cardlab grade probabilities, centering and nine-region results (cardlab.py).
# They are NaN for listings without an imported Cardlab result.
FEATURES = CATEGORICAL + CARD_NUMERIC + LISTING_NUMERIC + CONDITION_FEATURES + MARKET + ART + CARDLAB_FEATURES
PRIOR_WEIGHT = 3.0   # pseudo-listings pulling a card's median toward its set x rarity median


# ---------------------------------------------------------------- market statistics

def fit_market(df: pd.DataFrame) -> dict:
    """Per-card and per-(set, rarity) median log prices from a set of listings."""
    d = df.assign(y=np.log(df.total_price))
    raw = d[~d.is_graded.astype(bool)]
    g10 = d[(d.grader == "PSA") & (d.grade == 10)]
    g9 = d[(d.grader == "PSA") & (d.grade == 9)]

    def agg(x):
        g = x.groupby("card_id").y.agg(["median", "size"])
        return g["median"].to_dict(), g["size"].to_dict()

    raw_med, raw_n = agg(raw)
    g10_med, g10_n = agg(g10)
    g9_med, _ = agg(g9)
    all_med, _ = agg(d)
    return {
        "raw_med": raw_med, "raw_n": raw_n, "g10_med": g10_med, "g10_n": g10_n, "g9_med": g9_med, "all_med": all_med,
        "set_rarity": raw.groupby(["set_id", "rarity"]).y.median().to_dict(),
        "rarity": raw.groupby("rarity").y.median().to_dict(),
        "global": float(raw.y.median()) if len(raw) else float(d.y.median()),
    }


def apply_market(df: pd.DataFrame, mkt: dict) -> pd.DataFrame:
    prior = np.array([
        mkt["set_rarity"].get((s, r), mkt["rarity"].get(r, mkt["global"])) for s, r in zip(df.set_id, df.rarity)
    ])
    ids = df.card_id
    n = ids.map(mkt["raw_n"]).fillna(0).to_numpy(float)
    med = ids.map(mkt["raw_med"]).fillna(0).to_numpy(float)
    out = pd.DataFrame(index=df.index)
    out["mkt_card_raw"] = (n * med + PRIOR_WEIGHT * prior) / (n + PRIOR_WEIGHT)
    out["mkt_card_raw_n"] = n
    out["mkt_card_g10"] = ids.map(mkt["g10_med"]).to_numpy(float)
    out["mkt_card_g10_n"] = ids.map(mkt["g10_n"]).fillna(0).to_numpy(float)
    out["mkt_card_g9"] = ids.map(mkt["g9_med"]).to_numpy(float)
    out["mkt_card_all"] = ids.map(mkt["all_med"]).to_numpy(float)
    out["mkt_set_rarity"] = prior
    return out


def oof_market(df: pd.DataFrame, n_splits: int = 5, seed: int = 0) -> pd.DataFrame:
    """Market features where each listing's own price is excluded (prevents target leakage)."""
    out = pd.DataFrame(index=df.index, columns=MARKET, dtype=float)
    for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(df):
        out.iloc[te] = apply_market(df.iloc[te], fit_market(df.iloc[tr])).to_numpy()
    return out


# ---------------------------------------------------------------- feature assembly

def fit_art(n_components: int = N_ART) -> dict | None:
    """PCA of reference-scan embeddings: a compact 'what the card looks like' vector per card."""
    if not config.REF_EMBED_PATH.exists():
        return None
    from sklearn.decomposition import PCA

    z = np.load(config.REF_EMBED_PATH, allow_pickle=False)
    comps = PCA(n_components, random_state=0).fit_transform(z["vecs"])
    return {str(i): c.astype(np.float32) for i, c in zip(z["ids"], comps)}


def base_features(df: pd.DataFrame, art: dict | None, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Everything except market features.  `df` needs card_id plus listing fields (missing ones become NaN)."""
    cat = load_catalog().set_index("card_id")
    c = cat.loc[df.card_id]
    X = pd.DataFrame(index=df.index)
    for col in ("set_id", "rarity", "supertype"):
        X[col] = c[col].to_numpy()
    X["grader"] = df.get("grader", pd.Series(index=df.index, dtype=object)).fillna("none").to_numpy()
    X["number_int"] = c.number_int.to_numpy(float)
    X["is_secret"] = c.is_secret.to_numpy(float)
    X["hp"] = c.hp.to_numpy(float)
    X["printed_total"] = c.printed_total.to_numpy(float)
    when = pd.to_datetime(df["collected"], errors="coerce", utc=True).dt.tz_localize(None) if "collected" in df else None
    now = as_of or pd.Timestamp.now(tz="UTC").tz_localize(None)
    ref = when.fillna(now) if when is not None else pd.Series(now, index=df.index)
    X["card_age_days"] = (ref.to_numpy() - pd.to_datetime(c.release_date).to_numpy()) / np.timedelta64(1, "D")
    sub = c.subtypes.fillna("").to_numpy()
    X["is_ex"] = np.array(["ex" in s.split("|") for s in sub], float)
    X["is_tera"] = np.array(["Tera" in s for s in sub], float)
    X["is_trainer"] = (c.supertype.to_numpy() == "Trainer").astype(float)
    for col in ("grade", "is_graded", "raw_condition", "reverse_holo", "master_ball", "poke_ball", "stamped", "is_error",
                "seller_feedback_pct"):
        X[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(float) if col in df else np.nan
    fb = pd.to_numeric(df["seller_feedback_score"], errors="coerce") if "seller_feedback_score" in df else None
    X["seller_feedback_log"] = np.log1p(fb.clip(lower=0)).to_numpy(float) if fb is not None else np.nan
    for col in CONDITION_FEATURES + CARDLAB_FEATURES:
        X[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(float) if col in df else np.nan
    zeros = np.zeros(N_ART, np.float32)
    A = np.stack([art.get(i, zeros) if art else zeros for i in df.card_id]) if len(df) else np.zeros((0, N_ART))
    for i, name in enumerate(ART):
        X[name] = A[:, i]
    return X


def _finalize(X: pd.DataFrame, categories: dict, features: list[str] | None = None) -> pd.DataFrame:
    X = X[features or FEATURES].copy()
    for col in CATEGORICAL:
        X[col] = pd.Categorical(X[col], categories=categories[col])
    return X


def _lgbm(objective: str = "regression", alpha: float | None = None, n_estimators: int = 600):
    import lightgbm as lgb

    # A higher grade never lowers the predicted price (LightGBM cannot constrain quantile models).
    mono = [1 if f == "grade" else 0 for f in FEATURES] if objective == "regression" else None
    return lgb.LGBMRegressor(
        objective=objective, alpha=alpha, n_estimators=n_estimators, learning_rate=0.04, num_leaves=31,
        min_child_samples=8, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        monotone_constraints=mono, verbose=-1, n_jobs=4, random_state=0,
    )


def _metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    t, p = np.exp(y_true_log), np.exp(y_pred_log)
    ape = np.abs(p - t) / t
    return {
        "n": int(len(t)),
        "median_abs_pct_error": float(np.median(ape)),
        "within_20pct": float((ape <= 0.20).mean()),
        "mae_usd": float(np.abs(p - t).mean()),
        "rmsle": float(np.sqrt(np.mean((y_pred_log - y_true_log) ** 2))),
    }


def _frame(df: pd.DataFrame, art, market: pd.DataFrame, categories: dict,
           features: list[str] | None = None) -> pd.DataFrame:
    X = base_features(df, art)
    for col in MARKET:
        X[col] = market[col].to_numpy(float)
    return _finalize(X, categories, features)


def evaluate(df: pd.DataFrame, art, categories: dict, n_splits: int = 5) -> dict:
    """Honest error estimates: listings of known cards, and cards the model has never seen."""
    cat = load_catalog().set_index("card_id")
    df = df.join(cat[["set_id", "rarity"]], on="card_id")
    y = np.log(df.total_price.to_numpy())
    results = {}
    splits = {
        "known_cards": KFold(n_splits, shuffle=True, random_state=1).split(df),
        "unseen_cards": GroupKFold(min(n_splits, df.card_id.nunique())).split(df, groups=df.card_id),
    }
    for name, it in splits.items():
        pred, base = np.zeros(len(df)), np.zeros(len(df))
        for tr, te in it:
            dtr, dte = df.iloc[tr], df.iloc[te]
            Xtr = _frame(dtr, art, oof_market(dtr), categories)
            mkt = fit_market(dtr)
            mte = apply_market(dte, mkt)
            Xte = _frame(dte, art, mte, categories)
            pred[te] = _lgbm().fit(Xtr, y[tr]).predict(Xte)
            # Baseline: median of the same card (same grade bucket if seen), else set x rarity median.
            key_tr = dtr.card_id + "|" + dtr.grader.fillna("raw") + dtr.grade.fillna(0).astype(str)
            med = pd.Series(y[tr]).groupby(key_tr.to_numpy()).median()
            key_te = (dte.card_id + "|" + dte.grader.fillna("raw") + dte.grade.fillna(0).astype(str)).map(med)
            base[te] = key_te.fillna(pd.Series(mte.mkt_card_raw.to_numpy(), index=dte.index)).to_numpy()
        results[name] = {"model": _metrics(y, pred), "baseline_card_median": _metrics(y, base)}
        graded = df.is_graded.to_numpy(bool)
        for label, mask in (("raw", ~graded), ("graded", graded)):
            if mask.sum() >= 20:
                results[name][f"model_{label}"] = _metrics(y[mask], pred[mask])
    return results


def _train_grade_model(df: pd.DataFrame) -> dict | None:
    """Classifier: condition measurements of a slabbed card's photo -> its PSA grade bucket."""
    import lightgbm as lgb

    if "sharpness" not in df:
        return None
    d = df[(df.grader == "PSA") & df.grade.notna() & df["sharpness"].notna()]
    if len(d) < 300:
        return None
    ycls = d.grade.map(to_class).to_numpy()
    if len(np.unique(ycls)) < 4 or np.bincount(ycls, minlength=4).min() < 15:
        return None
    X = d[CONDITION_FEATURES].to_numpy(float)
    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                             class_weight="balanced", verbose=-1, random_state=0)
    from sklearn.model_selection import cross_val_predict

    acc = float((cross_val_predict(clf, X, ycls, cv=5) == ycls).mean())
    majority = float(np.bincount(ycls).max() / len(ycls))
    clf.fit(X, ycls)
    # Only trust it as far as it beats guessing the most common grade.
    weight = float(np.clip((acc - majority) * 5, 0.0, 0.5))
    return {"model": clf, "features": CONDITION_FEATURES, "cv_accuracy": acc, "majority_rate": majority,
            "weight": weight, "n": int(len(d))}


def train(df: pd.DataFrame | None = None, do_eval: bool = True, save: bool = True) -> dict:
    if df is None:
        df = pd.read_parquet(config.TRAIN_TABLE_PATH)
    if len(df) < 200:
        raise ValueError(f"Only {len(df)} usable listings; collect more data before training.")
    cat = load_catalog().set_index("card_id")
    art = fit_art()
    categories = {
        "set_id": sorted(cat.set_id.unique()), "rarity": sorted(cat.rarity.unique()),
        "supertype": sorted(cat.supertype.unique()),
        "grader": ["none", "PSA", "BGS", "CGC", "SGC", "TAG", "ACE", "OTHER"],
    }
    metrics = evaluate(df, art, categories) if do_eval else {}

    dj = df.join(cat[["set_id", "rarity"]], on="card_id")
    y = np.log(dj.total_price.to_numpy())
    X = _frame(dj, art, oof_market(dj), categories)
    bundle = {
        "mean": _lgbm().fit(X, y),
        "q10": _lgbm("quantile", 0.10, 400).fit(X, y),
        "q90": _lgbm("quantile", 0.90, 400).fit(X, y),
        "market": fit_market(dj),
        "art": art,
        "categories": categories,
        "features": FEATURES,
        "grade_model": _train_grade_model(df),
        "metrics": metrics,
        "listing_defaults": {
            "seller_feedback_score": float(pd.to_numeric(df.get("seller_feedback_score"), errors="coerce").median()),
            "seller_feedback_pct": float(pd.to_numeric(df.get("seller_feedback_pct"), errors="coerce").median()),
        },
        "age_curve": fit_age_curve(df, load_catalog(), load_settings()),
        "cardlab_listings": int(df[CARDLAB_FEATURES].notna().any(axis=1).sum()) if set(CARDLAB_FEATURES) <= set(df) else 0,
        "n_listings": int(len(df)), "n_cards": int(df.card_id.nunique()),
        "trained": time.strftime("%Y-%m-%d"),
        "price_basis": "eBay US Buy It Now asking prices incl. shipping (active listings)",
    }
    if save:
        config.ensure_dirs()
        joblib.dump(bundle, config.MODEL_PATH, compress=3)
    return bundle


def load_bundle() -> dict | None:
    return joblib.load(config.MODEL_PATH) if config.MODEL_PATH.exists() else None


def predict_rows(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Price each row (card_id + optional grade/grader/condition fields).  Returns price, low, high in USD."""
    cat = load_catalog().set_index("card_id")
    rows = rows.copy()
    for k, v in bundle["listing_defaults"].items():
        if k not in rows:
            rows[k] = v
    r = rows.join(cat[["set_id", "rarity"]], on="card_id")
    X = _frame(r, bundle["art"], apply_market(r, bundle["market"]), bundle["categories"], bundle["features"])
    mean, lo, hi = (np.exp(bundle[k].predict(X)) for k in ("mean", "q10", "q90"))
    lo, hi = np.minimum(lo, mean), np.maximum(hi, mean)
    return pd.DataFrame({"price": mean, "low": lo, "high": hi}, index=rows.index)
