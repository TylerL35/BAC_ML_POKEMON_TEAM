"""Stage 2: is this image ONE Pokémon card? embed → (label) → train → filter."""

import html
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from cardprep import single_filter
from cardprep.classes import CLASSES, PASS_CLASSES
from cardprep.config import Settings
from cardprep.embed import Embedder, embed_manifest
from cardprep.features import FEATURE_NAMES, build_features
from cardprep.labeling import order_for_labeling, write_label_page
from cardprep.zeroshot import ZeroShot

log = logging.getLogger(__name__)


def stage1_runs(settings: Settings) -> list[str]:
    return sorted(p.stem for p in settings.manifests_dir.glob("*.parquet") if "_" not in p.stem)


def load_runs(settings: Settings, runs: list[str], embedder: Embedder) -> tuple[pd.DataFrame, np.ndarray]:
    """Stage-1 rows with a processed image, deduped on itemId, plus their embeddings."""
    frames, embs = [], {}
    for run in runs:
        df = pd.read_parquet(settings.manifests_dir / f"{run}.parquet")
        df = df[df["processed_path"].notna()].assign(run=run)
        embs |= embed_manifest(df, settings.embeddings_dir / f"{run}.npz", embedder)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).drop_duplicates("itemId").reset_index(drop=True)
    return df, np.stack([embs[i] for i in df["itemId"]])


def feature_matrix(df: pd.DataFrame, embs: np.ndarray) -> np.ndarray:
    return np.hstack([embs, build_features(df)])


def read_labels(settings: Settings, path: Path | None = None) -> dict[str, str]:
    path = path or settings.labels_dir / "labels.json"
    if not path.exists():
        return {}
    labels = json.loads(path.read_text())
    bad = {k: v for k, v in labels.items() if v not in CLASSES}
    if bad:
        raise ValueError(f"unknown labels in {path}: {sorted(set(bad.values()))}")
    return labels


def make_label_page(settings: Settings, runs: list[str]) -> Path:
    embedder = Embedder(settings.embed_model, settings.embed_batch_size)
    df, embs = load_runs(settings, runs, embedder)
    probs = ZeroShot(embedder).probs(embs)
    order = order_for_labeling(df["run"].tolist(), probs)
    items = [
        {
            "itemId": df.at[i, "itemId"],
            "run": df.at[i, "run"],
            "title": df.at[i, "title"],
            "image": df.at[i, "processed_path"],
            "guess": CLASSES[int(probs[i].argmax())],
            "confidence": probs[i].max(),
        }
        for i in order
    ]
    out = settings.labels_dir / "label.html"
    write_label_page(items, out, read_labels(settings))
    return out


def train_filter(settings: Settings, labels_path: Path | None = None) -> single_filter.TrainReport:
    labels = read_labels(settings, labels_path)
    if not labels:
        raise ValueError("no labels found; export labels.json from the label page into data/labels/")
    embedder = Embedder(settings.embed_model, settings.embed_batch_size)
    df, embs = load_runs(settings, stage1_runs(settings), embedder)
    mask = df["itemId"].isin(labels).to_numpy()
    df, embs = df[mask].reset_index(drop=True), embs[mask]
    y = df["itemId"].map(labels).to_numpy()

    model, report = single_filter.train(
        feature_matrix(df, embs),
        y,
        groups=df["sha256"].to_numpy(),
        precision_target=settings.pass_precision_target,
        zeroshot_probs=ZeroShot(embedder).probs(embs),
    )
    single_filter.save(
        settings.models_dir / "single_filter.joblib",
        model,
        report.threshold,
        [f"emb_{i}" for i in range(embs.shape[1])] + FEATURE_NAMES,
        settings.embed_model,
    )
    return report


def filter_run(settings: Settings, run: str) -> pd.DataFrame:
    bundle = single_filter.load(settings.models_dir / "single_filter.joblib")
    embedder = Embedder(bundle["embed_model"], settings.embed_batch_size)
    full = pd.read_parquet(settings.manifests_dir / f"{run}.parquet")
    df, embs = load_runs(settings, [run], embedder)

    probs = single_filter.predict_proba(bundle["model"], feature_matrix(df, embs))
    p = single_filter.p_single(probs)
    tau = bundle["threshold"]
    cls = [CLASSES[k] for k in probs.argmax(1)]
    df["card_class"] = cls
    df["class_probs"] = [dict(zip(CLASSES, map(float, row))) for row in probs]
    df["p_single"] = p
    df["is_single"] = p >= tau
    df["reject_reason"] = [
        None if ok else (c if c not in PASS_CLASSES else "low_confidence") for ok, c in zip(df["is_single"], cls)
    ]

    # rows stage 1 couldn't process (download failures) are rejected too
    out = full.merge(
        df[["itemId", "card_class", "class_probs", "p_single", "is_single", "reject_reason"]], on="itemId", how="left"
    )
    out["is_single"] = out["is_single"].fillna(False).astype(bool)
    out["reject_reason"] = out["reject_reason"].where(out["processed_path"].notna(), "no_image")

    out.to_parquet(settings.manifests_dir / f"{run}_stage2.parquet", index=False)
    out[out["is_single"]].to_parquet(settings.manifests_dir / f"{run}_singles.parquet", index=False)
    write_filter_review(out, settings.manifests_dir / f"{run}_stage2.html", tau)
    return out


def write_filter_review(df: pd.DataFrame, out: Path, tau: float) -> None:
    def tiles(rows: pd.DataFrame) -> str:
        parts = []
        for r in rows.sort_values("p_single").to_dict("records"):
            if not r.get("processed_path"):
                continue
            img = html.escape(os.path.relpath(r["processed_path"], out.parent))
            parts.append(
                f'<figure><img loading="lazy" src="{img}"><figcaption><b>{r["card_class"]}</b> '
                f'p={r["p_single"]:.2f}<br>{html.escape(str(r["title"]))[:90]}</figcaption></figure>'
            )
        return "".join(parts)

    passed, rejected = df[df["is_single"]], df[~df["is_single"]]
    out.write_text(
        "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
        "<title>Stage 2 review</title><style>"
        ":root{--bg:#f4f4f4;--card:#fff;--ink:#222}@media (prefers-color-scheme:dark){:root{--bg:#161616;--card:#222;--ink:#ddd}}"
        "body{font:13px system-ui;margin:16px;background:var(--bg);color:var(--ink)}"
        ".g{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px}"
        "figure{margin:0;background:var(--card);padding:6px;border-radius:6px}"
        "img{width:100%;aspect-ratio:1;object-fit:contain;background:#888}figcaption{font-size:11px}</style>"
        f"<h2>Rejected ({len(rejected)})</h2><div class=g>{tiles(rejected)}</div>"
        f"<h2>Passed ({len(passed)}) · τ={tau:.3f}</h2><div class=g>{tiles(passed)}</div>"
    )
