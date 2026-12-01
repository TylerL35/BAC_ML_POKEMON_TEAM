"""GraderNet step 6: the attention pictures for the slides.

One *sheet* is one physical card: a header with the true grade and P(8/9/10), then the
``top_k`` tokens the network looked at hardest, each as a **photo crop | reference
crop** pair (the pairing the model was trained on, spec §3.2), annotated with the region
name, the side, the holder and the token's attention weight. Panel order is attention
order, and it is also exposed as :attr:`attention_sheet.last_layout` (the tile names in
panel order) so a test can read the layout without OCR.

Alignment matters here and is easy to get wrong: attention is one weight per token that
``gn_train.collate`` actually passed to the network, i.e. per *cached* token. A bag whose
cache is thin therefore has fewer weights than ``bag.tokens``, so the weights are paired
with the cached tokens (never indexed by ``bag.tokens`` position), and uncached tokens
are skipped. An edge token's several chunks are stacked in its panel.

The report's pictures come from variant A's *test* predictions: :func:`select_pictures`
takes up to ``per_grade`` correct and ``per_grade`` wrong predictions per grade from an
``oof.parquet``, :func:`fold_attention` re-runs the saved fold checkpoints to recover
the per-token attention the ``oof`` rows do not store, and :func:`write_pictures` writes
one ``<group>.png`` per selected card.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from cardlab.gn_data import Bag, TokenRef
from cardlab.gn_tiles import TokenCache, TokenImages
from cardlab.gn_train import predict_scored

__all__ = ["attention_sheet", "fold_attention", "select_pictures", "write_pictures"]

#: grades in class order, matching ``grader.GRADES`` / CORN's P(8/9/10).
GRADES = (8.0, 9.0, 10.0)
#: the sheet's font and geometry, in pixels.
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_TITLE_H = 46
_LABEL_LINE_H = 16
#: three annotation lines plus the caption row naming the photo and reference columns.
_LABEL_LINES = 4
_PANEL_GAP = 10
_CROP_GAP = 2
_MARGIN = 8
_TITLE_SCALE = 0.55
_LABEL_SCALE = 0.38
_BACKGROUND = (32, 32, 32)
_TEXT = (245, 245, 245)
_MUTED = (190, 190, 190)
#: the selection frame the pictures are built from.
_PICTURE_COLUMNS = ["group", "fold", "grade", "p8", "p9", "p10", "pred", "correct"]


# ---------------------------------------------------------------- drawing helpers
def _text(canvas: np.ndarray, line: str, origin: tuple[int, int], colour=_TEXT) -> None:
    cv2.putText(canvas, line, origin, _FONT, _LABEL_SCALE, colour, 1, cv2.LINE_AA)


def _text_width(line: str, scale: float = _TITLE_SCALE) -> int:
    return int(cv2.getTextSize(line, _FONT, scale, 1)[0][0])


def _prob_text(probs: np.ndarray) -> str:
    """``P(8) 0.10  P(9) 0.60  P(10) 0.30``, or question marks when probs are missing."""
    values = np.asarray(probs, dtype=np.float64).reshape(-1)
    if len(values) < len(GRADES):
        return "  ".join(f"P({grade:g}) ?" for grade in GRADES)
    return "  ".join(f"P({grade:g}) {values[index]:.2f}" for index, grade in enumerate(GRADES))


def _header(grade: float | None, probs: np.ndarray, n_shown: int, n_cached: int) -> list[str]:
    """The sheet's two header lines: the label and what the panels are."""
    label = "true grade ?" if grade is None else f"true grade {float(grade):g}"
    return [
        f"{label}    {_prob_text(probs)}",
        f"top {n_shown} of {n_cached} cached tokens by attention",
    ]


def _cached_tokens(bag: Bag, cache: TokenCache) -> list[tuple[TokenRef, TokenImages]]:
    """The bag's tokens that the cache can actually supply, in bag order."""
    picked: list[tuple[TokenRef, TokenImages]] = []
    for token in bag.tokens:
        cached = cache.get(token.photo_id, token.tile_name)
        if cached is not None and cached.photo:
            picked.append((token, cached))
    return picked


def _label_lines(token: TokenRef, weight: float, images: TokenImages) -> list[str]:
    """The three annotation lines above one panel's crops."""
    reference = "ref aligned" if images.ref_aligned else (
        "ref" if images.ref_available else "no ref"
    )
    return [
        f"{token.tile_name}  {token.side}  {token.holder}",
        f"attention {weight:.3f}   {reference}",
        f"sharp {token.quality[0]:.2f}  glare {token.quality[1]:.3f}",
    ]


def _cell_px(panels: list[tuple[TokenRef, TokenImages, float]]) -> int:
    """The (square) pixel size every crop is resized to: the largest cached crop."""
    sizes = [
        max(int(image.shape[0]), int(image.shape[1]))
        for _, images, _ in panels
        for image in images.photo
    ]
    return max(sizes) if sizes else 0


def _draw_sheet(
    panels: list[tuple[TokenRef, TokenImages, float]],
    header: list[str],
) -> np.ndarray:
    """Lay the panels left to right under the header and return the BGR canvas."""
    cell = _cell_px(panels)
    label_h = _LABEL_LINE_H * _LABEL_LINES + 4
    # a panel is as wide as its crop pair or its annotation, whichever is wider, so a
    # small cache (or a long tile name) never lets one panel's text run into the next.
    caption_w = cell + _CROP_GAP + _text_width("reference", _LABEL_SCALE)
    panel_widths = [
        max(
            2 * cell + _CROP_GAP,
            caption_w,
            *(_text_width(line, _LABEL_SCALE) for line in _label_lines(token, weight, images)),
        )
        for token, images, weight in panels
    ]
    panel_heights = [
        label_h + len(images.photo) * (cell + _CROP_GAP) - _CROP_GAP for _, images, _ in panels
    ]
    body_h = max(panel_heights) if panel_heights else 0
    header_w = max(_text_width(line) for line in header) + 2 * _MARGIN
    panels_w = (
        2 * _MARGIN + sum(panel_widths) + _PANEL_GAP * max(0, len(panels) - 1)
        if panels
        else 0
    )
    width = max(header_w, panels_w, 320)
    height = _TITLE_H + body_h + (2 * _PANEL_GAP if panels else 0)

    canvas = np.full((height, width, 3), _BACKGROUND, dtype=np.uint8)
    cv2.putText(canvas, header[0], (_MARGIN, 20), _FONT, _TITLE_SCALE, _TEXT, 1, cv2.LINE_AA)
    cv2.putText(canvas, header[1], (_MARGIN, 38), _FONT, _LABEL_SCALE, _MUTED, 1, cv2.LINE_AA)

    x = _MARGIN
    top = _TITLE_H + _PANEL_GAP
    for (token, images, weight), panel_w, panel_h in zip(panels, panel_widths, panel_heights):
        for index, line in enumerate(_label_lines(token, weight, images)):
            _text(canvas, line, (x, top + _LABEL_LINE_H * (index + 1)))
        _text(canvas, "photo", (x, top + _LABEL_LINE_H * _LABEL_LINES), _MUTED)
        _text(
            canvas, "reference", (x + cell + _CROP_GAP, top + _LABEL_LINE_H * _LABEL_LINES), _MUTED
        )
        y = top + label_h
        for position, (photo, reference) in enumerate(zip(images.photo, images.ref)):
            for column, crop in enumerate((photo, reference)):
                resized = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_AREA)
                left = x + column * (cell + _CROP_GAP)
                canvas[y : y + cell, left : left + cell] = resized
            y += cell + _CROP_GAP
        x += panel_w + _PANEL_GAP
    return canvas


def attention_sheet(
    bag: Bag,
    attention: np.ndarray,
    cache: TokenCache,
    grade: float,
    probs: np.ndarray,
    top_k: int = 6,
) -> np.ndarray:
    """One card's attention sheet as a BGR ``uint8`` image.

    Panels are the ``top_k`` cached tokens with the largest attention weight, in
    descending weight order (ties keep bag order). ``attention`` holds one weight per
    *cached* token of ``bag`` -- the layout ``gn_train.collate`` builds -- so a weight
    count that disagrees with the cache is a misaligned caller and raises ``ValueError``
    rather than silently pairing weights with the wrong tokens. Tokens the cache cannot
    supply are skipped. The panel order's tile names are also stored on
    ``attention_sheet.last_layout`` for callers (and tests) that cannot read the pixels.
    """
    weights = np.asarray(attention, dtype=np.float64).reshape(-1)
    cached = _cached_tokens(bag, cache)
    if len(weights) != len(cached):
        raise ValueError(
            "gn_viz.attention_sheet: "
            f"{len(weights)} attention weights for {len(cached)} cached tokens "
            f"of group {bag.group}; attention is one weight per cached token"
        )
    order = np.argsort(-weights, kind="stable")[: max(0, int(top_k))]
    panels = [(cached[index][0], cached[index][1], float(weights[index])) for index in order]
    attention_sheet.last_layout = [token.tile_name for token, _, _ in panels]
    header = _header(grade, probs, len(panels), len(cached))
    return _draw_sheet(panels, header)


#: tile names of the last :func:`attention_sheet` call, in panel order.
attention_sheet.last_layout = []


# ---------------------------------------------------------------- selection
def select_pictures(oof: pd.DataFrame, per_grade: int = 4) -> pd.DataFrame:
    """Up to ``per_grade`` correct and ``per_grade`` wrong ``test`` rows per grade.

    The result is order-stable (sorted by grade, correct first, then group) so the same
    ``oof`` always yields the same pictures, and ``train_seen`` rows are ignored: the
    pictures must show held-out cards. A grade with fewer predictions yields fewer rows.
    """
    frame = oof if isinstance(oof, pd.DataFrame) else pd.DataFrame(oof)
    missing = {"group", "grade", "pred"} - set(frame.columns)
    if missing:
        raise ValueError(f"gn_viz.select_pictures: oof is missing {sorted(missing)}")
    if "split" in frame.columns:
        frame = frame[frame["split"] == "test"]
    if frame.empty:
        return pd.DataFrame(columns=_PICTURE_COLUMNS)
    frame = frame.copy()
    grades = frame["grade"].to_numpy(dtype=np.float64)
    preds = frame["pred"].to_numpy(dtype=np.float64)
    frame["correct"] = np.isclose(grades, preds, equal_nan=False)
    frame = frame.sort_values(
        ["grade", "correct", "group"], ascending=[True, False, True], kind="stable"
    )
    picked = frame.groupby(["grade", "correct"], sort=False, group_keys=False).head(
        max(0, int(per_grade))
    )
    return picked.reset_index(drop=True)


# ---------------------------------------------------------------- attention from checkpoints
def _checkpoint_folds(run_dir: Path) -> dict[int, list[Path]]:
    """``fold -> its seed checkpoints`` (``folds/`` or ``cv/folds/``), sorted by seed."""
    folds_dir = Path(run_dir) / "folds"
    if not folds_dir.exists():
        folds_dir = Path(run_dir) / "cv" / "folds"
    grouped: dict[int, list[Path]] = {}
    for path in sorted(folds_dir.glob("f*_s*.pt")):
        try:
            fold = int(path.stem.split("_")[0].lstrip("f"))
        except ValueError:  # a file that is not a fold checkpoint is not ours
            continue
        grouped.setdefault(fold, []).append(path)
    if not grouped:
        raise FileNotFoundError(f"gn_viz.fold_attention: no fold checkpoints under {folds_dir}")
    return grouped


def fold_attention(
    run_dir: Path,
    bags: list[Bag],
    cache: TokenCache,
    cfg,
    backbone_factory,
    device: str | None = None,
) -> dict[int, np.ndarray]:
    """``group -> seed-averaged token attention`` from a ``run_cv`` output directory.

    Each outer fold's test bags are re-scored with every saved seed checkpoint
    (``folds/f{fold}_s{seed}.pt``); the seeds' attention vectors are averaged per bag.
    ``oof.parquet`` stores probabilities only, so this is where the pictures' weights
    come from. Bags the cache could not score are absent from the result.
    """
    collected: dict[int, list[np.ndarray]] = {}
    for fold, paths in sorted(_checkpoint_folds(run_dir).items()):
        test = [bag for bag in bags if not bag.train_only and bag.fold == fold]
        if not test:
            continue
        for path in paths:
            state = torch.load(path, map_location="cpu", weights_only=True)
            _, attention, groups = predict_scored(
                state, test, cache, cfg, backbone_factory, device
            )
            for group, weights in zip(groups, attention):
                collected.setdefault(int(group), []).append(
                    np.asarray(weights, dtype=np.float64)
                )
    return {
        group: np.mean(np.stack(rows), axis=0) for group, rows in collected.items()
    }


# ---------------------------------------------------------------- writing
def write_pictures(
    rows: pd.DataFrame,
    bags: Mapping[int, Bag],
    attention: Mapping[int, np.ndarray],
    cache: TokenCache,
    out_dir: Path,
    top_k: int = 6,
) -> list[Path]:
    """Write one ``<group>.png`` attention sheet per selected row; return the paths.

    Rows whose group has no bag or no attention (a bag the cache could not score) are
    skipped, so a thin selection still writes what it can.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for record in rows.to_dict("records"):
        group = int(record["group"])
        bag = bags.get(group)
        weights = attention.get(group)
        if bag is None or weights is None:
            continue
        probs = np.asarray(
            [record.get(name, np.nan) for name in ("p8", "p9", "p10")], dtype=np.float64
        )
        grade = record.get("grade")
        sheet = attention_sheet(
            bag, weights, cache, np.nan if grade is None else float(grade), probs, top_k
        )
        ok, buffer = cv2.imencode(".png", sheet)
        if not ok:
            raise ValueError(f"gn_viz.write_pictures: could not encode group {group} as PNG")
        path = out_dir / f"{group}.png"
        buffer.tofile(path)
        written.append(path)
    return written
