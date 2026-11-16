"""Work out which catalog card is in a rectified photo: OCR of the collector number + image similarity."""
from __future__ import annotations

import difflib
from functools import lru_cache

import cv2
import numpy as np
from tqdm import tqdm

from . import config
from .catalog import load_catalog, ref_image_path
from .vision import embed as E
from .vision import ocr


def build_reference_embeddings(batch: int = 64) -> int:
    cat = load_catalog()
    ids, vecs, buf, buf_ids = [], [], [], []

    def flush():
        if buf:
            vecs.append(E.embed(buf))
            ids.extend(buf_ids)
            buf.clear()
            buf_ids.clear()

    for cid in tqdm(cat.card_id, desc="reference embeddings"):
        p = ref_image_path(cid)
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        buf.append(img)
        buf_ids.append(cid)
        if len(buf) >= batch:
            flush()
    flush()
    np.savez_compressed(config.REF_EMBED_PATH, ids=np.array(ids), vecs=np.concatenate(vecs).astype(np.float32))
    load_reference_embeddings.cache_clear()
    return len(ids)


@lru_cache(maxsize=1)
def load_reference_embeddings() -> tuple[np.ndarray, np.ndarray]:
    if not config.REF_EMBED_PATH.exists():
        raise FileNotFoundError("Reference embeddings missing. Run `pokeprice refs` first.")
    z = np.load(config.REF_EMBED_PATH, allow_pickle=False)
    return z["ids"], z["vecs"]


def _name_score(name: str, texts: list[str]) -> float:
    n = name.lower().replace(" ", "")
    best = 0.0
    for t in texts[:8]:  # the name is printed at the top of the card
        t = t.lower().replace(" ", "")
        if not t:
            continue
        best = max(best, 1.0 if n in t else difflib.SequenceMatcher(None, n, t).ratio())
    return best


def identify(card_bgr: np.ndarray, top_k: int = 5, use_ocr: bool = True) -> dict:
    """Identify a rectified card image.

    Returns {card_id, confidence ('high'|'medium'|'low'), method, similarity, rotated180,
    candidates: [{card_id, name, set_name, number, similarity}], ocr_number}.
    """
    cat = load_catalog().set_index("card_id")
    ids, vecs = load_reference_embeddings()
    flipped = cv2.rotate(card_bgr, cv2.ROTATE_180)
    q = E.embed([card_bgr, flipped])
    sims2 = q @ vecs.T
    rot = bool(sims2[1].max() > sims2[0].max() + 0.01)
    sims = sims2[1] if rot else sims2[0]
    upright = flipped if rot else card_bgr
    order = np.argsort(-sims)

    ocr_number, texts = None, []
    pool = None
    if use_ocr:
        texts = [t for t, c in ocr.read_text(upright) if c > 0.5]
        for num, total in ocr.parse_card_number(texts):
            m = cat[(cat.number.str.upper().str.lstrip("0") == num)]
            if total.isdigit():
                m = m[m.printed_total == int(total)]
            if len(m):
                ocr_number, pool = f"{num}/{total}", set(m.index)
                break

    sim_of = dict(zip(ids, sims))
    if pool:
        ranked = sorted(pool, key=lambda c: -(sim_of.get(c, 0.0) + 0.15 * _name_score(cat.loc[c, "name"], texts)))
        best = ranked[0]
        # Number + image agree -> high.  Number found but image disagrees strongly -> medium.
        confidence = "high" if sim_of.get(best, 0.0) >= 0.5 or len(pool) == 1 else "medium"
        method = "ocr_number+image"
    else:
        best = str(ids[order[0]])
        margin = float(sims[order[0]] - sims[order[1]])
        top = float(sims[order[0]])
        confidence = "high" if top > 0.8 and margin > 0.05 else "medium" if top > 0.65 and margin > 0.02 else "low"
        method = "image"
        ranked = [best]

    cands, seen = [], set()
    for cid in list(ranked[:top_k]) + [str(ids[i]) for i in order[: top_k * 2]]:
        if cid in seen or len(cands) >= top_k:
            continue
        seen.add(cid)
        r = cat.loc[cid]
        cands.append({"card_id": cid, "name": r["name"], "set_name": r["set_name"], "number": r["number"],
                      "rarity": r["rarity"], "similarity": round(float(sim_of.get(cid, 0.0)), 3)})
    return {
        "card_id": best, "confidence": confidence, "method": method,
        "similarity": round(float(sim_of.get(best, 0.0)), 3), "rotated180": rot,
        "ocr_number": ocr_number, "candidates": cands,
    }
