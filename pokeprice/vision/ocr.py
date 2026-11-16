"""Text reading: collector number / name on the card, grade and grader on a slab label."""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

_GRADE_WORDS = [
    (r"GEM\s*-?\s*M(?:IN)?T", 10.0), (r"PRISTINE", 10.0), (r"NM\s*-?\s*MT", 8.0), (r"EX\s*-?\s*MT", 6.0),
    (r"VG\s*-?\s*EX", 4.0), (r"MINT", 9.0), (r"NEAR MINT|\bNM\b", 7.0), (r"\bEX\b", 5.0), (r"\bVG\b", 3.0),
    (r"GOOD", 2.0), (r"\bPR\b|POOR", 1.0),
]


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def read_text(img_bgr: np.ndarray) -> list[tuple[str, float]]:
    """Return [(text, confidence)] for every text line found."""
    result, _ = _engine()(img_bgr)
    return [(t, float(c)) for _box, t, c in (result or [])]


def parse_slab_label(texts: list[str]) -> dict:
    """Extract grader / grade / cert number from the text lines of a slab label."""
    joined = " ".join(texts).upper()
    out = {"grader": None, "grade": None, "cert": None}
    for name, pat in (("PSA", r"\bPSA\b"), ("CGC", r"\bCGC\b"), ("BGS", r"BECKETT|\bBGS\b"), ("SGC", r"\bSGC\b"), ("TAG", r"\bTAG\b")):
        if re.search(pat, joined):
            out["grader"] = name
            break
    num = r"(?:10|[1-9](?:\.5)?)"
    for pat, default in _GRADE_WORDS:
        m = re.search(rf"(?:(?<![\d./])(?P<pre>{num})\s+)?(?:{pat})\s*(?P<post>{num})?(?![\d/])", joined)
        if m:
            out["grade"] = float(m.group("post") or m.group("pre") or default)
            break
    if out["grade"] is None:
        # CGC / BGS print a bare number, often with a decimal ("9.5").
        m = re.search(r"(?<![\d/#])(10|[1-9]\.5|[1-9])(?![\d/])", re.sub(r"\d{6,}", " ", joined))
        if m and out["grader"]:
            out["grade"] = float(m.group(1))
    cert = re.search(r"(?<!\d)(\d{7,10})(?!\d)", joined)
    if cert:
        out["cert"] = cert.group(1)
    # PSA labels with a grade phrase are unmistakable even when the logo is not legible.
    if out["grader"] is None and out["grade"] is not None and cert:
        out["grader"] = "PSA"
    return out


_NUM_RE = re.compile(r"(?<!\d)([A-Z]{0,3}\d{1,3})\s*/\s*([A-Z]{0,3}\d{2,3})(?!\d)")


def parse_card_number(texts: list[str]) -> list[tuple[str, str]]:
    """Collector-number candidates like ('199', '165') found in OCR text (HP values etc. filtered by the '/')."""
    out = []
    for t in texts:
        for m in _NUM_RE.finditer(t.upper().replace(" ", "").replace("O/", "0/")):
            out.append((m.group(1).lstrip("0") or "0", m.group(2).lstrip("0")))
    return out
