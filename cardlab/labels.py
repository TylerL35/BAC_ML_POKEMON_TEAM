"""Label parsing: grade from a listing title, label ranks, grade buckets, target intervals."""

from __future__ import annotations

import re

# Graders we recognise in titles, and the grade token that must follow them.
GRADER_PATTERN = re.compile(
    r"\b(?P<grader>PSA|BGS|CGC|SGC|ACE|TAG)\s*(?P<grade>\d{1,2}(?:\.5)?)\b",
    re.IGNORECASE,
)
GRADE_MIN, GRADE_MAX = 1.0, 10.0

# A title is only trusted when the words around the grade do not hedge it.
PRE_WINDOW = 12
POST_WINDOW = 14
PRE_REJECT = re.compile(r"not|non|like|possible|potential", re.IGNORECASE)
POST_REJECT = re.compile(r"candidate|contender|potential|worthy|ready|quality|\?", re.IGNORECASE)

# Label provenance ranks, verbatim from the spec.
LABEL_RANKS = {
    "psa_api": 3,
    "human": 2,
    "title": 1,
    "descriptor": 1,
    "condition": 1,
    "none": 0,
}

# Trained-on raw conditions, keyed by their first two words.
RAW_CONDITION_RANGES: dict[str, tuple[float, float]] = {
    "Near Mint or Better": (7.0, 10.0),
    "Lightly Played (Excellent)": (5.0, 6.0),
    "Moderately Played (Very Good)": (3.0, 4.0),
    "Heavily Played (Poor)": (1.0, 2.0),
}


def _condition_key(raw: object) -> str:
    """First two words of a raw condition, case-folded, so the wording after them may vary."""
    return " ".join(str(raw).split()[:2]).casefold()


_RAW_BY_PREFIX = {_condition_key(key): value for key, value in RAW_CONDITION_RANGES.items()}


def parse_title_grade(title: str | None) -> tuple[str, float] | None:
    """Return `(grader, grade)` when a title states a trained-on grade, else `None`.

    A grader word followed directly by a grade between 1 and 10 qualifies unless the characters
    before it hedge (`not PSA 10`) or the characters after it hedge (`PSA 10 candidate`, `PSA 10?`).
    """
    if not title:
        return None
    for match in GRADER_PATTERN.finditer(title):
        grade = float(match.group("grade"))
        if not GRADE_MIN <= grade <= GRADE_MAX:
            continue
        before = title[max(0, match.start() - PRE_WINDOW):match.start()]
        after = title[match.end():match.end() + POST_WINDOW]
        if PRE_REJECT.search(before) or POST_REJECT.search(after):
            continue
        return match.group("grader").upper(), grade
    return None


def label_rank(grade_source: str) -> int:
    """Rank a label by provenance: `psa_api` 3, `human` 2, `title`/`descriptor`/`condition` 1, `none` 0."""
    return LABEL_RANKS.get(grade_source, 0)


def grade_bucket(grader: str | None, grade: float | None) -> str:
    """Bucket a grade label: `psa_10`, `psa_other`, `<grader>_other`, or `raw`."""
    if grader is None or grade is None:
        return "raw"
    grader_norm = str(grader).strip().upper()
    if not grader_norm:
        return "raw"
    if grader_norm == "PSA":
        return "psa_10" if float(grade) == 10.0 else "psa_other"
    return f"{grader_norm.lower()}_other"


def target_interval(
    grader: str | None, grade: float | None, raw_condition: str | None
) -> tuple[float, float] | None:
    """Numeric condition target: graded PSA labels only, otherwise the raw-condition range."""
    if grader is not None and str(grader).strip():
        if str(grader).strip().upper() != "PSA" or grade is None:
            return None
        return (float(grade), float(grade))
    if raw_condition is None:
        return None
    return _RAW_BY_PREFIX.get(_condition_key(raw_condition))
