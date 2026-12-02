"""Parse eBay listing titles: grader, grade, card number, variants, and junk filters."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

GRADERS = {
    "PSA": r"PSA",
    "BGS": r"BGS|BECKETT",
    "CGC": r"CGC",
    "SGC": r"SGC",
    "TAG": r"TAG",
    "ACE": r"ACE",
    "OTHER": r"AGS|GMA|HGA|PCA|MNT|ARS|CCC|GETGRADED|GET GRADED|PGS",
}
_GRADER_RE = re.compile(
    r"\b(?P<grader>" + "|".join(GRADERS.values()) + r")\s*(?:GRADED?\s*)?"
    r"(?:(?:GEM\s*)?(?:MINT|MT)|PRISTINE|PERFECT|NM-?MT|NEAR MINT|BLACK LABEL)?\s*"
    r"(?P<grade>10|[1-9](?:\.5)?)(?![\d/])",
    re.I,
)
_GRADER_ONLY_RE = re.compile(r"\b(" + "|".join(GRADERS.values()) + r")\b", re.I)
_NUMBER_RE = re.compile(r"(?<![\d.])#?\s*(?P<num>[A-Z]{0,3}\d{1,3})\s*/\s*(?P<total>[A-Z]{0,3}\d{2,3})(?!\d)", re.I)
_PROMO_RE = re.compile(r"\bSVP\s*(?:EN)?\s*#?\s*0*(?P<num>\d{1,3})\b", re.I)

_LOT_RE = re.compile(
    r"\b(lots?|bundle|bulk|playsets?|x\s?[2-9]\b|[2-9]\s?x\b|set of|choose|pick your|you pick|"
    r"complete set|master set|singles|collection|\d+\s*cards)\b",
    re.I,
)
_SEALED_RE = re.compile(
    r"\b(booster|sealed|elite trainer|etb|box|tin|blister|pack|binder|sleeves?|playmat|deck box|code card|"
    r"online code|tcg live|jumbo|oversized?)\b",
    re.I,
)
_FAKE_RE = re.compile(r"\b(proxy|custom|fan ?art|fan made|replica|reprint|orica|metal card|gold metal|digital|sticker)\b", re.I)
_LANG_RE = re.compile(
    r"\b(japanese|japan|jpn|jp|korean|chinese|s-chinese|t-chinese|german|french|italian|spanish|portuguese|"
    r"thai|indonesian)\b",
    re.I,
)
_ERROR_RE = re.compile(r"\b(error|miscut|misprint|crimp(ed)?|off-?center(ed)?|oc\b|ink (dot|error))", re.I)
_CONDITION_PATTERNS = [
    # (ordinal, label, regex) -- higher is better
    (5, "NM", r"\b(near mint|nm|nm/m|nm-m|mint|pack fresh|m/nm)\b"),
    (4, "LP", r"\b(lightly played|light play|lp|excellent)\b"),
    (3, "MP", r"\b(moderately played|mp|played)\b"),
    (2, "HP", r"\b(heavily played|hp|poor)\b"),
    (1, "DMG", r"\b(damaged|dmg|creased?|bent|water damage)\b"),
]
_VARIANTS = {
    "reverse_holo": r"\b(reverse holo(foil)?|rev\.? holo|reverse|rh)\b",
    "master_ball": r"\bmaster ?ball\b",
    "poke_ball": r"\bpok[eé] ?ball\b",
    "stamped": r"\b(stamp(ed)?|prerelease|pre-release|staff|league|winner|cosmos|pokemon center|pok[eé]mon center)\b",
}


@dataclass
class TitleInfo:
    grader: str | None = None
    grade: float | None = None
    is_graded: bool = False
    number: str | None = None        # as printed, e.g. "199" or "TG12"
    total: str | None = None
    is_lot: bool = False
    is_sealed: bool = False
    is_fake: bool = False
    is_foreign: bool = False
    is_error: bool = False
    raw_condition: int | None = None  # 1 (damaged) .. 5 (near mint)
    reverse_holo: bool = False
    master_ball: bool = False
    poke_ball: bool = False
    stamped: bool = False

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def is_single_english_card(self) -> bool:
        return not (self.is_lot or self.is_sealed or self.is_fake or self.is_foreign)


def _canonical_grader(text: str) -> str:
    for name, pat in GRADERS.items():
        if re.fullmatch(pat, text, re.I):
            return name
    return "OTHER"


def parse_title(title: str) -> TitleInfo:
    t = " ".join((title or "").split())
    info = TitleInfo()

    # Strip card numbers first so "PSA 10 199/165" is not confused, and grades are not read as numbers.
    m = _NUMBER_RE.search(t)
    if m:
        info.number = m.group("num").upper().lstrip("0") or "0"
        info.total = m.group("total").upper().lstrip("0")
    else:
        pm = _PROMO_RE.search(t)
        if pm:
            info.number, info.total = pm.group("num").lstrip("0") or "0", "SVP"

    g = _GRADER_RE.search(t)
    if g:
        info.grader = _canonical_grader(g.group("grader"))
        info.grade = float(g.group("grade"))
        info.is_graded = True
    elif re.search(r"\b(graded|slab(bed)?)\b", t, re.I) and _GRADER_ONLY_RE.search(t):
        # e.g. "PSA graded" without a number -- graded, grade unknown
        info.grader = _canonical_grader(_GRADER_ONLY_RE.search(t).group(1))
        info.is_graded = True

    # "PSA 10?" / "PSA ready" / "candidate" are raw cards advertising grading potential.
    if re.search(r"\b(psa|bgs|cgc)\s*(10|9)?\s*(\?|ready|candidate|contender|worthy|potential|quality)", t, re.I) or re.search(
        r"\b(ungraded|not graded|raw)\b", t, re.I
    ):
        info.grader, info.grade, info.is_graded = None, None, False

    stripped = _NUMBER_RE.sub(" ", t)
    info.is_lot = bool(_LOT_RE.search(stripped))
    info.is_sealed = bool(_SEALED_RE.search(stripped))
    info.is_fake = bool(_FAKE_RE.search(stripped))
    info.is_foreign = bool(_LANG_RE.search(stripped))
    info.is_error = bool(_ERROR_RE.search(stripped))
    for key, pat in _VARIANTS.items():
        setattr(info, key, bool(re.search(pat, stripped, re.I)))
    if not info.is_graded:
        # Damage words beat "mint"; "lightly played" is tested before the bare "played" of MP.
        for ordinal, _label, pat in sorted(_CONDITION_PATTERNS, key=lambda c: (1, 2, 4, 3, 5).index(c[0])):
            if re.search(pat, stripped, re.I):
                info.raw_condition = ordinal
                break
    return info


def number_matches(info: TitleInfo, card_number: str, printed_total: int, set_id: str = "") -> bool | None:
    """True/False if the title's card number agrees with the catalog card, None if the title has no number."""
    if info.number is None:
        return None
    want = str(card_number).upper().lstrip("0") or "0"
    if info.number != want:
        return False
    if info.total == "SVP":
        return set_id == "svp"
    if info.total and info.total.isdigit() and set_id != "svp":
        return int(info.total) == int(printed_total)
    return True
