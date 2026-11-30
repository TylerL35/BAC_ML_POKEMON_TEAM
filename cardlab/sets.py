"""Step 2, Task 7: the Scarlet & Violet-era set registry and per-set title matching.

``sources.OTHER_SET`` answers "is this title about a set other than sv01?". With more
than one set, the same question is per set: a Paldea Evolved title is foreign to an
sv01 search but belongs to an sv02 search. The registry below is the single place that
knows a set's code, names, printed total and tcgdex id. Codes and names are matched
case-insensitively; a non-English print or a different era is foreign to every set.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SetInfo:
    set_id: str
    code: str
    names: tuple[str, ...]
    printed_total: int
    tcgdex_id: str


#: every SV-era English set the collector knows. ``printed_total`` and ``tcgdex_id``
#: are verified against tcgdex once (plan Task 7 Step 5) and recorded in the results.
SETS: dict[str, SetInfo] = {
    "sv01": SetInfo("sv01", "SVI", ("Scarlet & Violet", "Scarlet and Violet"), 198, "sv01"),
    "sv02": SetInfo("sv02", "PAL", ("Paldea Evolved",), 193, "sv02"),
    "sv03": SetInfo("sv03", "OBF", ("Obsidian Flames",), 197, "sv03"),
    "sv03.5": SetInfo("sv03.5", "MEW", ("Pokemon 151", "151"), 165, "sv03.5"),
    "sv04": SetInfo("sv04", "PAR", ("Paradox Rift",), 182, "sv04"),
    "sv04.5": SetInfo("sv04.5", "PAF", ("Paldean Fates",), 91, "sv04.5"),
    "sv05": SetInfo("sv05", "TEF", ("Temporal Forces",), 162, "sv05"),
    "sv06": SetInfo("sv06", "TWM", ("Twilight Masquerade",), 167, "sv06"),
    "sv06.5": SetInfo("sv06.5", "SFA", ("Shrouded Fable",), 64, "sv06.5"),
    "sv07": SetInfo("sv07", "SCR", ("Stellar Crown",), 142, "sv07"),
    "sv08": SetInfo("sv08", "SSP", ("Surging Sparks",), 191, "sv08"),
    "sv08.5": SetInfo("sv08.5", "PRE", ("Prismatic Evolutions",), 131, "sv08.5"),
    "sv09": SetInfo("sv09", "JTG", ("Journey Together",), 159, "sv09"),
    "sv10": SetInfo("sv10", "DRI", ("Destined Rivals",), 182, "sv10"),
    "sv10.5b": SetInfo("sv10.5b", "BLK", ("Black Bolt",), 86, "sv10.5b"),
    "sv10.5w": SetInfo("sv10.5w", "WHT", ("White Flare",), 86, "sv10.5w"),
}

#: parts of the old ``OTHER_SET`` that are not an SV-era English set.
NON_SV_FOREIGN = re.compile(
    r"\bJP\b|\bJPN\b|JAPANESE|\bSV1[VSA]\b|\bSV-P\b|CHINESE|KOREAN"
    r"|\bSWSH\b|SWORD\s*(?:&|AND)\s*SHIELD"
    r"|\bSVP\b|\bSVE\b|\bMEP\b|BLACK STAR PROMO"
    r"|SUN\s*(?:&|AND)\s*MOON|\bXY\b",
    re.IGNORECASE,
)


def _pattern(text: str) -> re.Pattern:
    return re.compile(rf"\b{re.escape(text)}\b", re.IGNORECASE)


_CODE_PATTERNS = {
    set_id: re.compile(rf"\b{re.escape(info.code)}\s*EN\b", re.IGNORECASE)
    for set_id, info in SETS.items()
}
_NAME_PATTERNS = {
    set_id: tuple(_pattern(name) for name in info.names) for set_id, info in SETS.items()
}


def title_set_ids(title: object) -> list[str]:
    """The registry ids whose code (``<CODE> EN``) or name appears in ``title``."""
    if title is None:
        return []
    text = str(title)
    found: list[str] = []
    for set_id in SETS:
        if _CODE_PATTERNS[set_id].search(text) or any(
            pattern.search(text) for pattern in _NAME_PATTERNS[set_id]
        ):
            found.append(set_id)
    return found


def foreign_set_title(title: object, set_id: str) -> bool:
    """True when ``title`` names a non-SV print or a set other than ``set_id``."""
    if title is None:
        return False
    text = str(title)
    if NON_SV_FOREIGN.search(text) is not None:
        return True
    return any(other != set_id for other in title_set_ids(text))
