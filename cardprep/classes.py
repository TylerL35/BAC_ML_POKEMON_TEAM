"""Stage 2 label set: what's in the photo, and whether that counts as one card."""

CLASSES = ["single_raw", "single_slab", "front_back", "multi_card", "not_card"]
PASS_CLASSES = {"single_raw", "single_slab", "front_back"}

# Zero-shot prompts; a class scores as its best-matching prompt.
PROMPTS = {
    "single_raw": [
        "a photo of a single pokemon trading card",
        "one pokemon card in a plastic sleeve",
        "a pokemon card held in a hand",
    ],
    "single_slab": [
        "a single graded pokemon card in a PSA slab",
        "one trading card sealed in a clear plastic grading case with a label",
    ],
    "front_back": [
        "the front and back of one pokemon card side by side",
        "a pokemon card next to its blue card back",
    ],
    "multi_card": [
        "a pile of many pokemon cards",
        "a binder page full of trading cards",
        "several different pokemon cards laid out on a table",
        "a lot of trading cards",
    ],
    "not_card": [
        "an advertisement banner with text",
        "a sealed pokemon booster pack",
        "a sealed booster box",
        "an extreme close-up of the corner of a card",
    ],
}
