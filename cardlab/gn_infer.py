"""Task 3: GraderNet inference for one listing, on CPU.

The predictor rebuilds the *training-time* bag from what ``score_photos`` already
computed. A bag is one physical card: every gradable region tile of every photo is one
token, paired with the same region of the card's pristine reference
(:func:`cardlab.gn_tiles.token_images` — ring mask, ``prepare_tile`` orientation, the
``ctr_affine`` alignment), scored by the tile's quality scalars and the listing's
holder-free measurement vector (:mod:`cardlab.gn_data`, ``measure_vector``). Nothing is
augmented: ``collate`` is called with ``rng=None``, which is also what keeps every token
and every edge chunk (no 64-token cap at inference).

The forward pass is the training module unchanged — ``gn_train.collate`` then
``GraderNet.forward`` — with the encoder's images cut into ``IMAGE_CHUNK``-sized batches
so a listing's activations stay bounded on a laptop CPU. A single listing is one bag, far
below the training-time ``PREDICT_CHUNK`` of 32 bags; the chunking is per image, not per
bag, because attention pools the bag as a whole and must see every token at once.

Holder type is never an input: it only selects the training-time augmentation branch,
which inference does not run. ``gn_data.MEASURE_KEEP`` drops the holder one-hots, and a
test pins that two listings differing only in the holder label score identically.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from cardlab.gn_bundle import load_gradernet
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef, _quality, measure_vector
from cardlab.gn_model import GRADE_MIN, N_GRADES, corn_probs
from cardlab.gn_tiles import TokenImages, _back_canon, token_images
from cardlab.gn_train import PREDICT_CHUNK, collate, _moved

__all__ = [
    "DEFAULT_TORCH_THREADS",
    "IMAGE_CHUNK",
    "THREADS_ENV",
    "GraderNetPredictor",
    "listing_photos",
    "listing_pristine",
    "torch_threads",
]

#: the env var that overrides the thread cap below.
THREADS_ENV = "CARDLAB_TORCH_THREADS"
#: torch's intra-op thread count while grading. torch defaults to every core, which for
#: one listing's bag is oversubscription: the slab listing of the live check took 44.8 s
#: wall / 180.1 s CPU at the default and 22.1 s / 50.1 s at four threads, with identical
#: probabilities (report §Task 5).
DEFAULT_TORCH_THREADS = 4

#: images per encoder forward pass. The training-time bound is ``PREDICT_CHUNK`` bags
#: (32); one listing's bag is a fraction of that, so the same number bounds the images
#: of one bag: at 224 px a ConvNeXt-Tiny stage-4 activation is ~75 MiB per 32 images.
IMAGE_CHUNK = PREDICT_CHUNK

#: the region order used for reporting attention (``gn_model.N_REGIONS`` order).
_REGION_SIDE = {"front": 0, "back": 1}


def torch_threads() -> int:
    """The thread count to pin: ``CARDLAB_TORCH_THREADS`` when set, else 4.

    A value that is not a positive integer is a ``ValueError`` naming the variable, never
    a silent fallback: the point of the cap is a predictable inference cost, and a typo
    that quietly restored the oversubscribed default would defeat it. An empty value is
    "not set" (the usual shape of an unset interpolation in a compose file).
    """
    raw = os.environ.get(THREADS_ENV)
    if raw is None or raw == "":
        return DEFAULT_TORCH_THREADS
    try:
        threads = int(str(raw).strip())
    except (TypeError, ValueError):
        raise ValueError(
            f"{THREADS_ENV} must be a positive integer, got {raw!r}"
        ) from None
    if threads < 1:
        raise ValueError(f"{THREADS_ENV} must be a positive integer, got {threads}")
    return threads


# ---------------------------------------------------------------- listing adapter


def listing_photos(images: list, results: list, tiles) -> list[dict]:
    """Per photo: its image, its ``photo_columns`` and its gradable region rows.

    ``images``/``results`` are ``score_photos``'s BGR photos and ``PhotoResult`` objects
    (``reg`` and ``ctr``), ``tiles`` its graded tile frame. Each returned dict is one
    photo's slice of the bag: the registration geometry and centering columns
    (``quad_xy``/``native_w``/``native_h``/``ctr_*``, which ``gn_tiles.token_images``
    needs and which the manifest rows carry in training) merged into every tile row, plus
    the photo's index as ``photo_id``. Only rows the pipeline marked ``gradable`` become
    tokens, exactly as ``gn_data.build_bags`` selects them from the manifest.
    """
    from cardlab.pipeline import photo_columns

    photos: list[dict] = []
    for index, (image, result) in enumerate(zip(images, results)):
        columns = photo_columns(result)
        rows: list[dict] = []
        if tiles is not None and len(tiles):
            subset = tiles.loc[tiles["photo_id"].astype(str) == str(index)]
            for record in subset.to_dict("records"):
                if not bool(record.get("gradable")):
                    continue
                rows.append({**record, **columns, "photo_id": str(index)})
        photos.append(
            {"index": int(index), "image": image, "columns": columns, "tiles": rows}
        )
    return photos


def listing_pristine(settings, cards, card_id):
    """The card's pristine front canon (BGR) for the reference tiles, or ``None``.

    ``score_photos`` resolves this for its own token rows and does not hand it out, so the
    predictor re-resolves it the same way (``score_listing._load_pristine``): the card's
    ``pristine/<set>/<local>.webp`` asset. A listing whose card is unknown — or whose asset
    is not in the runtime bundle — simply grades with ``ref_available = False`` tokens,
    which is what training does for a token whose reference is missing.
    """
    from cardlab.score_listing import _load_pristine

    pristine = _load_pristine(card_id, cards, settings)
    return None if pristine is None else pristine.canon_bgr


# ---------------------------------------------------------------- chunked encoder


class _ChunkedBackbone(torch.nn.Module):
    """The trained encoder, fed ``chunk`` images at a time, stage outputs concatenated.

    ``GraderNet.forward`` asks the encoder for all of a bag's images at once. That is the
    only place a listing's memory grows with its token count, so the images go through in
    chunks here while everything the network does afterwards — the per-token mean, the
    attention pool over all tokens, the CORN head — still sees the whole bag. Results move
    by float rounding only (conv/GEMM blocking), like the training-side chunk note.
    """

    def __init__(self, backbone: torch.nn.Module):
        super().__init__()
        self.backbone = backbone
        self.stage_channels = tuple(getattr(backbone, "stage_channels"))

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        chunk = max(1, int(IMAGE_CHUNK))  # read now, so a runtime override takes effect
        stages: list[list[torch.Tensor]] = []
        for start in range(0, int(images.shape[0]), chunk):
            stages.append(list(self.backbone(images[start:start + chunk])))
        return [torch.cat(parts, dim=0) for parts in zip(*stages)]


# ---------------------------------------------------------------- the predictor


def _cannot_tell(reason: str) -> dict:
    """A "no decision" answer: every 1.1 field present, no probabilities to show."""
    return {
        "p8": None,
        "p9": None,
        "p10": None,
        "grade": None,
        "can_tell": False,
        "reason": reason,
        "attention": [],
        "score": None,
        "interval": None,
        "model_kind": "gradernet",
        "n_tokens": 0,
    }


def _decision(probs: np.ndarray, beta: np.ndarray) -> int:
    """``argmax(probs + β)`` as a PSA grade (8/9/10)."""
    return int(GRADE_MIN + int(np.argmax(np.asarray(probs, np.float64) + beta)))


def _score_interval(probs: np.ndarray) -> tuple[float, tuple[float, float] | None]:
    """The v1 ``score``/``interval``, by ``GraderBundle.predict``'s rules.

    ``score`` is the expected grade rounded to 0.1; ``interval`` the smallest set of
    grades covering at least 80 % of the probability mass. No clamping to the old
    bundle's trained range: that range describes the GBM's labels, not GraderNet's
    (whose grades are exactly 8, 9 and 10 by construction).
    """
    grades = GRADE_MIN + np.arange(N_GRADES)
    expected = float(np.dot(grades, probs))
    order = np.argsort(-probs, kind="stable")
    chosen: list[int] = []
    total = 0.0
    for index in order:
        chosen.append(int(grades[index]))
        total += float(probs[index])
        if total >= 0.8:
            break
    return round(expected, 1), (float(min(chosen)), float(max(chosen)))


class GraderNetPredictor:
    """A loaded GraderNet bundle, ready to grade one listing at a time on CPU.

    ``load`` is the only constructor the service uses: it reads the bundle (weights,
    config, β, measure columns) and leaves the network in eval mode with no gradients.
    ``token_count``/``measure_dim`` expose what the bundle expects, so a caller can check
    a bundle against the pipeline before grading.
    """

    def __init__(self, net, config: dict):
        # The encoder is wrapped once, for the predictor's whole life: a listing's images
        # then go through it in ``IMAGE_CHUNK``-sized forwards, and nothing has to swap the
        # network's backbone per call (a swap would race with a second worker thread).
        net.backbone = _ChunkedBackbone(net.backbone)
        self.net = net
        self.config = config
        # torch's thread pool is process-global, and the service grades in a ``spawn``
        # child that unpickles this predictor into a fresh interpreter: pin it here for
        # this process and re-pin it in ``predict`` for the child's (see ``_pin_threads``).
        self.threads = torch_threads()
        torch.set_num_threads(self.threads)
        self.cfg = net.cfg
        beta = np.asarray(config.get("beta") or [0.0, 0.0, 0.0], dtype=np.float64).reshape(-1)
        if beta.size != N_GRADES:
            raise RuntimeError(
                f"the GraderNet bundle's beta must be {N_GRADES} numbers [b8, 0, b10], "
                f"got {beta.tolist()}"
            )
        self.beta = beta
        columns = list(config.get("measure_columns") or MEASURE_KEEP)
        self.measure_columns = columns

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(cls, bundle_dir) -> "GraderNetPredictor":
        """Load the bundle at ``bundle_dir`` as a CPU, eval-mode predictor.

        Loading also pins torch's intra-op threads (:func:`torch_threads`): grading one
        listing is a small bag and torch's all-cores default spends most of its time
        synchronising.
        """
        return cls(*load_gradernet(bundle_dir))

    def __repr__(self) -> str:  # noqa: D105 - one line, no settings, no tensors
        source = self.config.get("source") or {}
        return (
            f"GraderNetPredictor(variant={self.config.get('variant')!r}, "
            f"kind={source.get('kind')!r}, beta={self.beta.tolist()})"
        )

    # ------------------------------------------------------------------ tokens

    def _tokens(self, photos: list[dict], pristine_canon, features: dict):
        """``(tokens, images by (photo_id, tile_name))``: the bag's tokens in photo order.

        One token per gradable tile row that can actually be cut, in the order the photos
        and their tile rows arrive — the order ``collate`` walks, so the attention array
        lines up with ``tokens``. A row whose region box or reference cannot be produced
        is skipped, exactly as a cache miss is skipped in training.
        """
        settings = features.get("settings")
        back_canon = features.get("back_canon")
        if back_canon is None and settings is not None:
            back_canon = _back_canon(settings)
        sharp_refs = features.get("sharp_refs")
        card_id = features.get("card_id")

        tokens: list[TokenRef] = []
        cache: dict[tuple[str, str], TokenImages] = {}
        for photo in photos:
            image = photo["image"]
            columns = photo["columns"]
            for record in photo["tiles"]:
                record = {**record, "card_id": card_id, "photo_id": photo["index"]}
                tile_name = str(record.get("tile_name") or "")
                token = TokenRef(
                    photo_id=str(photo["index"]),
                    sha256=str(record.get("sha256") or ""),
                    local_path=str(record.get("local_path") or ""),
                    tile_name=tile_name,
                    side="back" if bool(columns.get("is_back")) else "front",
                    holder=str(columns.get("holder") or ""),
                    quality=_quality(record, sharp_refs) if sharp_refs is not None
                    else (0.0, 0.0, 0.0),
                )
                images = token_images(
                    token, image, {**columns, **record}, pristine_canon, back_canon, settings
                )
                if images is None or not images.photo:
                    continue
                tokens.append(token)
                cache[(token.photo_id, token.tile_name)] = images
        return tokens, cache

    # ------------------------------------------------------------------ predict

    def predict(self, photos: list[dict], pristine_canon, features: dict) -> dict:
        """Grade one listing: probabilities, decision, ``can_tell`` and attention.

        ``photos`` is :func:`listing_photos`'s output (one dict per photo: its BGR image,
        its ``photo_columns`` and its gradable tile rows); ``pristine_canon`` is the
        card's pristine front canon (``pristine.PristineRef.canon_bgr``) or ``None``;
        ``features`` carries the listing-level inputs ``{"tiles", "card_id", "sharp_refs",
        "settings", "back_canon"}`` — the graded tile frame (whose measurement vector is
        the bag's), the resolved card id and the grader bundle's sharpness references (the
        quality scalars' denominators), and what the reference cut needs.

        Returns ``p8/p9/p10`` (sum 1), ``grade`` (``argmax(p + β)``), ``can_tell``,
        ``reason``, ``attention`` (every token, heaviest first — the result block caps it
        at 12), ``score``/``interval`` under the v1 rules, ``model_kind`` and
        ``n_tokens``. A listing with no gradable tile is ``can_tell: False`` with a
        reason, never a guess.
        """
        if not photos:
            return _cannot_tell("no photos")
        if features.get("settings") is None:
            raise ValueError(
                "features['settings'] is required: the token crops need the pipeline's "
                "region boxes (cardlab.config.Settings)"
            )
        self._pin_threads()
        tokens, cache = self._tokens(photos, pristine_canon, features)
        if not tokens:
            return _cannot_tell("no gradable tile")

        tiles = features.get("tiles")
        bag = Bag(
            group=0,
            card_id=str(features.get("card_id") or ""),
            card_set_id="",
            grade=None,
            fold=None,
            train_only=False,
            tokens=tokens,
            measure=measure_vector(tiles, centering="align") if tiles is not None
            else np.full(len(self.measure_columns), np.nan, np.float32),
        )
        batch = collate([bag], _MemoryCache(cache), self.cfg, None)
        if not batch["groups"]:
            return _cannot_tell("no gradable tile")

        with torch.inference_mode():
            out = self.net(_moved(batch, "cpu"))

        probs = corn_probs(out["logits"]).detach().cpu().numpy().astype(np.float64)[0]
        attention = self._attention(out["attention"], tokens)
        score, interval = _score_interval(probs)
        return {
            "p8": float(probs[0]),
            "p9": float(probs[1]),
            "p10": float(probs[2]),
            "grade": _decision(probs, self.beta),
            "can_tell": True,
            "reason": None,
            "attention": attention,
            "score": score,
            "interval": interval,
            "model_kind": "gradernet",
            "n_tokens": len(attention),
        }

    def _pin_threads(self) -> None:
        """Re-apply the thread cap when this predictor lands in a fresh interpreter.

        The service runs each job in a ``spawn`` child; the child unpickles the predictor,
        and its torch pool is back at the default (every core). Doing this at the top of a
        prediction hands the work the cap we measured, without touching process state when
        nothing changed.
        """
        if torch.get_num_threads() != self.threads:
            torch.set_num_threads(self.threads)

    @staticmethod
    def _attention(weights, tokens: list[TokenRef]) -> list[dict]:
        """One ``{photo_index, side, region, weight}`` per scored token, heaviest first.

        ``collate`` can still drop a token whose cached images turn out empty even though
        ``_tokens`` kept it, so a shorter attention array means those trailing tokens were
        not scored; they are skipped here and ``n_tokens`` reports what the network saw.
        The tie-break (photo, side, region) keeps the order stable for equal weights.
        """
        values = weights.detach().cpu().numpy().astype(np.float64)
        scored = tokens[: len(values)]
        entries = [
            {
                "photo_index": int(float(token.photo_id)),
                "side": token.side,
                "region": token.tile_name,
                "weight": float(value),
            }
            for token, value in zip(scored, values)
        ]
        entries.sort(
            key=lambda entry: (
                -entry["weight"],
                entry["photo_index"],
                _REGION_SIDE.get(entry["side"], len(_REGION_SIDE)),
                entry["region"],
            )
        )
        return entries


class _MemoryCache:
    """A ``TokenCache``-shaped view of one listing's already-built token images.

    ``gn_train.collate`` only asks its cache for ``get(photo_id, tile_name)``; this
    answers from memory, so an in-process prediction never touches the disk cache the
    training runs use.
    """

    def __init__(self, images: dict[tuple[str, str], TokenImages]):
        self.images = images

    def get(self, photo_id: str, tile_name: str) -> TokenImages | None:
        return self.images.get((str(photo_id), str(tile_name)))
