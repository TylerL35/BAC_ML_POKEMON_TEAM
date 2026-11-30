"""Task 2: synthetic corner scenes built from real card art, shards and backgrounds.

The network is only as good as the diversity of its scenes. This module reuses
``synth``'s placement geometry (so every quad is exact) but fills the card with real
pristine art and a real back reference, then applies the photometric damage a phone
photo suffers. Pseudo-labelled real photos join at lower loss weight; background crops
come from the non-card parts of photos registration already trusts.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pandas as pd

from cardlab import synth
from cardlab.config import Settings
from cardlab.pristine import load_pristine
from cardlab.synth import Scene

HOLDERS = ("none", "sleeve", "toploader", "slab")
GRADERS = ("PSA", "CGC", "BGS")

#: scene mix (spec 4.3), in cumulative order.
_SCENE_MIX = (
    ("bare", 0.25),
    ("sleeve", 0.20),
    ("toploader", 0.20),
    ("slab", 0.30),
    ("two", 0.03),
    ("cut", 0.02),
)


@dataclass
class CornerSample:
    """One rendered training image and its exact card corners."""

    image: np.ndarray  # BGR uint8
    quad: np.ndarray  # 4 x 2 float32, order_quad (TL, TR, BR, BL)
    holder: str
    n_cards: int
    in_frame: np.ndarray  # (4,) bool


class ArtPool:
    """Real pristine fronts plus one back reference, sampled per scene."""

    def __init__(self, fronts: list[np.ndarray], back: np.ndarray | None):
        if not fronts and back is None:
            raise ValueError("ArtPool needs at least one pristine front or a back reference")
        self.fronts = [np.asarray(f, dtype=np.uint8) for f in fronts]
        self.back = None if back is None else np.asarray(back, dtype=np.uint8)

    @classmethod
    def from_dirs(cls, pristine_dir: Path, back_path: Path) -> "ArtPool":
        """Load every ``pristine_dir/*/*.webp`` front and ``back_path`` as the back."""
        fronts: list[np.ndarray] = []
        for path in sorted(Path(pristine_dir).glob("*/*.webp")):
            try:
                fronts.append(load_pristine(path).canon_bgr)
            except (ValueError, OSError):
                continue
        back = None
        if Path(back_path).exists():
            data = np.fromfile(str(back_path), dtype=np.uint8)
            decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if decoded is not None:
                back = decoded
        return cls(fronts, back)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """A front 85 % of the time, the back reference otherwise (fronts if no back)."""
        if self.back is not None and (not self.fronts or rng.random() >= 0.85):
            return self.back
        return self.fronts[int(rng.integers(0, len(self.fronts)))]


def _scene_kind(rng: np.random.Generator) -> str:
    draw = float(rng.random())
    upto = 0.0
    for name, weight in _SCENE_MIX:
        upto += weight
        if draw < upto:
            return name
    return _SCENE_MIX[-1][0]


def _card_at(card: np.ndarray, height: int) -> np.ndarray:
    h, w = card.shape[:2]
    width = max(1, int(round(height * w / h)))
    return cv2.resize(card, (width, int(height)), interpolation=cv2.INTER_AREA)


def _background(rng: np.random.Generator, backgrounds: list[np.ndarray], size: int):
    """A background crop resized to the canvas, or a random solid colour."""
    if backgrounds:
        pick = backgrounds[int(rng.integers(0, len(backgrounds)))]
        return cv2.resize(np.asarray(pick, dtype=np.uint8), (size, size))
    return None


def _random_bg_bgr(rng: np.random.Generator) -> tuple[int, int, int]:
    return tuple(int(v) for v in rng.integers(30, 200, size=3))


def _two_card_scene(
    rng: np.random.Generator,
    art1: np.ndarray,
    art2: np.ndarray,
    canvas: tuple[int, int],
    bg_image: np.ndarray | None,
    bg_bgr: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Two separate cards on one canvas; the returned quad is the first card's."""
    canvas_h, canvas_w = int(canvas[0]), int(canvas[1])
    if bg_image is not None:
        image = cv2.resize(np.asarray(bg_image, dtype=np.uint8), (canvas_w, canvas_h))
    else:
        image = np.full((canvas_h, canvas_w, 3), bg_bgr, dtype=np.uint8)
    quads = []
    for card, sign in ((art1, -1.0), (art2, 1.0)):
        h, w = card.shape[:2]
        ppm = h / synth.CARD_H_MM
        quad = synth._card_quad(
            w, h, canvas_w, canvas_h,
            angle_deg=float(rng.uniform(-10.0, 10.0)),
            tilt=0.0,
            offset=(sign * canvas_w * 0.24, float(rng.uniform(-0.03, 0.03)) * canvas_h),
        )
        synth._composite(image, synth._with_alpha(card, ppm), synth._transform(w, h, quad))
        quads.append(quad)
    return image, np.asarray(quads[0], dtype=np.float32)


def _crop_cut(image: np.ndarray, quad: np.ndarray, rng: np.random.Generator):
    """Crop the frame so at least one corner leaves it; returns image, quad, in_frame."""
    h, w = image.shape[:2]
    side = int(rng.integers(0, 4))
    frac = float(rng.uniform(0.10, 0.30))
    x0, y0, x1, y1 = 0, 0, w, h
    if side == 0:
        x0 = int(round(frac * w))
    elif side == 1:
        x1 = int(round((1.0 - frac) * w))
    elif side == 2:
        y0 = int(round(frac * h))
    else:
        y1 = int(round((1.0 - frac) * h))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    cropped = image[y0:y1, x0:x1].copy()
    shifted = np.asarray(quad, dtype=np.float32) - np.array([x0, y0], dtype=np.float32)
    height, width = cropped.shape[:2]
    in_frame = (
        (shifted[:, 0] >= 0.0)
        & (shifted[:, 0] <= width - 1)
        & (shifted[:, 1] >= 0.0)
        & (shifted[:, 1] <= height - 1)
    )
    return cropped, shifted, in_frame


def _photometric(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Blur, exposure, white balance, glare, noise and JPEG, in a photo-like order."""
    out = image.astype(np.float32)
    out *= 2.0 ** float(rng.uniform(-0.4, 0.4))  # exposure, +-0.4 EV
    gains = rng.uniform(0.9, 1.1, size=3)  # white balance, +-10 %
    out *= gains.reshape(1, 1, 3)
    out = np.clip(out, 0, 255).astype(np.uint8)

    sigma = float(rng.uniform(0.0, 2.0))
    if sigma > 0.05:
        out = cv2.GaussianBlur(out, (0, 0), sigma)

    if rng.random() < 0.5:
        h, w = out.shape[:2]
        x0 = int(rng.integers(0, max(1, w // 2)))
        y0 = int(rng.integers(0, max(1, h // 2)))
        x1 = int(min(w, x0 + rng.integers(w // 4, w // 2 + 1)))
        y1 = int(min(h, y0 + rng.integers(h // 4, h // 2 + 1)))
        out = synth.add_glare(out, (x0, y0, x1, y1))

    noise = rng.normal(0.0, float(rng.uniform(0.0, 6.0)), size=out.shape)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    quality = int(rng.integers(40, 96))
    ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if ok else out


def render_sample(
    rng: np.random.Generator, pool: ArtPool, backgrounds: list[np.ndarray]
) -> CornerSample:
    """One synthetic scene: real art, a random holder, exact corners, photo damage."""
    kind = _scene_kind(rng)
    long_side = int(rng.integers(1000, 2401))
    canvas = (long_side, long_side)
    bg_bgr = _random_bg_bgr(rng)
    bg_image = _background(rng, backgrounds, long_side)

    holder = "none"
    n_cards = 1
    in_frame = np.ones(4, dtype=bool)

    if kind == "two":
        art1 = _card_at(pool.sample(rng), int(long_side * 0.62))
        art2 = _card_at(pool.sample(rng), int(long_side * 0.62))
        image, quad = _two_card_scene(rng, art1, art2, canvas, bg_image, bg_bgr)
        n_cards = 2
    elif kind == "slab":
        card = _card_at(pool.sample(rng), int(long_side * 0.55))
        scene = synth.place_in_slab(
            card,
            grader=GRADERS[int(rng.integers(0, len(GRADERS)))],
            pitch_deg=float(rng.uniform(-8.0, 8.0)),
            roll_deg=float(rng.uniform(-15.0, 15.0)),
            glare=bool(rng.random() < 0.5),
            focal_px=float(rng.uniform(1400.0, 2600.0)),
            canvas=canvas,
            bg_bgr=bg_bgr,
            bg_image=bg_image,
            seed=int(rng.integers(0, 1 << 30)),
        )
        image, quad = scene.image, scene.quad
        holder = "slab"
    else:
        if kind in ("sleeve", "toploader", "cut"):
            holder = "sleeve" if kind == "sleeve" else "toploader" if kind == "toploader" else str(
                HOLDERS[int(rng.integers(0, len(HOLDERS)))]
            )
        card = _card_at(pool.sample(rng), int(long_side * rng.uniform(0.55, 0.80)))
        scene: Scene = synth.place(
            card,
            canvas=canvas,
            bg_bgr=bg_bgr,
            angle_deg=float(rng.uniform(-20.0, 20.0)),
            tilt=float(rng.uniform(-0.06, 0.06)),
            holder=holder if holder in synth._HOLDER_MM else "none",
            seed=int(rng.integers(0, 1 << 30)),
            bg_image=bg_image,
        )
        image, quad = scene.image, scene.quad
        if kind == "cut":
            image, quad, in_frame = _crop_cut(image, quad, rng)
            if bool(in_frame.all()):
                in_frame[int(np.argmin(quad[:, 0] + quad[:, 1]))] = False

    image = _photometric(image, rng)
    return CornerSample(
        image=image,
        quad=np.asarray(quad, dtype=np.float32).reshape(4, 2),
        holder=holder,
        n_cards=n_cards,
        in_frame=np.asarray(in_frame, dtype=bool),
    )


def write_shards(
    out_dir: Path,
    n: int,
    seed: int,
    pool: ArtPool,
    backgrounds: list[np.ndarray],
    shard_size: int = 500,
) -> list[Path]:
    """Write ``n`` samples as JPEG-bearing ``.npz`` shards; shard ``k`` is seeded ``seed + k``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    remaining = int(n)
    shard = 0
    while remaining > 0:
        count = min(int(shard_size), remaining)
        rng = np.random.default_rng(seed + shard)
        images: list[np.ndarray] = []
        quads: list[np.ndarray] = []
        holders: list[str] = []
        n_cards: list[int] = []
        in_frame: list[np.ndarray] = []
        for _ in range(count):
            sample = render_sample(rng, pool, backgrounds)
            ok, encoded = cv2.imencode(".jpg", sample.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                continue
            images.append(encoded.reshape(-1))
            quads.append(sample.quad)
            holders.append(sample.holder)
            n_cards.append(sample.n_cards)
            in_frame.append(sample.in_frame)
        path = out_dir / f"shard-{shard:05d}.npz"
        payload = {
            f"img_{i}": encoded for i, encoded in enumerate(images)
        }
        payload.update(
            quad=np.stack(quads).astype(np.float32),
            holder=np.asarray(holders, dtype="U16"),
            n_cards=np.asarray(n_cards, dtype=np.int16),
            in_frame=np.stack(in_frame).astype(bool),
            n=np.asarray([len(images)], dtype=np.int64),
        )
        np.savez_compressed(path, **payload)
        paths.append(path)
        remaining -= count
        shard += 1
    return paths


def read_shards(paths: list[Path]) -> Iterator[CornerSample]:
    """Yield every sample from the given shards, in shard then image order."""
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            count = int(data["n"][0])
            for i in range(count):
                image = cv2.imdecode(np.asarray(data[f"img_{i}"], dtype=np.uint8), cv2.IMREAD_COLOR)
                yield CornerSample(
                    image=image,
                    quad=np.asarray(data["quad"][i], dtype=np.float32).reshape(4, 2),
                    holder=str(data["holder"][i]),
                    n_cards=int(data["n_cards"][i]),
                    in_frame=np.asarray(data["in_frame"][i], dtype=bool),
                )


def pseudo_label_rows(
    measured: pd.DataFrame, exclude_photo_ids: set[str], quality_min: float
) -> pd.DataFrame:
    """Real photos whose existing registration is good enough to train on.

    Keeps ``register_quality >= quality_min``, method ``rules``/``direct``, and an
    ``identity_score`` at least the median of the rows already passing those two tests.
    Benchmark ids are excluded (the benchmark is never trained on).
    """
    columns = ["photo_id", "local_path", "quad", "holder"]
    if measured is None or len(measured) == 0:
        return pd.DataFrame({column: pd.Series(dtype=object) for column in columns})
    frame = measured.copy()
    if (
        "register_quality" not in frame.columns
        or "identity_score" not in frame.columns
        or "quad" not in frame.columns
    ):
        return pd.DataFrame({column: pd.Series(dtype=object) for column in columns})
    quality = pd.to_numeric(frame["register_quality"], errors="coerce").fillna(-1.0)
    method = frame.get("register_method", pd.Series([None] * len(frame))).astype(object)
    identity = pd.to_numeric(frame["identity_score"], errors="coerce")
    keep = quality >= float(quality_min)
    keep &= method.isin(["rules", "direct"])
    keep &= ~frame["photo_id"].astype(str).isin({str(p) for p in exclude_photo_ids})
    if not keep.any():
        return pd.DataFrame({column: pd.Series(dtype=object) for column in columns})
    median = float(identity[keep].median())
    keep &= identity >= median
    out = frame.loc[keep, columns].reset_index(drop=True)
    return out


def _dilate(quad: np.ndarray, frac: float) -> np.ndarray:
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    centre = q.mean(axis=0)
    return (centre + (q - centre) * (1.0 + frac)).astype(np.float32)


def background_crops(
    img: np.ndarray, quad: np.ndarray, n: int, size: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """``n`` square crops whose box does not touch the card quad dilated by 5 %."""
    h, w = img.shape[:2]
    size = int(min(size, h, w))
    if size <= 0:
        return []
    safe = _dilate(quad, 0.05)
    crops: list[np.ndarray] = []
    for _ in range(int(n)):
        for _attempt in range(200):
            x0 = int(rng.integers(0, max(1, w - size + 1)))
            y0 = int(rng.integers(0, max(1, h - size + 1)))
            box = np.array(
                [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size]],
                dtype=np.float32,
            )
            overlap, _ = cv2.intersectConvexConvex(box, safe)
            if overlap <= 1e-6:
                crops.append(img[y0:y0 + size, x0:x0 + size].copy())
                break
    return crops


def make_pool(settings: Settings) -> ArtPool:
    """The pool the CLI uses: every pristine reference plus the back reference."""
    return ArtPool.from_dirs(settings.pristine_dir, settings.back_reference_path)


def backgrounds_from_pseudo(
    pseudo: pd.DataFrame, settings: Settings, rng: np.random.Generator, per_photo: int = 4, size: int = 512
) -> list[np.ndarray]:
    """Non-card crops from the pseudo-labelled real photos (at most ``per_photo`` each)."""
    out: list[np.ndarray] = []
    for row in pseudo.to_dict("records"):
        local_path = row.get("local_path")
        if not isinstance(local_path, str) or not Path(local_path).exists():
            continue
        data = np.fromfile(local_path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None or row.get("quad") is None:
            continue
        quad = np.asarray(row["quad"], dtype=np.float32).reshape(4, 2)
        out.extend(background_crops(image, quad, per_photo, size, rng))
    return out
