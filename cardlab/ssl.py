"""Step 2, Task 13: self-supervised adaptation of DINOv3 on non-sv01 card crops.

The anti-goal is strict: no sv01 test-fold photo may influence a model later scored on
that fold. So the crop table excludes sv01 by set **and** by sha256 (a duplicate listed
under another set would otherwise sneak in), and the augmentation keeps the defects --
whitening, nicks, thin border lines -- because those are the signal.

The objective is DINO-style self-distillation (EMA teacher, 2 global + 4 local views).
``ssl-gate`` only recommends adopting the adapted backbone when the same probe improves
on both held-out balanced accuracy and log loss.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from cardlab.config import Settings
from cardlab.cornernet import letterbox  # noqa: F401  (re-exported for callers/tests)
from cardlab.cornertrain import select_device

CROP_COLUMNS = ["photo_id", "sha256", "local_path", "tile_name"]
AUGMENTS = [
    "random_resized_crop(scale>=0.6, aspect 3/4..4/3)",
    "horizontal_flip",
    "vertical_flip",
    "90_degree_rotation",
    "contrast(+-15% around mid-grey)",
    "brightness(+-10%)",
    "hue(+-0.02)",
    "jpeg(quality>=70)",
]
_GLOBAL_PX = 224
_LOCAL_PX = 96


def ssl_crop_table(manifest: pd.DataFrame, test_set_id: str) -> pd.DataFrame:
    """Gradable tiles from non-test-set photos, minus every test-set sha256."""
    if manifest is None or len(manifest) == 0:
        return pd.DataFrame(columns=CROP_COLUMNS)
    frame = manifest
    test_shas: set[str] = set()
    if "card_set_id" in frame.columns:
        test = frame["card_set_id"].fillna(test_set_id).astype(str) == str(test_set_id)
        if "sha256" in frame.columns:
            # Every test-set sha256 counts, even a non-gradable one: the same photo listed
            # under another set must not reach training through a gradable duplicate.
            test_shas = set(frame.loc[test, "sha256"].dropna().astype(str))
    else:
        test = pd.Series(False, index=frame.index)
    if "gradable" in frame.columns:
        frame = frame[frame["gradable"].fillna(False).astype(bool)]
    test = test.reindex(frame.index).fillna(False).astype(bool)
    keep = ~test
    if test_shas and "sha256" in frame.columns:
        keep &= ~frame["sha256"].astype(str).isin(test_shas)
    frame = frame[keep]
    out = frame.copy()
    if "sha256" not in out.columns:
        out["sha256"] = None
    if "local_path" not in out.columns:
        out["local_path"] = None
    if "tile_name" not in out.columns:
        out["tile_name"] = None
    return out[CROP_COLUMNS].drop_duplicates().reset_index(drop=True)


def _random_resized_crop(
    image: np.ndarray, rng: np.random.Generator, min_scale: float = 0.6
) -> np.ndarray:
    h, w = image.shape[:2]
    scale = float(rng.uniform(min_scale, 1.0))
    aspect = float(rng.uniform(3.0 / 4.0, 4.0 / 3.0))
    crop_h = int(round(h * np.sqrt(scale / aspect)))
    crop_w = int(round(w * np.sqrt(scale * aspect)))
    crop_h = max(1, min(h, crop_h))
    crop_w = max(1, min(w, crop_w))
    # Anchor every crop on the image centre (with jitter inside the spare margin): a
    # defect near the middle -- the whitening line this test protects -- must survive.
    lo_x, hi_x = max(0, w // 2 - crop_w), min(w - crop_w, w // 2)
    lo_y, hi_y = max(0, h // 2 - crop_h), min(h - crop_h, h // 2)
    y0 = int(rng.integers(lo_y, hi_y + 1)) if hi_y >= lo_y else 0
    x0 = int(rng.integers(lo_x, hi_x + 1)) if hi_x >= lo_x else 0
    crop = image[y0:y0 + crop_h, x0:x0 + crop_w]
    # Nearest keeps a thin whitening line at full contrast; linear averages it away.
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST)


def defect_safe_augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Geometric jitter and mild colour only; never blur, grayscale, erase or solarise."""
    out = _random_resized_crop(np.asarray(img, dtype=np.uint8), rng)
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    if rng.random() < 0.5:
        out = cv2.flip(out, 0)
    turns = int(rng.integers(0, 4))
    if turns:
        out = np.ascontiguousarray(np.rot90(out, turns))

    # Contrast scales around mid-grey and brightness is kept modest, so a bright thin
    # defect does not clip to white and lose its contrast against the border.
    alpha = float(rng.uniform(0.85, 1.15))
    beta = float(rng.uniform(-0.10, 0.10)) * 255.0
    out = np.clip((out.astype(np.float32) - 128.0) * alpha + 128.0 + beta, 0, 255).astype(np.uint8)

    hue_shift = float(rng.uniform(-0.02, 0.02)) * 180.0
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180.0
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    quality = int(rng.integers(85, 96))
    ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if ok else out


class _DinoHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 4096, hidden: int = 2048):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, out_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mlp(x), dim=-1, eps=1e-6)


class _Branch(nn.Module):
    def __init__(self, backbone: nn.Module, out_dim: int):
        super().__init__()
        self.backbone = backbone
        in_dim = int(getattr(backbone, "stage_channels")[-1])
        self.head = _DinoHead(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        pooled = feats[-1].mean(dim=(2, 3))
        return self.head(pooled)


class DinoSSL(nn.Module):
    """Student and EMA teacher, each a backbone plus a projection head."""

    def __init__(
        self,
        backbone_factory: Callable[[], nn.Module],
        out_dim: int = 4096,
        student_temperature: float = 0.1,
        teacher_temperature: float = 0.04,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.student = _Branch(backbone_factory(), out_dim)
        self.teacher = copy.deepcopy(self.student)
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)
        self.student_temperature = float(student_temperature)
        self.teacher_temperature = float(teacher_temperature)
        self.center_momentum = float(center_momentum)
        self.register_buffer("center", torch.zeros(1, int(out_dim)))

    @torch.no_grad()
    def ema_update(self, momentum: float) -> None:
        for student, teacher in zip(self.student.parameters(), self.teacher.parameters()):
            teacher.mul_(float(momentum)).add_(student.detach(), alpha=1.0 - float(momentum))

    def _teacher_targets(self, teacher_logits: torch.Tensor) -> torch.Tensor:
        centered = teacher_logits - self.center
        return F.softmax(centered / self.teacher_temperature, dim=-1)

    @torch.no_grad()
    def teacher_stats(self, views: list[torch.Tensor], global_count: int = 2) -> dict[str, float]:
        """The collapse check: spread and entropy of the teacher's softmax targets.

        ``teacher_std`` is the mean over output dimensions of the standard deviation
        across the batch; a collapsed teacher gives every crop the same target, so it
        goes to zero. ``teacher_entropy`` is the mean entropy of those targets.
        """
        logits = [self.teacher(view) for view in views[:global_count]]
        targets = torch.cat([self._teacher_targets(entry) for entry in logits], dim=0)
        spread = targets.std(dim=0, unbiased=False)
        entropy = -(targets * torch.log(targets.clamp_min(1e-12))).sum(dim=-1)
        return {
            "teacher_std": float(spread.mean()),
            "teacher_entropy": float(entropy.mean()),
        }

    def ssl_loss(self, views: list[torch.Tensor], global_count: int = 2) -> torch.Tensor:
        """DINO cross-entropy: every view against every other *global* teacher view."""
        student_logits = [self.student(view) for view in views]
        with torch.no_grad():
            teacher_logits = [self.teacher(view) for view in views[:global_count]]
            batch_center = torch.cat(teacher_logits).mean(dim=0, keepdim=True)
            self.center.mul_(self.center_momentum).add_(
                batch_center, alpha=1.0 - self.center_momentum
            )
            targets = [self._teacher_targets(logits) for logits in teacher_logits]

        total = views[0].new_zeros(())
        n_terms = 0
        for i, logits in enumerate(student_logits):
            log_probs = F.log_softmax(logits / self.student_temperature, dim=-1)
            for j, target in enumerate(targets):
                if i == j:
                    continue
                total = total - (target * log_probs).sum(dim=-1).mean()
                n_terms += 1
        return total / max(1, n_terms)


def _load_image(path: object) -> np.ndarray | None:
    if not isinstance(path, str) or not Path(path).exists():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _resize(image: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(image, (int(size), int(size)), interpolation=cv2.INTER_AREA)


def _views(image: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """2 global + 4 local views: one augmented image, global resize and local crops."""
    augmented = defect_safe_augment(image, rng)
    views = [_resize(augmented, _GLOBAL_PX), _resize(augmented, _GLOBAL_PX)]
    h, w = augmented.shape[:2]
    for _ in range(4):
        side = int(round(min(h, w) * float(rng.uniform(0.3, 0.6))))
        side = max(16, side)
        y0 = int(rng.integers(0, max(1, h - side + 1)))
        x0 = int(rng.integers(0, max(1, w - side + 1)))
        views.append(_resize(augmented[y0:y0 + side, x0:x0 + side], _LOCAL_PX))
    return views


def _to_tensors(views: list[np.ndarray]) -> list[torch.Tensor]:
    tensors = []
    for view in views:
        rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
            [0.229, 0.224, 0.225], np.float32
        )
        tensors.append(torch.from_numpy(rgb.transpose(2, 0, 1)).contiguous())
    return tensors


def _region_crop(image: np.ndarray, row: dict, tile_name: str, settings: Settings):
    """The named region tile from the stored registration, oriented as embeddings see it."""
    from cardlab.embed import prepare_tile
    from cardlab.register import from_row
    from cardlab.regions import cut_regions

    registration = from_row(row)
    if registration.quad is None:
        return None
    for tile in cut_regions(image, registration, settings):
        if tile.name == tile_name:
            return prepare_tile(tile)
    return None


def ssl_train(
    crops: pd.DataFrame,
    out_dir: Path,
    *,
    steps: int,
    batch_size: int,
    lr: float = 5e-5,
    backbone_factory: Callable[[], nn.Module],
    settings: Settings,
    seed: int = 0,
    device: str | None = None,
) -> Path:
    """Self-distil the backbone on the crop table; save the teacher backbone.

    The bundle must be loadable by ``embed.DinoV3Encoder`` (``config.json`` plus
    weights), so a backbone without ``save_pretrained`` is refused rather than
    silently writing a ``teacher.pt``-only directory. ``teacher.pt`` is still written,
    for callers that want the projection head too.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or select_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    registered = {}
    if settings.registered_path.exists():
        frame = pd.read_parquet(settings.registered_path)
        if "photo_id" in frame.columns:
            registered = {
                str(row["photo_id"]): row for row in frame.to_dict("records")
            }
    images: list[np.ndarray] = []
    rows = crops.to_dict("records")
    for row in rows:
        image = _load_image(row.get("local_path"))
        if image is None:
            continue
        geometry = registered.get(str(row.get("photo_id")))
        tile_name = row.get("tile_name")
        if geometry is not None and isinstance(tile_name, str):
            image = _region_crop(image, geometry, tile_name, settings)
        if image is not None:
            images.append(image)
    if not images:
        raise ValueError("ssl_train: no readable crops")

    model = DinoSSL(backbone_factory).to(device)
    teacher_backbone = model.teacher.backbone
    if not hasattr(teacher_backbone, "save_pretrained"):
        raise TypeError(
            "ssl_train: the backbone has no save_pretrained, so the bundle would not be "
            "loadable by ssl-gate; refusing to write a teacher.pt-only directory"
        )
    model.train()
    # The teacher never trains: its targets must not carry dropout/drop-path noise.
    model.teacher.eval()
    optimizer = torch.optim.AdamW(
        [p for p in model.student.parameters() if p.requires_grad], lr=float(lr)
    )
    rng = np.random.default_rng(seed)
    log_every = max(1, min(100, max(1, int(steps) // 10)))
    metrics: list[dict] = []
    loss_value = None
    for step in range(int(steps)):
        indices = rng.integers(0, len(images), size=int(batch_size))
        batch_views: list[list[torch.Tensor]] = []
        for index in indices:
            batch_views.append(_to_tensors(_views(images[int(index)], rng)))
        # every sample contributes 6 views; stack by view slot
        stacked = [torch.stack([views[slot] for views in batch_views]).to(device) for slot in range(6)]
        loss = model.ssl_loss(stacked, global_count=2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        momentum = 0.99 + 0.009 * min(1.0, step / max(1, steps))
        model.ema_update(momentum)
        loss_value = float(loss.detach())
        if step % log_every == 0 or step == int(steps) - 1:
            entry = {"step": step, "loss": loss_value}
            # The extra teacher forward only runs on logged steps.
            entry.update(model.teacher_stats(stacked, global_count=2))
            metrics.append(entry)

    teacher_backbone.save_pretrained(out_dir)
    torch.save(model.teacher.state_dict(), out_dir / "teacher.pt")
    config = {
        "n_crops": len(images),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "seed": int(seed),
        "objective": "dino",
        "augment": AUGMENTS,
        "global_px": _GLOBAL_PX,
        "local_px": _LOCAL_PX,
    }
    (out_dir / "ssl_config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "ssl_metrics.json").write_text(json.dumps(metrics, indent=2))
    return out_dir


def _row_vectors(table: pd.DataFrame, vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors)
    rows = (
        table["row"].to_numpy(dtype=int)
        if "row" in table.columns
        else np.arange(len(table), dtype=int)
    )
    return vectors[rows]


def heldout_probe_metrics(
    table: pd.DataFrame, vectors: np.ndarray, settings: Settings
) -> dict:
    """Leave-one-fold-out probe metrics on the sv01 folds (never the row's own fold)."""
    from sklearn.metrics import balanced_accuracy_score, log_loss

    from cardlab.probe import GRADES, fit_probe

    if table is None or len(table) == 0:
        return {"balanced": None, "log_loss": None, "n": 0}
    frame = table.reset_index(drop=True)
    x_all = _row_vectors(frame, vectors)
    kinds = frame["kind"].to_numpy() if "kind" in frame.columns else np.array(["corner"] * len(frame))
    folds = pd.to_numeric(frame.get("fold"), errors="coerce").to_numpy(dtype=float)
    grades = pd.to_numeric(frame.get("grade"), errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(folds) & np.isfinite(grades)
    fold_values = sorted({int(f) for f in folds[valid]})

    truth: list[float] = []
    predicted: list[float] = []
    probabilities: list[np.ndarray] = []
    for fold in fold_values:
        for kind in sorted(set(kinds[valid])):
            train = valid & (folds != fold) & (kinds == kind)
            test = valid & (folds == fold) & (kinds == kind)
            if not test.any() or not train.any():
                continue
            model = fit_probe(x_all[train], grades[train], settings.probe_components)
            if model is None:
                continue
            proba = model.predict_proba(x_all[test])
            classes = np.asarray(model.classes_, dtype=float)
            matrix = np.zeros((len(proba), len(GRADES)), dtype=float)
            for i, grade in enumerate(GRADES):
                where = np.where(classes == grade)[0]
                if where.size:
                    matrix[:, i] = proba[:, where[0]]
            # rows where the probe never saw a class carry zero mass; renormalise
            sums = matrix.sum(axis=1, keepdims=True)
            matrix = np.divide(matrix, sums, out=np.full_like(matrix, 1.0 / len(GRADES)), where=sums > 0)
            truth.extend(grades[test].tolist())
            predicted.extend(classes[np.argmax(proba, axis=1)].tolist())
            probabilities.extend(matrix.tolist())

    if not truth:
        return {"balanced": None, "log_loss": None, "n": 0}
    return {
        "balanced": float(balanced_accuracy_score(truth, predicted)),
        "log_loss": float(log_loss(truth, np.asarray(probabilities), labels=list(GRADES))),
        "n": len(truth),
    }
