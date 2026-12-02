"""Task 2: the offline GraderNet bundle — export a trained run, load it for serving.

A bundle (spec §3.2) is the only thing the service needs to grade with GraderNet:

| file | content |
|---|---|
| ``model.pt`` | the full state dict (CPU tensors; the encoder's weights included) |
| ``config.json`` | variant + ``GraderNetConfig``, ``n_measure`` and its column list, input px, ring mm, β, what it was trained on, held-out metrics |
| ``encoder/`` | the Hugging Face ConvNeXt **config only**, so the architecture builds offline |
| ``LICENSE-DINOv3`` | the DINOv3 attribution/notice (redistributing the weights requires it) |

Two layouts are loadable, on purpose: what :func:`export_gradernet` writes, and what
:func:`cardlab.gn_train.refit_final` writes (``final.pt`` + ``config.json``, which is how
the pods ship a model). The encoder is built from a config alone — never from a
pretrained checkpoint — so loading works with ``HF_HUB_OFFLINE=1`` and no token.

β is read from ``config.json`` (never re-tuned here): a refit bundle carries the mean of
the CV folds' β, a fold bundle its own fold's, and a refit run that never saw a fold
carries zeros (the as-trained operating point) — the same rule ``refit_final`` applies.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from cardlab.gn_data import MEASURE_KEEP
from cardlab.gn_model import GraderNet, GraderNetConfig
from cardlab.gn_tiles import INPUT_PX, RING_MM

__all__ = [
    "BUNDLE_CONFIG",
    "ENCODER_DIR",
    "LICENCE_NAME",
    "MODEL_NAME",
    "SHIP_MODEL_NAME",
    "export_gradernet",
    "load_gradernet",
]

#: the config file every bundle carries.
BUNDLE_CONFIG = "config.json"
#: the weights file :func:`export_gradernet` writes.
MODEL_NAME = "model.pt"
#: the weights file ``refit_final`` writes (the pods' ship layout).
SHIP_MODEL_NAME = "final.pt"
#: the HF config-only directory inside a bundle.
ENCODER_DIR = "encoder"
#: the DINOv3 notice copied into every bundle.
LICENCE_NAME = "LICENSE-DINOv3"
#: the ``backbone`` name that means ``cornernet.TinyBackbone`` (tests, smoke runs).
TINY_BACKBONE = "tiny"

#: ``stages.<i>.`` inside a ConvNeXt-like encoder (``model.``/``backbone.model.`` prefix
#: and any wrapper in front are irrelevant: we search, not match).
_STAGE_RE = re.compile(r"stages\.(\d+)\.")
_LAYER_RE = re.compile(r"stages\.(\d+)\.layers\.(\d+)\.")
#: every ConvNeXt block ends in a norm whose weight length *is* the stage's channel
#: count; the two variants spell it ``layer_norm`` (DINOv3) and ``layernorm`` (HF).
_NORM_RE = re.compile(r"stages\.(\d+)\.layers\.\d+\.(?:layer_norm|layernorm)\.weight$")
_ENCODER_PREFIX = "backbone.model."

_DINOv3_NOTICE = """\
DINOv3 encoder weights and architecture
=======================================

This bundle contains weights derived from Meta's DINOv3 model
(facebook/dinov3-convnext-tiny-pretrain-lvd1689m), together with a Hugging Face
`config.json` describing its architecture. They are distributed under the DINOv3
License Agreement; see the model card at
https://huggingface.co/facebook/dinov3-convnext-tiny-pretrain-lvd1689m
for the licence text and its terms. GraderNet's own head weights are the owner's.

The exact licence text is not vendored here (this machine has no copy of it); it must
be fetched from the model card before this bundle is redistributed outside the project.
"""


# ---------------------------------------------------------------- encoder config


def _encoder_state(state_dict: dict) -> dict[str, torch.Tensor]:
    """The encoder's own tensors (``backbone.model.*`` without the prefixes)."""
    prefix = _ENCODER_PREFIX
    if any(key.startswith(prefix) for key in state_dict):
        return {key[len(prefix):]: value for key, value in state_dict.items()
                if key.startswith(prefix)}
    if isinstance(state_dict.get("backbone"), dict):  # a nested state dict
        return dict(state_dict["backbone"])
    return {}


def _convnext_shapes(state: dict) -> dict | None:
    """``{"class", "hidden_sizes", "depths"}`` for a ConvNeXt encoder, else ``None``.

    Both tagged variants appear in this project: a plain Hugging Face ``ConvNextModel``
    (``encoder.stages.<i>.…``, ``tiny_hf``) and Meta's ``DINOv3ConvNextModel``
    (``stages.<i>.…`` under the model itself, the pods' backbone). The stage channels and
    depths come from the weights, so the architecture we build is the one we hold.
    """
    depths: dict[int, int] = {}
    channels: dict[int, int] = {}
    for key, value in state.items():
        match = _LAYER_RE.search(key)
        if match is not None:
            stage, layer = int(match.group(1)), int(match.group(2))
            depths[stage] = max(depths.get(stage, 0), layer + 1)
        norm = _NORM_RE.search(key)
        if norm is not None and hasattr(value, "shape"):
            channels[int(norm.group(1))] = int(value.shape[0])
    if not depths or set(depths) != set(channels):
        return None
    stages = sorted(depths)
    if stages != list(range(len(stages))):
        return None
    config_class = (
        "ConvNextConfig" if any(key.startswith("encoder.stages.") for key in state)
        else "DINOv3ConvNextConfig"
    )
    return {
        "class": config_class,
        "hidden_sizes": [channels[stage] for stage in stages],
        "depths": [depths[stage] for stage in stages],
    }


def _config_from_weights(state: dict):
    """A Hugging Face config built only from the weights' own shapes; ``None`` if unknown.

    ``drop_path_rate`` is identity at eval and ``layer_scale_init_value`` is overwritten
    by the loaded weights, so only the stage geometry has to be right — and it is read
    from the tensors, not guessed.
    """
    shapes = _convnext_shapes(state)
    if shapes is None:
        return None
    import transformers

    config_class = getattr(transformers, shapes["class"])
    return config_class(
        num_channels=3,
        hidden_sizes=shapes["hidden_sizes"],
        depths=shapes["depths"],
    )


def _shapes_match(config, state: dict) -> bool:
    """Whether a HF config's ConvNeXt geometry is the geometry the weights carry."""
    shapes = _convnext_shapes(state)
    if shapes is None:
        return False
    return (
        list(getattr(config, "hidden_sizes", [])) == shapes["hidden_sizes"]
        and list(getattr(config, "depths", [])) == shapes["depths"]
    )


def _encoder_config(bundle_dir: Path, backbone: str, state: dict):
    """The encoder's Hugging Face config: ``encoder/``, else the named model, else the weights.

    A config found by name is only accepted when its stage geometry matches the weights,
    so a bundle whose ``backbone`` field names the wrong model cannot silently build the
    wrong architecture. Nothing here downloads: every lookup is ``local_files_only``.
    """
    from transformers import AutoConfig

    encoder_dir = Path(bundle_dir) / ENCODER_DIR
    if (encoder_dir / "config.json").is_file():
        return AutoConfig.from_pretrained(str(encoder_dir), local_files_only=True)
    if backbone:
        try:
            named = AutoConfig.from_pretrained(str(backbone), local_files_only=True)
        except (OSError, ValueError, EnvironmentError):
            named = None
        if named is not None and _shapes_match(named, state):
            return named
    derived = _config_from_weights(state)
    if derived is None:
        raise RuntimeError(
            f"cannot build the GraderNet encoder for {bundle_dir}: no "
            f"{ENCODER_DIR}/config.json, the recorded backbone {backbone!r} is not in the "
            f"local Hugging Face cache, and the weights are not a ConvNeXt (no "
            f"'stages.<i>.layers.<j>' tensors)"
        )
    return derived


def _build_backbone(bundle_dir: Path, config: dict, state: dict):
    """The encoder for ``state``: ``TinyBackbone`` for the ``"tiny"`` name, else the HF model."""
    backbone = str(config.get("backbone") or "")
    if backbone == TINY_BACKBONE:
        from cardlab.cornernet import TinyBackbone

        return TinyBackbone()
    from transformers import AutoModel

    from cardlab.cornernet import HfBackbone

    hf_config = _encoder_config(bundle_dir, backbone, state)
    # ``from_config`` builds the architecture with random weights; the real ones arrive
    # from ``model.pt`` in the next step, so nothing is ever downloaded here.
    return HfBackbone(AutoModel.from_config(hf_config), trainable=False)


# ---------------------------------------------------------------- export


def _check_out_dir(out_dir: Path) -> None:
    """Refuse a target that already holds something: an export only ever writes."""
    if Path(out_dir).exists() and (not Path(out_dir).is_dir() or any(Path(out_dir).iterdir())):
        raise RuntimeError(
            f"refusing to export into {out_dir}: it exists and is not an empty directory"
        )


def _weights_path(run_dir: Path, *, refit: bool, fold: int | None, seed: int | None) -> Path:
    """The state-dict file to export: a refit's ``final.pt``, or one fold/seed's checkpoint."""
    run_dir = Path(run_dir)
    if refit:
        for name in (SHIP_MODEL_NAME, MODEL_NAME):
            if (run_dir / name).is_file():
                return run_dir / name
        raise RuntimeError(
            f"no {SHIP_MODEL_NAME} in {run_dir}: run `train-grader-net --refit-only` first, "
            f"or export a fold with --fold/--seed"
        )
    if fold is None or seed is None:
        raise RuntimeError("a fold bundle needs both --fold and --seed")
    name = f"f{int(fold)}_s{int(seed)}.pt"
    for directory in (run_dir / "cv" / "folds", run_dir / "folds", run_dir, run_dir / "cv"):
        if (directory / name).is_file():
            return directory / name
    raise RuntimeError(f"no {name} under {run_dir} (looked in cv/folds/, folds/, and the root)")


def _run_config(run_dir: Path) -> dict:
    """The run's own ``config.json`` (``refit_final`` writes one), or ``{}``."""
    run_dir = Path(run_dir)
    for path in (run_dir / BUNDLE_CONFIG, run_dir / "cv" / BUNDLE_CONFIG):
        if path.is_file():
            return json.loads(path.read_text())
    return {}


def _gradernet_config(data: dict) -> GraderNetConfig:
    """A ``GraderNetConfig`` from a ``config.json`` block.

    JSON has no tuples, so ``trainable_stages`` comes back as a list; it is restored to
    the tuple the dataclass declares, so the config compares equal to its ``VARIANTS``
    entry (and is not silently re-labelled ``"custom"``).
    """
    values = dict(data)
    if "trainable_stages" in values:
        values["trainable_stages"] = tuple(int(stage) for stage in values["trainable_stages"])
    return GraderNetConfig(**values)


def _variant_name(cfg: GraderNetConfig) -> str:
    from cardlab.gn_model import VARIANTS

    for name, candidate in VARIANTS.items():
        if candidate == cfg:
            return name
    return "custom"


def _fold_betas(run_dir: Path) -> list[float] | None:
    """``history.json``'s per-fold β, averaged (β9 held at 0); ``None`` when absent."""
    from cardlab.gn_train import _betas_from_history

    for path in (
        Path(run_dir) / "cv" / "history.json",
        Path(run_dir) / "history.json",
        Path(run_dir).parent / "history.json",
    ):
        beta = _betas_from_history(path)
        if beta is not None:
            return [float(value) for value in beta]
    return None


def _fold_beta(run_dir: Path, fold: int) -> list[float] | None:
    """One fold's β from ``history.json`` (``None`` when it is not recorded)."""
    run_dir = Path(run_dir)
    for path in (
        run_dir / "cv" / "history.json",
        run_dir / "history.json",
        run_dir.parent / "history.json",
    ):
        if not path.is_file():
            continue
        beta = json.loads(path.read_text()).get("betas", {}).get(f"f{int(fold)}")
        if beta is not None:
            return [float(beta[0]), 0.0, float(beta[2])]
    return None


def _metrics(report: Path | None) -> dict | None:
    """The CV report's held-out metrics, verbatim, or ``None`` when no report was given."""
    if report is None:
        return None
    report = Path(report)
    if not report.is_file():
        raise RuntimeError(f"--report {report} does not exist")
    return json.loads(report.read_text())


def export_gradernet(
    run_dir: Path,
    out_dir: Path,
    *,
    refit: bool,
    fold: int | None = None,
    seed: int | None = None,
    report: Path | None = None,
    variant: str | None = None,
    backbone: str | None = None,
) -> Path:
    """Export one trained GraderNet to the offline bundle at ``out_dir``; return ``out_dir``.

    ``run_dir`` is a ``train-grader-net`` run directory: ``--refit`` exports the refit's
    ``final.pt``; otherwise ``fold``/``seed`` pick ``folds/f{fold}_s{seed}.pt``. The
    model's config comes from the run's own ``config.json`` when it has one (a refit
    always does); a CV run dir has none, so ``variant`` and ``backbone`` must be given
    then. ``report`` is a JSON file of held-out metrics to record in the bundle.
    ``out_dir`` must be empty or absent.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    if not run_dir.is_dir():
        raise RuntimeError(f"run directory not found: {run_dir}")
    _check_out_dir(out_dir)
    state_path = _weights_path(run_dir, refit=refit, fold=fold, seed=seed)
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f"{state_path} does not hold a state dict")

    run = _run_config(run_dir)
    if run.get("cfg") is not None:
        cfg = _gradernet_config(run["cfg"])
    elif variant is not None:
        from cardlab.gn_model import VARIANTS

        if variant not in VARIANTS:
            raise RuntimeError(f"unknown variant {variant!r}; pick one of {sorted(VARIANTS)}")
        cfg = VARIANTS[variant]
    else:
        raise RuntimeError(
            f"{run_dir} has no config.json; pass --variant (and --backbone) for a CV run dir"
        )
    backbone_name = str(backbone or run.get("backbone") or "")

    if refit and run.get("beta") is not None:
        beta = [float(value) for value in run["beta"]]
    elif refit:
        beta = _fold_betas(run_dir) or [0.0, 0.0, 0.0]
    else:
        beta = _fold_beta(run_dir, int(fold)) or [0.0, 0.0, 0.0]
    metrics = _metrics(report)

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            key: (value.detach().cpu() if torch.is_tensor(value) else value)
            for key, value in state.items()
        },
        out_dir / MODEL_NAME,
    )
    if backbone_name != TINY_BACKBONE:
        hf_config = _encoder_config(run_dir, backbone_name, _encoder_state(state))
        hf_config.save_pretrained(out_dir / ENCODER_DIR)

    config = {
        "variant": str(run.get("variant") or _variant_name(cfg)),
        "cfg": asdict(cfg),
        "n_measure": len(MEASURE_KEEP),
        "measure_columns": list(MEASURE_KEEP),
        "input_px": int(INPUT_PX),
        "ring_mm": float(RING_MM),
        "backbone": backbone_name,
        "beta": beta,
        "source": {
            "kind": "refit" if refit else "fold",
            "fold": None if refit else int(fold),
            "seed": None if refit else int(seed),
            "state": state_path.relative_to(run_dir).as_posix()
            if state_path.is_relative_to(run_dir) else str(state_path),
            "run_dir": str(run_dir),
        },
        "trained_on": {
            key: run[key]
            for key in ("epochs", "trained_epochs", "train_groups", "seeds", "created_at",
                        "train_only", "refit_only")
            if key in run
        },
        "metrics": metrics,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "licence": LICENCE_NAME,
    }
    (out_dir / BUNDLE_CONFIG).write_text(json.dumps(config, indent=2) + "\n")
    (out_dir / LICENCE_NAME).write_text(_DINOv3_NOTICE)
    return out_dir


# ---------------------------------------------------------------- load


def load_gradernet(bundle_dir: Path) -> tuple[GraderNet, dict]:
    """Load a bundle as a CPU, eval-mode :class:`GraderNet`; return ``(net, config)``.

    Both layouts load: ``model.pt`` (an export) and ``final.pt`` (``refit_final``'s run
    directory). The encoder is built from a config alone — ``encoder/``, the named
    backbone in the local Hugging Face cache, or the weights' own shapes — and every
    weight comes from the bundle's state dict, so this never touches the network.
    """
    bundle_dir = Path(bundle_dir)
    if not bundle_dir.is_dir():
        raise RuntimeError(f"GraderNet bundle not found: {bundle_dir}")
    config_path = bundle_dir / BUNDLE_CONFIG
    if not config_path.is_file():
        raise RuntimeError(f"not a GraderNet bundle (no {BUNDLE_CONFIG}): {bundle_dir}")
    config = json.loads(config_path.read_text())
    state_path = next(
        (bundle_dir / name for name in (MODEL_NAME, SHIP_MODEL_NAME)
         if (bundle_dir / name).is_file()),
        None,
    )
    if state_path is None:
        raise RuntimeError(
            f"the GraderNet bundle {bundle_dir} has no {MODEL_NAME} (or {SHIP_MODEL_NAME})"
        )
    if "cfg" not in config:
        raise RuntimeError(
            f"the GraderNet bundle's {BUNDLE_CONFIG} has no 'cfg' block: {config_path}"
        )
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    cfg = _gradernet_config(config["cfg"])
    net = GraderNet(
        _build_backbone(bundle_dir, config, _encoder_state(state)),
        cfg,
        int(config.get("n_measure", len(MEASURE_KEEP))),
    )
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{state_path} does not fit the GraderNet built for {bundle_dir}: {exc}"
        ) from exc
    net.eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    return net, config
