"""The epoch-end validation pass must be non-fatal: the epoch checkpoint always lands.

A fold's training process grows to ~33.5 GiB over an epoch, and at the epoch boundary
the validation forward pass asked for a little more and raised
``torch.cuda.OutOfMemoryError``. ``_write_epoch_checkpoint`` runs *after* that pass, so
no ``.epoch.pt`` was ever written and five CV folds lost every epoch they had trained.

These tests pin the fix:

- an OOM in the epoch-end validation of epoch 0 is caught: one warning line, that
  epoch's ``val_loss`` is ``nan``, training continues, and the epoch's checkpoint is
  written and later overwritten by the next epoch (``epoch == 1``);
- the normal path is untouched -- the recorded history, best epoch and weights still
  come out exactly as on ``6b43b3b``;
- the ``empty_cache`` that frees the last step's memory is CUDA-only: on CPU the run
  must work while ``torch.cuda.empty_cache`` raises if it is ever called.

Offline only, CPU: ``TinyBackbone``, synthetic 32 px tokens under ``tmp_path``.
"""

import numpy as np
import pytest
import torch

from cardlab import gn_train
from cardlab.cornernet import TinyBackbone
from cardlab.gn_model import VARIANTS
from cardlab.gn_train import train_one
from tests.cardlab.test_gn_resume import (
    bags_5_folds,
    assert_tensors_equal,
    filled_cache,
    weights_digest,
)

#: ``train_one(bags[:11], bags[11:], [], ..., VARIANTS["A"], TinyBackbone, seed=0,
#: max_epochs=2, device="cpu")`` as recorded from ``6b43b3b`` BEFORE the val-safe fix:
#: making the epoch-end validation non-fatal must not move the normal path at all.
RECORDED = {
    "best_epoch": 1,
    "epochs": [0, 1],
    "train_loss": [0.8783025443553925, 0.8624198138713837],
    "val_loss": [1.306395032554394, 1.1950018364413468],
    "val_groups": [12, 13, 14, 15],
    "weights": "51e5944290ecafde619245a3b270135caa4aeea560330dcf55586ef156955992",
}


def run(tmp_path, monkeypatch_predict=None, **kwargs):
    """One two-epoch CPU fold on the tiny fixture, optionally with a patched predict."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    if monkeypatch_predict is not None:
        monkeypatch_predict()
    torch.manual_seed(0)
    return train_one(
        bags[:11], bags[11:], [], cache, VARIANTS["A"], TinyBackbone,
        seed=0, max_epochs=2, device="cpu", **kwargs
    )


# ---------------------------------------------------------------- the OOM


@pytest.mark.parametrize(
    "error",
    [
        torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB"),
        RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"),
    ],
    ids=["OutOfMemoryError", "RuntimeError-out-of-memory"],
)
def test_oom_in_epoch_end_validation_still_writes_the_epoch_checkpoint(
    tmp_path, monkeypatch, error
):
    """An epoch-0 validation OOM is swallowed: epoch 0 is checkpointed and training goes on."""
    real_predict = gn_train._predict_net
    calls = {"n": 0}

    def exploding_predict(net, scored, *args, **kwargs):
        # Without ``resume_from`` the first ``_predict_net`` call of a run is exactly the
        # epoch-0 epoch-end validation; every later one (epoch 1, the final scoring)
        # behaves normally.
        calls["n"] += 1
        if calls["n"] == 1:
            raise error
        return real_predict(net, scored, *args, **kwargs)

    monkeypatch.setattr(gn_train, "_predict_net", exploding_predict)
    path = tmp_path / "folds" / "f0_s0.epoch.pt"
    result = run(tmp_path, checkpoint=path)  # must not raise

    assert path.exists(), "the epoch checkpoint must be written even when the val OOMs"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["epoch"] == 1, "the run must have continued past the failed epoch 0"
    assert_tensors_equal(payload["state_dict"], result.state_dict)

    assert [entry["epoch"] for entry in result.history] == RECORDED["epochs"]
    assert np.isnan(result.history[0]["val_loss"]), "the skipped epoch records val_loss=nan"
    assert np.isfinite(result.history[1]["val_loss"]), "epoch 1 validated normally again"
    # The second epoch improved on nothing (nan is never an improvement), so the returned
    # weights are epoch 1's own: still a complete, loadable model.
    assert result.best_epoch >= 0
    assert len(result.val_groups) == 4


# ---------------------------------------------------------------- the normal path


def test_normal_path_history_and_weights_are_unchanged(tmp_path):
    """Without an OOM the run reproduces the history, best epoch and weights of 6b43b3b."""
    result = run(tmp_path)

    assert result.best_epoch == RECORDED["best_epoch"]
    assert [entry["epoch"] for entry in result.history] == RECORDED["epochs"]
    assert [entry["train_loss"] for entry in result.history] == RECORDED["train_loss"]
    assert [entry["val_loss"] for entry in result.history] == RECORDED["val_loss"]
    assert result.val_groups == RECORDED["val_groups"]
    assert weights_digest(result.state_dict) == RECORDED["weights"]


# ---------------------------------------------------------------- CUDA only


def test_empty_cache_is_cuda_only_and_cpu_oom_is_caught(tmp_path, monkeypatch):
    """On CPU no CUDA call is made, and the out-of-memory spelling is still non-fatal."""
    def forbidden_empty_cache(*args, **kwargs):
        raise AssertionError("torch.cuda.empty_cache must not be called on the CPU path")

    monkeypatch.setattr(torch.cuda, "empty_cache", forbidden_empty_cache)

    # 1. A normal CPU epoch: the CUDA free is a no-op, the numbers are the recorded ones.
    result = run(tmp_path / "normal")
    assert [entry["val_loss"] for entry in result.history] == RECORDED["val_loss"]

    # 2. The older/CPU spelling of the OOM is caught too, still without touching CUDA.
    real_predict = gn_train._predict_net
    calls = {"n": 0}

    def exploding_predict(net, scored, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
        return real_predict(net, scored, *args, **kwargs)

    monkeypatch.setattr(gn_train, "_predict_net", exploding_predict)
    path = tmp_path / "cpu" / "f0_s0.epoch.pt"
    skipped = run(tmp_path / "oom", checkpoint=path)

    assert path.exists()
    assert np.isnan(skipped.history[0]["val_loss"])
    assert [entry["epoch"] for entry in skipped.history] == RECORDED["epochs"]
