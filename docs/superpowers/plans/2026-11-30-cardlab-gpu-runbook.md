# cardlab: GPU pod runbook (RunPod, RTX 4090)

**Date:** 2026-11-30
**Owner decision (20:00 ET):** rent a GPU for the heavy live steps. Data collection (eBay) stays on the
Mac; everything disk- or GPU-heavy moves to the pod.
**Plans served:** main plan Tasks 6, 11 Step 6 and 13 Step 6; fix-plan Task 2 Step 6; fix-plan Task 4
Steps 6–7; grader-net plan Task 7.

## Rules (in addition to every plan's Global Constraints)

- **No secrets on the pod from the controller.** Never copy `.env`; the pod needs no eBay keys. The
  Hugging Face login (DINOv3 is gated) is typed **by the owner** on the pod. The controller never
  handles, prints or stores a token.
- **Never delete data on the Mac.** The pod gets a copy. The Mac's `../data` stays as it is.
- Every long command runs inside `tmux` on the pod, logs to `~/logs/<step>.log`, and is waited on with
  bounded checks. Nothing runs under a foreground tool timeout.
- Results come back to the Mac (the `models/` bundles, reports and results files) and are recorded in the
  usual results files. The pod is disposable.
- **Stop the pod when a phase is done and nothing is queued.** Billing runs while it is on.

## 0. The owner sets up the pod (about 10 minutes)

1. RunPod account → add credit (about $25 covers everything here with room to spare).
2. Deploy a **Pod** on **Community Cloud** with:
   - GPU **1× RTX 4090**;
   - template **RunPod PyTorch** (CUDA 12.x, Python ≥ 3.11);
   - **≥ 16 vCPU** (the rebuild is CPU-bound);
   - **Volume disk 150 GB**, mounted at `/workspace`;
   - the owner's SSH public key added.
3. In the pod's web terminal, run `huggingface-cli login` and paste a **read** token from an account that
   has accepted the DINOv3 licence. This is the only secret, and the owner types it himself.
4. Give the controller the pod's **SSH command** (from the pod's "Connect" panel), e.g.
   `ssh root@<ip> -p <port> -i ~/.ssh/id_ed25519`.

## 1. Code: push and clone

On the Mac (main checkout): `git push origin cardlab-neural`. The remote is
`github.com/TylerL35/BAC_ML_POKEMON_TEAM`. If the repo is private, the owner adds a deploy key or clones
on the pod himself.

On the pod:
```bash
cd /workspace && git clone -b cardlab-neural https://github.com/TylerL35/BAC_ML_POKEMON_TEAM.git repo
cd repo && python3 -m venv .venv && . .venv/bin/activate
pip install -U pip && pip install -e '.[dev]'
python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # True, RTX 4090
pytest -q 2>&1 | tail -3        # must be green on Linux/CUDA before anything else
```

## 2. Data: copy the Mac's data root to the pod

From the Mac (it resumes if interrupted; run it in its own herdr pane):
```bash
rsync -a --partial --info=progress2 -e "ssh -p <port> -i ~/.ssh/id_ed25519" \
  /Users/tyler_rlwajnb/Desktop/Projects/ML_DataScraper/data/ root@<ip>:/workspace/data/
```
Allow about 2–3 hours for ~20 GB, depending on the Mac's upload speed. On the pod:
`export CARDLAB_DATA_ROOT=/workspace/data`, and add it to `~/.bashrc`.

Check: `splits_frozen.json` exists on the pod with sha256 `aa93a138…` (the value recorded under Task 11).

## 3. Rebuild (main plan Task 11 Step 6) — on the pod

**Call by the owner's assistant (the owner may override):** rebuild **now, with `--corner-net off`**,
because the corner benchmark labels don't exist yet. If the corner network is adopted later, only
`process` → `recenter` → `dataset` are re-run on the pod.
```bash
tmux new -s rebuild
cardlab ingest && cardlab process && cardlab recenter && cardlab dataset 2>&1 | tee ~/logs/rebuild.log
```
Record under Task 11: the 842 rematched listings, labelled physical cards per grade (sv01 vs train-only),
`always9_baseline`, and leak check PASS.

## 4. Corner network (fix-plan Task 2 Step 6; main plan Task 6) — on the pod

```bash
cardlab corner-synth --n 50000
cardlab corner-train --epochs 30                    # fine-tuned (the owner's choice)
cardlab corner-train --epochs 30 --freeze-backbone  # ablation
```
The benchmark and adoption (main plan Task 6 Steps 5–8) wait for `corner/bench.parquet`, which needs the
team's ~300 labels (`cardlab corner-label` page, then `cardlab corner-import`). The import can run on the
Mac; then copy `corner/bench.parquet` to the pod.

## 5. Self-supervised adaptation (main plan Task 13 Step 6) — on the pod, after step 3

```bash
cardlab ssl-train --steps 20000 && cardlab ssl-gate --model-path <the new models/ssl-dinov3-… dir>
```
Record ADOPT / not adopted / COLLAPSED with `teacher_std`.

## 6. GraderNet (grader-net plan Task 7) — on the pod, after steps 3 and 5

```bash
cardlab gn-cache
cardlab train-grader-net --variant A --seeds 0 --max-epochs 2            # smoke: record wall time per fold
cardlab train-grader-net --variant A --seeds 0,1,2 [--ssl-model <dir if ADOPT>]
for v in B C D E F; do cardlab train-grader-net --variant $v --seeds 0; done
cardlab train-grader-net --variant A --other-set-raw
cardlab grader-net-report --runs <all six run dirs> --pictures 12
```
If the smoke run shows more than about 30 GPU-hours in total, stop and tell the owner before the full
runs.

## 7. Bring results home, then stop the pod

```bash
rsync -a -e "ssh -p <port> -i ~/.ssh/id_ed25519" root@<ip>:/workspace/data/cardlab/models/  <mac data root>/cardlab/models/
rsync -a -e "ssh -p <port> -i ~/.ssh/id_ed25519" root@<ip>:/workspace/data/cardlab/dataset/ <mac data root>/cardlab/dataset/
```
**Check free space on the Mac first.** The model bundles are small, but `dataset/` may not be. If the Mac
has under 10 GiB free, bring back only the `models/` bundles, the reports (`*.json`, `*.html`) and the
attention pictures, and leave the rest on the pod volume.

Fill in the results files on the Mac's checkout, commit, then **stop the pod**. Keep the volume only if
another phase is planned within a few days.

## Order and timing

| Step | Where | Waits on | Rough time |
|---|---|---|---|
| 0–1 | owner, then pod | — | 15 min |
| 2 | Mac → pod | 1 | 2–3 h (upload) |
| 3 | pod | 2 | 1–3 h |
| 4 (training) | pod | 2 | 2–4 h; runs in parallel with 3 if the CPU allows |
| 5 | pod | 3 | 2–4 h |
| 6 | pod | 3, 5 | about 10–20 h |
| corner benchmark | pod | the team's labels | 30 min |

Rough total: **about 1–1.5 days** of wall time, and about $10–20 of GPU time. Daily eBay collection keeps
running on the Mac; new data reaches the pod only on a later re-sync and rebuild.

---

## 8. PARALLEL PLAN (owner decision, 2026-11-30 20:07 ET; supersedes the single-pod timing above)

The owner wants results ASAP and chose **parallel GPUs, keeping the full design** (all 6 variants,
3 seeds for A, fine-tuning everywhere). The jobs are independent: each (variant, fold, seed) is its own
model. So parallelism needs no distributed training, only **sharding** plus a **merge**.

### 8.1 Hardware

- One RunPod **Network Volume, 300 GB**, created in a datacenter that shows RTX 4090 availability. All
  pods mount it at `/workspace`, so data is uploaded **once**.
- **Stage 1 (now): 1× RTX 4090 pod** on that volume. It runs steps 1–3 (setup, rsync, rebuild), then
  `gn-cache` and `corner-synth`, then starts the fine-tuned `corner-train`.
- **Stage 2 (once the shard code is merged and `gn-cache` is done): an 8× RTX 4090 pod** on the same
  volume. **Stop the stage-1 pod** once its corner training is done (or move that run to the 8× pod).
- Mixed precision (`--amp`) on CUDA, about 1.5–2× faster, with no change to the design.

### 8.2 Code needed first (one small task; runs on the Mac during the upload, so it adds no delay)

`train-grader-net` gains `--folds 0,3` and `--seeds 1` sharding, writing **partial run dirs**.
`cardlab grader-net-merge --shards DIR… --out DIR` combines them into exactly what an unsharded `run_cv`
would have written: seed-averaged test probs per fold, β re-tuned per fold on the **seed-averaged**
inner-validation probs, the same `oof.parquet` / `oof_raw.parquet` / `history.json`. Each shard must
therefore also save its raw **val** probs.

**The acceptance test:** on the tiny fixtures, sharded (by fold and by seed) then merged equals an
unsharded `run_cv`, with the same oof rows, probs (allclose) and β. Plus `--amp` on CUDA only; the CPU
path is unchanged and tested.

### 8.3 Job layout on the 8× pod (one job per GPU, `CUDA_VISIBLE_DEVICES=<n>`, each in its own tmux window)

A first wave as an example; the controller fills GPUs as they free up (a simple queue file):

| GPU | Job |
|---|---|
| 0–4 | variant A, fold 0–4, seeds 0,1,2 |
| 5 | variant B, all folds |
| 6 | variant C, all folds |
| 7 | SSL (`ssl-train` + `ssl-gate`), then variant D |

The next jobs as GPUs free up: E, F, the refit of A, `--other-set-raw`, and the frozen corner run. Then
`grader-net-merge` for A, and `grader-net-report` across all six runs.

**GraderNet uses frozen DINOv3 for these first full results** (no waiting on SSL). If the SSL gate prints
ADOPT, variant A is re-run with `--ssl-model` as an extra comparison row, not on the critical path.

### 8.4 Estimates (refined by the smoke run: record s/epoch on 1 GPU before launching the wave)

- Total GPU time about 140–280 GPU-hours with AMP, roughly **$125–250** at $0.89/hr per 4090.
- Wall time on 8 GPUs: about **1–1.5 days** after the about 5 h of setup (upload and rebuild).
- If the smoke run projects **more than $300** in total, stop and tell the owner before launching the
  wave.
- A second 8× pod would roughly halve the wall time at the same cost. That's the owner's call.
