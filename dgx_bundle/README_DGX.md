# Phase 5B — DGX A100 Raw-Signal SOTA Training Runbook

Standalone, zero-Syncthing-dependency Docker bundle for training:
1. `SleepPPGNet_Causal_BVP` (`decision_delay_sec=0`, raw 64 Hz BVP)
2. `SleepPPGNet_Causal_BVP_ACC` (`decision_delay_sec=0`, raw 64 Hz BVP + 3-axis ACC)
3. `STFT_UNet_BVP_ACC` (`decision_delay_sec=whole_night`, 2D STFT Spectrogram U-Net)

> **Security**: Never store SSH passwords, tokens, or `.env` files in the repo or copy them to the DGX. Use `ssh-copy-id` or interactive SSH prompts. Remote folders use strict `chmod 700`.

---

## Step 1 — (Optional) Passwordless SSH Key Setup
```bash
ssh-copy-id adithyam25-27@172.18.33.4
```

## Step 2 — Create Strict Private Remote Folders (`chmod 700`) & Push Bundle + Data
From your local workstation inside `CODE_DIR`:
```bash
cd /data/shenoy_workspace/Syncthing/Code/SleepEnergyMO
chmod +x dgx_bundle/dgx_sync.sh dgx_bundle/run_dgx.sh

./dgx_bundle/dgx_sync.sh init_remote
./dgx_bundle/dgx_sync.sh push_code
./dgx_bundle/dgx_sync.sh push_data
```

## Step 3 — SSH to DGX, Verify SHA256 & Pin **ONLY** an Idle GPU/MIG Slice
```bash
ssh adithyam25-27@172.18.33.4

# Verify raw tensor integrity
cd /home/adithyam25-27/SleepEnergyMO/data
sha256sum -c dreamt_raw_64hz_f16.npz.sha256

# Inspect shared GPUs/MIG slices and pick an IDLE device ONLY
nvidia-smi
nvidia-smi -L
```
Set `GPU_ID` to an **idle** GPU index or MIG UUID from `nvidia-smi -L` (never grab a busy slice!):
```bash
export GPU_ID=<IDLE_GPU_INDEX_OR_MIG_UUID>
```

Check available PyTorch Docker image (fallback if `25.04-py3` is absent):
```bash
docker images | grep -i pytorch
```

## Step 4 — Launch inside `tmux` (Detached-Safe Live Monitoring)
```bash
tmux new -s sleep5b

docker run --rm -it \
  --gpus "device=${GPU_ID}" \
  --net=host \
  --dns 8.8.8.8 --dns 172.18.61.222 \
  --ipc=host \
  -v /home/adithyam25-27/SleepEnergyMO:/workspace/SleepEnergyMO \
  nvcr.io/nvidia/pytorch:25.04-py3 \
  bash /workspace/SleepEnergyMO/code/dgx_bundle/run_dgx.sh
```
*(Fallback note: if DNS resolution fails inside the container, inspect `/etc/resolv.conf` on the DGX host and pass the active nameserver via `--dns`.)*

Detach safely without stopping training: `Ctrl+b` then `d`.
Reattach: `tmux attach -t sleep5b`.
Tail log from another shell:
```bash
tail -f /home/adithyam25-27/SleepEnergyMO/logs/train_raw_sota.log
```

## Step 5 — Pull Results Locally & Mirror Compact Artifacts to `Light_Outputs`
From your local workstation:
```bash
cd /data/shenoy_workspace/Syncthing/Code/SleepEnergyMO
./dgx_bundle/dgx_sync.sh pull_results
./dgx_bundle/dgx_sync.sh mirror_light
```
`mirror_light` copies **only** `oof_preds_dgx.parquet`, `metrics_dgx.json`, and `flops_dgx.json` to:
`/data/shenoy_workspace/Syncthing/Light_Outputs/SleepEnergyMO/dl_baselines/`
(heavy checkpoints stay inside `dgx_results/checkpoints/`).

## Notes
- Automatic resume: if a run is interrupted, re-running `run_dgx.sh` skips any completed `<model>_fold<k>.pt` checkpoints automatically (pass `--force` to retrain).
- Root-container ownership fix: `run_dgx.sh` traps `EXIT` and runs `chown -R $(stat -c '%u:%g' /workspace/SleepEnergyMO) /workspace/SleepEnergyMO/results /workspace/SleepEnergyMO/logs`.
- All hardware energy numbers carry the stamp `"ANALYTICAL ESTIMATE, NOT MEASURED HARDWARE POWER"` (PPK2 board traces remain `PENDING`).
