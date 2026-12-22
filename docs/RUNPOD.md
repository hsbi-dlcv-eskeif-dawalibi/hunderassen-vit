# Training on RunPod

Step-by-step guide to run all experiments (stations 1–3) on a rented GPU at
[RunPod](https://console.runpod.io). Afterwards you fetch the results as a small
archive to your own machine.

> **In short:** start a pod with an RTX 4090 and a 60 GB volume → clone the repo to `/workspace/hunderassen-vit` →
> `bash scripts/runpod.sh` → after a few hours download `results_bundle_*.tar.gz` → **stop the pod**.

---

## 1. Create the pod

In the console under **Pods → Deploy**:

| Setting | Recommendation | Why |
|---|---|---|
| **GPU** | **RTX 4090 (24 GB)** | enough memory for ViT-B/16 and CLIP ViT-B/16, cheap. Alternatives: RTX A5000/A6000, L40S |
| Cloud | Community Cloud (cheaper) or Secure Cloud | both work |
| **Template** | **RunPod PyTorch 2.8** (`runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`) or newer | PyTorch with CUDA is already installed |
| Container Disk | 20 GB | system, packages |
| **Volume Disk** | **60 GB**, mounted at `/workspace` | dataset, models, runs. Survives stopping the pod |
| Ports | leave Jupyter (8888) enabled | convenient file download |

Click **Deploy** and wait until the pod shows "Running". Then **Connect → Start Web Terminal**
(or JupyterLab → Terminal).

## 2. Get the code onto the pod

The repository is **public**, so the pod needs no token or login:

```bash
cd /workspace
git clone https://github.com/hsbi-dlcv-eskeif-dawalibi/hunderassen-vit.git
```

> The figures in the repository are stored in Git LFS and are not needed for training.
> A `git lfs pull` is not necessary on the pod.

## 3. Start everything

```bash
cd /workspace/hunderassen-vit
bash scripts/runpod.sh
```

The script
1. installs the project the first time (uses the PyTorch of the template), downloads Oxford-IIIT Pet
   and runs the tests (`scripts/setup.sh`),
2. starts `make all` in a **tmux session**. Training therefore continues when you close the
   browser,
3. writes a log to `logs/`.

**First of all: functional test** (about 15–30 min, checks the complete chain on a tiny subset,
results in `runs_smoke/`):
```bash
bash scripts/runpod.sh smoke
```

**Then a trial run with one seed** (recommended, about 2–4 h):
```bash
bash scripts/runpod.sh all SEEDS=1
```
Afterwards the same without `SEEDS=1`: finished runs are skipped, only seeds 2 and 3 are added.

**Single stations:**
```bash
bash scripts/runpod.sh station1
```

## 4. Watch the progress

```bash
tmux attach -t train          # live output; leave with Ctrl+b, then d
tail -f logs/*.log            # alternatively the log
watch -n 5 nvidia-smi         # GPU utilisation
ls runs/                      # finished runs (one folder with metrics.json per run)
```

## 5. What `make all` does

| Step | Make target | Runs | Result |
|---|---|---|---|
| Dataset + data quality | `data`, `data-report` | – | `results/data_quality/` |
| **Station 1 "Adaptation"** | `ms1`, `ms1-augment`, `ms1-benchmark`, `report-ms1` | ViT-B/16: linear probing, LoRA r4/r8/r16/r8-all, full fine-tuning; ResNet-50; ConvNeXt-T; augmentation none/strong (3 seeds each) | `results/ms1/REPORT.md`, tables, figures |
| **Why above 90 %?** | `why` | ViT-B/16 and ResNet-50 without pretraining (3 seeds each, 30 epochs); ImageNet heads without training; near duplicates; few-shot on frozen features; remaining error | `results/why/REPORT.md` + 5 figures |
| **Why this breed?** | `explain` | Grad-CAM, occlusion, contrastive maps, head focus, deletion test for the teachers and the second CNN (seed 1) | `results/explain/REPORT.md` + figures |
| Summary | `summary` | all | `results/summary.md` (mean ± std per configuration) |
| Archive | `pack` | – | `results_bundle_<date>.tar.gz` (without model weights) |

## 6. Duration and cost (estimate)

| Part | Runs | RTX 4090 |
|---|---|---|
| Station 1 | 30 training runs | about 1 h (RTX 5090: about 30 min) |
| `why` and `explain` | 6 runs without pretraining + analyses | about 20–40 min |
| **Total** | | **about 1.5–3 h** (about a third with `SEEDS=1`) |

At roughly US$0.6–0.8 per hour for an RTX 4090 this costs about **US$1–3** in total, plus
a small fee for the volume as long as it exists. The console shows the current prices.

## 7. Download the results

At the end of `make all` the repo folder contains `results_bundle_<date>.tar.gz` (metrics, reports,
figures, predictions, **no** model weights, typically < 100 MB). Recreate it with `make pack`.

- **JupyterLab:** file browser → `hunderassen-vit/results_bundle_….tar.gz` → right click → *Download*
- **runpodctl** (preinstalled on the pod):
  ```bash
  runpodctl send results_bundle_*.tar.gz      # shows a code
  ```
  On the Mac (`brew install runpod/runpodctl/runpodctl`):
  ```bash
  runpodctl receive <code>
  ```

Unpack locally in the repository:
```bash
tar -xzf results_bundle_*.tar.gz
```
`runs/` stays local (it is in `.gitignore`); only `results/` and the figures that go into the
paper are committed.

## 8. Stop the pod (important!)

- **Stop:** the GPU is released, no more GPU costs. The volume (`/workspace`) is kept,
  you can continue later (`bash scripts/runpod.sh` skips finished runs).
- **Terminate:** deletes the pod **and the volume**. Only do this once the result archive
  has been downloaded.

The trained models are in `runs/` on the volume. Delete the volume only when everything is finished.

## 9. Problems

| Problem | Solution |
|---|---|
| Figures in `results/` are small text files (`version https://git-lfs…`) | Git LFS is missing on the pod: `apt-get install -y git-lfs && git lfs install && git lfs pull`. Otherwise placeholders instead of PNGs end up in the result archive |
| `CUDA out of memory` | `bash scripts/runpod.sh all SEEDS=1` with a smaller batch size: in the config `training.batch_size: 16` |
| `DataLoader worker … killed` / `Bus error` (not enough shared memory) | `ANIMAL_NUM_WORKERS=2 bash scripts/runpod.sh` |
| Model download slow / rate limit | only once; afterwards the models are in `/workspace/.cache/huggingface` |
| tmux session "train" already running | `tmux attach -t train` or end it: `tmux kill-session -t train` |
| Pod was interrupted (Community Cloud) | restart the pod, `cd /workspace/hunderassen-vit && bash scripts/runpod.sh` |
| `git pull` for new code | `cd /workspace/hunderassen-vit && git pull` |
