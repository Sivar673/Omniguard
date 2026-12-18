# Measuring OmniGuard on a rented GPU (RunPod, beginner guide)

You don't need your own GPU. You rent one by the hour, run one command, download a zip of results,
and shut the machine down. With the defaults it takes about 1.5 to 2 hours on an NVIDIA L40S.
The cost is whatever RunPod shows for an L40S per hour at that moment (check before you start).

## 1. Get an NVIDIA API key (for VILA and Nemotron)

1. Go to https://build.nvidia.com and sign in (or create a free NVIDIA account).
2. Open any model page, for example search for **VILA**, and click **Get API Key**.
3. Copy the key. It starts with `nvapi-`. Keep it private.

The hosted endpoints have rate limits. The script retries when it gets rate-limited, so a slow
stretch in the log is normal.

## 2. Get a GitHub token so the pod can download your private repo

1. On GitHub: **Settings → Developer settings → Personal access tokens → Fine-grained tokens →
   Generate new token**.
2. Repository access: **Only select repositories → Sivar673/Omniguard**.
3. Permissions: **Contents → Read-only**. Generate and copy the token (`github_pat_...`).

(If you make the repo public, you can skip this and clone without a token.)

## 3. Rent the GPU

1. Create an account at https://www.runpod.io and add credit (Billing).
2. Go to **Pods → Deploy**.
3. Pick **L40S** as the GPU, 1 GPU.
4. Template: a **PyTorch** template (for example "RunPod PyTorch 2.x"). It already has Python, CUDA and PyTorch.
5. Click **Edit template** and set **Container disk to 50 GB** and **Volume disk to 50 GB**.
6. Deploy. Wait until the pod shows as running, then click **Connect → Start Web Terminal → Connect to Web Terminal**
   (or open **Jupyter Lab → Terminal**).

## 4. Run it

Paste these lines into the terminal, with your two keys filled in:

```bash
export NVIDIA_API_KEY=nvapi-PASTE_YOURS
cd /workspace
git clone https://Sivar673:github_pat_PASTE_YOURS@github.com/Sivar673/Omniguard.git
cd Omniguard
nohup bash scripts/runpod/run_all.sh > run.out 2>&1 &
tail -f run.out
```

`nohup ... &` keeps it running even if the browser tab closes. To watch it again later, open a
terminal and run `tail -f /workspace/Omniguard/run.out`. Press Ctrl+C to stop watching (the run keeps going).

The log shows steps `0/8` to `8/8`. The first check makes one tiny call to VILA and Nemotron. If the key is wrong,
it stops right there, before you've spent much.

## 5. Get the results

When the log says `=== done ===`:

1. Open **Jupyter Lab** from the pod's Connect menu, browse to `Omniguard/outputs/`, right-click
   **omniguard_results.zip → Download**.
2. Send that zip back in the project thread. It contains `RESULTS.md`, every raw JSON, sample
   Nemotron incident briefings and the full log, so the numbers can be committed to the repo.

## 6. Stop paying

In RunPod, **Stop** and then **Terminate** the pod. A stopped pod with a volume still costs a little for storage.

## If something goes wrong

- **`NVIDIA_API_KEY is not set`**: run the `export NVIDIA_API_KEY=...` line again in the same terminal, then rerun.
- **`No working model found`**: the key is wrong, or none of the known model IDs is available to your account. The log lists every model it tried.
  You can still measure everything else with `SKIP_NIM=1 bash scripts/runpod/run_all.sh`.
- **Out of GPU memory during training**: rerun with `BATCH=16`.
- **Want it faster or cheaper**: `EPOCHS=30 BENCH_SECONDS=90 bash scripts/runpod/run_all.sh`.
- **Rerun after training finished once**: `SKIP_TRAIN=1 bash scripts/runpod/run_all.sh` reuses the weights.

## What about Omniverse?

Omniverse/Isaac Sim does not run on these pods, so by default the fine-tuned model is trained on real data plus
the OpenCV low-light/occlusion augmenter only, and `RESULTS.md` says so. If you later generate scenes with
`tools/omniverse/generate_scenes.py` on a machine that has Isaac Sim, convert them with
`tools/omniverse/replicator_to_yolo.py` and pass the folder in: `OMNIVERSE_DIR=/workspace/omniverse_yolo bash scripts/runpod/run_all.sh`.
