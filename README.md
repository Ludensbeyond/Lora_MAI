# LoRA and AltLoRA on two small instruction models

Group project for **99.512 Mathematics for AI** (SUTD). The study asks what a rank-\(r\) update costs, in parameters, memory, and held-out loss, compared with updating every weight. The eight runs already finished. The numbers to cite are in `results/benchmark_overview.csv`.

## What was trained

Eight Kaggle runs, 18–20 Nov 2026. Each run is one model and one dataset. Inside a run the same split is scored four ways.

| Method | What is trained |
|---|---|
| `base` | Nothing. The pretrained model is only evaluated. |
| `full` | Every backbone weight, in fp32, with AdamW. |
| `lora` | Rank-32 factors on `q_proj`, `k_proj`, `v_proj`, and `o_proj`. Both factors get a gradient every step. |
| `altlora` | The same factors, but even steps update only the right factor and odd steps update only the left factor. |

The forward pass for both adapter methods is the usual low-rank update

\[
h = W_0 x + \frac{\alpha}{r} B A x
\]

with \(W_0\) frozen. AltLoRA still multiplies by both factors on every step. On even steps the backward pass writes a gradient for \(A\) only (PEFT’s `lora_A`, shape \(r \times d_{\text{in}}\)). On odd steps it writes a gradient for \(B\) only (`lora_B`, shape \(d_{\text{out}} \times r\)). `AlternatingAdamW` in `code/math-for-ai-updated.ipynb` skips the inactive factor, so its Adam moments stay put. The `optimizer_name` field in `result.json` still says `adamw_torch` for AltLoRA. That field copies the config string. The trainer was given `AlternatingAdamW`. The AltLoRA rows also report `inactive_gradient_violations: 0`.

Shared settings: 5 epochs, seed 42, 2 GPUs, micro-batch 32, no gradient accumulation, so the effective batch is 64. Prompts are capped at 128 tokens and answers at 64. Rank is 32 and dropout is 0.05. Checkpoints were not saved.

The two models do not share a learning rate or a LoRA scale.

| Model | Adapter learning rate | Alpha | Warmup | Full fine-tune learning rate |
|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | `2e-4` | 64 | 0.10 | `2e-5` |
| Qwen2.5-0.5B-Instruct | `5e-5` | 32 | 0.05 | `2e-5` |

SmolLM2’s backbone has 134,515,008 parameters. LoRA trains 3,686,400 of them. AltLoRA’s even step trains 2,211,840 and its odd step trains 1,474,560. Qwen LoRA trains 4,325,376 parameters, split 2,752,512 / 1,572,864 across the two phases.

## The four datasets

Both models use the same files. They are in `data/`, once each. The zip had copied `train.jsonl`, `val.jsonl`, and `test.jsonl` into every method folder and into both model runs.

| Dataset | Train / val / test | How the split was made |
|---|---:|---|
| Alpaca | 97,556 / 12,196 / 12,194 | Random split of the Kaggle export `thedevastator/alpaca-instructions-word-level-classification`. 13 unlabeled rows were dropped. This is larger than the original 52k Stanford Alpaca set. |
| Dolly | 12,010 / 1,498 / 1,503 | Random split of the 15,011-row Databricks Dolly file. |
| GSM8K | 6,726 / 747 / 1,319 | Official test kept as test. The official train file was split into train and validation. Gold answers are the final number only, and the prompt says “Give only the final numerical answer.” |
| SAMSum | 14,638 / 814 / 819 | Official test kept. 93 train prompts and 4 validation prompts that also appeared in the test set were removed. One unlabeled train row was dropped. |

## What the runs show

The compact table is `results/benchmark_overview.csv`. Each run also has its own `benchmark_summary.csv`, `effective_config.json`, and `test_loss_comparison.png`.

SmolLM2 finished all four methods. Qwen finished base, LoRA, and AltLoRA. All four Qwen full fine-tunes died with CUDA out of memory on a 14.56 GiB T4: full fine-tuning stores the 0.5B model in fp32, and the batch of 32 did not fit. LoRA on that model peaked at about 11.8 GiB on each GPU.

Where both methods finished, LoRA stayed close to full fine-tuning and used less memory. On SmolLM2 Alpaca the summed peak allocated memory was 7.86 GiB for LoRA and 11.83 GiB for full fine-tuning. Training time was in the same range whenever full fine-tuning fit. AltLoRA was a little worse than LoRA on test loss for most of these sets, and a little slower.

Cite test loss for every dataset. Also cite token F1 and ROUGE-L for Alpaca, Dolly, and SAMSum, and numeric exact-match for GSM8K. Exact string match is about 3–4% on Alpaca because those answers are long. That percentage is a poor summary of the run.

These numbers compare a rank-32 adapter with full fine-tuning on four short instruction tasks. They do not say that rank 32 was required, and the Smol and Qwen adapters were not trained with the same learning rate.

## Layout

```
code/math-for-ai-updated.ipynb   the benchmark; writes its worker script when run
ui/                   archived results as a plain HTML page
local_runs/           new runs from this machine (not committed)
data/                 one train/val/test split per dataset
experiments/          eight runs; predictions, learning curves, GPU samples, result.json
results/              one row per model, dataset, and method
docs/summary.md       Week 12 draft. Names are still blank.
```

A run looks like this:

```
experiments/smoll_alpaca/
  config.json
  huggingface_repos.json
  results_preview.png
  run_20261118_090738/
    benchmark_summary.csv
    effective_config.json
    selected_job_plan.csv
    test_loss_comparison.png
    HuggingFaceTB_SmolLM2-135M-Instruct/
      learning_curves.png
      base/  full/  lora/  altlora/
```

Each method folder holds `result.json`, `training.log`, `generation_predictions.csv`, and, for the trained methods, the learning curve, GPU samples, and profiler notes. The split files used to be copied beside those. They now live only under `data/`.

## What to run

`experiments/` is the archived Kaggle output. A new clone does not need it in order to train. Training reads `data/` and writes a new run to `local_runs/`, which is gitignored.

The notebook is `code/math-for-ai-updated.ipynb`. It finds the repo from the kernel's working directory, including a parent folder, and it installs the same stack on every machine from `requirements.txt`. Use Python 3.10, 3.11, or 3.12. Python 3.13 and 3.14 are outside the range this stack supports. The GPU must be NVIDIA, with a driver that supports CUDA 12.6.

From the repo folder:

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install ipykernel
```

On Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate` before installing the kernel. Pick that environment as the notebook kernel, then run the cells from Step 0 downward. Step 1 installs the CUDA 12.6 build of PyTorch when the kernel cannot see a GPU. Restart the kernel after that and start again at Step 0.

Step 0 chooses the jobs. The default is SmolLM2-135M on SAMSum, full fine-tuning only: 1 job. LoRA and AltLoRA are selected by adding them to `SELECTED_METHODS`. The archived table used both models and all four datasets, which is 32 jobs. The global batch stays 64 on one GPU or on two: fewer examples pass through the GPU at once, and the gradients are accumulated. A GPU count that does not divide 64 stops before training, so the batch does not silently change. The first run also downloads the selected pretrained model from Hugging Face.

This notebook keeps prompts at 1024 tokens and answers at 512. The archived runs used 128 and 64, so a new run is not a replay of `experiments/`. It also writes a model ZIP for each finished method. Those files are large. If every micro-batch runs out of memory, that job is recorded as failed and the next one starts. Qwen full fine-tuning needs about 8 GiB before activations.

Open `ui/index.html` for the archived table. It is plain HTML, CSS, and JavaScript, with the CSV copied into `ui/data.js`, so it opens from the folder without a server or a UI library.

## Course deadlines still open

The Week 12 summary needs the four names and a checkable contribution for each person. The Week 13 talk is about 20 minutes, and there is no slide deck for these eight runs yet.
