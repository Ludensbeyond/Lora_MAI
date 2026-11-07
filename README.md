# LoRA: the mathematics of low-rank fine-tuning

Group project for **99.512 Mathematics for AI** (SUTD). Four people. The study compares full fine-tuning with LoRA on SmolLM2-360M-Instruct, and treats the comparison as a linear-algebra and gradient question: a dense weight update versus a rank-\(r\) product \(BA\).

## What the course still needs

| Deliverable | When | Status in this repo |
|---|---|---|
| Group of 3–5, emailed to the instructor | Week 3 | Confirm this was sent |
| Topic | Week 5 | Chosen: LoRA on SmolLM2 |
| Written summary: title, introduction, each person’s contribution | Week 12 (30 Nov–4 Dec 2026) | Draft in `docs/summary.md`. Names are still blank. |
| Presentation, about 20 minutes | Week 13 Class 1 (week of 7–11 Dec 2026) | 10-slide deck, paced for about 8 minutes. Slides 8–10 use an earlier run. |

## Result to cite

Official run: `run_20261023_095033_9610b0`, from the last completed execution of the notebook. Strided LoRA was off.

| Model | Trainable parameters | Peak allocated memory (sum of 2 GPUs) | Training time | Held-out accuracy |
|---|---:|---:|---:|---:|
| Base (not trained) | — | — | — | 0 / 1,758 |
| Full fine-tuning | 361.8M | 16.28 GB | 37.6 min | 1,754 / 1,758 (99.77%) |
| LoRA (rank 32) | 6.55M | 2.28 GB | 36.0 min | 1,750 / 1,758 (99.54%) |

Read `results/README.md` before editing the slides. The PowerPoint still reports an earlier run in which LoRA took 38 min 54 sec and scored 1,748 / 1,758.

## Repository layout

```
data/            17,576 deciphering examples (every 3-letter string)
notebook/        Kaggle notebook that trains and scores the models
presentation/    Current talk. Update it from results/ before Week 13.
results/         Official tables, plus a note on the earlier slide numbers
docs/summary.md  Week 12 summary draft
```

The original screenshots and the course briefing stayed in the parent `Group Project` folder. They are working notes, not files to present.

## The task in one paragraph

Each row is `{"instruction": "Decipher 240226", "output": "The text is XBZ"}`. The six digits are three letter positions, 01 = A through 26 = Z, so 24 02 26 is X, B, Z. The file contains every combination exactly once. The notebook keeps 10% for testing (1,758 examples, seed 42) and trains for 5 epochs. A prediction counts as correct when the generated text contains exactly one standalone 3-letter answer and that answer matches the reference. The base model scores 0 because it has not learned this code.

## How the notebook runs

`notebook/lorat.ipynb` is a Kaggle notebook. It expects two T4 GPUs and this dataset path:

```
/kaggle/input/lorads/decipher_dataset_all_combinations_shuffled.jsonl
```

Upload `data/decipher_dataset_all_combinations_shuffled.jsonl` as that Kaggle dataset, then run the notebook there. The first cell installs a pinned Transformers 4.x and PEFT stack, writes a worker script, and trains whichever of these switches is true: `CHECK_FULL`, `CHECK_LORA`, `CHECK_STRIDED_LORA`. `CHECK_BASE` only evaluates the pretrained model. The run in `results/` used full fine-tuning, LoRA, and the base evaluation.

LoRA settings in that run: rank 32, alpha 64, dropout 0.05, learning rate `2e-4`, applied to `q_proj`, `k_proj`, `v_proj`, and `o_proj`. Full fine-tuning used learning rate `2e-5`. Both used effective batch size 32.

## Before the presentation

1. Put the four names and the real contributions into `docs/summary.md`.
2. Point slides 8–10 at the table in `results/README.md`.
3. Add the minutes needed to reach 20: a small numerical example of \(BA\), the gradients of \(A\) and \(B\), a few raw model answers, and the limits of this cipher task.
4. Leave strided LoRA out unless someone trains it and can explain the checkerboard update. The implementation is in the notebook, and the official run did not execute it.
