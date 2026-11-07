# Official results

Cite this run in the Week 12 summary and in the Week 13 talk.

| | |
|---|---|
| Run id | `run_20261023_095033_9610b0` |
| Source | Last completed execution of `notebook/lorat.ipynb` |
| Started | 23 Oct 2026, 09:48 UTC |
| Hardware | 2× NVIDIA T4 for training; GPU 0 only for evaluation |
| Methods trained | Full fine-tuning and LoRA. Strided LoRA was switched off. |
| Base model | Evaluated only. It was not fine-tuned. |

The two CSVs in this folder are copied from that run’s printed tables.

## Numbers to use

Training time is wall-clock time for the 5 training epochs. It excludes model loading, saving, and evaluation. Memory is the sum of each GPU’s peak allocated memory.

| Model | Trainable parameters per step | Summed peak allocated memory | Training time | Held-out accuracy | Evaluation time |
|---|---:|---:|---:|---:|---:|
| Base | 0 (not trained) | — | — | 0 / 1,758 (0.00%) | 279.9 s |
| Full fine-tuning | 361,821,120 | 16.28 GB | 37.6 min | 1,754 / 1,758 (99.77%) | 63.7 s |
| LoRA | 6,553,600 | 2.28 GB | 36.0 min | 1,750 / 1,758 (99.54%) | 97.0 s |

Shared training settings: SmolLM2-360M-Instruct, 5 epochs, effective batch size 32 (8 examples per GPU × 2 accumulation steps × 2 GPUs), seed 42, 90/10 split. Full fine-tuning learning rate `2e-5`. LoRA learning rate `2e-4`, rank 32, alpha 64, dropout 0.05, target modules `q_proj`, `k_proj`, `v_proj`, `o_proj`.

## An earlier run is still on the slides

`presentation/LoRA_Mathematics_for_AI_Presentation_results_updated.pptx` reports a different execution:

| | Full fine-tuning | LoRA |
|---|---:|---:|
| Training time | 34 min 54 sec | 38 min 54 sec |
| Held-out correct | 1,753 / 1,758 | 1,748 / 1,758 |
| Evaluation time | 38.5 s | 59.7 s |

Memory (16.28 GB vs 2.28 GB) and parameter counts (361.82M vs 6.55M) match the official run. Time and accuracy do not. Update slides 8–10 before the presentation so the talk uses the table above.

Two screenshots from 23 Oct were left out of this repo. They describe that earlier run, and one of them labels the 4-minute gap as 6.9%. That gap is 11.5% of 34 min 54 sec. The official run does not show LoRA as slower.
