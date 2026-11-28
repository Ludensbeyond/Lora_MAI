# Project summary

**Course:** 99.512 Mathematics for AI
**Due:** Week 12 (30 Nov–4 Dec 2026). Email this summary to the instructor.
**Presentation:** Week 13 Class 1, the week of 7–11 Dec 2026, about 20 minutes.

Replace the bracketed fields before sending.

## Title

LoRA and alternating low-rank updates: parameters, memory, and held-out loss on two small instruction models

## Introduction

Full fine-tuning replaces a pretrained weight \(W_0\) with \(W_0 + \Delta W\), so the gradient and Adam’s two moments are the same size as \(W_0\). LoRA freezes \(W_0\) and learns a rank-\(r\) change

\[
h = W_0 x + \frac{\alpha}{r} B A x.
\]

Only \(A\) (\(r \times d_{\text{in}}\)) and \(B\) (\(d_{\text{out}} \times r\)) are trainable. AltLoRA uses that same forward pass, then alternates the update: even steps train \(A\) and odd steps train \(B\). The inactive factor gets a zero gradient, and its Adam moments are left unchanged.

We measured this on SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct. The datasets are Alpaca (97,556 / 12,196 / 12,194), Dolly (12,010 / 1,498 / 1,503), GSM8K (6,726 / 747 / 1,319, official test held out), and SAMSum (14,638 / 814 / 819, official test held out). Both models saw the same split of each dataset. Training was 5 epochs at effective batch size 64 on 2 GPUs, with rank 32 adapters on the attention projections. SmolLM2 adapters used learning rate `2e-4` and alpha 64. Qwen adapters used learning rate `5e-5` and alpha 32. Full fine-tuning used `2e-5` for both. The loss is next-token cross-entropy on the answer tokens.

SmolLM2’s backbone has 134,515,008 parameters. LoRA trained 3,686,400 of them. On Alpaca, summed peak allocated memory was 7.86 GiB for LoRA and 11.83 GiB for full fine-tuning, with test losses 0.679 and 0.649. The pretrained model’s test loss was 1.262. Across Dolly, GSM8K, and SAMSum the same pattern holds: LoRA stayed close to full fine-tuning where full fine-tuning finished, and AltLoRA was a little worse than LoRA. Qwen full fine-tuning did not finish. At batch size 32 in fp32 it ran out of memory on a 14.56 GiB T4 in all four datasets. Qwen LoRA and AltLoRA did finish.

The comparison is about a rank-32 update on these four tasks. It does not show that a smaller rank would have failed, and the two models were not trained with the same adapter learning rate. Exact string match is a weak score for Alpaca, Dolly, and SAMSum, because the answers are sentences. GSM8K is scored by the final number. The tables are in `results/benchmark_overview.csv`.

Reference: Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, and Chen, “LoRA: Low-Rank Adaptation of Large Language Models,” arXiv:2106.09685, ICLR 2022.

## Contributions

### [Name, student ID]

[What this person did. Name the files, slides, derivations, or runs.]

### [Name, student ID]

[What this person did.]

### [Name, student ID]

[What this person did.]

### [Name, student ID]

[What this person did.]
