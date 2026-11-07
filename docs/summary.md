# Project summary

**Course:** 99.512 Mathematics for AI  
**Due:** Week 12 (30 Nov–4 Dec 2026). Email this summary to the instructor.  
**Presentation:** Week 13 Class 1, the week of 7–11 Dec 2026, about 20 minutes.

Replace the bracketed fields before sending. Keep the contribution sections specific: name the files, slides, derivations, or runs each person actually produced.

## Title

LoRA: the mathematics of low-rank fine-tuning, measured on SmolLM2-360M

## Introduction

Full fine-tuning updates every weight of a pretrained model. For a layer with weight \(W_0\), that means forming a gradient the same size as \(W_0\), and storing Adam’s first and second moments for every entry.

LoRA leaves \(W_0\) frozen and learns a low-rank change instead:

\[
h = W_0 x + \frac{\alpha}{r} B A x
\]

\(A\) and \(B\) are the only trainable matrices in that layer, and the rank \(r\) is much smaller than the layer dimensions. The training loss is next-token cross-entropy on the answer tokens. Backpropagation updates \(A\) and \(B\); it does not update \(W_0\).

We compared this with full fine-tuning on SmolLM2-360M-Instruct. The task is a complete lookup: every 3-letter string from `AAA` to `ZZZ` is written as a 6-digit code (`Decipher 240226` means `XBZ`, because 24 = X, 02 = B, 26 = Z). The file has \(26^3 = 17{,}576\) rows. A 90/10 split with seed 42 holds out 1,758 examples.

On the run recorded in `results/`, LoRA trained 6,553,600 parameters instead of 361,821,120. Summed peak allocated GPU memory was 2.28 GB instead of 16.28 GB. Held-out accuracy was 1,750 / 1,758 for LoRA and 1,754 / 1,758 for full fine-tuning. The pretrained base model scored 0 / 1,758. Training took 36.0 minutes for LoRA and 37.6 minutes for full fine-tuning on 2× T4 GPUs. Details, and the reason the current slides still show an earlier run, are in `results/README.md`.

The task is a deterministic code over a finite set, so both trained models can essentially solve it. The comparison shows that a rank-32 update can match full fine-tuning on this task while storing far fewer gradients and optimizer states. It does not show that LoRA matches full fine-tuning on harder language tasks, or that fewer trainable parameters guarantee a shorter training time.

Reference: Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, and Chen, “LoRA: Low-Rank Adaptation of Large Language Models,” arXiv:2106.09685, ICLR 2022.

## Contributions

Write these in the first person or as a group, and make each one checkable against the repo.

### [Name, student ID]

[What this person did. Example: derived the parameter count \(r(d_{\text{in}} + d_{\text{out}})\) and the gradients of \(A\) and \(B\); owns slides 2–5.]

### [Name, student ID]

[What this person did. Example: set up the SmolLM2 training run, the 90/10 split, and the answer scorer; owns the notebook.]

### [Name, student ID]

[What this person did. Example: checked the held-out table, separated the 23 Oct runs, and updated the results slides.]

### [Name, student ID]

[What this person did. Example: drafted this summary, timed the 20-minute talk, and wrote the limitations.]

## Still open before Week 13

- Fill in the four contribution sections with real names and real work.
- Rebuild slides 8–10 from `results/heldout_accuracy.csv` and `results/training_gpu_usage.csv`.
- Extend the talk from about 8 minutes to about 20 minutes: one small numerical example, the gradient derivation, two or three generated answers, and the limitations above.
- Decide whether alternating strided LoRA stays out of the talk. The code is in `notebook/lorat.ipynb`, and this run did not train it.
