# Shared splits

These are the train, validation, and test files used by both models. Each method folder used to carry its own copy. The copies were identical, including across SmolLM2 and Qwen, so one copy is kept here.

`dataset_info.json` records the Kaggle source, the split sizes, and the seed (42). GSM8K and SAMSum keep their official test sets. Alpaca and Dolly are random splits. SAMSum dropped 93 train prompts and 4 validation prompts that also appeared in the test set.

A clone has to include this folder. `code/math-for-ai-updated.ipynb` trains on these files and does not look in `experiments/`.
