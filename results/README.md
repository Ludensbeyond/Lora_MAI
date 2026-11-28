# Benchmark overview

`benchmark_overview.csv` has one row for each of the 32 jobs (2 models × 4 datasets × 4 methods). Four of those rows are failures: every Qwen full fine-tune ran out of GPU memory. The other 28 finished.

The per-run files with the full profiler columns are `experiments/<model>_<dataset>/<run_id>/benchmark_summary.csv`.

Read the repository `README.md` before quoting a number. Exact string match is the wrong headline for Alpaca, Dolly, and SAMSum. GSM8K’s headline score is `generation_numeric_exact_percent`.
