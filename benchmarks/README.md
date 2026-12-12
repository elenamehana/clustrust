Benchmark Results

• benchmark_tune_raw.csv, benchmark_tune_summary.csv, and profiles_tune/: Tuning run (50 datasets per scenario, seeds 1000–1049, --null both) used to select the default z k-selection rule.
• benchmark_report_raw.csv, report_recomputed.csv, and profiles_report/: Held-out evaluation run (100 datasets per scenario, seeds 2000–2099, --null both) reported in the manuscript.
• archive/: Initial 10-dataset --null gaussian run showing that a Gaussian-only null flags uniform noise as structured (10/10), motivating --null both.
Note: The verdict and best_k columns stored inside benchmark_tune_raw.csv and benchmark_report_raw.csv were generated using the legacy lowest-PAC rule. Run python benchmarks/recompute_report.py (or benchmarks/compare_rules.py) against the saved profiles_* folders to reproduce the current z-rule verdicts and preferred k selections (stored in report_recomputed.csv).