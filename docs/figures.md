# Regenerating Stage S3 Draft Figures and Tables

Draft figures and tables are built strictly from saved on-disk result files (`metrics.jsonl`, optional `config.json` / `frozen_spec.json`, and optional `cells/*.npz`) using [`scripts/make_figures.py`](../scripts/make_figures.py) and [`scripts/make_tables.py`](../scripts/make_tables.py). Missing RunDirs are skipped cleanly with a printed notice.

## 1. Sync Results from Drive via `rclone`

Drive transfers use `rclone` only (`gdrive:vpf/results`). To pull all completed runs locally (including `cells/*.npz` for 25-step curves and trace-clustered bootstrap CIs):

```bash
mkdir -p ./results
rclone sync gdrive:vpf/results ./results --fast-list
```

If you only need fast `metrics.jsonl`-level drafts without per-origin cell archives (`cells/*.npz` are optional):

```bash
rclone copy gdrive:vpf/results ./results --exclude "cells/**" --fast-list
```

On Colab, run Cells 1–5 to configure `/root/.config/rclone/rclone.conf` and `RESULTS_DIR=/content/vpf_results`, or run Stage 3 (`#scrollTo=stage3a`) in [colab/run_all.ipynb](../colab/run_all.ipynb).

## 2. Generate Drafts Locally

```bash
export RESULTS_DIR=./results
python scripts/make_figures.py --results-dir "$RESULTS_DIR" --outdir "$RESULTS_DIR/reports/figures"
python scripts/make_tables.py  --results-dir "$RESULTS_DIR" --outdir "$RESULTS_DIR/reports/tables"
```

Both scripts default `--results-dir` to `$RESULTS_DIR` (if set) or `./results`, and accept optional run-name overrides (`--s0-run`, `--s1-val-run`, `--s1-test-run`, `--s1-cf-val-run`, `--s1-cf-test-run`, `--s2-val-run`, `--s2-test-run`).

## 3. Draft Outputs and Source RunDirs

| RunDir under `$RESULTS_DIR` | Figure drafts (`.pdf`, `.png`) | Table drafts (`.md`, `.csv`, `.tex`) |
|---|---|---|
| `exp0_baselines/main` | `fig_s0_baselines` | `table_s0_baselines` |
| `exp1_zeroshot/val_grid` | `fig_s1_val_grid` | `table_s1_val_grid` |
| `exp1_zeroshot/test_frozen` | `fig_s1_test_frozen` | `table_s1_test_frozen` |
| `exp1_content_cf/val_dev` | `fig_s1_content_cf_val` | `table_s1_content_cf_val` |
| `exp1_content_cf/test_frozen` | `fig_s1_content_cf` | `table_s1_content_cf` |
| `exp2_fusion/val_cal` (+ `exp1_content_cf/val_dev` Saliency-Only) | `fig_s2_val_calibration` | `table_s2_val_calibration` |
| `exp2_fusion/test_frozen` (+ `exp1_content_cf/test_frozen` Saliency-Only) | `fig_s2_fusion_comparison`, `fig_s2_ablations_cf`, `fig_s2_latency` | `table_s2_fusion`, `table_s2_ablations`, `table_s2_latency` |

- Figures use the shared style ([`src/vpf/paper.mplstyle`](../src/vpf/paper.mplstyle) and [`src/vpf/plot_utils.py`](../src/vpf/plot_utils.py)) and fail if any visible text is below 6 pt or dual y-axes appear.
- Tables are written in Markdown (`.md`), CSV (`.csv`), and booktabs LaTeX (`.tex`) via [`src/vpf/latex.py`](../src/vpf/latex.py).
