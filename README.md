# viewport-forecast

Viewport prediction for 360-degree video. Head motion is forecast from its own history, and the video content of the
coming frames (for example saliency) is treated as information that is already known when the forecast is made.

## Layout

```text
src/vpf/        Package: data loading, models, metrics, plotting (io_utils, latex, plot_utils + paper.mplstyle)
scripts/        expN_*.py experiment entry points, make_figures.py, make_tables.py
tests/          pytest; tests that load model weights are marked `model` and skipped by default
tools/          make_notebook.py regenerates colab/run_all.ipynb
colab/          run_all.ipynb (generated; do not edit by hand)
docs/           Protocols and data notes
```

## Conventions

- Datasets live under `$VPF_DATA_DIR/<dataset>/` (default `./data`, git-ignored) and are prepared by `scripts/prepare_datasets.py`; they are never committed.
- Results go to `$RESULTS_DIR/<exp>/<run>/` (default `./results`): `config.json` (config, git commit, environment),
  `metrics.jsonl` (one line per finished sub-task), `cells/*.npz`, `log.txt`, `done.marker`.
- Every experiment script supports `--quick`, `--resume`, `--run-name` and `--summary-only`.
- Stage S0/S1/S2 protocol details and asset provenance are documented in [docs/protocol_s0.md](docs/protocol_s0.md), [docs/protocol_s1.md](docs/protocol_s1.md), [docs/protocol_s2.md](docs/protocol_s2.md), [docs/protocol_b2_baselines.md](docs/protocol_b2_baselines.md), [docs/protocol_b2_horizon_blend.md](docs/protocol_b2_horizon_blend.md), and [docs/data_licenses.md](docs/data_licenses.md).
- Saliency maps (`GT_Sal`) are built and cached under `$VPF_DATA_DIR/<dataset>/saliency/` via `scripts/prepare_saliency.py`.
- Figures and tables are generated only from result files by `scripts/make_figures.py` and `scripts/make_tables.py`.

## Run on Colab

Open [colab/run_all.ipynb](https://colab.research.google.com/github/FlyMe2star/viewport-forecast/blob/main/colab/run_all.ipynb),
run cells 1-5, then the stage cells in order.
Drive I/O uses `rclone` only: upload `rclone.conf` to `/content/rclone.conf` (never committed to git) before running Cell 1.

## Local checks

```bash
pip install -r requirements.txt && pip install -e . --no-deps
python -m pytest -q
python scripts/prepare_datasets.py --dataset all
python scripts/prepare_saliency.py --dataset all --signal gt_sal --quick
python scripts/exp0_baselines.py --quick --run-name local_quick
python scripts/exp1_zeroshot.py --quick --models mock_static --run-name local_quick
python scripts/exp1_content_cf.py --quick --models mock_cov,sal_only_peak1 --run-name local_quick
python scripts/exp2_fusion.py --mode val_cal --quick --models mock_static --coord xyz_renorm --m-history 5 --s1-zeroshot-dir results/exp1_zeroshot/local_quick --run-name local_quick
python scripts/exp_b2_baselines.py --mode val_cal --quick --family cpu --s1-zeroshot-dir results/exp1_zeroshot/local_quick --run-name local_quick
python scripts/exp_b2_horizon_blend.py --mode val_cal --quick --datasets david_mmsys18 --s0-run-dirs david_mmsys18=results/exp0_baselines/local_quick --s1-zeroshot-dirs david_mmsys18=results/exp1_zeroshot/local_quick --b2-baselines-dirs david_mmsys18=results/exp_b2_baselines/local_quick --run-name local_quick
```
