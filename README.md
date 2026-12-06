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

- Results go to `$RESULTS_DIR/<exp>/<run>/` (default `./results`): `config.json` (config, git commit, environment),
  `metrics.jsonl` (one line per finished sub-task), `cells/*.npz`, `log.txt`, `done.marker`.
- Every experiment script supports `--quick`, `--resume`, `--run-name` and `--summary-only`.
- Figures and tables are generated only from result files by `scripts/make_figures.py` and `scripts/make_tables.py`.
- Datasets are downloaded by scripts into `data/` (git-ignored) or read from Drive; they are never committed.

## Run on Colab

Open [colab/run_all.ipynb](https://colab.research.google.com/github/FlyMe2star/viewport-forecast/blob/main/colab/run_all.ipynb),
run cells 1-5, then the stage cells in order.

## Local checks

```bash
pip install -r requirements.txt && pip install -e . --no-deps
python -m pytest -q
```
