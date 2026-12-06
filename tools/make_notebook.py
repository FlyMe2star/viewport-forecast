"""Regenerate colab/run_all.ipynb from code (keeps the notebook diff-able).

Edit the `cells` list, run `python tools/make_notebook.py`, commit colab/run_all.ipynb and push.
Every cell gets a stable id, so a link can jump straight to it: <COLAB>#scrollTo=stage3 (a '## Stage 3' heading)
or <COLAB>#scrollTo=stage3a (a code cell whose first line is '# 3a ...'). Running this script prints the links.
Each experiment gets a '## Stage N - ...' heading and code cells whose first line is '# N<letter> ...'.
"""
import json
import re
from pathlib import Path

REPO = "https://github.com/FlyMe2star/viewport-forecast.git"
COLAB = REPO.replace("https://github.com/", "https://colab.research.google.com/github/").removesuffix(".git") + \
    "/blob/main/colab/run_all.ipynb"
SHORT = "vpf"  # Drive folder: results at MyDrive/vpf/results
PKG_CHECK = "vpf"  # extend with model packages once they are used, e.g. "vpf, chronos"
FILTER = "grep -v -E 'Loading weights|UserWarning|FutureWarning|warnings.warn|it/s]'"  # hide progress-bar noise

cells = [
    ("md", "# viewport-forecast - run experiments on Colab\n"
           "Runtime -> Change runtime type -> **A100 GPU**. Run cells 1-5 once per session; every experiment cell "
           "uses `--resume`, so after a real runtime reset just re-run 1-5 and the experiment cell. If only the "
           "browser disconnected (output keeps streaming after reconnect), do NOT re-run anything.\n\n"
           "Scripts run as subprocesses (`!python ...`), so pinned packages take effect without restarting the runtime."),
    ("code", "# 1. mount Drive (results live here)\nfrom google.colab import drive\ndrive.mount('/content/drive')"),
    ("code", "# 2. get / update the code from GitHub (re-run this cell to pull new commits)\n"
             f"REPO = '{REPO}'\nBRANCH = 'main'\n"
             "import os\n"
             "if not os.path.isdir('/content/repo/.git'):\n"
             "    !git clone -q -b {BRANCH} {REPO} /content/repo\n"
             "else:\n"
             "    !git -C /content/repo fetch -q origin && git -C /content/repo reset -q --hard origin/{BRANCH}\n"
             "%cd /content/repo\n"
             "!git log --oneline -3"),
    ("code", "# 3. install pinned dependencies (requirements.txt has no torch: keep Colab's CUDA build)\n"
             "!pip install -q -r requirements.txt && pip install -q -e . --no-deps\n"
             "# uninstall Colab-preinstalled packages that conflict, e.g. (reference project): !pip uninstall -y -q torchao"),
    ("code", "# 4. GPU check\n!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv\n"
             f"!python -c \"import {PKG_CHECK}; import torch; print('torch', torch.__version__, 'cuda', "
             "torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')\""),
    ("code", "# 5. data and results directories on Drive\n"
             "import os\n"
             f"os.environ['VPF_DATA_DIR'] = '/content/drive/MyDrive/{SHORT}/data'\n"
             f"os.environ['RESULTS_DIR'] = '/content/drive/MyDrive/{SHORT}/results'\n"
             "os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'\n"
             "os.makedirs(os.environ['VPF_DATA_DIR'], exist_ok=True)\n"
             "os.makedirs(os.environ['RESULTS_DIR'], exist_ok=True)\n"
             "print('VPF_DATA_DIR:', os.environ['VPF_DATA_DIR'])\n"
             "print('RESULTS_DIR:', os.environ['RESULTS_DIR'])"),
    ("md", "## Stage 0 - Data Prep, Unit Tests & Baseline Smoke Test (CPU ok)"),
    ("code", "# 0a unit tests (seconds; no data or model weights)\n!python -m pytest -q"),
    ("code", "# 0b dataset acquisition & preprocessing to Drive\n"
             "!python scripts/prepare_datasets.py --dataset all --data-dir \"$VPF_DATA_DIR\"\n"
             "!ls -lh \"$VPF_DATA_DIR\"/*/meta/manifest.json \"$VPF_DATA_DIR\"/*/splits/"),
    ("code", "# 0c quick smoke test (exp0_baselines --quick)\n"
             "!python scripts/exp0_baselines.py --quick --resume --run-name colab_quick\n"
             "!python scripts/exp0_baselines.py --quick --summary-only --run-name colab_quick"),
    ("code", "# 0d full S0 baseline evaluation (exp0_baselines)\n"
             "!python scripts/exp0_baselines.py --resume --run-name main\n"
             "!python scripts/exp0_baselines.py --summary-only --run-name main\n"
             "!grep -E 'ERROR|FAILED|Traceback' \"$RESULTS_DIR/exp0_baselines/main/log.txt\" | tail -10 || true\n"
             "!wc -l \"$RESULTS_DIR/exp0_baselines/main/metrics.jsonl\" && ls -l \"$RESULTS_DIR/exp0_baselines/main/done.marker\""),
    # Add one '## Stage N - ...' heading per experiment, then code cells starting '# N<letter> ...', always with
    # --resume; run a --quick cell before the full run, e.g.
    # ("md", "## Stage 1 - Exp1 ..."),
    # ("code", f"# 1a quick\n!python scripts/exp1_xxx.py --quick --resume --run-name colab_quick 2>&1 | {FILTER}"),
    # ("code", f"# 1b full\n!python scripts/exp1_xxx.py --resume --run-name main 2>&1 | {FILTER}\n"
    #          "!grep -E 'FAILED|crashed|Traceback' $RESULTS_DIR/exp1/main/log.txt | tail -5"),
]

def cell_ids(cells: list[tuple[str, str]]) -> list[str]:
    """'stage<N>' for a '## Stage N' heading, 'stage<N><x>' for a code cell starting '# <N><x> ...',
    else 'stage<N>-<k>' ('setup-<k>' before the first stage)."""
    ids, stage, k = [], None, 0
    for kind, src in cells:
        m = re.match(r"## Stage (\d+)", src) if kind == "md" else None
        if m:
            stage, k = m.group(1), 0
            ids.append(f"stage{stage}")
            continue
        k += 1
        m = re.match(r"# (\d+[a-z])\b", src) if kind == "code" else None
        ids.append(f"stage{m.group(1)}" if m else (f"stage{stage}-{k}" if stage else f"setup-{k}"))
    assert len(set(ids)) == len(ids), "duplicate cell ids"
    return ids


nb = {"cells": [], "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 5}
ids = cell_ids(cells)
for (kind, src), cid in zip(cells, ids):
    c = {"cell_type": "markdown" if kind == "md" else "code", "id": cid, "metadata": {"id": cid}, "source": src}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    nb["cells"].append(c)
out = Path(__file__).resolve().parents[1] / "colab" / "run_all.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(out)
print("direct links:")
for cid in ids:
    if re.fullmatch(r"stage\d+[a-z]?", cid):
        print(f"  {cid:9s} {COLAB}#scrollTo={cid}")
