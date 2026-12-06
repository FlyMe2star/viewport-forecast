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
SHORT = "vpf"  # Drive folder: results at gdrive:vpf/results (rclone-only)
PKG_CHECK = "vpf, chronos"
FILTER = "grep -v -E 'Loading weights|UserWarning|FutureWarning|warnings.warn|it/s]'"  # hide progress-bar noise


def _rclone_copy_snippet(src_expr: str, dst_expr: str) -> str:
    return (
        "import os, subprocess\n"
        "if os.environ.get('VPF_SYNC_MODE') != 'rclone':\n"
        "    raise RuntimeError('VPF_SYNC_MODE must be rclone; run Cell 1 first.')\n"
        f"subprocess.check_call(['rclone', 'copy', {src_expr}, {dst_expr}, '--fast-list'])"
    )


cells = [
    ("md", "# viewport-forecast - run experiments on Colab\n"
           "Runtime -> Change runtime type -> **A100 GPU** (L4/T4 fallback supported). Run cells 1-5 once per session; "
           "every experiment cell uses `--resume`, so after a real runtime reset just re-run 1-5 and the experiment cell. "
           "If only the browser disconnected, do NOT re-run anything.\n\n"
           "Drive I/O uses `rclone` only: upload `rclone.conf` to `/content/rclone.conf` before running Cell 1 "
           "(never commit secrets; `gdrive:vpf/...` <-> local SSD `/content/vpf_*`)."),
    ("code", "# 1. setup rclone-only Drive I/O (requires /content/rclone.conf; never commit secrets)\n"
             "import os, shutil, subprocess\n"
             "RCLONE_SRC = '/content/rclone.conf'\n"
             "RCLONE_DST = '/root/.config/rclone/rclone.conf'\n"
             "if not os.path.isfile(RCLONE_SRC):\n"
             "    raise FileNotFoundError(\n"
             "        'Missing /content/rclone.conf. Upload rclone.conf to /content/rclone.conf '\n"
             "        '(never commit secrets) and re-run Cell 1. Drive I/O is rclone-only.'\n"
             "    )\n"
             "if shutil.which('rclone') is None:\n"
             "    subprocess.check_call(['bash', '-lc', 'curl -fsSL https://rclone.org/install.sh | bash'])\n"
             "else:\n"
             "    print('rclone already installed:', shutil.which('rclone'))\n"
             "os.makedirs(os.path.dirname(RCLONE_DST), exist_ok=True)\n"
             "if os.path.exists(RCLONE_DST):\n"
             f"    print('rclone config already present; updating from', RCLONE_SRC, 'for gdrive:{SHORT}')\n"
             "else:\n"
             f"    print('Configured rclone for gdrive:{SHORT}')\n"
             "shutil.copy(RCLONE_SRC, RCLONE_DST)\n"
             "os.chmod(RCLONE_DST, 0o600)\n"
             "os.environ['VPF_DATA_DIR'] = '/content/vpf_data'\n"
             "os.environ['RESULTS_DIR'] = '/content/vpf_results'\n"
             "os.environ['VPF_SYNC_MODE'] = 'rclone'\n"
             "os.makedirs(os.environ['VPF_DATA_DIR'], exist_ok=True)\n"
             "os.makedirs(os.environ['RESULTS_DIR'], exist_ok=True)\n"
             f"sync_res = subprocess.run(['rclone', 'sync', 'gdrive:{SHORT}/data', os.environ['VPF_DATA_DIR'], '--fast-list'])\n"
             "if sync_res.returncode == 3:\n"
             f"    print('Remote gdrive:{SHORT}/data not found yet; starting with empty VPF_DATA_DIR.')\n"
             "elif sync_res.returncode != 0:\n"
             "    raise subprocess.CalledProcessError(sync_res.returncode, sync_res.args)\n"
             "print('VPF_DATA_DIR:', os.environ['VPF_DATA_DIR'])\n"
             "print('RESULTS_DIR:', os.environ['RESULTS_DIR'])\n"
             "print('VPF_SYNC_MODE:', os.environ['VPF_SYNC_MODE'])"),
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
             "!pip install -q -r requirements.txt && pip install -q -e . --no-deps"),
    ("code", "# 4. GPU check\n!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv\n"
             f"!python -c \"import {PKG_CHECK}; import torch; print('chronos', chronos.__version__, 'torch', torch.__version__, 'cuda', "
             "torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')\""),
    ("code", "# 5. verify rclone directories and local HF cache\n"
             "import os, subprocess\n"
             "if not os.path.isfile('/root/.config/rclone/rclone.conf'):\n"
             "    raise FileNotFoundError('Missing /root/.config/rclone/rclone.conf; upload /content/rclone.conf and run Cell 1 first.')\n"
             "os.environ['VPF_DATA_DIR'] = '/content/vpf_data'\n"
             "os.environ['RESULTS_DIR'] = '/content/vpf_results'\n"
             "os.environ['VPF_SYNC_MODE'] = 'rclone'\n"
             "os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'\n"
             "os.environ['HF_HOME'] = '/content/hf_cache'\n"
             "os.makedirs(os.environ['VPF_DATA_DIR'], exist_ok=True)\n"
             "os.makedirs(os.environ['RESULTS_DIR'], exist_ok=True)\n"
             "os.makedirs(os.environ['HF_HOME'], exist_ok=True)\n"
             f"subprocess.run(['rclone', 'copy', 'gdrive:{SHORT}/results/exp0_baselines', os.environ['RESULTS_DIR'] + '/exp0_baselines', '--fast-list'], check=False)\n"
             "print('VPF_DATA_DIR:', os.environ['VPF_DATA_DIR'])\n"
             "print('RESULTS_DIR:', os.environ['RESULTS_DIR'])\n"
             "print('VPF_SYNC_MODE:', os.environ['VPF_SYNC_MODE'])\n"
             "print('HF_HOME:', os.environ['HF_HOME'])"),
    ("md", "## Stage 0 - Data Prep, Unit Tests & Baseline Smoke Test (CPU ok)"),
    ("code", "# 0a unit tests (seconds; no data or model weights)\n!python -m pytest -q"),
    ("code", "# 0b dataset acquisition & preprocessing\n"
             "!python scripts/prepare_datasets.py --dataset all --data-dir \"$VPF_DATA_DIR\"\n"
             "!ls -lh \"$VPF_DATA_DIR\"/*/meta/manifest.json \"$VPF_DATA_DIR\"/*/splits/\n"
             + _rclone_copy_snippet("os.environ['VPF_DATA_DIR']", f"'gdrive:{SHORT}/data'")),
    ("code", "# 0c quick smoke test (exp0_baselines --quick)\n"
             "!python scripts/exp0_baselines.py --quick --resume --run-name colab_quick\n"
             "!python scripts/exp0_baselines.py --quick --summary-only --run-name colab_quick"),
    ("code", "# 0d full S0 baseline evaluation (exp0_baselines)\n"
             "!python scripts/exp0_baselines.py --resume --run-name main\n"
             "!python scripts/exp0_baselines.py --summary-only --run-name main\n"
             "!grep -E 'ERROR|FAILED|Traceback' \"$RESULTS_DIR/exp0_baselines/main/log.txt\" | tail -10 || true\n"
             "!wc -l \"$RESULTS_DIR/exp0_baselines/main/metrics.jsonl\" && ls -l \"$RESULTS_DIR/exp0_baselines/main/done.marker\"\n"
             + _rclone_copy_snippet("os.environ['RESULTS_DIR'] + '/exp0_baselines'", f"'gdrive:{SHORT}/results/exp0_baselines'")),
    ("md", "## Stage 1 - RQ1 Zero-Shot TSFMs & RQ2 Content Counterfactuals (GPU)"),
    ("code", "# 1a dependencies, GPU/package probe, unit tests & data sync\n"
             "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
             "!python -c \"import torch, chronos; print('torch', torch.__version__, 'chronos', chronos.__version__, 'cuda', torch.cuda.is_available())\"\n"
             "# Guarded optional TimesFM dry-run compatibility check (never overwrites chronos/numpy/torch)\n"
             "!pip install --dry-run timesfm 2>&1 | tail -n 15 || true\n"
             "!python -m pytest -q\n"
             "import os, subprocess\n"
             "if os.environ.get('VPF_SYNC_MODE') != 'rclone':\n"
             "    raise RuntimeError('VPF_SYNC_MODE must be rclone; run Cell 1 first.')\n"
             f"subprocess.check_call(['rclone', 'sync', 'gdrive:{SHORT}/data', os.environ['VPF_DATA_DIR'], '--fast-list'])\n"
             f"subprocess.run(['rclone', 'copy', 'gdrive:{SHORT}/results/exp0_baselines/main', os.environ['RESULTS_DIR'] + '/exp0_baselines/main', '--fast-list'], check=False)"),
    ("code", "# 1b leak-free GT_Sal prep + timeboxed CB_Sal probe\n"
             "!python scripts/prepare_saliency.py --dataset all --signal gt_sal --data-dir \"$VPF_DATA_DIR\"\n"
             "!python scripts/prepare_saliency.py --dataset all --signal cb_sal --probe-cb-sal --data-dir \"$VPF_DATA_DIR\" || true\n"
             "!cat \"$VPF_DATA_DIR\"/*/meta/saliency_manifest.json\n"
             "import os, subprocess\n"
             "if os.environ.get('VPF_SYNC_MODE') != 'rclone':\n"
             "    raise RuntimeError('VPF_SYNC_MODE must be rclone; run Cell 1 first.')\n"
             "for ds in ['david_mmsys18', 'fan_nossdav17']:\n"
             f"    subprocess.check_call(['rclone', 'copy', os.environ['VPF_DATA_DIR'] + f'/{{ds}}/saliency', f'gdrive:{SHORT}/data/{{ds}}/saliency', '--fast-list'])\n"
             f"    subprocess.check_call(['rclone', 'copy', os.environ['VPF_DATA_DIR'] + f'/{{ds}}/meta', f'gdrive:{SHORT}/data/{{ds}}/meta', '--fast-list'])"),
    ("code", "# 1c RQ1 GPU smoke test (--quick)\n"
             f"!python scripts/exp1_zeroshot.py --quick --resume --run-name colab_quick --models chronos2,chronos3_base 2>&1 | {FILTER}\n"
             "!python scripts/exp1_zeroshot.py --quick --summary-only --compare-s0 --run-name colab_quick\n"
             "!ls -l \"$RESULTS_DIR/exp1_zeroshot/colab_quick/done.marker\"\n"
             + _rclone_copy_snippet("os.environ['RESULTS_DIR'] + '/exp1_zeroshot/colab_quick'", f"'gdrive:{SHORT}/results/exp1_zeroshot/colab_quick'")),
    ("code", "# 1d RQ1 validation selection grid (val ONLY)\n"
             "import os, subprocess\n"
             "if os.environ.get('VPF_SYNC_MODE') != 'rclone':\n"
             "    raise RuntimeError('VPF_SYNC_MODE must be rclone; run Cell 1 first.')\n"
             "RQ1_VAL_MODELS = ['chronos2', 'chronos3_base']  # optionally append 'chronos3_small' or 'timesfm25'\n"
             "for mod in RQ1_VAL_MODELS:\n"
             f"    !python scripts/exp1_zeroshot.py --splits val --coords xyz_renorm,yaw_pitch_unwrap --m-grid 5,15,30 --models {{mod}} --save-preds --resume --run-name val_grid 2>&1 | {FILTER}\n"
             f"    subprocess.check_call(['rclone', 'copy', os.environ['RESULTS_DIR'] + '/exp1_zeroshot/val_grid', 'gdrive:{SHORT}/results/exp1_zeroshot/val_grid', '--fast-list'])\n"
             "!python scripts/exp1_zeroshot.py --summary-only --compare-s0 --run-name val_grid"),
    ("code", "# 1e RQ2 smoke test & validation dev (val ONLY)\n"
             f"!python scripts/exp1_content_cf.py --quick --resume --run-name colab_quick --models chronos2,chronos3_base,sal_only_peak1 --sal-sources gt_sal --cov-reprs peak1 2>&1 | {FILTER}\n"
             "COORD_STAR = 'xyz_renorm'  # update from Cell 1d val selection if yaw_pitch_unwrap won\n"
             "M_STAR = 30                # update from Cell 1d val selection\n"
             "SAL_SOURCES = 'gt_sal'     # add ',cb_sal' if Cell 1b activated CB_Sal\n"
             f"!python scripts/exp1_content_cf.py --splits val --models chronos2,chronos3_base,sal_only_peak1 --coord {{COORD_STAR}} --m-history {{M_STAR}} --sal-sources {{SAL_SOURCES}} --cov-reprs peak1,res_peak1 --save-preds --resume --run-name val_dev 2>&1 | {FILTER}\n"
             "!python scripts/exp1_content_cf.py --summary-only --run-name val_dev\n"
             + _rclone_copy_snippet("os.environ['RESULTS_DIR'] + '/exp1_content_cf'", f"'gdrive:{SHORT}/results/exp1_content_cf'")),
    ("md", "### Mandatory Val-Freeze Gate\n"
           "Stop after Cell `1e` and record the locked `(coord*, M*, cov_repr*)` choices and full `val_grid` / `val_dev` "
           "tables in the experiment log before running `1f` and `1g` on `test`."),
    ("code", "# 1f RQ1 frozen single test evaluation (test ONCE)\n"
             "FROZEN_MODELS = 'chronos2,chronos3_base'\n"
             "COORD_STAR = 'xyz_renorm'\n"
             "M_GRID_FROZEN = '30,5'  # primary M* plus TRACK-parity M=5\n"
             f"!python scripts/exp1_zeroshot.py --splits test --models {{FROZEN_MODELS}} --coords {{COORD_STAR}} --m-grid {{M_GRID_FROZEN}} --save-preds --latency-probe --resume --run-name test_frozen 2>&1 | {FILTER}\n"
             "!python scripts/exp1_zeroshot.py --summary-only --compare-s0 --run-name test_frozen\n"
             "!grep -E 'ERROR|FAILED|Traceback' \"$RESULTS_DIR/exp1_zeroshot/test_frozen/log.txt\" | tail -10 || true\n"
             "!wc -l \"$RESULTS_DIR/exp1_zeroshot/test_frozen/metrics.jsonl\" && ls -l \"$RESULTS_DIR/exp1_zeroshot/test_frozen/done.marker\"\n"
             + _rclone_copy_snippet("os.environ['RESULTS_DIR'] + '/exp1_zeroshot/test_frozen'", f"'gdrive:{SHORT}/results/exp1_zeroshot/test_frozen'")),
    ("code", "# 1g RQ2 frozen single test evaluation (test ONCE)\n"
             "FROZEN_MODELS = 'chronos2,chronos3_base,sal_only_peak1'\n"
             "COORD_STAR = 'xyz_renorm'\n"
             "M_STAR = 30\n"
             "COV_REPR_STAR = 'peak1'  # update from Cell 1e val_dev selection\n"
             "SAL_SOURCES_FROZEN = 'gt_sal'\n"
             f"!python scripts/exp1_content_cf.py --splits test --models {{FROZEN_MODELS}} --coord {{COORD_STAR}} --m-history {{M_STAR}} --sal-sources {{SAL_SOURCES_FROZEN}} --cov-reprs {{COV_REPR_STAR}} --conditions no_content,factual,cf_other_video,cf_time_shuffle --save-preds --resume --run-name test_frozen 2>&1 | {FILTER}\n"
             "!python scripts/exp1_content_cf.py --summary-only --run-name test_frozen\n"
             "!grep -E 'ERROR|FAILED|Traceback' \"$RESULTS_DIR/exp1_content_cf/test_frozen/log.txt\" | tail -10 || true\n"
             "!wc -l \"$RESULTS_DIR/exp1_content_cf/test_frozen/metrics.jsonl\" && ls -l \"$RESULTS_DIR/exp1_content_cf/test_frozen/done.marker\"\n"
             + _rclone_copy_snippet("os.environ['RESULTS_DIR'] + '/exp1_content_cf/test_frozen'", f"'gdrive:{SHORT}/results/exp1_content_cf/test_frozen'")),
    ("md", "## Stage 2 - RQ3 Training-Free Spherical Fusion, Ablations & Latency (CPU ok)"),
    ("code", "# 2a pure-CPU unit tests + rclone sync of S0/S1 artefacts & s1_val_selection.json\n"
             "import json, os, subprocess, sys\n"
             "from pathlib import Path\n"
             "if os.environ.get('VPF_SYNC_MODE') != 'rclone':\n"
             "    raise RuntimeError('VPF_SYNC_MODE must be rclone; run Cell 1 first.')\n"
             "res_dir = Path(os.environ['RESULTS_DIR'])\n"
             "data_dir = Path(os.environ['VPF_DATA_DIR'])\n"
             f"subprocess.check_call(['rclone', 'sync', 'gdrive:{SHORT}/data', str(data_dir), '--fast-list'])\n"
             "for sub in ['exp0_baselines/main', 'exp1_zeroshot/val_grid', 'exp1_content_cf/val_dev']:\n"
             f"    subprocess.check_call(['rclone', 'copy', f'gdrive:{SHORT}/results/{{sub}}', str(res_dir / sub), '--fast-list'])\n"
             "for opt_sub in ['exp1_zeroshot/test_frozen', 'exp1_content_cf/test_frozen', 'exp2_fusion/val_cal']:\n"
             f"    subprocess.run(['rclone', 'copy', f'gdrive:{SHORT}/results/{{opt_sub}}', str(res_dir / opt_sub), '--fast-list'], check=False)\n"
             f"subprocess.check_call(['rclone', 'copy', 'gdrive:{SHORT}/results/s1_val_selection.json', str(res_dir), '--fast-list'])\n"
             "sel = json.loads((res_dir / 's1_val_selection.json').read_text(encoding='utf-8'))\n"
             "print('Loaded s1_val_selection.json:', {k: sel[k] for k in ('COORD_STAR', 'M_STAR', 'COV_REPR_STAR') if k in sel})\n"
             "subprocess.check_call([sys.executable, '-m', 'pytest', '-q'])"),
    ("code", "# 2b Stage S2 pure-CPU quick smoke test on val (--quick)\n"
             "import json, os, subprocess, sys\n"
             "from pathlib import Path\n"
             "if os.environ.get('VPF_SYNC_MODE') != 'rclone':\n"
             "    raise RuntimeError('VPF_SYNC_MODE must be rclone; run Cell 1 first.')\n"
             "res_dir = Path(os.environ['RESULTS_DIR'])\n"
             "sel_path = res_dir / 's1_val_selection.json'\n"
             "if not sel_path.is_file():\n"
             f"    subprocess.check_call(['rclone', 'copy', 'gdrive:{SHORT}/results/s1_val_selection.json', str(res_dir), '--fast-list'])\n"
             "sel = json.loads(sel_path.read_text(encoding='utf-8'))\n"
             "COORD_STAR = str(sel['COORD_STAR'])\n"
             "M_STAR = int(sel['M_STAR'])\n"
             "COV_REPR_STAR = str(sel.get('COV_REPR_STAR', 'none'))\n"
             "subprocess.check_call([\n"
             "    sys.executable, 'scripts/exp2_fusion.py',\n"
             "    '--mode', 'val_cal', '--quick',\n"
             "    '--coord', COORD_STAR, '--m-history', str(M_STAR), '--cov-repr-ref', COV_REPR_STAR,\n"
             "    '--models', 'chronos2,chronos3_base', '--sal-sources', 'gt_sal',\n"
             "    '--s1-zeroshot-dir', str(res_dir / 'exp1_zeroshot' / 'val_grid'),\n"
             "    '--s1-content-cf-dir', str(res_dir / 'exp1_content_cf' / 'val_dev'),\n"
             "    '--s0-run-dir', str(res_dir / 'exp0_baselines' / 'main'),\n"
             "    '--resume', '--run-name', 'colab_quick',\n"
             "])\n"
             "subprocess.check_call([\n"
             "    sys.executable, 'scripts/exp2_fusion.py',\n"
             "    '--mode', 'val_cal', '--quick', '--summary-only', '--run-name', 'colab_quick',\n"
             "])\n"
             "assert (res_dir / 'exp2_fusion' / 'colab_quick' / 'done.marker').is_file()\n"
             f"subprocess.check_call(['rclone', 'copy', str(res_dir / 'exp2_fusion' / 'colab_quick'), 'gdrive:{SHORT}/results/exp2_fusion/colab_quick', '--fast-list'])"),
    ("code", "# 2c Stage S2 full VAL-ONLY calibration, scope/method selection & val ablations (pure CPU)\n"
             "import json, os, subprocess, sys\n"
             "from pathlib import Path\n"
             "if os.environ.get('VPF_SYNC_MODE') != 'rclone':\n"
             "    raise RuntimeError('VPF_SYNC_MODE must be rclone; run Cell 1 first.')\n"
             "res_dir = Path(os.environ['RESULTS_DIR'])\n"
             "sel_path = res_dir / 's1_val_selection.json'\n"
             "if not sel_path.is_file():\n"
             f"    subprocess.check_call(['rclone', 'copy', 'gdrive:{SHORT}/results/s1_val_selection.json', str(res_dir), '--fast-list'])\n"
             "sel = json.loads(sel_path.read_text(encoding='utf-8'))\n"
             "COORD_STAR = str(sel['COORD_STAR'])\n"
             "M_STAR = int(sel['M_STAR'])\n"
             "COV_REPR_STAR = str(sel.get('COV_REPR_STAR', 'none'))\n"
             "SAL_SOURCES = 'gt_sal'  # append ',cb_sal' only if CB_Sal was activated\n"
             "subprocess.check_call([\n"
             "    sys.executable, 'scripts/exp2_fusion.py',\n"
             "    '--mode', 'val_cal',\n"
             "    '--coord', COORD_STAR, '--m-history', str(M_STAR), '--cov-repr-ref', COV_REPR_STAR,\n"
             "    '--models', 'chronos2,chronos3_base', '--sal-sources', SAL_SOURCES,\n"
             "    '--s1-zeroshot-dir', str(res_dir / 'exp1_zeroshot' / 'val_grid'),\n"
             "    '--s1-content-cf-dir', str(res_dir / 'exp1_content_cf' / 'val_dev'),\n"
             "    '--s0-run-dir', str(res_dir / 'exp0_baselines' / 'main'),\n"
             "    '--latency-probe', '--resume', '--run-name', 'val_cal',\n"
             "])\n"
             "subprocess.check_call([\n"
             "    sys.executable, 'scripts/exp2_fusion.py',\n"
             "    '--mode', 'val_cal', '--summary-only', '--run-name', 'val_cal',\n"
             "])\n"
             "val_dir = res_dir / 'exp2_fusion' / 'val_cal'\n"
             "assert (val_dir / 'done.marker').is_file()\n"
             "assert (val_dir / 'frozen_spec.json').is_file()\n"
             "assert (val_dir / 'calibration_table.json').is_file()\n"
             "print('frozen_spec.json:', (val_dir / 'frozen_spec.json').read_text(encoding='utf-8'))\n"
             f"subprocess.check_call(['rclone', 'copy', str(val_dir), 'gdrive:{SHORT}/results/exp2_fusion/val_cal', '--fast-list'])"),
    ("md", "### Mandatory S2 Val-Freeze & Stop-Gate Check\n"
           "All Stage S2 hyperparameters (`COORD_STAR`, `M_STAR`, `COV_REPR_STAR` filled from `gdrive:vpf/results/s1_val_selection.json`, "
           "together with `(method*, cal_scope*, params*)` selected in Cell `2c`) must be frozen strictly on `val` BEFORE running Cell `2d`.\n\n"
           "- Inspect `val_cal/frozen_spec.json` and `val_cal/calibration_table.json` (synced via `rclone` to `gdrive:vpf/results/exp2_fusion/val_cal`).\n"
           "- **Hard STOP boundary:** If `val_gate_verdict == \"STOP_FOR_RESEARCHER\"`, **HALT immediately**, record the full `val_cal` tables "
           "in the experiment log, and **do NOT run Cell `2d`**.\n"
           "- Only when `val_gate_verdict == \"PASS_TO_FREEZE\"` and the Val-Freeze entry is committed in the experiment log may Cell `2d` run once on `test`."),
    ("code", "# 2d Stage S2 frozen single test evaluation + bs=1 latency (test ONCE; requires PASS_TO_FREEZE)\n"
             "import json, os, subprocess, sys\n"
             "from pathlib import Path\n"
             "if os.environ.get('VPF_SYNC_MODE') != 'rclone':\n"
             "    raise RuntimeError('VPF_SYNC_MODE must be rclone; run Cell 1 first.')\n"
             "res_dir = Path(os.environ['RESULTS_DIR'])\n"
             "sel_path = res_dir / 's1_val_selection.json'\n"
             "if not sel_path.is_file():\n"
             f"    subprocess.check_call(['rclone', 'copy', 'gdrive:{SHORT}/results/s1_val_selection.json', str(res_dir), '--fast-list'])\n"
             "sel = json.loads(sel_path.read_text(encoding='utf-8'))\n"
             "COORD_STAR = str(sel['COORD_STAR'])\n"
             "M_STAR = int(sel['M_STAR'])\n"
             "COV_REPR_STAR = str(sel.get('COV_REPR_STAR', 'none'))\n"
             "for sub in ['exp1_zeroshot/test_frozen', 'exp1_content_cf/test_frozen', 'exp2_fusion/val_cal']:\n"
             "    if not (res_dir / sub / 'done.marker').is_file():\n"
             f"        subprocess.check_call(['rclone', 'copy', f'gdrive:{SHORT}/results/{{sub}}', str(res_dir / sub), '--fast-list'])\n"
             "frozen_path = res_dir / 'exp2_fusion' / 'val_cal' / 'frozen_spec.json'\n"
             "frozen = json.loads(frozen_path.read_text(encoding='utf-8'))\n"
             "if frozen.get('val_gate_verdict') != 'PASS_TO_FREEZE':\n"
             "    raise RuntimeError(f\"STOP_FOR_RESEARCHER: refusing test_frozen (verdict={frozen.get('val_gate_verdict')!r})\")\n"
             "subprocess.check_call([\n"
             "    sys.executable, 'scripts/exp2_fusion.py',\n"
             "    '--mode', 'test_frozen',\n"
             "    '--coord', COORD_STAR, '--m-history', str(M_STAR), '--cov-repr-ref', COV_REPR_STAR,\n"
             "    '--frozen-spec', str(frozen_path),\n"
             "    '--s1-zeroshot-dir', str(res_dir / 'exp1_zeroshot' / 'test_frozen'),\n"
             "    '--s1-content-cf-dir', str(res_dir / 'exp1_content_cf' / 'test_frozen'),\n"
             "    '--s0-run-dir', str(res_dir / 'exp0_baselines' / 'main'),\n"
             "    '--latency-probe', '--save-preds', '--resume', '--run-name', 'test_frozen',\n"
             "])\n"
             "subprocess.check_call([\n"
             "    sys.executable, 'scripts/exp2_fusion.py',\n"
             "    '--mode', 'test_frozen', '--frozen-spec', str(frozen_path),\n"
             "    '--summary-only', '--run-name', 'test_frozen',\n"
             "])\n"
             "test_dir = res_dir / 'exp2_fusion' / 'test_frozen'\n"
             "assert (test_dir / 'done.marker').is_file()\n"
             "lines = [l for l in (test_dir / 'metrics.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]\n"
             "print('exp2_fusion/test_frozen metrics rows:', len(lines))\n"
             f"subprocess.check_call(['rclone', 'copy', str(test_dir), 'gdrive:{SHORT}/results/exp2_fusion/test_frozen', '--fast-list'])"),
    ("md", "## Stage 3 - Draft Figures & Tables from Result Files (CPU ok)"),
    ("code", "# 3a sync results via rclone and generate draft figures & tables\n"
             "import os, subprocess, sys\n"
             "from pathlib import Path\n"
             "if os.environ.get('VPF_SYNC_MODE') != 'rclone':\n"
             "    raise RuntimeError('VPF_SYNC_MODE must be rclone; run Cell 1 first.')\n"
             "res_dir = Path(os.environ['RESULTS_DIR'])\n"
             "res_dir.mkdir(parents=True, exist_ok=True)\n"
             f"sync_res = subprocess.run(['rclone', 'sync', 'gdrive:{SHORT}/results', str(res_dir), '--fast-list'])\n"
             "if sync_res.returncode == 3:\n"
             f"    print('Remote gdrive:{SHORT}/results not found yet; proceeding with local RESULTS_DIR.')\n"
             "elif sync_res.returncode != 0:\n"
             "    raise subprocess.CalledProcessError(sync_res.returncode, sync_res.args)\n"
             "fig_dir = res_dir / 'reports' / 'figures'\n"
             "tbl_dir = res_dir / 'reports' / 'tables'\n"
             "subprocess.check_call([sys.executable, 'scripts/make_figures.py', '--results-dir', str(res_dir), '--outdir', str(fig_dir)])\n"
             "subprocess.check_call([sys.executable, 'scripts/make_tables.py', '--results-dir', str(res_dir), '--outdir', str(tbl_dir)])\n"
             f"subprocess.check_call(['rclone', 'copy', str(res_dir / 'reports'), 'gdrive:{SHORT}/results/reports', '--fast-list'])"),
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
