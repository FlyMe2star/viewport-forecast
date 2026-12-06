"""End-to-end smoke tests for data loaders, split disjointness, prepare_datasets, and exp0_baselines."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vpf.data import (
    DAVID_U_TEST,
    DAVID_U_TRAIN,
    DAVID_V_TEST,
    DAVID_V_TRAIN,
    DAVID_V_VAL,
    FAN_U_TEST,
    FAN_U_TRAIN,
    FAN_V_TEST,
    FAN_V_TRAIN,
    FAN_V_VAL,
    SplitEntry,
    check_val_test_disjoint,
    load_trace,
    select_quick_subset,
)
from vpf.io_utils import REPO_ROOT
from vpf.protocol import normalize_xyz


def _write_synth_trace(path: Path, n_steps: int, t0: float = 0.0, omega: float = 0.2, clamp_end: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = t0 + np.arange(n_steps, dtype=np.float64) * 0.2
    if clamp_end and n_steps > 1:
        t[-1] = min(t[-1], 60.0)
    angles = np.arange(n_steps, dtype=np.float64) * (omega * 0.2)
    xyz = normalize_xyz(np.stack([np.cos(angles), np.sin(angles), np.full(n_steps, 0.1)], axis=-1))
    arr = np.column_stack([t, xyz])
    np.savetxt(path, arr, delimiter=",")


def _populate_synthetic_datasets(data_dir: Path) -> None:
    # Populate small representative subsets of both primary datasets (enough for val + test + quick).
    for v in (*DAVID_V_TRAIN[:2], *DAVID_V_VAL[:2], *DAVID_V_TEST[:2]):
        for u in (*DAVID_U_TRAIN[:5], *DAVID_U_TEST[:5]):
            _write_synth_trace(data_dir / "david_mmsys18" / "sampled" / v / u, n_steps=100, t0=0.0, omega=0.3)

    for v in (*FAN_V_TRAIN[:2], *FAN_V_VAL[:2], *FAN_V_TEST[:2]):
        for u in (*FAN_U_TRAIN[:5], *FAN_U_TEST[:5]):
            _write_synth_trace(
                data_dir / "fan_nossdav17" / "sampled" / v / u,
                n_steps=301,
                t0=1.0 / 30.0,
                omega=0.15,
                clamp_end=True,
            )


def test_disjointness_guard_and_fan_timestamps(tmp_path):
    e_val = [SplitEntry("v1", "u1", 100, 30, 75)]
    e_test_ok = [SplitEntry("v2", "u2", 100, 30, 75)]
    check_val_test_disjoint(e_val, e_test_ok)

    with pytest.raises(AssertionError):
        check_val_test_disjoint(e_val, [SplitEntry("v1", "u2", 100, 30, 75)])
    with pytest.raises(AssertionError):
        check_val_test_disjoint(e_val, [SplitEntry("v2", "u1", 100, 30, 75)])

    # Fan-style trace starting near 0.0333s with clamped final timestamp validates cleanly.
    data_dir = tmp_path / "data"
    p = data_dir / "fan_nossdav17" / "sampled" / "drive" / "user21"
    _write_synth_trace(p, n_steps=301, t0=1.0 / 30.0, clamp_end=True)
    t, xyz = load_trace("fan_nossdav17", "drive", "user21", root=data_dir, validate=True)
    assert len(t) == 301
    assert np.isclose(t[0], 1.0 / 30.0)
    assert np.allclose(np.linalg.norm(xyz, axis=1), 1.0, atol=1e-12)


def test_quick_subset_deterministic():
    entries = [SplitEntry(f"v{v}", f"u{u}", 100, 30, 75) for v in range(4) for u in range(7)]
    sub = select_quick_subset(entries, max_videos=2, max_users=5)
    assert len(sub) == 10
    assert sub == select_quick_subset(list(reversed(entries)), max_videos=2, max_users=5)[::-1] or {
        (e.video_id, e.user_id) for e in sub
    } == {(e.video_id, e.user_id) for e in select_quick_subset(list(reversed(entries)), max_videos=2, max_users=5)}


def test_prepare_and_exp0_quick_smoke(tmp_path):
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    _populate_synthetic_datasets(data_dir)

    env = dict(os.environ)
    env["VPF_DATA_DIR"] = str(data_dir)
    env["RESULTS_DIR"] = str(results_dir)

    prep_cmd = [sys.executable, str(REPO_ROOT / "scripts" / "prepare_datasets.py"), "--dataset", "all", "--source", "local"]
    subprocess.run(prep_cmd, env=env, cwd=REPO_ROOT, check=True)

    for ds in ("david_mmsys18", "fan_nossdav17"):
        assert (data_dir / ds / "meta" / "manifest.json").is_file()
        assert (data_dir / ds / "splits" / "val.csv").is_file()
        assert (data_dir / ds / "splits" / "test.csv").is_file()

    exp_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "exp0_baselines.py"),
        "--quick",
        "--run-name",
        "smoke_unit",
    ]
    subprocess.run(exp_cmd, env=env, cwd=REPO_ROOT, check=True)

    run_dir = results_dir / "exp0_baselines" / "smoke_unit"
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "metrics.jsonl").is_file()
    assert (run_dir / "done.marker").is_file()

    lines = [l for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 6  # 2 datasets x 1 split (val) x 3 baselines
    for line in lines:
        rec = json.loads(line)
        assert (run_dir / "cells" / f"{rec['key']}.npz").is_file()
        assert np.isfinite(rec["ortho_rad_5s"])
        assert 0.0 <= rec["fov_iou_5s"] <= 1.0
        assert 0.0 <= rec["tile_hit_5s"] <= 1.0

    # Resume must be an exact no-op without duplicating metrics.jsonl rows.
    subprocess.run([*exp_cmd, "--resume"], env=env, cwd=REPO_ROOT, check=True)
    lines_after = [l for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines_after) == 6

    # Summary-only exits cleanly and prints summary table.
    out = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "exp0_baselines.py"), "--quick", "--summary-only", "--run-name", "smoke_unit"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "david_mmsys18__val__linear_ls5" in out.stdout
    assert "fan_nossdav17__val__static" in out.stdout
