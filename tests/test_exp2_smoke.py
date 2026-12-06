"""Offline end-to-end Stage S2 smoke tests using synthetic traces and mock S1 predictions."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from vpf.data import (
    DAVID_U_TEST,
    DAVID_U_TRAIN,
    DAVID_V_TEST,
    DAVID_V_TEST_4VID,
    DAVID_V_TRAIN,
    DAVID_V_VAL,
    FAN_U_TEST,
    FAN_U_TRAIN,
    FAN_VIDEOS,
)
from vpf.io_utils import REPO_ROOT
from vpf.protocol import normalize_xyz


def _write_attractor_trace(
    path: Path,
    n_steps: int,
    t0: float,
    target_vec: np.ndarray,
    jitter: float = 0.0,
    clamp_end: bool = False,
) -> None:
    """Trace starting at +x before step 30, then rotating smoothly toward per-video `target_vec`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = t0 + np.arange(n_steps, dtype=np.float64) * 0.2
    if clamp_end and n_steps > 1:
        t[-1] = min(t[-1], 60.0)

    start_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    tgt = normalize_xyz(target_vec)
    xyz = np.empty((n_steps, 3), dtype=np.float64)
    for i in range(n_steps):
        if i <= 30:
            frac = 0.05 * (i / 30.0)
        else:
            frac = min(1.0, 0.05 + 0.95 * ((i - 30) / 25.0))
        vec = (1.0 - frac) * start_vec + frac * tgt
        vec[2] += jitter * np.sin(0.1 * i)
        xyz[i] = normalize_xyz(vec)
    np.savetxt(path, np.column_stack([t, xyz]), delimiter=",")


def _populate_s2_synthetic_datasets(data_dir: Path) -> None:
    david_targets = [
        np.array([0.0, 1.0, 0.2]),
        np.array([0.0, -1.0, 0.2]),
        np.array([0.0, 0.2, 1.0]),
        np.array([0.0, -0.2, -1.0]),
        np.array([-1.0, 0.3, 0.2]),
        np.array([0.2, 1.0, -0.4]),
        np.array([0.2, -1.0, 0.4]),
        np.array([-0.5, 0.7, 0.5]),
        np.array([-0.5, -0.7, -0.5]),
    ]
    for v_idx, v in enumerate((*DAVID_V_TRAIN[:2], *DAVID_V_VAL[:2], *DAVID_V_TEST)):
        tgt = david_targets[v_idx % len(david_targets)]
        for u_idx, u in enumerate((*DAVID_U_TRAIN[:4], *DAVID_U_TEST[:4])):
            _write_attractor_trace(
                data_dir / "david_mmsys18" / "sampled" / v / u,
                n_steps=62,
                t0=0.0,
                target_vec=tgt,
                jitter=0.02 * ((u_idx % 3) - 1),
            )

    fan_targets = [
        np.array([0.0, 1.0, 0.2]),
        np.array([0.0, -1.0, 0.2]),
        np.array([0.0, 0.2, 1.0]),
        np.array([0.0, -0.2, -1.0]),
        np.array([-1.0, 0.4, 0.0]),
        np.array([-1.0, -0.4, 0.0]),
        np.array([0.3, 0.8, 0.5]),
        np.array([0.3, -0.8, -0.5]),
        np.array([-0.4, 0.9, -0.1]),
        np.array([-0.4, -0.9, 0.1]),
    ]
    for v_idx, v in enumerate(FAN_VIDEOS):
        tgt = fan_targets[v_idx % len(fan_targets)]
        for u_idx, u in enumerate((*FAN_U_TRAIN[:4], *FAN_U_TEST[:4])):
            _write_attractor_trace(
                data_dir / "fan_nossdav17" / "sampled" / v / u,
                n_steps=62,
                t0=1.0 / 30.0,
                target_vec=tgt,
                jitter=0.02 * ((u_idx % 3) - 1),
                clamp_end=True,
            )


def test_exp2_guardrails_val_cal_stop_and_full_test_frozen_smoke(tmp_path: Path):
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    _populate_s2_synthetic_datasets(data_dir)

    env = dict(os.environ)
    env["VPF_DATA_DIR"] = str(data_dir)
    env["RESULTS_DIR"] = str(results_dir)

    # 1. Prepare datasets, S0 baselines, and leak-free GT_Sal.
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_datasets.py"), "--dataset", "all", "--source", "local"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "exp0_baselines.py"), "--baselines", "static", "--run-name", "main"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_saliency.py"), "--dataset", "all", "--signal", "gt_sal"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )

    # 2. Generate S1 mock predictions on val (val_grid) and test (test_frozen) + sal_only_peak1 on val.
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "exp1_zeroshot.py"),
            "--splits",
            "val",
            "--models",
            "mock_static,mock_linear",
            "--coords",
            "xyz_renorm",
            "--m-grid",
            "5",
            "--latency-probe",
            "--run-name",
            "val_grid",
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "exp1_zeroshot.py"),
            "--splits",
            "test",
            "--models",
            "mock_static,mock_linear",
            "--coords",
            "xyz_renorm",
            "--m-grid",
            "5",
            "--latency-probe",
            "--run-name",
            "test_frozen",
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "exp1_content_cf.py"),
            "--splits",
            "val",
            "--models",
            "sal_only_peak1",
            "--coord",
            "xyz_renorm",
            "--m-history",
            "5",
            "--sal-sources",
            "gt_sal",
            "--cov-reprs",
            "peak1",
            "--run-name",
            "val_dev",
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )

    exp2 = str(REPO_ROOT / "scripts" / "exp2_fusion.py")
    val_grid_dir = results_dir / "exp1_zeroshot" / "val_grid"
    test_s1_dir = results_dir / "exp1_zeroshot" / "test_frozen"
    val_dev_dir = results_dir / "exp1_content_cf" / "val_dev"
    s0_dir = results_dir / "exp0_baselines" / "main"

    # 3. Leak-prevention & refusal guardrails.
    r_bad_split = subprocess.run(
        [sys.executable, exp2, "--mode", "val_cal", "--splits", "test", "--coord", "xyz_renorm", "--m-history", "5"],
        env=env,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert r_bad_split.returncode != 0

    r_no_spec = subprocess.run(
        [sys.executable, exp2, "--mode", "test_frozen", "--coord", "xyz_renorm", "--m-history", "5"],
        env=env,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert r_no_spec.returncode != 0

    stop_spec = tmp_path / "stop_spec.json"
    stop_spec.write_text(json.dumps({"val_gate_verdict": "STOP_FOR_RESEARCHER"}), encoding="utf-8")
    r_stop = subprocess.run(
        [
            sys.executable,
            exp2,
            "--mode",
            "test_frozen",
            "--coord",
            "xyz_renorm",
            "--m-history",
            "5",
            "--frozen-spec",
            str(stop_spec),
        ],
        env=env,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert r_stop.returncode != 0
    assert "STOP_FOR_RESEARCHER" in (r_stop.stderr + r_stop.stdout)

    # 4. --quick smoke against full val_grid S1 cells (subset alignment + 18 subtasks).
    subprocess.run(
        [
            sys.executable,
            exp2,
            "--mode",
            "val_cal",
            "--quick",
            "--coord",
            "xyz_renorm",
            "--m-history",
            "5",
            "--models",
            "mock_static,mock_linear",
            "--s1-zeroshot-dir",
            str(val_grid_dir),
            "--s1-content-cf-dir",
            str(val_dev_dir),
            "--s0-run-dir",
            str(s0_dir),
            "--run-name",
            "colab_quick",
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    quick_dir = results_dir / "exp2_fusion" / "colab_quick"
    assert (quick_dir / "done.marker").is_file()
    quick_lines = [l for l in (quick_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(quick_lines) == 18

    # 5. Full val_cal across all 4 methods x 2 scopes + static control + 6 ablations (60 subtasks).
    val_cmd = [
        sys.executable,
        exp2,
        "--mode",
        "val_cal",
        "--coord",
        "xyz_renorm",
        "--m-history",
        "5",
        "--cov-repr-ref",
        "peak1",
        "--models",
        "mock_static,mock_linear",
        "--s1-zeroshot-dir",
        str(val_grid_dir),
        "--s1-content-cf-dir",
        str(val_dev_dir),
        "--s0-run-dir",
        str(s0_dir),
        "--latency-probe",
        "--run-name",
        "val_cal",
    ]
    subprocess.run(val_cmd, env=env, cwd=REPO_ROOT, check=True)
    val_dir = results_dir / "exp2_fusion" / "val_cal"
    assert (val_dir / "done.marker").is_file()
    assert (val_dir / "calibration_table.json").is_file()
    frozen_spec_path = val_dir / "frozen_spec.json"
    assert frozen_spec_path.is_file()
    frozen_spec = json.loads(frozen_spec_path.read_text(encoding="utf-8"))
    assert frozen_spec["val_gate_verdict"] == "PASS_TO_FREEZE"
    val_lines = [json.loads(l) for l in (val_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(val_lines) == 60
    assert all(r["split"] == "val" for r in val_lines)

    # Resume on val_cal is an exact no-op.
    subprocess.run([*val_cmd, "--resume"], env=env, cwd=REPO_ROOT, check=True)
    assert len([l for l in (val_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]) == 60

    # 6. test_frozen ONCE with frozen_spec.json + latency probe + test_4vid derivation (45 subtasks).
    test_cmd = [
        sys.executable,
        exp2,
        "--mode",
        "test_frozen",
        "--coord",
        "xyz_renorm",
        "--m-history",
        "5",
        "--cov-repr-ref",
        "peak1",
        "--frozen-spec",
        str(frozen_spec_path),
        "--s1-zeroshot-dir",
        str(test_s1_dir),
        "--s0-run-dir",
        str(s0_dir),
        "--latency-probe",
        "--save-preds",
        "--run-name",
        "test_frozen",
    ]
    subprocess.run(test_cmd, env=env, cwd=REPO_ROOT, check=True)
    test_dir = results_dir / "exp2_fusion" / "test_frozen"
    assert (test_dir / "done.marker").is_file()
    test_recs = [json.loads(l) for l in (test_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(test_recs) == 45
    derived_recs = [r for r in test_recs if r["split"] == "test_4vid"]
    assert len(derived_recs) == 15
    for r in derived_recs:
        assert r["n_videos"] == len(DAVID_V_TEST_4VID)
        assert r["derived_from_key"] is not None

    main_test_recs = [r for r in test_recs if r["variant"] == "main"]
    assert len(main_test_recs) == 6  # 3 dataset-splits x 2 models
    for r in main_test_recs:
        assert r["fusion_bs1_ms_p50"] is not None and r["fusion_bs1_ms_p50"] > 0.0
        assert r["e2e_online_bs1_ms_p50"] is not None
        assert r["e2e_online_bs1_ms_p95"] >= r["e2e_online_bs1_ms_p50"]
        assert isinstance(r["meets_5hz_realtime"], bool)
        assert r["n_norm_fallbacks"] == 0
        with np.load(test_dir / "cells" / f"{r['key']}.npz") as npz:
            assert "pred_xyz_q50" in npz
            norms = np.linalg.norm(npz["pred_xyz_q50"].astype(np.float64), axis=-1)
            assert np.allclose(norms, 1.0, atol=1e-2)

    # Resume on test_frozen is an exact no-op.
    subprocess.run([*test_cmd, "--resume"], env=env, cwd=REPO_ROOT, check=True)
    assert len([l for l in (test_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]) == 45

    # Summary-only prints tables & CIs.
    sum_out = subprocess.run(
        [
            sys.executable,
            exp2,
            "--mode",
            "test_frozen",
            "--frozen-spec",
            str(frozen_spec_path),
            "--s1-zeroshot-dir",
            str(test_s1_dir),
            "--s0-run-dir",
            str(s0_dir),
            "--summary-only",
            "--run-name",
            "test_frozen",
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "d_vs_S1@5s" in sum_out.stdout
    assert "S2_d_vid@5s" in sum_out.stdout
    assert "PASS_TO_FREEZE" in sum_out.stdout

    # 7. Hard alignment assertion aborts if S1 origin_indices are tampered.
    tampered_npz = test_s1_dir / "cells" / "fan_nossdav17__test__mock_static__xyz_renorm__m5.npz"
    with np.load(tampered_npz) as d:
        payload = {k: d[k] for k in d.files}
    payload["origin_indices"] = payload["origin_indices"] + 1
    np.savez_compressed(tampered_npz, **payload)
    r_align = subprocess.run(
        [
            sys.executable,
            exp2,
            "--mode",
            "test_frozen",
            "--coord",
            "xyz_renorm",
            "--m-history",
            "5",
            "--frozen-spec",
            str(frozen_spec_path),
            "--s1-zeroshot-dir",
            str(test_s1_dir),
            "--run-name",
            "test_tamper_check",
        ],
        env=env,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert r_align.returncode != 0
    assert "Alignment" in (r_align.stderr + r_align.stdout)
