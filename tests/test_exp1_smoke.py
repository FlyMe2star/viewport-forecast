"""Offline end-to-end Stage S1 smoke tests using synthetic traces and deterministic mock forecasters."""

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


def _write_synth_trace(path: Path, n_steps: int, t0: float = 0.0, omega: float = 0.25, clamp_end: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = t0 + np.arange(n_steps, dtype=np.float64) * 0.2
    if clamp_end and n_steps > 1:
        t[-1] = min(t[-1], 60.0)
    angles = np.arange(n_steps, dtype=np.float64) * (omega * 0.2)
    xyz = normalize_xyz(np.stack([np.cos(angles), np.sin(angles), np.full(n_steps, 0.15)], axis=-1))
    np.savetxt(path, np.column_stack([t, xyz]), delimiter=",")


def _populate_synthetic_datasets(data_dir: Path) -> None:
    # Include all 5 David test videos (4 in test_4vid + 16_Turtle) so test_4vid derivation is verified.
    for v_idx, v in enumerate((*DAVID_V_TRAIN[:2], *DAVID_V_VAL[:2], *DAVID_V_TEST)):
        for u_idx, u in enumerate((*DAVID_U_TRAIN[:4], *DAVID_U_TEST[:4])):
            _write_synth_trace(
                data_dir / "david_mmsys18" / "sampled" / v / u,
                n_steps=100,
                t0=0.0,
                omega=0.2 + 0.03 * (v_idx + u_idx),
            )

    for v_idx, v in enumerate(FAN_VIDEOS):
        for u_idx, u in enumerate((*FAN_U_TRAIN[:4], *FAN_U_TEST[:4])):
            _write_synth_trace(
                data_dir / "fan_nossdav17" / "sampled" / v / u,
                n_steps=301,
                t0=1.0 / 30.0,
                omega=0.12 + 0.02 * (v_idx + u_idx),
                clamp_end=True,
            )


def test_prepare_saliency_and_exp1_end_to_end_smoke(tmp_path):
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    _populate_synthetic_datasets(data_dir)

    env = dict(os.environ)
    env["VPF_DATA_DIR"] = str(data_dir)
    env["RESULTS_DIR"] = str(results_dir)

    # 1. Prepare datasets and S0 quick baselines (for --compare-s0).
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_datasets.py"), "--dataset", "all", "--source", "local"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "exp0_baselines.py"), "--quick", "--run-name", "main"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )

    # 2. Prepare leak-free GT_Sal.
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_saliency.py"), "--dataset", "all", "--signal", "gt_sal"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    for ds in ("david_mmsys18", "fan_nossdav17"):
        manifest = json.loads((data_dir / ds / "meta" / "saliency_manifest.json").read_text(encoding="utf-8"))
        assert manifest["signals"]["gt_sal"]["status"] == "active"

    # 3. RQ1 quick smoke with mock models across coord x M + latency probe + S0 compare.
    rq1_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "exp1_zeroshot.py"),
        "--quick",
        "--models",
        "mock_static,mock_linear",
        "--coords",
        "xyz_renorm,yaw_pitch_unwrap",
        "--m-grid",
        "5,15",
        "--latency-probe",
        "--compare-s0",
        "--run-name",
        "smoke_rq1",
    ]
    subprocess.run(rq1_cmd, env=env, cwd=REPO_ROOT, check=True)
    rq1_dir = results_dir / "exp1_zeroshot" / "smoke_rq1"
    assert (rq1_dir / "done.marker").is_file()
    rq1_lines = [json.loads(l) for l in (rq1_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rq1_lines) == 16  # 2 datasets x 2 models x 2 coords x 2 M
    for rec in rq1_lines:
        assert np.isfinite(rec["ortho_rad_5s"])
        assert rec["online_bs1_ms_p50"] is not None
        assert rec["latency_ms_per_origin"] > 0.0
        with np.load(rq1_dir / "cells" / f"{rec['key']}.npz") as npz:
            assert "pred_xyz_q50" in npz
            assert "pred_spread_rad" in npz
            assert "pred_channel_quantiles" in npz
            assert "origin_indices" in npz
            norms = np.linalg.norm(npz["pred_xyz_q50"].astype(np.float64), axis=-1)
            assert np.allclose(norms, 1.0, atol=1e-2)

    # Resume idempotency check.
    subprocess.run([*rq1_cmd, "--resume"], env=env, cwd=REPO_ROOT, check=True)
    assert len([l for l in (rq1_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]) == 16

    # Summary-only prints val selection & S0 comparison.
    sum_rq1 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "exp1_zeroshot.py"), "--summary-only", "--compare-s0", "--run-name", "smoke_rq1"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "WINNER" in sum_rq1.stdout

    # 4. Verify `david_mmsys18/test_4vid` derivation from `test` without redundant inference.
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "exp1_zeroshot.py"),
            "--datasets",
            "david_mmsys18",
            "--splits",
            "test",
            "--models",
            "mock_static",
            "--coord",
            "xyz_renorm",
            "--m-history",
            "5",
            "--run-name",
            "smoke_test_derive",
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    derive_dir = results_dir / "exp1_zeroshot" / "smoke_test_derive"
    d_recs = {r["key"]: r for r in (json.loads(l) for l in (derive_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    assert "david_mmsys18__test__mock_static__xyz_renorm__m5" in d_recs
    assert "david_mmsys18__test_4vid__mock_static__xyz_renorm__m5" in d_recs
    r4 = d_recs["david_mmsys18__test_4vid__mock_static__xyz_renorm__m5"]
    assert r4["derived_from_key"] == "david_mmsys18__test__mock_static__xyz_renorm__m5"
    assert r4["n_videos"] == len(DAVID_V_TEST_4VID)

    # 5. RQ2 counterfactual smoke test with mock_cov + sal_only_peak1.
    rq2_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "exp1_content_cf.py"),
        "--quick",
        "--models",
        "mock_cov,sal_only_peak1",
        "--coord",
        "xyz_renorm",
        "--m-history",
        "5",
        "--sal-sources",
        "gt_sal",
        "--cov-reprs",
        "peak1,res_peak1",
        "--run-name",
        "smoke_rq2",
    ]
    subprocess.run(rq2_cmd, env=env, cwd=REPO_ROOT, check=True)
    rq2_dir = results_dir / "exp1_content_cf" / "smoke_rq2"
    assert (rq2_dir / "done.marker").is_file()
    rq2_recs = {r["key"]: r for r in (json.loads(l) for l in (rq2_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    # 2 datasets x (1 no_content + 2 cov_reprs * 3 CF/factual + 1 sal_only_peak1) = 16 subtasks
    assert len(rq2_recs) == 16

    # Check Criterion S1-C equivalence: `mock_cov` `no_content` matches RQ1 `mock_static` on identical quick val subset.
    rq1_by_key = {r["key"]: r for r in rq1_lines}
    for ds in ("david_mmsys18", "fan_nossdav17"):
        e_rq1 = rq1_by_key[f"{ds}__val__mock_static__xyz_renorm__m5"]["ortho_rad_mean_all"]
        e_rq2 = rq2_recs[f"{ds}__val__mock_cov__gt_sal__none__no_content"]["ortho_rad_mean_all"]
        assert abs(e_rq1 - e_rq2) < 1e-12

    # Resume is a no-op.
    subprocess.run([*rq2_cmd, "--resume"], env=env, cwd=REPO_ROOT, check=True)
    assert len([l for l in (rq2_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]) == 16

    # Summary prints counterfactual delta table with CIs.
    sum_rq2 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "exp1_content_cf.py"), "--summary-only", "--run-name", "smoke_rq2"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "d_gain@5s" in sum_rq2.stdout
    assert "d_vid@5s" in sum_rq2.stdout
    assert "d_time@5s" in sum_rq2.stdout
