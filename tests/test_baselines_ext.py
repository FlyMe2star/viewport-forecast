"""CPU unit & smoke tests for Step 2 mandatory baselines (`baselines_ext`, `neural_baselines`, `exp_b2_baselines`)."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vpf.baselines import predict_linear_ls, predict_static
from vpf.baselines_ext import (
    apply_horizon_select,
    build_cub360_reference_pool,
    calibrate_cub360_val,
    calibrate_horizon_select_pooled_diagnostic,
    calibrate_horizon_select_val,
    predict_cub360_style,
    predict_own_damped,
    probe_cub360_latency_bs1,
    probe_horizon_select_latency_bs1,
    select_cub360_best,
)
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
    SplitEntry,
)
from vpf.io_utils import REPO_ROOT
from vpf.metrics import fibonacci_sphere, orthodromic_distance_rad
from vpf.protocol import normalize_xyz
from vpf.saliency import compute_gaussian_saliency_kernel, compute_gt_saliency_sphere


def _write_trace(path: Path, xyz: np.ndarray, t0: float = 0.0, clamp_end: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = t0 + np.arange(xyz.shape[0], dtype=np.float64) * 0.2
    if clamp_end and xyz.shape[0] > 1:
        t[-1] = min(t[-1], 60.0)
    np.savetxt(path, np.column_stack([t, normalize_xyz(xyz)]), delimiter=",")


def _attractor_xyz(n_steps: int, target_vec: np.ndarray, jitter: float = 0.0) -> np.ndarray:
    start_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    tgt = normalize_xyz(target_vec)
    xyz = np.empty((n_steps, 3), dtype=np.float64)
    for i in range(n_steps):
        frac = 0.05 * (i / 30.0) if i <= 30 else min(1.0, 0.05 + 0.95 * ((i - 30) / 25.0))
        vec = (1.0 - frac) * start_vec + frac * tgt
        vec[2] += jitter * np.sin(0.1 * i)
        xyz[i] = normalize_xyz(vec)
    return xyz


def test_lazy_imports_without_torch():
    code_ext = (
        "import sys; import vpf.baselines_ext; "
        "loaded = [m for m in ('torch', 'chronos', 'timesfm', 'pandas') if m in sys.modules]; "
        "assert not loaded, f'Unexpected imports in baselines_ext: {loaded}'"
    )
    subprocess.run([sys.executable, "-c", code_ext], cwd=REPO_ROOT, check=True)

    code_nb = (
        "import sys; import vpf.neural_baselines; "
        "loaded = [m for m in ('torch', 'chronos', 'timesfm', 'pandas') if m in sys.modules]; "
        "assert not loaded, f'Unexpected imports in neural_baselines: {loaded}'"
    )
    subprocess.run([sys.executable, "-c", code_nb], cwd=REPO_ROOT, check=True)


def test_horizon_select_exact_argmin_tie_break_and_pooled():
    rng = np.random.default_rng(7)
    n_origins, horizon = 32, 25
    gt = np.tile(np.array([1.0, 0.0, 0.0]), (n_origins, horizon, 1))

    # Motion error < sal error for h in 0..9, equal at h == 10, sal error < motion error for h in 11..24.
    mot = np.empty_like(gt)
    sal = np.empty_like(gt)
    for h in range(horizon):
        ang_m = 0.2 if h < 10 else (0.4 if h == 10 else 0.9)
        ang_s = 0.8 if h < 10 else (0.4 if h == 10 else 0.15)
        mot[:, h, :] = normalize_xyz(np.array([math.cos(ang_m), math.sin(ang_m), 0.0]))
        sal[:, h, :] = normalize_xyz(np.array([math.cos(ang_s), math.sin(ang_s), 0.0]))
    # Add tiny zero-mean orthogonal jitter only check stability -> keep deterministic exact angles
    _ = rng

    cal = calibrate_horizon_select_val(mot, sal, gt, dt_sec=0.2)
    expected_mask = [0] * 11 + [1] * 14
    assert cal["choice_mask"] == expected_mask
    assert cal["crossover_horizon_sec"] == pytest.approx(2.4, abs=1e-9)
    assert cal["n_sal_horizons"] == 14

    pred = apply_horizon_select(mot, sal, cal["choice_mask"])
    assert pred.shape == (n_origins, horizon, 3)
    assert np.allclose(np.linalg.norm(pred, axis=-1), 1.0, atol=1e-12)
    errs = np.mean(orthodromic_distance_rad(pred, gt), axis=0)
    e_min = np.minimum(np.asarray(cal["e_mot_val"]), np.asarray(cal["e_sal_val"]))
    assert np.max(np.abs(errs - e_min)) < 1e-12

    pooled = calibrate_horizon_select_pooled_diagnostic({"ds1": cal, "ds2": cal}, dt_sec=0.2)
    assert pooled["choice_mask"] == expected_mask

    p50, p95 = probe_horizon_select_latency_bs1(
        mot_pred_xyz=mot,
        choice_mask=expected_mask,
        origin_indices=np.arange(n_origins, dtype=np.int64),
        pair_keys=[("v0", "*")] * n_origins,
        sal_pred_xyz=sal,
        n_warmup=3,
        n_probe=10,
    )
    assert p95 >= p50 >= 0.0


def test_cub360_damped_limits_modes_tiebreak_and_antipodal():
    # Great-circle trajectory on equator.
    n_steps = 60
    omega = 0.35
    angles = np.arange(n_steps, dtype=np.float64) * (omega * 0.2)
    traj = np.stack([np.cos(angles), np.sin(angles), np.zeros(n_steps)], axis=-1)
    hist = traj[25:31][None, :, :]

    p_rho0 = predict_own_damped(hist, rho=0.0, horizon=25, dt=0.2, k=5)
    p_static = predict_static(hist, horizon=25, dt=0.2)
    assert np.max(orthodromic_distance_rad(p_rho0, p_static)) < 1e-12

    p_rho1 = predict_own_damped(hist, rho=1.0, horizon=25, dt=0.2, k=5)
    p_ls5 = predict_linear_ls(hist, horizon=25, dt=0.2, k=5)
    assert np.max(orthodromic_distance_rad(p_rho1, p_ls5)) < 1e-12

    p_rho05 = predict_own_damped(hist, rho=0.5, horizon=25, dt=0.2, k=5)
    p_rho085 = predict_own_damped(hist, rho=0.85, horizon=25, dt=0.2, k=5)
    d05 = float(orthodromic_distance_rad(p_rho05[0, -1], hist[0, -1]))
    d085 = float(orthodromic_distance_rad(p_rho085[0, -1], hist[0, -1]))
    d1 = float(orthodromic_distance_rad(p_rho1[0, -1], hist[0, -1]))
    assert 0.0 < d05 < d085 < d1
    assert np.allclose(np.linalg.norm(p_rho05, axis=-1), 1.0, atol=1e-12)

    # Antipodal cancellation fallback in KNN centroid: two neighbors at +x and -x with uniform weights.
    ref_pool = {
        "v0": {
            "user_ids": ("u1", "u2"),
            "xyz": np.stack(
                [
                    np.tile(np.array([1.0, 0.0, 0.0]), (60, 1)),
                    np.concatenate(
                        [
                            np.tile(np.array([1.0, 0.0, 0.0]), (31, 1)),
                            np.tile(np.array([-1.0, 0.0, 0.0]), (29, 1)),
                        ],
                        axis=0,
                    ),
                ],
                axis=0,
            ),
            "user_index": {"u1": 0, "u2": 1},
        }
    }
    pred_antipodal = predict_cub360_style(
        hist_xyz=np.tile(np.array([1.0, 0.0, 0.0]), (1, 6, 1)),
        video_ids=["v0"],
        user_ids=["u_test"],
        origin_indices=np.array([30], dtype=np.int64),
        ref_pool=ref_pool,
        knn_mode="hist_knn",
        K=2,
        tau_knn="inf",
        rho=0.0,
        tau_mix=0.0,
    )
    assert np.all(np.isfinite(pred_antipodal))
    assert np.allclose(np.linalg.norm(pred_antipodal, axis=-1), 1.0, atol=1e-12)
    # Deterministic sorted user_id tie-break picks u1 (+x) as nearest-neighbor fallback.
    assert np.allclose(pred_antipodal[0, 0], np.array([1.0, 0.0, 0.0]), atol=1e-12)

    # Tie-break rule within 1e-4 rad.
    best = select_cub360_best(
        [
            {"knn_mode": "future_knn", "K": 5, "tau_knn": "inf", "rho": 0.5, "tau_mix": 1.0, "ortho_rad_mean_all": 0.50000, "ortho_rad_5s": 0.90, "ortho_rad_1s": 0.25},
            {"knn_mode": "hist_knn", "K": 10, "tau_knn": "inf", "rho": 0.5, "tau_mix": 1.0, "ortho_rad_mean_all": 0.50005, "ortho_rad_5s": 0.85, "ortho_rad_1s": 0.30},
            {"knn_mode": "hist_knn", "K": 3, "tau_knn": "inf", "rho": 0.5, "tau_mix": 1.0, "ortho_rad_mean_all": 0.50008, "ortho_rad_5s": 0.85, "ortho_rad_1s": 0.28},
        ]
    )
    assert best["knn_mode"] == "hist_knn" and best["K"] == 3


def test_cub360_strict_loo_and_leakage_guards(tmp_path: Path):
    data_dir = tmp_path / "data"
    # Build synthetic david_mmsys18 subset with 4 U_train users and 2 U_test users on 1 val video + 1 test video.
    n_steps = 62
    v_val = DAVID_V_VAL[0]
    v_test = DAVID_V_TEST[0]
    u_tr = DAVID_U_TRAIN[:4]
    u_te = DAVID_U_TEST[:2]

    # On v_val: u_tr[0] shares exact history at +x with u_tr[1..3], then u_tr[0] moves to -x (future)
    # while u_tr[1..3] move to +y (future). If LOO fails, u_tr[0] would match itself (dist=0) and predict -x.
    hist_part = np.tile(np.array([1.0, 0.0, 0.0]), (31, 1))
    tr_u0 = np.concatenate([hist_part, np.tile(np.array([-1.0, 0.0, 0.0]), (31, 1))], axis=0)
    tr_other = np.concatenate([hist_part, np.tile(np.array([0.0, 1.0, 0.0]), (31, 1))], axis=0)
    tr_test = np.concatenate([hist_part, np.tile(np.array([0.0, 0.0, 1.0]), (31, 1))], axis=0)

    for vid in (v_val, v_test):
        _write_trace(data_dir / "david_mmsys18" / "sampled" / vid / u_tr[0], tr_u0)
        for u in u_tr[1:]:
            _write_trace(data_dir / "david_mmsys18" / "sampled" / vid / u, tr_other)
        for u in u_te:
            _write_trace(data_dir / "david_mmsys18" / "sampled" / vid / u, tr_test)

    val_entries = [SplitEntry(v_val, u, n_steps, 30, 37) for u in u_tr]
    ref_pool_val = build_cub360_reference_pool(
        "david_mmsys18",
        split="val",
        entries=val_entries,
        u_train_users=u_tr,
        u_test_users=u_te,
        root=data_dir,
    )
    # Predict for u_tr[0] at origin 30 with K=1, tau_mix=0 (pure KNN).
    pred_u0 = predict_cub360_style(
        hist_xyz=tr_u0[25:31][None, :, :],
        video_ids=[v_val],
        user_ids=[u_tr[0]],
        origin_indices=np.array([30], dtype=np.int64),
        ref_pool=ref_pool_val,
        knn_mode="hist_knn",
        K=1,
        tau_knn=0.25,
        rho=0.0,
        tau_mix=0.0,
    )
    # Must predict +y (from u_tr[1..3]), NOT -x (self).
    assert np.allclose(pred_u0[0, 0], np.array([0.0, 1.0, 0.0]), atol=1e-12)

    # Calibration sweep returns 672 grid entries.
    cal = calibrate_cub360_val(
        hist_xyz=np.repeat(hist_part[-6:][None, :, :], len(val_entries), axis=0),
        gt_xyz=np.repeat(tr_other[31:56][None, :, :], len(val_entries), axis=0),
        video_ids=[e.video_id for e in val_entries],
        user_ids=[e.user_id for e in val_entries],
        origin_indices=np.full(len(val_entries), 30, dtype=np.int64),
        ref_pool=ref_pool_val,
    )
    assert cal["n_grid_total"] == 672
    assert set(cal["best_per_mode"].keys()) == {"hist_knn", "future_knn"}

    p50, p95 = probe_cub360_latency_bs1(
        hist_xyz=tr_u0[25:31][None, :, :],
        video_ids=[v_val],
        user_ids=[u_tr[0]],
        origin_indices=np.array([30], dtype=np.int64),
        ref_pool=ref_pool_val,
        params=cal["best"],
        n_warmup=2,
        n_probe=5,
    )
    assert p95 >= p50 >= 0.0

    # Leakage guard refuses overlapping U_train / U_test or U_train in test split.
    with pytest.raises(AssertionError, match="leakage guard"):
        build_cub360_reference_pool(
            "david_mmsys18",
            split="val",
            entries=val_entries,
            u_train_users=u_tr,
            u_test_users=(u_tr[0],),
            root=data_dir,
        )
    with pytest.raises(AssertionError, match="leakage guard"):
        build_cub360_reference_pool(
            "david_mmsys18",
            split="test",
            entries=[SplitEntry(v_test, u_tr[0], n_steps, 30, 37)],
            u_train_users=u_tr,
            u_test_users=u_te,
            root=data_dir,
        )


def test_track_dataset_loo_gt_sal_and_alignment(tmp_path: Path):
    import torch

    from vpf.neural_baselines import TrackDataset

    data_dir = tmp_path / "data"
    n_steps = 62
    v0 = DAVID_V_TRAIN[0]
    v_test = DAVID_V_TEST[0]
    u_tr = DAVID_U_TRAIN[:4]
    u_te = DAVID_U_TEST[:2]

    # u_tr[0] moves to -x after t=30; u_tr[1..3] move to +y after t=30.
    hist_part = np.tile(np.array([1.0, 0.0, 0.0]), (31, 1))
    tr_u0 = np.concatenate([hist_part, np.tile(np.array([-1.0, 0.0, 0.0]), (31, 1))], axis=0)
    tr_other = np.concatenate([hist_part, np.tile(np.array([0.0, 1.0, 0.0]), (31, 1))], axis=0)
    tr_test = np.concatenate([hist_part, np.tile(np.array([0.0, 0.0, 1.0]), (31, 1))], axis=0)

    for vid in (v0, v_test):
        _write_trace(data_dir / "david_mmsys18" / "sampled" / vid / u_tr[0], tr_u0)
        for u in u_tr[1:]:
            _write_trace(data_dir / "david_mmsys18" / "sampled" / vid / u, tr_other)
        for u in u_te:
            _write_trace(data_dir / "david_mmsys18" / "sampled" / vid / u, tr_test)

    # Write splits CSVs and build cached u_train_sum.npz via prepare scripts.
    env = dict(os.environ, VPF_DATA_DIR=str(data_dir))
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_datasets.py"), "--dataset", "david_mmsys18", "--source", "local"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_saliency.py"), "--dataset", "david_mmsys18", "--signal", "gt_sal"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )

    q_arr = fibonacci_sphere(2048)
    train_entries = [SplitEntry(v0, u, n_steps, 30, 32) for u in u_tr]
    ds_tr = TrackDataset(
        dataset="david_mmsys18",
        split="train",
        entries=train_entries,
        sal_source="gt_sal",
        data_dir=data_dir,
        m_history=5,
        horizon=25,
        q_arr=q_arr,
    )
    enc_pos, enc_sal, dec_pos_0, dec_sal, gt_xyz = ds_tr[0]  # (v0, u_tr[0], origin=30)
    assert isinstance(enc_pos, torch.Tensor)
    assert enc_pos.shape == (5, 3)
    assert enc_sal.shape == (5, 2048)
    assert dec_pos_0.shape == (1, 3)
    assert dec_sal.shape == (25, 2048)
    assert gt_xyz.shape == (25, 3)
    assert np.allclose(enc_pos.numpy(), tr_u0[25:30], atol=1e-6)
    assert np.allclose(dec_pos_0.numpy(), tr_u0[30:31], atol=1e-6)
    assert np.allclose(gt_xyz.numpy(), tr_u0[31:56], atol=1e-6)

    # Verify LOO gt_sal strictly excludes u_tr[0] (whose future is at -x) and matches {u_tr[1..3]} (+y).
    ref_other = compute_gt_saliency_sphere([tr_other, tr_other, tr_other], q=q_arr)
    peak_other = ref_other / np.max(ref_other, axis=-1, keepdims=True)
    assert np.allclose(enc_sal.numpy(), peak_other[26:31], atol=1e-5)
    assert np.allclose(dec_sal.numpy(), peak_other[31:56], atol=1e-5)
    # Peak direction in dec_sal must be near +y, NOT -x.
    peak_dir = q_arr[int(np.argmax(dec_sal.numpy()[0]))]
    assert peak_dir[1] > 0.95 and peak_dir[0] > -0.2

    # Leakage guard on test split forbids U_train users.
    with pytest.raises(AssertionError, match="leakage guard"):
        TrackDataset(
            dataset="david_mmsys18",
            split="test",
            entries=[SplitEntry(v_test, u_tr[0], n_steps, 30, 32)],
            sal_source="gt_sal",
            data_dir=data_dir,
        )


def test_neural_models_shapes_gradients_and_checkpoint_sha(tmp_path: Path):
    import torch

    from vpf.neural_baselines import (
        PosOnlyDataset,
        PosOnlyLSTM,
        PosOnlyTransformer,
        TrackNet,
        compute_file_sha256,
        count_parameters,
        load_neural_checkpoint,
        train_and_evaluate_neural_baseline,
    )

    torch.manual_seed(42)
    bsz, horizon, n_q = 4, 25, 2048

    for m_hist in (5, 15):
        hist = torch.randn(bsz, m_hist + 1, 3)
        hist = hist / torch.linalg.norm(hist, dim=-1, keepdim=True)

        lstm = PosOnlyLSTM(horizon=horizon)
        assert 500_000 < count_parameters(lstm) < 1_000_000
        out_l = lstm(hist[:, :-1, :], hist[:, -1:, :])
        out_l_alt = lstm(hist)
        assert out_l.shape == (bsz, horizon, 3)
        assert torch.allclose(out_l, out_l_alt, atol=1e-6)
        assert torch.allclose(torch.linalg.norm(out_l, dim=-1), torch.ones(bsz, horizon), atol=1e-6)
        loss_l = out_l.pow(2).mean()
        loss_l.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in lstm.parameters())

        tfm = PosOnlyTransformer(m_history=m_hist, horizon=horizon)
        assert 250_000 < count_parameters(tfm) < 500_000
        out_t = tfm(hist)
        assert out_t.shape == (bsz, horizon, 3)
        assert torch.allclose(torch.linalg.norm(out_t, dim=-1), torch.ones(bsz, horizon), atol=1e-6)
        loss_t = out_t.pow(2).mean()
        loss_t.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in tfm.parameters())

    track = TrackNet(n_sal_points=n_q, hidden_dim=256, horizon=horizon)
    n_track_params = count_parameters(track)
    assert 6_800_000 < n_track_params < 7_000_000
    enc_p = torch.randn(bsz, 5, 3)
    enc_s = torch.rand(bsz, 5, n_q)
    dec_p0 = torch.randn(bsz, 1, 3)
    dec_s = torch.rand(bsz, horizon, n_q)
    out_tr = track(enc_p, enc_s, dec_p0, dec_s)
    assert out_tr.shape == (bsz, horizon, 3)
    out_tr.pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in track.parameters())

    # 1-epoch CPU smoke + checkpoint SHA-256 save/load + tamper rejection.
    rng = np.random.default_rng(11)
    h_np = normalize_xyz(rng.normal(size=(24, 6, 3)))
    gt_np = np.repeat(h_np[:, -1:, :], horizon, axis=1)
    ds_tr = PosOnlyDataset(h_np[:16], gt_np[:16])
    ds_va = PosOnlyDataset(h_np[16:], gt_np[16:])
    ckpt = tmp_path / "pos_tfm.pt"
    res = train_and_evaluate_neural_baseline(
        model_name="pos_transformer",
        dataset_name="synth",
        sal_source="none",
        m_history=5,
        train_ds=ds_tr,
        val_ds=ds_va,
        val_hist_xyz=h_np[16:],
        val_gt_xyz=gt_np[16:],
        checkpoint_path=ckpt,
        max_epochs=1,
        patience=5,
        batch_size=8,
        device="cpu",
        latency_probe=True,
    )
    assert ckpt.is_file()
    assert res["checkpoint_sha256"] == compute_file_sha256(ckpt)
    assert res["online_bs1_ms_p50"] is not None
    loaded_m, _, _, _ = load_neural_checkpoint(ckpt, expected_sha256=res["checkpoint_sha256"], device="cpu")
    with torch.inference_mode():
        p_reload = loaded_m(torch.from_numpy(h_np[16:].astype(np.float32))).numpy()
    assert np.max(np.abs(normalize_xyz(p_reload) - res["val_pred_xyz_64"])) < 1e-6

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_neural_checkpoint(ckpt, expected_sha256="0" * 64, device="cpu")


def _populate_b2_synthetic_env(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    targets = [
        np.array([0.0, 1.0, 0.2]),
        np.array([0.0, -1.0, 0.2]),
        np.array([0.0, 0.2, 1.0]),
        np.array([0.0, -0.2, -1.0]),
        np.array([-1.0, 0.3, 0.2]),
        np.array([0.2, 1.0, -0.4]),
        np.array([0.2, -1.0, 0.4]),
        np.array([-0.5, 0.7, 0.5]),
        np.array([-0.5, -0.7, -0.5]),
        np.array([0.4, 0.8, 0.3]),
    ]
    for v_idx, v in enumerate((*DAVID_V_TRAIN[:2], *DAVID_V_VAL[:2], *DAVID_V_TEST)):
        tgt = targets[v_idx % len(targets)]
        for u_idx, u in enumerate((*DAVID_U_TRAIN[:4], *DAVID_U_TEST[:4])):
            _write_trace(
                data_dir / "david_mmsys18" / "sampled" / v / u,
                _attractor_xyz(62, tgt, jitter=0.02 * ((u_idx % 3) - 1)),
                t0=0.0,
            )
    for v_idx, v in enumerate(FAN_VIDEOS):
        tgt = targets[v_idx % len(targets)]
        for u_idx, u in enumerate((*FAN_U_TRAIN[:4], *FAN_U_TEST[:4])):
            _write_trace(
                data_dir / "fan_nossdav17" / "sampled" / v / u,
                _attractor_xyz(62, tgt, jitter=0.02 * ((u_idx % 3) - 1)),
                t0=1.0 / 30.0,
                clamp_end=True,
            )

    env = dict(os.environ, VPF_DATA_DIR=str(data_dir), RESULTS_DIR=str(results_dir))
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_datasets.py"), "--dataset", "all", "--source", "local"],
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

    # Create mock S1 cells named chronos2 / chronos3_base at xyz_renorm M=15 on val and test so all 7 baselines run.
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
            "15",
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
            "15",
            "--latency-probe",
            "--run-name",
            "test_frozen",
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    for run_sub, splits in (("val_grid", ("val",)), ("test_frozen", ("test", "test_4vid"))):
        rdir = results_dir / "exp1_zeroshot" / run_sub
        recs = [json.loads(l) for l in (rdir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        extra_recs = []
        for r in recs:
            new_mod = "chronos3_base" if r["model"] == "mock_static" else "chronos2"
            old_key = r["key"]
            new_key = old_key.replace(r["model"], new_mod)
            r_new = dict(r, key=new_key, model=new_mod)
            if r_new.get("derived_from_key"):
                r_new["derived_from_key"] = r_new["derived_from_key"].replace(r["model"], new_mod)
            extra_recs.append(r_new)
            src_cell = rdir / "cells" / f"{old_key}.npz"
            dst_cell = rdir / "cells" / f"{new_key}.npz"
            if src_cell.is_file():
                dst_cell.write_bytes(src_cell.read_bytes())
        (rdir / "metrics.jsonl").write_text("\n".join(json.dumps(x) for x in extra_recs) + "\n", encoding="utf-8")

    return data_dir, results_dir, env


def test_exp_b2_baselines_cli_end_to_end_and_guardrails(tmp_path: Path):
    _, results_dir, env = _populate_b2_synthetic_env(tmp_path)
    script = str(REPO_ROOT / "scripts" / "exp_b2_baselines.py")

    # Guardrails: val_cal refuses test split and --frozen-spec; test_frozen refuses --quick and missing spec.
    assert subprocess.run([sys.executable, script, "--mode", "val_cal", "--splits", "test"], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, script, "--mode", "val_cal", "--frozen-spec", str(tmp_path / "x.json")], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, script, "--mode", "test_frozen", "--quick"], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, script, "--mode", "test_frozen"], env=env, cwd=REPO_ROOT).returncode != 0

    # Quick smoke split across cpu then gpu --resume.
    subprocess.run(
        [sys.executable, script, "--mode", "val_cal", "--family", "cpu", "--quick", "--run-name", "colab_quick"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            script,
            "--mode",
            "val_cal",
            "--family",
            "gpu",
            "--quick",
            "--resume",
            "--device",
            "cpu",
            "--run-name",
            "colab_quick",
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    quick_dir = results_dir / "exp_b2_baselines" / "colab_quick"
    assert (quick_dir / "done.marker").is_file()
    quick_recs = [json.loads(l) for l in (quick_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(quick_recs) == 14

    # Full synthetic val_cal (2 epochs for fast CPU smoke) + sanity gates G1/G2/G3.
    val_cmd = [
        sys.executable,
        script,
        "--mode",
        "val_cal",
        "--family",
        "all",
        "--epochs-pos",
        "2",
        "--epochs-track",
        "2",
        "--device",
        "cpu",
        "--run-name",
        "val_cal",
    ]
    subprocess.run(val_cmd, env=env, cwd=REPO_ROOT, check=True)
    val_dir = results_dir / "exp_b2_baselines" / "val_cal"
    assert (val_dir / "done.marker").is_file()
    frozen_path = val_dir / "frozen_baselines.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    assert frozen["sanity_gates"]["G1_finite_unit_norm"]["passed"] is True
    assert frozen["sanity_gates"]["G2_hselect_optimality"]["passed"] is True
    assert frozen["sanity_gates"]["G3_cub360_leakage_and_nontrivial"]["passed"] is True

    # Resume on val_cal is an exact no-op.
    subprocess.run([*val_cmd, "--resume"], env=env, cwd=REPO_ROOT, check=True)
    val_recs = [json.loads(l) for l in (val_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(val_recs) == 14

    # test_frozen once -> 21 subtasks (david/test, david/test_4vid, fan/test x 7 methods).
    test_cmd = [
        sys.executable,
        script,
        "--mode",
        "test_frozen",
        "--family",
        "all",
        "--frozen-spec",
        str(frozen_path),
        "--device",
        "cpu",
        "--run-name",
        "test_frozen",
    ]
    subprocess.run(test_cmd, env=env, cwd=REPO_ROOT, check=True)
    test_dir = results_dir / "exp_b2_baselines" / "test_frozen"
    assert (test_dir / "done.marker").is_file()
    test_recs = [json.loads(l) for l in (test_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(test_recs) == 21
    t4_recs = [r for r in test_recs if r["split"] == "test_4vid"]
    assert len(t4_recs) == 7
    assert all(r["derived_from_key"] is not None and r["n_videos"] == len(DAVID_V_TEST_4VID) for r in t4_recs)
    for r in test_recs:
        with np.load(test_dir / "cells" / f"{r['key']}.npz") as npz:
            assert "pred_xyz_q50" in npz
            assert "trace_ortho_rad_mean" in npz
            norms = np.linalg.norm(npz["pred_xyz_q50"].astype(np.float64), axis=-1)
            assert np.allclose(norms, 1.0, atol=1e-2)

    # Resume on test_frozen is a no-op and --summary-only prints cleanly.
    subprocess.run([*test_cmd, "--resume"], env=env, cwd=REPO_ROOT, check=True)
    assert len([l for l in (test_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]) == 21
    sum_out = subprocess.run(
        [sys.executable, script, "--mode", "val_cal", "--summary-only", "--run-name", "val_cal"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Sanity Gates Summary" in sum_out.stdout


def test_public_repo_anonymity_step2():
    # Construct restricted terms dynamically so this test file contains zero literal leaks.
    tokens = [
        "ic" + "me",
        "ic" + "me2027",
        "ron" + "don",
        "ba" + "n",
        "xia" + "men",
        "uni" + "versity",
        "insti" + "tute",
    ]
    pat = re.compile(r"\b(" + "|".join(tokens) + r")\b", re.IGNORECASE)
    files = [
        REPO_ROOT / "README.md",
        *sorted((REPO_ROOT / "src" / "vpf").glob("*.py")),
        *sorted((REPO_ROOT / "scripts").glob("*.py")),
        *sorted((REPO_ROOT / "docs").glob("*.md")),
        *sorted((REPO_ROOT / "tools").glob("*.py")),
        *sorted((REPO_ROOT / "colab").glob("*.ipynb")),
        Path(__file__),
    ]
    for p in files:
        text = p.read_text(encoding="utf-8")
        m = pat.search(text)
        assert not m, f"Non-anonymous token {m.group(0)!r} found in {p}"
