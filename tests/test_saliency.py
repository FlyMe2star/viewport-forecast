"""Unit tests for leak-free GT_Sal, covariate encodings, and RQ2 counterfactuals."""

import numpy as np
import pytest

from vpf.data import DAVID_U_TEST, DAVID_U_TRAIN, DAVID_V_TEST, DAVID_V_TRAIN, DAVID_V_VAL, SplitEntry, write_split_csv
from vpf.metrics import fibonacci_sphere
from vpf.protocol import normalize_xyz
from vpf.saliency import (
    build_and_cache_gt_sal,
    build_cf_other_video_map,
    build_cf_time_shuffle,
    build_condition_covariate_arrays,
    compute_gaussian_saliency_kernel,
    compute_gt_saliency_sphere,
    cov_dim_for,
    equirect_to_fibonacci_saliency,
    extract_covariates,
    extract_spherical_saliency_features,
    load_saliency_map,
    predict_sal_only_peak1,
)


def _write_trace(path, xyz: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(xyz.shape[0], dtype=np.float64) * 0.2
    np.savetxt(path, np.column_stack([t, xyz]), delimiter=",")


def test_gt_saliency_kernel_and_loo_non_leakage(tmp_path):
    q = fibonacci_sphere(2048)
    data_dir = tmp_path / "data"
    ds = "david_mmsys18"

    u_train = list(DAVID_U_TRAIN[:4])
    u_test = list(DAVID_U_TEST[:3])
    v_val = DAVID_V_VAL[0]
    v_test = DAVID_V_TEST[0]

    rng = np.random.default_rng(7)
    train_traces = {}
    for vid in (DAVID_V_TRAIN[0], v_val, v_test):
        for uid in u_train:
            ang = rng.uniform(0.0, 0.5, size=(60,))
            xyz = normalize_xyz(np.stack([np.cos(ang), np.sin(ang), np.full(60, 0.2)], axis=-1))
            _write_trace(data_dir / ds / "sampled" / vid / uid, xyz)
            if vid == v_val:
                train_traces[(vid, uid)] = xyz

    # Deliberately write NaN garbage to U_test trace files: GT_Sal build & load MUST never read them!
    for vid in (v_val, v_test):
        for uid in u_test:
            bad = np.full((60, 3), np.nan)
            _write_trace(data_dir / ds / "sampled" / vid / uid, bad)

    write_split_csv(
        data_dir / ds / "splits" / "train.csv",
        [SplitEntry(DAVID_V_TRAIN[0], u, 60, 30, 35) for u in u_train],
    )
    write_split_csv(
        data_dir / ds / "splits" / "val.csv",
        [SplitEntry(v_val, u, 60, 30, 35) for u in u_train],
    )
    write_split_csv(
        data_dir / ds / "splits" / "test.csv",
        [SplitEntry(v_test, u, 60, 30, 35) for u in u_test],
    )

    info = build_and_cache_gt_sal(ds, root=data_dir)
    assert info["u_train_count"] == 4

    # LOO on val matches naive exclusion of target user to float32 precision.
    target_u = u_train[1]
    sal_loo = load_saliency_map(ds, v_val, user_id=target_u, signal="gt_sal", root=data_dir, q=q)
    sal_naive = compute_gt_saliency_sphere(
        {uid: train_traces[(v_val, uid)] for uid in u_train},
        target_user_id=target_u,
        q=q,
    )
    assert sal_loo.shape == (60, 2048)
    assert np.allclose(sal_loo, sal_naive, atol=1e-6)

    # Test uses full U_train without touching U_test.
    sal_test_u0 = load_saliency_map(ds, v_test, user_id=u_test[0], signal="gt_sal", root=data_dir, q=q)
    sal_test_u1 = load_saliency_map(ds, v_test, user_id=u_test[1], signal="gt_sal", root=data_dir, q=q)
    assert np.allclose(sal_test_u0, sal_test_u1, atol=1e-12)

    # Single-point kernel peaks at 1.0 when query matches lattice point.
    k0 = compute_gaussian_saliency_kernel(q[17], q=q)
    assert np.isclose(k0[17], 1.0, atol=1e-12)
    assert np.argmax(k0) == 17


def test_covariate_encodings_and_sal_only_peak1():
    q = fibonacci_sphere(2048)
    # Sharp peak at q[100] and uniform map.
    k_sharp = compute_gaussian_saliency_kernel(q[100:102], q=q)
    k_uniform = np.ones((2, 2048), dtype=np.float64)

    c_xyz_p = extract_covariates(k_sharp, "xyz_renorm", "peak1", q=q)
    c_xyz_r = extract_covariates(k_sharp, "xyz_renorm", "res_peak1", q=q)
    c_ang_p = extract_covariates(k_sharp, "yaw_pitch_unwrap", "peak1", q=q)
    c_ang_r = extract_covariates(k_sharp, "yaw_pitch_unwrap", "res_peak1", q=q)

    assert c_xyz_p.shape == (2, 4)
    assert c_xyz_r.shape == (2, 7)
    assert c_ang_p.shape == (2, 3)
    assert c_ang_r.shape == (2, 6)
    assert cov_dim_for("xyz_renorm", "peak1") == 4
    assert cov_dim_for("xyz_renorm", "res_peak1") == 7
    assert cov_dim_for("yaw_pitch_unwrap", "peak1") == 3
    assert cov_dim_for("yaw_pitch_unwrap", "res_peak1") == 6

    assert 0.2 < c_xyz_p[0, 3] <= 1.0
    c_uni = extract_covariates(k_uniform, "xyz_renorm", "res_peak1", q=q)
    assert np.allclose(c_uni[:, 3], 0.0, atol=1e-6)
    assert np.all(np.linalg.norm(c_xyz_r[:, 4:7], axis=-1) <= 1.0 + 1e-9)

    pred_sal = predict_sal_only_peak1(k_sharp, q=q)
    assert np.allclose(pred_sal[0], q[100], atol=1e-12)
    assert np.allclose(pred_sal[1], q[101], atol=1e-12)


def test_counterfactuals_derangement_and_past_invariance():
    pi = build_cf_other_video_map(["v_b", "v_a", "v_c"])
    assert pi == {"v_a": "v_b", "v_b": "v_c", "v_c": "v_a"}
    assert all(k != v for k, v in pi.items())

    q = fibonacci_sphere(2048)
    # Build two distinct synthetic video saliency sequences of length 100.
    sal_a = np.stack([compute_gaussian_saliency_kernel(q[(t * 13) % 2048], q=q) for t in range(100)], axis=0)
    sal_b = np.stack([compute_gaussian_saliency_kernel(q[(500 + t * 19) % 2048], q=q) for t in range(100)], axis=0)

    # Time shuffle preserves past [i-5 : i+1] identically while altering future blocks.
    p_shuf, f_shuf = build_cf_time_shuffle(
        sal_a,
        origin_idx=35,
        m_history=5,
        horizon=25,
        mode="block_video",
        cf_seed=42,
        dataset="david_mmsys18",
        video_id="v_a",
        user_id="u_0",
    )
    assert p_shuf.shape == (6, 2048)
    assert f_shuf.shape == (25, 2048)
    assert np.allclose(p_shuf, sal_a[30:36], atol=1e-12)
    assert not np.allclose(f_shuf, sal_a[36:61])

    # Frame-future shuffle is exact permutation of sal_a[36:61] with no fixed points.
    p_fr, f_fr = build_cf_time_shuffle(
        sal_a,
        origin_idx=35,
        m_history=5,
        horizon=25,
        mode="frame_future",
        cf_seed=42,
        dataset="david_mmsys18",
        video_id="v_a",
        user_id="u_0",
    )
    assert np.allclose(p_fr, sal_a[30:36], atol=1e-12)
    assert np.allclose(np.sort(f_fr, axis=0), np.sort(sal_a[36:61], axis=0), atol=1e-12)
    assert not np.any(np.all(np.isclose(f_fr, sal_a[36:61]), axis=1))

    # Condition builder preserves exact past covariates across factual, cf_other_video, and cf_time_shuffle
    # even under `yaw_pitch_unwrap`!
    feats = {
        ("v_a", "*"): extract_spherical_saliency_features(sal_a, q=q),
        ("v_b", "*"): extract_spherical_saliency_features(sal_b, q=q),
    }
    common = dict(
        dataset="david_mmsys18",
        video_ids=["v_a", "v_b"],
        user_ids=["u1", "u2"],
        origin_indices=np.array([35, 40]),
        m_history=5,
        horizon=25,
        coord_mode="yaw_pitch_unwrap",
        cov_repr="res_peak1",
        features_by_pair=feats,
        other_video_map={"v_a": "v_b", "v_b": "v_a"},
        shuffle_mode="block_video",
        cf_seed=42,
        shared_user_key=True,
    )
    p_fac, f_fac = build_condition_covariate_arrays(condition="factual", **common)
    p_ov, f_ov = build_condition_covariate_arrays(condition="cf_other_video", **common)
    p_ts, f_ts = build_condition_covariate_arrays(condition="cf_time_shuffle", **common)

    assert p_fac.shape == (2, 6, 6)
    assert f_fac.shape == (2, 25, 6)
    assert np.allclose(p_fac, p_ov, atol=1e-12)
    assert np.allclose(p_fac, p_ts, atol=1e-12)
    assert not np.allclose(f_fac, f_ov)
    assert not np.allclose(f_fac, f_ts)


def test_equirect_to_fibonacci_saliency():
    q = fibonacci_sphere(2048)
    img = np.zeros((2, 32, 64), dtype=np.float64)
    img[0, 16, 32] = 10.0  # near equator, theta ~ pi -> (-1, 0, 0)
    img[1, 0, 0] = 5.0  # near north pole -> (0, 0, 1)
    mapped = equirect_to_fibonacci_saliency(img, q=q)
    assert mapped.shape == (2, 2048)
    assert np.all(mapped >= 0.0)
    assert q[np.argmax(mapped[0]), 0] < -0.9
    assert q[np.argmax(mapped[1]), 2] > 0.9
    with pytest.raises(ValueError):
        build_cf_other_video_map(["only_one"])
