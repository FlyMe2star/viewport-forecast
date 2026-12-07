"""Pure-CPU unit and end-to-end tests for Batch 2 Step 4 horizon-adaptive fusion."""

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
    load_split,
    load_split_windows_with_indices,
    select_quick_subset,
)
from vpf.horizon_blend import (
    H0_WEIGHT_GRID,
    H2A_BETA_GRID,
    H2B_BETA_GRID,
    H2B_KAPPA_LOC_GRID,
    H2C_BETA_GRID,
    H2C_KAPPA_GRID,
    H3_DAMPED_PAIRS,
    H3_SIMPLEX_WEIGHTS,
    H4_GAMMA_C_GRID,
    H4_GAMMA_U_GRID,
    _eval_2way_errs_from_stats,
    _eval_3way_simplex_table_by_video,
    _eval_h2_sphere_sweep_dataset,
    _precompute_2way_pair_stats,
    apply_h4_gate_weights,
    apply_horizon_blend,
    blend_2way,
    blend_chordal_2way,
    blend_chordal_3way,
    calibrate_horizon_blend_scope,
    compute_sal_power_anchor,
    compute_sphere_post_anchor_from_sequences,
    compute_vmf_horizon_from_sequences,
    damped_motion_anchor,
    evaluate_val_gate_b2,
    fit_h4_standardizer,
    global_sal_params_b2,
    no_conc_params_b2,
    no_content_params_b2,
    no_static_params_b2,
    no_ugate_params_b2,
    probe_horizon_blend_latency_bs1,
    select_h0_from_error_table,
    select_scope_b2,
    solve_monotone_dp,
    standardize_h4_covariates,
    weibull_horizon_weights,
)
from vpf.io_utils import REPO_ROOT
from vpf.metrics import aggregate_horizon_metrics, fibonacci_sphere, orthodromic_distance_rad
from vpf.protocol import DEFAULT_PROTOCOL, normalize_xyz
from vpf.saliency import compute_gaussian_saliency_kernel, extract_spherical_saliency_features


def test_lazy_import_vpf_horizon_blend_no_heavy_deps():
    code = (
        "import sys; import vpf; import vpf.horizon_blend; "
        "loaded = [m for m in ('torch', 'chronos', 'timesfm', 'pandas', 'matplotlib') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True)


def test_grid_sizes_and_h0_exact_recovery_and_tie_break():
    assert len(H0_WEIGHT_GRID) == 21
    assert len(H2A_BETA_GRID) == 6
    assert len(H2B_BETA_GRID) * len(H2B_KAPPA_LOC_GRID) == 24
    assert len(H2C_BETA_GRID) * len(H2C_KAPPA_GRID) == 44
    assert len(H3_DAMPED_PAIRS) == 10
    assert len(H3_SIMPLEX_WEIGHTS) == 231
    assert len(H4_GAMMA_U_GRID) * len(H4_GAMMA_C_GRID) == 25

    # 1. Scalar dot/cross fast evaluator matches full 3D blend_2way + orthodromic_distance_rad to < 1e-12
    # on random AND edge-case (coincident & antipodal) vectors across chordal and SLERP.
    rng = np.random.default_rng(101)
    m = normalize_xyz(rng.normal(size=(16, 25, 3)))
    s = normalize_xyz(rng.normal(size=(16, 25, 3)))
    g = normalize_xyz(rng.normal(size=(16, 25, 3)))
    m[0, 0] = np.array([1.0, 0.0, 0.0])
    s[0, 0] = np.array([-1.0, 0.0, 0.0])  # antipodal
    m[0, 1] = np.array([0.0, 1.0, 0.0])
    s[0, 1] = np.array([0.0, 1.0, 0.0])  # coincident

    for geom in ("chordal", "slerp"):
        st = _precompute_2way_pair_stats(m, s, g, geom=geom)
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):
            direct = orthodromic_distance_rad(blend_2way(m, s, w, geom=geom), g)
            fast = _eval_2way_errs_from_stats(st, np.asarray(w, dtype=np.float64))
            assert np.allclose(fast, direct, atol=1e-12)

    # 2. H0 exact recovery & tie-break toward larger w within 1e-12.
    e_hk = np.full((25, 21), 1.0, dtype=np.float64)
    for h in range(25):
        target_w = 1.0 if h < 8 else (0.60 if h < 16 else 0.0)
        for k, w in enumerate(H0_WEIGHT_GRID):
            e_hk[h, k] = 0.2 + abs(w - target_w)
    # Create tie within 5e-13 at h=12 between w=0.60 (k=12) and w=0.90 (k=18).
    e_hk[12, 18] = e_hk[12, 12] + 5e-13
    idx, w_sel = select_h0_from_error_table(e_hk)
    assert np.allclose(w_sel[:8], 1.0)
    assert np.isclose(w_sel[12], 0.90)  # broken toward larger w!
    assert np.allclose(w_sel[16:], 0.0)
    assert idx[12] == 18


def test_h1a_weibull_and_h1b_viterbi_dp_monotonicity_and_zero_penalty_match():
    w_weib = weibull_horizon_weights(0.15, 2.0, 1.5)
    assert w_weib.shape == (25,)
    assert np.all(np.diff(w_weib) <= 0.0)
    assert 0.15 <= w_weib[-1] < w_weib[0] <= 1.0

    # When unconstrained H0 is already monotonically non-increasing, DP with lambda_tv=0 matches H0 bit-for-bit.
    rng = np.random.default_rng(202)
    e_mono = np.full((25, 21), 1.0, dtype=np.float64)
    w_true = np.array([round(max(0.0, 1.0 - 0.05 * (h // 2)) * 20) / 20.0 for h in range(25)])
    for h in range(25):
        for k, w in enumerate(H0_WEIGHT_GRID):
            e_mono[h, k] = 0.1 + 0.5 * (w - w_true[h]) ** 2
    idx_h0, w_h0 = select_h0_from_error_table(e_mono)
    idx_dp0, w_dp0 = solve_monotone_dp(e_mono, H0_WEIGHT_GRID, lambda_tv=0.0)
    assert np.array_equal(idx_dp0, idx_h0)
    assert np.array_equal(w_dp0, w_h0)

    # Non-monotone spike: verify global monotonicity and exact brute-force optimality on H=4.
    e_small = rng.uniform(0.1, 1.0, size=(4, 5))
    vals_small = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    lam = 0.05
    idx_dp, w_dp = solve_monotone_dp(e_small, vals_small, lambda_tv=lam)
    assert np.all(np.diff(w_dp) <= 1e-15)

    best_obj = math.inf
    for i0 in range(5):
        for i1 in range(i0 + 1):
            for i2 in range(i1 + 1):
                for i3 in range(i2 + 1):
                    ws = vals_small[[i0, i1, i2, i3]]
                    obj = (
                        e_small[0, i0] + e_small[1, i1] + e_small[2, i2] + e_small[3, i3]
                    ) / 4.0 + lam * float(np.sum(np.diff(ws) ** 2))
                    if obj < best_obj:
                        best_obj = obj
    dp_obj = float(np.mean(e_small[np.arange(4), idx_dp])) + lam * float(np.sum(np.diff(w_dp) ** 2))
    assert np.isclose(dp_obj, best_obj, atol=1e-12)


def test_h2_limits_multimodal_selection_unit_norm_and_sweep_parity():
    q = fibonacci_sphere(2048)
    rng = np.random.default_rng(303)

    # 1. H2a at beta=inf recovers peak1 bit-for-bit; all-zero saliency stays finite & unit-normalized.
    sal = np.stack([compute_gaussian_saliency_kernel(q[(t * 19) % 2048], q=q) for t in range(10)], axis=0)
    pk1 = normalize_xyz(q[np.argmax(sal, axis=-1)])
    anc_inf, fb_inf = compute_sal_power_anchor(sal, beta=math.inf, q=q, return_fallbacks=True)
    assert fb_inf == 0
    assert np.array_equal(anc_inf, pk1)

    sal_zero = np.zeros((4, 2048), dtype=np.float64)
    anc_z = compute_sal_power_anchor(sal_zero, beta=2.0, q=q)
    assert np.all(np.isfinite(anc_z))
    assert np.allclose(np.linalg.norm(anc_z, axis=-1), 1.0, atol=1e-12)

    # 2. Multimodal scene: near peak vs far opposite peak -> H2b (kappa_loc > 0) locks onto nearer mode!
    m_single = np.tile(np.array([1.0, 0.0, 0.0]), (1, 1, 1))
    near_pk = normalize_xyz(np.array([0.85, 0.52, 0.0]))
    far_pk = normalize_xyz(np.array([-0.85, -0.52, 0.0]))
    sal_bi = (
        compute_gaussian_saliency_kernel(near_pk, q=q, sigma_rad=0.1)
        + compute_gaussian_saliency_kernel(far_pk, q=q, sigma_rad=0.1)
    )
    sal_seq_bi = {("v0", "u0"): np.tile(sal_bi[None, :], (40, 1))}
    anc_k0, _ = compute_sphere_post_anchor_from_sequences(
        m_single,
        sal_seq_by_pair=sal_seq_bi,
        pair_keys=[("v0", "u0")],
        origin_indices=np.array([5]),
        beta=1.0,
        kappa_loc=0.0,
        q=q,
    )
    anc_h2a_b1 = compute_sal_power_anchor(sal_bi[None, :], beta=1.0, q=q)
    assert orthodromic_distance_rad(anc_k0[0, 0], anc_h2a_b1[0]) < 1e-4

    anc_k4, _ = compute_sphere_post_anchor_from_sequences(
        m_single,
        sal_seq_by_pair=sal_seq_bi,
        pair_keys=[("v0", "u0")],
        origin_indices=np.array([5]),
        beta=1.0,
        kappa_loc=4.0,
        q=q,
    )
    assert orthodromic_distance_rad(anc_k4[0, 0], near_pk) < 0.15
    assert orthodromic_distance_rad(anc_k4[0, 0], far_pk) > 2.4

    # 3. Sweep evaluator parity against direct H2b and H2c calls (< 1e-12).
    pred = normalize_xyz(rng.normal(size=(6, 25, 3)))
    gt = normalize_xyz(rng.normal(size=(6, 25, 3)))
    sal_seq = {("v0", "u0"): rng.uniform(0.0, 1.0, size=(70, 2048)).astype(np.float32)}
    oi = np.array([10, 14, 18, 22, 26, 30], dtype=np.int64)
    pkeys = [("v0", "u0")] * 6
    vids = ["v0"] * 6
    s_beta = {
        float(b): np.stack(
            [compute_sal_power_anchor(sal_seq[("v0", "u0")][i + 1 : i + 26], beta=float(b), q=q) for i in oi],
            axis=0,
        )
        for b in H2C_BETA_GRID
    }
    sw = _eval_h2_sphere_sweep_dataset(
        pred_xyz=pred,
        gt_xyz=gt,
        sal_seq_by_pair=sal_seq,
        pair_keys=pkeys,
        origin_indices=oi,
        video_ids=vids,
        q_u=q,
        s_beta_h2c_by_beta=s_beta,
        chunk_origins=2,
    )
    # Check H2b at (beta=2.0, kappa_loc=4.0, w=0.35).
    bi_b = sw["h2b_betas"].index(2.0)
    ki_b = sw["h2b_kappas"].index(4.0)
    wi_b = list(H0_WEIGHT_GRID).index(0.35)
    anc_dir, _ = compute_sphere_post_anchor_from_sequences(
        pred, sal_seq_by_pair=sal_seq, pair_keys=pkeys, origin_indices=oi, beta=2.0, kappa_loc=4.0, q=q
    )
    err_dir_b = np.mean(orthodromic_distance_rad(blend_chordal_2way(pred, anc_dir, 0.35), gt), axis=0)
    err_sw_b = sw["vid_sum_h2b"][0, bi_b, ki_b, :, wi_b] / 6.0
    assert np.allclose(err_sw_b, err_dir_b, atol=1e-12)

    # Check H2c at (beta=1.0, kappa_h=8.0 across all horizons).
    bi_c = sw["h2c_betas"].index(1.0)
    ki_c = sw["h2c_kappas"].index(8.0)
    pred_c, _ = compute_vmf_horizon_from_sequences(
        pred, sal_seq_by_pair=sal_seq, pair_keys=pkeys, origin_indices=oi, beta=1.0, kappa_h=[8.0] * 25, q=q
    )
    err_dir_c = np.mean(orthodromic_distance_rad(pred_c, gt), axis=0)
    err_sw_c = sw["vid_sum_h2c"][0, bi_c, ki_c, :] / 6.0
    assert np.allclose(err_sw_c, err_dir_c, atol=1e-12)


def test_h3_h4_exact_nested_reductions_and_ablation_helpers():
    rng = np.random.default_rng(404)
    m = normalize_xyz(rng.normal(size=(8, 25, 3)))
    p0 = normalize_xyz(rng.normal(size=(8, 3)))
    pk1 = normalize_xyz(rng.normal(size=(8, 25, 3)))
    gt = normalize_xyz(rng.normal(size=(8, 25, 3)))
    sp = rng.uniform(0.1, 1.2, size=(8, 25))
    conc = rng.uniform(0.1, 0.9, size=(8, 25))

    # 1. H3_damped with eta_max=0.0 recovers m bit-for-bit.
    m_d0, fb0 = damped_motion_anchor(m, p0, eta_max=0.0, tau_eta=2.0, return_fallbacks=True)
    assert fb0 == 0
    assert np.array_equal(m_d0, m)

    # 2. H3 simplex with w_st=0 matches 2-way chordal blend, and 3-way table matches direct eval to < 1e-12.
    w_mot = np.linspace(0.9, 0.1, 25)
    w_sal = 1.0 - w_mot
    out_3 = blend_chordal_3way(m, p0, pk1, w_mot, np.zeros(25), w_sal)
    out_2 = blend_chordal_2way(m, pk1, w_mot)
    assert np.allclose(out_3, out_2, atol=1e-12)

    tab_3 = _eval_3way_simplex_table_by_video(m, p0, pk1, gt, ["v0"] * 8)
    k_idx = H3_SIMPLEX_WEIGHTS.index((0.50, 0.25, 0.25))
    direct_3 = np.mean(orthodromic_distance_rad(blend_chordal_3way(m, p0, pk1, 0.50, 0.25, 0.25), gt), axis=0)
    assert np.allclose(tab_3["vid_sum"][0, :, k_idx] / 8.0, direct_3, atol=1e-12)

    # 3. H4 with (gamma_u=0, gamma_c=0) reduces identically to ungated weights (including 0.0 and 1.0).
    std = fit_h4_standardizer(sp, conc)
    s_t, c_t = standardize_h4_covariates(sp, conc, std)
    w_base = np.concatenate([[1.0, 0.0], np.linspace(0.9, 0.1, 23)])
    w_g0 = apply_h4_gate_weights(w_base, s_t, c_t, gamma_u=0.0, gamma_c=0.0)
    assert np.array_equal(w_g0, np.broadcast_to(w_base[None, :], (8, 25)))

    params_h4 = {
        "candidate_id": "H4_peak1",
        "sal_mode": "peak1",
        "beta": "inf",
        "kappa_loc": 0.0,
        "eta_max": 0.0,
        "tau_eta": 1.0,
        "geom": "chordal",
        "w_motion": w_base.tolist(),
        "w_static": [0.0] * 25,
        "w_content": (1.0 - w_base).tolist(),
        "gamma_u": 0.0,
        "gamma_c": 0.0,
        "standardizer": std,
    }
    pred_h4_0 = apply_horizon_blend(m, sp, p0, params=params_h4, peak1_xyz=pk1, concentration=conc)
    assert np.allclose(pred_h4_0, blend_chordal_2way(m, pk1, w_base), atol=1e-12)

    # Ablation parameter transformers.
    p_full = dict(params_h4, sal_mode="sphere_post", beta=1.0, kappa_loc=2.0, eta_max=0.3, gamma_u=0.3, gamma_c=0.6)
    assert no_content_params_b2(p_full)["w_content"] == [0.0] * 25
    assert no_static_params_b2(p_full)["eta_max"] == 0.0
    assert global_sal_params_b2(p_full)["kappa_loc"] == 0.0
    assert no_ugate_params_b2(p_full)["gamma_u"] == 0.0
    assert no_conc_params_b2(p_full)["gamma_c"] == 0.0


def test_variable_length_cf_other_video_wrap_and_time_shuffle_in_horizon_blend():
    q = fibonacci_sphere(2048)
    sal_long = np.stack([compute_gaussian_saliency_kernel(q[(t * 17) % 2048], q=q) for t in range(130)], axis=0)
    sal_short = np.stack([compute_gaussian_saliency_kernel(q[(300 + t * 23) % 2048], q=q) for t in range(86)], axis=0)
    seq_by_pair = {("v_long", "*"): sal_long.astype(np.float32), ("v_short", "*"): sal_short.astype(np.float32)}

    m = np.tile(np.array([1.0, 0.0, 0.0]), (1, 25, 1))
    sp = np.full((1, 25), 0.4, dtype=np.float64)
    p0 = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    oi = np.array([95], dtype=np.int64)

    params_h2b = {
        "candidate_id": "H2b",
        "sal_mode": "sphere_post",
        "beta": 1.0,
        "kappa_loc": 2.0,
        "eta_max": 0.0,
        "tau_eta": 1.0,
        "geom": "chordal",
        "w_motion": [0.5] * 25,
        "w_static": [0.0] * 25,
        "w_content": [0.5] * 25,
        "gamma_u": 0.0,
        "gamma_c": 0.0,
    }
    with pytest.raises(ValueError, match="out of bounds"):
        apply_horizon_blend(
            m, sp, p0, params=params_h2b, sal_seq_by_pair=seq_by_pair, pair_keys=[("v_short", "*")], origin_indices=oi, wrap=False, q=q
        )

    out_wrap, fb_w = apply_horizon_blend(
        m, sp, p0, params=params_h2b, sal_seq_by_pair=seq_by_pair, pair_keys=[("v_short", "*")], origin_indices=oi, wrap=True, q=q, return_fallbacks=True
    )
    assert fb_w == 0
    assert out_wrap.shape == (1, 25, 3)
    assert np.allclose(np.linalg.norm(out_wrap, axis=-1), 1.0, atol=1e-12)

    # Also verify H2c wraps cleanly on shorter donor video.
    params_h2c = {"sal_mode": "vmf_horizon", "beta": 1.0, "kappa_h": [4.0] * 25}
    out_c = apply_horizon_blend(
        m, sp, p0, params=params_h2c, sal_seq_by_pair=seq_by_pair, pair_keys=[("v_short", "*")], origin_indices=oi, wrap=True, q=q
    )
    assert out_c.shape == (1, 25, 3)
    assert np.allclose(np.linalg.norm(out_c, axis=-1), 1.0, atol=1e-12)


def test_discard_rule_scope_selection_and_val_gate_stop_triggers():
    q = fibonacci_sphere(2048)

    # 1. Synthetic val calibration where H2b (multimodal near-mode) clearly beats H0 (global peak1 tricked by decoy).
    datasets = ("david_mmsys18", "fan_nossdav17", "xu_pami18")
    ds_inputs = {}
    s1_1s = {}
    for ds_i, ds in enumerate(datasets):
        n = 16
        t_len = 80
        near_dir = normalize_xyz(np.array([0.82, 0.55, 0.1 * ds_i]))
        far_decoy = normalize_xyz(np.array([-0.82, -0.55, -0.1 * ds_i]))
        # Decoy slightly stronger so peak1 picks far_decoy, while true viewer follows near_dir!
        sal_frame = (
            1.15 * compute_gaussian_saliency_kernel(far_decoy, q=q, sigma_rad=0.1)
            + 1.00 * compute_gaussian_saliency_kernel(near_dir, q=q, sigma_rad=0.1)
        ).astype(np.float32)
        sal_seq = {(v, "*"): np.tile(sal_frame[None, :], (t_len, 1)) for v in ("v0", "v1")}
        feats = extract_spherical_saliency_features(sal_frame[None, :], q=q)
        pk1_frame = feats["peak1_xyz"][0]
        conc_frame = float(feats["concentration"][0])

        oi = np.repeat(np.arange(30, 38, dtype=np.int64), 2)
        vids = ["v0" if i % 2 == 0 else "v1" for i in range(n)]
        pkeys = [(v, "*") for v in vids]
        p0 = np.tile(np.array([1.0, 0.0, 0.0]), (n, 1))
        m_hat = np.tile(normalize_xyz(np.array([0.92, 0.39, 0.0])), (n, 25, 1))
        gt = np.tile(near_dir, (n, 25, 1))
        s1_1s[ds] = float(np.mean(orthodromic_distance_rad(m_hat, gt)[:, 4]))
        ds_inputs[ds] = {
            "pred_xyz": m_hat,
            "pred_spread_rad": np.full((n, 25), 0.3),
            "static_xyz": p0,
            "peak1_xyz": np.tile(pk1_frame, (n, 25, 1)),
            "concentration": np.full((n, 25), conc_frame),
            "gt_xyz": gt,
            "video_ids": vids,
            "sal_seq_by_pair": sal_seq,
            "pair_keys": pkeys,
            "origin_indices": oi,
        }

    cal = calibrate_horizon_blend_scope(scope="pooled", dataset_inputs=ds_inputs, s1_val_1s_by_ds=s1_1s, q=q)
    # H2b/H2c beats H0 cleanly, whereas H3/H4 add nothing over H2b and must be discarded!
    assert cal["winner"]["candidate_id"] in ("H2b", "H2c")
    assert cal["winner"]["macro_mean_all"] < cal["h0"]["macro_mean_all"] - 0.05
    assert cal["lodo_diagnostic"] is not None
    by_id = {c["candidate_id"]: c for c in cal["candidates"]}
    if "H2b+H3" in by_id:
        assert by_id["H2b+H3"]["retained"] is False

    # 2. Every-Dataset Val Gate PASS vs STOP-2A (cub360) vs STOP-2B (track) vs cb_sal N/A vs V4/V5.
    tr_ok = {ds: np.full(12, 0.50) for ds in datasets}
    tr_base = {ds: np.full(12, 0.65) for ds in datasets}
    rec_ok = {ds: {"ortho_rad_mean_all": 0.50, "ortho_rad_1s": 0.30, "n_norm_fallbacks": 0, "max_norm_err": 1e-15, "n_origins": 100, "fusion_bs1_ms_p50": 0.8} for ds in datasets}
    rec_base = {ds: {"ortho_rad_mean_all": 0.65, "ortho_rad_1s": 0.30} for ds in datasets}
    cf_ok = {ds: {"ortho_rad_mean_all": 0.70} for ds in datasets}
    cub_pass = {ds: {"ortho_rad_mean_all": 0.55} for ds in datasets}
    cub_tr = {ds: np.full(12, 0.55) for ds in datasets}
    track_pass = {"xu_pami18": {"ortho_rad_mean_all": 0.49}}
    track_tr_pass = {"xu_pami18": np.full(12, 0.49)}

    g_pass = evaluate_val_gate_b2(
        datasets=datasets, sal_source="gt_sal", primary_model="chronos3_base",
        cand_val_by_ds=rec_ok, cand_trace_all_by_ds=tr_ok,
        s1_val_by_ds=rec_base, s1_trace_all_by_ds=tr_base,
        static_val_by_ds=rec_base, static_trace_all_by_ds=tr_base,
        sal_peak1_val_by_ds=rec_base, sal_peak1_trace_all_by_ds=tr_base,
        hselect_val_by_ds=rec_base, hselect_trace_all_by_ds=tr_base,
        cub360_val_by_ds=cub_pass, cub360_trace_all_by_ds=cub_tr,
        track_val_by_ds=track_pass, track_trace_all_by_ds=track_tr_pass,
        cf_other_val_by_ds=cf_ok, cf_time_val_by_ds=cf_ok, n_boot=200,
    )
    assert g_pass["val_gate_verdict"] == "PASS_TO_FREEZE"

    # Losing to cub360_style on ANY single dataset -> STOP_CONDITION_2A_CUB360!
    cub_fail_xu = {**cub_pass, "xu_pami18": {"ortho_rad_mean_all": 0.49}}
    cub_tr_fail = {**cub_tr, "xu_pami18": np.full(12, 0.49)}
    g_stop_cub = evaluate_val_gate_b2(
        datasets=datasets, sal_source="gt_sal", primary_model="chronos3_base",
        cand_val_by_ds=rec_ok, cand_trace_all_by_ds=tr_ok,
        s1_val_by_ds=rec_base, s1_trace_all_by_ds=tr_base,
        static_val_by_ds=rec_base, static_trace_all_by_ds=tr_base,
        sal_peak1_val_by_ds=rec_base, sal_peak1_trace_all_by_ds=tr_base,
        hselect_val_by_ds=rec_base, hselect_trace_all_by_ds=tr_base,
        cub360_val_by_ds=cub_fail_xu, cub360_trace_all_by_ds=cub_tr_fail,
        track_val_by_ds=track_pass, track_trace_all_by_ds=track_tr_pass,
        cf_other_val_by_ds=cf_ok, cf_time_val_by_ds=cf_ok, n_boot=200,
    )
    assert g_stop_cub["val_gate_verdict"] == "STOP_FOR_RESEARCHER"
    assert "STOP_CONDITION_2A_CUB360" in g_stop_cub["stop_reasons"]

    # Under cb_sal, V1 is N/A while V2-V5 still apply!
    g_cb = evaluate_val_gate_b2(
        datasets=datasets, sal_source="cb_sal", primary_model="chronos3_base",
        cand_val_by_ds=rec_ok, cand_trace_all_by_ds=tr_ok,
        s1_val_by_ds=rec_base, s1_trace_all_by_ds=tr_base,
        static_val_by_ds=rec_base, static_trace_all_by_ds=tr_base,
        sal_peak1_val_by_ds=rec_base, sal_peak1_trace_all_by_ds=tr_base,
        hselect_val_by_ds=rec_base, hselect_trace_all_by_ds=tr_base,
        cub360_val_by_ds=None, cub360_trace_all_by_ds=None,
        track_val_by_ds=track_pass, track_trace_all_by_ds=track_tr_pass,
        cf_other_val_by_ds=cf_ok, cf_time_val_by_ds=cf_ok, n_boot=200,
    )
    assert g_cb["val_gate_verdict"] == "PASS_TO_FREEZE"
    assert g_cb["V1_cub360_style"]["status"] == "N/A (cb_sal)"

    # Clearly losing to TRACK on xu_pami18 (> +0.0200 and ci95_lo > 0) -> STOP_CONDITION_2B_TRACK!
    g_stop_tr = evaluate_val_gate_b2(
        datasets=datasets, sal_source="gt_sal", primary_model="chronos3_base",
        cand_val_by_ds=rec_ok, cand_trace_all_by_ds=tr_ok,
        s1_val_by_ds=rec_base, s1_trace_all_by_ds=tr_base,
        static_val_by_ds=rec_base, static_trace_all_by_ds=tr_base,
        sal_peak1_val_by_ds=rec_base, sal_peak1_trace_all_by_ds=tr_base,
        hselect_val_by_ds=rec_base, hselect_trace_all_by_ds=tr_base,
        cub360_val_by_ds=cub_pass, cub360_trace_all_by_ds=cub_tr,
        track_val_by_ds={"xu_pami18": {"ortho_rad_mean_all": 0.45}},
        track_trace_all_by_ds={"xu_pami18": np.full(12, 0.45)},
        cf_other_val_by_ds=cf_ok, cf_time_val_by_ds=cf_ok, n_boot=200,
    )
    assert g_stop_tr["val_gate_verdict"] == "STOP_FOR_RESEARCHER"
    assert "STOP_CONDITION_2B_TRACK" in g_stop_tr["stop_reasons"]

    # V5 latency fail (> 10.0 ms).
    rec_slow = {**rec_ok, "fan_nossdav17": {**rec_ok["fan_nossdav17"], "fusion_bs1_ms_p50": 12.5}}
    g_slow = evaluate_val_gate_b2(
        datasets=datasets, sal_source="gt_sal", primary_model="chronos3_base",
        cand_val_by_ds=rec_slow, cand_trace_all_by_ds=tr_ok,
        s1_val_by_ds=rec_base, s1_trace_all_by_ds=tr_base,
        static_val_by_ds=rec_base, static_trace_all_by_ds=tr_base,
        sal_peak1_val_by_ds=rec_base, sal_peak1_trace_all_by_ds=tr_base,
        hselect_val_by_ds=rec_base, hselect_trace_all_by_ds=tr_base,
        cub360_val_by_ds=cub_pass, cub360_trace_all_by_ds=cub_tr,
        track_val_by_ds=track_pass, track_trace_all_by_ds=track_tr_pass,
        cf_other_val_by_ds=cf_ok, cf_time_val_by_ds=cf_ok, n_boot=200,
    )
    assert g_slow["val_gate_verdict"] == "STOP_FOR_RESEARCHER"
    assert "V5_HYGIENE_OR_LATENCY_FAIL" in g_slow["stop_reasons"]

    # Scope selection: pooled wins if both eligible and gain < 0.0050; per_dataset wins if gain >= 0.0050.
    sc_res = {
        "pooled": {"winner": {"candidate_id": "H2b", "method_name": "hblend_sphere_post", "macro_mean_all": 0.502}},
        "per_dataset": {"winner": {"candidate_id": "H2b", "method_name": "hblend_sphere_post", "macro_mean_all": 0.499}},
    }
    sel_pool = select_scope_b2(scope_results=sc_res, gate_by_scope={"pooled": g_pass, "per_dataset": g_pass}, datasets=datasets)
    assert sel_pool["locked_scope"] == "pooled"

    sc_res["per_dataset"]["winner"]["macro_mean_all"] = 0.495
    sel_pd = select_scope_b2(scope_results=sc_res, gate_by_scope={"pooled": g_pass, "per_dataset": g_pass}, datasets=datasets)
    assert sel_pd["locked_scope"] == "per_dataset"


def _write_rotating_trace(path: Path, n_steps: int, tgt: np.ndarray, t0: float = 0.0, jitter: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = t0 + np.arange(n_steps, dtype=np.float64) * 0.2
    start = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    tgt_u = normalize_xyz(tgt)
    xyz = np.empty((n_steps, 3), dtype=np.float64)
    for i in range(n_steps):
        frac = 0.04 * (i / 30.0) if i <= 30 else min(1.0, 0.04 + 0.96 * ((i - 30) / 25.0))
        v = (1.0 - frac) * start + frac * tgt_u
        v[2] += jitter * np.sin(0.25 * i)
        xyz[i] = normalize_xyz(v)
    np.savetxt(path, np.column_stack([t, xyz]), delimiter=",")


def _save_mock_cell(
    run_dir: Path,
    key: str,
    pred_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    vids: list[str],
    usrs: list[str],
    orig_idx: np.ndarray,
    spread: np.ndarray | None = None,
    extra_rec: dict | None = None,
) -> None:
    agg = aggregate_horizon_metrics(pred_xyz, gt_xyz, video_ids=vids, user_ids=usrs, cfg=DEFAULT_PROTOCOL)
    arrays = dict(agg["arrays"])
    arrays["pred_xyz_q50"] = pred_xyz.astype(np.float16)
    arrays["origin_video_ids"] = np.asarray(vids, dtype=str)
    arrays["origin_user_ids"] = np.asarray(usrs, dtype=str)
    arrays["origin_indices"] = np.asarray(orig_idx, dtype=np.int64)
    if spread is not None:
        arrays["pred_spread_rad"] = spread.astype(np.float16)

    cells_dir = run_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cells_dir / f"{key}.npz", **arrays)
    rec = {"key": key, "n_origins": int(gt_xyz.shape[0]), **agg["summary"], **(extra_rec or {})}
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _populate_step4_synthetic_env(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    data_dir = tmp_path / "data"
    res_dir = tmp_path / "results"
    targets = [
        normalize_xyz(np.array([0.0, 1.0, 0.25])),
        normalize_xyz(np.array([0.0, -1.0, 0.25])),
        normalize_xyz(np.array([0.0, 0.3, 1.0])),
        normalize_xyz(np.array([0.0, -0.3, -1.0])),
        normalize_xyz(np.array([-1.0, 0.4, 0.2])),
        normalize_xyz(np.array([0.3, 0.9, -0.4])),
        normalize_xyz(np.array([-0.4, -0.8, 0.5])),
        normalize_xyz(np.array([-0.5, 0.7, 0.5])),
        normalize_xyz(np.array([0.2, -0.9, -0.4])),
    ]

    for vi, v in enumerate((*DAVID_V_TRAIN[:2], *DAVID_V_VAL[:2], *DAVID_V_TEST)):
        for ui, u in enumerate((*DAVID_U_TRAIN[:5], *DAVID_U_TEST[:5])):
            _write_rotating_trace(data_dir / "david_mmsys18" / "sampled" / v / u, 66, targets[vi % len(targets)], 0.0, 0.015 * ((ui % 3) - 1))

    for vi, v in enumerate(FAN_VIDEOS):
        for ui, u in enumerate((*FAN_U_TRAIN[:5], *FAN_U_TEST[:5])):
            _write_rotating_trace(data_dir / "fan_nossdav17" / "sampled" / v / u, 66, targets[(vi + 2) % len(targets)], 1.0 / 30.0, 0.015 * ((ui % 3) - 1))

    xu_vids = (
        "KingKong",
        "SpaceWar",
        "A380",
        "Bicycle",
        "Castle",
        "Egypt",
        "Alpine",
        "Canyon",
        "Galaxy",
        "Harbor",
        "Island",
        "Jungle",
        "Lagoon",
        "Meadow",
    )
    xu_users = [f"xu_subj_{i:02d}" for i in range(10)]
    for vi, v in enumerate(xu_vids):
        for ui, u in enumerate(xu_users):
            n_st = 66 if v == "SpaceWar" else 72
            _write_rotating_trace(data_dir / "xu_pami18" / "sampled" / v / u, n_st, targets[(vi + 4) % len(targets)], 0.0167, 0.015 * ((ui % 3) - 1))

    env = dict(os.environ, VPF_DATA_DIR=str(data_dir), RESULTS_DIR=str(res_dir))
    for ds_arg in ("all", "xu_pami18"):
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "prepare_datasets.py"), "--dataset", ds_arg, "--source", "local"],
            env=env,
            cwd=REPO_ROOT,
            check=True,
        )
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "prepare_saliency.py"), "--dataset", ds_arg, "--signal", "gt_sal"],
            env=env,
            cwd=REPO_ROOT,
            check=True,
        )

    # Also write synthetic cb_sal maps for hook check.
    q = fibonacci_sphere(2048)
    for ds in ("david_mmsys18", "fan_nossdav17", "xu_pami18"):
        cb_dir = data_dir / ds / "saliency" / "cb_sal"
        cb_dir.mkdir(parents=True, exist_ok=True)
        for sp in ("val", "test"):
            for vid in sorted({e.video_id for e in load_split(ds, sp, root=data_dir)}):
                gt_sum_npz = data_dir / ds / "saliency" / "gt_sal" / f"{vid}__u_train_sum.npz"
                with np.load(gt_sum_npz) as d:
                    sal_m = np.asarray(d["sum_map"], dtype=np.float32) / float(len(d["u_train_ids"]))
                np.savez_compressed(cb_dir / f"{vid}.npz", sal_map=sal_m)

    # Populate separated S0, S1-ZS, and Step 2/3 baseline RunDirs (david/fan vs xu_pami18).
    def _perturb(arr: np.ndarray, angle_curve: np.ndarray) -> np.ndarray:
        ortho_ref = np.tile(np.array([0.0, 0.0, 1.0]), (*arr.shape[:-1], 1))
        alt_ref = np.tile(np.array([0.0, 1.0, 0.0]), (*arr.shape[:-1], 1))
        ref = np.where((np.abs(arr[..., 2:3]) > 0.9), alt_ref, ortho_ref)
        tang = normalize_xyz(np.cross(arr, ref))
        th = angle_curve[None, :, None]
        return normalize_xyz(np.cos(th) * arr + np.sin(th) * tang)

    h_frac = np.linspace(0.0, 1.0, 25)
    for ds in ("david_mmsys18", "fan_nossdav17", "xu_pami18"):
        s0_dir = res_dir / "exp0_baselines" / ("xu_pami18" if ds == "xu_pami18" else "main")
        for sp in ("val", "test", "test_4vid"):
            if sp == "test_4vid" and ds != "david_mmsys18":
                continue
            entries = load_split(ds, sp, root=data_dir)
            hist, gt, vids, usrs, oidx = load_split_windows_with_indices(ds, entries, m_history=15, horizon=25, root=data_dir)
            p_st = np.repeat(normalize_xyz(hist[:, -1, :])[:, None, :], 25, axis=1)
            _save_mock_cell(s0_dir, f"{ds}__{sp}__static", p_st, gt, vids, usrs, oidx)

            s1_dir = res_dir / "exp1_zeroshot" / (
                f"xu_{sp}" if ds == "xu_pami18" else ("val_grid" if sp == "val" else "test_frozen")
            )
            b2_dir = res_dir / "exp_b2_baselines" / (
                ("val_cal_xu" if sp == "val" else "test_frozen_xu") if ds == "xu_pami18" else ("val_cal" if sp == "val" else "test_frozen")
            )
            # S1 motions: accurate at <= 1s, drifting at > 1s so fusion improves clearly!
            ang_c3b = 0.05 + 0.80 * np.maximum(0.0, h_frac - 0.16)
            ang_c2 = 0.06 + 0.85 * np.maximum(0.0, h_frac - 0.16)
            sp_arr = np.broadcast_to((0.1 + 0.8 * h_frac)[None, :], (gt.shape[0], 25))
            p_c3b = _perturb(gt, ang_c3b)
            p_c2 = _perturb(gt, ang_c2)
            _save_mock_cell(
                s1_dir,
                f"{ds}__{sp}__chronos3_base__xyz_renorm__m15",
                p_c3b, gt, vids, usrs, oidx, spread=sp_arr,
                extra_rec={"online_bs1_ms_p50": 25.0, "online_bs1_ms_p95": 28.0, "latency_ms_per_origin": 30.0},
            )
            _save_mock_cell(
                s1_dir,
                f"{ds}__{sp}__chronos2__xyz_renorm__m15",
                p_c2, gt, vids, usrs, oidx, spread=sp_arr,
                extra_rec={"online_bs1_ms_p50": 14.0, "online_bs1_ms_p95": 16.0, "latency_ms_per_origin": 2.0},
            )

            # Synthetic Step 2/3 baseline bars so V1, V2, V3 pass cleanly.
            p_cub = _perturb(gt, np.full(25, 0.25))
            _save_mock_cell(b2_dir, f"{ds}__{sp}__cub360_style__gt_sal", p_cub, gt, vids, usrs, oidx)
            p_hs = _perturb(gt, np.where(h_frac < 0.4, ang_c3b, 0.22))
            _save_mock_cell(b2_dir, f"{ds}__{sp}__hselect_chronos3_base__gt_sal", p_hs, gt, vids, usrs, oidx)
            _save_mock_cell(b2_dir, f"{ds}__{sp}__hselect_chronos3_base__cb_sal", p_hs, gt, vids, usrs, oidx)
            if ds == "xu_pami18":
                p_tr = _perturb(gt, np.full(25, 0.18))
                _save_mock_cell(b2_dir, f"{ds}__{sp}__track_pytorch__gt_sal", p_tr, gt, vids, usrs, oidx)
                _save_mock_cell(b2_dir, f"{ds}__{sp}__track_pytorch__cb_sal", p_tr, gt, vids, usrs, oidx)

    _ = select_quick_subset
    _ = q
    return data_dir, res_dir, env


def test_cli_val_cal_guards_and_quick_to_test_frozen_end_to_end(tmp_path: Path):
    _, res_dir, env = _populate_step4_synthetic_env(tmp_path)
    script = str(REPO_ROOT / "scripts" / "exp_b2_horizon_blend.py")

    # 1. Hard leakage & refusal guards in val_cal and test_frozen.
    assert subprocess.run([sys.executable, script, "--mode", "val_cal", "--splits", "test"], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, script, "--mode", "val_cal", "--frozen-spec", str(tmp_path / "f.json")], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run(
        [sys.executable, script, "--mode", "val_cal", "--s1-zeroshot-dirs", str(res_dir / "exp1_zeroshot" / "test_frozen")],
        env=env, cwd=REPO_ROOT,
    ).returncode != 0
    assert subprocess.run(
        [sys.executable, script, "--mode", "val_cal", "--s1-zeroshot-dirs", f"xu_pami18={res_dir / 'exp1_zeroshot' / 'xu_test'}"],
        env=env, cwd=REPO_ROOT,
    ).returncode != 0
    assert subprocess.run([sys.executable, script, "--mode", "test_frozen", "--quick"], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, script, "--mode", "test_frozen"], env=env, cwd=REPO_ROOT).returncode != 0

    stop_spec = tmp_path / "stop.json"
    stop_spec.write_text(json.dumps({"val_gate_verdict": "STOP_FOR_RESEARCHER", "sal_source": "gt_sal"}), encoding="utf-8")
    assert subprocess.run(
        [sys.executable, script, "--mode", "test_frozen", "--frozen-spec", str(stop_spec)],
        env=env, cwd=REPO_ROOT,
    ).returncode != 0

    # 2. End-to-end --quick val_cal across ALL 3 datasets via multi-RunDir resolution.
    val_cmd = [sys.executable, script, "--mode", "val_cal", "--quick", "--sal-source", "gt_sal"]
    subprocess.run(val_cmd, env=env, cwd=REPO_ROOT, check=True)

    q_dir = res_dir / "exp_b2_horizon_blend" / "quick_gt_sal"
    assert (q_dir / "done.marker").is_file()
    for fname in ("config.json", "metrics.jsonl", "calibration_table.json", "val_gate_report.json", "frozen_spec.json", "frozen_weights_curves.json"):
        assert (q_dir / fname).is_file(), f"Missing {fname}"

    cfg_json = json.loads((q_dir / "config.json").read_text(encoding="utf-8"))
    assert "resolved_inputs" in cfg_json and len(cfg_json["resolved_inputs"]) >= 6

    fspec = json.loads((q_dir / "frozen_spec.json").read_text(encoding="utf-8"))
    assert fspec["val_gate_verdict"] == "PASS_TO_FREEZE"

    # Check frozen_weights_curves.json schema (§7.1).
    curves = json.loads((q_dir / "frozen_weights_curves.json").read_text(encoding="utf-8"))
    assert curves["schema_version"] == "1.0"
    assert curves["sal_source"] == "gt_sal"
    assert curves["locked_scope"] in ("per_dataset", "pooled")
    assert len(curves["horizons_sec"]) == 25
    for mod in ("chronos3_base", "chronos2", "static"):
        assert mod in curves["curves"]
        for ds in ("david_mmsys18", "fan_nossdav17", "xu_pami18", "pooled"):
            entry = curves["curves"][mod][ds]
            for k_arr in ("w_motion", "w_static", "w_content", "w_motion_effective", "w_motion_h0_unconstrained"):
                assert len(entry[k_arr]) == 25
                assert all(0.0 - 1e-9 <= float(v) <= 1.0 + 1e-9 for v in entry[k_arr])
            assert "aux_params" in entry and "val_ortho_mean_all" in entry

    # 3. Single-pass test_frozen using frozen_spec.json + --resume idempotency + --summary-only.
    test_cmd = [
        sys.executable,
        script,
        "--mode",
        "test_frozen",
        "--sal-source",
        "gt_sal",
        "--frozen-spec",
        str(q_dir / "frozen_spec.json"),
    ]
    subprocess.run(test_cmd, env=env, cwd=REPO_ROOT, check=True)
    t_dir = res_dir / "exp_b2_horizon_blend" / "test_frozen_gt_sal"
    assert (t_dir / "done.marker").is_file()
    assert (t_dir / "test_gate_check.json").is_file()

    t_recs = [json.loads(l) for l in (t_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    xu_main = [r for r in t_recs if r["dataset"] == "xu_pami18" and r["split"] == "test" and r["variant"] == "main" and r["base_model"] == "chronos3_base"]
    assert len(xu_main) == 1
    assert xu_main[0]["test_provenance"] == "unseen_official_holdout"
    assert xu_main[0]["fusion_bs1_ms_p50"] <= 10.0

    dv_t4 = [r for r in t_recs if r["dataset"] == "david_mmsys18" and r["split"] == "test_4vid" and r["variant"] == "main"]
    assert len(dv_t4) == 3  # chronos3_base, chronos2, static
    assert all(r["test_provenance"] == "already_seen_2026_12_07" and r["derived_from_key"] is not None for r in dv_t4)

    t_gate = json.loads((t_dir / "test_gate_check.json").read_text(encoding="utf-8"))
    assert t_gate["post_test_verdict"] == "PASS"
    assert t_gate["xu_pami18_track_check"]["passed"] is True

    # --resume is exact no-op and --summary-only succeeds.
    subprocess.run([*test_cmd, "--resume"], env=env, cwd=REPO_ROOT, check=True)
    assert len([l for l in (t_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]) == len(t_recs)
    sum_res = subprocess.run(
        [sys.executable, script, "--mode", "test_frozen", "--sal-source", "gt_sal", "--summary-only"],
        env=env, cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )
    assert "unseen_official_holdout" in sum_res.stdout

    # 4. cb_sal hook smoke on val_cal --quick (cub360_style automatically N/A).
    subprocess.run(
        [sys.executable, script, "--mode", "val_cal", "--quick", "--sal-source", "cb_sal"],
        env=env, cwd=REPO_ROOT, check=True,
    )
    cb_gate = json.loads((res_dir / "exp_b2_horizon_blend" / "quick_cb_sal" / "val_gate_report.json").read_text(encoding="utf-8"))
    assert cb_gate["val_gate_verdict"] == "PASS_TO_FREEZE"
    assert cb_gate["locked_gate"]["V1_cub360_style"]["status"] == "N/A (cb_sal)"


def test_public_repo_anonymity_step4():
    tokens = [
        "ic" + "me",
        "ic" + "me2027",
        "ron" + "don",
        "ba" + "n",
        "xia" + "men",
        "uni" + "versity",
        "insti" + "tute",
        "bei" + "hang",
        "ox" + "ford",
    ]
    pat_anon = re.compile(r"\b(" + "|".join(tokens) + r")\b", re.IGNORECASE)
    pat_subj = re.compile(r"\b[a-z]{3,20}_[mw]1(?:_\d+)?\b")
    files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "src" / "vpf" / "horizon_blend.py",
        REPO_ROOT / "scripts" / "exp_b2_horizon_blend.py",
        *sorted((REPO_ROOT / "docs").glob("*.md")),
        Path(__file__),
    ]
    for p in files:
        txt = p.read_text(encoding="utf-8")
        m_a = pat_anon.search(txt)
        assert not m_a, f"Non-anonymous token {m_a.group(0)!r} found in {p}"
        m_s = pat_subj.search(txt)
        assert not m_s, f"Subject-like identifier {m_s.group(0)!r} found in {p}"
