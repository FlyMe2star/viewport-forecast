"""CPU-only unit tests for Stage S2 spherical fusion primitives, calibration, and Val-Gates."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from vpf.fusion import (
    FUSION_METHODS,
    TRI_ANCHOR_GRID,
    UGATE_ALPHA_GRID,
    UGATE_TAU_GRID,
    VMF_BETA_GRID,
    VMF_KAPPA0_GRID,
    _vmf_grid_eval_dataset,
    calibrate_method_val,
    evaluate_val_gate,
    exp_map_sphere,
    fit_tangent_residual,
    fit_tangent_residual_pooled,
    fuse_equal_weights,
    fuse_tangent_residual,
    fuse_tri_anchor_blend,
    fuse_ugate_slerp,
    fuse_vmf_bayes,
    log_map_sphere,
    paired_bootstrap_ci,
    probe_fusion_latency_bs1,
    select_scope_and_method,
    slerp_unit,
)
from vpf.io_utils import REPO_ROOT
from vpf.metrics import fibonacci_sphere, orthodromic_distance_rad
from vpf.protocol import normalize_xyz
from vpf.saliency import compute_gaussian_saliency_kernel


def test_import_vpf_fusion_is_lazy_no_heavy_deps():
    code = (
        "import sys; import vpf; import vpf.fusion; "
        "loaded = [m for m in ('torch', 'chronos', 'timesfm', 'pandas') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True)


def test_grid_sizes_match_protocol():
    assert len(UGATE_ALPHA_GRID) * len(UGATE_TAU_GRID) == 55
    assert len(VMF_KAPPA0_GRID) * len(VMF_BETA_GRID) == 42
    assert len(TRI_ANCHOR_GRID) == 66
    assert FUSION_METHODS == ("ugate_slerp", "vmf_bayes", "tri_anchor_blend", "tangent_residual")


def test_slerp_log_exp_invariants_and_antipodal_safety():
    rng = np.random.default_rng(11)
    a = normalize_xyz(rng.normal(size=(8, 3)))
    b = normalize_xyz(rng.normal(size=(8, 3)))

    # Endpoints and midpoint invariants.
    assert np.array_equal(slerp_unit(a, b, 0.0), a)
    assert np.allclose(slerp_unit(a, b, 1.0), b, atol=1e-12)
    mid = slerp_unit(a, b, 0.5)
    assert np.allclose(np.linalg.norm(mid, axis=-1), 1.0, atol=1e-12)
    d_ab = orthodromic_distance_rad(a, b)
    assert np.allclose(orthodromic_distance_rad(a, mid), 0.5 * d_ab, atol=1e-12)
    assert np.allclose(orthodromic_distance_rad(mid, b), 0.5 * d_ab, atol=1e-12)

    # Small angle & antipodal safety.
    p = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    q_edge = normalize_xyz(np.array([[1.0, 1e-6, 0.0], [-1.0, 1e-6, 0.0], [-1.0, 0.0, 0.0]]))
    out_edge, fb = slerp_unit(p, q_edge, 0.5, return_fallbacks=True)
    assert fb == 1  # exact antipodal midpoint has zero norm -> fallback to p
    assert np.all(np.isfinite(out_edge))
    assert np.allclose(np.linalg.norm(out_edge, axis=-1), 1.0, atol=1e-12)
    assert np.allclose(out_edge[2], p[2], atol=1e-12)

    # Log/Exp roundtrip & tangent orthogonality.
    v = log_map_sphere(a, b)
    assert np.allclose(np.sum(a * v, axis=-1), 0.0, atol=1e-12)
    b_rec = exp_map_sphere(a, v)
    assert np.allclose(b_rec, b, atol=1e-12)
    # Coincident and antipodal log map -> zero vector.
    assert np.allclose(log_map_sphere(p[0], p[0]), 0.0, atol=1e-12)
    assert np.allclose(log_map_sphere(p[2], -p[2]), 0.0, atol=1e-12)


def test_ugate_slerp_and_tri_anchor_exact_limits():
    rng = np.random.default_rng(22)
    m = normalize_xyz(rng.normal(size=(4, 10, 3)))
    p0 = normalize_xyz(rng.normal(size=(4, 3)))
    pk1 = normalize_xyz(rng.normal(size=(4, 10, 3)))
    spread = rng.uniform(0.1, 1.2, size=(4, 10))
    conc = rng.uniform(0.2, 0.9, size=(4, 10))

    # alpha=0 recovers m bit-for-bit.
    f1_zero, fb1 = fuse_ugate_slerp(m, spread, pk1, conc, alpha=0.0, tau=0.25, return_fallbacks=True)
    assert fb1 == 0
    assert np.array_equal(f1_zero, m)

    # alpha=1, tau=0, c=1, s>0 recovers peak1.
    f1_peak = fuse_ugate_slerp(m, spread, pk1, np.ones_like(conc), alpha=1.0, tau=0.0)
    assert np.allclose(f1_peak, pk1, atol=1e-12)

    # tri_anchor_blend (0, 0) recovers m bit-for-bit; invalid simplex raises.
    f3_zero, fb3 = fuse_tri_anchor_blend(m, spread, p0, pk1, conc, lambda_s=0.0, lambda_c=0.0, return_fallbacks=True)
    assert fb3 == 0
    assert np.array_equal(f3_zero, m)
    with pytest.raises(ValueError):
        fuse_tri_anchor_blend(m, spread, p0, pk1, conc, lambda_s=0.6, lambda_c=0.5)

    # Equal weights sanity.
    eq1 = fuse_equal_weights("ugate_slerp", m, spread, p0, pk1, conc)
    eq3 = fuse_equal_weights("tri_anchor_blend", m, spread, p0, pk1, conc)
    assert np.allclose(np.linalg.norm(eq1, axis=-1), 1.0, atol=1e-12)
    assert np.allclose(np.linalg.norm(eq3, axis=-1), 1.0, atol=1e-12)


def test_vmf_bayes_limits_multimodal_selection_and_grid_parity():
    q = fibonacci_sphere(2048)

    # 1. beta=0 recovers m within < 1e-4 rad Fibonacci discretization at moderate spread.
    rng = np.random.default_rng(33)
    m = normalize_xyz(rng.normal(size=(12, 3)))
    sal_any = rng.uniform(0.0, 1.0, size=(12, 2048))
    out_b0 = fuse_vmf_bayes(m, np.full(12, 0.5), sal_any, kappa_0=1.0, beta=0.0, q=q)
    assert np.max(orthodromic_distance_rad(out_b0, m)) < 1e-4

    # 2. All-zero saliency map stays finite & normalized (uniform fallback).
    out_zero = fuse_vmf_bayes(m, np.full(12, 0.5), np.zeros((12, 2048)), kappa_0=1.0, beta=1.5, q=q)
    assert np.all(np.isfinite(out_zero))
    assert np.max(orthodromic_distance_rad(out_zero, m)) < 1e-4

    # 3. Multimodal scene: two equal peaks (near vs far on sphere). vMF Bayes picks nearer mode!
    m_single = np.array([[1.0, 0.0, 0.0]])
    near_peak = normalize_xyz(np.array([0.85, 0.52, 0.0]))   # ~0.55 rad from m
    far_peak = normalize_xyz(np.array([-0.85, -0.52, 0.0]))   # ~2.59 rad from m (opposite side!)
    sal_bimodal = (
        compute_gaussian_saliency_kernel(near_peak, q=q, sigma_rad=0.1)
        + compute_gaussian_saliency_kernel(far_peak, q=q, sigma_rad=0.1)
    )[None, :]
    fused_bi = fuse_vmf_bayes(m_single, np.array([0.8]), sal_bimodal, kappa_0=1.0, beta=2.0, q=q)
    assert orthodromic_distance_rad(fused_bi[0], near_peak) < 0.15
    assert orthodromic_distance_rad(fused_bi[0], far_peak) > 2.4

    # 4. Grid evaluator matches direct fuse_vmf_bayes to floating-point precision.
    pred = normalize_xyz(rng.normal(size=(6, 25, 3)))
    gt = normalize_xyz(rng.normal(size=(6, 25, 3)))
    sp = rng.uniform(0.15, 0.9, size=(6, 25))
    sal_seq = {("v0", "u0"): rng.uniform(0.0, 1.0, size=(80, 2048))}
    pkeys = [("v0", "u0")] * 6
    oi = np.array([30, 35, 40, 45, 50, 54], dtype=np.int64)
    grid_res = _vmf_grid_eval_dataset(
        pred_xyz=pred,
        pred_spread_rad=sp,
        gt_xyz=gt,
        sal_seq_by_pair=sal_seq,
        pair_keys=pkeys,
        origin_indices=oi,
        q_u=q,
        kappa0_grid=(0.5, 2.0),
        beta_grid=(0.0, 1.0),
        chunk_origins=2,
    )
    fut_sal = np.stack([sal_seq[("v0", "u0")][i + 1 : i + 26] for i in oi], axis=0)
    direct = fuse_vmf_bayes(pred, sp, fut_sal, kappa_0=2.0, beta=1.0, q=q)
    errs = orthodromic_distance_rad(direct, gt)
    assert np.isclose(grid_res[(2.0, 1.0)][0], float(np.mean(errs[:, 4])), atol=1e-12)
    assert np.isclose(grid_res[(2.0, 1.0)][1], float(np.mean(errs[:, 24])), atol=1e-12)
    assert np.isclose(grid_res[(2.0, 1.0)][2], float(np.mean(errs)), atol=1e-12)


def test_tangent_residual_exact_recovery_and_equal_dataset_weighting():
    rng = np.random.default_rng(44)
    m = normalize_xyz(rng.normal(size=(20, 25, 3)))
    p0 = normalize_xyz(rng.normal(size=(20, 3)))
    pk1 = normalize_xyz(rng.normal(size=(20, 25, 3)))
    spread = rng.uniform(0.3, 1.4, size=(20, 25))
    conc = rng.uniform(0.4, 1.0, size=(20, 25))

    true_gc, true_gs = 0.65, 0.25
    gt_syn = fuse_tangent_residual(
        m, spread, p0, pk1, conc, gamma_c=true_gc, gamma_s=true_gs
    )
    fitted = fit_tangent_residual(m, spread, p0, pk1, conc, gt_syn)
    assert abs(fitted["gamma_c"] - true_gc) < 1e-4
    assert abs(fitted["gamma_s"] - true_gs) < 1e-4

    pred_rec = fuse_tangent_residual(m, spread, p0, pk1, conc, **fitted)
    assert np.max(orthodromic_distance_rad(pred_rec, gt_syn)) < 1e-4

    # Equal dataset weighting under pooled: repeating dataset A 5x does not alter fit.
    m_b = normalize_xyz(rng.normal(size=(10, 25, 3)))
    p0_b = normalize_xyz(rng.normal(size=(10, 3)))
    pk1_b = normalize_xyz(rng.normal(size=(10, 25, 3)))
    sp_b = rng.uniform(0.3, 1.4, size=(10, 25))
    c_b = rng.uniform(0.4, 1.0, size=(10, 25))
    gt_b = fuse_tangent_residual(m_b, sp_b, p0_b, pk1_b, c_b, gamma_c=0.35, gamma_s=0.45)

    batch_a = {"pred_xyz": m, "pred_spread_rad": spread, "static_xyz": p0, "peak1_xyz": pk1, "concentration": conc, "gt_xyz": gt_syn}
    batch_b = {"pred_xyz": m_b, "pred_spread_rad": sp_b, "static_xyz": p0_b, "peak1_xyz": pk1_b, "concentration": c_b, "gt_xyz": gt_b}
    # Construct 10x larger version of batch_a by tiling.
    batch_a10 = {k: np.concatenate([v] * 10, axis=0) for k, v in batch_a.items()}
    fit_1x = fit_tangent_residual_pooled([batch_a, batch_b])
    fit_10x = fit_tangent_residual_pooled([batch_a10, batch_b])
    assert np.isclose(fit_1x["gamma_c"], fit_10x["gamma_c"], atol=1e-12)
    assert np.isclose(fit_1x["gamma_s"], fit_10x["gamma_s"], atol=1e-12)


def test_calibration_scope_selection_and_val_gate_stop_triggers():
    # Scope selection: pooled wins unless per_dataset improves macro 5s by >= 0.015 rad.
    base_records = [
        {"split": "val", "base_model": "chronos2", "fusion_method": "ugate_slerp", "variant": "pooled", "ortho_rad_5s": 1.000, "ortho_rad_mean_all": 0.700, "fov_iou_5s": 0.35},
        {"split": "val", "base_model": "chronos2", "fusion_method": "ugate_slerp", "variant": "per_dataset", "ortho_rad_5s": 0.990, "ortho_rad_mean_all": 0.690, "fov_iou_5s": 0.36},
        {"split": "val", "base_model": "chronos2", "fusion_method": "vmf_bayes", "variant": "pooled", "ortho_rad_5s": 1.002, "ortho_rad_mean_all": 0.700, "fov_iou_5s": 0.35},
        {"split": "val", "base_model": "chronos2", "fusion_method": "vmf_bayes", "variant": "per_dataset", "ortho_rad_5s": 0.992, "ortho_rad_mean_all": 0.690, "fov_iou_5s": 0.36},
    ]
    sel = select_scope_and_method(base_records, methods=("ugate_slerp", "vmf_bayes"))
    assert sel["cal_scope"] == "pooled"  # gain=0.010 < 0.015
    assert sel["fusion_method"] == "ugate_slerp"  # tie within 0.005 rad prefers non-vmf_bayes

    # When per_dataset improves >= 0.015 rad, per_dataset is chosen.
    records_pd = [dict(r) for r in base_records]
    records_pd[1]["ortho_rad_5s"] = 0.980
    sel_pd = select_scope_and_method(records_pd, methods=("ugate_slerp", "vmf_bayes"))
    assert sel_pd["cal_scope"] == "per_dataset"

    # Val-Gate PASS vs STOP_FOR_RESEARCHER tests.
    datasets = ("david_mmsys18", "fan_nossdav17")
    models = ("chronos2",)
    s0_val = {"david_mmsys18": 1.45, "fan_nossdav17": 0.80}
    s1_val = {
        ("david_mmsys18", "chronos2"): {"ortho_rad_1s": 0.50, "ortho_rad_5s": 1.44},
        ("fan_nossdav17", "chronos2"): {"ortho_rad_1s": 0.32, "ortho_rad_5s": 0.79},
    }
    s1_traces = {
        ("david_mmsys18", "chronos2"): np.full(20, 1.44),
        ("fan_nossdav17", "chronos2"): np.full(20, 0.79),
    }

    # Case 1: PASS_TO_FREEZE
    main_ok = {
        ("david_mmsys18", "chronos2"): {"ortho_rad_1s": 0.50, "ortho_rad_5s": 1.38},
        ("fan_nossdav17", "chronos2"): {"ortho_rad_1s": 0.32, "ortho_rad_5s": 0.75},
    }
    main_traces_ok = {
        ("david_mmsys18", "chronos2"): np.full(20, 1.38),
        ("fan_nossdav17", "chronos2"): np.full(20, 0.75),
    }
    cf_ok = {
        ("david_mmsys18", "chronos2"): {"ortho_rad_5s": 1.43},
        ("fan_nossdav17", "chronos2"): {"ortho_rad_5s": 0.78},
    }
    g_pass = evaluate_val_gate(
        datasets=datasets,
        models=models,
        val_main_by_dm=main_ok,
        val_cf_other_by_dm=cf_ok,
        val_main_trace_5s_by_dm=main_traces_ok,
        s1_val_by_dm=s1_val,
        s1_val_trace_5s_by_dm=s1_traces,
        s0_static_val_5s_by_ds=s0_val,
        n_boot=200,
    )
    assert g_pass["val_gate_verdict"] == "PASS_TO_FREEZE"

    # Case 2: STOP_FOR_RESEARCHER when neither dataset beats -0.020 rad threshold.
    main_fail = {
        ("david_mmsys18", "chronos2"): {"ortho_rad_1s": 0.50, "ortho_rad_5s": 1.435},
        ("fan_nossdav17", "chronos2"): {"ortho_rad_1s": 0.32, "ortho_rad_5s": 0.785},
    }
    main_traces_fail = {
        ("david_mmsys18", "chronos2"): np.full(20, 1.435),
        ("fan_nossdav17", "chronos2"): np.full(20, 0.785),
    }
    g_stop = evaluate_val_gate(
        datasets=datasets,
        models=models,
        val_main_by_dm=main_fail,
        val_cf_other_by_dm=cf_ok,
        val_main_trace_5s_by_dm=main_traces_fail,
        s1_val_by_dm=s1_val,
        s1_val_trace_5s_by_dm=s1_traces,
        s0_static_val_5s_by_ds=s0_val,
        n_boot=200,
    )
    assert g_stop["val_gate_verdict"] == "STOP_FOR_RESEARCHER"

    # Case 3: STOP_FOR_RESEARCHER when factual >= cf_other_video.
    cf_bad = {
        ("david_mmsys18", "chronos2"): {"ortho_rad_5s": 1.35},
        ("fan_nossdav17", "chronos2"): {"ortho_rad_5s": 0.74},
    }
    g_cf_stop = evaluate_val_gate(
        datasets=datasets,
        models=models,
        val_main_by_dm=main_ok,
        val_cf_other_by_dm=cf_bad,
        val_main_trace_5s_by_dm=main_traces_ok,
        s1_val_by_dm=s1_val,
        s1_val_trace_5s_by_dm=s1_traces,
        s0_static_val_5s_by_ds=s0_val,
        n_boot=200,
    )
    assert g_cf_stop["val_gate_verdict"] == "STOP_FOR_RESEARCHER"


def test_calibration_1s_guard_and_latency_probe_and_bootstrap():
    q = fibonacci_sphere(2048)
    rng = np.random.default_rng(55)
    n, h = 8, 25
    pred = normalize_xyz(rng.normal(size=(n, h, 3)))
    gt = normalize_xyz(rng.normal(size=(n, h, 3)))
    sp = rng.uniform(0.2, 1.0, size=(n, h))
    st = normalize_xyz(rng.normal(size=(n, 3)))
    sal_seq = {("v0", "u0"): rng.uniform(0.0, 1.0, size=(80, 2048))}
    pk1_seq = {("v0", "u0"): normalize_xyz(rng.normal(size=(80, 3)))}
    c_seq = {("v0", "u0"): rng.uniform(0.2, 0.9, size=(80,))}
    oi = np.arange(30, 30 + n, dtype=np.int64)
    pkeys = [("v0", "u0")] * n

    ds_inps = {
        "david_mmsys18": {
            "pred_xyz": pred,
            "pred_spread_rad": sp,
            "static_xyz": st,
            "peak1_xyz": np.stack([pk1_seq[("v0", "u0")][i + 1 : i + 26] for i in oi]),
            "concentration": np.stack([c_seq[("v0", "u0")][i + 1 : i + 26] for i in oi]),
            "gt_xyz": gt,
            "sal_seq_by_pair": sal_seq,
            "pair_keys": pkeys,
            "origin_indices": oi,
        }
    }
    # Force guard violation by setting impossible S1 1s anchor (-1.0).
    cal_viol = calibrate_method_val("ugate_slerp", "pooled", ds_inps, {"david_mmsys18": -1.0}, q=q)
    assert cal_viol["guard_violated"] is True

    # Probe bs=1 latency across all 4 methods.
    param_map = {
        "ugate_slerp": {"alpha": 0.5, "tau": 0.5},
        "vmf_bayes": {"kappa_0": 1.0, "beta": 1.0},
        "tri_anchor_blend": {"lambda_s": 0.2, "lambda_c": 0.5},
        "tangent_residual": {"gamma_c": 0.5, "gamma_s": 0.1},
    }
    for meth, pars in param_map.items():
        p50, p95 = probe_fusion_latency_bs1(
            meth,
            pred_xyz=pred,
            pred_spread_rad=sp,
            static_xyz=st,
            origin_indices=oi,
            pair_keys=pkeys,
            params=pars,
            peak1_seq_by_pair=pk1_seq,
            conc_seq_by_pair=c_seq,
            sal_seq_by_pair=sal_seq,
            q=q,
            n_warmup=2,
            n_probe=6,
        )
        assert p95 >= p50 > 0.0

    m, lo, hi = paired_bootstrap_ci(np.array([1.0, 1.1, 0.9]), np.array([1.2, 1.3, 1.1]), n_boot=200, seed=42)
    assert lo <= m <= hi < 0.0
