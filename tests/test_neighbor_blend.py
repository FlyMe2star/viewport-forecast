"""Pure-CPU unit and end-to-end tests for Batch 3 neighbor-TSFM fusion and pred cache."""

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

from vpf.baselines_ext import calibrate_cub360_val, build_cub360_reference_pool
from vpf.data import (
    DAVID_U_TEST,
    DAVID_U_TRAIN,
    DAVID_V_TEST,
    DAVID_V_TRAIN,
    DAVID_V_VAL,
    FAN_U_TEST,
    FAN_U_TRAIN,
    FAN_VIDEOS,
    load_split,
    load_split_windows_with_indices,
)
from vpf.horizon_blend import H0_WEIGHT_GRID, select_h0_from_error_table
from vpf.io_utils import REPO_ROOT
from vpf.metrics import aggregate_horizon_metrics, fibonacci_sphere, orthodromic_distance_rad
from vpf.neighbor_blend import (
    FROZEN_CUB360_CONFIGS,
    apply_neighbor_blend,
    calibrate_neighbor_blend_scope,
    evaluate_val_gate_b3,
    probe_neighbor_blend_latency_bs1,
)
from vpf.protocol import normalize_xyz
from vpf.saliency import get_u_train_users


def _write_rotating_trace(path: Path, n_steps: int, target_xyz: np.ndarray, speed: float, offset_z: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(n_steps, dtype=np.float64) * 0.2
    start = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    tgt = normalize_xyz(target_xyz)
    xyz = np.empty((n_steps, 3), dtype=np.float64)
    for i in range(n_steps):
        frac = min(1.0, 0.05 + speed * max(0, i - 10))
        vec = (1.0 - frac) * start + frac * tgt
        vec[2] += offset_z * math.sin(0.15 * i)
        xyz[i] = normalize_xyz(vec)
    np.savetxt(path, np.column_stack([t, xyz]), delimiter=",")


def _perturb_dir(arr: np.ndarray, angle_curve: np.ndarray) -> np.ndarray:
    ortho_ref = np.tile(np.array([0.0, 0.0, 1.0]), (*arr.shape[:-1], 1))
    alt_ref = np.tile(np.array([0.0, 1.0, 0.0]), (*arr.shape[:-1], 1))
    ref = np.where((np.abs(arr[..., 2:3]) > 0.9), alt_ref, ortho_ref)
    tang = normalize_xyz(np.cross(arr, ref))
    th = angle_curve[None, :, None] if angle_curve.ndim == 1 else angle_curve[..., None]
    return normalize_xyz(np.cos(th) * arr + np.sin(th) * tang)


def _save_cell(
    run_dir: Path,
    key: str,
    pred: np.ndarray | None,
    gt: np.ndarray,
    vids: list[str],
    usrs: list[str],
    orig_idx: np.ndarray,
    *,
    spread: np.ndarray | None = None,
    ref_pred_for_err: np.ndarray | None = None,
    extra_rec: dict | None = None,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "cells").mkdir(exist_ok=True)
    eval_pred = pred if pred is not None else ref_pred_for_err
    assert eval_pred is not None
    agg = aggregate_horizon_metrics(eval_pred, gt, video_ids=vids, user_ids=usrs)
    arrays = dict(agg["arrays"])
    if pred is not None:
        arrays.update(
            {
                "pred_xyz_q50": pred.astype(np.float16),
                "origin_video_ids": np.asarray(vids, dtype=str),
                "origin_user_ids": np.asarray(usrs, dtype=str),
                "origin_indices": np.asarray(orig_idx, dtype=np.int64),
            }
        )
        if spread is not None:
            arrays["pred_spread_rad"] = spread.astype(np.float16)
    np.savez_compressed(run_dir / "cells" / f"{key}.npz", **arrays)
    rec = {
        "key": key,
        "n_videos": len(set(vids)),
        "n_users": len(set(usrs)),
        "n_traces": len(set(zip(vids, usrs))),
        "n_origins": int(gt.shape[0]),
        **agg["summary"],
        **(extra_rec or {}),
    }
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def test_lazy_import_vpf_neighbor_blend_no_heavy_deps():
    code = (
        "import sys; import vpf; import vpf.neighbor_blend; "
        "loaded = [m for m in ('torch', 'chronos', 'timesfm', 'pandas', 'matplotlib') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True)


def test_unit_norm_and_antipodal_fallback_all_candidates():
    rng = np.random.default_rng(11)
    n_orig, horizon = 24, 25
    m = normalize_xyz(rng.normal(size=(n_orig, horizon, 3)))
    n = normalize_xyz(rng.normal(size=(n_orig, horizon, 3)))
    p0 = normalize_xyz(rng.normal(size=(n_orig, 3)))
    sal = normalize_xyz(rng.normal(size=(n_orig, horizon, 3)))
    sp = rng.uniform(0.05, 1.5, size=(n_orig, horizon))

    # Inject antipodal and coincident corner cases.
    m[0, 0] = np.array([1.0, 0.0, 0.0])
    n[0, 0] = np.array([-1.0, 0.0, 0.0])
    m[1, 1] = np.array([0.0, 1.0, 0.0])
    n[1, 1] = np.array([0.0, 1.0, 0.0])

    std = {
        "mu_s": [0.5] * horizon,
        "sigma_s": [0.2] * horizon,
        "mu_c": [0.4] * horizon,
        "sigma_c": [0.2] * horizon,
    }
    w_50 = [0.5] * horizon
    configs = [
        {"candidate_id": "H0_neighbor", "geom": "chordal", "w_motion": w_50},
        {"candidate_id": "H2_slerp", "geom": "slerp", "w_motion": w_50},
        {"candidate_id": "H3_ugate", "geom": "chordal", "w_motion": w_50, "gamma_u": 0.4, "gamma_d": 0.3, "standardizer": std},
        {"candidate_id": "H4a_damped_static", "geom": "chordal", "w_motion": w_50, "eta_max": 0.3, "tau_eta": 2.0},
        {"candidate_id": "H4b_tri_static", "geom": "chordal", "w_motion": [0.4] * horizon, "w_neighbor": [0.4] * horizon, "w_third": [0.2] * horizon, "third_anchor": "static"},
        {"candidate_id": "H5a_sal_shrink", "geom": "chordal", "w_motion": w_50, "alpha_max": 0.2, "tau_alpha": 2.0},
        {"candidate_id": "H5b_tri_sal", "geom": "chordal", "w_motion": [0.4] * horizon, "w_neighbor": [0.4] * horizon, "w_third": [0.2] * horizon, "third_anchor": "sal_peak1"},
    ]

    for p in configs:
        out, n_fb = apply_neighbor_blend(
            m, n, params=p, pred_spread_rad=sp, static_xyz=p0, sal_peak1_xyz=sal, return_fallbacks=True
        )
        assert out.shape == (n_orig, horizon, 3)
        assert np.all(np.isfinite(out))
        norms = np.linalg.norm(out, axis=-1)
        assert float(np.max(np.abs(norms - 1.0))) < 1e-12
        assert isinstance(n_fb, int) and n_fb >= 0

    # At exact antipodal w=0.5 chordal, fallback equals m[0, 0] and counts >= 1 fallback.
    out_ant, n_fb_ant = apply_neighbor_blend(
        m, n, params={"candidate_id": "H0_neighbor", "geom": "chordal", "w_motion": w_50}, return_fallbacks=True
    )
    assert n_fb_ant >= 1
    assert np.allclose(out_ant[0, 0], m[0, 0], atol=1e-12)


def test_h0_grid_recovery_and_lovo_cv_discard_rule():
    rng = np.random.default_rng(77)
    n_videos, n_users, horizon = 5, 6, 25
    n_orig = n_videos * n_users * 10
    vids = [f"v{i // (n_users * 10)}" for i in range(n_orig)]
    usrs = [f"u{(i // 10) % n_users}" for i in range(n_orig)]

    gt = normalize_xyz(rng.normal(size=(n_orig, horizon, 3)))
    # Build two opposing tangent directions so true optimal chordal mix w_true[h] has exact zero error!
    ortho_ref = np.tile(np.array([0.0, 0.0, 1.0]), (n_orig, horizon, 1))
    alt_ref = np.tile(np.array([0.0, 1.0, 0.0]), (n_orig, horizon, 1))
    ref = np.where((np.abs(gt[..., 2:3]) > 0.9), alt_ref, ortho_ref)
    tang = normalize_xyz(np.cross(gt, ref))

    w_true = np.array([1.0 if h < 6 else (0.65 if h < 15 else 0.0) for h in range(horizon)], dtype=np.float64)
    # Choose m and n symmetrically around gt according to w_true:
    # if m is at +alpha*(1-w_true) and n is at -alpha*w_true (small angle), chordal mix at w_true lands on gt!
    alpha = 0.25
    ang_m = alpha * (1.0 - w_true)
    ang_n = -alpha * w_true
    m = normalize_xyz(np.cos(ang_m)[None, :, None] * gt + np.sin(ang_m)[None, :, None] * tang)
    n = normalize_xyz(np.cos(ang_n)[None, :, None] * gt + np.sin(ang_n)[None, :, None] * tang)

    # Pure random noisy saliency should be discarded by LOVO-CV vs H0_neighbor.
    sal_noisy = normalize_xyz(rng.normal(size=(n_orig, horizon, 3)))
    inps = {
        "xu_pami18": {
            "pred_xyz": m,
            "neighbor_xyz": n,
            "pred_spread_rad": np.full((n_orig, horizon), 0.3),
            "static_xyz": gt[:, 0, :],
            "sal_peak1_xyz": sal_noisy,
            "gt_xyz": gt,
            "video_ids": vids,
            "user_ids": usrs,
        }
    }
    tsfm_1s = {"xu_pami18": float(np.mean(orthodromic_distance_rad(m, gt)[:, 4]))}

    cal_h0 = calibrate_neighbor_blend_scope(
        scope="per_dataset",
        dataset_inputs=inps,
        tsfm_val_1s_by_ds=tsfm_1s,
        force_candidate_id="H0_neighbor",
    )
    w_rec = np.asarray(cal_h0["winner"]["params_by_ds"]["xu_pami18"]["w_motion"], dtype=np.float64)
    assert np.allclose(w_rec, w_true, atol=0.05 + 1e-9)
    assert np.allclose(w_rec[:6], 1.0)
    assert np.allclose(w_rec[15:], 0.0)
    assert cal_h0["winner"]["per_dataset"]["xu_pami18"]["ortho_mean_all"] < 0.002

    # Full ladder: noisy saliency MUST be discarded vs H0_neighbor.
    cal_full = calibrate_neighbor_blend_scope(
        scope="per_dataset",
        dataset_inputs=inps,
        tsfm_val_1s_by_ds=tsfm_1s,
        include_saliency_candidate=True,
    )
    by_id = {row["candidate_id"]: row for row in cal_full["candidates"]}
    assert by_id["H5a_sal_shrink"]["retained"] is False
    assert by_id["H5b_tri_sal"]["retained"] is False

    # Now make saliency exact on late horizons while corrupting m and n slightly at h>=15 -> saliency MUST win!
    m_late_bad = m.copy()
    n_late_bad = n.copy()
    m_late_bad[:, 15:, :] = _perturb_dir(gt[:, 15:, :], np.full(10, 0.6))
    n_late_bad[:, 15:, :] = _perturb_dir(gt[:, 15:, :], np.full(10, 0.5))
    sal_good = m.copy()
    sal_good[:, 15:, :] = gt[:, 15:, :]
    inps_sal = {
        "xu_pami18": {
            **inps["xu_pami18"],
            "pred_xyz": m_late_bad,
            "neighbor_xyz": n_late_bad,
            "sal_peak1_xyz": sal_good,
        }
    }
    cal_sal_win = calibrate_neighbor_blend_scope(
        scope="per_dataset",
        dataset_inputs=inps_sal,
        tsfm_val_1s_by_ds={"xu_pami18": float(np.mean(orthodromic_distance_rad(m_late_bad, gt)[:, 4]))},
        include_saliency_candidate=True,
    )
    assert cal_sal_win["winner"]["candidate_id"] in ("H5a_sal_shrink", "H5b_tri_sal")
    assert cal_sal_win["winner"]["lovo_macro"] < cal_sal_win["h0"]["lovo_macro"] - 0.01

    # Tie-break helper check toward larger w.
    e_hk = np.ones((25, 21), dtype=np.float64)
    e_hk[:, 10] = 0.2
    e_hk[5, 16] = 0.2 + 5e-13
    idx, w_t = select_h0_from_error_table(e_hk)
    assert idx[5] == 16 and np.isclose(w_t[5], H0_WEIGHT_GRID[16])


def test_val_gate_b3_pass_and_all_stop_cases():
    n_tr_xu, n_tr_dv, n_tr_fn = 40, 20, 12
    datasets = ("david_mmsys18", "fan_nossdav17", "xu_pami18")

    def _make_traces(n: int, mean_v: float, spread: float = 0.01, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return mean_v + rng.normal(scale=spread, size=n)

    def _run_gate(
        *,
        xu_cand: float = 0.372,
        xu_cub: float = 0.3803,
        xu_pos: float = 0.3704846,
        xu_spread: float = 0.005,
        dv_cand: float = 0.945,
        fn_cand: float = 0.478,
        xu_1s: float = 0.255,
        sal_source: str = "gt_sal",
    ) -> dict:
        cand_tr = {
            "xu_pami18": _make_traces(n_tr_xu, xu_cand, spread=xu_spread, seed=1),
            "david_mmsys18": _make_traces(n_tr_dv, dv_cand, spread=0.02, seed=2),
            "fan_nossdav17": _make_traces(n_tr_fn, fn_cand, spread=0.02, seed=3),
        }
        cub_tr = {
            "xu_pami18": _make_traces(n_tr_xu, xu_cub, spread=0.005, seed=10),
            "david_mmsys18": _make_traces(n_tr_dv, 0.9428, spread=0.02, seed=11),
            "fan_nossdav17": _make_traces(n_tr_fn, 0.4757, spread=0.02, seed=12),
        }
        pos_tr = {"xu_pami18": _make_traces(n_tr_xu, xu_pos, spread=0.005, seed=20)}
        tsfm_tr = {
            "xu_pami18": _make_traces(n_tr_xu, 0.4309, seed=30),
            "david_mmsys18": _make_traces(n_tr_dv, 1.0312, seed=31),
            "fan_nossdav17": _make_traces(n_tr_fn, 0.5616, seed=32),
        }
        stat_tr = {
            "xu_pami18": _make_traces(n_tr_xu, 0.4295, seed=40),
            "david_mmsys18": _make_traces(n_tr_dv, 1.0377, seed=41),
            "fan_nossdav17": _make_traces(n_tr_fn, 0.5576, seed=42),
        }
        cand_recs = {
            "xu_pami18": {"ortho_rad_mean_all": float(np.mean(cand_tr["xu_pami18"])), "ortho_rad_1s": xu_1s, "n_origins": 100},
            "david_mmsys18": {"ortho_rad_mean_all": float(np.mean(cand_tr["david_mmsys18"])), "ortho_rad_1s": 0.499, "n_origins": 100},
            "fan_nossdav17": {"ortho_rad_mean_all": float(np.mean(cand_tr["fan_nossdav17"])), "ortho_rad_1s": 0.318, "n_origins": 100},
        }
        cub_recs = {ds: {"ortho_rad_mean_all": float(np.mean(cub_tr[ds]))} for ds in datasets}
        pos_recs = {"xu_pami18": {"ortho_rad_mean_all": float(np.mean(pos_tr["xu_pami18"]))}}
        tsfm_recs = {
            "xu_pami18": {"ortho_rad_mean_all": float(np.mean(tsfm_tr["xu_pami18"])), "ortho_rad_1s": 0.2554},
            "david_mmsys18": {"ortho_rad_mean_all": float(np.mean(tsfm_tr["david_mmsys18"])), "ortho_rad_1s": 0.4991},
            "fan_nossdav17": {"ortho_rad_mean_all": float(np.mean(tsfm_tr["fan_nossdav17"])), "ortho_rad_1s": 0.3179},
        }
        stat_recs = {ds: {"ortho_rad_mean_all": float(np.mean(stat_tr[ds]))} for ds in datasets}
        return evaluate_val_gate_b3(
            datasets=datasets,
            sal_source=sal_source,
            primary_model="chronos3_base",
            cand_val_by_ds=cand_recs,
            cand_trace_all_by_ds=cand_tr,
            tsfm_val_by_ds=tsfm_recs,
            tsfm_trace_all_by_ds=tsfm_tr,
            static_val_by_ds=stat_recs,
            static_trace_all_by_ds=stat_tr,
            cub360_val_by_ds=None if sal_source == "cb_sal" else cub_recs,
            cub360_trace_all_by_ds=None if sal_source == "cb_sal" else cub_tr,
            pos_transformer_val_by_ds=pos_recs,
            pos_transformer_trace_all_by_ds=pos_tr,
        )

    # 1. Clean PASS.
    g_pass = _run_gate()
    assert g_pass["val_gate_verdict"] == "PASS_TO_FREEZE"
    assert g_pass["stop_reasons"] == []
    assert g_pass["main_gate_xu_pami18"]["passed"] is True
    assert g_pass["aux_gates"]["passed"] is True
    assert g_pass["short_horizon_1s_guard"]["passed"] is True

    # 2. FAIL M1: CI95 upper >= 0 even though point < cub360.
    g_ci = _run_gate(xu_cand=0.3798, xu_cub=0.3803, xu_spread=0.08)
    assert g_ci["val_gate_verdict"] == "STOP_FOR_RESEARCHER"
    assert "STOP_CONDITION_2_MAIN_CUB360" in g_ci["stop_reasons"]

    # 3. FAIL M2: delta vs pos_transformer > +0.005.
    g_pos = _run_gate(xu_cand=0.3762, xu_cub=0.3850, xu_pos=0.3704846, xu_spread=0.002)
    assert g_pos["val_gate_verdict"] == "STOP_FOR_RESEARCHER"
    assert "STOP_CONDITION_2_MAIN_POS_TRANSFORMER" in g_pos["stop_reasons"]

    # 4. FAIL Aux: david > cub360 + 0.010.
    g_aux = _run_gate(dv_cand=0.965)
    assert g_aux["val_gate_verdict"] == "STOP_FOR_RESEARCHER"
    assert "STOP_CONDITION_2_AUX_GATE" in g_aux["stop_reasons"]

    # 5. FAIL 1s guard: xu_1s > 0.2554 + 0.015.
    g_1s = _run_gate(xu_1s=0.272)
    assert g_1s["val_gate_verdict"] == "STOP_FOR_RESEARCHER"
    assert "SHORT_HORIZON_1S_GUARD_FAIL" in g_1s["stop_reasons"]

    # 6. cb_sal mode: cub360 is N/A, passes vs single source + 1s guard.
    g_cb = _run_gate(xu_cand=0.410, dv_cand=1.010, fn_cand=0.540, sal_source="cb_sal")
    assert g_cb["val_gate_verdict"] == "PASS_TO_FREEZE"
    assert g_cb["main_gate_xu_pami18"]["status"] == "N/A (cb_sal)"


def _build_b3_synthetic_env(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    data_dir = tmp_path / "data"
    res_dir = tmp_path / "results"
    targets = [
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, -1.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([0.5, 0.8, 0.3]),
        np.array([-0.4, 0.7, 0.5]),
    ]
    for vi, v in enumerate((*DAVID_V_TRAIN[:2], *DAVID_V_VAL[:2], *DAVID_V_TEST[:2])):
        for ui, u in enumerate((*DAVID_U_TRAIN[:4], *DAVID_U_TEST[:4])):
            _write_rotating_trace(data_dir / "david_mmsys18" / "sampled" / v / u, 70, targets[vi], 0.025, 0.02 * ((ui % 3) - 1))

    for vi, v in enumerate(FAN_VIDEOS):
        for ui, u in enumerate((*FAN_U_TRAIN[:4], *FAN_U_TEST[:4])):
            _write_rotating_trace(data_dir / "fan_nossdav17" / "sampled" / v / u, 70, targets[vi % len(targets)], 0.022, 0.02 * ((ui % 3) - 1))

    xu_vids = ("KingKong", "SpaceWar", "V_A", "V_B", "V_C", "V_D")
    xu_users = [f"xu_subj_{i:02d}" for i in range(8)]
    for vi, v in enumerate(xu_vids):
        for ui, u in enumerate(xu_users):
            _write_rotating_trace(data_dir / "xu_pami18" / "sampled" / v / u, 70, targets[(vi + 2) % len(targets)], 0.020, 0.015 * ((ui % 3) - 1))

    env = dict(os.environ, VPF_DATA_DIR=str(data_dir), RESULTS_DIR=str(res_dir))
    for ds_arg in ("all", "xu_pami18"):
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "prepare_datasets.py"), "--dataset", ds_arg, "--source", "local"],
            env=env, cwd=REPO_ROOT, check=True,
        )
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "prepare_saliency.py"), "--dataset", ds_arg, "--signal", "gt_sal"],
            env=env, cwd=REPO_ROOT, check=True,
        )

    # Write synthetic cb_sal maps for new-video hook check.
    for ds in ("david_mmsys18", "fan_nossdav17", "xu_pami18"):
        cb_dir = data_dir / ds / "saliency" / "cb_sal"
        cb_dir.mkdir(parents=True, exist_ok=True)
        for sp in ("val", "test"):
            for vid in sorted({e.video_id for e in load_split(ds, sp, root=data_dir)}):
                with np.load(data_dir / ds / "saliency" / "gt_sal" / f"{vid}__u_train_sum.npz") as d:
                    sal_m = np.asarray(d["sum_map"], dtype=np.float32) / float(len(d["u_train_ids"]))
                np.savez_compressed(cb_dir / f"{vid}.npz", sal_map=sal_m)

    h_frac = np.linspace(0.0, 1.0, 25)
    for ds in ("david_mmsys18", "fan_nossdav17", "xu_pami18"):
        s0_dir = res_dir / "exp0_baselines" / ("xu_pami18" if ds == "xu_pami18" else "main")
        for sp in ("val", "test", "test_4vid"):
            if sp == "test_4vid" and ds != "david_mmsys18":
                continue
            entries = load_split(ds, sp, root=data_dir)
            hist, gt, vids, usrs, oidx = load_split_windows_with_indices(ds, entries, m_history=15, horizon=25, root=data_dir)
            p_st = np.repeat(normalize_xyz(hist[:, -1, :])[:, None, :], 25, axis=1)
            _save_cell(s0_dir, f"{ds}__{sp}__static", None, gt, vids, usrs, oidx, ref_pred_for_err=p_st)

            s1_dir = res_dir / "exp1_zeroshot" / (
                f"xu_{sp}" if ds == "xu_pami18" else ("val_grid" if sp == "val" else "test_frozen")
            )
            b2_dir = res_dir / "exp_b2_baselines" / (
                ("val_cal_xu" if sp == "val" else "test_frozen_xu") if ds == "xu_pami18" else ("val_cal" if sp == "val" else "test_frozen")
            )
            cf_dir = res_dir / "exp1_content_cf" / (
                f"xu_{sp}" if ds == "xu_pami18" else ("val_dev" if sp == "val" else "test_frozen")
            )

            # TSFM accurate at <= 1.2s, drifts late; cub360 drifts slightly early, accurate late.
            ang_c3 = np.where(h_frac < 0.25, 0.04, 0.04 + 0.70 * (h_frac - 0.25))
            ang_c2 = np.where(h_frac < 0.25, 0.06, 0.06 + 0.75 * (h_frac - 0.25))
            sp_arr = np.broadcast_to((0.1 + 0.7 * h_frac)[None, :], (gt.shape[0], 25))
            p_c3 = _perturb_dir(gt, ang_c3)
            p_c2 = _perturb_dir(gt, ang_c2)
            _save_cell(
                s1_dir, f"{ds}__{sp}__chronos3_base__xyz_renorm__m15", p_c3, gt, vids, usrs, oidx,
                spread=sp_arr, extra_rec={"online_bs1_ms_p50": 25.0, "online_bs1_ms_p95": 29.0, "latency_ms_per_origin": 3.0},
            )
            _save_cell(
                s1_dir, f"{ds}__{sp}__chronos2__xyz_renorm__m15", p_c2, gt, vids, usrs, oidx,
                spread=sp_arr, extra_rec={"online_bs1_ms_p50": 14.0, "online_bs1_ms_p95": 17.0, "latency_ms_per_origin": 2.0},
            )

            # Optional noisy saliency cell (should NOT beat TSFM+cub360 on val).
            p_sal = _perturb_dir(gt, np.full(25, 0.70))
            _save_cell(cf_dir, f"{ds}__{sp}__sal_only_peak1__gt_sal__peak1__factual", p_sal, gt, vids, usrs, oidx)

            # Compute real cub360_style errors using FROZEN_CUB360_CONFIGS.
            hist5, gt5, vids5, usrs5, oidx5 = load_split_windows_with_indices(ds, entries, m_history=5, horizon=25, root=data_dir)
            u_train = get_u_train_users(ds, root=data_dir)
            u_test = sorted({e.user_id for e in entries}) if sp != "val" else None
            ref_pool = build_cub360_reference_pool(ds, split=sp, entries=entries, u_train_users=u_train, u_test_users=u_test, root=data_dir)
            fzn_c = FROZEN_CUB360_CONFIGS[ds]
            from vpf.baselines_ext import predict_cub360_style
            p_cub_real = predict_cub360_style(
                hist_xyz=hist5, video_ids=vids5, user_ids=usrs5, origin_indices=oidx5, ref_pool=ref_pool,
                knn_mode=str(fzn_c["knn_mode"]), K=int(fzn_c["K"]), tau_knn=fzn_c["tau_knn"],
                rho=float(fzn_c["rho"]), tau_mix=float(fzn_c["tau_mix"]),
            )
            # In val_cal*: ERRORS ONLY (pred=None) -> simulates exact gap from Batch 2!
            # In test_frozen*: WITH pred_xyz_q50 (matching Batch 2 test_frozen!).
            _save_cell(
                b2_dir, f"{ds}__{sp}__cub360_style__gt_sal",
                pred=None if sp == "val" else p_cub_real,
                gt=gt5, vids=vids5, usrs=usrs5, orig_idx=oidx5,
                ref_pred_for_err=p_cub_real,
            )

            # pos_transformer error cell so xu_pami18 main gate is satisfied when fusion beats cub360.
            p_pos = _perturb_dir(gt, np.full(25, 0.25))
            _save_cell(b2_dir, f"{ds}__{sp}__pos_transformer__none", pred=None if sp == "val" else p_pos, gt=gt, vids=vids, usrs=usrs, orig_idx=oidx, ref_pred_for_err=p_pos)

    # Write frozen_baselines.json in val_cal* matching FROZEN_CUB360_CONFIGS.
    for b2_val in (res_dir / "exp_b2_baselines" / "val_cal", res_dir / "exp_b2_baselines" / "val_cal_xu"):
        (b2_val / "frozen_baselines.json").write_text(
            json.dumps({"cub360_style": FROZEN_CUB360_CONFIGS}, indent=2), encoding="utf-8"
        )

    _ = calibrate_cub360_val
    return data_dir, res_dir, env


def test_pred_cache_guards_and_end_to_end_neighbor_blend(tmp_path: Path):
    _, res_dir, env = _build_b3_synthetic_env(tmp_path)
    cache_script = str(REPO_ROOT / "scripts" / "exp_b3_pred_cache.py")
    blend_script = str(REPO_ROOT / "scripts" / "exp_b3_neighbor_blend.py")

    # 1. val_cal MUST fail before pred_cache is materialized (no silent cub360 recomputation).
    assert subprocess.run([sys.executable, blend_script, "--mode", "val_cal"], env=env, cwd=REPO_ROOT).returncode != 0

    # 2. pred_cache refuses test splits & test dirs.
    assert subprocess.run([sys.executable, cache_script, "--splits", "test"], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run(
        [sys.executable, cache_script, "--b2-baselines-dirs", str(res_dir / "exp_b2_baselines" / "test_frozen")],
        env=env, cwd=REPO_ROOT,
    ).returncode != 0

    # 3. Materialize val pred arrays with exp_b3_pred_cache (verifies cross-check against val_cal*!).
    subprocess.run([sys.executable, cache_script], env=env, cwd=REPO_ROOT, check=True)
    pc_dir = res_dir / "exp_b3_pred_cache" / "val_preds"
    assert (pc_dir / "done.marker").is_file()
    for ds in ("david_mmsys18", "fan_nossdav17", "xu_pami18"):
        cpath = pc_dir / "cells" / f"{ds}__val__cub360_style__gt_sal.npz"
        assert cpath.is_file()
        with np.load(cpath) as d:
            assert "pred_xyz_q50" in d
            p_u = normalize_xyz(np.asarray(d["pred_xyz_q50"], dtype=np.float64))
            assert float(np.max(np.abs(np.linalg.norm(p_u, axis=-1) - 1.0))) < 1e-12
    ver_rep = json.loads((pc_dir / "verification_report.json").read_text(encoding="utf-8"))
    for ds in ("david_mmsys18", "fan_nossdav17", "xu_pami18"):
        assert ver_rep[f"{ds}__val__cub360_style__gt_sal"]["b2_crosscheck"]["abs_mean_diff"] < 1e-6

    # 4. val_cal refuses test splits, --frozen-spec, and any test RunDir paths.
    assert subprocess.run([sys.executable, blend_script, "--mode", "val_cal", "--splits", "test"], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, blend_script, "--mode", "val_cal", "--frozen-spec", str(tmp_path / "f.json")], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run(
        [sys.executable, blend_script, "--mode", "val_cal", "--s1-zeroshot-dirs", str(res_dir / "exp1_zeroshot" / "test_frozen")],
        env=env, cwd=REPO_ROOT,
    ).returncode != 0
    assert subprocess.run(
        [sys.executable, blend_script, "--mode", "val_cal", "--b2-baselines-dirs", str(res_dir / "exp_b2_baselines" / "test_frozen_xu")],
        env=env, cwd=REPO_ROOT,
    ).returncode != 0

    # test_frozen refuses --quick, missing --frozen-spec, and STOP_FOR_RESEARCHER.
    assert subprocess.run([sys.executable, blend_script, "--mode", "test_frozen", "--quick"], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, blend_script, "--mode", "test_frozen"], env=env, cwd=REPO_ROOT).returncode != 0
    stop_spec = tmp_path / "stop.json"
    stop_spec.write_text(json.dumps({"val_gate_verdict": "STOP_FOR_RESEARCHER", "sal_source": "gt_sal"}), encoding="utf-8")
    assert subprocess.run(
        [sys.executable, blend_script, "--mode", "test_frozen", "--frozen-spec", str(stop_spec)],
        env=env, cwd=REPO_ROOT,
    ).returncode != 0

    # 5. Run full val_cal on stored preds.
    subprocess.run([sys.executable, blend_script, "--mode", "val_cal", "--sal-source", "gt_sal"], env=env, cwd=REPO_ROOT, check=True)
    v_dir = res_dir / "exp_b3_neighbor_blend" / "val_cal_gt_sal"
    assert (v_dir / "done.marker").is_file()
    for fname in ("config.json", "metrics.jsonl", "calibration_table.json", "val_gate_report.json", "frozen_spec.json", "frozen_weights_curves.json"):
        assert (v_dir / fname).is_file(), f"Missing {fname}"

    v_gate = json.loads((v_dir / "val_gate_report.json").read_text(encoding="utf-8"))
    assert v_gate["val_gate_verdict"] == "PASS_TO_FREEZE"
    assert v_gate["locked_gate"]["main_gate_xu_pami18"]["passed"] is True
    assert "lovo_oof_audit" in v_gate["locked_gate"]

    f_spec = json.loads((v_dir / "frozen_spec.json").read_text(encoding="utf-8"))
    assert f_spec["val_gate_verdict"] == "PASS_TO_FREEZE"

    curves = json.loads((v_dir / "frozen_weights_curves.json").read_text(encoding="utf-8"))
    assert curves["schema_version"] == "1.0"
    assert curves["fusion_family"] == "neighbor_blend"
    assert len(curves["horizons_sec"]) == 25

    # 6. Run test_frozen once + verify provenance, resume idempotency, summary-only.
    test_cmd = [
        sys.executable, blend_script, "--mode", "test_frozen", "--sal-source", "gt_sal",
        "--frozen-spec", str(v_dir / "frozen_spec.json"),
    ]
    subprocess.run(test_cmd, env=env, cwd=REPO_ROOT, check=True)
    t_dir = res_dir / "exp_b3_neighbor_blend" / "test_frozen_gt_sal"
    assert (t_dir / "done.marker").is_file()
    assert (t_dir / "test_gate_check.json").is_file()

    t_recs = [json.loads(l) for l in (t_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    xu_main = [r for r in t_recs if r["dataset"] == "xu_pami18" and r["split"] == "test" and r["variant"] == "main" and r["base_model"] == "chronos3_base"]
    assert len(xu_main) == 1 and xu_main[0]["test_provenance"] == "unseen_official_holdout"
    dv_main = [r for r in t_recs if r["dataset"] == "david_mmsys18" and r["split"] == "test" and r["variant"] == "main" and r["base_model"] == "chronos3_base"]
    assert len(dv_main) == 1 and dv_main[0]["test_provenance"] == "already_seen_2026_12_07"

    # --resume is exact no-op and --summary-only works.
    subprocess.run([*test_cmd, "--resume"], env=env, cwd=REPO_ROOT, check=True)
    assert len([l for l in (t_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]) == len(t_recs)
    sum_out = subprocess.run(
        [sys.executable, blend_script, "--mode", "test_frozen", "--sal-source", "gt_sal", "--summary-only"],
        env=env, cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )
    assert "unseen_official_holdout" in sum_out.stdout

    # 7. New-video cb_sal hook smoke on val_cal (no cub360 neighbors needed).
    subprocess.run(
        [sys.executable, blend_script, "--mode", "val_cal", "--sal-source", "cb_sal"],
        env=env, cwd=REPO_ROOT, check=True,
    )
    cb_gate = json.loads((res_dir / "exp_b3_neighbor_blend" / "val_cal_cb_sal" / "val_gate_report.json").read_text(encoding="utf-8"))
    assert cb_gate["val_gate_verdict"] == "PASS_TO_FREEZE"
    assert cb_gate["locked_gate"]["main_gate_xu_pami18"]["status"] == "N/A (cb_sal)"


def test_pred_cache_optional_neural_materialization(tmp_path: Path):
    import vpf.neural_baselines as nb

    data_dir, res_dir, env = _build_b3_synthetic_env(tmp_path)
    ds = "xu_pami18"
    m_hist = 15
    entries = load_split(ds, "val", root=data_dir)
    hist, gt, vids, usrs, oidx = load_split_windows_with_indices(ds, entries, m_history=m_hist, horizon=25, root=data_dir)

    b2_xu = res_dir / "exp_b2_baselines" / "val_cal_xu"
    ckpt_path = b2_xu / "checkpoints" / f"{ds}__pos_transformer__none.pt"
    model = nb.build_neural_model("pos_transformer", m_history=m_hist, horizon=25)
    sha = nb.save_neural_checkpoint(
        ckpt_path,
        model=model,
        model_name="pos_transformer",
        dataset=ds,
        sal_source="none",
        m_history=m_hist,
        horizon=25,
        best_epoch=1,
        best_val_ortho_mean_all=0.5,
        best_val_ortho_5s=0.6,
        seed=42,
    )
    eval_res = nb.evaluate_neural_checkpoint(
        checkpoint_path=ckpt_path,
        expected_sha256=sha,
        eval_ds=nb.PosOnlyDataset(hist, gt),
        eval_hist_xyz=hist,
        batch_size=64,
        device="cpu",
        latency_probe=False,
    )
    _save_cell(
        b2_xu,
        f"{ds}__val__pos_transformer__none",
        pred=None,
        gt=gt,
        vids=vids,
        usrs=usrs,
        orig_idx=oidx,
        ref_pred_for_err=eval_res["pred_xyz_64"],
    )
    fzn_path = b2_xu / "frozen_baselines.json"
    fzn = json.loads(fzn_path.read_text(encoding="utf-8"))
    fzn["neural"] = {
        f"{ds}__pos_transformer__none": {
            "dataset": ds,
            "method": "pos_transformer",
            "sal_source": "none",
            "m_history": m_hist,
            "checkpoint_relpath": f"checkpoints/{ds}__pos_transformer__none.pt",
            "checkpoint_sha256": sha,
        }
    }
    fzn_path.write_text(json.dumps(fzn, indent=2), encoding="utf-8")

    cache_script = str(REPO_ROOT / "scripts" / "exp_b3_pred_cache.py")
    subprocess.run(
        [
            sys.executable, cache_script,
            "--datasets", ds,
            "--methods", "cub360_style,pos_transformer",
            "--device", "cpu",
            "--run-name", "val_preds_neural",
        ],
        env=env, cwd=REPO_ROOT, check=True,
    )
    pc_dir = res_dir / "exp_b3_pred_cache" / "val_preds_neural"
    with np.load(pc_dir / "cells" / f"{ds}__val__pos_transformer__none.npz") as d:
        assert "pred_xyz_q50" in d
        p_u = normalize_xyz(np.asarray(d["pred_xyz_q50"], dtype=np.float64))
        assert float(np.max(np.abs(np.linalg.norm(p_u, axis=-1) - 1.0))) < 1e-12
    ver_rep = json.loads((pc_dir / "verification_report.json").read_text(encoding="utf-8"))
    assert ver_rep[f"{ds}__val__pos_transformer__none"]["b2_crosscheck"]["abs_mean_diff"] < 1e-6


def test_public_repo_anonymity_b3():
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
    pat_drive = re.compile(r"drive\.mount|google\.colab|" + "My" + "Drive", re.IGNORECASE)
    files = [
        REPO_ROOT / "src" / "vpf" / "neighbor_blend.py",
        REPO_ROOT / "scripts" / "exp_b3_pred_cache.py",
        REPO_ROOT / "scripts" / "exp_b3_neighbor_blend.py",
        Path(__file__),
    ]
    for p in files:
        txt = p.read_text(encoding="utf-8")
        m_a = pat_anon.search(txt)
        assert not m_a, f"Non-anonymous token {m_a.group(0)!r} found in {p}"
        m_s = pat_subj.search(txt)
        assert not m_s, f"Subject-like identifier {m_s.group(0)!r} found in {p}"
        m_d = pat_drive.search(txt)
        assert not m_d, f"Forbidden Drive token {m_d.group(0)!r} found in {p}"
