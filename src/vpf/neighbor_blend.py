"""Batch 3 horizon-adaptive training-free neighbor-TSFM spherical fusion.

Pure NumPy float64 implementation on S^2 with zero torch/chronos/timesfm imports.
Fuses zero-shot TSFM forecasts (`chronos3_base` primary) with frozen CUB360-style
neighbor-group future predictions (`cub360_style`), calibrated strictly on `val`
via within-`val` Leave-One-Video-Out cross-validation (LOVO-CV):

- `H0_neighbor` (`nblend_simple`): mandatory simplest floor, per-horizon convex chordal mix
  `normalize(w_h * tsfm + (1 - w_h) * cub360_pred)` with `w_h in {0, 0.05, ..., 1}`.
- `H1a_neighbor` (`nblend_smooth_param`): 4-param stretched-exponential horizon curve.
- `H1b_neighbor` (`nblend_smooth_iso`): exact Viterbi DP monotone non-increasing schedule + TV penalty.
- `H2_slerp` / `H2_slerp_iso` (`nblend_slerp`, `nblend_slerp_iso`): geodesic SLERP two-way mix.
- `H3_ugate` (`nblend_ugate`): within-horizon standardized TSFM spread & disagreement gating.
- `H4a_damped_static` / `H4b_tri_static`: static-fixation damping / 3-anchor simplex.
- `H5a_sal_shrink` / `H5b_tri_sal`: optional saliency third component (`sal_only_peak1`),
  retained strictly only if it beats `H0_neighbor` and non-saliency candidates on `val` LOVO-CV.

Also implements the locked Batch 3 Val Gate (`xu_pami18` main + `david`/`fan` aux + 1s guard),
`cb_sal` new-video hook (TSFM + predicted saliency when no neighbors exist), Step 6 curve
export (`frozen_weights_curves.json`), and single-origin (`bs=1`) CPU fusion latency probe.
"""

from __future__ import annotations

import math
import time
from typing import Any, Mapping, Sequence

import numpy as np

from vpf.fusion import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    _as_unit_preserving_exact,
    _broadcast_static_anchor,
    paired_bootstrap_ci,
)
from vpf.horizon_blend import (
    H0_WEIGHT_GRID,
    H1A_P_GRID,
    H1A_TAU_GRID,
    H1B_LAMBDA_TV_GRID,
    H3_DAMPED_PAIRS,
    H3_SIMPLEX_WEIGHTS,
    _eval_2way_errs_from_stats,
    _eval_2way_table_by_video,
    _eval_3way_simplex_table_by_video,
    _eval_h1a_table_by_video,
    _group_video_indices,
    _lovo_2way_grid_and_dp,
    _precompute_2way_pair_stats,
    apply_h4_gate_weights,
    blend_2way,
    blend_chordal_2way,
    blend_chordal_3way,
    damped_horizon_schedule,
    damped_motion_anchor,
    fit_h4_standardizer,
    fit_h4_standardizer_pooled,
    select_h0_from_error_table,
    select_h3_from_error_table,
    solve_monotone_dp,
    standardize_h4_covariates,
)
from vpf.metrics import orthodromic_distance_rad
from vpf.protocol import DEFAULT_PROTOCOL

# Locked frozen cub360_style configurations (do not re-search in Batch 3).
FROZEN_CUB360_CONFIGS: dict[str, dict[str, Any]] = {
    "xu_pami18": {
        "knn_mode": "hist_knn",
        "K": 10,
        "tau_knn": "inf",
        "rho": 0.5,
        "tau_mix": 3.0,
    },
    "david_mmsys18": {
        "knn_mode": "future_knn",
        "K": 999,
        "tau_knn": 0.5,
        "rho": 0.85,
        "tau_mix": 2.0,
    },
    "fan_nossdav17": {
        "knn_mode": "hist_knn",
        "K": 999,
        "tau_knn": 0.5,
        "rho": 0.5,
        "tau_mix": 3.0,
    },
}

B3_MAIN_DATASET: str = "xu_pami18"
B3_AUX_DATASETS: tuple[str, ...] = ("david_mmsys18", "fan_nossdav17")
B3_ALL_DATASETS: tuple[str, ...] = ("david_mmsys18", "fan_nossdav17", "xu_pami18")
B3_PRIMARY_MODEL: str = "chronos3_base"

# Locked Batch 3 pre-registered gate constants (EXPERIMENTS 94f1e02 — DO NOT CHANGE).
B3_MAX_POS_TRANSFORMER_DELTA_RAD: float = 0.0050
B3_MAX_AUX_DELTA_RAD: float = 0.0100
B3_SHORT_HORIZON_GUARD_RAD: float = 0.0150
B3_MAX_FALLBACK_FRAC: float = 1e-4

# Candidate ladder search & Occam discard thresholds (val LOVO-CV).
B3_H1A_W0_GRID: tuple[float, ...] = (0.80, 0.90, 1.00)
B3_H1A_W_INF_GRID: tuple[float, ...] = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
B3_H1A_GEOM_MODES: tuple[str, ...] = ("chordal", "slerp")
B3_UGATE_GAMMA_U_GRID: tuple[float, ...] = (0.0, 0.15, 0.30, 0.60, 1.00)
B3_UGATE_GAMMA_D_GRID: tuple[float, ...] = (-0.60, -0.30, 0.0, 0.30, 0.60)
B3_SAL_ALPHA_PAIRS: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),
    *((am, ta) for am in (0.05, 0.10, 0.20, 0.30) for ta in (1.5, 3.0)),
)

B3_DELTA_KEEP_SMOOTH_RAD: float = 0.0  # any strict LOVO improvement over H0_neighbor
B3_DELTA_KEEP_EXPR_RAD: float = 0.0005
B3_DELTA_KEEP_COMPLEX_RAD: float = 0.0010
B3_MAX_SMOOTH_REGRESSION_RAD: float = 0.0020
B3_MAX_REGRESSION_VS_H0_RAD: float = 0.0010
B3_MAX_AUX_LOVO_REG_RAD: float = 0.0030
B3_SMOOTH_PREFER_PARAM_BAND_RAD: float = 0.0010
B3_TIE_BAND_RAD: float = 0.0005
B3_PER_DATASET_SCOPE_MARGIN_RAD: float = 0.0020

CANDIDATE_METHOD_MAP_B3: dict[str, str] = {
    "H0_neighbor": "nblend_simple",
    "H1a_neighbor": "nblend_smooth_param",
    "H1b_neighbor": "nblend_smooth_iso",
    "H2_slerp": "nblend_slerp",
    "H2_slerp_iso": "nblend_slerp_iso",
    "H3_ugate": "nblend_ugate",
    "H4a_damped_static": "nblend_damped_static",
    "H4b_tri_static": "nblend_tri_static",
    "H5a_sal_shrink": "nblend_sal_shrink",
    "H5b_tri_sal": "nblend_tri_sal",
}

CANDIDATE_COMPLEXITY_ORDER_B3: dict[str, int] = {
    "H1a_neighbor": 1,
    "H0_neighbor": 2,
    "H1b_neighbor": 3,
    "H2_slerp": 4,
    "H2_slerp_iso": 5,
    "H4a_damped_static": 6,
    "H3_ugate": 7,
    "H5a_sal_shrink": 8,
    "H4b_tri_static": 9,
    "H5b_tri_sal": 10,
}

B3_ABLATIONS: tuple[str, ...] = (
    "ablate_simple_h0",
    "ablate_no_neighbor",
    "ablate_pure_neighbor",
    "ablate_equal_weights",
)


def candidate_method_name_b3(candidate_id: str) -> str:
    return CANDIDATE_METHOD_MAP_B3.get(candidate_id, f"nblend_{candidate_id.lower()}")


def candidate_complexity_rank_b3(candidate_id: str) -> int:
    return CANDIDATE_COMPLEXITY_ORDER_B3.get(candidate_id, 99)


def weibull_neighbor_weights(
    w_0: float,
    w_inf: float,
    tau: float,
    p: float,
    *,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> np.ndarray:
    """4-parameter stretched-exponential horizon curve `w_inf + (w_0 - w_inf) * exp(-(t/tau)^p)`."""
    if tau <= 0.0 or p <= 0.0:
        raise ValueError(f"tau and p must be positive, got tau={tau}, p={p}")
    t_h = np.arange(1, horizon + 1, dtype=np.float64) * float(dt_sec)
    w = float(w_inf) + (float(w_0) - float(w_inf)) * np.exp(-np.power(t_h / float(tau), float(p)))
    return np.clip(w, 0.0, 1.0)


def neighbor_disagreement_norm(m_xyz: np.ndarray, n_xyz: np.ndarray) -> np.ndarray:
    """Normalized great-circle disagreement `angle(m, n) / pi` in `[0, 1]`."""
    m_u = _as_unit_preserving_exact(m_xyz)
    n_u = _as_unit_preserving_exact(n_xyz)
    ang = orthodromic_distance_rad(m_u, n_u)
    return np.clip(ang / math.pi, 0.0, 1.0)


def apply_neighbor_blend(
    m_xyz: np.ndarray,
    n_xyz: np.ndarray,
    *,
    params: Mapping[str, Any],
    pred_spread_rad: np.ndarray | None = None,
    static_xyz: np.ndarray | None = None,
    sal_peak1_xyz: np.ndarray | None = None,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Apply frozen Batch 3 fusion parameters to `(N, H, 3)` motion and neighbor arrays."""
    m_u = _as_unit_preserving_exact(m_xyz)
    n_u = _as_unit_preserving_exact(n_xyz)
    if m_u.shape != n_u.shape or m_u.ndim < 2 or m_u.shape[-1] != 3:
        raise ValueError(f"Expected matching (..., H, 3) arrays, got m={m_u.shape}, n={n_u.shape}")
    horizon = m_u.shape[-2]

    eta_max = float(params.get("eta_max", 0.0))
    tau_eta = float(params.get("tau_eta", 1.0))
    fb_total = 0
    if eta_max > 0.0:
        if static_xyz is None:
            raise ValueError("static_xyz is required when eta_max > 0")
        m_eff, fb_d = damped_motion_anchor(
            m_u, static_xyz, eta_max=eta_max, tau_eta=tau_eta, dt_sec=dt_sec, return_fallbacks=True
        )
        fb_total += fb_d
    else:
        m_eff = m_u

    geom = str(params.get("geom", "chordal"))
    third_anchor = str(params.get("third_anchor", "none"))
    w_mot = np.asarray(params["w_motion"], dtype=np.float64)
    w_nbr = np.asarray(params.get("w_neighbor", 1.0 - w_mot), dtype=np.float64)
    w_third = np.asarray(params.get("w_third", np.zeros(horizon, dtype=np.float64)), dtype=np.float64)

    # 3-anchor simplex (`H4b_tri_static` or `H5b_tri_sal`).
    if third_anchor in ("static", "sal_peak1") and np.any(w_third > 0.0):
        if third_anchor == "static":
            if static_xyz is None:
                raise ValueError("static_xyz is required for third_anchor='static'")
            t_u = _broadcast_static_anchor(static_xyz, m_eff.shape)
        else:
            if sal_peak1_xyz is None:
                raise ValueError("sal_peak1_xyz is required for third_anchor='sal_peak1'")
            t_u = _as_unit_preserving_exact(sal_peak1_xyz)
        out, fb_b = blend_chordal_3way(m_eff, t_u, n_u, w_mot, w_third, w_nbr, return_fallbacks=True)
        fb_total += fb_b
        return (out, fb_total) if return_fallbacks else out

    # Per-origin uncertainty + disagreement gating (`H3_ugate`).
    gamma_u = float(params.get("gamma_u", 0.0))
    gamma_d = float(params.get("gamma_d", 0.0))
    if gamma_u != 0.0 or gamma_d != 0.0:
        if pred_spread_rad is None:
            raise ValueError("pred_spread_rad is required when ugate parameters are non-zero")
        std = params.get("standardizer")
        if std is None:
            raise ValueError("standardizer is required when ugate parameters are non-zero")
        dis = neighbor_disagreement_norm(m_eff, n_u)
        s_tilde, d_tilde = standardize_h4_covariates(pred_spread_rad, dis, std)
        w_eff: np.ndarray = apply_h4_gate_weights(w_mot, s_tilde, d_tilde, gamma_u=gamma_u, gamma_c=gamma_d)
    else:
        w_eff = w_mot

    base_out, fb_2 = blend_2way(m_eff, n_u, w_eff, geom=geom, return_fallbacks=True)
    fb_total += fb_2

    # Late-horizon saliency shrinkage (`H5a_sal_shrink`).
    alpha_max = float(params.get("alpha_max", 0.0))
    tau_alpha = float(params.get("tau_alpha", 1.5))
    if alpha_max > 0.0:
        if sal_peak1_xyz is None:
            raise ValueError("sal_peak1_xyz is required when alpha_max > 0")
        alpha_h = damped_horizon_schedule(alpha_max, tau_alpha, horizon=horizon, dt_sec=dt_sec)
        sal_u = _as_unit_preserving_exact(sal_peak1_xyz)
        out, fb_s = blend_chordal_2way(base_out, sal_u, 1.0 - alpha_h, return_fallbacks=True)
        fb_total += fb_s
        return (out, fb_total) if return_fallbacks else out

    return (base_out, fb_total) if return_fallbacks else base_out


def build_h1a_neighbor_grid(
    *,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Build parametric Weibull horizon schedules `(configs, w_curves (C, H))`."""
    configs: list[dict[str, Any]] = []
    curves: list[np.ndarray] = []
    for geom in B3_H1A_GEOM_MODES:
        for w0 in B3_H1A_W0_GRID:
            for w_inf in B3_H1A_W_INF_GRID:
                if w_inf > w0 + 1e-12:
                    continue
                for tau in H1A_TAU_GRID:
                    for p in H1A_P_GRID:
                        configs.append(
                            {
                                "geom": geom,
                                "w_0": float(w0),
                                "w_inf": float(w_inf),
                                "tau": float(tau),
                                "p": float(p),
                            }
                        )
                        curves.append(
                            weibull_neighbor_weights(
                                w0, w_inf, tau, p, horizon=horizon, dt_sec=dt_sec
                            )
                        )
    return configs, np.stack(curves, axis=0)


# ---------------------------------------------------------------------------
# Out-of-Fold LOVO-CV Evaluators (Zero Val Video Leakage)
# ---------------------------------------------------------------------------


def _pack_ds_eval(pred_xyz: np.ndarray, gt_xyz: np.ndarray, tsfm_1s: float) -> dict[str, Any]:
    errs = orthodromic_distance_rad(pred_xyz, gt_xyz)
    o1 = float(np.mean(errs[:, 4]))
    return {
        "ortho_1s": o1,
        "ortho_5s": float(np.mean(errs[:, 24])),
        "ortho_mean_all": float(np.mean(errs)),
        "guard_violated": o1 > float(tsfm_1s) + B3_SHORT_HORIZON_GUARD_RAD,
    }


def _trace_mean_all(
    pred_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    video_ids: Sequence[str],
    user_ids: Sequence[str],
) -> np.ndarray:
    errs = orthodromic_distance_rad(pred_xyz, gt_xyz)
    groups: dict[tuple[str, str], list[int]] = {}
    for idx, (vid, uid) in enumerate(zip(video_ids, user_ids)):
        groups.setdefault((str(vid), str(uid)), []).append(idx)
    return np.asarray([float(np.mean(errs[idxs])) for idxs in groups.values()], dtype=np.float64)


def _assemble_candidate_record(
    *,
    candidate_id: str,
    datasets: Sequence[str],
    params_by_ds: Mapping[str, dict[str, Any]],
    full_pred_by_ds: Mapping[str, np.ndarray],
    lovo_pred_by_ds: Mapping[str, np.ndarray],
    gt_by_ds: Mapping[str, np.ndarray],
    vids_by_ds: Mapping[str, Sequence[str]],
    usrs_by_ds: Mapping[str, Sequence[str]],
    tsfm_1s_by_ds: Mapping[str, float],
    lovo_degenerate: bool,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    per_ds: dict[str, dict[str, Any]] = {}
    lovo_per_ds: dict[str, dict[str, Any]] = {}
    lovo_traces_by_ds: dict[str, np.ndarray] = {}
    full_traces_by_ds: dict[str, np.ndarray] = {}

    for ds in datasets:
        per_ds[ds] = _pack_ds_eval(full_pred_by_ds[ds], gt_by_ds[ds], tsfm_1s_by_ds[ds])
        lovo_per_ds[ds] = _pack_ds_eval(lovo_pred_by_ds[ds], gt_by_ds[ds], tsfm_1s_by_ds[ds])
        full_traces_by_ds[ds] = _trace_mean_all(
            full_pred_by_ds[ds], gt_by_ds[ds], vids_by_ds[ds], usrs_by_ds[ds]
        )
        lovo_traces_by_ds[ds] = _trace_mean_all(
            lovo_pred_by_ds[ds], gt_by_ds[ds], vids_by_ds[ds], usrs_by_ds[ds]
        )

    rec: dict[str, Any] = {
        "candidate_id": candidate_id,
        "method_name": candidate_method_name_b3(candidate_id),
        "params_by_ds": {ds: dict(params_by_ds[ds]) for ds in datasets},
        "per_dataset": per_ds,
        "lovo_per_dataset": lovo_per_ds,
        "guard_violated": any(v["guard_violated"] for v in per_ds.values()),
        "lovo_guard_violated": any(v["guard_violated"] for v in lovo_per_ds.values()),
        "macro_mean_all": float(np.mean([v["ortho_mean_all"] for v in per_ds.values()])),
        "macro_5s": float(np.mean([v["ortho_5s"] for v in per_ds.values()])),
        "lovo_macro": float(np.mean([v["ortho_mean_all"] for v in lovo_per_ds.values()])),
        "lovo_macro_5s": float(np.mean([v["ortho_5s"] for v in lovo_per_ds.values()])),
        "lovo_by_ds": {ds: float(lovo_per_ds[ds]["ortho_mean_all"]) for ds in datasets},
        "lovo_degenerate": bool(lovo_degenerate),
        "_full_pred_by_ds": dict(full_pred_by_ds),
        "_lovo_pred_by_ds": dict(lovo_pred_by_ds),
        "_full_traces_by_ds": full_traces_by_ds,
        "_lovo_traces_by_ds": lovo_traces_by_ds,
    }
    if extra_meta:
        rec.update(dict(extra_meta))
    return rec


def _base_params(
    *,
    candidate_id: str,
    w_motion: Sequence[float],
    geom: str = "chordal",
    smooth_reg: str = "none",
    lambda_tv: float | None = None,
    eta_max: float = 0.0,
    tau_eta: float = 1.0,
    gamma_u: float = 0.0,
    gamma_d: float = 0.0,
    standardizer: Mapping[str, Any] | None = None,
    third_anchor: str = "none",
    w_third: Sequence[float] | None = None,
    alpha_max: float = 0.0,
    tau_alpha: float = 1.5,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    w_m = [float(x) for x in w_motion]
    horizon = len(w_m)
    w_t = [0.0] * horizon if w_third is None else [float(x) for x in w_third]
    w_n = [max(0.0, 1.0 - w_m[h] - w_t[h]) for h in range(horizon)]
    out: dict[str, Any] = {
        "candidate_id": candidate_id,
        "geom": geom,
        "smooth_reg": smooth_reg,
        "lambda_tv": lambda_tv,
        "w_motion": w_m,
        "w_neighbor": w_n,
        "w_third": w_t,
        "third_anchor": third_anchor,
        "eta_max": float(eta_max),
        "tau_eta": float(tau_eta),
        "gamma_u": float(gamma_u),
        "gamma_d": float(gamma_d),
        "standardizer": dict(standardizer) if standardizer is not None else None,
        "alpha_max": float(alpha_max),
        "tau_alpha": float(tau_alpha),
    }
    if extra:
        out.update(dict(extra))
    return out


def _eval_2way_candidate_lovo(
    *,
    scope: str,
    datasets: Sequence[str],
    m_by_ds: Mapping[str, np.ndarray],
    n_by_ds: Mapping[str, np.ndarray],
    gt_by_ds: Mapping[str, np.ndarray],
    vids_by_ds: Mapping[str, Sequence[str]],
    usrs_by_ds: Mapping[str, Sequence[str]],
    tsfm_1s_by_ds: Mapping[str, float],
    geom: str,
    mode: str,  # "unconstrained" or "monotone_dp"
    candidate_id: str,
    eta_max: float = 0.0,
    tau_eta: float = 1.0,
    extra_per_ds: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Evaluate 2-way (`unconstrained` or `monotone_dp`) with exact per-origin LOVO predictions."""
    vsum_by_ds: dict[str, np.ndarray] = {}
    cnt_by_ds: dict[str, np.ndarray] = {}
    groups_by_ds: dict[str, tuple[list[str], list[np.ndarray], np.ndarray]] = {}
    for ds in datasets:
        tab = _eval_2way_table_by_video(m_by_ds[ds], n_by_ds[ds], gt_by_ds[ds], vids_by_ds[ds], geom=geom)
        vsum_by_ds[ds] = tab["vid_sum"]
        cnt_by_ds[ds] = tab["counts"]
        groups_by_ds[ds] = _group_video_indices(vids_by_ds[ds])

    tot_sum_by_ds = {ds: np.sum(vsum_by_ds[ds], axis=0) for ds in datasets}
    tot_n_by_ds = {ds: int(np.sum(cnt_by_ds[ds])) for ds in datasets}
    full_e_by_ds = {ds: tot_sum_by_ds[ds] / float(tot_n_by_ds[ds]) for ds in datasets}

    best_lam: float | None = None
    lovo_degenerate = False
    if mode == "monotone_dp":
        lovo_info = _lovo_2way_grid_and_dp(vsum_by_ds, cnt_by_ds, scope, weight_grid=H0_WEIGHT_GRID)
        best_lam = float(lovo_info["best_lambda_tv"])
        lovo_degenerate = bool(lovo_info["lovo_degenerate"])

    def _fit_w(e_mat: np.ndarray) -> np.ndarray:
        if mode == "unconstrained":
            _, w = select_h0_from_error_table(e_mat, weight_grid=H0_WEIGHT_GRID)
            return w
        assert best_lam is not None
        _, w = solve_monotone_dp(e_mat, H0_WEIGHT_GRID, lambda_tv=best_lam)
        return w

    n_ds = float(len(datasets))
    params_by_ds: dict[str, dict[str, Any]] = {}
    full_pred_by_ds: dict[str, np.ndarray] = {}
    lovo_pred_by_ds: dict[str, np.ndarray] = {}

    if scope == "pooled":
        e_macro = np.mean([full_e_by_ds[ds] for ds in datasets], axis=0)
        w_pool = _fit_w(e_macro)
    else:
        w_pool = None

    for ds in datasets:
        w_full = w_pool if scope == "pooled" else _fit_w(full_e_by_ds[ds])
        assert w_full is not None
        params_by_ds[ds] = _base_params(
            candidate_id=candidate_id,
            w_motion=w_full,
            geom=geom,
            smooth_reg="iso" if mode == "monotone_dp" else "none",
            lambda_tv=best_lam,
            eta_max=eta_max,
            tau_eta=tau_eta,
            extra=None if extra_per_ds is None else extra_per_ds.get(ds),
        )
        full_pred_by_ds[ds] = blend_2way(m_by_ds[ds], n_by_ds[ds], w_full, geom=geom)

        _, idx_arrays, v_cnt = groups_by_ds[ds]
        n_v = len(v_cnt)
        if n_v < 2:
            lovo_degenerate = True
            lovo_pred_by_ds[ds] = full_pred_by_ds[ds].copy()
            continue

        other_e_sum = np.zeros_like(full_e_by_ds[ds])
        if scope == "pooled":
            for ods in datasets:
                if ods != ds:
                    other_e_sum += full_e_by_ds[ods]

        oof = np.empty_like(m_by_ds[ds])
        for v_i, v_idx in enumerate(idx_arrays):
            rem_n = tot_n_by_ds[ds] - int(v_cnt[v_i])
            e_minus = (tot_sum_by_ds[ds] - vsum_by_ds[ds][v_i]) / float(rem_n)
            e_train = e_minus if scope == "per_dataset" else (e_minus + other_e_sum) / n_ds
            w_fold = _fit_w(e_train)
            oof[v_idx] = blend_2way(m_by_ds[ds][v_idx], n_by_ds[ds][v_idx], w_fold, geom=geom)
        lovo_pred_by_ds[ds] = oof

    cand = _assemble_candidate_record(
        candidate_id=candidate_id,
        datasets=datasets,
        params_by_ds=params_by_ds,
        full_pred_by_ds=full_pred_by_ds,
        lovo_pred_by_ds=lovo_pred_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_1s_by_ds,
        lovo_degenerate=lovo_degenerate,
    )
    return cand, {"vsum_by_ds": vsum_by_ds, "cnt_by_ds": cnt_by_ds}


def _eval_h1a_candidate_lovo(
    *,
    scope: str,
    datasets: Sequence[str],
    m_by_ds: Mapping[str, np.ndarray],
    n_by_ds: Mapping[str, np.ndarray],
    gt_by_ds: Mapping[str, np.ndarray],
    vids_by_ds: Mapping[str, Sequence[str]],
    usrs_by_ds: Mapping[str, Sequence[str]],
    tsfm_1s_by_ds: Mapping[str, float],
    dt_sec: float,
) -> dict[str, Any]:
    """Evaluate parametric Weibull horizon schedule (`H1a_neighbor`) with LOVO-CV."""
    horizon = next(iter(gt_by_ds.values())).shape[1]
    configs, w_curves = build_h1a_neighbor_grid(horizon=horizon, dt_sec=dt_sec)
    is_slerp = np.asarray([c["geom"] == "slerp" for c in configs], dtype=bool)
    ch_idx = np.where(~is_slerp)[0]
    sl_idx = np.where(is_slerp)[0]
    n_c = len(configs)

    vid_sum_all_ds: dict[str, np.ndarray] = {}
    err_1s_ds: dict[str, np.ndarray] = {}
    counts_ds: dict[str, np.ndarray] = {}
    groups_ds: dict[str, tuple[list[str], list[np.ndarray], np.ndarray]] = {}

    for ds in datasets:
        n_v = len(set(vids_by_ds[ds]))
        vsa = np.empty((n_v, n_c), dtype=np.float64)
        e1s = np.empty(n_c, dtype=np.float64)
        for geom, g_idx in (("chordal", ch_idx), ("slerp", sl_idx)):
            st = _precompute_2way_pair_stats(m_by_ds[ds], n_by_ds[ds], gt_by_ds[ds], geom=geom)
            tab = _eval_h1a_table_by_video(st, vids_by_ds[ds], w_curves[g_idx])
            vsa[:, g_idx] = tab["vid_sum_all"]
            e1s[g_idx] = tab["err_1s"]
            counts_ds[ds] = tab["counts"]
        vid_sum_all_ds[ds] = vsa
        err_1s_ds[ds] = e1s
        groups_ds[ds] = _group_video_indices(vids_by_ds[ds])

    tot_n_ds = {ds: int(np.sum(counts_ds[ds])) for ds in datasets}
    tot_sum_ds = {ds: np.sum(vid_sum_all_ds[ds], axis=0) for ds in datasets}
    full_mean_ds = {ds: tot_sum_ds[ds] / float(tot_n_ds[ds] * horizon) for ds in datasets}
    n_ds = float(len(datasets))

    def _pick_cfg(score_vec: np.ndarray, guard_mask: np.ndarray) -> int:
        pool_idx = np.where(guard_mask)[0] if np.any(guard_mask) else np.arange(n_c)
        best_val = float(np.min(score_vec[pool_idx]))
        tied = pool_idx[score_vec[pool_idx] <= best_val + 1e-12]
        return int(
            min(
                tied.tolist(),
                key=lambda i: (
                    0 if configs[i]["geom"] == "chordal" else 1,
                    -configs[i]["w_0"],
                    -configs[i]["w_inf"],
                    configs[i]["tau"],
                ),
            )
        )

    params_by_ds: dict[str, dict[str, Any]] = {}
    full_pred_by_ds: dict[str, np.ndarray] = {}
    lovo_pred_by_ds: dict[str, np.ndarray] = {}
    lovo_degenerate = False

    if scope == "pooled":
        score_pool = np.mean([full_mean_ds[ds] for ds in datasets], axis=0)
        guard_pool = np.ones(n_c, dtype=bool)
        for ds in datasets:
            guard_pool &= err_1s_ds[ds] <= float(tsfm_1s_by_ds[ds]) + B3_SHORT_HORIZON_GUARD_RAD
        c_pool = _pick_cfg(score_pool, guard_pool)
    else:
        c_pool = -1

    for ds in datasets:
        if scope == "pooled":
            c_best = c_pool
        else:
            g_mask = err_1s_ds[ds] <= float(tsfm_1s_by_ds[ds]) + B3_SHORT_HORIZON_GUARD_RAD
            c_best = _pick_cfg(full_mean_ds[ds], g_mask)
        cfg_b = configs[c_best]
        w_b = w_curves[c_best]
        params_by_ds[ds] = _base_params(
            candidate_id="H1a_neighbor",
            w_motion=w_b,
            geom=str(cfg_b["geom"]),
            smooth_reg="param",
            extra={
                "w_0": float(cfg_b["w_0"]),
                "w_inf": float(cfg_b["w_inf"]),
                "tau": float(cfg_b["tau"]),
                "p": float(cfg_b["p"]),
            },
        )
        full_pred_by_ds[ds] = blend_2way(m_by_ds[ds], n_by_ds[ds], w_b, geom=str(cfg_b["geom"]))

        _, idx_arrays, v_cnt = groups_ds[ds]
        n_v = len(v_cnt)
        if n_v < 2:
            lovo_degenerate = True
            lovo_pred_by_ds[ds] = full_pred_by_ds[ds].copy()
            continue

        other_sum = np.zeros(n_c, dtype=np.float64)
        other_guard = np.ones(n_c, dtype=bool)
        if scope == "pooled":
            for ods in datasets:
                if ods != ds:
                    other_sum += full_mean_ds[ods]
                    other_guard &= err_1s_ds[ods] <= float(tsfm_1s_by_ds[ods]) + B3_SHORT_HORIZON_GUARD_RAD

        oof = np.empty_like(m_by_ds[ds])
        for v_i, v_idx in enumerate(idx_arrays):
            rem_n = tot_n_ds[ds] - int(v_cnt[v_i])
            m_minus = (tot_sum_ds[ds] - vid_sum_all_ds[ds][v_i]) / float(rem_n * horizon)
            score_f = m_minus if scope == "per_dataset" else (m_minus + other_sum) / n_ds
            g_f = other_guard if scope == "pooled" else np.ones(n_c, dtype=bool)
            c_f = _pick_cfg(score_f, g_f)
            oof[v_idx] = blend_2way(
                m_by_ds[ds][v_idx], n_by_ds[ds][v_idx], w_curves[c_f], geom=str(configs[c_f]["geom"])
            )
        lovo_pred_by_ds[ds] = oof

    return _assemble_candidate_record(
        candidate_id="H1a_neighbor",
        datasets=datasets,
        params_by_ds=params_by_ds,
        full_pred_by_ds=full_pred_by_ds,
        lovo_pred_by_ds=lovo_pred_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_1s_by_ds,
        lovo_degenerate=lovo_degenerate,
    )


def _eval_h3_ugate_lovo(
    *,
    scope: str,
    datasets: Sequence[str],
    base_cand: Mapping[str, Any],
    m_by_ds: Mapping[str, np.ndarray],
    n_by_ds: Mapping[str, np.ndarray],
    sp_by_ds: Mapping[str, np.ndarray],
    gt_by_ds: Mapping[str, np.ndarray],
    vids_by_ds: Mapping[str, Sequence[str]],
    usrs_by_ds: Mapping[str, Sequence[str]],
    tsfm_1s_by_ds: Mapping[str, float],
) -> dict[str, Any]:
    """Evaluate per-origin spread & disagreement gating (`H3_ugate`) via strict LOVO-CV."""
    pairs = [(float(gu), float(gd)) for gu in B3_UGATE_GAMMA_U_GRID for gd in B3_UGATE_GAMMA_D_GRID]
    dis_by_ds = {ds: neighbor_disagreement_norm(m_by_ds[ds], n_by_ds[ds]) for ds in datasets}
    geom = str(base_cand["params_by_ds"][datasets[0]]["geom"])
    stats_by_ds = {
        ds: _precompute_2way_pair_stats(m_by_ds[ds], n_by_ds[ds], gt_by_ds[ds], geom=geom) for ds in datasets
    }
    groups_ds = {ds: _group_video_indices(vids_by_ds[ds]) for ds in datasets}

    # Precompute base fold weight curves matching base_cand's smoothness mode so fold gates are leak-free.
    base_id = str(base_cand["candidate_id"])
    base_mode = "monotone_dp" if base_id in ("H1b_neighbor", "H2_slerp_iso") else "unconstrained"
    base_lam = base_cand["params_by_ds"][datasets[0]].get("lambda_tv")
    vsum_base_ds = {}
    cnt_base_ds = {}
    for ds in datasets:
        tab = _eval_2way_table_by_video(m_by_ds[ds], n_by_ds[ds], gt_by_ds[ds], vids_by_ds[ds], geom=geom)
        vsum_base_ds[ds] = tab["vid_sum"]
        cnt_base_ds[ds] = tab["counts"]
    tot_sum_ds = {ds: np.sum(vsum_base_ds[ds], axis=0) for ds in datasets}
    tot_n_ds = {ds: int(np.sum(cnt_base_ds[ds])) for ds in datasets}
    full_e_ds = {ds: tot_sum_ds[ds] / float(tot_n_ds[ds]) for ds in datasets}
    n_ds = float(len(datasets))

    def _fit_w_from_e(e_mat: np.ndarray) -> np.ndarray:
        if base_mode == "monotone_dp":
            lam = 0.0 if base_lam is None else float(base_lam)
            _, w = solve_monotone_dp(e_mat, H0_WEIGHT_GRID, lambda_tv=lam)
            return w
        _, w = select_h0_from_error_table(e_mat, weight_grid=H0_WEIGHT_GRID)
        return w

    def _eval_pair_errs(
        ds: str, idx_mask: np.ndarray | None, w_base: np.ndarray, std: Mapping[str, Any], gu: float, gd: float
    ) -> np.ndarray:
        st_full = stats_by_ds[ds]
        if idx_mask is None:
            st = st_full
            sp = sp_by_ds[ds]
            dis = dis_by_ds[ds]
        else:
            st = {
                k: (v[idx_mask] if isinstance(v, np.ndarray) and v.ndim >= 1 else v) for k, v in st_full.items()
            }
            sp = sp_by_ds[ds][idx_mask]
            dis = dis_by_ds[ds][idx_mask]
        s_t, d_t = standardize_h4_covariates(sp, dis, std)
        w_ih = apply_h4_gate_weights(w_base, s_t, d_t, gamma_u=gu, gamma_c=gd)
        return _eval_2way_errs_from_stats(st, w_ih)

    # Full-val standardizer and pair evaluation.
    if scope == "pooled":
        std_full = fit_h4_standardizer_pooled(
            [sp_by_ds[ds] for ds in datasets], [dis_by_ds[ds] for ds in datasets]
        )
        std_full_by_ds = {ds: std_full for ds in datasets}
    else:
        std_full_by_ds = {ds: fit_h4_standardizer(sp_by_ds[ds], dis_by_ds[ds]) for ds in datasets}

    full_pair_scores: dict[str, list[float]] = {ds: [] for ds in datasets}
    full_pair_1s: dict[str, list[float]] = {ds: [] for ds in datasets}
    for ds in datasets:
        w_b = np.asarray(base_cand["params_by_ds"][ds]["w_motion"], dtype=np.float64)
        for gu, gd in pairs:
            errs = _eval_pair_errs(ds, None, w_b, std_full_by_ds[ds], gu, gd)
            full_pair_scores[ds].append(float(np.mean(errs)))
            full_pair_1s[ds].append(float(np.mean(errs[:, 4])))

    def _pick_pair(scores: Sequence[float], guard_ok: Sequence[bool]) -> int:
        idxs = [i for i, ok in enumerate(guard_ok) if ok] or list(range(len(pairs)))
        best_s = min(scores[i] for i in idxs)
        tied = [i for i in idxs if scores[i] <= best_s + 1e-12]
        return min(tied, key=lambda i: (abs(pairs[i][0]) + abs(pairs[i][1]), pairs[i][0], abs(pairs[i][1])))

    params_by_ds: dict[str, dict[str, Any]] = {}
    full_pred_by_ds: dict[str, np.ndarray] = {}
    lovo_pred_by_ds: dict[str, np.ndarray] = {}
    lovo_degenerate = False

    if scope == "pooled":
        pool_sc = [float(np.mean([full_pair_scores[ds][i] for ds in datasets])) for i in range(len(pairs))]
        pool_gd = [
            all(full_pair_1s[ds][i] <= float(tsfm_1s_by_ds[ds]) + B3_SHORT_HORIZON_GUARD_RAD for ds in datasets)
            for i in range(len(pairs))
        ]
        p_idx_pool = _pick_pair(pool_sc, pool_gd)
    else:
        p_idx_pool = -1

    for ds in datasets:
        if scope == "pooled":
            p_idx = p_idx_pool
        else:
            gd_ds = [
                full_pair_1s[ds][i] <= float(tsfm_1s_by_ds[ds]) + B3_SHORT_HORIZON_GUARD_RAD
                for i in range(len(pairs))
            ]
            p_idx = _pick_pair(full_pair_scores[ds], gd_ds)
        gu_b, gd_b = pairs[p_idx]
        w_b = np.asarray(base_cand["params_by_ds"][ds]["w_motion"], dtype=np.float64)
        params_by_ds[ds] = _base_params(
            candidate_id="H3_ugate",
            w_motion=w_b,
            geom=geom,
            smooth_reg=str(base_cand["params_by_ds"][ds].get("smooth_reg", "none")),
            lambda_tv=base_cand["params_by_ds"][ds].get("lambda_tv"),
            gamma_u=gu_b,
            gamma_d=gd_b,
            standardizer=std_full_by_ds[ds],
        )
        full_pred_by_ds[ds] = apply_neighbor_blend(
            m_by_ds[ds], n_by_ds[ds], params=params_by_ds[ds], pred_spread_rad=sp_by_ds[ds]
        )

        # Strict fold-by-fold LOVO evaluation (selecting (gu, gd) inside each fold).
        _, idx_arrays, v_cnt = groups_ds[ds]
        n_v = len(v_cnt)
        if n_v < 2:
            lovo_degenerate = True
            lovo_pred_by_ds[ds] = full_pred_by_ds[ds].copy()
            continue

        other_e_sum = np.zeros_like(full_e_ds[ds])
        if scope == "pooled":
            for ods in datasets:
                if ods != ds:
                    other_e_sum += full_e_ds[ods]

        n_origins = m_by_ds[ds].shape[0]
        oof = np.empty_like(m_by_ds[ds])
        for v_i, v_idx in enumerate(idx_arrays):
            train_mask = np.ones(n_origins, dtype=bool)
            train_mask[v_idx] = False
            rem_n = tot_n_ds[ds] - int(v_cnt[v_i])
            e_minus = (tot_sum_ds[ds] - vsum_base_ds[ds][v_i]) / float(rem_n)
            e_train = e_minus if scope == "per_dataset" else (e_minus + other_e_sum) / n_ds
            w_fold = _fit_w_from_e(e_train)

            if scope == "per_dataset":
                std_fold = fit_h4_standardizer(sp_by_ds[ds][train_mask], dis_by_ds[ds][train_mask])
            else:
                std_fold = fit_h4_standardizer_pooled(
                    [sp_by_ds[ds][train_mask] if ods == ds else sp_by_ds[ods] for ods in datasets],
                    [dis_by_ds[ds][train_mask] if ods == ds else dis_by_ds[ods] for ods in datasets],
                )

            f_scores = []
            f_guards = []
            for gu, gd in pairs:
                errs_tr = _eval_pair_errs(ds, train_mask, w_fold, std_fold, gu, gd)
                sc_ds = float(np.mean(errs_tr))
                ok_1s = float(np.mean(errs_tr[:, 4])) <= float(tsfm_1s_by_ds[ds]) + B3_SHORT_HORIZON_GUARD_RAD
                if scope == "pooled":
                    other_sc = [
                        float(np.mean(_eval_pair_errs(ods, None, w_fold, std_fold, gu, gd)))
                        for ods in datasets
                        if ods != ds
                    ]
                    sc_val = float(np.mean([sc_ds, *other_sc]))
                else:
                    sc_val = sc_ds
                f_scores.append(sc_val)
                f_guards.append(ok_1s)

            best_p_f = _pick_pair(f_scores, f_guards)
            gu_f, gd_f = pairs[best_p_f]
            p_fold = _base_params(
                candidate_id="H3_ugate",
                w_motion=w_fold,
                geom=geom,
                gamma_u=gu_f,
                gamma_d=gd_f,
                standardizer=std_fold,
            )
            oof[v_idx] = apply_neighbor_blend(
                m_by_ds[ds][v_idx], n_by_ds[ds][v_idx], params=p_fold, pred_spread_rad=sp_by_ds[ds][v_idx]
            )
        lovo_pred_by_ds[ds] = oof

    return _assemble_candidate_record(
        candidate_id="H3_ugate",
        datasets=datasets,
        params_by_ds=params_by_ds,
        full_pred_by_ds=full_pred_by_ds,
        lovo_pred_by_ds=lovo_pred_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_1s_by_ds,
        lovo_degenerate=lovo_degenerate,
    )


def _eval_h4a_damped_lovo(
    *,
    scope: str,
    datasets: Sequence[str],
    m_by_ds: Mapping[str, np.ndarray],
    n_by_ds: Mapping[str, np.ndarray],
    static_by_ds: Mapping[str, np.ndarray],
    gt_by_ds: Mapping[str, np.ndarray],
    vids_by_ds: Mapping[str, Sequence[str]],
    usrs_by_ds: Mapping[str, Sequence[str]],
    tsfm_1s_by_ds: Mapping[str, float],
    dt_sec: float,
) -> dict[str, Any]:
    """Evaluate 2-param static damping (`H4a_damped_static`) via LOVO-CV."""
    groups_ds = {ds: _group_video_indices(vids_by_ds[ds]) for ds in datasets}
    horizon = next(iter(gt_by_ds.values())).shape[1]

    m_eff_by_pair: dict[tuple[float, float], dict[str, np.ndarray]] = {}
    vsum_by_pair: dict[tuple[float, float], dict[str, np.ndarray]] = {}
    cnt_by_ds: dict[str, np.ndarray] = {}
    tot_n_ds: dict[str, int] = {}

    for em, te in H3_DAMPED_PAIRS:
        m_eff_by_pair[(em, te)] = {}
        vsum_by_pair[(em, te)] = {}
        for ds in datasets:
            m_d = damped_motion_anchor(m_by_ds[ds], static_by_ds[ds], eta_max=em, tau_eta=te, dt_sec=dt_sec)
            m_eff_by_pair[(em, te)][ds] = m_d
            tab = _eval_2way_table_by_video(m_d, n_by_ds[ds], gt_by_ds[ds], vids_by_ds[ds], geom="chordal")
            vsum_by_pair[(em, te)][ds] = tab["vid_sum"]
            cnt_by_ds[ds] = tab["counts"]
            tot_n_ds[ds] = int(np.sum(tab["counts"]))

    def _fit_from_e(e_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx, w = select_h0_from_error_table(e_mat, weight_grid=H0_WEIGHT_GRID)
        return e_mat[np.arange(horizon), idx], w

    n_ds = float(len(datasets))
    params_by_ds: dict[str, dict[str, Any]] = {}
    full_pred_by_ds: dict[str, np.ndarray] = {}
    lovo_pred_by_ds: dict[str, np.ndarray] = {}
    lovo_degenerate = False

    def _best_pair_full(ds_sub: Sequence[str]) -> tuple[tuple[float, float], dict[str, np.ndarray]]:
        best_p = H3_DAMPED_PAIRS[0]
        best_sc = float("inf")
        best_w: dict[str, np.ndarray] = {}
        for em, te in H3_DAMPED_PAIRS:
            e_map = {ds: np.sum(vsum_by_pair[(em, te)][ds], axis=0) / float(tot_n_ds[ds]) for ds in ds_sub}
            if scope == "pooled":
                e_m = np.mean([e_map[ds] for ds in ds_sub], axis=0)
                eh, w = _fit_from_e(e_m)
                w_map = {ds: w for ds in ds_sub}
                sc = float(np.mean(eh))
                ok_1s = all(
                    float(e_map[ds][4, select_h0_from_error_table(e_m)[0][4]]) <= float(tsfm_1s_by_ds[ds]) + B3_SHORT_HORIZON_GUARD_RAD
                    for ds in ds_sub
                )
            else:
                ds0 = ds_sub[0]
                eh, w = _fit_from_e(e_map[ds0])
                w_map = {ds0: w}
                sc = float(np.mean(eh))
                ok_1s = float(eh[4]) <= float(tsfm_1s_by_ds[ds0]) + B3_SHORT_HORIZON_GUARD_RAD
            if ok_1s and sc < best_sc - 1e-12:
                best_sc = sc
                best_p = (em, te)
                best_w = w_map
        if not best_w:
            em, te = H3_DAMPED_PAIRS[0]
            e_map = {ds: np.sum(vsum_by_pair[(em, te)][ds], axis=0) / float(tot_n_ds[ds]) for ds in ds_sub}
            best_w = {ds: _fit_from_e(e_map[ds])[1] for ds in ds_sub}
        return best_p, best_w

    pool_pair, pool_w = _best_pair_full(datasets) if scope == "pooled" else (H3_DAMPED_PAIRS[0], {})

    for ds in datasets:
        if scope == "pooled":
            (em_b, te_b), w_b = pool_pair, pool_w[ds]
        else:
            (em_b, te_b), w_map = _best_pair_full([ds])
            w_b = w_map[ds]

        params_by_ds[ds] = _base_params(
            candidate_id="H4a_damped_static",
            w_motion=w_b,
            geom="chordal",
            eta_max=em_b,
            tau_eta=te_b,
        )
        full_pred_by_ds[ds] = blend_2way(m_eff_by_pair[(em_b, te_b)][ds], n_by_ds[ds], w_b, geom="chordal")

        _, idx_arrays, v_cnt = groups_ds[ds]
        n_v = len(v_cnt)
        if n_v < 2:
            lovo_degenerate = True
            lovo_pred_by_ds[ds] = full_pred_by_ds[ds].copy()
            continue

        oof = np.empty_like(m_by_ds[ds])
        for v_i, v_idx in enumerate(idx_arrays):
            rem_n = tot_n_ds[ds] - int(v_cnt[v_i])
            best_f_sc = float("inf")
            best_f_pair = H3_DAMPED_PAIRS[0]
            best_f_w = None
            for em, te in H3_DAMPED_PAIRS:
                vsum = vsum_by_pair[(em, te)]
                e_minus = (np.sum(vsum[ds], axis=0) - vsum[ds][v_i]) / float(rem_n)
                if scope == "pooled":
                    other_e = sum(np.sum(vsum[ods], axis=0) / float(tot_n_ds[ods]) for ods in datasets if ods != ds)
                    e_train = (e_minus + other_e) / n_ds
                else:
                    e_train = e_minus
                eh, w_f = _fit_from_e(e_train)
                sc = float(np.mean(eh))
                if sc < best_f_sc - 1e-12:
                    best_f_sc = sc
                    best_f_pair = (em, te)
                    best_f_w = w_f
            assert best_f_w is not None
            oof[v_idx] = blend_2way(
                m_eff_by_pair[best_f_pair][ds][v_idx], n_by_ds[ds][v_idx], best_f_w, geom="chordal"
            )
        lovo_pred_by_ds[ds] = oof

    return _assemble_candidate_record(
        candidate_id="H4a_damped_static",
        datasets=datasets,
        params_by_ds=params_by_ds,
        full_pred_by_ds=full_pred_by_ds,
        lovo_pred_by_ds=lovo_pred_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_1s_by_ds,
        lovo_degenerate=lovo_degenerate,
    )


def _eval_3way_simplex_lovo(
    *,
    candidate_id: str,
    third_anchor: str,  # "static" or "sal_peak1"
    scope: str,
    datasets: Sequence[str],
    m_by_ds: Mapping[str, np.ndarray],
    n_by_ds: Mapping[str, np.ndarray],
    third_by_ds: Mapping[str, np.ndarray],
    gt_by_ds: Mapping[str, np.ndarray],
    vids_by_ds: Mapping[str, Sequence[str]],
    usrs_by_ds: Mapping[str, Sequence[str]],
    tsfm_1s_by_ds: Mapping[str, float],
) -> dict[str, Any]:
    """Evaluate 3-anchor simplex `(m, n, third)` (`H4b_tri_static` or `H5b_tri_sal`) via LOVO-CV."""
    vsum_ds: dict[str, np.ndarray] = {}
    cnt_ds: dict[str, np.ndarray] = {}
    groups_ds: dict[str, tuple[list[str], list[np.ndarray], np.ndarray]] = {}
    for ds in datasets:
        # Note: simplex order in _eval_3way_simplex_table_by_video is (m, p0/third, s/nbr).
        tab = _eval_3way_simplex_table_by_video(m_by_ds[ds], third_by_ds[ds], n_by_ds[ds], gt_by_ds[ds], vids_by_ds[ds])
        vsum_ds[ds] = tab["vid_sum"]
        cnt_ds[ds] = tab["counts"]
        groups_ds[ds] = _group_video_indices(vids_by_ds[ds])

    tot_sum_ds = {ds: np.sum(vsum_ds[ds], axis=0) for ds in datasets}
    tot_n_ds = {ds: int(np.sum(cnt_ds[ds])) for ds in datasets}
    full_e_ds = {ds: tot_sum_ds[ds] / float(tot_n_ds[ds]) for ds in datasets}
    n_ds = float(len(datasets))

    def _fit_simplex(e_mat: np.ndarray) -> np.ndarray:
        _, w_tri = select_h3_from_error_table(e_mat, simplex_weights=H3_SIMPLEX_WEIGHTS)
        return w_tri  # (H, 3): cols are (w_mot, w_third, w_nbr)

    def _pred_tri(ds: str, idx: np.ndarray | None, w_tri: np.ndarray) -> np.ndarray:
        m_a = m_by_ds[ds] if idx is None else m_by_ds[ds][idx]
        n_a = n_by_ds[ds] if idx is None else n_by_ds[ds][idx]
        t_raw = third_by_ds[ds]
        t_a = t_raw if idx is None else t_raw[idx]
        return blend_chordal_3way(m_a, t_a, n_a, w_tri[:, 0], w_tri[:, 1], w_tri[:, 2])

    params_by_ds: dict[str, dict[str, Any]] = {}
    full_pred_by_ds: dict[str, np.ndarray] = {}
    lovo_pred_by_ds: dict[str, np.ndarray] = {}
    lovo_degenerate = False

    w_pool = _fit_simplex(np.mean([full_e_ds[ds] for ds in datasets], axis=0)) if scope == "pooled" else None

    for ds in datasets:
        w_tri = w_pool if scope == "pooled" else _fit_simplex(full_e_ds[ds])
        assert w_tri is not None
        params_by_ds[ds] = {
            "candidate_id": candidate_id,
            "geom": "chordal",
            "smooth_reg": "none",
            "lambda_tv": None,
            "w_motion": [float(x) for x in w_tri[:, 0]],
            "w_third": [float(x) for x in w_tri[:, 1]],
            "w_neighbor": [float(x) for x in w_tri[:, 2]],
            "third_anchor": third_anchor,
            "eta_max": 0.0,
            "tau_eta": 1.0,
            "gamma_u": 0.0,
            "gamma_d": 0.0,
            "standardizer": None,
            "alpha_max": 0.0,
            "tau_alpha": 1.5,
        }
        full_pred_by_ds[ds] = _pred_tri(ds, None, w_tri)

        _, idx_arrays, v_cnt = groups_ds[ds]
        n_v = len(v_cnt)
        if n_v < 2:
            lovo_degenerate = True
            lovo_pred_by_ds[ds] = full_pred_by_ds[ds].copy()
            continue

        other_e_sum = np.zeros_like(full_e_ds[ds])
        if scope == "pooled":
            for ods in datasets:
                if ods != ds:
                    other_e_sum += full_e_ds[ods]

        oof = np.empty_like(m_by_ds[ds])
        for v_i, v_idx in enumerate(idx_arrays):
            rem_n = tot_n_ds[ds] - int(v_cnt[v_i])
            e_minus = (tot_sum_ds[ds] - vsum_ds[ds][v_i]) / float(rem_n)
            e_train = e_minus if scope == "per_dataset" else (e_minus + other_e_sum) / n_ds
            w_f = _fit_simplex(e_train)
            oof[v_idx] = _pred_tri(ds, v_idx, w_f)
        lovo_pred_by_ds[ds] = oof

    return _assemble_candidate_record(
        candidate_id=candidate_id,
        datasets=datasets,
        params_by_ds=params_by_ds,
        full_pred_by_ds=full_pred_by_ds,
        lovo_pred_by_ds=lovo_pred_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_1s_by_ds,
        lovo_degenerate=lovo_degenerate,
    )


def _eval_h5a_sal_shrink_lovo(
    *,
    scope: str,
    datasets: Sequence[str],
    base_cand: Mapping[str, Any],
    m_by_ds: Mapping[str, np.ndarray],
    n_by_ds: Mapping[str, np.ndarray],
    sp_by_ds: Mapping[str, np.ndarray],
    static_by_ds: Mapping[str, np.ndarray],
    sal_by_ds: Mapping[str, np.ndarray],
    gt_by_ds: Mapping[str, np.ndarray],
    vids_by_ds: Mapping[str, Sequence[str]],
    usrs_by_ds: Mapping[str, Sequence[str]],
    tsfm_1s_by_ds: Mapping[str, float],
    dt_sec: float,
) -> dict[str, Any]:
    """Evaluate 2-param late-horizon saliency shrinkage (`H5a_sal_shrink`) via LOVO-CV."""
    horizon = next(iter(gt_by_ds.values())).shape[1]
    groups_ds = {ds: _group_video_indices(vids_by_ds[ds]) for ds in datasets}

    base_full_ds = {ds: base_cand["_full_pred_by_ds"][ds] for ds in datasets}
    base_lovo_ds = {ds: base_cand["_lovo_pred_by_ds"][ds] for ds in datasets}

    # Precompute per-pair stats for full-base and lovo-oof-base against sal_by_ds.
    full_vid_sum: dict[str, np.ndarray] = {}
    lovo_vid_sum: dict[str, np.ndarray] = {}
    cnt_ds: dict[str, np.ndarray] = {}
    for ds in datasets:
        _, idx_arrays, counts = groups_ds[ds]
        cnt_ds[ds] = counts
        st_f = _precompute_2way_pair_stats(base_full_ds[ds], sal_by_ds[ds], gt_by_ds[ds], geom="chordal")
        st_l = _precompute_2way_pair_stats(base_lovo_ds[ds], sal_by_ds[ds], gt_by_ds[ds], geom="chordal")
        vf = np.empty((len(counts), len(B3_SAL_ALPHA_PAIRS), horizon), dtype=np.float64)
        vl = np.empty_like(vf)
        for p_i, (am, ta) in enumerate(B3_SAL_ALPHA_PAIRS):
            ah = damped_horizon_schedule(am, ta, horizon=horizon, dt_sec=dt_sec)[None, :]
            ef = _eval_2way_errs_from_stats(st_f, 1.0 - ah)
            el = _eval_2way_errs_from_stats(st_l, 1.0 - ah)
            for v_i, v_idx in enumerate(idx_arrays):
                vf[v_i, p_i, :] = np.sum(ef[v_idx], axis=0)
                vl[v_i, p_i, :] = np.sum(el[v_idx], axis=0)
        full_vid_sum[ds] = vf
        lovo_vid_sum[ds] = vl

    tot_n_ds = {ds: int(np.sum(cnt_ds[ds])) for ds in datasets}
    n_ds = float(len(datasets))

    def _pick_alpha(mean_p: np.ndarray, err1s_p: np.ndarray, tsfm_1s: float) -> int:
        ok = np.where(err1s_p <= float(tsfm_1s) + B3_SHORT_HORIZON_GUARD_RAD)[0]
        cand_i = ok if len(ok) > 0 else np.arange(len(B3_SAL_ALPHA_PAIRS))
        min_m = float(np.min(mean_p[cand_i]))
        tied = cand_i[mean_p[cand_i] <= min_m + 1e-12]
        return int(min(tied.tolist(), key=lambda i: (B3_SAL_ALPHA_PAIRS[i][0], B3_SAL_ALPHA_PAIRS[i][1])))

    params_by_ds: dict[str, dict[str, Any]] = {}
    full_pred_by_ds: dict[str, np.ndarray] = {}
    lovo_pred_by_ds: dict[str, np.ndarray] = {}
    lovo_degenerate = bool(base_cand["lovo_degenerate"])

    if scope == "pooled":
        mean_pool = np.mean(
            [np.sum(full_vid_sum[ds], axis=(0, 2)) / float(tot_n_ds[ds] * horizon) for ds in datasets], axis=0
        )
        ok_pool = np.ones(len(B3_SAL_ALPHA_PAIRS), dtype=bool)
        for ds in datasets:
            e1s = np.sum(full_vid_sum[ds][:, :, 4], axis=0) / float(tot_n_ds[ds])
            ok_pool &= e1s <= float(tsfm_1s_by_ds[ds]) + B3_SHORT_HORIZON_GUARD_RAD
        pool_idx = np.where(ok_pool)[0] if np.any(ok_pool) else np.arange(len(B3_SAL_ALPHA_PAIRS))
        min_mp = float(np.min(mean_pool[pool_idx]))
        tied_p = pool_idx[mean_pool[pool_idx] <= min_mp + 1e-12]
        p_idx_pool = int(min(tied_p.tolist(), key=lambda i: (B3_SAL_ALPHA_PAIRS[i][0], B3_SAL_ALPHA_PAIRS[i][1])))
    else:
        p_idx_pool = -1

    for ds in datasets:
        if scope == "pooled":
            p_i = p_idx_pool
        else:
            m_ds = np.sum(full_vid_sum[ds], axis=(0, 2)) / float(tot_n_ds[ds] * horizon)
            e1s = np.sum(full_vid_sum[ds][:, :, 4], axis=0) / float(tot_n_ds[ds])
            p_i = _pick_alpha(m_ds, e1s, tsfm_1s_by_ds[ds])
        am_b, ta_b = B3_SAL_ALPHA_PAIRS[p_i]
        p_ds = dict(base_cand["params_by_ds"][ds])
        p_ds["candidate_id"] = "H5a_sal_shrink"
        p_ds["alpha_max"] = float(am_b)
        p_ds["tau_alpha"] = float(ta_b)
        params_by_ds[ds] = p_ds
        full_pred_by_ds[ds] = apply_neighbor_blend(
            m_by_ds[ds],
            n_by_ds[ds],
            params=p_ds,
            pred_spread_rad=sp_by_ds[ds],
            static_xyz=static_by_ds[ds],
            sal_peak1_xyz=sal_by_ds[ds],
            dt_sec=dt_sec,
        )

        _, idx_arrays, v_cnt = groups_ds[ds]
        n_v = len(v_cnt)
        if n_v < 2:
            lovo_degenerate = True
            lovo_pred_by_ds[ds] = full_pred_by_ds[ds].copy()
            continue

        other_m = np.zeros(len(B3_SAL_ALPHA_PAIRS), dtype=np.float64)
        if scope == "pooled":
            for ods in datasets:
                if ods != ds:
                    other_m += np.sum(lovo_vid_sum[ods], axis=(0, 2)) / float(tot_n_ds[ods] * horizon)

        oof = np.empty_like(m_by_ds[ds])
        tot_lovo_ds = np.sum(lovo_vid_sum[ds], axis=0)
        for v_i, v_idx in enumerate(idx_arrays):
            rem_n = tot_n_ds[ds] - int(v_cnt[v_i])
            m_minus = np.sum(tot_lovo_ds - lovo_vid_sum[ds][v_i], axis=1) / float(rem_n * horizon)
            e1s_minus = (tot_lovo_ds[:, 4] - lovo_vid_sum[ds][v_i, :, 4]) / float(rem_n)
            m_tr = m_minus if scope == "per_dataset" else (m_minus + other_m) / n_ds
            pf_i = _pick_alpha(m_tr, e1s_minus, tsfm_1s_by_ds[ds])
            am_f, ta_f = B3_SAL_ALPHA_PAIRS[pf_i]
            ah_f = damped_horizon_schedule(am_f, ta_f, horizon=horizon, dt_sec=dt_sec)[None, :]
            oof[v_idx] = blend_chordal_2way(base_lovo_ds[ds][v_idx], sal_by_ds[ds][v_idx], 1.0 - ah_f)
        lovo_pred_by_ds[ds] = oof

    return _assemble_candidate_record(
        candidate_id="H5a_sal_shrink",
        datasets=datasets,
        params_by_ds=params_by_ds,
        full_pred_by_ds=full_pred_by_ds,
        lovo_pred_by_ds=lovo_pred_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_1s_by_ds,
        lovo_degenerate=lovo_degenerate,
    )


# ---------------------------------------------------------------------------
# Candidate Retention, Scope Selection, and Pre-Registered Batch 3 Val Gate
# ---------------------------------------------------------------------------


def _check_b3_retention(
    cand: Mapping[str, Any],
    *,
    h0_cand: Mapping[str, Any],
    parent_cands: Sequence[Mapping[str, Any]],
    datasets: Sequence[str],
    is_smooth_only: bool,
    min_gain_vs_h0: float,
    min_gain_vs_parent: float,
) -> tuple[bool, str]:
    """Enforce 1s guard + LOVO-CV improvement + full-val non-regression vs `H0_neighbor`."""
    if cand["guard_violated"] or cand["lovo_guard_violated"]:
        return False, "discarded_1s_safety_guard"

    lovo_gain_h0 = float(h0_cand["lovo_macro"]) - float(cand["lovo_macro"])
    if is_smooth_only:
        if lovo_gain_h0 <= 1e-12:
            return False, f"discarded_lovo_not_better ({cand['lovo_macro']:.6f} >= {h0_cand['lovo_macro']:.6f})"
        for ds in datasets:
            reg = float(cand["per_dataset"][ds]["ortho_mean_all"]) - float(h0_cand["per_dataset"][ds]["ortho_mean_all"])
            if reg > B3_MAX_SMOOTH_REGRESSION_RAD + 1e-12:
                return False, f"discarded_smooth_full_val_reg_{ds} ({reg:+.4f})"
        return True, "retained_smooth_lovo"

    # Expressive improvements must beat H0_neighbor on LOVO-CV macro and on main dataset xu_pami18 (if active).
    if lovo_gain_h0 < min_gain_vs_h0 - 1e-12:
        return False, f"discarded_vs_H0_lovo_gain ({lovo_gain_h0:+.5f} < +{min_gain_vs_h0:.5f})"
    if B3_MAIN_DATASET in datasets:
        xu_lovo_gain = float(h0_cand["lovo_by_ds"][B3_MAIN_DATASET]) - float(cand["lovo_by_ds"][B3_MAIN_DATASET])
        if xu_lovo_gain <= 1e-12:
            return False, f"discarded_vs_H0_xu_lovo_not_better ({xu_lovo_gain:+.5f})"
        xu_full_reg = float(cand["per_dataset"][B3_MAIN_DATASET]["ortho_mean_all"]) - float(
            h0_cand["per_dataset"][B3_MAIN_DATASET]["ortho_mean_all"]
        )
        if xu_full_reg > 0.0:
            return False, f"discarded_vs_H0_xu_full_reg ({xu_full_reg:+.5f})"

    for ds in datasets:
        reg_full = float(cand["per_dataset"][ds]["ortho_mean_all"]) - float(h0_cand["per_dataset"][ds]["ortho_mean_all"])
        if reg_full > B3_MAX_REGRESSION_VS_H0_RAD + 1e-12:
            return False, f"discarded_vs_H0_full_reg_{ds} ({reg_full:+.5f})"
        reg_lovo = float(cand["lovo_by_ds"][ds]) - float(h0_cand["lovo_by_ds"][ds])
        max_lovo_reg = 0.0 if ds == B3_MAIN_DATASET else B3_MAX_AUX_LOVO_REG_RAD
        if reg_lovo > max_lovo_reg + 1e-12:
            return False, f"discarded_vs_H0_lovo_reg_{ds} ({reg_lovo:+.5f})"

    for par in parent_cands:
        pid = str(par["candidate_id"])
        inc_lovo = float(par["lovo_macro"]) - float(cand["lovo_macro"])
        if inc_lovo < min_gain_vs_parent - 1e-12:
            return False, f"discarded_inc_vs_{pid}_lovo ({inc_lovo:+.5f} < +{min_gain_vs_parent:.5f})"
        for ds in datasets:
            reg_p = float(cand["per_dataset"][ds]["ortho_mean_all"]) - float(par["per_dataset"][ds]["ortho_mean_all"])
            if reg_p > B3_MAX_REGRESSION_VS_H0_RAD + 1e-12:
                return False, f"discarded_inc_vs_{pid}_reg_{ds} ({reg_p:+.5f})"

    return True, "retained"


def _summarize_ledger_entry(cand: Mapping[str, Any], retained: bool, reason: str, datasets: Sequence[str]) -> dict[str, Any]:
    return {
        "candidate_id": cand["candidate_id"],
        "method_name": cand["method_name"],
        "macro_mean_all": float(cand["macro_mean_all"]),
        "macro_5s": float(cand["macro_5s"]),
        "lovo_macro": float(cand["lovo_macro"]),
        "lovo_macro_5s": float(cand["lovo_macro_5s"]),
        "guard_violated": bool(cand["guard_violated"]),
        "lovo_guard_violated": bool(cand["lovo_guard_violated"]),
        "retained": bool(retained),
        "decision_reason": reason,
        "per_dataset": {ds: dict(cand["per_dataset"][ds]) for ds in datasets},
        "lovo_per_dataset": {ds: dict(cand["lovo_per_dataset"][ds]) for ds in datasets},
    }


def calibrate_neighbor_blend_scope(
    *,
    scope: str,
    dataset_inputs: Mapping[str, Mapping[str, Any]],
    tsfm_val_1s_by_ds: Mapping[str, float],
    cub360_val_by_ds: Mapping[str, float] | None = None,
    pos_transformer_val_by_ds: Mapping[str, float] | None = None,
    force_candidate_id: str | None = None,
    include_saliency_candidate: bool = True,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> dict[str, Any]:
    """Calibrate `H0_neighbor` and candidate ladder on `val` under LOVO-CV."""
    if scope not in ("pooled", "per_dataset"):
        raise ValueError(f"Unknown scope {scope!r}; expected 'pooled' or 'per_dataset'")
    datasets = sorted(dataset_inputs)
    if not datasets:
        raise ValueError("dataset_inputs cannot be empty")

    m_by_ds = {ds: dataset_inputs[ds]["pred_xyz"] for ds in datasets}
    n_by_ds = {ds: dataset_inputs[ds]["neighbor_xyz"] for ds in datasets}
    sp_by_ds = {ds: dataset_inputs[ds]["pred_spread_rad"] for ds in datasets}
    st_by_ds = {ds: dataset_inputs[ds]["static_xyz"] for ds in datasets}
    gt_by_ds = {ds: dataset_inputs[ds]["gt_xyz"] for ds in datasets}
    vids_by_ds = {ds: dataset_inputs[ds]["video_ids"] for ds in datasets}
    usrs_by_ds = {ds: dataset_inputs[ds]["user_ids"] for ds in datasets}

    # 1. Mandatory floor: H0_neighbor (chordal per-horizon 2-way mix).
    h0_cand, _ = _eval_2way_candidate_lovo(
        scope=scope,
        datasets=datasets,
        m_by_ds=m_by_ds,
        n_by_ds=n_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_val_1s_by_ds,
        geom="chordal",
        mode="unconstrained",
        candidate_id="H0_neighbor",
    )

    if force_candidate_id == "H0_neighbor":
        return {
            "scope": scope,
            "winner": h0_cand,
            "h0": h0_cand,
            "candidates": [_summarize_ledger_entry(h0_cand, True, "forced_h0", datasets)],
            "lovo_degenerate": h0_cand["lovo_degenerate"],
        }

    # Evaluate smoothness & geometry candidates on (m, n).
    h1a_cand = _eval_h1a_candidate_lovo(
        scope=scope,
        datasets=datasets,
        m_by_ds=m_by_ds,
        n_by_ds=n_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_val_1s_by_ds,
        dt_sec=dt_sec,
    )
    h1b_cand, _ = _eval_2way_candidate_lovo(
        scope=scope,
        datasets=datasets,
        m_by_ds=m_by_ds,
        n_by_ds=n_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_val_1s_by_ds,
        geom="chordal",
        mode="monotone_dp",
        candidate_id="H1b_neighbor",
    )
    h2_slerp, _ = _eval_2way_candidate_lovo(
        scope=scope,
        datasets=datasets,
        m_by_ds=m_by_ds,
        n_by_ds=n_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_val_1s_by_ds,
        geom="slerp",
        mode="unconstrained",
        candidate_id="H2_slerp",
    )
    h2_slerp_iso, _ = _eval_2way_candidate_lovo(
        scope=scope,
        datasets=datasets,
        m_by_ds=m_by_ds,
        n_by_ds=n_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_val_1s_by_ds,
        geom="slerp",
        mode="monotone_dp",
        candidate_id="H2_slerp_iso",
    )

    if force_candidate_id is not None:
        forced_map = {
            "H1a_neighbor": h1a_cand,
            "H1b_neighbor": h1b_cand,
            "H2_slerp": h2_slerp,
            "H2_slerp_iso": h2_slerp_iso,
        }
        if force_candidate_id in forced_map:
            fc = forced_map[force_candidate_id]
        elif force_candidate_id == "H4a_damped_static":
            fc = _eval_h4a_damped_lovo(
                scope=scope,
                datasets=datasets,
                m_by_ds=m_by_ds,
                n_by_ds=n_by_ds,
                static_by_ds=st_by_ds,
                gt_by_ds=gt_by_ds,
                vids_by_ds=vids_by_ds,
                usrs_by_ds=usrs_by_ds,
                tsfm_1s_by_ds=tsfm_val_1s_by_ds,
                dt_sec=dt_sec,
            )
        elif force_candidate_id == "H4b_tri_static":
            fc = _eval_3way_simplex_lovo(
                candidate_id="H4b_tri_static",
                third_anchor="static",
                scope=scope,
                datasets=datasets,
                m_by_ds=m_by_ds,
                n_by_ds=n_by_ds,
                third_by_ds=st_by_ds,
                gt_by_ds=gt_by_ds,
                vids_by_ds=vids_by_ds,
                usrs_by_ds=usrs_by_ds,
                tsfm_1s_by_ds=tsfm_val_1s_by_ds,
            )
        elif force_candidate_id == "H3_ugate":
            fc = _eval_h3_ugate_lovo(
                scope=scope,
                datasets=datasets,
                base_cand=h0_cand,
                m_by_ds=m_by_ds,
                n_by_ds=n_by_ds,
                sp_by_ds=sp_by_ds,
                gt_by_ds=gt_by_ds,
                vids_by_ds=vids_by_ds,
                usrs_by_ds=usrs_by_ds,
                tsfm_1s_by_ds=tsfm_val_1s_by_ds,
            )
        elif force_candidate_id in ("H5a_sal_shrink", "H5b_tri_sal"):
            has_sal = all(dataset_inputs[ds].get("sal_peak1_xyz") is not None for ds in datasets)
            if not has_sal:
                fc = h0_cand
            elif force_candidate_id == "H5a_sal_shrink":
                sal_by_ds = {ds: dataset_inputs[ds]["sal_peak1_xyz"] for ds in datasets}
                fc = _eval_h5a_sal_shrink_lovo(
                    scope=scope,
                    datasets=datasets,
                    base_cand=h0_cand,
                    m_by_ds=m_by_ds,
                    n_by_ds=n_by_ds,
                    sp_by_ds=sp_by_ds,
                    static_by_ds=st_by_ds,
                    sal_by_ds=sal_by_ds,
                    gt_by_ds=gt_by_ds,
                    vids_by_ds=vids_by_ds,
                    usrs_by_ds=usrs_by_ds,
                    tsfm_1s_by_ds=tsfm_val_1s_by_ds,
                    dt_sec=dt_sec,
                )
            else:
                sal_by_ds = {ds: dataset_inputs[ds]["sal_peak1_xyz"] for ds in datasets}
                fc = _eval_3way_simplex_lovo(
                    candidate_id="H5b_tri_sal",
                    third_anchor="sal_peak1",
                    scope=scope,
                    datasets=datasets,
                    m_by_ds=m_by_ds,
                    n_by_ds=n_by_ds,
                    third_by_ds=sal_by_ds,
                    gt_by_ds=gt_by_ds,
                    vids_by_ds=vids_by_ds,
                    usrs_by_ds=usrs_by_ds,
                    tsfm_1s_by_ds=tsfm_val_1s_by_ds,
                )
        else:
            raise ValueError(f"Unknown candidate_id {force_candidate_id!r}")
        return {
            "scope": scope,
            "winner": fc,
            "h0": h0_cand,
            "candidates": [_summarize_ledger_entry(fc, True, "forced", datasets)],
            "lovo_degenerate": h0_cand["lovo_degenerate"],
        }

    ledger: list[dict[str, Any]] = [_summarize_ledger_entry(h0_cand, True, "mandatory_floor", datasets)]
    surviving: list[dict[str, Any]] = [h0_cand]

    # Smoothness candidates vs H0_neighbor.
    ok_1a, r_1a = _check_b3_retention(
        h1a_cand, h0_cand=h0_cand, parent_cands=(), datasets=datasets,
        is_smooth_only=True, min_gain_vs_h0=0.0, min_gain_vs_parent=0.0,
    )
    ok_1b, r_1b = _check_b3_retention(
        h1b_cand, h0_cand=h0_cand, parent_cands=(), datasets=datasets,
        is_smooth_only=True, min_gain_vs_h0=0.0, min_gain_vs_parent=0.0,
    )
    if ok_1a and ok_1b and (float(h1a_cand["lovo_macro"]) - float(h1b_cand["lovo_macro"])) <= B3_SMOOTH_PREFER_PARAM_BAND_RAD:
        ledger.append(_summarize_ledger_entry(h1a_cand, True, "retained_prefer_param_3dof", datasets))
        ledger.append(_summarize_ledger_entry(h1b_cand, False, "superseded_by_H1a_param_band", datasets))
        surviving.append(h1a_cand)
    else:
        ledger.append(_summarize_ledger_entry(h1a_cand, ok_1a, r_1a, datasets))
        ledger.append(_summarize_ledger_entry(h1b_cand, ok_1b, r_1b, datasets))
        if ok_1a:
            surviving.append(h1a_cand)
        if ok_1b:
            surviving.append(h1b_cand)

    # Geodesic SLERP candidates.
    ok_s2, r_s2 = _check_b3_retention(
        h2_slerp, h0_cand=h0_cand, parent_cands=(), datasets=datasets,
        is_smooth_only=False, min_gain_vs_h0=B3_DELTA_KEEP_EXPR_RAD, min_gain_vs_parent=0.0,
    )
    ledger.append(_summarize_ledger_entry(h2_slerp, ok_s2, r_s2, datasets))
    if ok_s2:
        surviving.append(h2_slerp)

    ok_s2i, r_s2i = _check_b3_retention(
        h2_slerp_iso, h0_cand=h0_cand, parent_cands=[h2_slerp] if ok_s2 else (), datasets=datasets,
        is_smooth_only=not ok_s2, min_gain_vs_h0=B3_DELTA_KEEP_EXPR_RAD, min_gain_vs_parent=0.0,
    )
    ledger.append(_summarize_ledger_entry(h2_slerp_iso, ok_s2i, r_s2i, datasets))
    if ok_s2i:
        surviving.append(h2_slerp_iso)

    # Best 2-way base for downstream gating / saliency shrinkage.
    best_2way = min(surviving, key=lambda c: (float(c["lovo_macro"]), candidate_complexity_rank_b3(str(c["candidate_id"]))))

    # H4a: damped static anchor.
    h4a_cand = _eval_h4a_damped_lovo(
        scope=scope, datasets=datasets, m_by_ds=m_by_ds, n_by_ds=n_by_ds, static_by_ds=st_by_ds,
        gt_by_ds=gt_by_ds, vids_by_ds=vids_by_ds, usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_val_1s_by_ds, dt_sec=dt_sec,
    )
    ok_4a, r_4a = _check_b3_retention(
        h4a_cand, h0_cand=h0_cand, parent_cands=[best_2way] if best_2way is not h0_cand else (),
        datasets=datasets, is_smooth_only=False, min_gain_vs_h0=B3_DELTA_KEEP_EXPR_RAD,
        min_gain_vs_parent=B3_DELTA_KEEP_EXPR_RAD,
    )
    ledger.append(_summarize_ledger_entry(h4a_cand, ok_4a, r_4a, datasets))
    if ok_4a:
        surviving.append(h4a_cand)

    # H4b: full 3-anchor static simplex.
    h4b_cand = _eval_3way_simplex_lovo(
        candidate_id="H4b_tri_static", third_anchor="static", scope=scope, datasets=datasets,
        m_by_ds=m_by_ds, n_by_ds=n_by_ds, third_by_ds=st_by_ds, gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds, usrs_by_ds=usrs_by_ds, tsfm_1s_by_ds=tsfm_val_1s_by_ds,
    )
    ok_4b, r_4b = _check_b3_retention(
        h4b_cand, h0_cand=h0_cand, parent_cands=[h4a_cand] if ok_4a else ([best_2way] if best_2way is not h0_cand else ()),
        datasets=datasets, is_smooth_only=False, min_gain_vs_h0=B3_DELTA_KEEP_COMPLEX_RAD,
        min_gain_vs_parent=B3_DELTA_KEEP_EXPR_RAD,
    )
    ledger.append(_summarize_ledger_entry(h4b_cand, ok_4b, r_4b, datasets))
    if ok_4b:
        surviving.append(h4b_cand)

    # H3: per-origin spread + disagreement gating on best_2way.
    h3_cand = _eval_h3_ugate_lovo(
        scope=scope, datasets=datasets, base_cand=best_2way, m_by_ds=m_by_ds, n_by_ds=n_by_ds,
        sp_by_ds=sp_by_ds, gt_by_ds=gt_by_ds, vids_by_ds=vids_by_ds, usrs_by_ds=usrs_by_ds,
        tsfm_1s_by_ds=tsfm_val_1s_by_ds,
    )
    ok_3, r_3 = _check_b3_retention(
        h3_cand, h0_cand=h0_cand, parent_cands=[best_2way] if best_2way is not h0_cand else (),
        datasets=datasets, is_smooth_only=False, min_gain_vs_h0=B3_DELTA_KEEP_EXPR_RAD,
        min_gain_vs_parent=B3_DELTA_KEEP_EXPR_RAD,
    )
    ledger.append(_summarize_ledger_entry(h3_cand, ok_3, r_3, datasets))
    if ok_3:
        surviving.append(h3_cand)

    # Optional H5: saliency 3rd component ONLY if sal_peak1 stored preds are available AND beat 2-way on val LOVO-CV.
    has_sal = include_saliency_candidate and all(dataset_inputs[ds].get("sal_peak1_xyz") is not None for ds in datasets)
    if has_sal:
        sal_by_ds = {ds: dataset_inputs[ds]["sal_peak1_xyz"] for ds in datasets}
        best_non_sal = min(surviving, key=lambda c: float(c["lovo_macro"]))
        pars_sal = [best_non_sal] if best_non_sal is not h0_cand else ()

        h5a_cand = _eval_h5a_sal_shrink_lovo(
            scope=scope, datasets=datasets, base_cand=best_2way, m_by_ds=m_by_ds, n_by_ds=n_by_ds,
            sp_by_ds=sp_by_ds, static_by_ds=st_by_ds, sal_by_ds=sal_by_ds, gt_by_ds=gt_by_ds,
            vids_by_ds=vids_by_ds, usrs_by_ds=usrs_by_ds, tsfm_1s_by_ds=tsfm_val_1s_by_ds, dt_sec=dt_sec,
        )
        ok_5a, r_5a = _check_b3_retention(
            h5a_cand, h0_cand=h0_cand, parent_cands=pars_sal, datasets=datasets,
            is_smooth_only=False, min_gain_vs_h0=B3_DELTA_KEEP_COMPLEX_RAD,
            min_gain_vs_parent=B3_DELTA_KEEP_EXPR_RAD,
        )
        ledger.append(_summarize_ledger_entry(h5a_cand, ok_5a, r_5a, datasets))
        if ok_5a:
            surviving.append(h5a_cand)

        h5b_cand = _eval_3way_simplex_lovo(
            candidate_id="H5b_tri_sal", third_anchor="sal_peak1", scope=scope, datasets=datasets,
            m_by_ds=m_by_ds, n_by_ds=n_by_ds, third_by_ds=sal_by_ds, gt_by_ds=gt_by_ds,
            vids_by_ds=vids_by_ds, usrs_by_ds=usrs_by_ds, tsfm_1s_by_ds=tsfm_val_1s_by_ds,
        )
        ok_5b, r_5b = _check_b3_retention(
            h5b_cand, h0_cand=h0_cand, parent_cands=[*pars_sal, *([h5a_cand] if ok_5a else ())],
            datasets=datasets, is_smooth_only=False, min_gain_vs_h0=B3_DELTA_KEEP_COMPLEX_RAD,
            min_gain_vs_parent=B3_DELTA_KEEP_EXPR_RAD,
        )
        ledger.append(_summarize_ledger_entry(h5b_cand, ok_5b, r_5b, datasets))
        if ok_5b:
            surviving.append(h5b_cand)

    # Final winner selection among survivors by primary LOVO-CV error (tie-break by main-gate margin & complexity).
    best_lovo = min(float(c["lovo_macro"]) for c in surviving)
    tie_band = [c for c in surviving if float(c["lovo_macro"]) <= best_lovo + B3_TIE_BAND_RAD + 1e-12]

    def _rank_key(c: Mapping[str, Any]) -> tuple[int, float, int, float]:
        # Prefer passing cub360 & pos_transformer on xu_pami18 if available.
        gate_fail = 0
        xu_margin = 0.0
        if B3_MAIN_DATASET in datasets and cub360_val_by_ds and B3_MAIN_DATASET in cub360_val_by_ds:
            xu_m = float(c["per_dataset"][B3_MAIN_DATASET]["ortho_mean_all"])
            if xu_m >= float(cub360_val_by_ds[B3_MAIN_DATASET]):
                gate_fail = 1
            if pos_transformer_val_by_ds and B3_MAIN_DATASET in pos_transformer_val_by_ds:
                if xu_m - float(pos_transformer_val_by_ds[B3_MAIN_DATASET]) > B3_MAX_POS_TRANSFORMER_DELTA_RAD:
                    gate_fail = 1
            xu_margin = xu_m - float(cub360_val_by_ds[B3_MAIN_DATASET])
        return (
            gate_fail,
            round(xu_margin, 12),
            candidate_complexity_rank_b3(str(c["candidate_id"])),
            round(float(c["lovo_macro"]), 12),
        )

    winner = min(tie_band, key=_rank_key)
    return {
        "scope": scope,
        "winner": winner,
        "h0": h0_cand,
        "candidates": ledger,
        "tie_band_ids": [str(c["candidate_id"]) for c in tie_band],
        "lovo_degenerate": h0_cand["lovo_degenerate"],
    }


def _as_1d_trace_mean(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return np.mean(a, axis=1) if a.ndim == 2 else a


def evaluate_val_gate_b3(
    *,
    datasets: Sequence[str],
    sal_source: str,
    primary_model: str,
    cand_val_by_ds: Mapping[str, Mapping[str, Any]],
    cand_trace_all_by_ds: Mapping[str, np.ndarray],
    tsfm_val_by_ds: Mapping[str, Mapping[str, Any]],
    tsfm_trace_all_by_ds: Mapping[str, np.ndarray],
    static_val_by_ds: Mapping[str, Mapping[str, Any]],
    static_trace_all_by_ds: Mapping[str, np.ndarray],
    cub360_val_by_ds: Mapping[str, Mapping[str, Any]] | None,
    cub360_trace_all_by_ds: Mapping[str, np.ndarray] | None,
    pos_transformer_val_by_ds: Mapping[str, Mapping[str, Any]] | None,
    pos_transformer_trace_all_by_ds: Mapping[str, np.ndarray] | None,
    sal_peak1_val_by_ds: Mapping[str, Mapping[str, Any]] | None = None,
    sal_peak1_trace_all_by_ds: Mapping[str, np.ndarray] | None = None,
    lovo_oof_by_ds: Mapping[str, Mapping[str, Any]] | None = None,
    lovo_trace_all_by_ds: Mapping[str, np.ndarray] | None = None,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate locked Batch 3 pre-registered Val Gate (EXPERIMENTS 94f1e02 — DO NOT CHANGE)."""
    ds_list = list(datasets)
    stop_reasons: list[str] = []

    def _ci_vs(
        cand_tr_map: Mapping[str, np.ndarray], ds: str, base_tr_map: Mapping[str, np.ndarray] | None
    ) -> list[float] | None:
        if base_tr_map is None or ds not in base_tr_map or ds not in cand_tr_map:
            return None
        c_tr = _as_1d_trace_mean(cand_tr_map[ds])
        b_tr = _as_1d_trace_mean(base_tr_map[ds])
        if c_tr.shape != b_tr.shape or c_tr.size == 0:
            return None
        return list(paired_bootstrap_ci(c_tr, b_tr, n_boot=n_boot, seed=seed))

    # 1. Main Gate (xu_pami18 val, chronos3_base, gt_sal).
    main_gate: dict[str, Any]
    if sal_source == "cb_sal":
        main_passed = True
        main_gate = {"applicable": False, "passed": True, "status": "N/A (cb_sal)"}
    elif B3_MAIN_DATASET not in ds_list:
        main_passed = False
        main_gate = {"applicable": True, "passed": False, "status": "FAIL (xu_pami18 missing)"}
        stop_reasons.append("STOP_CONDITION_2_XU_MISSING")
    else:
        ds_m = B3_MAIN_DATASET
        cand_xu = float(cand_val_by_ds[ds_m]["ortho_rad_mean_all"])
        cub_r = None if cub360_val_by_ds is None else cub360_val_by_ds.get(ds_m)
        pos_r = None if pos_transformer_val_by_ds is None else pos_transformer_val_by_ds.get(ds_m)

        if cub_r is None:
            cub_blk: dict[str, Any] = {"passed": False, "reason": "missing_cub360_style"}
            cub_ok = False
        else:
            cub_all = float(cub_r["ortho_rad_mean_all"])
            delta_cub = cand_xu - cub_all
            ci_cub = _ci_vs(cand_trace_all_by_ds, ds_m, cub360_trace_all_by_ds)
            pt_ok = delta_cub < 0.0
            ci_ok = (ci_cub is not None) and (float(ci_cub[2]) < 0.0)
            cub_ok = bool(pt_ok and ci_ok)
            cub_blk = {
                "baseline_mean_all": cub_all,
                "delta": delta_cub,
                "bootstrap_ci": ci_cub,
                "point_lt_cub360": pt_ok,
                "ci95_hi_lt_zero": ci_ok,
                "passed": cub_ok,
            }

        if pos_r is None:
            pos_blk: dict[str, Any] = {"passed": False, "reason": "missing_pos_transformer"}
            pos_ok = False
        else:
            pos_all = float(pos_r["ortho_rad_mean_all"])
            delta_pos = cand_xu - pos_all
            ci_pos = _ci_vs(cand_trace_all_by_ds, ds_m, pos_transformer_trace_all_by_ds)
            pos_ok = delta_pos <= B3_MAX_POS_TRANSFORMER_DELTA_RAD + 1e-12
            pos_blk = {
                "baseline_mean_all": pos_all,
                "max_allowed_delta_rad": B3_MAX_POS_TRANSFORMER_DELTA_RAD,
                "delta": delta_pos,
                "bootstrap_ci": ci_pos,
                "passed": bool(pos_ok),
            }

        main_passed = bool(cub_ok and pos_ok)
        if not cub_ok:
            stop_reasons.append("STOP_CONDITION_2_MAIN_CUB360")
        if not pos_ok:
            stop_reasons.append("STOP_CONDITION_2_MAIN_POS_TRANSFORMER")
        main_gate = {
            "applicable": True,
            "passed": main_passed,
            "status": "PASS" if main_passed else "FAIL",
            "cand_mean_all": cand_xu,
            "vs_cub360_style": cub_blk,
            "vs_pos_transformer": pos_blk,
        }

    # 2. Auxiliary Gate (david_mmsys18, fan_nossdav17 val; point delta <= +0.010 vs cub360 and best single source, always CI).
    aux_ds_list = [ds for ds in B3_AUX_DATASETS if ds in ds_list] if sal_source != "cb_sal" else ds_list
    aux_details: dict[str, Any] = {}
    aux_passed = True
    for ds in aux_ds_list:
        cand_all = float(cand_val_by_ds[ds]["ortho_rad_mean_all"])

        # Best single source among TSFM, static, and sal_only_peak1 (if available).
        single_cands: list[tuple[str, float, Mapping[str, np.ndarray] | None]] = [
            (primary_model, float(tsfm_val_by_ds[ds]["ortho_rad_mean_all"]), tsfm_trace_all_by_ds),
            ("static", float(static_val_by_ds[ds]["ortho_rad_mean_all"]), static_trace_all_by_ds),
        ]
        if sal_peak1_val_by_ds is not None and ds in sal_peak1_val_by_ds:
            single_cands.append(
                (
                    f"sal_only_peak1_{sal_source}",
                    float(sal_peak1_val_by_ds[ds]["ortho_rad_mean_all"]),
                    sal_peak1_trace_all_by_ds,
                )
            )
        best_sname, best_sval, best_straces = min(single_cands, key=lambda x: x[1])
        delta_single = cand_all - best_sval
        ci_single = _ci_vs(cand_trace_all_by_ds, ds, best_straces)
        ok_single = delta_single <= B3_MAX_AUX_DELTA_RAD + 1e-12

        if sal_source == "cb_sal":
            cub_blk_a: dict[str, Any] | None = None
            ok_cub_a = True
        else:
            cub_r_a = None if cub360_val_by_ds is None else cub360_val_by_ds.get(ds)
            if cub_r_a is None:
                cub_blk_a = {"passed": False, "reason": "missing_cub360_style"}
                ok_cub_a = False
            else:
                cub_v = float(cub_r_a["ortho_rad_mean_all"])
                d_cub_a = cand_all - cub_v
                ci_cub_a = _ci_vs(cand_trace_all_by_ds, ds, cub360_trace_all_by_ds)
                ok_cub_a = d_cub_a <= B3_MAX_AUX_DELTA_RAD + 1e-12
                cub_blk_a = {
                    "baseline_mean_all": cub_v,
                    "delta": d_cub_a,
                    "bootstrap_ci": ci_cub_a,
                    "passed": bool(ok_cub_a),
                }

        ok_ds = bool(ok_single and ok_cub_a)
        if not ok_ds:
            aux_passed = False
        aux_details[ds] = {
            "cand_mean_all": cand_all,
            "vs_cub360_style": cub_blk_a,
            "vs_best_single_source": {
                "source_name": best_sname,
                "baseline_mean_all": best_sval,
                "delta": delta_single,
                "bootstrap_ci": ci_single,
                "passed": bool(ok_single),
            },
            "passed": ok_ds,
        }

    if not aux_passed:
        stop_reasons.append("STOP_CONDITION_2_AUX_GATE")

    # 3. Short-Horizon 1s Guard (EVERY active dataset: 1s <= TSFM 1s + 0.015).
    guard_details: dict[str, Any] = {}
    guard_passed = True
    for ds in ds_list:
        c_1s = float(cand_val_by_ds[ds]["ortho_rad_1s"])
        t_1s = float(tsfm_val_by_ds[ds]["ortho_rad_1s"])
        d_1s = c_1s - t_1s
        ok_1s = c_1s <= t_1s + B3_SHORT_HORIZON_GUARD_RAD + 1e-12
        if not ok_1s:
            guard_passed = False
        guard_details[ds] = {"cand_1s": c_1s, "tsfm_1s": t_1s, "delta": d_1s, "passed": bool(ok_1s)}
    if not guard_passed:
        stop_reasons.append("SHORT_HORIZON_1S_GUARD_FAIL")

    # 4. Hygiene & latency report.
    hygiene_details: dict[str, Any] = {}
    hygiene_passed = True
    for ds in ds_list:
        c_rec = cand_val_by_ds[ds]
        n_fb = int(c_rec.get("n_norm_fallbacks", 0))
        n_orig = int(c_rec.get("n_origins", 1))
        horizon = int(c_rec.get("horizon_steps", DEFAULT_PROTOCOL.HORIZON_STEPS))
        fb_frac = float(n_fb) / float(max(1, n_orig * horizon))
        norm_err = float(c_rec.get("max_norm_err", 0.0))
        ok_fb = fb_frac < B3_MAX_FALLBACK_FRAC
        ok_norm = norm_err < 1e-6
        ok_h = bool(ok_fb and ok_norm)
        if not ok_h:
            hygiene_passed = False
        hygiene_details[ds] = {
            "n_norm_fallbacks": n_fb,
            "fallback_frac": fb_frac,
            "ok_fallback_frac": ok_fb,
            "max_norm_err": norm_err,
            "ok_unit_norm": ok_norm,
            "fusion_bs1_ms_p50": c_rec.get("fusion_bs1_ms_p50"),
            "passed": ok_h,
        }
    if not hygiene_passed:
        stop_reasons.append("HYGIENE_UNIT_NORM_FAIL")

    # 5. Out-of-fold LOVO-CV audit (transparency check against overfitting).
    lovo_audit: dict[str, Any] = {"per_dataset": {}}
    if lovo_oof_by_ds is not None:
        for ds in ds_list:
            if ds not in lovo_oof_by_ds:
                continue
            lv_m = float(lovo_oof_by_ds[ds]["ortho_mean_all"])
            ci_lv_cub = (
                None if lovo_trace_all_by_ds is None else _ci_vs(lovo_trace_all_by_ds, ds, cub360_trace_all_by_ds)
            )
            cub_m = None if (cub360_val_by_ds is None or ds not in cub360_val_by_ds) else float(cub360_val_by_ds[ds]["ortho_rad_mean_all"])
            pos_m = None if (pos_transformer_val_by_ds is None or ds not in pos_transformer_val_by_ds) else float(pos_transformer_val_by_ds[ds]["ortho_rad_mean_all"])
            row_a: dict[str, Any] = {
                "lovo_cand_mean_all": lv_m,
                "lovo_cand_1s": float(lovo_oof_by_ds[ds]["ortho_1s"]),
                "lovo_cand_5s": float(lovo_oof_by_ds[ds]["ortho_5s"]),
                "vs_cub360_delta": None if cub_m is None else (lv_m - cub_m),
                "vs_cub360_ci95": ci_lv_cub,
                "vs_pos_transformer_delta": None if pos_m is None else (lv_m - pos_m),
            }
            if ds == B3_MAIN_DATASET and sal_source != "cb_sal" and cub_m is not None and pos_m is not None:
                row_a["would_pass_main_gate"] = bool(
                    (lv_m < cub_m)
                    and (ci_lv_cub is not None and float(ci_lv_cub[2]) < 0.0)
                    and ((lv_m - pos_m) <= B3_MAX_POS_TRANSFORMER_DELTA_RAD + 1e-12)
                )
            lovo_audit["per_dataset"][ds] = row_a
            if ds == B3_MAIN_DATASET:
                lovo_audit[B3_MAIN_DATASET] = row_a

    all_passed = bool(main_passed and aux_passed and guard_passed and hygiene_passed)
    verdict = "PASS_TO_FREEZE" if all_passed else "STOP_FOR_RESEARCHER"
    return {
        "schema_version": "b3.1.0",
        "val_gate_verdict": verdict,
        "primary_model": primary_model,
        "sal_source": sal_source,
        "datasets": ds_list,
        "bootstrap": {"n_boot": int(n_boot), "seed": int(seed), "clustering": "trace"},
        "stop_reasons": stop_reasons,
        "main_gate_xu_pami18": main_gate,
        "aux_gates": {
            "applicable": bool(aux_ds_list),
            "passed": aux_passed,
            "status": "PASS" if aux_passed else "FAIL",
            "max_allowed_delta_rad": B3_MAX_AUX_DELTA_RAD,
            "per_dataset": aux_details,
        },
        "short_horizon_1s_guard": {
            "passed": guard_passed,
            "max_allowed_delta_rad": B3_SHORT_HORIZON_GUARD_RAD,
            "per_dataset": guard_details,
        },
        "hygiene_and_latency": {"passed": hygiene_passed, "per_dataset": hygiene_details},
        "lovo_oof_audit": lovo_audit,
    }


def select_scope_b3(
    *,
    scope_results: Mapping[str, Mapping[str, Any]],
    gate_by_scope: Mapping[str, Mapping[str, Any]],
    datasets: Sequence[str],
) -> dict[str, Any]:
    """Select between `per_dataset` and `pooled` scopes strictly on `val`."""
    eligible = {sc: (gate_by_scope[sc]["val_gate_verdict"] == "PASS_TO_FREEZE") for sc in scope_results}

    def _main_val(sc: str) -> float:
        w = scope_results[sc]["winner"]
        if B3_MAIN_DATASET in w["per_dataset"]:
            return float(w["per_dataset"][B3_MAIN_DATASET]["ortho_mean_all"])
        return float(w["macro_mean_all"])

    if "per_dataset" in scope_results and "pooled" in scope_results:
        e_pd = eligible["per_dataset"]
        e_pool = eligible["pooled"]
        gain_main = _main_val("pooled") - _main_val("per_dataset")
        gain_macro = float(scope_results["pooled"]["winner"]["macro_mean_all"]) - float(
            scope_results["per_dataset"]["winner"]["macro_mean_all"]
        )
        if e_pd and e_pool:
            if max(gain_main, gain_macro) >= B3_PER_DATASET_SCOPE_MARGIN_RAD - 1e-12:
                locked_scope = "per_dataset"
                reason = "both_eligible_per_dataset_exceeds_margin"
            else:
                locked_scope = "pooled"
                reason = "both_eligible_prefer_simpler_pooled"
        elif e_pd and not e_pool:
            locked_scope = "per_dataset"
            reason = "only_per_dataset_gate_eligible"
        elif e_pool and not e_pd:
            locked_scope = "pooled"
            reason = "only_pooled_gate_eligible"
        else:
            locked_scope = "per_dataset" if max(gain_main, gain_macro) >= B3_PER_DATASET_SCOPE_MARGIN_RAD - 1e-12 else "pooled"
            reason = "neither_scope_gate_eligible"
    else:
        locked_scope = next(iter(scope_results))
        gain_main = 0.0
        gain_macro = 0.0
        reason = "single_scope_evaluated"

    return {
        "locked_scope": locked_scope,
        "locked_method_id": str(scope_results[locked_scope]["winner"]["candidate_id"]),
        "locked_method_name": str(scope_results[locked_scope]["winner"]["method_name"]),
        "eligible_by_scope": eligible,
        "main_gain_per_ds_vs_pooled": float(gain_main),
        "macro_gain_per_ds_vs_pooled": float(gain_macro),
        "reason": reason,
        "val_gate_verdict": str(gate_by_scope[locked_scope]["val_gate_verdict"]),
        "datasets": list(datasets),
    }


def build_frozen_weights_curves_b3(
    *,
    sal_source: str,
    locked_method_name: str,
    locked_scope: str,
    datasets: Sequence[str],
    models: Sequence[str],
    params_by_model_and_scope: Mapping[str, Mapping[str, Mapping[str, Any]]],
    val_metrics_by_model_scope_ds: Mapping[tuple[str, str, str], Mapping[str, Any]],
    h0_weights_by_model_and_ds: Mapping[str, Mapping[str, list[float]]],
    val_inputs_by_model: Mapping[str, Mapping[str, Mapping[str, Any]]],
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> dict[str, Any]:
    """Emit Step 6 compatible `frozen_weights_curves.json` strictly from `val`."""
    horizons_sec = [round((h + 1) * float(dt_sec), 4) for h in range(horizon)]

    def _entry_for(
        mod: str,
        params: Mapping[str, Any],
        h0_w: list[float],
        val_mean_all: float,
        ds_list_for_iqr: Sequence[str],
    ) -> dict[str, Any]:
        w_mot = [float(x) for x in params["w_motion"]]
        w_nbr = [float(x) for x in params.get("w_neighbor", [1.0 - w for w in w_mot])]
        w_thd = [float(x) for x in params.get("w_third", [0.0] * horizon)]

        gamma_u = float(params.get("gamma_u", 0.0))
        gamma_d = float(params.get("gamma_d", 0.0))
        if (gamma_u != 0.0 or gamma_d != 0.0) and params.get("standardizer") is not None:
            w_samples = []
            w_means = []
            for ds_i in ds_list_for_iqr:
                inp_i = val_inputs_by_model[mod][ds_i]
                dis_i = neighbor_disagreement_norm(inp_i["pred_xyz"], inp_i["neighbor_xyz"])
                s_t, d_t = standardize_h4_covariates(inp_i["pred_spread_rad"], dis_i, params["standardizer"])
                w_ih = apply_h4_gate_weights(w_mot, s_t, d_t, gamma_u=gamma_u, gamma_c=gamma_d)
                w_means.append(np.mean(w_ih, axis=0))
                w_samples.append(w_ih)
            w_eff = [float(x) for x in np.mean(w_means, axis=0)]
            all_w = np.concatenate(w_samples, axis=0)
            iqr_lo: list[float] | None = [float(x) for x in np.percentile(all_w, 25, axis=0)]
            iqr_hi: list[float] | None = [float(x) for x in np.percentile(all_w, 75, axis=0)]
        else:
            w_eff = list(w_mot)
            iqr_lo = None
            iqr_hi = None

        return {
            "w_motion": w_mot,
            "w_neighbor": w_nbr,
            "w_third": w_thd,
            "w_static": w_thd if params.get("third_anchor") == "static" else [0.0] * horizon,
            "w_content": w_nbr,  # compatibility alias for secondary anchor share
            "w_motion_effective": w_eff,
            "w_motion_iqr_lo": iqr_lo,
            "w_motion_iqr_hi": iqr_hi,
            "w_motion_h0_unconstrained": [float(x) for x in h0_w],
            "aux_params": {
                "geom": params.get("geom", "chordal"),
                "smooth_reg": params.get("smooth_reg", "none"),
                "lambda_tv": params.get("lambda_tv"),
                "third_anchor": params.get("third_anchor", "none"),
                "eta_max": float(params.get("eta_max", 0.0)),
                "tau_eta": float(params.get("tau_eta", 1.0)),
                "gamma_u": gamma_u,
                "gamma_d": gamma_d,
                "alpha_max": float(params.get("alpha_max", 0.0)),
                "tau_alpha": float(params.get("tau_alpha", 1.5)),
            },
            "val_ortho_mean_all": float(val_mean_all),
        }

    curves: dict[str, dict[str, Any]] = {}
    for mod in models:
        mod_curves: dict[str, Any] = {}
        active_map = params_by_model_and_scope[mod][locked_scope]
        for ds in datasets:
            p_ds = active_map[ds] if locked_scope == "per_dataset" else active_map["pooled"]
            val_m = float(val_metrics_by_model_scope_ds[(mod, locked_scope, ds)]["ortho_mean_all"])
            mod_curves[ds] = _entry_for(mod, p_ds, h0_weights_by_model_and_ds[mod][ds], val_m, [ds])
        if "pooled" in params_by_model_and_scope[mod]:
            p_pool = params_by_model_and_scope[mod]["pooled"]["pooled"]
            pool_mean = float(
                np.mean([val_metrics_by_model_scope_ds[(mod, "pooled", ds)]["ortho_mean_all"] for ds in datasets])
            )
            h0_pool = np.mean([h0_weights_by_model_and_ds[mod][ds] for ds in datasets], axis=0).tolist()
            mod_curves["pooled"] = _entry_for(mod, p_pool, h0_pool, pool_mean, datasets)
        curves[mod] = mod_curves

    return {
        "schema_version": "1.0",
        "fusion_family": "neighbor_blend",
        "sal_source": sal_source,
        "locked_method": locked_method_name,
        "locked_scope": locked_scope,
        "horizons_sec": horizons_sec,
        "curves": curves,
    }


def probe_neighbor_blend_latency_bs1(
    *,
    pred_xyz: np.ndarray,
    neighbor_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    static_xyz: np.ndarray,
    params: Mapping[str, Any],
    sal_peak1_xyz: np.ndarray | None = None,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
    n_warmup: int = 10,
    n_probe: int = 200,
) -> tuple[float, float]:
    """Measure single-origin (`bs=1`) CPU fusion overhead in milliseconds `(p50, p95)`."""
    n_avail = pred_xyz.shape[0]
    if n_avail == 0:
        raise ValueError("Cannot probe fusion latency on zero origins")
    warmup_idx = np.arange(min(n_warmup, n_avail), dtype=np.int64)
    probe_idx = np.linspace(0, n_avail - 1, num=min(n_probe, n_avail), dtype=np.int64)

    def _run_one(idx: int) -> np.ndarray:
        return apply_neighbor_blend(
            pred_xyz[idx : idx + 1],
            neighbor_xyz[idx : idx + 1],
            params=params,
            pred_spread_rad=pred_spread_rad[idx : idx + 1],
            static_xyz=static_xyz[idx : idx + 1],
            sal_peak1_xyz=None if sal_peak1_xyz is None else sal_peak1_xyz[idx : idx + 1],
            dt_sec=dt_sec,
            return_fallbacks=False,
        )

    for idx in warmup_idx.tolist():
        _run_one(idx)

    times_ms: list[float] = []
    for idx in probe_idx.tolist():
        t0 = time.perf_counter()
        _run_one(idx)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return round(float(np.percentile(times_ms, 50)), 6), round(float(np.percentile(times_ms, 95)), 6)


def evaluate_test_gate_b3(
    *,
    ds_split_pairs: Sequence[tuple[str, str]],
    sal_source: str,
    primary_model: str,
    main_rec_by_ds_sp: Mapping[tuple[str, str], Mapping[str, Any]],
    main_trace_all_by_ds_sp: Mapping[tuple[str, str], np.ndarray],
    baseline_recs_by_name: Mapping[str, Mapping[tuple[str, str], Mapping[str, Any]]],
    baseline_traces_by_name: Mapping[str, Mapping[tuple[str, str], np.ndarray]],
    provenance_by_ds_sp: Mapping[tuple[str, str], str],
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build post-test audit (`test_gate_check.json`) with trace-clustered paired CIs vs all baselines."""
    per_split: dict[str, Any] = {}
    for ds, sp in ds_split_pairs:
        key_tag = f"{ds}__{sp}"
        m_rec = main_rec_by_ds_sp[(ds, sp)]
        m_tr = _as_1d_trace_mean(main_trace_all_by_ds_sp[(ds, sp)])
        m_all = float(m_rec["ortho_rad_mean_all"])
        m_5s = float(m_rec["ortho_rad_5s"])
        m_1s = float(m_rec["ortho_rad_1s"])

        comparisons: dict[str, Any] = {}
        for bname, recs_map in baseline_recs_by_name.items():
            brec = recs_map.get((ds, sp))
            if brec is None:
                continue
            b_all = float(brec["ortho_rad_mean_all"])
            b_5s = float(brec["ortho_rad_5s"])
            b_1s = brec.get("ortho_rad_1s")
            b_tr = baseline_traces_by_name.get(bname, {}).get((ds, sp))
            ci_all = None
            if b_tr is not None:
                b_tr_1d = _as_1d_trace_mean(b_tr)
                if b_tr_1d.shape == m_tr.shape:
                    ci_all = list(paired_bootstrap_ci(m_tr, b_tr_1d, n_boot=n_boot, seed=seed))
            comparisons[bname] = {
                "baseline_mean_all": b_all,
                "baseline_5s": b_5s,
                "baseline_1s": None if b_1s is None else float(b_1s),
                "delta_mean_all": m_all - b_all,
                "delta_5s": m_5s - b_5s,
                "bootstrap_ci_mean_all": ci_all,
            }

        per_split[key_tag] = {
            "dataset": ds,
            "split": sp,
            "test_provenance": provenance_by_ds_sp.get((ds, sp), "unknown"),
            "main_mean_all": m_all,
            "main_5s": m_5s,
            "main_1s": m_1s,
            "comparisons": comparisons,
        }

    return {
        "schema_version": "b3.1.0",
        "sal_source": sal_source,
        "primary_model": primary_model,
        "bootstrap": {"n_boot": int(n_boot), "seed": int(seed), "clustering": "trace"},
        "per_split": per_split,
    }
