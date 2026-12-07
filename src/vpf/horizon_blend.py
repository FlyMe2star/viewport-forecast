"""Horizon-adaptive training-free spherical fusion (Batch 2 Step 4).

All operations use pure NumPy in float64 on S^2 with zero torch/chronos/timesfm imports.
Implements the strictly nested candidate ladder around simplest mix `H0`:
- `H0` (`hblend_simple`): per-horizon convex chordal mix of motion prior and peak1 saliency
- `H1a` (`hblend_smooth_param`): 3-param stretched-exponential horizon weight schedule (chordal or SLERP)
- `H1b` (`hblend_smooth_iso`): exact Viterbi DP monotone decreasing horizon schedule with TV penalty
- `H2a` (`hblend_sal_power`): power-sharpened full-sphere saliency centroid anchor
- `H2b` (`hblend_sphere_post`): motion-conditioned full-sphere saliency posterior anchor
- `H2c` (`hblend_vmf_horizon`): single-stage horizon-adaptive vMF x saliency Bayes posterior
- `H3` (`hblend_tri_horizon`, `hblend_tri_damped`): horizon-adaptive 3-anchor / damped static stabilization
- `H4` (`hblend_ugate_cov`): within-horizon standardized uncertainty & saliency-concentration gating

Includes within-`val` Leave-One-Video-Out (LOVO) CV, Leave-One-Dataset-Out (LODO) transfer,
strict discard & Occam incremental rules, Every-Dataset Val Gate (V1-V5), pre-registered scope
selection (`per_dataset` vs `pooled`), machine-readable Step 6 curve contract, and `bs=1` latency probe.
"""

from __future__ import annotations

import math
import time
from typing import Any, Mapping, Sequence

import numpy as np

from vpf.coords import unit_renorm
from vpf.fusion import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    REALTIME_BUDGET_MS,
    VMF_SAL_FLOOR,
    _as_unit_preserving_exact,
    _broadcast_static_anchor,
    normalize_saliency_distribution,
    paired_bootstrap_ci,
    slerp_unit,
    static_motion_proxy,
)
from vpf.metrics import fibonacci_sphere, orthodromic_distance_rad, spherical_fov_iou
from vpf.protocol import DEFAULT_PROTOCOL, normalize_xyz
from vpf.saliency import build_cf_time_shuffle, extract_spherical_saliency_features, slice_future_wrap

# Discrete val-only calibration grids.
H0_WEIGHT_GRID: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(21))
H1A_W_INF_GRID: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35)
H1A_TAU_GRID: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
H1A_P_GRID: tuple[float, ...] = (0.75, 1.0, 1.5, 2.0, 3.0)
H1A_GEOM_MODES: tuple[str, ...] = ("chordal", "slerp")
H1B_LAMBDA_TV_GRID: tuple[float, ...] = (0.0, 0.01, 0.05, 0.20)

H2A_BETA_GRID: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, math.inf)
H2B_BETA_GRID: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
H2B_KAPPA_LOC_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
H2C_BETA_GRID: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
H2C_KAPPA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, math.inf)
H2C_KAPPA_NORM_SCALE: float = 4.0

H3_DAMPED_ETA_MAX_GRID: tuple[float, ...] = (0.0, 0.15, 0.30, 0.50)
H3_DAMPED_TAU_ETA_GRID: tuple[float, ...] = (1.0, 2.0, 4.0)
H3_DAMPED_PAIRS: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),
    *((em, te) for em in H3_DAMPED_ETA_MAX_GRID if em > 0.0 for te in H3_DAMPED_TAU_ETA_GRID),
)
H3_SIMPLEX_WEIGHTS: tuple[tuple[float, float, float], ...] = tuple(
    (round(i * 0.05, 2), round(j * 0.05, 2), round((20 - i - j) * 0.05, 2))
    for i in range(21)
    for j in range(21 - i)
)

H4_GAMMA_U_GRID: tuple[float, ...] = (0.0, 0.15, 0.30, 0.60, 1.00)
H4_GAMMA_C_GRID: tuple[float, ...] = (0.0, 0.15, 0.30, 0.60, 1.00)

# Pre-registered selection, discard, scope, gate, and latency thresholds.
SHORT_HORIZON_GUARD_RAD: float = 0.0150
DELTA_KEEP_RAD: float = 0.0020
DELTA_INC_RAD: float = 0.0020
MAX_REGRESSION_VS_BASE_RAD: float = 0.0010
MAX_SMOOTH_REGRESSION_RAD: float = 0.0020
SMOOTH_PREFER_PARAM_BAND_RAD: float = 0.0010
TIE_BAND_RAD: float = 0.0020
PER_DATASET_SCOPE_MARGIN_RAD: float = 0.0050
V1_EFFECT_MIN_MARGIN_RAD: float = 0.0050
V3_TRACK_MAX_REGRESSION_RAD: float = 0.0200
V5_MAX_FALLBACK_FRAC: float = 1e-4
V5_MAX_FUSION_BS1_P50_MS: float = 10.0

HBLEND_ABLATIONS: tuple[str, ...] = (
    "ablate_no_content",
    "ablate_cf_other_video",
    "ablate_cf_time_shuffle",
)

CANDIDATE_METHOD_MAP: dict[str, str] = {
    "H0": "hblend_simple",
    "H1a_peak1": "hblend_smooth_param",
    "H1b_peak1": "hblend_smooth_iso",
    "H2a": "hblend_sal_power",
    "H2b": "hblend_sphere_post",
    "H2c": "hblend_vmf_horizon",
    "H3_damped_peak1": "hblend_tri_damped",
    "H3_peak1": "hblend_tri_horizon",
    "H4_peak1": "hblend_ugate_cov",
    "H2a+H3_damped": "hblend_sal_power_damped",
    "H2b+H3_damped": "hblend_sphere_post_damped",
    "H2a+H3": "hblend_sal_power_tri",
    "H2b+H3": "hblend_sphere_post_tri",
    "H2a+H4": "hblend_sal_power_ugate",
    "H2b+H4": "hblend_sphere_post_ugate",
    "H3_damped+H4": "hblend_tri_damped_ugate",
    "H3+H4": "hblend_tri_horizon_ugate",
    "H2a+H3_damped+H4": "hblend_sal_power_damped_ugate",
    "H2b+H3_damped+H4": "hblend_sphere_post_damped_ugate",
    "H2a+H3+H4": "hblend_sal_power_tri_ugate",
    "H2b+H3+H4": "hblend_sphere_post_tri_ugate",
}

CANDIDATE_COMPLEXITY_ORDER: dict[str, int] = {
    "H1a_peak1": 1,
    "H0": 2,
    "H1b_peak1": 3,
    "H2a": 4,
    "H3_damped_peak1": 5,
    "H4_peak1": 6,
    "H2c": 7,
    "H2b": 8,
    "H3_peak1": 9,
    "H2a+H3_damped": 10,
    "H2b+H3_damped": 11,
    "H2a+H4": 12,
    "H2b+H4": 13,
    "H2a+H3": 14,
    "H2b+H3": 15,
    "H3_damped+H4": 16,
    "H3+H4": 17,
    "H2a+H3_damped+H4": 18,
    "H2b+H3_damped+H4": 19,
    "H2a+H3+H4": 20,
    "H2b+H3+H4": 21,
}


def format_beta(beta: float | str) -> float | str:
    """Serialize `beta` (supporting `math.inf`) cleanly for JSON."""
    if isinstance(beta, str):
        s = beta.strip().lower()
        return "inf" if s in ("inf", "+inf", "infinity") else float(s)
    return "inf" if math.isinf(float(beta)) else float(beta)


def parse_beta(val: float | str) -> float:
    """Parse `beta` value supporting numeric strings and `'inf'`."""
    if isinstance(val, str):
        s = val.strip().lower()
        return math.inf if s in ("inf", "+inf", "infinity") else float(s)
    f = float(val)
    return math.inf if math.isinf(f) else f


def format_kappa_list(kappa_h: Sequence[float | str]) -> list[float | str]:
    return [format_beta(k) for k in kappa_h]


def parse_kappa_list(kappa_h: Sequence[float | str]) -> np.ndarray:
    return np.asarray([parse_beta(k) for k in kappa_h], dtype=np.float64)


def candidate_method_name(candidate_id: str) -> str:
    return CANDIDATE_METHOD_MAP.get(candidate_id, f"hblend_{candidate_id.lower().replace('+', '_')}")


def candidate_complexity_rank(candidate_id: str) -> int:
    return CANDIDATE_COMPLEXITY_ORDER.get(candidate_id, 99)


def _broadcast_horizon_weights(weights: np.ndarray | Sequence[float] | float, lead_shape: tuple[int, ...]) -> np.ndarray:
    w_arr = np.asarray(weights, dtype=np.float64)
    if w_arr.ndim == 0:
        return np.broadcast_to(w_arr, lead_shape)
    if w_arr.ndim == 1 and len(lead_shape) >= 2 and w_arr.shape[0] == lead_shape[-1]:
        view_shape = (*((1,) * (len(lead_shape) - 1)), lead_shape[-1])
        return np.broadcast_to(w_arr.reshape(view_shape), lead_shape)
    return np.broadcast_to(w_arr, lead_shape)


def blend_chordal_2way(
    m_xyz: np.ndarray,
    s_xyz: np.ndarray,
    w_mot: np.ndarray | Sequence[float] | float,
    *,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Chordal unit-sphere blend `normalize(w * m + (1 - w) * s)` with `m` fallback."""
    m_u = _as_unit_preserving_exact(m_xyz)
    s_u = _as_unit_preserving_exact(s_xyz)
    m_b, s_b = np.broadcast_arrays(m_u, s_u)
    lead_shape = m_b.shape[:-1]
    w_arr = np.clip(_broadcast_horizon_weights(w_mot, lead_shape), 0.0, 1.0)
    v = w_arr[..., None] * m_b + (1.0 - w_arr)[..., None] * s_b
    out, n_fb = unit_renorm(v, fallback_xyz=m_b, eps=1e-8)
    out = np.where((w_arr >= 1.0)[..., None], m_b, out)
    out = np.where((w_arr <= 0.0)[..., None], s_b, out)
    return (out, n_fb) if return_fallbacks else out


def blend_2way(
    m_xyz: np.ndarray,
    s_xyz: np.ndarray,
    w_mot: np.ndarray | Sequence[float] | float,
    *,
    geom: str = "chordal",
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Apply 2-way spherical blend (`chordal` or geodesic `slerp`) between motion and saliency."""
    if geom == "chordal":
        return blend_chordal_2way(m_xyz, s_xyz, w_mot, return_fallbacks=return_fallbacks)
    if geom == "slerp":
        m_u = _as_unit_preserving_exact(m_xyz)
        s_u = _as_unit_preserving_exact(s_xyz)
        lead_shape = np.broadcast_shapes(m_u.shape[:-1], s_u.shape[:-1])
        w_arr = np.clip(_broadcast_horizon_weights(w_mot, lead_shape), 0.0, 1.0)
        return slerp_unit(s_u, m_u, w_arr, return_fallbacks=return_fallbacks)
    raise ValueError(f"Unknown blend geometry {geom!r}; expected 'chordal' or 'slerp'")


def blend_chordal_3way(
    m_xyz: np.ndarray,
    p0_xyz: np.ndarray,
    s_xyz: np.ndarray,
    w_mot: np.ndarray | Sequence[float] | float,
    w_st: np.ndarray | Sequence[float] | float,
    w_sal: np.ndarray | Sequence[float] | float,
    *,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Horizon-adaptive 3-anchor spherical blend `normalize(w_mot*m + w_st*p0 + w_sal*s)`."""
    m_u = _as_unit_preserving_exact(m_xyz)
    p0_u = _broadcast_static_anchor(p0_xyz, m_u.shape)
    s_u = _as_unit_preserving_exact(s_xyz)
    lead_shape = m_u.shape[:-1]
    wm = np.maximum(_broadcast_horizon_weights(w_mot, lead_shape), 0.0)
    wp = np.maximum(_broadcast_horizon_weights(w_st, lead_shape), 0.0)
    ws = np.maximum(_broadcast_horizon_weights(w_sal, lead_shape), 0.0)
    v = wm[..., None] * m_u + wp[..., None] * p0_u + ws[..., None] * s_u
    out, n_fb = unit_renorm(v, fallback_xyz=m_u, eps=1e-8)
    pure_m = (wp <= 0.0) & (ws <= 0.0) & (wm > 0.0)
    if np.any(pure_m):
        out = np.where(pure_m[..., None], m_u, out)
    return (out, n_fb) if return_fallbacks else out


def damped_horizon_schedule(
    eta_max: float,
    tau_eta: float,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> np.ndarray:
    """Compute 2-parameter static damping curve `eta_h = eta_max * (1 - exp(-t_h / tau_eta))`."""
    if eta_max == 0.0:
        return np.zeros(horizon, dtype=np.float64)
    if tau_eta <= 0.0:
        raise ValueError(f"tau_eta must be positive when eta_max > 0, got {tau_eta}")
    t_h = np.arange(1, horizon + 1, dtype=np.float64) * float(dt_sec)
    return np.clip(float(eta_max) * (1.0 - np.exp(-t_h / float(tau_eta))), 0.0, 1.0)


def damped_motion_anchor(
    m_xyz: np.ndarray,
    p0_xyz: np.ndarray,
    *,
    eta_max: float,
    tau_eta: float,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Compute damped motion anchor `normalize((1 - eta_h) * m_hat + eta_h * p_0)`."""
    m_u = _as_unit_preserving_exact(m_xyz)
    if float(eta_max) == 0.0:
        return (m_u, 0) if return_fallbacks else m_u
    p0_u = _broadcast_static_anchor(p0_xyz, m_u.shape)
    horizon = m_u.shape[-2]
    eta_h = damped_horizon_schedule(float(eta_max), float(tau_eta), horizon=horizon, dt_sec=dt_sec)
    return blend_chordal_2way(m_u, p0_u, 1.0 - eta_h, return_fallbacks=return_fallbacks)


def weibull_horizon_weights(
    w_inf: float,
    tau: float,
    p: float,
    *,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> np.ndarray:
    """3-parameter stretched-exponential / Weibull horizon decay `w_inf + (1 - w_inf) * exp(-(t/tau)^p)`."""
    if tau <= 0.0 or p <= 0.0:
        raise ValueError(f"tau and p must be positive, got tau={tau}, p={p}")
    t_h = np.arange(1, horizon + 1, dtype=np.float64) * float(dt_sec)
    w = float(w_inf) + (1.0 - float(w_inf)) * np.exp(-np.power(t_h / float(tau), float(p)))
    return np.clip(w, 0.0, 1.0)


def compute_sal_power_anchor(
    sal_map: np.ndarray,
    *,
    beta: float | str,
    q: np.ndarray | None = None,
    peak1_xyz: np.ndarray | None = None,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Compute H2a power-sharpened spherical saliency centroid `normalize(sum S_tilde^beta * q)`."""
    beta_f = parse_beta(beta)
    q_u = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    sal = np.asarray(sal_map, dtype=np.float64)
    if sal.shape[-1] != q_u.shape[0]:
        raise ValueError(f"Expected saliency last dim {q_u.shape[0]}, got {sal.shape[-1]}")

    if math.isinf(beta_f):
        if peak1_xyz is not None:
            pk = _as_unit_preserving_exact(peak1_xyz)
        else:
            pk = normalize_xyz(q_u[np.argmax(np.maximum(sal, 0.0), axis=-1)])
        return (pk, 0) if return_fallbacks else pk

    if beta_f < 0.0:
        raise ValueError(f"beta must be >= 0, got {beta_f}")

    s_tilde = normalize_saliency_distribution(sal)
    if peak1_xyz is not None:
        pk_fb = _as_unit_preserving_exact(peak1_xyz)
    else:
        pk_fb = normalize_xyz(q_u[np.argmax(s_tilde, axis=-1)])

    weights = np.power(s_tilde, beta_f)
    r_vec = weights @ q_u
    out, n_fb = unit_renorm(r_vec, fallback_xyz=pk_fb, eps=1e-8)
    return (out, n_fb) if return_fallbacks else out


def _posterior_from_dots_and_logsal(
    dots: np.ndarray,
    log_sal: np.ndarray,
    q_u: np.ndarray,
    *,
    beta: float,
    kappa: float,
) -> tuple[np.ndarray, int]:
    """Compute normalized posterior centroid `normalize(sum p(q) q)` in log-sum-exp stabilized float64."""
    ell = float(kappa) * dots
    if float(beta) != 0.0:
        ell = ell + float(beta) * log_sal
    ell_max = np.max(ell, axis=-1, keepdims=True)
    w = np.exp(ell - ell_max)
    r = w @ q_u
    norms = np.linalg.norm(r, axis=-1)
    z = np.sum(w, axis=-1)
    bad = (~np.all(np.isfinite(r), axis=-1)) | (norms < 1e-8 * np.maximum(z, 1e-12)) | (norms < 1e-12)
    n_fb = int(np.sum(bad))
    out = r / np.maximum(norms[..., None], 1e-12)
    if n_fb > 0:
        out = out.copy()
        out[bad] = q_u[np.argmax(ell[bad], axis=-1)]
    return normalize_xyz(out), n_fb


def _extract_future_sal_chunk(
    *,
    sal_seq_by_pair: Mapping[tuple[str, str], np.ndarray],
    pair_keys: Sequence[tuple[str, str]],
    origin_indices: np.ndarray,
    start: int,
    end: int,
    horizon: int,
    n_q: int,
    wrap: bool = False,
    time_shuffle_kwargs: Sequence[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Gather `(end - start, H, N_q)` float64 saliency slice chunk with optional wrap or time-shuffle."""
    n_c = end - start
    sal_chunk = np.empty((n_c, horizon, n_q), dtype=np.float64)
    if time_shuffle_kwargs is not None:
        for local_i, global_i in enumerate(range(start, end)):
            _, fut_sal = build_cf_time_shuffle(
                sal_seq_by_pair[pair_keys[global_i]], **time_shuffle_kwargs[global_i]
            )
            sal_chunk[local_i] = fut_sal
        return sal_chunk

    for local_i, global_i in enumerate(range(start, end)):
        pk = pair_keys[global_i]
        oi = int(origin_indices[global_i])
        seq = sal_seq_by_pair[pk]
        if wrap:
            sal_chunk[local_i] = slice_future_wrap(seq, oi, horizon)
        else:
            if oi < 0 or oi + 1 + horizon > seq.shape[0]:
                raise ValueError(
                    f"Origin slice [{oi + 1}:{oi + 1 + horizon}] out of bounds for pair {pk} len={seq.shape[0]}"
                )
            sal_chunk[local_i] = seq[oi + 1 : oi + 1 + horizon]
    return sal_chunk


def compute_sphere_post_anchor_from_sequences(
    pred_xyz: np.ndarray,
    *,
    sal_seq_by_pair: Mapping[tuple[str, str], np.ndarray],
    pair_keys: Sequence[tuple[str, str]],
    origin_indices: np.ndarray,
    beta: float | str,
    kappa_loc: float,
    q: np.ndarray | None = None,
    wrap: bool = False,
    time_shuffle_kwargs: Sequence[dict[str, Any]] | None = None,
    chunk_origins: int = 128,
) -> tuple[np.ndarray, int]:
    """Chunked computation of H2b anchor `s_loc(beta, kappa_loc)` directly from saliency sequences."""
    beta_f = parse_beta(beta)
    kappa_f = float(kappa_loc)
    q_u = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    n_q = q_u.shape[0]
    m_u = normalize_xyz(np.asarray(pred_xyz, dtype=np.float64))
    n_origins, horizon, _ = m_u.shape

    if math.isinf(beta_f) and kappa_f == 0.0:
        out = np.empty((n_origins, horizon, 3), dtype=np.float64)
        for start in range(0, n_origins, chunk_origins):
            end = min(n_origins, start + chunk_origins)
            sal_c = _extract_future_sal_chunk(
                sal_seq_by_pair=sal_seq_by_pair,
                pair_keys=pair_keys,
                origin_indices=origin_indices,
                start=start,
                end=end,
                horizon=horizon,
                n_q=n_q,
                wrap=wrap,
                time_shuffle_kwargs=time_shuffle_kwargs,
            )
            out[start:end] = normalize_xyz(q_u[np.argmax(np.maximum(sal_c, 0.0), axis=-1)])
        return out, 0

    out = np.empty((n_origins, horizon, 3), dtype=np.float64)
    n_fb_total = 0
    for start in range(0, n_origins, chunk_origins):
        end = min(n_origins, start + chunk_origins)
        n_c = end - start
        sal_c = _extract_future_sal_chunk(
            sal_seq_by_pair=sal_seq_by_pair,
            pair_keys=pair_keys,
            origin_indices=origin_indices,
            start=start,
            end=end,
            horizon=horizon,
            n_q=n_q,
            wrap=wrap,
            time_shuffle_kwargs=time_shuffle_kwargs,
        )
        s_tilde = normalize_saliency_distribution(sal_c).reshape(-1, n_q)
        log_sal = np.log(s_tilde + VMF_SAL_FLOOR)
        m_c = m_u[start:end].reshape(-1, 3)
        dots = m_c @ q_u.T
        anchor_c, fb_c = _posterior_from_dots_and_logsal(
            dots, log_sal, q_u, beta=beta_f, kappa=kappa_f
        )
        out[start:end] = anchor_c.reshape(n_c, horizon, 3)
        n_fb_total += fb_c
    return out, n_fb_total


def compute_vmf_horizon_from_sequences(
    pred_xyz: np.ndarray,
    *,
    sal_seq_by_pair: Mapping[tuple[str, str], np.ndarray],
    pair_keys: Sequence[tuple[str, str]],
    origin_indices: np.ndarray,
    beta: float,
    kappa_h: Sequence[float | str],
    q: np.ndarray | None = None,
    wrap: bool = False,
    time_shuffle_kwargs: Sequence[dict[str, Any]] | None = None,
    chunk_origins: int = 128,
) -> tuple[np.ndarray, int]:
    """Chunked evaluation of H2c single-stage horizon-adaptive vMF x saliency posterior."""
    q_u = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    n_q = q_u.shape[0]
    m_u = _as_unit_preserving_exact(pred_xyz)
    n_origins, horizon, _ = m_u.shape
    k_vec = parse_kappa_list(kappa_h)
    if k_vec.shape != (horizon,):
        raise ValueError(f"Expected kappa_h length {horizon}, got {k_vec.shape}")

    beta_f = float(beta)
    inf_mask = np.isinf(k_vec)
    if np.all(inf_mask):
        return m_u.copy(), 0

    out = np.empty((n_origins, horizon, 3), dtype=np.float64)
    n_fb_total = 0
    for start in range(0, n_origins, chunk_origins):
        end = min(n_origins, start + chunk_origins)
        n_c = end - start
        if beta_f == 0.0:
            log_sal_h = np.zeros((n_c, horizon, n_q), dtype=np.float64)
        else:
            sal_c = _extract_future_sal_chunk(
                sal_seq_by_pair=sal_seq_by_pair,
                pair_keys=pair_keys,
                origin_indices=origin_indices,
                start=start,
                end=end,
                horizon=horizon,
                n_q=n_q,
                wrap=wrap,
                time_shuffle_kwargs=time_shuffle_kwargs,
            )
            log_sal_h = np.log(normalize_saliency_distribution(sal_c) + VMF_SAL_FLOOR)

        m_c = m_u[start:end]
        for h in range(horizon):
            if inf_mask[h]:
                out[start:end, h, :] = m_c[:, h, :]
                continue
            dots_h = m_c[:, h, :] @ q_u.T
            pred_h, fb_h = _posterior_from_dots_and_logsal(
                dots_h, log_sal_h[:, h, :], q_u, beta=beta_f, kappa=float(k_vec[h])
            )
            out[start:end, h, :] = pred_h
            n_fb_total += fb_h
    return out, n_fb_total


def fit_h4_standardizer(pred_spread_rad: np.ndarray, concentration: np.ndarray) -> dict[str, list[float]]:
    """Compute per-horizon standardization statistics `(mu_s, sigma_s, mu_c, sigma_c)` on `val`."""
    sp = np.clip(np.asarray(pred_spread_rad, dtype=np.float64), 0.0, np.pi)
    cc = np.clip(np.asarray(concentration, dtype=np.float64), 0.0, 1.0)
    return {
        "mu_s": [float(x) for x in np.mean(sp, axis=0)],
        "sigma_s": [float(x) for x in np.std(sp, axis=0)],
        "mu_c": [float(x) for x in np.mean(cc, axis=0)],
        "sigma_c": [float(x) for x in np.std(cc, axis=0)],
    }


def fit_h4_standardizer_pooled(
    spread_by_ds: Sequence[np.ndarray],
    conc_by_ds: Sequence[np.ndarray],
) -> dict[str, list[float]]:
    """Compute equal-dataset-weighted mixture mean and std across datasets per horizon."""
    if not spread_by_ds:
        raise ValueError("spread_by_ds cannot be empty")
    mu_s_list = []
    var_s_list = []
    mu_c_list = []
    var_c_list = []
    for sp, cc in zip(spread_by_ds, conc_by_ds):
        sp_c = np.clip(np.asarray(sp, dtype=np.float64), 0.0, np.pi)
        cc_c = np.clip(np.asarray(cc, dtype=np.float64), 0.0, 1.0)
        mu_s_list.append(np.mean(sp_c, axis=0))
        var_s_list.append(np.var(sp_c, axis=0))
        mu_c_list.append(np.mean(cc_c, axis=0))
        var_c_list.append(np.var(cc_c, axis=0))
    mu_s = np.mean(mu_s_list, axis=0)
    mu_c = np.mean(mu_c_list, axis=0)
    var_s = np.mean([vs + (ms - mu_s) ** 2 for vs, ms in zip(var_s_list, mu_s_list)], axis=0)
    var_c = np.mean([vc + (mc - mu_c) ** 2 for vc, mc in zip(var_c_list, mu_c_list)], axis=0)
    return {
        "mu_s": [float(x) for x in mu_s],
        "sigma_s": [float(x) for x in np.sqrt(np.maximum(var_s, 0.0))],
        "mu_c": [float(x) for x in mu_c],
        "sigma_c": [float(x) for x in np.sqrt(np.maximum(var_c, 0.0))],
    }


def standardize_h4_covariates(
    pred_spread_rad: np.ndarray,
    concentration: np.ndarray,
    standardizer: Mapping[str, Sequence[float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize `(s_{i,h}, c_{i,h})` within each horizon `h` and clip to `[-2, 2]`."""
    sp = np.clip(np.asarray(pred_spread_rad, dtype=np.float64), 0.0, np.pi)
    cc = np.clip(np.asarray(concentration, dtype=np.float64), 0.0, 1.0)
    mu_s = np.asarray(standardizer["mu_s"], dtype=np.float64)[None, :]
    sig_s = np.asarray(standardizer["sigma_s"], dtype=np.float64)[None, :]
    mu_c = np.asarray(standardizer["mu_c"], dtype=np.float64)[None, :]
    sig_c = np.asarray(standardizer["sigma_c"], dtype=np.float64)[None, :]
    s_tilde = np.clip((sp - mu_s) / (sig_s + 1e-6), -2.0, 2.0)
    c_tilde = np.clip((cc - mu_c) / (sig_c + 1e-6), -2.0, 2.0)
    return s_tilde, c_tilde


def apply_h4_gate_weights(
    w_base: np.ndarray | Sequence[float],
    s_tilde: np.ndarray,
    c_tilde: np.ndarray,
    *,
    gamma_u: float,
    gamma_c: float,
) -> np.ndarray:
    """Compute per-origin gated motion weights `w_{i,h}`; `(0, 0)` reduces identically to `w_base`."""
    w_arr = np.asarray(w_base, dtype=np.float64)
    if w_arr.ndim == 1:
        w_arr = w_arr[None, :]
    if float(gamma_u) == 0.0 and float(gamma_c) == 0.0:
        return np.broadcast_to(w_arr, s_tilde.shape).copy()
    w_clip = np.clip(w_arr, 1e-3, 1.0 - 1e-3)
    logit_w = np.log(w_clip / (1.0 - w_clip))
    z = logit_w - float(gamma_u) * s_tilde - float(gamma_c) * c_tilde
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _is_h2c_params(params: Mapping[str, Any]) -> bool:
    return str(params.get("sal_mode", "")) == "vmf_horizon" or (
        "kappa_h" in params and "w_motion" not in params
    )


def apply_horizon_blend(
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    static_xyz: np.ndarray,
    *,
    params: Mapping[str, Any],
    peak1_xyz: np.ndarray | None = None,
    concentration: np.ndarray | None = None,
    sal_seq_by_pair: Mapping[tuple[str, str], np.ndarray] | None = None,
    pair_keys: Sequence[tuple[str, str]] | None = None,
    origin_indices: np.ndarray | None = None,
    wrap: bool = False,
    time_shuffle_kwargs: Sequence[dict[str, Any]] | None = None,
    q: np.ndarray | None = None,
    chunk_origins: int = 128,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Unified inference dispatcher for any calibrated Step 4 candidate (`H0..H4` and compounds)."""
    m_u = _as_unit_preserving_exact(pred_xyz)
    n_origins, horizon, _ = m_u.shape
    n_fb_total = 0

    if _is_h2c_params(params):
        beta_f = parse_beta(params.get("beta", 1.0))
        k_h = params["kappa_h"]
        if sal_seq_by_pair is None or pair_keys is None or origin_indices is None:
            raise ValueError("sal_seq_by_pair, pair_keys, origin_indices are required for H2c")
        pred_out, fb_c = compute_vmf_horizon_from_sequences(
            m_u,
            sal_seq_by_pair=sal_seq_by_pair,
            pair_keys=pair_keys,
            origin_indices=origin_indices,
            beta=beta_f,
            kappa_h=k_h,
            q=q,
            wrap=wrap,
            time_shuffle_kwargs=time_shuffle_kwargs,
            chunk_origins=chunk_origins,
        )
        return (pred_out, fb_c) if return_fallbacks else pred_out

    sal_mode = str(params.get("sal_mode", "peak1"))
    beta_val = parse_beta(params.get("beta", math.inf))
    kappa_loc = float(params.get("kappa_loc", 0.0))

    eta_max = float(params.get("eta_max", 0.0))
    tau_eta = float(params.get("tau_eta", 1.0))
    w_mot = np.asarray(params["w_motion"], dtype=np.float64)
    w_st = np.asarray(params.get("w_static", np.zeros(horizon, dtype=np.float64)), dtype=np.float64)
    w_sal = np.asarray(params.get("w_content", 1.0 - w_mot - w_st), dtype=np.float64)
    geom = str(params.get("geom", "chordal"))
    gamma_u = float(params.get("gamma_u", 0.0))
    gamma_c = float(params.get("gamma_c", 0.0))
    has_simplex_static = bool(np.any(w_st > 0.0))

    # Optional H3_damped motion anchor.
    if eta_max > 0.0:
        m_eff, fb_d = damped_motion_anchor(
            m_u, static_xyz, eta_max=eta_max, tau_eta=tau_eta, dt_sec=dt_sec, return_fallbacks=True
        )
        n_fb_total += fb_d
    else:
        m_eff = m_u

    # Short-circuit when zero content weight is active (e.g., ablate_no_content).
    if np.all(w_sal <= 0.0) and gamma_u == 0.0 and gamma_c == 0.0:
        if has_simplex_static:
            pred_nc, fb_b = blend_2way(
                m_eff, _broadcast_static_anchor(static_xyz, m_eff.shape), w_mot, geom="chordal", return_fallbacks=True
            )
            n_fb_total += fb_b
            return (pred_nc, n_fb_total) if return_fallbacks else pred_nc
        return (m_eff.copy(), n_fb_total) if return_fallbacks else m_eff.copy()

    # 1. Resolve saliency anchor `s_anchor` `(N, H, 3)`.
    if sal_mode == "peak1" or (math.isinf(beta_val) and kappa_loc == 0.0):
        if peak1_xyz is not None:
            s_anchor = _as_unit_preserving_exact(peak1_xyz)
        elif sal_seq_by_pair is not None and pair_keys is not None and origin_indices is not None:
            s_anchor, fb_s = compute_sphere_post_anchor_from_sequences(
                m_u,
                sal_seq_by_pair=sal_seq_by_pair,
                pair_keys=pair_keys,
                origin_indices=origin_indices,
                beta=math.inf,
                kappa_loc=0.0,
                q=q,
                wrap=wrap,
                time_shuffle_kwargs=time_shuffle_kwargs,
                chunk_origins=chunk_origins,
            )
            n_fb_total += fb_s
        else:
            raise ValueError("peak1_xyz or saliency sequences required for peak1 anchor")
    elif sal_mode == "sal_power" and kappa_loc == 0.0:
        if sal_seq_by_pair is None or pair_keys is None or origin_indices is None:
            raise ValueError("sal_seq_by_pair, pair_keys, origin_indices required for sal_power")
        q_u = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
        s_anchor = np.empty((n_origins, horizon, 3), dtype=np.float64)
        for start in range(0, n_origins, chunk_origins):
            end = min(n_origins, start + chunk_origins)
            sal_c = _extract_future_sal_chunk(
                sal_seq_by_pair=sal_seq_by_pair,
                pair_keys=pair_keys,
                origin_indices=origin_indices,
                start=start,
                end=end,
                horizon=horizon,
                n_q=q_u.shape[0],
                wrap=wrap,
                time_shuffle_kwargs=time_shuffle_kwargs,
            )
            pk_c = None if peak1_xyz is None else peak1_xyz[start:end]
            anc_c, fb_c = compute_sal_power_anchor(sal_c, beta=beta_val, q=q_u, peak1_xyz=pk_c, return_fallbacks=True)
            s_anchor[start:end] = anc_c
            n_fb_total += fb_c
    else:  # sphere_post (or sal_power with kappa_loc > 0)
        if sal_seq_by_pair is None or pair_keys is None or origin_indices is None:
            raise ValueError("sal_seq_by_pair, pair_keys, origin_indices required for sphere_post")
        s_anchor, fb_c = compute_sphere_post_anchor_from_sequences(
            m_u,
            sal_seq_by_pair=sal_seq_by_pair,
            pair_keys=pair_keys,
            origin_indices=origin_indices,
            beta=beta_val,
            kappa_loc=kappa_loc,
            q=q,
            wrap=wrap,
            time_shuffle_kwargs=time_shuffle_kwargs,
            chunk_origins=chunk_origins,
        )
        n_fb_total += fb_c

    # 2. Horizon weights + optional H4 per-origin gating.

    if gamma_u != 0.0 or gamma_c != 0.0:
        if concentration is None or "standardizer" not in params or params["standardizer"] is None:
            raise ValueError("concentration and frozen standardizer are required when H4 gating is active")
        s_tilde, c_tilde = standardize_h4_covariates(pred_spread_rad, concentration, params["standardizer"])
        w_own_base = w_mot + w_st if has_simplex_static else w_mot
        w_own_ih = apply_h4_gate_weights(w_own_base, s_tilde, c_tilde, gamma_u=gamma_u, gamma_c=gamma_c)
        if has_simplex_static:
            alpha_st = np.where(w_own_base > 1e-12, w_st / np.maximum(w_own_base, 1e-12), 0.0)[None, :]
            wm_ih = w_own_ih * (1.0 - alpha_st)
            wp_ih = w_own_ih * alpha_st
            ws_ih = 1.0 - w_own_ih
            pred_out, fb_b = blend_chordal_3way(m_eff, static_xyz, s_anchor, wm_ih, wp_ih, ws_ih, return_fallbacks=True)
        else:
            pred_out, fb_b = blend_2way(m_eff, s_anchor, w_own_ih, geom=geom, return_fallbacks=True)
    else:
        if has_simplex_static:
            pred_out, fb_b = blend_chordal_3way(m_eff, static_xyz, s_anchor, w_mot, w_st, w_sal, return_fallbacks=True)
        else:
            pred_out, fb_b = blend_2way(m_eff, s_anchor, w_mot, geom=geom, return_fallbacks=True)

    n_fb_total += fb_b
    return (pred_out, n_fb_total) if return_fallbacks else pred_out


def no_content_params_b2(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return parameter dict for `ablate_no_content` preserving non-content stabilization."""
    out = dict(params)
    if _is_h2c_params(out):
        out["beta"] = 0.0
        return out
    horizon = len(out["w_motion"])
    w_mot = np.asarray(out["w_motion"], dtype=np.float64)
    w_st = np.asarray(out.get("w_static", np.zeros(horizon, dtype=np.float64)), dtype=np.float64)
    own = w_mot + w_st
    new_mot = np.where(own > 1e-12, w_mot / np.maximum(own, 1e-12), 1.0)
    new_st = np.where(own > 1e-12, w_st / np.maximum(own, 1e-12), 0.0)
    out["w_motion"] = [float(x) for x in new_mot]
    out["w_static"] = [float(x) for x in new_st]
    out["w_content"] = [0.0] * horizon
    out["gamma_c"] = 0.0
    out["gamma_u"] = 0.0
    return out


def no_static_params_b2(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return parameter dict for `ablate_no_static` removing H3/H3_damped static anchor."""
    out = dict(params)
    if _is_h2c_params(out):
        return out
    horizon = len(out["w_motion"])
    w_mot = np.asarray(out["w_motion"], dtype=np.float64)
    w_st = np.asarray(out.get("w_static", np.zeros(horizon, dtype=np.float64)), dtype=np.float64)
    out["eta_max"] = 0.0
    out["w_motion"] = [float(x) for x in (w_mot + w_st)]
    out["w_static"] = [0.0] * horizon
    return out


def global_sal_params_b2(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return parameter dict for `ablate_global_sal` setting `kappa_loc = 0` on H2b."""
    out = dict(params)
    out["kappa_loc"] = 0.0
    if not _is_h2c_params(out):
        out["sal_mode"] = "sal_power"
    return out


def no_ugate_params_b2(params: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(params)
    out["gamma_u"] = 0.0
    return out


def no_conc_params_b2(params: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(params)
    out["gamma_c"] = 0.0
    return out


# ---------------------------------------------------------------------------
# Exact Vectorized Scalar Error-Table Evaluators (Dot/Cross Reduction on S^2)
# ---------------------------------------------------------------------------


def _precompute_2way_pair_stats(
    m_xyz: np.ndarray,
    s_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    *,
    geom: str = "chordal",
) -> dict[str, Any]:
    """Precompute exact scalar dot/cross invariants for fast `(N, H)` 2-way sweep."""
    m_u = _as_unit_preserving_exact(m_xyz)
    s_u = _as_unit_preserving_exact(s_xyz)
    g_u = _as_unit_preserving_exact(gt_xyz)

    mg = np.cross(m_u, g_u)
    sg = np.cross(s_u, g_u)
    stats: dict[str, Any] = {
        "geom": geom,
        "u": np.sum(m_u * g_u, axis=-1),
        "v": np.sum(s_u * g_u, axis=-1),
        "c": np.clip(np.sum(m_u * s_u, axis=-1), -1.0, 1.0),
        "na2": np.sum(mg * mg, axis=-1),
        "nb2": np.sum(sg * sg, axis=-1),
        "nab": np.sum(mg * sg, axis=-1),
    }
    if geom == "slerp":
        cross_sm = np.linalg.norm(np.cross(s_u, m_u), axis=-1)
        omega = np.arctan2(cross_sm, stats["c"])
        linear = (omega < 1e-4) | (omega > np.pi - 1e-4)
        stats["omega"] = omega
        stats["linear"] = linear
        stats["sin_om"] = np.where(linear, 1.0, np.sin(omega))
    return stats


def _eval_2way_errs_from_stats(stats: Mapping[str, Any], w_arr: np.ndarray) -> np.ndarray:
    """Evaluate exact orthodromic distance `(...,)` for weights `w_arr` broadcastable to `stats['u']`."""
    u = stats["u"]
    v = stats["v"]
    c = stats["c"]
    na2 = stats["na2"]
    nb2 = stats["nb2"]
    nab = stats["nab"]

    if stats["geom"] == "chordal":
        wa = w_arr
        wb = 1.0 - w_arr
        fb_dot, fb_cross2 = u, na2
    else:
        omega = stats["omega"]
        linear = stats["linear"]
        sin_om = stats["sin_om"]
        wa = np.where(linear, w_arr, np.sin(w_arr * omega) / sin_om)
        wb = np.where(linear, 1.0 - w_arr, np.sin((1.0 - w_arr) * omega) / sin_om)
        fb_dot, fb_cross2 = v, nb2  # slerp_unit(s, m, w) falls back to first arg `s`

    norm2 = wa * wa + wb * wb + 2.0 * wa * wb * c
    bad = norm2 < 1e-16
    norm = np.sqrt(np.maximum(norm2, 1e-32))
    dot_pg = np.where(bad, fb_dot, (wa * u + wb * v) / norm)
    cross2_pg = np.where(
        bad,
        fb_cross2,
        np.maximum(wa * wa * na2 + wb * wb * nb2 + 2.0 * wa * wb * nab, 0.0) / np.maximum(norm2, 1e-32),
    )
    errs = np.arctan2(np.sqrt(cross2_pg), np.clip(dot_pg, -1.0, 1.0))

    # Match exact endpoints bit-for-bit.
    w_ge1 = w_arr >= 1.0
    if np.any(w_ge1):
        err_m = np.arctan2(np.sqrt(np.maximum(na2, 0.0)), np.clip(u, -1.0, 1.0))
        errs = np.where(w_ge1, err_m, errs)
    w_le0 = w_arr <= 0.0
    if np.any(w_le0):
        err_s = np.arctan2(np.sqrt(np.maximum(nb2, 0.0)), np.clip(v, -1.0, 1.0))
        errs = np.where(w_le0, err_s, errs)
    return errs


def _group_video_indices(video_ids: Sequence[str]) -> tuple[list[str], list[np.ndarray], np.ndarray]:
    groups: dict[str, list[int]] = {}
    for idx, vid in enumerate(video_ids):
        groups.setdefault(str(vid), []).append(idx)
    vid_list = sorted(groups)
    idx_arrays = [np.asarray(groups[v], dtype=np.int64) for v in vid_list]
    counts = np.asarray([len(a) for a in idx_arrays], dtype=np.int64)
    return vid_list, idx_arrays, counts


def _eval_2way_table_by_video(
    m_xyz: np.ndarray,
    s_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    video_ids: Sequence[str],
    *,
    weight_grid: Sequence[float] = H0_WEIGHT_GRID,
    geom: str = "chordal",
) -> dict[str, Any]:
    """Compute per-video error sum table `(V, H, K)` for 2-way weights on `weight_grid`."""
    stats = _precompute_2way_pair_stats(m_xyz, s_xyz, gt_xyz, geom=geom)
    vid_list, idx_arrays, counts = _group_video_indices(video_ids)
    horizon = gt_xyz.shape[1]
    n_k = len(weight_grid)
    vid_sum = np.empty((len(vid_list), horizon, n_k), dtype=np.float64)
    for k_idx, w in enumerate(weight_grid):
        errs = _eval_2way_errs_from_stats(stats, np.asarray(float(w), dtype=np.float64))
        for v_i, v_idx in enumerate(idx_arrays):
            vid_sum[v_i, :, k_idx] = np.sum(errs[v_idx], axis=0)
    return {
        "videos": vid_list,
        "counts": counts,
        "n_origins": int(gt_xyz.shape[0]),
        "vid_sum": vid_sum,
        "stats": stats,
    }


def _eval_h1a_table_by_video(
    stats: Mapping[str, Any],
    video_ids: Sequence[str],
    w_curves: np.ndarray,  # (C, H)
    *,
    chunk_configs: int = 80,
) -> dict[str, Any]:
    """Compute `(V, C)` mean error sums and `(C,)` 1s error sums for all H1a curves cleanly."""
    vid_list, idx_arrays, counts = _group_video_indices(video_ids)
    n_v = len(vid_list)
    n_c, horizon = w_curves.shape
    vid_sum_all = np.empty((n_v, n_c), dtype=np.float64)
    sum_1s = np.empty(n_c, dtype=np.float64)
    sum_5s = np.empty(n_c, dtype=np.float64)

    # Evaluate horizon by horizon to keep peak temporary memory tiny (< 15 MB).
    vid_acc = np.zeros((n_v, n_c), dtype=np.float64)
    for h in range(horizon):
        st_h = {
            k: (val[:, h : h + 1] if isinstance(val, np.ndarray) and val.ndim == 2 else val)
            for k, val in stats.items()
        }
        for c0 in range(0, n_c, chunk_configs):
            c1 = min(n_c, c0 + chunk_configs)
            w_sub = w_curves[c0:c1, h][None, :]  # (1, cc)
            errs = _eval_2way_errs_from_stats(st_h, w_sub)  # (N, cc)
            if h == 4:
                sum_1s[c0:c1] = np.sum(errs, axis=0)
            if h == 24:
                sum_5s[c0:c1] = np.sum(errs, axis=0)
            for v_i, v_idx in enumerate(idx_arrays):
                vid_acc[v_i, c0:c1] += np.sum(errs[v_idx], axis=0)

    vid_sum_all[:] = vid_acc
    n_orig = int(stats["u"].shape[0])
    return {
        "videos": vid_list,
        "counts": counts,
        "n_origins": n_orig,
        "vid_sum_all": vid_sum_all,  # sum over h=0..24 and origins in video v
        "err_1s": sum_1s / float(n_orig),
        "err_5s": sum_5s / float(n_orig),
    }


def _eval_3way_simplex_table_by_video(
    m_xyz: np.ndarray,
    p0_xyz: np.ndarray,
    s_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    video_ids: Sequence[str],
    *,
    simplex_weights: Sequence[tuple[float, float, float]] = H3_SIMPLEX_WEIGHTS,
) -> dict[str, Any]:
    """Compute per-video `(V, H, 231)` error sum table for H3 3-anchor simplex."""
    m_u = _as_unit_preserving_exact(m_xyz)
    p0_u = _broadcast_static_anchor(p0_xyz, m_u.shape)
    s_u = _as_unit_preserving_exact(s_xyz)
    g_u = _as_unit_preserving_exact(gt_xyz)

    d_mp = np.sum(m_u * p0_u, axis=-1)
    d_ms = np.sum(m_u * s_u, axis=-1)
    d_ps = np.sum(p0_u * s_u, axis=-1)
    mg_d = np.sum(m_u * g_u, axis=-1)
    pg_d = np.sum(p0_u * g_u, axis=-1)
    sg_d = np.sum(s_u * g_u, axis=-1)

    cm = np.cross(m_u, g_u)
    cp = np.cross(p0_u, g_u)
    cs = np.cross(s_u, g_u)
    xmm = np.sum(cm * cm, axis=-1)
    xpp = np.sum(cp * cp, axis=-1)
    xss = np.sum(cs * cs, axis=-1)
    xmp = np.sum(cm * cp, axis=-1)
    xms = np.sum(cm * cs, axis=-1)
    xps = np.sum(cp * cs, axis=-1)

    w_arr = np.asarray(simplex_weights, dtype=np.float64)  # (K, 3)
    wm = w_arr[:, 0][None, :]
    wp = w_arr[:, 1][None, :]
    ws = w_arr[:, 2][None, :]

    vid_list, idx_arrays, counts = _group_video_indices(video_ids)
    horizon = gt_xyz.shape[1]
    n_k = len(simplex_weights)
    vid_sum = np.empty((len(vid_list), horizon, n_k), dtype=np.float64)

    for h in range(horizon):
        norm2 = (
            wm * wm
            + wp * wp
            + ws * ws
            + 2.0 * wm * wp * d_mp[:, h : h + 1]
            + 2.0 * wm * ws * d_ms[:, h : h + 1]
            + 2.0 * wp * ws * d_ps[:, h : h + 1]
        )
        bad = norm2 < 1e-16
        norm = np.sqrt(np.maximum(norm2, 1e-32))
        dot_vg = np.where(
            bad,
            mg_d[:, h : h + 1],
            (wm * mg_d[:, h : h + 1] + wp * pg_d[:, h : h + 1] + ws * sg_d[:, h : h + 1]) / norm,
        )
        cross2_vg = np.where(
            bad,
            xmm[:, h : h + 1],
            np.maximum(
                wm * wm * xmm[:, h : h + 1]
                + wp * wp * xpp[:, h : h + 1]
                + ws * ws * xss[:, h : h + 1]
                + 2.0 * wm * wp * xmp[:, h : h + 1]
                + 2.0 * wm * ws * xms[:, h : h + 1]
                + 2.0 * wp * ws * xps[:, h : h + 1],
                0.0,
            )
            / np.maximum(norm2, 1e-32),
        )
        errs_h = np.arctan2(np.sqrt(cross2_vg), np.clip(dot_vg, -1.0, 1.0))
        for v_i, v_idx in enumerate(idx_arrays):
            vid_sum[v_i, h, :] = np.sum(errs_h[v_idx], axis=0)

    return {
        "videos": vid_list,
        "counts": counts,
        "n_origins": int(gt_xyz.shape[0]),
        "vid_sum": vid_sum,
    }


def _eval_h2_sphere_sweep_dataset(
    *,
    pred_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    sal_seq_by_pair: Mapping[tuple[str, str], np.ndarray],
    pair_keys: Sequence[tuple[str, str]],
    origin_indices: np.ndarray,
    video_ids: Sequence[str],
    q_u: np.ndarray,
    s_beta_h2c_by_beta: Mapping[float, np.ndarray],
    beta_h2b_grid: Sequence[float] = H2B_BETA_GRID,
    kappa_h2b_grid: Sequence[float] = H2B_KAPPA_LOC_GRID,
    beta_h2c_grid: Sequence[float] = H2C_BETA_GRID,
    kappa_h2c_grid: Sequence[float] = H2C_KAPPA_GRID,
    weight_grid: Sequence[float] = H0_WEIGHT_GRID,
    chunk_origins: int = 128,
) -> dict[str, Any]:
    """Single chunked pass over `2048`-pt sphere evaluating all H2b & H2c configs."""
    n_origins, horizon, _ = pred_xyz.shape
    n_q = q_u.shape[0]
    q_aug = np.column_stack([q_u, np.ones(n_q, dtype=np.float64)])
    m_all = _as_unit_preserving_exact(pred_xyz)
    gt_all = _as_unit_preserving_exact(gt_xyz)

    vid_list, idx_arrays, counts = _group_video_indices(video_ids)
    vid_of_origin = np.empty(n_origins, dtype=np.int64)
    for v_i, idx_arr in enumerate(idx_arrays):
        vid_of_origin[idx_arr] = v_i
    n_v = len(vid_list)

    h2b_betas = [float(b) for b in beta_h2b_grid]
    h2b_kappas = [float(k) for k in kappa_h2b_grid]
    h2c_betas = [float(b) for b in beta_h2c_grid]
    h2c_kappas = [float(k) for k in kappa_h2c_grid]
    finite_kappas = sorted({*h2b_kappas, *(k for k in h2c_kappas if not math.isinf(k))})
    all_betas = sorted({*h2b_betas, *h2c_betas})

    h2b_idx_map = {(b, k): (bi, ki) for bi, b in enumerate(h2b_betas) for ki, k in enumerate(h2b_kappas)}
    h2c_idx_map = {(b, k): (bi, ki) for bi, b in enumerate(h2c_betas) for ki, k in enumerate(h2c_kappas)}

    vid_sum_h2b = np.zeros((n_v, len(h2b_betas), len(h2b_kappas), horizon, len(weight_grid)), dtype=np.float64)
    vid_sum_h2c = np.zeros((n_v, len(h2c_betas), len(h2c_kappas), horizon), dtype=np.float64)
    sum_d_pm_h2c = np.zeros((len(h2c_betas), len(h2c_kappas), horizon), dtype=np.float64)
    sum_d_ps_h2c = np.zeros((len(h2c_betas), len(h2c_kappas), horizon), dtype=np.float64)

    # Pre-handle kappa == inf for H2c directly (`pred = m_all`).
    err_inf = orthodromic_distance_rad(m_all, gt_all)
    for ki, kf in enumerate(h2c_kappas):
        if math.isinf(kf):
            for bi, bf in enumerate(h2c_betas):
                for v_i, idx_arr in enumerate(idx_arrays):
                    vid_sum_h2c[v_i, bi, ki, :] = np.sum(err_inf[idx_arr], axis=0)
                sum_d_ps_h2c[bi, ki, :] = np.sum(
                    orthodromic_distance_rad(m_all, s_beta_h2c_by_beta[bf]), axis=0
                )

    for start in range(0, n_origins, chunk_origins):
        end = min(n_origins, start + chunk_origins)
        n_c = end - start
        m_c = m_all[start:end].reshape(-1, 3)
        gt_c = gt_all[start:end]
        v_ids_c = vid_of_origin[start:end]

        sal_c = _extract_future_sal_chunk(
            sal_seq_by_pair=sal_seq_by_pair,
            pair_keys=pair_keys,
            origin_indices=origin_indices,
            start=start,
            end=end,
            horizon=horizon,
            n_q=n_q,
        )
        log_sal_c = np.log(normalize_saliency_distribution(sal_c).reshape(-1, n_q) + VMF_SAL_FLOOR)
        log_sal_c_diff = log_sal_c - np.max(log_sal_c, axis=-1, keepdims=True)
        b_cache = {bf: np.exp(bf * log_sal_c_diff) for bf in all_betas}

        dots = m_c @ q_u.T
        dots_diff = dots - np.max(dots, axis=-1, keepdims=True)
        w_buf = np.empty_like(dots)

        for kf in finite_kappas:
            a_mat = np.exp(kf * dots_diff) if kf != 0.0 else np.ones_like(dots)
            for bf in all_betas:
                np.multiply(a_mat, b_cache[bf], out=w_buf)
                rz = w_buf @ q_aug
                r_post = rz[:, :3]
                z = rz[:, 3]
                norms = np.linalg.norm(r_post, axis=-1)
                bad = (~np.all(np.isfinite(r_post), axis=-1)) | (norms < 1e-8 * np.maximum(z, 1e-12)) | (norms < 1e-12)
                anchor_flat = r_post / np.maximum(norms[..., None], 1e-12)
                if np.any(bad):
                    ell_bad = kf * dots[bad] + bf * log_sal_c[bad]
                    anchor_flat[bad] = q_u[np.argmax(ell_bad, axis=-1)]
                anchor_c = normalize_xyz(anchor_flat).reshape(n_c, horizon, 3)

                if (bf, kf) in h2c_idx_map:
                    bi_c, ki_c = h2c_idx_map[(bf, kf)]
                    errs_c = orthodromic_distance_rad(anchor_c, gt_c)
                    d_pm = orthodromic_distance_rad(anchor_c, m_all[start:end])
                    d_ps = orthodromic_distance_rad(anchor_c, s_beta_h2c_by_beta[bf][start:end])
                    sum_d_pm_h2c[bi_c, ki_c, :] += np.sum(d_pm, axis=0)
                    sum_d_ps_h2c[bi_c, ki_c, :] += np.sum(d_ps, axis=0)
                    np.add.at(vid_sum_h2c[:, bi_c, ki_c, :], v_ids_c, errs_c)

                if (bf, kf) in h2b_idx_map:
                    bi_b, ki_b = h2b_idx_map[(bf, kf)]
                    st = _precompute_2way_pair_stats(m_all[start:end], anchor_c, gt_c, geom="chordal")
                    for w_idx, w in enumerate(weight_grid):
                        errs_w = _eval_2way_errs_from_stats(st, np.asarray(float(w), dtype=np.float64))
                        np.add.at(vid_sum_h2b[:, bi_b, ki_b, :, w_idx], v_ids_c, errs_w)

    return {
        "videos": vid_list,
        "counts": counts,
        "n_origins": int(n_origins),
        "h2b_betas": h2b_betas,
        "h2b_kappas": h2b_kappas,
        "h2c_betas": h2c_betas,
        "h2c_kappas": h2c_kappas,
        "vid_sum_h2b": vid_sum_h2b,
        "vid_sum_h2c": vid_sum_h2c,
        "sum_d_pm_h2c": sum_d_pm_h2c,
        "sum_d_ps_h2c": sum_d_ps_h2c,
    }


# ---------------------------------------------------------------------------
# Optimization Solvers (H0 Tie-Break, Viterbi DP H1b, H3 Simplex, LOVO-CV)
# ---------------------------------------------------------------------------


def select_h0_from_error_table(
    e_hk: np.ndarray,
    weight_grid: Sequence[float] = H0_WEIGHT_GRID,
    tie_tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Select per-horizon argmin breaking ties within `tie_tol` toward larger weight."""
    horizon, n_k = e_hk.shape
    grid_arr = np.asarray(weight_grid, dtype=np.float64)
    if grid_arr.shape != (n_k,):
        raise ValueError(f"Expected grid len {n_k}, got {grid_arr.shape}")
    idx_out = np.empty(horizon, dtype=np.int64)
    for h in range(horizon):
        row = e_hk[h]
        min_e = float(np.min(row))
        tied = np.where(row <= min_e + tie_tol)[0]
        idx_out[h] = int(tied[np.argmax(grid_arr[tied])])
    return idx_out, grid_arr[idx_out]


def select_h3_from_error_table(
    e_hk: np.ndarray,
    simplex_weights: Sequence[tuple[float, float, float]] = H3_SIMPLEX_WEIGHTS,
    tie_tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Select per-horizon H3 simplex weights breaking ties toward larger `w_mot` then larger `w_st`."""
    horizon, n_k = e_hk.shape
    w_arr = np.asarray(simplex_weights, dtype=np.float64)
    if w_arr.shape != (n_k, 3):
        raise ValueError(f"Expected simplex shape ({n_k}, 3), got {w_arr.shape}")
    idx_out = np.empty(horizon, dtype=np.int64)
    for h in range(horizon):
        row = e_hk[h]
        min_e = float(np.min(row))
        tied = np.where(row <= min_e + tie_tol)[0]
        best_i = max(tied.tolist(), key=lambda i: (float(w_arr[i, 0]), float(w_arr[i, 1])))
        idx_out[h] = int(best_i)
    return idx_out, w_arr[idx_out]


def solve_monotone_dp(
    e_hk: np.ndarray,
    values_grid: Sequence[float] | np.ndarray,
    *,
    lambda_tv: float = 0.0,
    tv_coords: Sequence[float] | np.ndarray | None = None,
    tie_tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Viterbi DP for non-increasing schedule `v_0 >= v_1 >= ... >= v_{H-1}` with TV penalty."""
    horizon, n_k = e_hk.shape
    vals = np.asarray(values_grid, dtype=np.float64)
    if vals.shape != (n_k,):
        raise ValueError(f"Expected values_grid len {n_k}, got {vals.shape}")
    if not np.all(np.diff(vals) >= 0.0):
        raise ValueError("values_grid must be sorted ascending")
    tv_v = vals if tv_coords is None else np.asarray(tv_coords, dtype=np.float64)

    dp = np.empty((horizon, n_k), dtype=np.float64)
    back = np.full((horizon, n_k), -1, dtype=np.int64)
    dp[0, :] = e_hk[0, :] / float(horizon)

    diff_mat = tv_v[:, None] - tv_v[None, :]  # j (prev) minus k (curr)
    pen_mat = float(lambda_tv) * (diff_mat * diff_mat)

    for h in range(1, horizon):
        step_cost = e_hk[h, :] / float(horizon)
        for k in range(n_k):
            cand = dp[h - 1, k:] + pen_mat[k:, k]
            min_c = float(np.min(cand))
            tied_j = np.where(cand <= min_c + tie_tol)[0] + k
            best_j = int(tied_j[-1])  # prefer larger value (index) on tie
            dp[h, k] = float(cand[best_j - k]) + float(step_cost[k])
            back[h, k] = best_j

    last_row = dp[horizon - 1, :]
    min_last = float(np.min(last_row))
    tied_last = np.where(last_row <= min_last + tie_tol)[0]
    curr = int(tied_last[-1])

    path = np.empty(horizon, dtype=np.int64)
    path[horizon - 1] = curr
    for h in range(horizon - 1, 0, -1):
        curr = int(back[h, curr])
        path[h - 1] = curr
    return path, vals[path]


def _lovo_2way_grid_and_dp(
    vid_sum_by_ds: Mapping[str, np.ndarray],
    counts_by_ds: Mapping[str, np.ndarray],
    scope: str,
    *,
    weight_grid: Sequence[float] = H0_WEIGHT_GRID,
    lambda_tv_grid: Sequence[float] = H1B_LAMBDA_TV_GRID,
) -> dict[str, Any]:
    """Compute within-`val` LOVO-CV `ortho_rad_mean_all` for unconstrained grid (`H0`) and `H1b` DP."""
    datasets = sorted(vid_sum_by_ds)
    n_ds = float(len(datasets))
    tot_sum_by_ds = {ds: np.sum(vid_sum_by_ds[ds], axis=0) for ds in datasets}
    tot_n_by_ds = {ds: int(np.sum(counts_by_ds[ds])) for ds in datasets}
    full_e_by_ds = {ds: tot_sum_by_ds[ds] / float(tot_n_by_ds[ds]) for ds in datasets}
    horizon = next(iter(full_e_by_ds.values())).shape[0]

    lovo_uncons_ds: dict[str, float] = {}
    lovo_dp_ds: dict[float, dict[str, float]] = {float(lam): {} for lam in lambda_tv_grid}
    any_degenerate = False

    for ds in datasets:
        v_sum = vid_sum_by_ds[ds]
        v_cnt = counts_by_ds[ds]
        n_v = len(v_cnt)
        if n_v < 2:
            any_degenerate = True
            idx_u, _ = select_h0_from_error_table(full_e_by_ds[ds], weight_grid=weight_grid)
            lovo_uncons_ds[ds] = float(np.mean(full_e_by_ds[ds][np.arange(horizon), idx_u]))
            for lam in lambda_tv_grid:
                idx_d, _ = solve_monotone_dp(full_e_by_ds[ds], weight_grid, lambda_tv=float(lam))
                lovo_dp_ds[float(lam)][ds] = float(np.mean(full_e_by_ds[ds][np.arange(horizon), idx_d]))
            continue

        other_e_sum = np.zeros_like(full_e_by_ds[ds])
        if scope == "pooled":
            for ods in datasets:
                if ods != ds:
                    other_e_sum += full_e_by_ds[ods]

        err_u_sum = 0.0
        err_dp_sum = {float(lam): 0.0 for lam in lambda_tv_grid}
        h_idx = np.arange(horizon)

        for v_i in range(n_v):
            rem_n = tot_n_by_ds[ds] - int(v_cnt[v_i])
            e_ds_minus = (tot_sum_by_ds[ds] - v_sum[v_i]) / float(rem_n)
            e_train = e_ds_minus if scope == "per_dataset" else (e_ds_minus + other_e_sum) / n_ds

            idx_u, _ = select_h0_from_error_table(e_train, weight_grid=weight_grid)
            err_u_sum += float(np.sum(v_sum[v_i, h_idx, idx_u]))

            for lam in lambda_tv_grid:
                lam_f = float(lam)
                idx_d, _ = solve_monotone_dp(e_train, weight_grid, lambda_tv=lam_f)
                err_dp_sum[lam_f] += float(np.sum(v_sum[v_i, h_idx, idx_d]))

        denom = float(tot_n_by_ds[ds] * horizon)
        lovo_uncons_ds[ds] = err_u_sum / denom
        for lam in lambda_tv_grid:
            lovo_dp_ds[float(lam)][ds] = err_dp_sum[float(lam)] / denom

    best_lam = min(
        [float(l) for l in lambda_tv_grid],
        key=lambda l: (float(np.mean(list(lovo_dp_ds[l].values()))), l),
    )
    return {
        "lovo_uncons_by_ds": lovo_uncons_ds,
        "lovo_uncons_macro": float(np.mean(list(lovo_uncons_ds.values()))),
        "lovo_dp_by_lambda_and_ds": lovo_dp_ds,
        "best_lambda_tv": best_lam,
        "lovo_dp_by_ds": lovo_dp_ds[best_lam],
        "lovo_dp_macro": float(np.mean(list(lovo_dp_ds[best_lam].values()))),
        "lovo_degenerate": any_degenerate,
    }


def _build_h1a_grid() -> tuple[list[dict[str, float]], np.ndarray]:
    configs: list[dict[str, float]] = []
    curves: list[np.ndarray] = []
    for w_inf in H1A_W_INF_GRID:
        for tau in H1A_TAU_GRID:
            for p in H1A_P_GRID:
                configs.append({"w_inf": float(w_inf), "tau": float(tau), "p": float(p)})
                curves.append(weibull_horizon_weights(w_inf, tau, p))
    return configs, np.stack(curves, axis=0)


def _calibrate_h1a_on_pair_arrays(
    *,
    scope: str,
    datasets: Sequence[str],
    m_by_ds: Mapping[str, np.ndarray],
    s_by_ds: Mapping[str, np.ndarray],
    gt_by_ds: Mapping[str, np.ndarray],
    vids_by_ds: Mapping[str, Sequence[str]],
    s1_1s_by_ds: Mapping[str, float],
    stats_by_ds_geom: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Calibrate H1a (`w_inf, tau, p, geom`) + within-val LOVO-CV across chordal and slerp."""
    configs, w_curves = _build_h1a_grid()
    n_c, horizon = w_curves.shape
    geom_tables: dict[str, dict[str, dict[str, Any]]] = {}

    for geom in H1A_GEOM_MODES:
        geom_tables[geom] = {}
        for ds in datasets:
            if stats_by_ds_geom is not None and (ds, geom) in stats_by_ds_geom:
                st = stats_by_ds_geom[(ds, geom)]
            else:
                st = _precompute_2way_pair_stats(m_by_ds[ds], s_by_ds[ds], gt_by_ds[ds], geom=geom)
            geom_tables[geom][ds] = _eval_h1a_table_by_video(st, vids_by_ds[ds], w_curves)

    # Full-val selection per scope, plus LOVO-CV.
    if scope == "pooled":
        best_choice: dict[str, Any] | None = None
        all_rows: list[dict[str, Any]] = []
        for geom in H1A_GEOM_MODES:
            mean_all_by_ds = {
                ds: np.sum(geom_tables[geom][ds]["vid_sum_all"], axis=0)
                / float(geom_tables[geom][ds]["n_origins"] * horizon)
                for ds in datasets
            }
            macro_all = np.mean([mean_all_by_ds[ds] for ds in datasets], axis=0)
            macro_5s = np.mean([geom_tables[geom][ds]["err_5s"] for ds in datasets], axis=0)
            feasible = np.ones(n_c, dtype=bool)
            for ds in datasets:
                feasible &= geom_tables[geom][ds]["err_1s"] <= float(s1_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD
            guard_violated = not bool(np.any(feasible))
            cand_indices = np.where(feasible)[0] if not guard_violated else np.arange(n_c)
            best_idx = int(
                min(
                    cand_indices.tolist(),
                    key=lambda idx: (
                        round(float(macro_all[idx]), 12),
                        round(float(macro_5s[idx]), 12),
                        -configs[idx]["w_inf"],
                        -configs[idx]["tau"],
                        configs[idx]["p"],
                    ),
                )
            )
            all_rows.append(
                {
                    "geom": geom,
                    "idx": best_idx,
                    "macro_all": float(macro_all[best_idx]),
                    "macro_5s": float(macro_5s[best_idx]),
                    "guard_violated": guard_violated,
                }
            )
        winner_g = min(
            all_rows,
            key=lambda r: (
                0 if not r["guard_violated"] else 1,
                round(r["macro_all"], 12),
                round(r["macro_5s"], 12),
                0 if r["geom"] == "chordal" else 1,
            ),
        )
        g_star = winner_g["geom"]
        c_star = winner_g["idx"]
        cfg_star = configs[c_star]
        w_star = w_curves[c_star]

        # LOVO-CV for pooled H1a (over full 400 x 2 configs).
        lovo_by_ds: dict[str, float] = {}
        any_deg = False
        for ds in datasets:
            tab = geom_tables[g_star][ds]
            v_cnt = tab["counts"]
            if len(v_cnt) < 2:
                any_deg = True
                lovo_by_ds[ds] = float(
                    np.sum(tab["vid_sum_all"][:, c_star]) / float(tab["n_origins"] * horizon)
                )
                continue
            other_macro_sum = {
                geom: sum(
                    np.sum(geom_tables[geom][ods]["vid_sum_all"], axis=0)
                    / float(geom_tables[geom][ods]["n_origins"] * horizon)
                    for ods in datasets
                    if ods != ds
                )
                for geom in H1A_GEOM_MODES
            }
            fold_err_sum = 0.0
            for v_i in range(len(v_cnt)):
                rem_n = tab["n_origins"] - int(v_cnt[v_i])
                best_fold = None
                for geom in H1A_GEOM_MODES:
                    t_g = geom_tables[geom][ds]
                    tot_g = np.sum(t_g["vid_sum_all"], axis=0)
                    e_ds_m = (tot_g - t_g["vid_sum_all"][v_i]) / float(rem_n * horizon)
                    e_tr = (e_ds_m + other_macro_sum[geom]) / float(len(datasets))
                    idx_f = int(np.argmin(e_tr))
                    val_f = float(e_tr[idx_f])
                    if best_fold is None or val_f < best_fold[0] - 1e-12:
                        best_fold = (val_f, geom, idx_f)
                assert best_fold is not None
                _, g_f, i_f = best_fold
                fold_err_sum += float(geom_tables[g_f][ds]["vid_sum_all"][v_i, i_f])
            lovo_by_ds[ds] = fold_err_sum / float(tab["n_origins"] * horizon)

        per_ds_out = {
            ds: {
                "geom": g_star,
                "w_inf": cfg_star["w_inf"],
                "tau": cfg_star["tau"],
                "p": cfg_star["p"],
                "w_motion": [float(x) for x in w_star],
                "ortho_1s": float(geom_tables[g_star][ds]["err_1s"][c_star]),
                "ortho_5s": float(geom_tables[g_star][ds]["err_5s"][c_star]),
                "ortho_mean_all": float(
                    np.sum(geom_tables[g_star][ds]["vid_sum_all"][:, c_star])
                    / float(geom_tables[g_star][ds]["n_origins"] * horizon)
                ),
            }
            for ds in datasets
        }
        best_choice = {
            "per_ds": per_ds_out,
            "guard_violated": bool(winner_g["guard_violated"]),
            "macro_mean_all": float(np.mean([per_ds_out[ds]["ortho_mean_all"] for ds in datasets])),
            "macro_5s": float(np.mean([per_ds_out[ds]["ortho_5s"] for ds in datasets])),
            "lovo_by_ds": lovo_by_ds,
            "lovo_macro": float(np.mean(list(lovo_by_ds.values()))),
            "lovo_degenerate": any_deg,
        }
        return best_choice

    # per_dataset scope
    per_ds_out: dict[str, Any] = {}
    lovo_by_ds: dict[str, float] = {}
    guard_viol_any = False
    any_deg = False

    for ds in datasets:
        best_g_ds: dict[str, Any] | None = None
        for geom in H1A_GEOM_MODES:
            tab = geom_tables[geom][ds]
            mean_all = np.sum(tab["vid_sum_all"], axis=0) / float(tab["n_origins"] * horizon)
            feasible = tab["err_1s"] <= float(s1_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD
            g_viol = not bool(np.any(feasible))
            cand_indices = np.where(feasible)[0] if not g_viol else np.arange(n_c)
            idx_star = int(
                min(
                    cand_indices.tolist(),
                    key=lambda idx: (
                        round(float(mean_all[idx]), 12),
                        round(float(tab["err_5s"][idx]), 12),
                        -configs[idx]["w_inf"],
                        -configs[idx]["tau"],
                        configs[idx]["p"],
                    ),
                )
            )
            row = {
                "geom": geom,
                "idx": idx_star,
                "mean_all": float(mean_all[idx_star]),
                "err_5s": float(tab["err_5s"][idx_star]),
                "err_1s": float(tab["err_1s"][idx_star]),
                "guard_violated": g_viol,
            }
            if best_g_ds is None:
                best_g_ds = row
            else:
                key_r = (0 if not row["guard_violated"] else 1, round(row["mean_all"], 12), round(row["err_5s"], 12), 0 if geom == "chordal" else 1)
                key_b = (0 if not best_g_ds["guard_violated"] else 1, round(best_g_ds["mean_all"], 12), round(best_g_ds["err_5s"], 12), 0 if best_g_ds["geom"] == "chordal" else 1)
                if key_r < key_b:
                    best_g_ds = row

        assert best_g_ds is not None
        if best_g_ds["guard_violated"]:
            guard_viol_any = True
        g_star = best_g_ds["geom"]
        c_star = best_g_ds["idx"]
        cfg_star = configs[c_star]
        w_star = w_curves[c_star]
        per_ds_out[ds] = {
            "geom": g_star,
            "w_inf": cfg_star["w_inf"],
            "tau": cfg_star["tau"],
            "p": cfg_star["p"],
            "w_motion": [float(x) for x in w_star],
            "ortho_1s": float(best_g_ds["err_1s"]),
            "ortho_5s": float(best_g_ds["err_5s"]),
            "ortho_mean_all": float(best_g_ds["mean_all"]),
        }

        v_cnt = geom_tables[g_star][ds]["counts"]
        if len(v_cnt) < 2:
            any_deg = True
            lovo_by_ds[ds] = float(best_g_ds["mean_all"])
        else:
            fold_err_sum = 0.0
            for v_i in range(len(v_cnt)):
                rem_n = geom_tables[g_star][ds]["n_origins"] - int(v_cnt[v_i])
                best_fold = None
                for geom in H1A_GEOM_MODES:
                    t_g = geom_tables[geom][ds]
                    tot_g = np.sum(t_g["vid_sum_all"], axis=0)
                    e_tr = (tot_g - t_g["vid_sum_all"][v_i]) / float(rem_n * horizon)
                    idx_f = int(np.argmin(e_tr))
                    val_f = float(e_tr[idx_f])
                    if best_fold is None or val_f < best_fold[0] - 1e-12:
                        best_fold = (val_f, geom, idx_f)
                assert best_fold is not None
                _, g_f, i_f = best_fold
                fold_err_sum += float(geom_tables[g_f][ds]["vid_sum_all"][v_i, i_f])
            lovo_by_ds[ds] = fold_err_sum / float(geom_tables[g_star][ds]["n_origins"] * horizon)

    return {
        "per_ds": per_ds_out,
        "guard_violated": guard_viol_any,
        "macro_mean_all": float(np.mean([per_ds_out[ds]["ortho_mean_all"] for ds in datasets])),
        "macro_5s": float(np.mean([per_ds_out[ds]["ortho_5s"] for ds in datasets])),
        "lovo_by_ds": lovo_by_ds,
        "lovo_macro": float(np.mean(list(lovo_by_ds.values()))),
        "lovo_degenerate": any_deg,
    }


def _select_2way_full_from_table(
    *,
    scope: str,
    datasets: Sequence[str],
    vid_sum_by_ds: Mapping[str, np.ndarray],
    counts_by_ds: Mapping[str, np.ndarray],
    s1_1s_by_ds: Mapping[str, float],
    weight_grid: Sequence[float] = H0_WEIGHT_GRID,
) -> dict[str, Any]:
    """Select unconstrained H0 weights and run H1b monotone DP + LOVO-CV from 2-way tables."""
    horizon = next(iter(vid_sum_by_ds.values())).shape[1]
    e_by_ds = {
        ds: np.sum(vid_sum_by_ds[ds], axis=0) / float(np.sum(counts_by_ds[ds])) for ds in datasets
    }
    lovo_info = _lovo_2way_grid_and_dp(vid_sum_by_ds, counts_by_ds, scope, weight_grid=weight_grid)
    best_lam = lovo_info["best_lambda_tv"]
    h_idx = np.arange(horizon)

    def _pack_from_e(e_mat: np.ndarray, idx_vec: np.ndarray, w_vec: np.ndarray, s1_1s: float) -> dict[str, Any]:
        e_h = e_mat[h_idx, idx_vec]
        o1 = float(e_h[4])
        return {
            "w_idx": idx_vec,
            "w_motion": [float(x) for x in w_vec],
            "ortho_1s": o1,
            "ortho_5s": float(e_h[24]),
            "ortho_mean_all": float(np.mean(e_h)),
            "guard_violated": o1 > float(s1_1s) + SHORT_HORIZON_GUARD_RAD,
        }

    uncons_ds: dict[str, Any] = {}
    dp_ds: dict[str, Any] = {}
    if scope == "pooled":
        e_macro = np.mean([e_by_ds[ds] for ds in datasets], axis=0)
        idx_u, w_u = select_h0_from_error_table(e_macro, weight_grid=weight_grid)
        idx_d, w_d = solve_monotone_dp(e_macro, weight_grid, lambda_tv=best_lam)
        for ds in datasets:
            uncons_ds[ds] = _pack_from_e(e_by_ds[ds], idx_u, w_u, s1_1s_by_ds[ds])
            dp_ds[ds] = _pack_from_e(e_by_ds[ds], idx_d, w_d, s1_1s_by_ds[ds])
    else:
        for ds in datasets:
            idx_u, w_u = select_h0_from_error_table(e_by_ds[ds], weight_grid=weight_grid)
            idx_d, w_d = solve_monotone_dp(e_by_ds[ds], weight_grid, lambda_tv=best_lam)
            uncons_ds[ds] = _pack_from_e(e_by_ds[ds], idx_u, w_u, s1_1s_by_ds[ds])
            dp_ds[ds] = _pack_from_e(e_by_ds[ds], idx_d, w_d, s1_1s_by_ds[ds])

    return {
        "unconstrained": {
            "per_ds": uncons_ds,
            "guard_violated": any(v["guard_violated"] for v in uncons_ds.values()),
            "macro_mean_all": float(np.mean([v["ortho_mean_all"] for v in uncons_ds.values()])),
            "macro_5s": float(np.mean([v["ortho_5s"] for v in uncons_ds.values()])),
            "lovo_by_ds": lovo_info["lovo_uncons_by_ds"],
            "lovo_macro": lovo_info["lovo_uncons_macro"],
        },
        "monotone_dp": {
            "lambda_tv": best_lam,
            "per_ds": dp_ds,
            "guard_violated": any(v["guard_violated"] for v in dp_ds.values()),
            "macro_mean_all": float(np.mean([v["ortho_mean_all"] for v in dp_ds.values()])),
            "macro_5s": float(np.mean([v["ortho_5s"] for v in dp_ds.values()])),
            "lovo_by_ds": lovo_info["lovo_dp_by_ds"],
            "lovo_macro": lovo_info["lovo_dp_macro"],
        },
        "lovo_degenerate": lovo_info["lovo_degenerate"],
    }


def _apply_smoothness_postcheck_2way(
    *,
    base_cand: dict[str, Any],
    scope: str,
    datasets: Sequence[str],
    m_by_ds: Mapping[str, np.ndarray],
    s_by_ds: Mapping[str, np.ndarray],
    gt_by_ds: Mapping[str, np.ndarray],
    vids_by_ds: Mapping[str, Sequence[str]],
    s1_1s_by_ds: Mapping[str, float],
    two_way_sel: Mapping[str, Any],
    cub360_val_by_ds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Check H1a (parametric) and H1b (monotone DP) against unconstrained `w_h` on LOVO-CV."""
    h1a_res = _calibrate_h1a_on_pair_arrays(
        scope=scope,
        datasets=datasets,
        m_by_ds=m_by_ds,
        s_by_ds=s_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        s1_1s_by_ds=s1_1s_by_ds,
    )
    h1b_res = two_way_sel["monotone_dp"]
    unc_res = two_way_sel["unconstrained"]
    lovo_unc = float(unc_res["lovo_macro"])

    def _eligible(res_block: Mapping[str, Any]) -> tuple[bool, str]:
        if res_block["guard_violated"]:
            return False, "1s_guard_violated"
        if float(res_block["lovo_macro"]) >= lovo_unc - 1e-12:
            return False, f"lovo_not_better ({res_block['lovo_macro']:.6f} >= {lovo_unc:.6f})"
        for ds in datasets:
            reg = float(res_block["per_ds"][ds]["ortho_mean_all"]) - float(unc_res["per_ds"][ds]["ortho_mean_all"])
            if reg > MAX_SMOOTH_REGRESSION_RAD:
                return False, f"full_val_regression_{ds} ({reg:+.4f} > +{MAX_SMOOTH_REGRESSION_RAD:.4f})"
            if cub360_val_by_ds is not None and ds in cub360_val_by_ds:
                # Never replace a cub360-passing schedule with one that fails cub360.
                unc_pass = float(unc_res["per_ds"][ds]["ortho_mean_all"]) < float(cub360_val_by_ds[ds])
                sm_pass = float(res_block["per_ds"][ds]["ortho_mean_all"]) < float(cub360_val_by_ds[ds])
                if unc_pass and not sm_pass:
                    return False, f"breaks_cub360_gate_{ds}"
        return True, "retained"

    h1a_ok, h1a_reason = _eligible(h1a_res)
    h1b_ok, h1b_reason = _eligible(h1b_res)

    chosen = "none"
    chosen_block = None
    if h1a_ok and h1b_ok:
        diff = float(h1a_res["lovo_macro"]) - float(h1b_res["lovo_macro"])
        if diff <= SMOOTH_PREFER_PARAM_BAND_RAD:
            chosen = "param"
            chosen_block = h1a_res
        else:
            chosen = "iso"
            chosen_block = h1b_res
    elif h1a_ok:
        chosen = "param"
        chosen_block = h1a_res
    elif h1b_ok:
        chosen = "iso"
        chosen_block = h1b_res

    audit = {
        "lovo_unconstrained_macro": lovo_unc,
        "lovo_h1a_macro": float(h1a_res["lovo_macro"]),
        "h1a_eligible": h1a_ok,
        "h1a_reason": h1a_reason,
        "lovo_h1b_macro": float(h1b_res["lovo_macro"]),
        "h1b_lambda_tv": float(h1b_res["lambda_tv"]),
        "h1b_eligible": h1b_ok,
        "h1b_reason": h1b_reason,
        "selected_smooth_reg": chosen,
    }

    if chosen_block is None:
        out = dict(base_cand)
        out["smooth_audit"] = audit
        return out

    out = dict(base_cand)
    out["smooth_audit"] = audit
    out["lovo_macro"] = float(chosen_block["lovo_macro"])
    out["macro_mean_all"] = float(chosen_block["macro_mean_all"])
    out["macro_5s"] = float(chosen_block["macro_5s"])
    new_params = {}
    new_per_ds = {}
    for ds in datasets:
        p_ds = dict(base_cand["params_by_ds"][ds])
        sm_ds = chosen_block["per_ds"][ds]
        p_ds["w_motion"] = list(sm_ds["w_motion"])
        p_ds["w_content"] = [float(1.0 - w) for w in sm_ds["w_motion"]]
        p_ds["smooth_reg"] = chosen
        if chosen == "param":
            p_ds["geom"] = str(sm_ds["geom"])
            p_ds["w_inf"] = float(sm_ds["w_inf"])
            p_ds["tau"] = float(sm_ds["tau"])
            p_ds["p"] = float(sm_ds["p"])
        else:
            p_ds["lambda_tv"] = float(h1b_res["lambda_tv"])
        if base_cand["candidate_id"] == "H0":
            p_ds["candidate_id"] = "H1a_peak1" if chosen == "param" else "H1b_peak1"
        new_params[ds] = p_ds
        new_per_ds[ds] = {
            "ortho_1s": float(sm_ds["ortho_1s"]),
            "ortho_5s": float(sm_ds["ortho_5s"]),
            "ortho_mean_all": float(sm_ds["ortho_mean_all"]),
        }
    if base_cand["candidate_id"] == "H0":
        out["candidate_id"] = "H1a_peak1" if chosen == "param" else "H1b_peak1"
        out["method_name"] = candidate_method_name(out["candidate_id"])
    out["params_by_ds"] = new_params
    out["per_dataset"] = new_per_ds
    return out


# ---------------------------------------------------------------------------
# Candidate Ladder Calibration & Strict Discard / Tie-Break Selection
# ---------------------------------------------------------------------------


def _evaluate_candidate_h2a(
    *,
    scope: str,
    datasets: Sequence[str],
    dataset_inputs: Mapping[str, Mapping[str, Any]],
    s_beta_by_beta_ds: Mapping[float, Mapping[str, np.ndarray]],
    s1_1s_by_ds: Mapping[str, float],
    h0_cand: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Calibrate H2a over `H2A_BETA_GRID`."""
    best_per_beta: list[dict[str, Any]] = []
    tables_by_beta: dict[float, dict[str, Any]] = {}

    for beta in H2A_BETA_GRID:
        bf = float(beta)
        if math.isinf(bf):
            per_ds_inf = {
                ds: {
                    **h0_cand["per_dataset"][ds],
                    "w_motion": list(h0_cand["params_by_ds"][ds]["w_motion"]),
                    "guard_violated": h0_cand["per_dataset"][ds]["ortho_1s"]
                    > float(s1_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD,
                }
                for ds in datasets
            }
            best_per_beta.append(
                {
                    "beta": bf,
                    "per_ds": per_ds_inf,
                    "guard_violated": bool(h0_cand["guard_violated"]),
                    "macro_mean_all": float(h0_cand["macro_mean_all"]),
                    "macro_5s": float(h0_cand["macro_5s"]),
                    "lovo_macro": float(h0_cand["lovo_macro"]),
                    "lovo_by_ds": dict(h0_cand.get("lovo_by_ds", {ds: h0_cand["lovo_macro"] for ds in datasets})),
                }
            )
            continue

        vid_sum_ds: dict[str, np.ndarray] = {}
        counts_ds: dict[str, np.ndarray] = {}
        for ds in datasets:
            inp = dataset_inputs[ds]
            tab = _eval_2way_table_by_video(
                inp["pred_xyz"], s_beta_by_beta_ds[bf][ds], inp["gt_xyz"], inp["video_ids"]
            )
            vid_sum_ds[ds] = tab["vid_sum"]
            counts_ds[ds] = tab["counts"]
        sel = _select_2way_full_from_table(
            scope=scope, datasets=datasets, vid_sum_by_ds=vid_sum_ds, counts_by_ds=counts_ds, s1_1s_by_ds=s1_1s_by_ds
        )
        tables_by_beta[bf] = sel
        unc = sel["unconstrained"]
        best_per_beta.append(
            {
                "beta": bf,
                "per_ds": unc["per_ds"],
                "guard_violated": unc["guard_violated"],
                "macro_mean_all": unc["macro_mean_all"],
                "macro_5s": unc["macro_5s"],
                "lovo_macro": unc["lovo_macro"],
                "sel": sel,
            }
        )

    if scope == "pooled":
        feasible = [r for r in best_per_beta if not r["guard_violated"]] or best_per_beta
        win_b = min(
            feasible,
            key=lambda r: (
                round(float(r["macro_mean_all"]), 12),
                round(float(r["macro_5s"]), 12),
                0 if math.isinf(r["beta"]) else 1,
                -float(r["beta"]) if not math.isinf(r["beta"]) else 0.0,
            ),
        )
        beta_by_ds = {ds: float(win_b["beta"]) for ds in datasets}
        per_ds = {
            ds: {
                "ortho_1s": float(win_b["per_ds"][ds]["ortho_1s"]),
                "ortho_5s": float(win_b["per_ds"][ds]["ortho_5s"]),
                "ortho_mean_all": float(win_b["per_ds"][ds]["ortho_mean_all"]),
            }
            for ds in datasets
        }
        w_by_ds = {ds: list(win_b["per_ds"][ds]["w_motion"]) for ds in datasets}
        sel_out = win_b.get("sel")
        guard_viol = bool(win_b["guard_violated"])
        lovo_macro = float(win_b["lovo_macro"])
    else:
        beta_by_ds = {}
        per_ds = {}
        w_by_ds = {}
        lovo_list = []
        guard_viol = False
        for ds in datasets:
            ds_cands = [r for r in best_per_beta if not r["per_ds"][ds]["guard_violated"]] or best_per_beta
            w_ds = min(
                ds_cands,
                key=lambda r: (
                    round(float(r["per_ds"][ds]["ortho_mean_all"]), 12),
                    round(float(r["per_ds"][ds]["ortho_5s"]), 12),
                    0 if math.isinf(r["beta"]) else 1,
                    -float(r["beta"]) if not math.isinf(r["beta"]) else 0.0,
                ),
            )
            beta_by_ds[ds] = float(w_ds["beta"])
            d_info = w_ds["per_ds"][ds]
            if d_info["guard_violated"]:
                guard_viol = True
            per_ds[ds] = {
                "ortho_1s": float(d_info["ortho_1s"]),
                "ortho_5s": float(d_info["ortho_5s"]),
                "ortho_mean_all": float(d_info["ortho_mean_all"]),
            }
            w_by_ds[ds] = list(d_info["w_motion"])
            lovo_list.append(
                float(w_ds["lovo_by_ds"][ds])
                if "sel" not in w_ds
                else float(w_ds["sel"]["unconstrained"]["lovo_by_ds"][ds])
            )
        sel_out = None
        lovo_macro = float(np.mean(lovo_list))

    horizon = dataset_inputs[datasets[0]]["gt_xyz"].shape[1]
    params_by_ds = {
        ds: {
            "candidate_id": "H2a",
            "sal_mode": "peak1" if math.isinf(beta_by_ds[ds]) else "sal_power",
            "beta": format_beta(beta_by_ds[ds]),
            "kappa_loc": 0.0,
            "eta_max": 0.0,
            "tau_eta": 1.0,
            "geom": "chordal",
            "smooth_reg": "none",
            "w_motion": w_by_ds[ds],
            "w_static": [0.0] * horizon,
            "w_content": [float(1.0 - w) for w in w_by_ds[ds]],
            "gamma_u": 0.0,
            "gamma_c": 0.0,
        }
        for ds in datasets
    }
    anchor_by_ds = {
        ds: (dataset_inputs[ds]["peak1_xyz"] if math.isinf(beta_by_ds[ds]) else s_beta_by_beta_ds[beta_by_ds[ds]][ds])
        for ds in datasets
    }
    cand = {
        "candidate_id": "H2a",
        "method_name": candidate_method_name("H2a"),
        "params_by_ds": params_by_ds,
        "per_dataset": per_ds,
        "guard_violated": guard_viol,
        "macro_mean_all": float(np.mean([per_ds[ds]["ortho_mean_all"] for ds in datasets])),
        "macro_5s": float(np.mean([per_ds[ds]["ortho_5s"] for ds in datasets])),
        "lovo_macro": lovo_macro,
    }
    return cand, anchor_by_ds, {"tables_by_beta": tables_by_beta, "sel_pooled": sel_out}


def _evaluate_candidate_h2b_and_h2c(
    *,
    scope: str,
    datasets: Sequence[str],
    dataset_inputs: Mapping[str, Mapping[str, Any]],
    sweep_by_ds: Mapping[str, Mapping[str, Any]],
    s1_1s_by_ds: Mapping[str, float],
    q_u: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Select H2b and H2c from precomputed chunked sweep tables (zero recomputation)."""
    horizon = dataset_inputs[datasets[0]]["gt_xyz"].shape[1]
    h_idx = np.arange(horizon)

    # --- H2b selection ---
    h2b_betas = sweep_by_ds[datasets[0]]["h2b_betas"]
    h2b_kappas = sweep_by_ds[datasets[0]]["h2b_kappas"]

    def _eval_h2b_pair_on_ds(ds: str, bi: int, ki: int) -> dict[str, Any]:
        sw = sweep_by_ds[ds]
        v_sum = sw["vid_sum_h2b"][:, bi, ki, :, :]
        n_o = float(sw["n_origins"])
        e_hk = np.sum(v_sum, axis=0) / n_o
        idx_u, w_u = select_h0_from_error_table(e_hk, weight_grid=H0_WEIGHT_GRID)
        e_h = e_hk[h_idx, idx_u]
        o1 = float(e_h[4])
        return {
            "e_hk": e_hk,
            "v_sum": v_sum,
            "counts": sw["counts"],
            "w_motion": [float(x) for x in w_u],
            "ortho_1s": o1,
            "ortho_5s": float(e_h[24]),
            "ortho_mean_all": float(np.mean(e_h)),
            "guard_violated": o1 > float(s1_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD,
        }

    h2b_pair_by_ds: dict[str, tuple[float, float]] = {}
    h2b_per_ds: dict[str, dict[str, float]] = {}
    h2b_w_by_ds: dict[str, list[float]] = {}
    h2b_guard = False

    if scope == "pooled":
        pooled_rows: list[dict[str, Any]] = []
        for bi, bf in enumerate(h2b_betas):
            for ki, kf in enumerate(h2b_kappas):
                e_ds = {ds: np.sum(sweep_by_ds[ds]["vid_sum_h2b"][:, bi, ki, :, :], axis=0) / float(sweep_by_ds[ds]["n_origins"]) for ds in datasets}
                e_macro = np.mean([e_ds[ds] for ds in datasets], axis=0)
                idx_u, w_u = select_h0_from_error_table(e_macro, weight_grid=H0_WEIGHT_GRID)
                per_ds_r = {}
                g_v = False
                for ds in datasets:
                    e_h = e_ds[ds][h_idx, idx_u]
                    o1 = float(e_h[4])
                    if o1 > float(s1_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD:
                        g_v = True
                    per_ds_r[ds] = {"ortho_1s": o1, "ortho_5s": float(e_h[24]), "ortho_mean_all": float(np.mean(e_h))}
                pooled_rows.append(
                    {
                        "bi": bi,
                        "ki": ki,
                        "beta": bf,
                        "kappa_loc": kf,
                        "w_motion": [float(x) for x in w_u],
                        "per_ds": per_ds_r,
                        "guard_violated": g_v,
                        "macro_mean_all": float(np.mean([v["ortho_mean_all"] for v in per_ds_r.values()])),
                        "macro_5s": float(np.mean([v["ortho_5s"] for v in per_ds_r.values()])),
                    }
                )
        feas = [r for r in pooled_rows if not r["guard_violated"]] or pooled_rows
        win_b = min(feas, key=lambda r: (round(r["macro_mean_all"], 12), round(r["macro_5s"], 12), r["kappa_loc"], r["beta"]))
        h2b_guard = bool(win_b["guard_violated"])
        for ds in datasets:
            h2b_pair_by_ds[ds] = (float(win_b["beta"]), float(win_b["kappa_loc"]))
            h2b_per_ds[ds] = dict(win_b["per_ds"][ds])
            h2b_w_by_ds[ds] = list(win_b["w_motion"])
        vsum_sel = {ds: sweep_by_ds[ds]["vid_sum_h2b"][:, win_b["bi"], win_b["ki"], :, :] for ds in datasets}
        cnt_sel = {ds: sweep_by_ds[ds]["counts"] for ds in datasets}
        h2b_lovo = _lovo_2way_grid_and_dp(vsum_sel, cnt_sel, "pooled")["lovo_uncons_macro"]
    else:
        lovo_vals = []
        for ds in datasets:
            ds_rows = []
            for bi, bf in enumerate(h2b_betas):
                for ki, kf in enumerate(h2b_kappas):
                    r = _eval_h2b_pair_on_ds(ds, bi, ki)
                    r.update({"bi": bi, "ki": ki, "beta": bf, "kappa_loc": kf})
                    ds_rows.append(r)
            feas = [r for r in ds_rows if not r["guard_violated"]] or ds_rows
            w_ds = min(feas, key=lambda r: (round(r["ortho_mean_all"], 12), round(r["ortho_5s"], 12), r["kappa_loc"], r["beta"]))
            if w_ds["guard_violated"]:
                h2b_guard = True
            h2b_pair_by_ds[ds] = (float(w_ds["beta"]), float(w_ds["kappa_loc"]))
            h2b_per_ds[ds] = {
                "ortho_1s": float(w_ds["ortho_1s"]),
                "ortho_5s": float(w_ds["ortho_5s"]),
                "ortho_mean_all": float(w_ds["ortho_mean_all"]),
            }
            h2b_w_by_ds[ds] = list(w_ds["w_motion"])
            lovo_ds = _lovo_2way_grid_and_dp({ds: w_ds["v_sum"]}, {ds: w_ds["counts"]}, "per_dataset")["lovo_uncons_macro"]
            lovo_vals.append(lovo_ds)
        h2b_lovo = float(np.mean(lovo_vals))

    # Materialize winning H2b anchor `(N, H, 3)` per dataset once (for downstream H3/H4 & smoothness).
    h2b_anchor_by_ds: dict[str, np.ndarray] = {}
    for ds in datasets:
        inp = dataset_inputs[ds]
        bf, kf = h2b_pair_by_ds[ds]
        anc_ds, _ = compute_sphere_post_anchor_from_sequences(
            inp["pred_xyz"],
            sal_seq_by_pair=inp["sal_seq_by_pair"],
            pair_keys=inp["pair_keys"],
            origin_indices=inp["origin_indices"],
            beta=bf,
            kappa_loc=kf,
            q=q_u,
        )
        h2b_anchor_by_ds[ds] = anc_ds

    h2b_params = {
        ds: {
            "candidate_id": "H2b",
            "sal_mode": "sphere_post",
            "beta": float(h2b_pair_by_ds[ds][0]),
            "kappa_loc": float(h2b_pair_by_ds[ds][1]),
            "eta_max": 0.0,
            "tau_eta": 1.0,
            "geom": "chordal",
            "smooth_reg": "none",
            "w_motion": h2b_w_by_ds[ds],
            "w_static": [0.0] * horizon,
            "w_content": [float(1.0 - w) for w in h2b_w_by_ds[ds]],
            "gamma_u": 0.0,
            "gamma_c": 0.0,
        }
        for ds in datasets
    }
    h2b_cand = {
        "candidate_id": "H2b",
        "method_name": candidate_method_name("H2b"),
        "params_by_ds": h2b_params,
        "per_dataset": h2b_per_ds,
        "guard_violated": h2b_guard,
        "macro_mean_all": float(np.mean([h2b_per_ds[ds]["ortho_mean_all"] for ds in datasets])),
        "macro_5s": float(np.mean([h2b_per_ds[ds]["ortho_5s"] for ds in datasets])),
        "lovo_macro": float(h2b_lovo),
    }

    # --- H2c selection (including monotone DP kappa_h check via LOVO-CV) ---
    h2c_betas = sweep_by_ds[datasets[0]]["h2c_betas"]
    h2c_kappas = np.asarray(sweep_by_ds[datasets[0]]["h2c_kappas"], dtype=np.float64)
    kappa_tv_coords = np.ones_like(h2c_kappas, dtype=np.float64)
    finite_k = np.isfinite(h2c_kappas)
    kappa_tv_coords[finite_k] = h2c_kappas[finite_k] / (h2c_kappas[finite_k] + H2C_KAPPA_NORM_SCALE)

    def _fit_h2c_for_beta(bi: int, ds_subset: Sequence[str], sc: str) -> dict[str, Any]:
        vsum_ds = {ds: sweep_by_ds[ds]["vid_sum_h2c"][:, bi, :, :] for ds in ds_subset}
        # Reorder to (V, H, K) for _lovo_2way_grid_and_dp / DP solver.
        vsum_vhk = {ds: np.transpose(arr, (0, 2, 1)) for ds, arr in vsum_ds.items()}
        cnt_ds = {ds: sweep_by_ds[ds]["counts"] for ds in ds_subset}
        e_hk_ds = {ds: np.sum(vsum_vhk[ds], axis=0) / float(sweep_by_ds[ds]["n_origins"]) for ds in ds_subset}

        # LOVO-CV for unconstrained vs monotone DP kappa_h.
        n_ds = float(len(ds_subset))
        tot_n = {ds: int(np.sum(cnt_ds[ds])) for ds in ds_subset}
        lovo_unc = {}
        lovo_dp: dict[float, dict[str, float]] = {float(l): {} for l in H1B_LAMBDA_TV_GRID}
        for ds in ds_subset:
            v_sum = vsum_vhk[ds]
            v_cnt = cnt_ds[ds]
            if len(v_cnt) < 2:
                idx_u, _ = select_h0_from_error_table(e_hk_ds[ds], weight_grid=kappa_tv_coords)
                lovo_unc[ds] = float(np.mean(e_hk_ds[ds][h_idx, idx_u]))
                for lam in H1B_LAMBDA_TV_GRID:
                    idx_d, _ = solve_monotone_dp(e_hk_ds[ds], kappa_tv_coords, lambda_tv=float(lam))
                    lovo_dp[float(lam)][ds] = float(np.mean(e_hk_ds[ds][h_idx, idx_d]))
                continue
            other_e = sum((e_hk_ds[o] for o in ds_subset if o != ds), start=np.zeros_like(e_hk_ds[ds]))
            eu_sum = 0.0
            ed_sum = {float(l): 0.0 for l in H1B_LAMBDA_TV_GRID}
            tot_s = np.sum(v_sum, axis=0)
            for v_i in range(len(v_cnt)):
                e_m = (tot_s - v_sum[v_i]) / float(tot_n[ds] - int(v_cnt[v_i]))
                e_tr = e_m if sc == "per_dataset" else (e_m + other_e) / n_ds
                iu, _ = select_h0_from_error_table(e_tr, weight_grid=kappa_tv_coords)
                eu_sum += float(np.sum(v_sum[v_i, h_idx, iu]))
                for lam in H1B_LAMBDA_TV_GRID:
                    id_, _ = solve_monotone_dp(e_tr, kappa_tv_coords, lambda_tv=float(lam))
                    ed_sum[float(lam)] += float(np.sum(v_sum[v_i, h_idx, id_]))
            denom = float(tot_n[ds] * horizon)
            lovo_unc[ds] = eu_sum / denom
            for lam in H1B_LAMBDA_TV_GRID:
                lovo_dp[float(lam)][ds] = ed_sum[float(lam)] / denom

        lovo_unc_m = float(np.mean(list(lovo_unc.values())))
        best_lam = min([float(l) for l in H1B_LAMBDA_TV_GRID], key=lambda l: (float(np.mean(list(lovo_dp[l].values()))), l))
        lovo_dp_m = float(np.mean(list(lovo_dp[best_lam].values())))

        e_fit = np.mean([e_hk_ds[ds] for ds in ds_subset], axis=0) if sc == "pooled" else e_hk_ds[ds_subset[0]]
        idx_u, _ = select_h0_from_error_table(e_fit, weight_grid=kappa_tv_coords)
        idx_d, _ = solve_monotone_dp(e_fit, kappa_tv_coords, lambda_tv=best_lam)

        use_dp = lovo_dp_m < lovo_unc_m - 1e-12
        if use_dp:
            for ds in ds_subset:
                reg = float(np.mean(e_hk_ds[ds][h_idx, idx_d])) - float(np.mean(e_hk_ds[ds][h_idx, idx_u]))
                o1_d = float(e_hk_ds[ds][4, idx_d[4]])
                if reg > MAX_SMOOTH_REGRESSION_RAD or o1_d > float(s1_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD:
                    use_dp = False
                    break

        idx_sel = idx_d if use_dp else idx_u
        per_ds_r = {}
        g_v = False
        for ds in ds_subset:
            e_h = e_hk_ds[ds][h_idx, idx_sel]
            o1 = float(e_h[4])
            if o1 > float(s1_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD:
                g_v = True
            d_pm = sweep_by_ds[ds]["sum_d_pm_h2c"][bi, idx_sel, h_idx] / float(sweep_by_ds[ds]["n_origins"])
            d_ps = sweep_by_ds[ds]["sum_d_ps_h2c"][bi, idx_sel, h_idx] / float(sweep_by_ds[ds]["n_origins"])
            emp_share = 1.0 - np.where((d_pm + d_ps) > 1e-12, d_pm / np.maximum(d_pm + d_ps, 1e-12), 0.0)
            per_ds_r[ds] = {
                "ortho_1s": o1,
                "ortho_5s": float(e_h[24]),
                "ortho_mean_all": float(np.mean(e_h)),
                "empirical_motion_share": [float(x) for x in emp_share],
            }
        return {
            "bi": bi,
            "beta": float(h2c_betas[bi]),
            "kappa_idx": idx_sel,
            "kappa_h": format_kappa_list(h2c_kappas[idx_sel].tolist()),
            "w_eff": [float(x) for x in kappa_tv_coords[idx_sel]],
            "monotone_dp_used": bool(use_dp),
            "lambda_tv": float(best_lam) if use_dp else None,
            "per_ds": per_ds_r,
            "guard_violated": g_v,
            "macro_mean_all": float(np.mean([v["ortho_mean_all"] for v in per_ds_r.values()])),
            "macro_5s": float(np.mean([v["ortho_5s"] for v in per_ds_r.values()])),
            "lovo_macro": lovo_dp_m if use_dp else lovo_unc_m,
        }

    h2c_params: dict[str, dict[str, Any]] = {}
    h2c_per_ds: dict[str, dict[str, float]] = {}
    h2c_guard = False
    if scope == "pooled":
        cands_c = [_fit_h2c_for_beta(bi, datasets, "pooled") for bi in range(len(h2c_betas))]
        feas_c = [r for r in cands_c if not r["guard_violated"]] or cands_c
        win_c = min(feas_c, key=lambda r: (round(r["macro_mean_all"], 12), round(r["macro_5s"], 12), r["beta"]))
        h2c_guard = bool(win_c["guard_violated"])
        for ds in datasets:
            pr = win_c["per_ds"][ds]
            h2c_per_ds[ds] = {k: pr[k] for k in ("ortho_1s", "ortho_5s", "ortho_mean_all")}
            h2c_params[ds] = {
                "candidate_id": "H2c",
                "sal_mode": "vmf_horizon",
                "beta": win_c["beta"],
                "kappa_h": list(win_c["kappa_h"]),
                "w_eff_norm": list(win_c["w_eff"]),
                "empirical_motion_share": list(pr["empirical_motion_share"]),
                "smooth_reg": "iso" if win_c["monotone_dp_used"] else "none",
                "lambda_tv": win_c["lambda_tv"],
            }
        h2c_lovo = float(win_c["lovo_macro"])
    else:
        lovo_c = []
        for ds in datasets:
            cands_ds = [_fit_h2c_for_beta(bi, [ds], "per_dataset") for bi in range(len(h2c_betas))]
            feas_ds = [r for r in cands_ds if not r["guard_violated"]] or cands_ds
            w_c = min(feas_ds, key=lambda r: (round(r["macro_mean_all"], 12), round(r["macro_5s"], 12), r["beta"]))
            if w_c["guard_violated"]:
                h2c_guard = True
            pr = w_c["per_ds"][ds]
            h2c_per_ds[ds] = {k: pr[k] for k in ("ortho_1s", "ortho_5s", "ortho_mean_all")}
            h2c_params[ds] = {
                "candidate_id": "H2c",
                "sal_mode": "vmf_horizon",
                "beta": w_c["beta"],
                "kappa_h": list(w_c["kappa_h"]),
                "w_eff_norm": list(w_c["w_eff"]),
                "empirical_motion_share": list(pr["empirical_motion_share"]),
                "smooth_reg": "iso" if w_c["monotone_dp_used"] else "none",
                "lambda_tv": w_c["lambda_tv"],
            }
            lovo_c.append(float(w_c["lovo_macro"]))
        h2c_lovo = float(np.mean(lovo_c))

    h2c_cand = {
        "candidate_id": "H2c",
        "method_name": candidate_method_name("H2c"),
        "params_by_ds": h2c_params,
        "per_dataset": h2c_per_ds,
        "guard_violated": h2c_guard,
        "macro_mean_all": float(np.mean([h2c_per_ds[ds]["ortho_mean_all"] for ds in datasets])),
        "macro_5s": float(np.mean([h2c_per_ds[ds]["ortho_5s"] for ds in datasets])),
        "lovo_macro": float(h2c_lovo),
    }
    return h2b_cand, h2b_anchor_by_ds, h2c_cand


def _evaluate_candidate_h3_damped(
    *,
    candidate_id: str,
    scope: str,
    datasets: Sequence[str],
    dataset_inputs: Mapping[str, Mapping[str, Any]],
    s_anchor_by_ds: Mapping[str, np.ndarray],
    base_params_by_ds: Mapping[str, Mapping[str, Any]],
    s1_1s_by_ds: Mapping[str, float],
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Calibrate H3_damped `(eta_max, tau_eta)` + 1D horizon weights `w_h` on `(m_tilde, s_anchor)`."""
    horizon = dataset_inputs[datasets[0]]["gt_xyz"].shape[1]
    pair_rows: list[dict[str, Any]] = []
    damped_cache: dict[tuple[float, float], dict[str, np.ndarray]] = {}

    for eta_max, tau_eta in H3_DAMPED_PAIRS:
        m_d_by_ds = {}
        vid_sum_ds = {}
        counts_ds = {}
        for ds in datasets:
            inp = dataset_inputs[ds]
            m_d = damped_motion_anchor(
                inp["pred_xyz"], inp["static_xyz"], eta_max=eta_max, tau_eta=tau_eta, dt_sec=dt_sec
            )
            m_d_by_ds[ds] = m_d
            tab = _eval_2way_table_by_video(m_d, s_anchor_by_ds[ds], inp["gt_xyz"], inp["video_ids"])
            vid_sum_ds[ds] = tab["vid_sum"]
            counts_ds[ds] = tab["counts"]
        damped_cache[(eta_max, tau_eta)] = m_d_by_ds
        sel = _select_2way_full_from_table(
            scope=scope, datasets=datasets, vid_sum_by_ds=vid_sum_ds, counts_by_ds=counts_ds, s1_1s_by_ds=s1_1s_by_ds
        )
        unc = sel["unconstrained"]
        pair_rows.append(
            {
                "eta_max": eta_max,
                "tau_eta": tau_eta,
                "per_ds": unc["per_ds"],
                "guard_violated": unc["guard_violated"],
                "macro_mean_all": unc["macro_mean_all"],
                "macro_5s": unc["macro_5s"],
                "lovo_macro": unc["lovo_macro"],
                "sel": sel,
            }
        )

    params_by_ds: dict[str, dict[str, Any]] = {}
    per_ds: dict[str, dict[str, float]] = {}
    m_eff_by_ds: dict[str, np.ndarray] = {}
    sel_by_ds: dict[str, Any] = {}
    guard_viol = False

    if scope == "pooled":
        feas = [r for r in pair_rows if not r["guard_violated"]] or pair_rows
        win_r = min(feas, key=lambda r: (round(r["macro_mean_all"], 12), round(r["macro_5s"], 12), r["eta_max"], r["tau_eta"]))
        guard_viol = bool(win_r["guard_violated"])
        em, te = float(win_r["eta_max"]), float(win_r["tau_eta"])
        m_eff_by_ds = damped_cache[(em, te)]
        for ds in datasets:
            p_ds = dict(base_params_by_ds[ds])
            w_m = list(win_r["per_ds"][ds]["w_motion"])
            p_ds.update(
                {
                    "candidate_id": candidate_id,
                    "eta_max": em,
                    "tau_eta": te,
                    "eta_schedule": [float(x) for x in damped_horizon_schedule(em, te, horizon=horizon, dt_sec=dt_sec)],
                    "smooth_reg": "none",
                    "w_motion": w_m,
                    "w_static": [0.0] * horizon,
                    "w_content": [float(1.0 - w) for w in w_m],
                }
            )
            params_by_ds[ds] = p_ds
            per_ds[ds] = {
                "ortho_1s": float(win_r["per_ds"][ds]["ortho_1s"]),
                "ortho_5s": float(win_r["per_ds"][ds]["ortho_5s"]),
                "ortho_mean_all": float(win_r["per_ds"][ds]["ortho_mean_all"]),
            }
        sel_out = win_r["sel"]
        lovo_macro = float(win_r["lovo_macro"])
    else:
        lovo_vals = []
        for ds in datasets:
            ds_feas = [r for r in pair_rows if not r["per_ds"][ds]["guard_violated"]] or pair_rows
            w_r = min(
                ds_feas,
                key=lambda r: (round(r["per_ds"][ds]["ortho_mean_all"], 12), round(r["per_ds"][ds]["ortho_5s"], 12), r["eta_max"], r["tau_eta"]),
            )
            em, te = float(w_r["eta_max"]), float(w_r["tau_eta"])
            m_eff_by_ds[ds] = damped_cache[(em, te)][ds]
            if w_r["per_ds"][ds]["guard_violated"]:
                guard_viol = True
            p_ds = dict(base_params_by_ds[ds])
            w_m = list(w_r["per_ds"][ds]["w_motion"])
            p_ds.update(
                {
                    "candidate_id": candidate_id,
                    "eta_max": em,
                    "tau_eta": te,
                    "eta_schedule": [float(x) for x in damped_horizon_schedule(em, te, horizon=horizon, dt_sec=dt_sec)],
                    "smooth_reg": "none",
                    "w_motion": w_m,
                    "w_static": [0.0] * horizon,
                    "w_content": [float(1.0 - w) for w in w_m],
                }
            )
            params_by_ds[ds] = p_ds
            per_ds[ds] = {
                "ortho_1s": float(w_r["per_ds"][ds]["ortho_1s"]),
                "ortho_5s": float(w_r["per_ds"][ds]["ortho_5s"]),
                "ortho_mean_all": float(w_r["per_ds"][ds]["ortho_mean_all"]),
            }
            sel_by_ds[ds] = w_r["sel"]
            lovo_vals.append(float(w_r["sel"]["unconstrained"]["lovo_by_ds"][ds]))
        sel_out = sel_by_ds
        lovo_macro = float(np.mean(lovo_vals))

    cand = {
        "candidate_id": candidate_id,
        "method_name": candidate_method_name(candidate_id),
        "params_by_ds": params_by_ds,
        "per_dataset": per_ds,
        "guard_violated": guard_viol,
        "macro_mean_all": float(np.mean([per_ds[ds]["ortho_mean_all"] for ds in datasets])),
        "macro_5s": float(np.mean([per_ds[ds]["ortho_5s"] for ds in datasets])),
        "lovo_macro": lovo_macro,
    }
    return cand, m_eff_by_ds, {"sel": sel_out}


def _evaluate_candidate_h3_simplex(
    *,
    candidate_id: str,
    scope: str,
    datasets: Sequence[str],
    dataset_inputs: Mapping[str, Mapping[str, Any]],
    s_anchor_by_ds: Mapping[str, np.ndarray],
    base_params_by_ds: Mapping[str, Mapping[str, Any]],
    s1_1s_by_ds: Mapping[str, float],
) -> dict[str, Any]:
    """Calibrate H3 3-anchor simplex `(w_mot_h, w_st_h, w_sal_h)` on `(m_hat, p_0, s_anchor)`."""
    horizon = dataset_inputs[datasets[0]]["gt_xyz"].shape[1]
    h_idx = np.arange(horizon)
    tabs = {
        ds: _eval_3way_simplex_table_by_video(
            dataset_inputs[ds]["pred_xyz"],
            dataset_inputs[ds]["static_xyz"],
            s_anchor_by_ds[ds],
            dataset_inputs[ds]["gt_xyz"],
            dataset_inputs[ds]["video_ids"],
        )
        for ds in datasets
    }
    e_by_ds = {ds: np.sum(tabs[ds]["vid_sum"], axis=0) / float(tabs[ds]["n_origins"]) for ds in datasets}

    # LOVO-CV for unconstrained H3 simplex.
    lovo_by_ds: dict[str, float] = {}
    for ds in datasets:
        v_sum = tabs[ds]["vid_sum"]
        v_cnt = tabs[ds]["counts"]
        n_tot = tabs[ds]["n_origins"]
        if len(v_cnt) < 2:
            idx_f, _ = select_h3_from_error_table(e_by_ds[ds])
            lovo_by_ds[ds] = float(np.mean(e_by_ds[ds][h_idx, idx_f]))
            continue
        other_e = sum((e_by_ds[o] for o in datasets if o != ds), start=np.zeros_like(e_by_ds[ds]))
        tot_s = np.sum(v_sum, axis=0)
        err_s = 0.0
        for v_i in range(len(v_cnt)):
            e_m = (tot_s - v_sum[v_i]) / float(n_tot - int(v_cnt[v_i]))
            e_tr = e_m if scope == "per_dataset" else (e_m + other_e) / float(len(datasets))
            idx_f, _ = select_h3_from_error_table(e_tr)
            err_s += float(np.sum(v_sum[v_i, h_idx, idx_f]))
        lovo_by_ds[ds] = err_s / float(n_tot * horizon)

    params_by_ds: dict[str, dict[str, Any]] = {}
    per_ds: dict[str, dict[str, float]] = {}
    guard_viol = False
    if scope == "pooled":
        e_macro = np.mean([e_by_ds[ds] for ds in datasets], axis=0)
        idx_u, w_mat = select_h3_from_error_table(e_macro)
        for ds in datasets:
            e_h = e_by_ds[ds][h_idx, idx_u]
            o1 = float(e_h[4])
            if o1 > float(s1_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD:
                guard_viol = True
            per_ds[ds] = {"ortho_1s": o1, "ortho_5s": float(e_h[24]), "ortho_mean_all": float(np.mean(e_h))}
            p_ds = dict(base_params_by_ds[ds])
            p_ds.update(
                {
                    "candidate_id": candidate_id,
                    "eta_max": 0.0,
                    "tau_eta": 1.0,
                    "smooth_reg": "none",
                    "w_motion": [float(x) for x in w_mat[:, 0]],
                    "w_static": [float(x) for x in w_mat[:, 1]],
                    "w_content": [float(x) for x in w_mat[:, 2]],
                }
            )
            params_by_ds[ds] = p_ds
    else:
        for ds in datasets:
            idx_u, w_mat = select_h3_from_error_table(e_by_ds[ds])
            e_h = e_by_ds[ds][h_idx, idx_u]
            o1 = float(e_h[4])
            if o1 > float(s1_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD:
                guard_viol = True
            per_ds[ds] = {"ortho_1s": o1, "ortho_5s": float(e_h[24]), "ortho_mean_all": float(np.mean(e_h))}
            p_ds = dict(base_params_by_ds[ds])
            p_ds.update(
                {
                    "candidate_id": candidate_id,
                    "eta_max": 0.0,
                    "tau_eta": 1.0,
                    "smooth_reg": "none",
                    "w_motion": [float(x) for x in w_mat[:, 0]],
                    "w_static": [float(x) for x in w_mat[:, 1]],
                    "w_content": [float(x) for x in w_mat[:, 2]],
                }
            )
            params_by_ds[ds] = p_ds

    return {
        "candidate_id": candidate_id,
        "method_name": candidate_method_name(candidate_id),
        "params_by_ds": params_by_ds,
        "per_dataset": per_ds,
        "guard_violated": guard_viol,
        "macro_mean_all": float(np.mean([per_ds[ds]["ortho_mean_all"] for ds in datasets])),
        "macro_5s": float(np.mean([per_ds[ds]["ortho_5s"] for ds in datasets])),
        "lovo_macro": float(np.mean(list(lovo_by_ds.values()))),
    }


def _evaluate_candidate_h4(
    *,
    candidate_id: str,
    scope: str,
    datasets: Sequence[str],
    dataset_inputs: Mapping[str, Mapping[str, Any]],
    m_eff_by_ds: Mapping[str, np.ndarray],
    s_anchor_by_ds: Mapping[str, np.ndarray],
    base_cand: Mapping[str, Any],
    s1_1s_by_ds: Mapping[str, float],
) -> dict[str, Any]:
    """Calibrate H4 `(gamma_u, gamma_c)` gating on top of any fixed base candidate."""
    if scope == "pooled":
        std_pooled = fit_h4_standardizer_pooled(
            [dataset_inputs[ds]["pred_spread_rad"] for ds in datasets],
            [dataset_inputs[ds]["concentration"] for ds in datasets],
        )
        std_by_ds = {ds: std_pooled for ds in datasets}
    else:
        std_by_ds = {
            ds: fit_h4_standardizer(dataset_inputs[ds]["pred_spread_rad"], dataset_inputs[ds]["concentration"])
            for ds in datasets
        }

    st_cov_by_ds = {
        ds: standardize_h4_covariates(
            dataset_inputs[ds]["pred_spread_rad"], dataset_inputs[ds]["concentration"], std_by_ds[ds]
        )
        for ds in datasets
    }

    # Check if base uses 3-way simplex weights or 2-way weights.
    has_simplex = any(np.any(np.asarray(base_cand["params_by_ds"][ds]["w_static"]) > 0.0) for ds in datasets)
    stats_2way = {}
    if not has_simplex:
        for ds in datasets:
            geom = str(base_cand["params_by_ds"][ds].get("geom", "chordal"))
            stats_2way[ds] = _precompute_2way_pair_stats(
                m_eff_by_ds[ds], s_anchor_by_ds[ds], dataset_inputs[ds]["gt_xyz"], geom=geom
            )

    grid_rows: dict[str, list[dict[str, Any]]] = {ds: [] for ds in datasets}
    for ds in datasets:
        inp = dataset_inputs[ds]
        p_base = base_cand["params_by_ds"][ds]
        w_mot = np.asarray(p_base["w_motion"], dtype=np.float64)
        w_st = np.asarray(p_base["w_static"], dtype=np.float64)
        w_own_base = w_mot + w_st if has_simplex else w_mot
        s_t, c_t = st_cov_by_ds[ds]
        alpha_st = np.where(w_own_base > 1e-12, w_st / np.maximum(w_own_base, 1e-12), 0.0)[None, :]

        for gu in H4_GAMMA_U_GRID:
            for gc in H4_GAMMA_C_GRID:
                w_ih = apply_h4_gate_weights(w_own_base, s_t, c_t, gamma_u=float(gu), gamma_c=float(gc))
                if has_simplex:
                    pred_g = blend_chordal_3way(
                        m_eff_by_ds[ds],
                        inp["static_xyz"],
                        s_anchor_by_ds[ds],
                        w_ih * (1.0 - alpha_st),
                        w_ih * alpha_st,
                        1.0 - w_ih,
                    )
                    errs = orthodromic_distance_rad(pred_g, inp["gt_xyz"])
                else:
                    errs = _eval_2way_errs_from_stats(stats_2way[ds], w_ih)
                o1 = float(np.mean(errs[:, 4]))
                grid_rows[ds].append(
                    {
                        "gamma_u": float(gu),
                        "gamma_c": float(gc),
                        "ortho_1s": o1,
                        "ortho_5s": float(np.mean(errs[:, 24])),
                        "ortho_mean_all": float(np.mean(errs)),
                        "guard_violated": o1 > float(s1_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD,
                    }
                )

    params_by_ds: dict[str, dict[str, Any]] = {}
    per_ds: dict[str, dict[str, float]] = {}
    guard_viol = False
    n_pairs = len(H4_GAMMA_U_GRID) * len(H4_GAMMA_C_GRID)

    if scope == "pooled":
        pooled_cands = []
        for idx in range(n_pairs):
            r0 = grid_rows[datasets[0]][idx]
            g_v = any(grid_rows[ds][idx]["guard_violated"] for ds in datasets)
            pooled_cands.append(
                {
                    "idx": idx,
                    "gamma_u": r0["gamma_u"],
                    "gamma_c": r0["gamma_c"],
                    "guard_violated": g_v,
                    "macro_mean_all": float(np.mean([grid_rows[ds][idx]["ortho_mean_all"] for ds in datasets])),
                    "macro_5s": float(np.mean([grid_rows[ds][idx]["ortho_5s"] for ds in datasets])),
                }
            )
        feas = [r for r in pooled_cands if not r["guard_violated"]] or pooled_cands
        win_p = min(feas, key=lambda r: (round(r["macro_mean_all"], 12), round(r["macro_5s"], 12), r["gamma_u"], r["gamma_c"]))
        guard_viol = bool(win_p["guard_violated"])
        for ds in datasets:
            r_ds = grid_rows[ds][win_p["idx"]]
            per_ds[ds] = {
                "ortho_1s": float(r_ds["ortho_1s"]),
                "ortho_5s": float(r_ds["ortho_5s"]),
                "ortho_mean_all": float(r_ds["ortho_mean_all"]),
            }
            p_ds = dict(base_cand["params_by_ds"][ds])
            p_ds.update(
                {
                    "candidate_id": candidate_id,
                    "gamma_u": float(win_p["gamma_u"]),
                    "gamma_c": float(win_p["gamma_c"]),
                    "standardizer": std_by_ds[ds],
                }
            )
            params_by_ds[ds] = p_ds
    else:
        for ds in datasets:
            feas = [r for r in grid_rows[ds] if not r["guard_violated"]] or grid_rows[ds]
            win_d = min(feas, key=lambda r: (round(r["ortho_mean_all"], 12), round(r["ortho_5s"], 12), r["gamma_u"], r["gamma_c"]))
            if win_d["guard_violated"]:
                guard_viol = True
            per_ds[ds] = {
                "ortho_1s": float(win_d["ortho_1s"]),
                "ortho_5s": float(win_d["ortho_5s"]),
                "ortho_mean_all": float(win_d["ortho_mean_all"]),
            }
            p_ds = dict(base_cand["params_by_ds"][ds])
            p_ds.update(
                {
                    "candidate_id": candidate_id,
                    "gamma_u": float(win_d["gamma_u"]),
                    "gamma_c": float(win_d["gamma_c"]),
                    "standardizer": std_by_ds[ds],
                }
            )
            params_by_ds[ds] = p_ds

    return {
        "candidate_id": candidate_id,
        "method_name": candidate_method_name(candidate_id),
        "params_by_ds": params_by_ds,
        "per_dataset": per_ds,
        "guard_violated": guard_viol,
        "macro_mean_all": float(np.mean([per_ds[ds]["ortho_mean_all"] for ds in datasets])),
        "macro_5s": float(np.mean([per_ds[ds]["ortho_5s"] for ds in datasets])),
    }


def _check_occam_retention(
    cand: Mapping[str, Any],
    *,
    h0_cand: Mapping[str, Any],
    parent_cands: Sequence[Mapping[str, Any]],
    datasets: Sequence[str],
    min_gain_vs_h0: float = DELTA_KEEP_RAD,
    min_gain_vs_parent: float = DELTA_INC_RAD,
    max_reg: float = MAX_REGRESSION_VS_BASE_RAD,
) -> tuple[bool, str]:
    """Enforce 1s safety filter + `H0` discard rule + incremental Occam discard rule."""
    if cand["guard_violated"]:
        return False, "discarded_1s_safety_guard"

    # Must beat H0 by >= DELTA_KEEP_RAD macro and regress <= +0.0010 on every dataset.
    h0_gain = float(h0_cand["macro_mean_all"]) - float(cand["macro_mean_all"])
    if h0_gain < min_gain_vs_h0 - 1e-12:
        return False, f"discarded_vs_H0_macro_gain ({h0_gain:+.4f} < +{min_gain_vs_h0:.4f})"
    for ds in datasets:
        reg_h0 = float(cand["per_dataset"][ds]["ortho_mean_all"]) - float(h0_cand["per_dataset"][ds]["ortho_mean_all"])
        if reg_h0 > max_reg + 1e-12:
            return False, f"discarded_vs_H0_regression_{ds} ({reg_h0:+.4f} > +{max_reg:.4f})"

    # Incremental check against every simpler surviving parent module.
    for par in parent_cands:
        par_id = str(par["candidate_id"])
        inc_gain = float(par["macro_mean_all"]) - float(cand["macro_mean_all"])
        if inc_gain < min_gain_vs_parent - 1e-12:
            return False, f"discarded_inc_vs_{par_id}_gain ({inc_gain:+.4f} < +{min_gain_vs_parent:.4f})"
        for ds in datasets:
            reg_p = float(cand["per_dataset"][ds]["ortho_mean_all"]) - float(par["per_dataset"][ds]["ortho_mean_all"])
            if reg_p > max_reg + 1e-12:
                return False, f"discarded_inc_vs_{par_id}_reg_{ds} ({reg_p:+.4f} > +{max_reg:.4f})"

    return True, "retained"


def _compute_candidate_fov_iou_5s(
    cand: Mapping[str, Any],
    datasets: Sequence[str],
    dataset_inputs: Mapping[str, Mapping[str, Any]],
    q_u: np.ndarray,
) -> float:
    vals = []
    for ds in datasets:
        inp = dataset_inputs[ds]
        p_ds = cand["params_by_ds"][ds]
        pred = apply_horizon_blend(
            inp["pred_xyz"],
            inp["pred_spread_rad"],
            inp["static_xyz"],
            params=p_ds,
            peak1_xyz=inp["peak1_xyz"],
            concentration=inp["concentration"],
            sal_seq_by_pair=inp["sal_seq_by_pair"],
            pair_keys=inp["pair_keys"],
            origin_indices=inp["origin_indices"],
            q=q_u,
        )
        iou_5s = spherical_fov_iou(pred[:, 24, :], inp["gt_xyz"][:, 24, :], q=q_u)
        vals.append(float(np.mean(iou_5s)))
    return float(np.mean(vals))


def _compute_lodo_diagnostic_pooled(
    *,
    datasets: Sequence[str],
    dataset_inputs: Mapping[str, Mapping[str, Any]],
    winner_id: str,
    s1_1s_by_ds: Mapping[str, float],
    sweep_by_ds: Mapping[str, Mapping[str, Any]],
    s_beta_by_beta_ds: Mapping[float, Mapping[str, np.ndarray]],
    q_u: np.ndarray,
) -> dict[str, Any] | None:
    """Compute Leave-One-Dataset-Out (LODO) val transfer diagnostic when >= 2 datasets exist."""
    if len(datasets) < 2:
        return None
    lodo_rows: dict[str, Any] = {}
    for held_out in datasets:
        train_ds = [d for d in datasets if d != held_out]
        sub_inputs = {d: dataset_inputs[d] for d in train_ds}
        sub_1s = {d: s1_1s_by_ds[d] for d in train_ds}
        sub_sweep = {d: sweep_by_ds[d] for d in train_ds}
        sub_sbeta = {b: {d: s_beta_by_beta_ds[b][d] for d in train_ds} for b in s_beta_by_beta_ds}

        cal_tr = calibrate_horizon_blend_scope(
            scope="pooled",
            dataset_inputs=sub_inputs,
            s1_val_1s_by_ds=sub_1s,
            q=q_u,
            precomputed_sweep_by_ds=sub_sweep,
            precomputed_s_beta=sub_sbeta,
            force_candidate_id=winner_id,
        )
        p_transfer = dict(cal_tr["winner"]["params_by_ds"][train_ds[0]])
        # Fit H4 standardizer strictly on train_ds if H4 active (already inside p_transfer!).
        inp_ho = dataset_inputs[held_out]
        pred_ho = apply_horizon_blend(
            inp_ho["pred_xyz"],
            inp_ho["pred_spread_rad"],
            inp_ho["static_xyz"],
            params=p_transfer,
            peak1_xyz=inp_ho["peak1_xyz"],
            concentration=inp_ho["concentration"],
            sal_seq_by_pair=inp_ho["sal_seq_by_pair"],
            pair_keys=inp_ho["pair_keys"],
            origin_indices=inp_ho["origin_indices"],
            q=q_u,
        )
        errs = orthodromic_distance_rad(pred_ho, inp_ho["gt_xyz"])
        lodo_rows[held_out] = {
            "train_datasets": train_ds,
            "transfer_ortho_mean_all": float(np.mean(errs)),
            "transfer_ortho_5s": float(np.mean(errs[:, 24])),
            "transfer_ortho_1s": float(np.mean(errs[:, 4])),
        }
    return {
        "candidate_id": winner_id,
        "per_held_out": lodo_rows,
        "macro_transfer_mean_all": float(np.mean([v["transfer_ortho_mean_all"] for v in lodo_rows.values()])),
        "macro_transfer_5s": float(np.mean([v["transfer_ortho_5s"] for v in lodo_rows.values()])),
    }


def precompute_val_saliency_sweep(
    dataset_inputs: Mapping[str, Mapping[str, Any]],
    *,
    q: np.ndarray | None = None,
    chunk_origins: int = 128,
) -> tuple[dict[float, dict[str, np.ndarray]], dict[str, dict[str, Any]]]:
    """Precompute H2a trace-level centroids and chunked H2b/H2c 2048-pt sphere sweep once per model."""
    q_u = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    datasets = sorted(dataset_inputs)
    all_finite_betas = sorted({*[float(b) for b in H2A_BETA_GRID if not math.isinf(float(b))], *[float(b) for b in H2C_BETA_GRID]})

    s_beta_by_beta_ds: dict[float, dict[str, np.ndarray]] = {b: {} for b in all_finite_betas}
    for ds in datasets:
        inp = dataset_inputs[ds]
        n_origins, horizon, _ = inp["pred_xyz"].shape
        sal_seq = inp["sal_seq_by_pair"]
        pair_keys = inp["pair_keys"]
        orig_idx = inp["origin_indices"]

        # Precompute per-trace power-sharpened centroids once (~20x fewer frames than origin*horizon).
        for bf in all_finite_betas:
            anc_by_pair: dict[tuple[str, str], np.ndarray] = {}
            for pk, raw_seq in sal_seq.items():
                anc_by_pair[pk] = compute_sal_power_anchor(raw_seq, beta=bf, q=q_u)
            gathered = np.empty((n_origins, horizon, 3), dtype=np.float64)
            for i, (pk, oi) in enumerate(zip(pair_keys, orig_idx.tolist())):
                gathered[i] = anc_by_pair[pk][oi + 1 : oi + 1 + horizon]
            s_beta_by_beta_ds[bf][ds] = gathered

    sweep_by_ds: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        inp = dataset_inputs[ds]
        sweep_by_ds[ds] = _eval_h2_sphere_sweep_dataset(
            pred_xyz=inp["pred_xyz"],
            gt_xyz=inp["gt_xyz"],
            sal_seq_by_pair=inp["sal_seq_by_pair"],
            pair_keys=inp["pair_keys"],
            origin_indices=inp["origin_indices"],
            video_ids=inp["video_ids"],
            q_u=q_u,
            s_beta_h2c_by_beta={float(b): s_beta_by_beta_ds[float(b)][ds] for b in H2C_BETA_GRID},
            chunk_origins=chunk_origins,
        )
    return s_beta_by_beta_ds, sweep_by_ds


def calibrate_horizon_blend_scope(
    *,
    scope: str,
    dataset_inputs: Mapping[str, Mapping[str, Any]],
    s1_val_1s_by_ds: Mapping[str, float],
    cub360_val_by_ds: Mapping[str, float] | None = None,
    q: np.ndarray | None = None,
    precomputed_sweep_by_ds: Mapping[str, Mapping[str, Any]] | None = None,
    precomputed_s_beta: Mapping[float, Mapping[str, np.ndarray]] | None = None,
    force_candidate_id: str | None = None,
) -> dict[str, Any]:
    """Calibrate the complete H0..H4 ladder on `val` under `scope` (`pooled` or `per_dataset`)."""
    if scope not in ("pooled", "per_dataset"):
        raise ValueError(f"Unknown scope {scope!r}; expected 'pooled' or 'per_dataset'")
    datasets = sorted(dataset_inputs)
    if not datasets:
        raise ValueError("dataset_inputs cannot be empty")
    q_u = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    horizon = dataset_inputs[datasets[0]]["gt_xyz"].shape[1]

    if precomputed_s_beta is None or precomputed_sweep_by_ds is None:
        s_beta_by_beta_ds, sweep_by_ds = precompute_val_saliency_sweep(dataset_inputs, q=q_u)
    else:
        s_beta_by_beta_ds = precomputed_s_beta
        sweep_by_ds = precomputed_sweep_by_ds

    # 1. H0 (simplest baseline floor) + H1a/H1b on peak1.
    h0_vsum = {}
    h0_cnt = {}
    m_raw_by_ds = {}
    pk1_by_ds = {}
    gt_by_ds = {}
    vids_by_ds = {}
    for ds in datasets:
        inp = dataset_inputs[ds]
        m_raw_by_ds[ds] = inp["pred_xyz"]
        pk1_by_ds[ds] = inp["peak1_xyz"]
        gt_by_ds[ds] = inp["gt_xyz"]
        vids_by_ds[ds] = inp["video_ids"]
        tab = _eval_2way_table_by_video(inp["pred_xyz"], inp["peak1_xyz"], inp["gt_xyz"], inp["video_ids"])
        h0_vsum[ds] = tab["vid_sum"]
        h0_cnt[ds] = tab["counts"]

    h0_sel = _select_2way_full_from_table(
        scope=scope, datasets=datasets, vid_sum_by_ds=h0_vsum, counts_by_ds=h0_cnt, s1_1s_by_ds=s1_val_1s_by_ds
    )
    h0_unc = h0_sel["unconstrained"]
    h0_params = {
        ds: {
            "candidate_id": "H0",
            "sal_mode": "peak1",
            "beta": "inf",
            "kappa_loc": 0.0,
            "eta_max": 0.0,
            "tau_eta": 1.0,
            "geom": "chordal",
            "smooth_reg": "none",
            "w_motion": list(h0_unc["per_ds"][ds]["w_motion"]),
            "w_static": [0.0] * horizon,
            "w_content": [float(1.0 - w) for w in h0_unc["per_ds"][ds]["w_motion"]],
            "gamma_u": 0.0,
            "gamma_c": 0.0,
        }
        for ds in datasets
    }
    h0_cand = {
        "candidate_id": "H0",
        "method_name": candidate_method_name("H0"),
        "params_by_ds": h0_params,
        "per_dataset": {
            ds: {k: float(h0_unc["per_ds"][ds][k]) for k in ("ortho_1s", "ortho_5s", "ortho_mean_all")}
            for ds in datasets
        },
        "guard_violated": bool(h0_unc["guard_violated"]),
        "macro_mean_all": float(h0_unc["macro_mean_all"]),
        "macro_5s": float(h0_unc["macro_5s"]),
        "lovo_macro": float(h0_unc["lovo_macro"]),
        "lovo_by_ds": dict(h0_unc["lovo_by_ds"]),
    }

    ledger: list[dict[str, Any]] = []

    def _record_ledger(cand: Mapping[str, Any], retained: bool, reason: str) -> None:
        ledger.append(
            {
                "candidate_id": cand["candidate_id"],
                "method_name": cand["method_name"],
                "macro_mean_all": float(cand["macro_mean_all"]),
                "macro_5s": float(cand["macro_5s"]),
                "lovo_macro": cand.get("lovo_macro"),
                "guard_violated": bool(cand["guard_violated"]),
                "retained": bool(retained),
                "decision_reason": reason,
                "per_dataset": {ds: dict(cand["per_dataset"][ds]) for ds in datasets},
            }
        )

    _record_ledger(h0_cand, True, "mandatory_floor")
    surviving: list[dict[str, Any]] = [h0_cand]

    # Fast path when evaluating a forced candidate (e.g. secondary models chronos2/static or LODO).
    def _build_forced(cid: str) -> dict[str, Any]:
        if cid in ("H0", "H1a_peak1", "H1b_peak1"):
            if cid == "H0":
                return h0_cand
            h1a_p = _calibrate_h1a_on_pair_arrays(
                scope=scope, datasets=datasets, m_by_ds=m_raw_by_ds, s_by_ds=pk1_by_ds,
                gt_by_ds=gt_by_ds, vids_by_ds=vids_by_ds, s1_1s_by_ds=s1_val_1s_by_ds,
            )
            c = {
                **h0_cand,
                "candidate_id": cid,
                "method_name": candidate_method_name(cid),
                "params_by_ds": {k: dict(v) for k, v in h0_cand["params_by_ds"].items()},
                "per_dataset": {k: dict(v) for k, v in h0_cand["per_dataset"].items()},
            }
            if cid == "H1a_peak1":
                c["macro_mean_all"] = h1a_p["macro_mean_all"]
                c["macro_5s"] = h1a_p["macro_5s"]
                for ds in datasets:
                    c["params_by_ds"][ds] = dict(c["params_by_ds"][ds], smooth_reg="param", geom=h1a_p["per_ds"][ds]["geom"], w_motion=list(h1a_p["per_ds"][ds]["w_motion"]), w_content=[float(1.0 - w) for w in h1a_p["per_ds"][ds]["w_motion"]], w_inf=h1a_p["per_ds"][ds]["w_inf"], tau=h1a_p["per_ds"][ds]["tau"], p=h1a_p["per_ds"][ds]["p"])
                    c["per_dataset"][ds] = {k: h1a_p["per_ds"][ds][k] for k in ("ortho_1s", "ortho_5s", "ortho_mean_all")}
            else:
                dp_p = h0_sel["monotone_dp"]
                c["macro_mean_all"] = dp_p["macro_mean_all"]
                c["macro_5s"] = dp_p["macro_5s"]
                for ds in datasets:
                    c["params_by_ds"][ds] = dict(c["params_by_ds"][ds], smooth_reg="iso", lambda_tv=dp_p["lambda_tv"], w_motion=list(dp_p["per_ds"][ds]["w_motion"]), w_content=[float(1.0 - w) for w in dp_p["per_ds"][ds]["w_motion"]])
                    c["per_dataset"][ds] = {k: dp_p["per_ds"][ds][k] for k in ("ortho_1s", "ortho_5s", "ortho_mean_all")}
            return c
        if cid == "H2a":
            c, _, _ = _evaluate_candidate_h2a(
                scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, s_beta_by_beta_ds=s_beta_by_beta_ds, s1_1s_by_ds=s1_val_1s_by_ds, h0_cand=h0_cand
            )
            return c
        h2b_c, h2b_anc, h2c_c = _evaluate_candidate_h2b_and_h2c(
            scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, sweep_by_ds=sweep_by_ds, s1_1s_by_ds=s1_val_1s_by_ds, q_u=q_u
        )
        if cid == "H2b":
            return h2b_c
        if cid == "H2c":
            return h2c_c
        if cid == "H3_damped_peak1":
            c, _, _ = _evaluate_candidate_h3_damped(
                candidate_id=cid, scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, s_anchor_by_ds=pk1_by_ds, base_params_by_ds=h0_params, s1_1s_by_ds=s1_val_1s_by_ds
            )
            return c
        if cid == "H3_peak1":
            return _evaluate_candidate_h3_simplex(
                candidate_id=cid, scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, s_anchor_by_ds=pk1_by_ds, base_params_by_ds=h0_params, s1_1s_by_ds=s1_val_1s_by_ds
            )
        if cid == "H4_peak1":
            return _evaluate_candidate_h4(
                candidate_id=cid, scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, m_eff_by_ds=m_raw_by_ds, s_anchor_by_ds=pk1_by_ds, base_cand=h0_cand, s1_1s_by_ds=s1_val_1s_by_ds
            )
        # Compound candidates involving H2a/H2b + H3/H3_damped + H4
        use_h2a = cid.startswith("H2a+")
        if use_h2a:
            base_h2, anc_h2, _ = _evaluate_candidate_h2a(
                scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, s_beta_by_beta_ds=s_beta_by_beta_ds, s1_1s_by_ds=s1_val_1s_by_ds, h0_cand=h0_cand
            )
        elif cid.startswith("H2b+"):
            base_h2, anc_h2 = h2b_c, h2b_anc
        else:
            base_h2, anc_h2 = h0_cand, pk1_by_ds

        if "H3_damped" in cid:
            base_3, m_eff, _ = _evaluate_candidate_h3_damped(
                candidate_id=cid.replace("+H4", ""), scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, s_anchor_by_ds=anc_h2, base_params_by_ds=base_h2["params_by_ds"], s1_1s_by_ds=s1_val_1s_by_ds
            )
        elif "H3" in cid:
            base_3 = _evaluate_candidate_h3_simplex(
                candidate_id=cid.replace("+H4", ""), scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, s_anchor_by_ds=anc_h2, base_params_by_ds=base_h2["params_by_ds"], s1_1s_by_ds=s1_val_1s_by_ds
            )
            m_eff = m_raw_by_ds
        else:
            base_3, m_eff = base_h2, m_raw_by_ds

        if cid.endswith("+H4"):
            return _evaluate_candidate_h4(
                candidate_id=cid, scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, m_eff_by_ds=m_eff, s_anchor_by_ds=anc_h2, base_cand=base_3, s1_1s_by_ds=s1_val_1s_by_ds
            )
        return base_3

    if force_candidate_id is not None:
        forced = _build_forced(force_candidate_id)
        return {
            "scope": scope,
            "winner": forced,
            "h0": h0_cand,
            "candidates": [forced],
            "lovo_degenerate": h0_sel["lovo_degenerate"],
        }

    # 2. Record H1a / H1b peak1 audit entries in ledger (actual replacement happens uniformly in Step 6 if H0 wins).
    h1a_pk1_diag = _calibrate_h1a_on_pair_arrays(
        scope=scope,
        datasets=datasets,
        m_by_ds=m_raw_by_ds,
        s_by_ds=pk1_by_ds,
        gt_by_ds=gt_by_ds,
        vids_by_ds=vids_by_ds,
        s1_1s_by_ds=s1_val_1s_by_ds,
    )
    h1b_pk1_diag = h0_sel["monotone_dp"]
    for cid_sm, sm_blk in (("H1a_peak1", h1a_pk1_diag), ("H1b_peak1", h1b_pk1_diag)):
        lovo_ok = float(sm_blk["lovo_macro"]) < float(h0_cand["lovo_macro"]) - 1e-12
        reg_ok = all(
            float(sm_blk["per_ds"][ds]["ortho_mean_all"]) - float(h0_cand["per_dataset"][ds]["ortho_mean_all"])
            <= MAX_SMOOTH_REGRESSION_RAD
            for ds in datasets
        )
        ok_sm = bool((not sm_blk["guard_violated"]) and lovo_ok and reg_ok)
        reason_sm = (
            "smooth_lovo_improved"
            if ok_sm
            else ("discarded_1s_guard" if sm_blk["guard_violated"] else ("discarded_lovo_not_better" if not lovo_ok else "discarded_full_val_regression"))
        )
        ledger.append(
            {
                "candidate_id": cid_sm,
                "method_name": candidate_method_name(cid_sm),
                "macro_mean_all": float(sm_blk["macro_mean_all"]),
                "macro_5s": float(sm_blk["macro_5s"]),
                "lovo_macro": float(sm_blk["lovo_macro"]),
                "guard_violated": bool(sm_blk["guard_violated"]),
                "retained": ok_sm,
                "decision_reason": reason_sm,
                "per_dataset": {
                    ds: {k: float(sm_blk["per_ds"][ds][k]) for k in ("ortho_1s", "ortho_5s", "ortho_mean_all")}
                    for ds in datasets
                },
            }
        )

    # 3. Single-module expressive candidates over H0.
    h2a_cand, h2a_anc, h2a_meta = _evaluate_candidate_h2a(
        scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, s_beta_by_beta_ds=s_beta_by_beta_ds, s1_1s_by_ds=s1_val_1s_by_ds, h0_cand=h0_cand
    )
    h2b_cand, h2b_anc, h2c_cand = _evaluate_candidate_h2b_and_h2c(
        scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, sweep_by_ds=sweep_by_ds, s1_1s_by_ds=s1_val_1s_by_ds, q_u=q_u
    )
    h3d_pk1, h3d_meff_pk1, h3d_meta_pk1 = _evaluate_candidate_h3_damped(
        candidate_id="H3_damped_peak1", scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, s_anchor_by_ds=pk1_by_ds, base_params_by_ds=h0_params, s1_1s_by_ds=s1_val_1s_by_ds
    )
    h3_pk1 = _evaluate_candidate_h3_simplex(
        candidate_id="H3_peak1", scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, s_anchor_by_ds=pk1_by_ds, base_params_by_ds=h0_params, s1_1s_by_ds=s1_val_1s_by_ds
    )
    h4_pk1 = _evaluate_candidate_h4(
        candidate_id="H4_peak1", scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, m_eff_by_ds=m_raw_by_ds, s_anchor_by_ds=pk1_by_ds, base_cand=h0_cand, s1_1s_by_ds=s1_val_1s_by_ds
    )

    single_expr = [h2a_cand, h2b_cand, h2c_cand, h3d_pk1, h3_pk1, h4_pk1]
    survived_map: dict[str, dict[str, Any]] = {}
    for c in single_expr:
        ok, reason = _check_occam_retention(c, h0_cand=h0_cand, parent_cands=(), datasets=datasets)
        _record_ledger(c, ok, reason)
        if ok:
            survived_map[c["candidate_id"]] = c
            surviving.append(c)

    # 4. Compound candidates on surviving H2* base(s) (and/or surviving H3* base).
    h2_bases: list[tuple[str, dict[str, Any], dict[str, np.ndarray]]] = []
    if "H2b" in survived_map:
        h2_bases.append(("H2b", h2b_cand, h2b_anc))
    if "H2a" in survived_map:
        h2_bases.append(("H2a", h2a_cand, h2a_anc))

    for h2_id, h2_c, h2_anc in h2_bases:
        cid_d = f"{h2_id}+H3_damped"
        c_d, m_eff_d, meta_d = _evaluate_candidate_h3_damped(
            candidate_id=cid_d, scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, s_anchor_by_ds=h2_anc, base_params_by_ds=h2_c["params_by_ds"], s1_1s_by_ds=s1_val_1s_by_ds
        )
        pars_d = [h2_c] + ([h3d_pk1] if "H3_damped_peak1" in survived_map else [])
        ok_d, r_d = _check_occam_retention(c_d, h0_cand=h0_cand, parent_cands=pars_d, datasets=datasets)
        _record_ledger(c_d, ok_d, r_d)
        if ok_d:
            survived_map[cid_d] = c_d
            surviving.append(c_d)

        cid_3 = f"{h2_id}+H3"
        c_3 = _evaluate_candidate_h3_simplex(
            candidate_id=cid_3, scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, s_anchor_by_ds=h2_anc, base_params_by_ds=h2_c["params_by_ds"], s1_1s_by_ds=s1_val_1s_by_ds
        )
        pars_3 = [h2_c] + ([h3_pk1] if "H3_peak1" in survived_map else [])
        ok_3, r_3 = _check_occam_retention(c_3, h0_cand=h0_cand, parent_cands=pars_3, datasets=datasets)
        _record_ledger(c_3, ok_3, r_3)
        if ok_3:
            survived_map[cid_3] = c_3
            surviving.append(c_3)

        cid_4 = f"{h2_id}+H4"
        c_4 = _evaluate_candidate_h4(
            candidate_id=cid_4, scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, m_eff_by_ds=m_raw_by_ds, s_anchor_by_ds=h2_anc, base_cand=h2_c, s1_1s_by_ds=s1_val_1s_by_ds
        )
        pars_4 = [h2_c] + ([h4_pk1] if "H4_peak1" in survived_map else [])
        ok_4, r_4 = _check_occam_retention(c_4, h0_cand=h0_cand, parent_cands=pars_4, datasets=datasets)
        _record_ledger(c_4, ok_4, r_4)
        if ok_4:
            survived_map[cid_4] = c_4
            surviving.append(c_4)

        if ok_d:
            cid_d4 = f"{h2_id}+H3_damped+H4"
            c_d4 = _evaluate_candidate_h4(
                candidate_id=cid_d4, scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, m_eff_by_ds=m_eff_d, s_anchor_by_ds=h2_anc, base_cand=c_d, s1_1s_by_ds=s1_val_1s_by_ds
            )
            pars_d4 = [c_d] + ([c_4] if ok_4 else [])
            ok_d4, r_d4 = _check_occam_retention(c_d4, h0_cand=h0_cand, parent_cands=pars_d4, datasets=datasets)
            _record_ledger(c_d4, ok_d4, r_d4)
            if ok_d4:
                survived_map[cid_d4] = c_d4
                surviving.append(c_d4)

        if ok_3:
            cid_34 = f"{h2_id}+H3+H4"
            c_34 = _evaluate_candidate_h4(
                candidate_id=cid_34, scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, m_eff_by_ds=m_raw_by_ds, s_anchor_by_ds=h2_anc, base_cand=c_3, s1_1s_by_ds=s1_val_1s_by_ds
            )
            pars_34 = [c_3] + ([c_4] if ok_4 else [])
            ok_34, r_34 = _check_occam_retention(c_34, h0_cand=h0_cand, parent_cands=pars_34, datasets=datasets)
            _record_ledger(c_34, ok_34, r_34)
            if ok_34:
                survived_map[cid_34] = c_34
                surviving.append(c_34)

    # Also check H3_damped+H4 / H3+H4 on peak1 if H3_damped/H3 survived without H2.
    if not h2_bases:
        if "H3_damped_peak1" in survived_map:
            c_d4 = _evaluate_candidate_h4(
                candidate_id="H3_damped+H4", scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, m_eff_by_ds=h3d_meff_pk1, s_anchor_by_ds=pk1_by_ds, base_cand=h3d_pk1, s1_1s_by_ds=s1_val_1s_by_ds
            )
            pars = [h3d_pk1] + ([h4_pk1] if "H4_peak1" in survived_map else [])
            ok_d4, r_d4 = _check_occam_retention(c_d4, h0_cand=h0_cand, parent_cands=pars, datasets=datasets)
            _record_ledger(c_d4, ok_d4, r_d4)
            if ok_d4:
                surviving.append(c_d4)
        if "H3_peak1" in survived_map:
            c_34 = _evaluate_candidate_h4(
                candidate_id="H3+H4", scope=scope, datasets=datasets, dataset_inputs=dataset_inputs, m_eff_by_ds=m_raw_by_ds, s_anchor_by_ds=pk1_by_ds, base_cand=h3_pk1, s1_1s_by_ds=s1_val_1s_by_ds
            )
            pars = [h3_pk1] + ([h4_pk1] if "H4_peak1" in survived_map else [])
            ok_34, r_34 = _check_occam_retention(c_34, h0_cand=h0_cand, parent_cands=pars, datasets=datasets)
            _record_ledger(c_34, ok_34, r_34)
            if ok_34:
                surviving.append(c_34)

    # 5. Rank surviving candidates under §2.2 Primary Criterion + Secondary Tie-Breaks within TIE_BAND_RAD.
    best_macro = min(float(c["macro_mean_all"]) for c in surviving)
    tie_band = [c for c in surviving if float(c["macro_mean_all"]) <= best_macro + TIE_BAND_RAD + 1e-12]

    # Compute exact fov_iou_5s only for tie-band survivors when > 1 candidate in tie band.
    iou_cache: dict[str, float] = {}
    if len(tie_band) > 1:
        for c in tie_band:
            iou_cache[c["candidate_id"]] = _compute_candidate_fov_iou_5s(c, datasets, dataset_inputs, q_u)

    def _cub_stats(c: Mapping[str, Any]) -> tuple[int, float]:
        if not cub360_val_by_ds:
            return 0, 0.0
        margins = [
            float(cub360_val_by_ds[ds]) - float(c["per_dataset"][ds]["ortho_mean_all"])
            for ds in datasets
            if ds in cub360_val_by_ds
        ]
        if not margins:
            return 0, 0.0
        all_pass = 0 if all(m > 0.0 for m in margins) else 1
        return all_pass, -min(margins)

    def _tie_rank_key(c: Mapping[str, Any]) -> tuple[int, float, float, float, int, float]:
        cub_fail, neg_worst_margin = _cub_stats(c)
        return (
            cub_fail,
            round(neg_worst_margin, 12),
            round(float(c["macro_5s"]), 12),
            round(-iou_cache.get(c["candidate_id"], 0.0), 12),
            candidate_complexity_rank(str(c["candidate_id"])),
            round(float(c["macro_mean_all"]), 12),
        )

    winner_raw = min(tie_band, key=_tie_rank_key)

    # 6. Smoothness post-check (H1a / H1b) on winning 2-way candidate (including H0 or expressive H2*/H3_damped).
    winner_final = winner_raw
    wid = str(winner_raw["candidate_id"])
    if wid in ("H0", "H2a", "H2b", "H3_damped_peak1", "H2a+H3_damped", "H2b+H3_damped"):
        if "H2b" in wid:
            anc_w = h2b_anc
        elif "H2a" in wid:
            anc_w = h2a_anc
        else:
            anc_w = pk1_by_ds

        if "H3_damped" in wid:
            m_w = {
                ds: damped_motion_anchor(
                    m_raw_by_ds[ds],
                    dataset_inputs[ds]["static_xyz"],
                    eta_max=float(winner_raw["params_by_ds"][ds]["eta_max"]),
                    tau_eta=float(winner_raw["params_by_ds"][ds]["tau_eta"]),
                )
                for ds in datasets
            }
        else:
            m_w = m_raw_by_ds

        if wid == "H0":
            w_sel = h0_sel
        else:
            w_vsum, w_cnt = {}, {}
            for ds in datasets:
                tab = _eval_2way_table_by_video(m_w[ds], anc_w[ds], gt_by_ds[ds], vids_by_ds[ds])
                w_vsum[ds] = tab["vid_sum"]
                w_cnt[ds] = tab["counts"]
            w_sel = _select_2way_full_from_table(
                scope=scope, datasets=datasets, vid_sum_by_ds=w_vsum, counts_by_ds=w_cnt, s1_1s_by_ds=s1_val_1s_by_ds
            )
        winner_final = _apply_smoothness_postcheck_2way(
            base_cand=winner_raw,
            scope=scope,
            datasets=datasets,
            m_by_ds=m_w,
            s_by_ds=anc_w,
            gt_by_ds=gt_by_ds,
            vids_by_ds=vids_by_ds,
            s1_1s_by_ds=s1_val_1s_by_ds,
            two_way_sel=w_sel,
            cub360_val_by_ds=cub360_val_by_ds,
        )

    lodo_diag = None
    if scope == "pooled" and len(datasets) >= 2:
        lodo_diag = _compute_lodo_diagnostic_pooled(
            datasets=datasets,
            dataset_inputs=dataset_inputs,
            winner_id=str(winner_final["candidate_id"]),
            s1_1s_by_ds=s1_val_1s_by_ds,
            sweep_by_ds=sweep_by_ds,
            s_beta_by_beta_ds=s_beta_by_beta_ds,
            q_u=q_u,
        )

    return {
        "scope": scope,
        "winner": winner_final,
        "winner_pre_smooth": winner_raw,
        "h0": h0_cand,
        "candidates": ledger,
        "tie_band_ids": [c["candidate_id"] for c in tie_band],
        "lodo_diagnostic": lodo_diag,
        "lovo_degenerate": h0_sel["lovo_degenerate"],
    }


# ---------------------------------------------------------------------------
# Every-Dataset Val Gate (V1-V5), Pre-Registered Scope Selection & Test Gate
# ---------------------------------------------------------------------------


def evaluate_val_gate_b2(
    *,
    datasets: Sequence[str],
    sal_source: str,
    primary_model: str,
    cand_val_by_ds: Mapping[str, Mapping[str, Any]],
    cand_trace_all_by_ds: Mapping[str, np.ndarray],
    s1_val_by_ds: Mapping[str, Mapping[str, Any]],
    s1_trace_all_by_ds: Mapping[str, np.ndarray],
    static_val_by_ds: Mapping[str, Mapping[str, Any]],
    static_trace_all_by_ds: Mapping[str, np.ndarray],
    sal_peak1_val_by_ds: Mapping[str, Mapping[str, Any]],
    sal_peak1_trace_all_by_ds: Mapping[str, np.ndarray],
    hselect_val_by_ds: Mapping[str, Mapping[str, Any]] | None,
    hselect_trace_all_by_ds: Mapping[str, np.ndarray] | None,
    cub360_val_by_ds: Mapping[str, Mapping[str, Any]] | None,
    cub360_trace_all_by_ds: Mapping[str, np.ndarray] | None,
    track_val_by_ds: Mapping[str, Mapping[str, Any]] | None,
    track_trace_all_by_ds: Mapping[str, np.ndarray] | None,
    cf_other_val_by_ds: Mapping[str, Mapping[str, Any]],
    cf_time_val_by_ds: Mapping[str, Mapping[str, Any]],
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate mandatory Every-Dataset Val Gate (V1-V5) -> PASS_TO_FREEZE or STOP_FOR_RESEARCHER."""
    ds_list = list(datasets)
    stop_reasons: list[str] = []

    def _as_1d_trace_mean(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        return np.mean(a, axis=1) if a.ndim == 2 else a

    def _ci_vs(ds: str, base_traces: Mapping[str, np.ndarray] | None) -> tuple[float, float, float] | None:
        if base_traces is None or ds not in base_traces:
            return None
        return paired_bootstrap_ci(
            _as_1d_trace_mean(cand_trace_all_by_ds[ds]),
            _as_1d_trace_mean(base_traces[ds]),
            n_boot=n_boot,
            seed=seed,
        )

    # V1: Beats cub360_style on EVERY dataset val mean_all (gt_sal only; N/A on cb_sal).
    v1_details: dict[str, Any] = {}
    if sal_source == "cb_sal":
        v1_applicable = False
        v1_passed = True
        v1_status = "N/A (cb_sal)"
    else:
        v1_applicable = True
        v1_passed = True
        for ds in ds_list:
            cub_r = None if cub360_val_by_ds is None else cub360_val_by_ds.get(ds)
            if cub_r is None:
                v1_passed = False
                v1_details[ds] = {"passed": False, "reason": "missing_cub360_style"}
                continue
            cand_all = float(cand_val_by_ds[ds]["ortho_rad_mean_all"])
            cub_all = float(cub_r["ortho_rad_mean_all"])
            delta = cand_all - cub_all
            ci = _ci_vs(ds, cub360_trace_all_by_ds)
            ci_hi = ci[2] if ci is not None else delta
            ok_ds = (delta < 0.0) and ((ci_hi < 0.0) or (delta <= -V1_EFFECT_MIN_MARGIN_RAD))
            if not ok_ds:
                v1_passed = False
            v1_details[ds] = {
                "cand_mean_all": cand_all,
                "cub360_mean_all": cub_all,
                "delta": delta,
                "bootstrap_ci": list(ci) if ci is not None else None,
                "passed": bool(ok_ds),
            }
        v1_status = "PASS" if v1_passed else "FAIL"
        if not v1_passed:
            stop_reasons.append("STOP_CONDITION_2A_CUB360")

    # V2: Strictly beats hselect, S1 zeroshot, static, and sal_only_peak1 on EVERY dataset (ci95_hi < 0).
    v2_details: dict[str, Any] = {}
    v2_passed = True
    baselines_v2 = [
        ("hselect", hselect_val_by_ds, hselect_trace_all_by_ds),
        ("s1_zeroshot", s1_val_by_ds, s1_trace_all_by_ds),
        ("static", static_val_by_ds, static_trace_all_by_ds),
        ("sal_only_peak1", sal_peak1_val_by_ds, sal_peak1_trace_all_by_ds),
    ]
    for ds in ds_list:
        cand_all = float(cand_val_by_ds[ds]["ortho_rad_mean_all"])
        ds_blk: dict[str, Any] = {}
        for bname, b_recs, b_traces in baselines_v2:
            br = None if b_recs is None else b_recs.get(ds)
            if br is None:
                v2_passed = False
                ds_blk[bname] = {"passed": False, "reason": f"missing_{bname}"}
                continue
            b_all = float(br["ortho_rad_mean_all"])
            delta = cand_all - b_all
            ci = _ci_vs(ds, b_traces)
            ok_b = (delta < 0.0) and (ci is not None and ci[2] < 0.0)
            if not ok_b:
                v2_passed = False
            ds_blk[bname] = {
                "cand_mean_all": cand_all,
                "baseline_mean_all": b_all,
                "delta": delta,
                "bootstrap_ci": list(ci) if ci is not None else None,
                "passed": bool(ok_b),
            }
        v2_details[ds] = ds_blk
    if not v2_passed:
        stop_reasons.append("V2_SIMPLE_OR_SINGLE_MODAL_FAIL")

    # V3: TRACK check on xu_pami18/val.
    v3_details: dict[str, Any] = {}
    if "xu_pami18" not in ds_list:
        v3_applicable = False
        v3_passed = True
        v3_status = "N/A (xu_pami18 not in active datasets)"
    else:
        v3_applicable = True
        tr_r = None if track_val_by_ds is None else track_val_by_ds.get("xu_pami18")
        if tr_r is None:
            v3_passed = False
            v3_status = "FAIL (missing_track_pytorch)"
            v3_details = {"passed": False, "reason": "missing_track_pytorch"}
            stop_reasons.append("STOP_CONDITION_2B_TRACK_MISSING")
        else:
            cand_xu = float(cand_val_by_ds["xu_pami18"]["ortho_rad_mean_all"])
            tr_xu = float(tr_r["ortho_rad_mean_all"])
            delta_tr = cand_xu - tr_xu
            ci_tr = _ci_vs("xu_pami18", track_trace_all_by_ds)
            ci_lo = ci_tr[1] if ci_tr is not None else delta_tr
            clearly_loses = (delta_tr > V3_TRACK_MAX_REGRESSION_RAD) and (ci_lo > 0.0)
            v3_passed = not clearly_loses
            v3_status = "PASS" if v3_passed else "FAIL"
            v3_details = {
                "cand_xu_mean_all": cand_xu,
                "track_xu_mean_all": tr_xu,
                "delta": delta_tr,
                "bootstrap_ci": list(ci_tr) if ci_tr is not None else None,
                "clearly_loses": bool(clearly_loses),
                "passed": bool(v3_passed),
            }
            if not v3_passed:
                stop_reasons.append("STOP_CONDITION_2B_TRACK")

    # V4: Short-horizon 1s guard + CF specificity (`factual < cf_other_video` and `factual < cf_time_shuffle`).
    v4_details: dict[str, Any] = {}
    v4_passed = True
    for ds in ds_list:
        c_rec = cand_val_by_ds[ds]
        s1_1s = float(s1_val_by_ds[ds]["ortho_rad_1s"])
        c_1s = float(c_rec["ortho_rad_1s"])
        c_all = float(c_rec["ortho_rad_mean_all"])
        cf_ov_all = float(cf_other_val_by_ds[ds]["ortho_rad_mean_all"])
        cf_ts_all = float(cf_time_val_by_ds[ds]["ortho_rad_mean_all"])
        ok_1s = c_1s <= s1_1s + SHORT_HORIZON_GUARD_RAD
        ok_ov = c_all < cf_ov_all
        ok_ts = c_all < cf_ts_all
        ok_ds = bool(ok_1s and ok_ov and ok_ts)
        if not ok_ds:
            v4_passed = False
        v4_details[ds] = {
            "cand_1s": c_1s,
            "s1_1s": s1_1s,
            "ok_1s_guard": ok_1s,
            "cand_mean_all": c_all,
            "cf_other_video_mean_all": cf_ov_all,
            "ok_cf_other_video": ok_ov,
            "cf_time_shuffle_mean_all": cf_ts_all,
            "ok_cf_time_shuffle": ok_ts,
            "passed": ok_ds,
        }
    if not v4_passed:
        stop_reasons.append("V4_1S_OR_CF_FAIL")

    # V5: Hygiene & bs=1 CPU latency (<= 10.0 ms).
    v5_details: dict[str, Any] = {}
    v5_passed = True
    for ds in ds_list:
        c_rec = cand_val_by_ds[ds]
        n_fb = int(c_rec.get("n_norm_fallbacks", 0))
        n_orig = int(c_rec.get("n_origins", 1))
        horizon = int(c_rec.get("horizon_steps", DEFAULT_PROTOCOL.HORIZON_STEPS))
        fb_frac = float(n_fb) / float(max(1, n_orig * horizon))
        norm_err = float(c_rec.get("max_norm_err", 0.0))
        p50_ms = c_rec.get("fusion_bs1_ms_p50")
        ok_fb = fb_frac < V5_MAX_FALLBACK_FRAC
        ok_norm = norm_err < 1e-6
        ok_lat = True if p50_ms is None else (float(p50_ms) <= V5_MAX_FUSION_BS1_P50_MS)
        ok_ds = bool(ok_fb and ok_norm and ok_lat)
        if not ok_ds:
            v5_passed = False
        v5_details[ds] = {
            "n_norm_fallbacks": n_fb,
            "fallback_frac": fb_frac,
            "ok_fallback_frac": ok_fb,
            "max_norm_err": norm_err,
            "ok_unit_norm": ok_norm,
            "fusion_bs1_ms_p50": p50_ms,
            "ok_latency_p50": ok_lat,
            "passed": ok_ds,
        }
    if not v5_passed:
        stop_reasons.append("V5_HYGIENE_OR_LATENCY_FAIL")

    all_passed = bool(v1_passed and v2_passed and v3_passed and v4_passed and v5_passed)
    verdict = "PASS_TO_FREEZE" if all_passed else "STOP_FOR_RESEARCHER"
    return {
        "val_gate_verdict": verdict,
        "primary_model": primary_model,
        "sal_source": sal_source,
        "datasets": ds_list,
        "stop_reasons": stop_reasons,
        "V1_cub360_style": {"applicable": v1_applicable, "status": v1_status, "passed": v1_passed, "per_dataset": v1_details},
        "V2_simple_and_single_modal": {"passed": v2_passed, "per_dataset": v2_details},
        "V3_track_xu_pami18": {"applicable": v3_applicable, "status": v3_status, "passed": v3_passed, "details": v3_details},
        "V4_1s_and_cf_specificity": {"passed": v4_passed, "per_dataset": v4_details},
        "V5_hygiene_and_latency": {"passed": v5_passed, "per_dataset": v5_details},
    }


def select_scope_b2(
    *,
    scope_results: Mapping[str, Mapping[str, Any]],
    gate_by_scope: Mapping[str, Mapping[str, Any]],
    datasets: Sequence[str],
) -> dict[str, Any]:
    """Apply pre-registered §3.1 scope selection between `pooled` and `per_dataset`."""
    eligible = {sc: (gate_by_scope[sc]["val_gate_verdict"] == "PASS_TO_FREEZE") for sc in scope_results}

    def _worst_cub_margin(sc: str) -> float | None:
        v1 = gate_by_scope[sc]["V1_cub360_style"]
        if not v1.get("applicable", False):
            return None
        margins = [
            float(v1["per_dataset"][ds]["cub360_mean_all"]) - float(v1["per_dataset"][ds]["cand_mean_all"])
            for ds in datasets
            if ds in v1["per_dataset"] and "cub360_mean_all" in v1["per_dataset"][ds]
        ]
        return min(margins) if margins else None

    if "pooled" in scope_results and "per_dataset" in scope_results:
        e_pool = eligible["pooled"]
        e_pd = eligible["per_dataset"]
        m_pool = float(scope_results["pooled"]["winner"]["macro_mean_all"])
        m_pd = float(scope_results["per_dataset"]["winner"]["macro_mean_all"])
        macro_gain = m_pool - m_pd
        wm_pool = _worst_cub_margin("pooled")
        wm_pd = _worst_cub_margin("per_dataset")
        cub_margin_gain = (wm_pd - wm_pool) if (wm_pd is not None and wm_pool is not None) else 0.0

        if e_pool and e_pd:
            if macro_gain >= PER_DATASET_SCOPE_MARGIN_RAD - 1e-12 or cub_margin_gain >= PER_DATASET_SCOPE_MARGIN_RAD - 1e-12:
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
            locked_scope = "per_dataset" if macro_gain >= PER_DATASET_SCOPE_MARGIN_RAD - 1e-12 else "pooled"
            reason = "neither_scope_gate_eligible"
    else:
        locked_scope = next(iter(scope_results))
        macro_gain = 0.0
        cub_margin_gain = 0.0
        reason = "single_scope_evaluated"

    return {
        "locked_scope": locked_scope,
        "locked_method_id": str(scope_results[locked_scope]["winner"]["candidate_id"]),
        "locked_method_name": str(scope_results[locked_scope]["winner"]["method_name"]),
        "eligible_by_scope": eligible,
        "macro_gain_per_ds_vs_pooled": float(macro_gain),
        "worst_cub_margin_gain_per_ds_vs_pooled": float(cub_margin_gain),
        "reason": reason,
        "val_gate_verdict": str(gate_by_scope[locked_scope]["val_gate_verdict"]),
    }


def build_frozen_weights_curves(
    *,
    sal_source: str,
    locked_method_name: str,
    locked_scope: str,
    datasets: Sequence[str],
    models: Sequence[str],
    params_by_model_and_scope: Mapping[str, Mapping[str, Mapping[str, Any]]],
    val_metrics_by_model_scope_ds: Mapping[tuple[str, str, str], Mapping[str, Any]],
    h0_weights_by_model_and_ds: Mapping[str, Mapping[str, list[float]]],
    hselect_xover_by_model_and_ds: Mapping[str, Mapping[str, float | None]],
    val_inputs_by_model: Mapping[str, Mapping[str, Mapping[str, Any]]],
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> dict[str, Any]:
    """Build machine-readable `frozen_weights_curves.json` matching §7.1 contract."""
    horizons_sec = [round((h + 1) * float(dt_sec), 4) for h in range(horizon)]

    def _entry_for(
        mod: str,
        ds_key: str,
        params: Mapping[str, Any],
        h0_w: list[float],
        xover: float | None,
        val_mean_all: float,
        ds_list_for_iqr: Sequence[str],
    ) -> dict[str, Any]:
        if _is_h2c_params(params):
            w_eff = list(params["w_eff_norm"])
            w_mot = list(w_eff)
            w_st = [0.0] * horizon
            w_sal = [float(1.0 - w) for w in w_eff]
            iqr_lo = None
            iqr_hi = None
            aux = {
                "beta": params["beta"],
                "kappa_h": params["kappa_h"],
                "smooth_reg": params.get("smooth_reg", "none"),
                "lambda_tv": params.get("lambda_tv"),
            }
            extra = {"empirical_motion_share": list(params.get("empirical_motion_share", w_eff))}
        else:
            w_mot_raw = np.asarray(params["w_motion"], dtype=np.float64)
            w_st_raw = np.asarray(params.get("w_static", [0.0] * horizon), dtype=np.float64)
            w_sal_raw = np.asarray(params.get("w_content", 1.0 - w_mot_raw - w_st_raw), dtype=np.float64)
            eta_max = float(params.get("eta_max", 0.0))
            tau_eta = float(params.get("tau_eta", 1.0))

            if eta_max > 0.0 and not np.any(w_st_raw > 0.0):
                eta_h = damped_horizon_schedule(eta_max, tau_eta, horizon=horizon, dt_sec=dt_sec)
                w_mot = [float(w_mot_raw[h] * (1.0 - eta_h[h])) for h in range(horizon)]
                w_st = [float(w_mot_raw[h] * eta_h[h]) for h in range(horizon)]
                w_sal = [float(w_sal_raw[h]) for h in range(horizon)]
            else:
                w_mot = [float(x) for x in w_mot_raw]
                w_st = [float(x) for x in w_st_raw]
                w_sal = [float(x) for x in w_sal_raw]

            w_own_base = w_mot_raw + w_st_raw
            gamma_u = float(params.get("gamma_u", 0.0))
            gamma_c = float(params.get("gamma_c", 0.0))
            if (gamma_u != 0.0 or gamma_c != 0.0) and params.get("standardizer") is not None:
                w_means = []
                w_samples = []
                for ds_i in ds_list_for_iqr:
                    inp_i = val_inputs_by_model[mod][ds_i]
                    s_t, c_t = standardize_h4_covariates(
                        inp_i["pred_spread_rad"], inp_i["concentration"], params["standardizer"]
                    )
                    w_ih = apply_h4_gate_weights(w_own_base, s_t, c_t, gamma_u=gamma_u, gamma_c=gamma_c)
                    w_means.append(np.mean(w_ih, axis=0))
                    w_samples.append(w_ih)
                w_eff = [float(x) for x in np.mean(w_means, axis=0)]
                all_w = np.concatenate(w_samples, axis=0)
                iqr_lo = [float(x) for x in np.percentile(all_w, 25, axis=0)]
                iqr_hi = [float(x) for x in np.percentile(all_w, 75, axis=0)]
            else:
                w_eff = [float(w_mot[h] + w_st[h]) for h in range(horizon)]
                iqr_lo = None
                iqr_hi = None

            aux = {
                "beta": params.get("beta", "inf"),
                "kappa_loc": float(params.get("kappa_loc", 0.0)),
                "eta_max": eta_max,
                "tau_eta": tau_eta,
                "gamma_u": gamma_u,
                "gamma_c": gamma_c,
                "geom": params.get("geom", "chordal"),
                "smooth_reg": params.get("smooth_reg", "none"),
            }
            extra = {}

        out = {
            "w_motion": w_mot,
            "w_static": w_st,
            "w_content": w_sal,
            "w_motion_effective": w_eff,
            "w_motion_iqr_lo": iqr_lo,
            "w_motion_iqr_hi": iqr_hi,
            "w_motion_h0_unconstrained": [float(x) for x in h0_w],
            "hselect_crossover_sec": xover,
            "aux_params": aux,
            "val_ortho_mean_all": float(val_mean_all),
        }
        out.update(extra)
        return out

    curves: dict[str, dict[str, Any]] = {}
    for mod in models:
        mod_curves: dict[str, Any] = {}
        active_params_map = params_by_model_and_scope[mod][locked_scope]
        for ds in datasets:
            p_ds = active_params_map[ds] if locked_scope == "per_dataset" else active_params_map["pooled"]
            val_m = float(val_metrics_by_model_scope_ds[(mod, locked_scope, ds)]["ortho_mean_all"])
            mod_curves[ds] = _entry_for(
                mod,
                ds,
                p_ds,
                h0_weights_by_model_and_ds[mod][ds],
                hselect_xover_by_model_and_ds[mod].get(ds),
                val_m,
                [ds],
            )
        if "pooled" in params_by_model_and_scope[mod]:
            p_pool = params_by_model_and_scope[mod]["pooled"]["pooled"]
            pool_mean = float(
                np.mean([val_metrics_by_model_scope_ds[(mod, "pooled", ds)]["ortho_mean_all"] for ds in datasets])
            )
            h0_pool = np.mean([h0_weights_by_model_and_ds[mod][ds] for ds in datasets], axis=0).tolist()
            mod_curves["pooled"] = _entry_for(
                mod,
                "pooled",
                p_pool,
                h0_pool,
                None,
                pool_mean,
                datasets,
            )
        curves[mod] = mod_curves

    return {
        "schema_version": "1.0",
        "sal_source": sal_source,
        "locked_method": locked_method_name,
        "locked_scope": locked_scope,
        "horizons_sec": horizons_sec,
        "curves": curves,
    }


def probe_horizon_blend_latency_bs1(
    *,
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    static_xyz: np.ndarray,
    origin_indices: np.ndarray,
    pair_keys: Sequence[tuple[str, str]],
    params: Mapping[str, Any],
    peak1_seq_by_pair: Mapping[tuple[str, str], np.ndarray] | None = None,
    conc_seq_by_pair: Mapping[tuple[str, str], np.ndarray] | None = None,
    sal_seq_by_pair: Mapping[tuple[str, str], np.ndarray] | None = None,
    q: np.ndarray | None = None,
    n_warmup: int = 10,
    n_probe: int = 200,
) -> tuple[float, float]:
    """Measure single-origin (`bs=1`) CPU fusion latency including `[oi+1:oi+1+H]` slicing."""
    n_avail, horizon, _ = pred_xyz.shape
    if n_avail == 0:
        raise ValueError("Cannot probe fusion latency on zero origins")
    q_u = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)

    is_h2c = _is_h2c_params(params)
    sal_mode = "vmf_horizon" if is_h2c else str(params.get("sal_mode", "peak1"))
    needs_full_sal = is_h2c or sal_mode in ("sal_power", "sphere_post")
    if needs_full_sal and sal_seq_by_pair is None:
        raise ValueError(f"sal_seq_by_pair is required for latency probe of {sal_mode}")
    if not needs_full_sal and (peak1_seq_by_pair is None or conc_seq_by_pair is None):
        raise ValueError("peak1_seq_by_pair and conc_seq_by_pair are required for peak1 latency probe")

    probe_idx = np.linspace(0, n_avail - 1, num=min(n_probe, n_avail), dtype=np.int64)
    warmup_idx = np.arange(min(n_warmup, n_avail), dtype=np.int64)

    # Pre-bind scalar arrays/constants where static across origins, while slicing & running math inside `_run_one`.
    if not is_h2c:
        w_mot = np.asarray(params["w_motion"], dtype=np.float64)[None, :]
        w_st = np.asarray(params.get("w_static", [0.0] * horizon), dtype=np.float64)[None, :]
        w_sal = np.asarray(params.get("w_content", 1.0 - w_mot[0] - w_st[0]), dtype=np.float64)[None, :]
        geom = str(params.get("geom", "chordal"))
        eta_max = float(params.get("eta_max", 0.0))
        tau_eta = float(params.get("tau_eta", 1.0))
        gamma_u = float(params.get("gamma_u", 0.0))
        gamma_c = float(params.get("gamma_c", 0.0))
        std = params.get("standardizer")
        has_simplex = bool(np.any(w_st > 0.0))
        beta_v = parse_beta(params.get("beta", math.inf))
        kappa_loc = float(params.get("kappa_loc", 0.0))
    else:
        beta_v = parse_beta(params.get("beta", 1.0))
        k_vec = parse_kappa_list(params["kappa_h"])

    def _run_one(idx: int) -> np.ndarray:
        oi = int(origin_indices[idx])
        pk = pair_keys[idx]
        m_1 = pred_xyz[idx : idx + 1]
        s_1 = pred_spread_rad[idx : idx + 1]
        p0_1 = static_xyz[idx : idx + 1]

        if is_h2c:
            assert sal_seq_by_pair is not None
            sal_1 = np.asarray(sal_seq_by_pair[pk][oi + 1 : oi + 1 + horizon], dtype=np.float64)
            s_t = normalize_saliency_distribution(sal_1)
            log_sal = np.log(s_t + VMF_SAL_FLOOR)
            dots = m_1[0] @ q_u.T
            out_h = np.empty((horizon, 3), dtype=np.float64)
            for h in range(horizon):
                if math.isinf(float(k_vec[h])):
                    out_h[h] = m_1[0, h]
                else:
                    out_h[h], _ = _posterior_from_dots_and_logsal(
                        dots[h : h + 1], log_sal[h : h + 1], q_u, beta=beta_v, kappa=float(k_vec[h])
                    )
            return out_h[None, :, :]

        if needs_full_sal:
            assert sal_seq_by_pair is not None
            sal_1 = np.asarray(sal_seq_by_pair[pk][oi + 1 : oi + 1 + horizon], dtype=np.float64)
            if sal_mode == "sal_power" and kappa_loc == 0.0:
                s_anc = compute_sal_power_anchor(sal_1, beta=beta_v, q=q_u)[None, :, :]
            else:
                s_t = normalize_saliency_distribution(sal_1)
                log_sal = np.log(s_t + VMF_SAL_FLOOR)
                dots = m_1[0] @ q_u.T
                s_flat, _ = _posterior_from_dots_and_logsal(dots, log_sal, q_u, beta=beta_v, kappa=kappa_loc)
                s_anc = s_flat[None, :, :]
            c_1 = extract_spherical_saliency_features(sal_1, q=q_u)["concentration"][None, :] if (gamma_u != 0.0 or gamma_c != 0.0) else None
        else:
            assert peak1_seq_by_pair is not None and conc_seq_by_pair is not None
            s_anc = peak1_seq_by_pair[pk][oi + 1 : oi + 1 + horizon][None, :, :]
            c_1 = conc_seq_by_pair[pk][oi + 1 : oi + 1 + horizon][None, :]

        m_eff = damped_motion_anchor(m_1, p0_1, eta_max=eta_max, tau_eta=tau_eta) if eta_max > 0.0 else m_1

        if (gamma_u != 0.0 or gamma_c != 0.0) and std is not None and c_1 is not None:
            st_s, st_c = standardize_h4_covariates(s_1, c_1, std)
            w_own = w_mot + w_st if has_simplex else w_mot
            w_ih = apply_h4_gate_weights(w_own, st_s, st_c, gamma_u=gamma_u, gamma_c=gamma_c)
            if has_simplex:
                a_st = np.where(w_own > 1e-12, w_st / np.maximum(w_own, 1e-12), 0.0)
                return blend_chordal_3way(m_eff, p0_1, s_anc, w_ih * (1.0 - a_st), w_ih * a_st, 1.0 - w_ih)
            return blend_2way(m_eff, s_anc, w_ih, geom=geom)
        if has_simplex:
            return blend_chordal_3way(m_eff, p0_1, s_anc, w_mot, w_st, w_sal)
        return blend_2way(m_eff, s_anc, w_mot, geom=geom)

    for idx in warmup_idx.tolist():
        _run_one(idx)

    times_ms: list[float] = []
    for idx in probe_idx.tolist():
        t0 = time.perf_counter()
        _run_one(idx)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(times_ms, 50))
    p95 = float(np.percentile(times_ms, 95))
    return round(p50, 6), round(p95, 6)


def evaluate_test_gate_b2(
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
    """Build post-test audit (`test_gate_check.json`) with paired CIs and xu_pami18/test TRACK check."""
    per_split_checks: dict[str, Any] = {}
    stop_reasons: list[str] = []

    for ds, sp in ds_split_pairs:
        key_tag = f"{ds}__{sp}"
        m_rec = main_rec_by_ds_sp[(ds, sp)]
        m_tr = main_trace_all_by_ds_sp[(ds, sp)]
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
            tr_map = baseline_traces_by_name.get(bname, {})
            b_tr = tr_map.get((ds, sp))
            ci_all = None
            if b_tr is not None and b_tr.shape == m_tr.shape:
                ci_all = list(paired_bootstrap_ci(m_tr, b_tr, n_boot=n_boot, seed=seed))
            comparisons[bname] = {
                "baseline_mean_all": b_all,
                "baseline_5s": b_5s,
                "delta_mean_all": m_all - b_all,
                "delta_5s": m_5s - b_5s,
                "bootstrap_ci_mean_all": ci_all,
            }

        per_split_checks[key_tag] = {
            "dataset": ds,
            "split": sp,
            "test_provenance": provenance_by_ds_sp.get((ds, sp), "unknown"),
            "main_mean_all": m_all,
            "main_5s": m_5s,
            "main_1s": m_1s,
            "comparisons": comparisons,
        }

    # Official post-test TRACK check on xu_pami18/test (Stop Condition #2B).
    xu_track_check: dict[str, Any]
    if ("xu_pami18", "test") in main_rec_by_ds_sp:
        xu_comp = per_split_checks["xu_pami18__test"]["comparisons"].get("track_pytorch")
        if xu_comp is None:
            xu_track_check = {"applicable": True, "status": "MISSING_TRACK", "passed": False}
            stop_reasons.append("STOP_CONDITION_2B_TRACK_MISSING_TEST")
        else:
            d_tr = float(xu_comp["delta_mean_all"])
            ci_tr = xu_comp["bootstrap_ci_mean_all"]
            ci_lo = float(ci_tr[1]) if ci_tr is not None else d_tr
            clearly_loses = (d_tr > V3_TRACK_MAX_REGRESSION_RAD) and (ci_lo > 0.0)
            xu_track_check = {
                "applicable": True,
                "delta_mean_all": d_tr,
                "bootstrap_ci_mean_all": ci_tr,
                "clearly_loses": bool(clearly_loses),
                "passed": not clearly_loses,
                "status": "PASS" if not clearly_loses else "FAIL",
            }
            if clearly_loses:
                stop_reasons.append("STOP_CONDITION_2B_TRACK_TEST")
    else:
        xu_track_check = {"applicable": False, "passed": True, "status": "N/A"}

    return {
        "sal_source": sal_source,
        "primary_model": primary_model,
        "post_test_verdict": "PASS" if not stop_reasons else "STOP_FOR_RESEARCHER",
        "stop_reasons": stop_reasons,
        "xu_pami18_track_check": xu_track_check,
        "per_split": per_split_checks,
    }
