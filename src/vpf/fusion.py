"""Training-free spherical fusion methods, val-only calibration, val-gates, and CPU latency probes.

All operations use pure NumPy in float64 on S^2 with zero torch/chronos/timesfm imports.
Implements the four Stage S2 fusion candidates:
- F1: `ugate_slerp` (uncertainty- & concentration-gated geodesic SLERP)
- F2: `vmf_bayes` (probabilistic von Mises-Fisher motion x full-sphere saliency Bayes pooling)
- F3: `tri_anchor_blend` (uncertainty-gated 3-way spherical blend: motion + static + saliency peak)
- F4: `tangent_residual` (closed-form val-calibrated tangent-plane residual correction)
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np

from vpf.coords import unit_renorm
from vpf.metrics import fibonacci_sphere, orthodromic_distance_rad
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, normalize_xyz
from vpf.saliency import GT_SAL_SIGMA_RAD, compute_gaussian_saliency_kernel, slice_future_wrap

FUSION_METHODS: tuple[str, ...] = (
    "ugate_slerp",
    "vmf_bayes",
    "tri_anchor_blend",
    "tangent_residual",
)
CAL_SCOPES: tuple[str, ...] = ("pooled", "per_dataset")
ABLATION_VARIANTS: tuple[str, ...] = (
    "ablate_no_content",
    "ablate_no_ugate",
    "ablate_no_conc",
    "ablate_equal_weights",
    "ablate_cf_other_video",
    "ablate_cf_time_shuffle",
)

# Fixed structural constants (never tuned).
VMF_S_MIN_RAD: float = 0.05
VMF_SAL_FLOOR: float = 1e-8
TRI_SPREAD_REF_RAD: float = 0.5 * np.pi
TANGENT_RIDGE: float = 1e-6

# Discrete val-only calibration grids.
UGATE_ALPHA_GRID: tuple[float, ...] = tuple(i / 10.0 for i in range(11))
UGATE_TAU_GRID: tuple[float, ...] = (0.10, 0.25, 0.50, 1.00, 2.00)
VMF_KAPPA0_GRID: tuple[float, ...] = (0.10, 0.25, 0.50, 1.00, 2.00, 4.00)
VMF_BETA_GRID: tuple[float, ...] = (0.0, 0.25, 0.50, 1.00, 1.50, 2.00, 3.00)
TRI_ANCHOR_GRID: tuple[tuple[float, float], ...] = tuple(
    (i / 10.0, j / 10.0) for i in range(11) for j in range(11 - i)
)

# Pre-registered selection, gate, bootstrap, and latency thresholds.
SHORT_HORIZON_GUARD_RAD: float = 0.020
PER_DATASET_SCOPE_MARGIN_RAD: float = 0.015
TIE_BAND_5S_RAD: float = 0.005
VAL_GATE_MIN_IMPROVEMENT_RAD: float = 0.020
VAL_GATE_MAX_OTHER_REGRESSION_RAD: float = 0.010
BOOTSTRAP_SAMPLES: int = 2000
BOOTSTRAP_SEED: int = 42
REALTIME_BUDGET_MS: float = 200.0


def validate_fusion_method(method: str) -> str:
    if method not in FUSION_METHODS:
        raise ValueError(f"Unknown fusion method {method!r}; expected one of {FUSION_METHODS}")
    return method


def validate_cal_scope(scope: str) -> str:
    if scope not in CAL_SCOPES:
        raise ValueError(f"Unknown calibration scope {scope!r}; expected one of {CAL_SCOPES}")
    return scope


def _as_unit_preserving_exact(xyz: np.ndarray) -> np.ndarray:
    """Return unit-normalized float64 vectors while preserving already-unit inputs bit-for-bit."""
    raw = np.asarray(xyz, dtype=np.float64)
    unit = normalize_xyz(raw)
    already_unit = np.all(np.isfinite(raw), axis=-1) & (np.abs(np.linalg.norm(raw, axis=-1) - 1.0) < 1e-13)
    return np.where(already_unit[..., None], raw, unit)


def _broadcast_static_anchor(static_xyz: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Normalize and broadcast `(..., 3)` or `(N, 3)` static anchor to match `target_shape` `(..., 3)`."""
    p0 = normalize_xyz(np.asarray(static_xyz, dtype=np.float64))
    if p0.shape == target_shape:
        return p0
    if len(target_shape) >= 2 and p0.ndim == len(target_shape) - 1 and p0.shape == (*target_shape[:-2], 3):
        return np.broadcast_to(p0[..., None, :], target_shape)
    return np.broadcast_to(p0, target_shape)


def slerp_unit(
    a_xyz: np.ndarray,
    b_xyz: np.ndarray,
    weight: np.ndarray | float,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Geodesic SLERP on S^2 from `a_xyz` toward `b_xyz` with interpolation weight in [0, 1]."""
    a_exact = _as_unit_preserving_exact(a_xyz)
    b_exact = _as_unit_preserving_exact(b_xyz)
    a_bcast, b_bcast = np.broadcast_arrays(a_exact, b_exact)
    lead_shape = a_bcast.shape[:-1]

    w_arr = np.broadcast_to(np.clip(np.asarray(weight, dtype=np.float64), 0.0, 1.0), lead_shape)
    dots = np.clip(np.sum(a_bcast * b_bcast, axis=-1), -1.0, 1.0)
    cross_norm = np.linalg.norm(np.cross(a_bcast, b_bcast), axis=-1)
    omega = np.arctan2(cross_norm, dots)

    linear_mask = (omega < 1e-4) | (omega > np.pi - 1e-4)
    sin_om = np.where(linear_mask, 1.0, np.sin(omega))

    w_a = np.where(linear_mask, 1.0 - w_arr, np.sin((1.0 - w_arr) * omega) / sin_om)
    w_b = np.where(linear_mask, w_arr, np.sin(w_arr * omega) / sin_om)
    u = w_a[..., None] * a_bcast + w_b[..., None] * b_bcast

    out, n_fb = unit_renorm(u, fallback_xyz=a_bcast, eps=1e-8)
    out = np.where((w_arr <= 0.0)[..., None], a_bcast, out)
    out = np.where((w_arr >= 1.0)[..., None], b_bcast, out)
    return (out, n_fb) if return_fallbacks else out


def log_map_sphere(base_xyz: np.ndarray, target_xyz: np.ndarray) -> np.ndarray:
    """Spherical logarithm map log_a(b) in T_a S^2; returns 0 at coincident or antipodal pairs."""
    a_u = normalize_xyz(np.asarray(base_xyz, dtype=np.float64))
    b_u = normalize_xyz(np.asarray(target_xyz, dtype=np.float64))
    a_bcast, b_bcast = np.broadcast_arrays(a_u, b_u)

    dots = np.clip(np.sum(a_bcast * b_bcast, axis=-1), -1.0, 1.0)
    proj = b_bcast - dots[..., None] * a_bcast
    proj_norm = np.linalg.norm(proj, axis=-1)
    theta = np.arctan2(proj_norm, dots)

    valid = (dots <= 1.0 - 1e-12) & (dots >= -1.0 + 1e-6) & (proj_norm >= 1e-12)
    dir_vec = np.where(valid[..., None], proj / np.maximum(proj_norm[..., None], 1e-12), 0.0)
    return np.where(valid[..., None], theta[..., None] * dir_vec, 0.0)


def exp_map_sphere(
    base_xyz: np.ndarray,
    tangent_vec: np.ndarray,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Spherical exponential map exp_a(v) from T_a S^2 onto S^2 with unit renormalization."""
    a_u = normalize_xyz(np.asarray(base_xyz, dtype=np.float64))
    v_raw = np.asarray(tangent_vec, dtype=np.float64)
    a_bcast, v_bcast = np.broadcast_arrays(a_u, v_raw)

    finite_v = np.all(np.isfinite(v_bcast), axis=-1)
    v_safe = np.where(finite_v[..., None], v_bcast, 0.0)
    v_tan = v_safe - np.sum(v_safe * a_bcast, axis=-1, keepdims=True) * a_bcast
    theta = np.linalg.norm(v_tan, axis=-1)

    small = theta < 1e-8
    dir_v = np.where(small[..., None], 0.0, v_tan / np.maximum(theta[..., None], 1e-12))
    out_rot = np.cos(theta)[..., None] * a_bcast + np.sin(theta)[..., None] * dir_v
    out_lin = a_bcast + v_tan
    cand = np.where(small[..., None], out_lin, out_rot)
    cand = np.where(finite_v[..., None], cand, 0.0)
    cand = np.where(((theta == 0.0) & finite_v)[..., None], a_bcast, cand)

    out, n_fb = unit_renorm(cand, fallback_xyz=a_bcast, eps=1e-8)
    return (out, n_fb) if return_fallbacks else out


def normalize_saliency_distribution(sal_map: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize `(..., N_q)` non-negative saliency map to probability weights (uniform if all zero)."""
    sal = np.maximum(np.asarray(sal_map, dtype=np.float64), 0.0)
    n_q = sal.shape[-1]
    if n_q == 0:
        raise ValueError("Saliency map must have non-zero last dimension")
    denom = np.sum(sal, axis=-1, keepdims=True)
    uniform = 1.0 / float(n_q)
    return np.where(denom > eps, sal / np.maximum(denom, eps), uniform)


def fuse_ugate_slerp(
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    peak1_xyz: np.ndarray,
    concentration: np.ndarray,
    *,
    alpha: float,
    tau: float,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Candidate F1: Uncertainty- and concentration-gated geodesic SLERP."""
    if alpha < 0.0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    if tau < 0.0:
        raise ValueError(f"tau must be >= 0, got {tau}")

    s = np.clip(np.asarray(pred_spread_rad, dtype=np.float64), 0.0, np.pi)
    c = np.clip(np.asarray(concentration, dtype=np.float64), 0.0, 1.0)

    if float(tau) == 0.0:
        gate = np.where(s > 0.0, 1.0, 0.0)
    else:
        gate = s / (s + float(tau))
    weight = np.clip(float(alpha) * gate * c, 0.0, 1.0)
    return slerp_unit(pred_xyz, peak1_xyz, weight, return_fallbacks=return_fallbacks)


def _vmf_posterior_chunk(
    m_chunk: np.ndarray,
    spread_chunk: np.ndarray,
    log_sal_chunk: np.ndarray,
    q_u: np.ndarray,
    kappa_0: float,
    beta: float,
) -> tuple[np.ndarray, int]:
    """Evaluate chunked vMF x full-sphere saliency Bayes posterior directions."""
    s_eff = np.maximum(np.clip(spread_chunk, 0.0, np.pi), VMF_S_MIN_RAD)
    kappa = float(kappa_0) / (s_eff * s_eff)
    ell = kappa[:, None] * (m_chunk @ q_u.T)
    if float(beta) != 0.0:
        ell = ell + float(beta) * log_sal_chunk

    ell_max = np.max(ell, axis=-1, keepdims=True)
    weights = np.exp(ell - ell_max)
    p_post = weights / np.sum(weights, axis=-1, keepdims=True)
    r_post = p_post @ q_u

    norms = np.linalg.norm(r_post, axis=-1)
    bad = (~np.all(np.isfinite(r_post), axis=-1)) | (norms < 1e-6)
    n_fb = int(np.sum(bad))

    out = r_post / np.maximum(norms[..., None], 1e-12)
    if n_fb > 0:
        best_q = q_u[np.argmax(p_post[bad], axis=-1)]
        out = np.where(bad[..., None], best_q, out)
    return normalize_xyz(out), n_fb


def fuse_vmf_bayes(
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    sal_map: np.ndarray,
    *,
    kappa_0: float,
    beta: float,
    q: np.ndarray | None = None,
    chunk_size: int = 2048,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Candidate F2: Probabilistic vMF motion likelihood x full-sphere saliency Bayes pooling."""
    if kappa_0 < 0.0:
        raise ValueError(f"kappa_0 must be >= 0, got {kappa_0}")
    if beta < 0.0:
        raise ValueError(f"beta must be >= 0, got {beta}")

    m_u = normalize_xyz(np.asarray(pred_xyz, dtype=np.float64))
    spread = np.asarray(pred_spread_rad, dtype=np.float64)
    sal = np.asarray(sal_map, dtype=np.float64)
    q_u = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    n_q = q_u.shape[0]

    lead_shape = m_u.shape[:-1]
    if spread.shape != lead_shape:
        spread = np.broadcast_to(spread, lead_shape)
    if sal.shape != (*lead_shape, n_q):
        raise ValueError(f"Expected sal_map shape {(*lead_shape, n_q)}, got {sal.shape}")

    m_flat = m_u.reshape(-1, 3)
    s_flat = spread.reshape(-1)
    sal_flat = sal.reshape(-1, n_q)
    n_items = m_flat.shape[0]

    out_flat = np.empty_like(m_flat)
    n_fb_total = 0
    for start in range(0, n_items, chunk_size):
        end = min(n_items, start + chunk_size)
        if float(beta) == 0.0:
            log_sal = np.empty((end - start, 0), dtype=np.float64)
        else:
            s_tilde = normalize_saliency_distribution(sal_flat[start:end])
            log_sal = np.log(s_tilde + VMF_SAL_FLOOR)
        out_c, fb_c = _vmf_posterior_chunk(
            m_flat[start:end],
            s_flat[start:end],
            log_sal,
            q_u,
            kappa_0=float(kappa_0),
            beta=float(beta),
        )
        out_flat[start:end] = out_c
        n_fb_total += fb_c

    out = out_flat.reshape(*lead_shape, 3)
    return (out, n_fb_total) if return_fallbacks else out


def fuse_tri_anchor_blend(
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    static_xyz: np.ndarray,
    peak1_xyz: np.ndarray,
    concentration: np.ndarray,
    *,
    lambda_s: float,
    lambda_c: float,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Candidate F3: Uncertainty-gated 3-way spherical blend (motion + static anchor + saliency peak)."""
    if lambda_s < 0.0 or lambda_c < 0.0 or (lambda_s + lambda_c) > 1.0 + 1e-9:
        raise ValueError(f"Expected simplex weights lambda_s, lambda_c >= 0, sum <= 1; got ({lambda_s}, {lambda_c})")

    m_u = _as_unit_preserving_exact(pred_xyz)
    p0_u = _broadcast_static_anchor(static_xyz, m_u.shape)
    s1_u = normalize_xyz(np.asarray(peak1_xyz, dtype=np.float64))
    if float(lambda_s) == 0.0 and float(lambda_c) == 0.0:
        return (m_u, 0) if return_fallbacks else m_u

    s = np.clip(np.asarray(pred_spread_rad, dtype=np.float64), 0.0, np.pi)
    c = np.clip(np.asarray(concentration, dtype=np.float64), 0.0, 1.0)
    u_tilde = np.clip(s / TRI_SPREAD_REF_RAD, 0.0, 1.0)

    w_st = float(lambda_s) * u_tilde
    w_sal = float(lambda_c) * u_tilde * c
    w_mot = np.maximum(1.0 - w_st - w_sal, 0.0)
    v = w_mot[..., None] * m_u + w_st[..., None] * p0_u + w_sal[..., None] * s1_u
    out, n_fb = unit_renorm(v, fallback_xyz=m_u, eps=1e-8)
    return (out, n_fb) if return_fallbacks else out


def _tangent_residual_features(
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    static_xyz: np.ndarray,
    peak1_xyz: np.ndarray,
    concentration: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m_u = normalize_xyz(np.asarray(pred_xyz, dtype=np.float64))
    p0_u = _broadcast_static_anchor(static_xyz, m_u.shape)
    s1_u = normalize_xyz(np.asarray(peak1_xyz, dtype=np.float64))
    s = np.clip(np.asarray(pred_spread_rad, dtype=np.float64), 0.0, np.pi)
    c = np.clip(np.asarray(concentration, dtype=np.float64), 0.0, 1.0)

    u_tilde = np.clip(s / TRI_SPREAD_REF_RAD, 0.0, 1.0)
    f_c = (u_tilde * c)[..., None] * log_map_sphere(m_u, s1_u)
    f_s = u_tilde[..., None] * log_map_sphere(m_u, p0_u)
    return m_u, f_c, f_s


def fit_tangent_residual_pooled(
    dataset_batches: Sequence[Mapping[str, np.ndarray]],
    ridge: float = TANGENT_RIDGE,
) -> dict[str, float]:
    """Closed-form 2x2 ridge-stabilized OLS fit for `(gamma_c, gamma_s)` weighted equally across datasets."""
    if not dataset_batches:
        raise ValueError("dataset_batches must be non-empty")

    g_acc = np.zeros((2, 2), dtype=np.float64)
    b_acc = np.zeros(2, dtype=np.float64)
    n_ds = float(len(dataset_batches))

    for batch in dataset_batches:
        m_u, f_c, f_s = _tangent_residual_features(
            batch["pred_xyz"],
            batch["pred_spread_rad"],
            batch["static_xyz"],
            batch["peak1_xyz"],
            batch["concentration"],
        )
        gt_u = normalize_xyz(np.asarray(batch["gt_xyz"], dtype=np.float64))
        y = log_map_sphere(m_u, gt_u)

        fc_flat = f_c.reshape(-1, 3)
        fs_flat = f_s.reshape(-1, 3)
        y_flat = y.reshape(-1, 3)
        n_items = float(max(1, y_flat.shape[0]))

        g_cc = float(np.sum(fc_flat * fc_flat)) / n_items
        g_cs = float(np.sum(fc_flat * fs_flat)) / n_items
        g_ss = float(np.sum(fs_flat * fs_flat)) / n_items
        b_c = float(np.sum(fc_flat * y_flat)) / n_items
        b_s = float(np.sum(fs_flat * y_flat)) / n_items

        g_acc += np.array([[g_cc, g_cs], [g_cs, g_ss]], dtype=np.float64) / n_ds
        b_acc += np.array([b_c, b_s], dtype=np.float64) / n_ds

    g_reg = g_acc + float(ridge) * np.eye(2, dtype=np.float64)
    gammas = np.clip(np.linalg.solve(g_reg, b_acc), 0.0, 1.0)
    return {"gamma_c": float(gammas[0]), "gamma_s": float(gammas[1])}


def fit_tangent_residual(
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    static_xyz: np.ndarray,
    peak1_xyz: np.ndarray,
    concentration: np.ndarray,
    gt_xyz: np.ndarray,
    ridge: float = TANGENT_RIDGE,
) -> dict[str, float]:
    """Closed-form 2x2 OLS calibration for F4 `tangent_residual` on a single dataset array batch."""
    return fit_tangent_residual_pooled(
        [
            {
                "pred_xyz": pred_xyz,
                "pred_spread_rad": pred_spread_rad,
                "static_xyz": static_xyz,
                "peak1_xyz": peak1_xyz,
                "concentration": concentration,
                "gt_xyz": gt_xyz,
            }
        ],
        ridge=ridge,
    )


def fuse_tangent_residual(
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    static_xyz: np.ndarray,
    peak1_xyz: np.ndarray,
    concentration: np.ndarray,
    *,
    gamma_c: float,
    gamma_s: float,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Candidate F4: Closed-form val-calibrated tangent-plane residual correction on S^2."""
    if float(gamma_c) == 0.0 and float(gamma_s) == 0.0:
        m_exact = _as_unit_preserving_exact(pred_xyz)
        return (m_exact, 0) if return_fallbacks else m_exact
    m_u, f_c, f_s = _tangent_residual_features(
        pred_xyz, pred_spread_rad, static_xyz, peak1_xyz, concentration
    )
    delta = float(gamma_c) * f_c + float(gamma_s) * f_s
    return exp_map_sphere(m_u, delta, return_fallbacks=return_fallbacks)


def fuse_equal_weights(
    method: str,
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    static_xyz: np.ndarray,
    peak1_xyz: np.ndarray,
    concentration: np.ndarray,
    sal_map: np.ndarray | None = None,
    *,
    q: np.ndarray | None = None,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Parameter-free equal-weight baseline (`ablate_equal_weights`) for any candidate family."""
    validate_fusion_method(method)
    m_u = normalize_xyz(np.asarray(pred_xyz, dtype=np.float64))
    if method == "ugate_slerp":
        return slerp_unit(m_u, peak1_xyz, 0.5, return_fallbacks=return_fallbacks)
    if method == "vmf_bayes":
        if sal_map is None:
            raise ValueError("sal_map is required for vmf_bayes equal-weights baseline")
        return fuse_vmf_bayes(
            m_u,
            pred_spread_rad,
            sal_map,
            kappa_0=1.0,
            beta=1.0,
            q=q,
            return_fallbacks=return_fallbacks,
        )
    if method == "tri_anchor_blend":
        p0_u = _broadcast_static_anchor(static_xyz, m_u.shape)
        s1_u = normalize_xyz(np.asarray(peak1_xyz, dtype=np.float64))
        v = (m_u + p0_u + s1_u) / 3.0
        out, n_fb = unit_renorm(v, fallback_xyz=m_u, eps=1e-8)
        return (out, n_fb) if return_fallbacks else out
    return fuse_tangent_residual(
        m_u,
        pred_spread_rad,
        static_xyz,
        peak1_xyz,
        concentration,
        gamma_c=0.5,
        gamma_s=0.0,
        return_fallbacks=return_fallbacks,
    )


def equal_weights_params(method: str) -> dict[str, Any]:
    """Return descriptive parameter dict for `ablate_equal_weights`."""
    validate_fusion_method(method)
    if method == "ugate_slerp":
        return {"w_fixed": 0.5}
    if method == "vmf_bayes":
        return {"kappa_0": 1.0, "beta": 1.0}
    if method == "tri_anchor_blend":
        return {"w_mot": 1.0 / 3.0, "w_st": 1.0 / 3.0, "w_sal": 1.0 / 3.0}
    return {"gamma_c": 0.5, "gamma_s": 0.0}


def no_content_params(method: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Return parameter dict for `ablate_no_content` preserving non-content stabilization."""
    validate_fusion_method(method)
    out = dict(params)
    if method == "ugate_slerp":
        out["alpha"] = 0.0
    elif method == "vmf_bayes":
        out["beta"] = 0.0
    elif method == "tri_anchor_blend":
        out["lambda_c"] = 0.0
    else:
        out["gamma_c"] = 0.0
    return out


def static_motion_proxy(static_xyz: np.ndarray, horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS) -> tuple[np.ndarray, np.ndarray]:
    """Construct `(pred_xyz, pred_spread_rad)` for `static_plus_sal` using horizon-ramp spread."""
    p0 = normalize_xyz(np.asarray(static_xyz, dtype=np.float64))
    if p0.ndim != 2 or p0.shape[1] != 3:
        raise ValueError(f"Expected static_xyz shape (N, 3), got {p0.shape}")
    pred_xyz = np.repeat(p0[:, None, :], horizon, axis=1)
    ramp = (np.arange(1, horizon + 1, dtype=np.float64) / float(horizon)) * TRI_SPREAD_REF_RAD
    pred_spread = np.broadcast_to(ramp[None, :], (p0.shape[0], horizon)).copy()
    return pred_xyz, pred_spread


def single_peak_gaussian_saliency(
    peak1_xyz: np.ndarray,
    q: np.ndarray | None = None,
    sigma_rad: float = GT_SAL_SIGMA_RAD,
) -> np.ndarray:
    """Construct normalized unimodal spherical Gaussian map centered at `peak1_xyz` (F2 `ablate_no_conc`)."""
    q_u = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    pk = normalize_xyz(np.asarray(peak1_xyz, dtype=np.float64))
    lead = pk.shape[:-1]
    raw = compute_gaussian_saliency_kernel(pk.reshape(-1, 3), q=q_u, sigma_rad=sigma_rad)
    return normalize_saliency_distribution(raw.reshape(*lead, q_u.shape[0]))


def apply_fusion(
    method: str,
    *,
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    static_xyz: np.ndarray | None = None,
    peak1_xyz: np.ndarray | None = None,
    concentration: np.ndarray | None = None,
    sal_map: np.ndarray | None = None,
    params: Mapping[str, Any],
    q: np.ndarray | None = None,
    return_fallbacks: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Dispatch helper applying `method` with `params` on pre-extracted arrays."""
    validate_fusion_method(method)
    if method == "ugate_slerp":
        if peak1_xyz is None or concentration is None:
            raise ValueError("peak1_xyz and concentration are required for ugate_slerp")
        return fuse_ugate_slerp(
            pred_xyz,
            pred_spread_rad,
            peak1_xyz,
            concentration,
            alpha=float(params["alpha"]),
            tau=float(params["tau"]),
            return_fallbacks=return_fallbacks,
        )
    if method == "vmf_bayes":
        if sal_map is None:
            raise ValueError("sal_map is required for vmf_bayes")
        return fuse_vmf_bayes(
            pred_xyz,
            pred_spread_rad,
            sal_map,
            kappa_0=float(params["kappa_0"]),
            beta=float(params["beta"]),
            q=q,
            return_fallbacks=return_fallbacks,
        )
    if static_xyz is None or peak1_xyz is None or concentration is None:
        raise ValueError(f"static_xyz, peak1_xyz, concentration are required for {method}")
    if method == "tri_anchor_blend":
        return fuse_tri_anchor_blend(
            pred_xyz,
            pred_spread_rad,
            static_xyz,
            peak1_xyz,
            concentration,
            lambda_s=float(params["lambda_s"]),
            lambda_c=float(params["lambda_c"]),
            return_fallbacks=return_fallbacks,
        )
    return fuse_tangent_residual(
        pred_xyz,
        pred_spread_rad,
        static_xyz,
        peak1_xyz,
        concentration,
        gamma_c=float(params["gamma_c"]),
        gamma_s=float(params["gamma_s"]),
        return_fallbacks=return_fallbacks,
    )


def gather_origin_slices(
    seq_by_pair: Mapping[tuple[str, str], np.ndarray],
    pair_keys: Sequence[tuple[str, str]],
    origin_indices: np.ndarray,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    wrap: bool = False,
) -> np.ndarray:
    """Gather `(N, H, ...)` future slices `[oi+1 : oi+1+H]` across origins."""
    first_arr = next(iter(seq_by_pair.values()))
    tail_shape = first_arr.shape[1:]
    out = np.empty((len(origin_indices), horizon, *tail_shape), dtype=np.float64)
    for idx, (pkey, oi) in enumerate(zip(pair_keys, origin_indices.tolist())):
        seq = seq_by_pair[pkey]
        if wrap:
            out[idx] = slice_future_wrap(seq, oi, horizon)
        else:
            if oi < 0 or oi + 1 + horizon > seq.shape[0]:
                raise ValueError(
                    f"Origin slice [{oi + 1}:{oi + 1 + horizon}] out of bounds for pair {pkey} len={seq.shape[0]}"
                )
            out[idx] = seq[oi + 1 : oi + 1 + horizon]
    return out


def fuse_vmf_bayes_from_sequences(
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    *,
    sal_seq_by_pair: Mapping[tuple[str, str], np.ndarray] | None = None,
    pair_keys: Sequence[tuple[str, str]],
    origin_indices: np.ndarray,
    kappa_0: float,
    beta: float,
    peak1_xyz: np.ndarray | None = None,
    single_peak_mode: bool = False,
    time_shuffle_kwargs: Sequence[dict[str, Any]] | None = None,
    wrap: bool = False,
    q: np.ndarray | None = None,
    chunk_origins: int = 128,
) -> tuple[np.ndarray, int]:
    """Memory-bounded chunked vMF Bayes fusion directly from per-trace saliency sequences."""
    from vpf.saliency import build_cf_time_shuffle

    n_origins, horizon, _ = pred_xyz.shape
    q_u = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    out = np.empty((n_origins, horizon, 3), dtype=np.float64)
    n_fb_total = 0

    for start in range(0, n_origins, chunk_origins):
        end = min(n_origins, start + chunk_origins)
        n_c = end - start
        if float(beta) == 0.0:
            sal_chunk = np.empty((n_c, horizon, q_u.shape[0]), dtype=np.float64)
        elif single_peak_mode:
            assert peak1_xyz is not None
            sal_chunk = single_peak_gaussian_saliency(peak1_xyz[start:end], q=q_u)
        elif time_shuffle_kwargs is not None:
            assert sal_seq_by_pair is not None
            sal_chunk = np.empty((n_c, horizon, q_u.shape[0]), dtype=np.float64)
            for local_i, global_i in enumerate(range(start, end)):
                kw = time_shuffle_kwargs[global_i]
                _, fut_sal = build_cf_time_shuffle(sal_seq_by_pair[pair_keys[global_i]], **kw)
                sal_chunk[local_i] = fut_sal
        else:
            assert sal_seq_by_pair is not None
            sal_chunk = gather_origin_slices(
                sal_seq_by_pair,
                pair_keys[start:end],
                origin_indices[start:end],
                horizon=horizon,
                wrap=wrap,
            )
        pred_c, fb_c = fuse_vmf_bayes(
            pred_xyz[start:end],
            pred_spread_rad[start:end],
            sal_chunk,
            kappa_0=kappa_0,
            beta=beta,
            q=q_u,
            chunk_size=chunk_origins * horizon,
            return_fallbacks=True,
        )
        out[start:end] = pred_c
        n_fb_total += fb_c
    return out, n_fb_total


def _vmf_grid_eval_dataset(
    *,
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    gt_xyz: np.ndarray,
    sal_seq_by_pair: Mapping[tuple[str, str], np.ndarray] | None,
    pair_keys: Sequence[tuple[str, str]],
    origin_indices: np.ndarray,
    q_u: np.ndarray,
    kappa0_grid: Sequence[float],
    beta_grid: Sequence[float],
    peak1_xyz: np.ndarray | None = None,
    single_peak_mode: bool = False,
    chunk_origins: int = 32,
) -> dict[tuple[float, float], tuple[float, float, float]]:
    """Evaluate all `(kappa_0, beta)` pairs via factored chunked vMF x saliency pooling."""
    n_origins, horizon, _ = pred_xyz.shape
    n_q = q_u.shape[0]
    q_aug = np.column_stack([q_u, np.ones(n_q, dtype=np.float64)])
    m_all = normalize_xyz(pred_xyz)
    s_eff = np.maximum(np.clip(pred_spread_rad, 0.0, np.pi), VMF_S_MIN_RAD)
    gt_all = normalize_xyz(gt_xyz)

    # Pre-normalize unique saliency traces once (~150 MB in float64 for full val).
    log_sal_by_pair: dict[tuple[str, str], np.ndarray] = {}
    if not single_peak_mode:
        assert sal_seq_by_pair is not None
        for pk, raw_seq in sal_seq_by_pair.items():
            s_tilde = normalize_saliency_distribution(raw_seq)
            log_sal_by_pair[pk] = np.log(s_tilde + VMF_SAL_FLOOR)

    grid_pairs = [(float(k0), float(b)) for k0 in kappa0_grid for b in beta_grid]
    sum_1s = {kp: 0.0 for kp in grid_pairs}
    sum_5s = {kp: 0.0 for kp in grid_pairs}
    sum_all = {kp: 0.0 for kp in grid_pairs}

    for start in range(0, n_origins, chunk_origins):
        end = min(n_origins, start + chunk_origins)
        n_c = end - start
        m_c = m_all[start:end].reshape(-1, 3)
        s_c = s_eff[start:end].reshape(-1)
        gt_c = gt_all[start:end]

        dots = m_c @ q_u.T  # (n_c * H, N_q)
        dots_diff = dots - np.max(dots, axis=-1, keepdims=True)
        if single_peak_mode:
            assert peak1_xyz is not None
            sp_c = single_peak_gaussian_saliency(peak1_xyz[start:end], q=q_u).reshape(-1, n_q)
            log_sal_c = np.log(sp_c + VMF_SAL_FLOOR)
        else:
            log_sal_c = gather_origin_slices(
                log_sal_by_pair,
                pair_keys[start:end],
                origin_indices[start:end],
                horizon=horizon,
            ).reshape(-1, n_q)

        b_cache = {float(b): np.exp(float(b) * log_sal_c) for b in beta_grid if float(b) != 0.0}
        w_buf = np.empty_like(dots)

        for k0 in kappa0_grid:
            k0_f = float(k0)
            kappa_c = k0_f / (s_c * s_c)
            a_mat = np.exp(kappa_c[:, None] * dots_diff)
            for b in beta_grid:
                b_f = float(b)
                if b_f == 0.0:
                    w_mat = a_mat
                else:
                    np.multiply(a_mat, b_cache[b_f], out=w_buf)
                    w_mat = w_buf
                rz = w_mat @ q_aug
                r_post = rz[:, :3]
                z = rz[:, 3]
                norms = np.linalg.norm(r_post, axis=-1)
                bad = (~np.all(np.isfinite(r_post), axis=-1)) | (norms < 1e-6 * z)
                pred_c = r_post / np.maximum(norms[..., None], 1e-12)
                if np.any(bad):
                    pred_c = np.where(bad[..., None], q_u[np.argmax(w_mat[bad], axis=-1)], pred_c)
                pred_c = normalize_xyz(pred_c).reshape(n_c, horizon, 3)

                errs = orthodromic_distance_rad(pred_c, gt_c)  # (n_c, H)
                sum_1s[(k0_f, b_f)] += float(np.sum(errs[:, 4]))
                sum_5s[(k0_f, b_f)] += float(np.sum(errs[:, 24]))
                sum_all[(k0_f, b_f)] += float(np.sum(np.mean(errs, axis=1)))

    denom = float(n_origins)
    return {
        kp: (sum_1s[kp] / denom, sum_5s[kp] / denom, sum_all[kp] / denom)
        for kp in grid_pairs
    }


def _ortho_summary_fast(pred_xyz: np.ndarray, gt_xyz: np.ndarray) -> tuple[float, float, float]:
    errs = orthodromic_distance_rad(pred_xyz, gt_xyz)
    return (
        float(np.mean(errs[:, 4])),
        float(np.mean(errs[:, 24])),
        float(np.mean(errs)),
    )


def _select_best_grid_candidate(
    cand_rows: Sequence[dict[str, Any]],
    s1_1s_by_ds: Mapping[str, float],
) -> tuple[dict[str, Any], bool]:
    """Select minimum J_cal subject to `ortho_1s <= S1_1s + 0.020` across datasets (else fallback)."""
    feasible = [
        row
        for row in cand_rows
        if all(
            float(row["per_dataset"][ds]["ortho_1s"]) <= float(s1_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD
            for ds in row["per_dataset"]
        )
    ]
    guard_violated = len(feasible) == 0
    pool = feasible if not guard_violated else list(cand_rows)
    best = min(
        pool,
        key=lambda r: (
            float(r["j_cal"]),
            float(r["macro_5s"]),
            float(r["macro_mean_all"]),
            tuple(float(v) for _, v in sorted(r["params"].items())),
        ),
    )
    return best, guard_violated


def calibrate_method_val(
    method: str,
    scope: str,
    dataset_inputs: Mapping[str, Mapping[str, Any]],
    s1_val_1s_by_ds: Mapping[str, float],
    *,
    q: np.ndarray | None = None,
    spread_override_by_ds: Mapping[str, np.ndarray] | None = None,
    conc_override_by_ds: Mapping[str, np.ndarray] | None = None,
    single_peak_mode: bool = False,
) -> dict[str, Any]:
    """Calibrate `method` strictly on `val` under `scope` (`pooled` or `per_dataset`).

    Each entry in `dataset_inputs[ds]` provides:
    - `pred_xyz`: `(N, H, 3)`
    - `pred_spread_rad`: `(N, H)`
    - `static_xyz`: `(N, 3)`
    - `peak1_xyz`: `(N, H, 3)`
    - `concentration`: `(N, H)`
    - `gt_xyz`: `(N, H, 3)`
    - For `vmf_bayes`: `sal_seq_by_pair`, `pair_keys`, `origin_indices`
    """
    validate_fusion_method(method)
    validate_cal_scope(scope)
    datasets = sorted(dataset_inputs)
    if not datasets:
        raise ValueError("dataset_inputs must be non-empty")

    q_u = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)

    def _spread_for(ds: str) -> np.ndarray:
        if spread_override_by_ds is not None and ds in spread_override_by_ds:
            return spread_override_by_ds[ds]
        return dataset_inputs[ds]["pred_spread_rad"]

    def _conc_for(ds: str) -> np.ndarray:
        if conc_override_by_ds is not None and ds in conc_override_by_ds:
            return conc_override_by_ds[ds]
        return dataset_inputs[ds]["concentration"]

    # Closed-form F4 tangent_residual.
    if method == "tangent_residual":
        def _eval_f4(ds_list: Sequence[str]) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
            batches = [
                {
                    "pred_xyz": dataset_inputs[ds]["pred_xyz"],
                    "pred_spread_rad": _spread_for(ds),
                    "static_xyz": dataset_inputs[ds]["static_xyz"],
                    "peak1_xyz": dataset_inputs[ds]["peak1_xyz"],
                    "concentration": _conc_for(ds),
                    "gt_xyz": dataset_inputs[ds]["gt_xyz"],
                }
                for ds in ds_list
            ]
            params = fit_tangent_residual_pooled(batches)
            metrics_ds: dict[str, dict[str, float]] = {}
            for ds in ds_list:
                inp = dataset_inputs[ds]
                pred = fuse_tangent_residual(
                    inp["pred_xyz"],
                    _spread_for(ds),
                    inp["static_xyz"],
                    inp["peak1_xyz"],
                    _conc_for(ds),
                    gamma_c=params["gamma_c"],
                    gamma_s=params["gamma_s"],
                )
                o1, o5, oall = _ortho_summary_fast(pred, inp["gt_xyz"])
                metrics_ds[ds] = {"ortho_1s": o1, "ortho_5s": o5, "ortho_mean_all": oall, "j_cal": 0.5 * (o5 + oall)}
            return params, metrics_ds

        if scope == "pooled":
            params, per_ds = _eval_f4(datasets)
            guard_violated = any(
                per_ds[ds]["ortho_1s"] > float(s1_val_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD for ds in datasets
            )
            return {
                "method": method,
                "scope": scope,
                "params": {"pooled": params},
                "guard_violated": guard_violated,
                "per_dataset": per_ds,
                "macro_5s": float(np.mean([per_ds[ds]["ortho_5s"] for ds in datasets])),
                "macro_mean_all": float(np.mean([per_ds[ds]["ortho_mean_all"] for ds in datasets])),
                "j_cal": float(np.mean([per_ds[ds]["j_cal"] for ds in datasets])),
                "n_grid_evals": 1,
            }

        params_by_ds: dict[str, dict[str, float]] = {}
        per_ds_out: dict[str, dict[str, float]] = {}
        guard_by_ds: dict[str, bool] = {}
        for ds in datasets:
            p_ds, m_ds = _eval_f4([ds])
            params_by_ds[ds] = p_ds
            per_ds_out[ds] = m_ds[ds]
            guard_by_ds[ds] = m_ds[ds]["ortho_1s"] > float(s1_val_1s_by_ds[ds]) + SHORT_HORIZON_GUARD_RAD
        return {
            "method": method,
            "scope": scope,
            "params": {"per_dataset": params_by_ds},
            "guard_violated": any(guard_by_ds.values()),
            "guard_violated_by_ds": guard_by_ds,
            "per_dataset": per_ds_out,
            "macro_5s": float(np.mean([per_ds_out[ds]["ortho_5s"] for ds in datasets])),
            "macro_mean_all": float(np.mean([per_ds_out[ds]["ortho_mean_all"] for ds in datasets])),
            "j_cal": float(np.mean([per_ds_out[ds]["j_cal"] for ds in datasets])),
            "n_grid_evals": 1,
        }

    # Grid-calibrated methods: ugate_slerp (55), vmf_bayes (42), tri_anchor_blend (66).
    per_ds_grid: dict[str, list[dict[str, Any]]] = {ds: [] for ds in datasets}

    if method == "vmf_bayes":
        for ds in datasets:
            inp = dataset_inputs[ds]
            res_map = _vmf_grid_eval_dataset(
                pred_xyz=inp["pred_xyz"],
                pred_spread_rad=_spread_for(ds),
                gt_xyz=inp["gt_xyz"],
                sal_seq_by_pair=None if single_peak_mode else inp["sal_seq_by_pair"],
                pair_keys=inp["pair_keys"],
                origin_indices=inp["origin_indices"],
                q_u=q_u,
                kappa0_grid=VMF_KAPPA0_GRID,
                beta_grid=VMF_BETA_GRID,
                peak1_xyz=inp["peak1_xyz"] if single_peak_mode else None,
                single_peak_mode=single_peak_mode,
            )
            for (k0, beta), (o1, o5, oall) in res_map.items():
                per_ds_grid[ds].append(
                    {
                        "params": {"kappa_0": k0, "beta": beta},
                        "ortho_1s": o1,
                        "ortho_5s": o5,
                        "ortho_mean_all": oall,
                        "j_cal": 0.5 * (o5 + oall),
                    }
                )
    elif method == "ugate_slerp":
        for ds in datasets:
            inp = dataset_inputs[ds]
            s_arr = _spread_for(ds)
            c_arr = _conc_for(ds)
            for alpha in UGATE_ALPHA_GRID:
                for tau in UGATE_TAU_GRID:
                    pred = fuse_ugate_slerp(
                        inp["pred_xyz"], s_arr, inp["peak1_xyz"], c_arr, alpha=alpha, tau=tau
                    )
                    o1, o5, oall = _ortho_summary_fast(pred, inp["gt_xyz"])
                    per_ds_grid[ds].append(
                        {
                            "params": {"alpha": alpha, "tau": tau},
                            "ortho_1s": o1,
                            "ortho_5s": o5,
                            "ortho_mean_all": oall,
                            "j_cal": 0.5 * (o5 + oall),
                        }
                    )
    else:  # tri_anchor_blend
        for ds in datasets:
            inp = dataset_inputs[ds]
            s_arr = _spread_for(ds)
            c_arr = _conc_for(ds)
            for ls, lc in TRI_ANCHOR_GRID:
                pred = fuse_tri_anchor_blend(
                    inp["pred_xyz"], s_arr, inp["static_xyz"], inp["peak1_xyz"], c_arr, lambda_s=ls, lambda_c=lc
                )
                o1, o5, oall = _ortho_summary_fast(pred, inp["gt_xyz"])
                per_ds_grid[ds].append(
                    {
                        "params": {"lambda_s": ls, "lambda_c": lc},
                        "ortho_1s": o1,
                        "ortho_5s": o5,
                        "ortho_mean_all": oall,
                        "j_cal": 0.5 * (o5 + oall),
                    }
                )

    n_grid = len(per_ds_grid[datasets[0]])
    if scope == "pooled":
        cand_rows: list[dict[str, Any]] = []
        for idx in range(n_grid):
            p = per_ds_grid[datasets[0]][idx]["params"]
            ds_map = {ds: per_ds_grid[ds][idx] for ds in datasets}
            cand_rows.append(
                {
                    "params": p,
                    "per_dataset": ds_map,
                    "macro_5s": float(np.mean([ds_map[ds]["ortho_5s"] for ds in datasets])),
                    "macro_mean_all": float(np.mean([ds_map[ds]["ortho_mean_all"] for ds in datasets])),
                    "j_cal": float(np.mean([ds_map[ds]["j_cal"] for ds in datasets])),
                }
            )
        best, guard_violated = _select_best_grid_candidate(cand_rows, s1_val_1s_by_ds)
        return {
            "method": method,
            "scope": scope,
            "params": {"pooled": dict(best["params"])},
            "guard_violated": guard_violated,
            "per_dataset": {ds: dict(best["per_dataset"][ds]) for ds in datasets},
            "macro_5s": float(best["macro_5s"]),
            "macro_mean_all": float(best["macro_mean_all"]),
            "j_cal": float(best["j_cal"]),
            "n_grid_evals": n_grid,
        }

    # per_dataset selection
    params_by_ds = {}
    per_ds_out = {}
    guard_by_ds = {}
    for ds in datasets:
        ds_cands = [
            {
                "params": row["params"],
                "per_dataset": {ds: row},
                "macro_5s": row["ortho_5s"],
                "macro_mean_all": row["ortho_mean_all"],
                "j_cal": row["j_cal"],
            }
            for row in per_ds_grid[ds]
        ]
        best_ds, g_viol = _select_best_grid_candidate(ds_cands, {ds: s1_val_1s_by_ds[ds]})
        params_by_ds[ds] = dict(best_ds["params"])
        per_ds_out[ds] = dict(best_ds["per_dataset"][ds])
        guard_by_ds[ds] = g_viol

    return {
        "method": method,
        "scope": scope,
        "params": {"per_dataset": params_by_ds},
        "guard_violated": any(guard_by_ds.values()),
        "guard_violated_by_ds": guard_by_ds,
        "per_dataset": per_ds_out,
        "macro_5s": float(np.mean([per_ds_out[ds]["ortho_5s"] for ds in datasets])),
        "macro_mean_all": float(np.mean([per_ds_out[ds]["ortho_mean_all"] for ds in datasets])),
        "j_cal": float(np.mean([per_ds_out[ds]["j_cal"] for ds in datasets])),
        "n_grid_evals": n_grid,
    }


def select_scope_and_method(
    records: Sequence[Mapping[str, Any]],
    *,
    methods: Sequence[str] = FUSION_METHODS,
    cal_scopes: Sequence[str] = CAL_SCOPES,
    mandatory_models: Sequence[str] = ("chronos2", "chronos3_base"),
) -> dict[str, Any]:
    """Apply pre-registered `val` selection rules for `cal_scope*` and `method*`."""
    available_models = sorted({str(r["base_model"]) for r in records if str(r.get("base_model")) != "static"})
    sel_models = [m for m in mandatory_models if m in available_models] or available_models
    if not sel_models:
        raise ValueError("No non-static calibrated records found for scope/method selection")

    def _agg_for(scope: str, method: str) -> dict[str, Any] | None:
        sub = [
            r
            for r in records
            if r.get("split") == "val"
            and r.get("fusion_method") == method
            and r.get("variant") == scope
            and r.get("base_model") in sel_models
        ]
        if not sub:
            return None
        by_mod_ds: dict[str, list[Mapping[str, Any]]] = {}
        for r in sub:
            by_mod_ds.setdefault(str(r["base_model"]), []).append(r)
        mod_5s = [float(np.mean([float(x["ortho_rad_5s"]) for x in rows])) for rows in by_mod_ds.values()]
        mod_all = [float(np.mean([float(x["ortho_rad_mean_all"]) for x in rows])) for rows in by_mod_ds.values()]
        mod_iou = [float(np.mean([float(x["fov_iou_5s"]) for x in rows])) for rows in by_mod_ds.values()]
        return {
            "scope": scope,
            "method": method,
            "macro_5s": float(np.mean(mod_5s)),
            "macro_mean_all": float(np.mean(mod_all)),
            "macro_fov_iou_5s": float(np.mean(mod_iou)),
            "n_rows": len(sub),
        }

    scope_summaries: dict[str, list[dict[str, Any]]] = {}
    for sc in cal_scopes:
        entries = [a for m in methods if (a := _agg_for(sc, m)) is not None]
        if entries:
            scope_summaries[sc] = entries

    if not scope_summaries:
        raise ValueError("No valid calibration summaries found for requested scopes/methods")

    if "pooled" in scope_summaries and "per_dataset" in scope_summaries:
        best_pooled = min(e["macro_5s"] for e in scope_summaries["pooled"])
        best_per_ds = min(e["macro_5s"] for e in scope_summaries["per_dataset"])
        scope_gain = best_pooled - best_per_ds
        locked_scope = "per_dataset" if scope_gain >= PER_DATASET_SCOPE_MARGIN_RAD else "pooled"
    else:
        scope_gain = 0.0
        locked_scope = "pooled" if "pooled" in scope_summaries else next(iter(scope_summaries))

    cands = scope_summaries[locked_scope]
    best_5s = min(e["macro_5s"] for e in cands)
    tie_band = [e for e in cands if e["macro_5s"] <= best_5s + TIE_BAND_5S_RAD]
    method_order = {m: idx for idx, m in enumerate(FUSION_METHODS)}
    winner = min(
        tie_band,
        key=lambda e: (
            float(e["macro_mean_all"]),
            -float(e["macro_fov_iou_5s"]),
            1 if e["method"] == "vmf_bayes" else 0,
            float(e["macro_5s"]),
            method_order.get(str(e["method"]), 99),
        ),
    )
    return {
        "selection_models": sel_models,
        "cal_scope": locked_scope,
        "fusion_method": str(winner["method"]),
        "scope_gain_rad": float(scope_gain),
        "scope_summaries": scope_summaries,
        "winner_summary": winner,
    }


def paired_bootstrap_ci(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Paired bootstrap mean(a - b) and 95% percentile CI `(mean, lo, hi)`."""
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    if diff.ndim != 1 or diff.size == 0:
        raise ValueError(f"Expected non-empty 1D diff array, got shape {diff.shape}")
    mean_d = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boot_means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_d, float(lo), float(hi)


def evaluate_val_gate(
    *,
    datasets: Sequence[str],
    models: Sequence[str],
    val_main_by_dm: Mapping[tuple[str, str], Mapping[str, Any]],
    val_cf_other_by_dm: Mapping[tuple[str, str], Mapping[str, Any]],
    val_main_trace_5s_by_dm: Mapping[tuple[str, str], np.ndarray],
    s1_val_by_dm: Mapping[tuple[str, str], Mapping[str, Any]],
    s1_val_trace_5s_by_dm: Mapping[tuple[str, str], np.ndarray],
    s0_static_val_5s_by_ds: Mapping[str, float],
    mandatory_models: Sequence[str] = ("chronos2", "chronos3_base"),
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate pre-registered Dataset-Level and Macro Val Gates -> PASS_TO_FREEZE or STOP_FOR_RESEARCHER."""
    ds_list = list(datasets)
    mod_list = list(models)
    gate_models = [m for m in mandatory_models if m in mod_list] or mod_list

    dataset_gates: dict[str, dict[str, Any]] = {}
    for mod in mod_list:
        for ds in ds_list:
            main_r = val_main_by_dm[(ds, mod)]
            cf_r = val_cf_other_by_dm[(ds, mod)]
            s1_r = s1_val_by_dm[(ds, mod)]
            s0_5s = float(s0_static_val_5s_by_ds[ds])

            f_5s = float(main_r["ortho_rad_5s"])
            f_1s = float(main_r["ortho_rad_1s"])
            cf_5s = float(cf_r["ortho_rad_5s"])
            s1_5s = float(s1_r["ortho_rad_5s"])
            s1_1s = float(s1_r["ortho_rad_1s"])

            d_s1_mean, d_s1_lo, d_s1_hi = paired_bootstrap_ci(
                val_main_trace_5s_by_dm[(ds, mod)],
                s1_val_trace_5s_by_dm[(ds, mod)],
                n_boot=n_boot,
                seed=seed,
            )
            delta_vs_s1_5s = f_5s - s1_5s
            delta_vs_s0_5s = f_5s - s0_5s
            delta_vs_s1_1s = f_1s - s1_1s
            delta_cf_vid = f_5s - cf_5s

            c1_effect = (delta_vs_s1_5s <= -VAL_GATE_MIN_IMPROVEMENT_RAD) and (d_s1_hi < 0.0)
            c2_static = delta_vs_s0_5s <= -VAL_GATE_MIN_IMPROVEMENT_RAD
            c3_short = delta_vs_s1_1s <= SHORT_HORIZON_GUARD_RAD
            c4_cf = f_5s < cf_5s
            passed_ds = bool(c1_effect and c2_static and c3_short and c4_cf)

            dataset_gates[f"{ds}__{mod}"] = {
                "dataset": ds,
                "model": mod,
                "fusion_5s": f_5s,
                "s1_5s": s1_5s,
                "s0_static_5s": s0_5s,
                "cf_other_video_5s": cf_5s,
                "delta_vs_s1_5s": delta_vs_s1_5s,
                "bootstrap_delta_vs_s1_5s": [d_s1_mean, d_s1_lo, d_s1_hi],
                "delta_vs_s0_5s": delta_vs_s0_5s,
                "delta_vs_s1_1s": delta_vs_s1_1s,
                "delta_cf_vid_5s": delta_cf_vid,
                "checks": {
                    "vs_s1_effect_and_ci": bool(c1_effect),
                    "vs_s0_static": bool(c2_static),
                    "short_1s_guard": bool(c3_short),
                    "cf_other_video_specificity": bool(c4_cf),
                },
                "passed": passed_ds,
            }

    macro_gates: dict[str, dict[str, Any]] = {}
    any_backbone_passed = False
    for mod in gate_models:
        macro_f_5s = float(np.mean([float(val_main_by_dm[(ds, mod)]["ortho_rad_5s"]) for ds in ds_list]))
        macro_s1_5s = float(np.mean([float(s1_val_by_dm[(ds, mod)]["ortho_rad_5s"]) for ds in ds_list]))
        macro_s0_5s = float(np.mean([float(s0_static_val_5s_by_ds[ds]) for ds in ds_list]))
        macro_target = min(macro_s1_5s, macro_s0_5s) - VAL_GATE_MIN_IMPROVEMENT_RAD
        macro_ok = macro_f_5s <= macro_target

        ds_pass_flags = [dataset_gates[f"{ds}__{mod}"]["passed"] for ds in ds_list]
        if len(ds_list) == 1:
            split_ok = ds_pass_flags[0]
        else:
            split_ok = any(ds_pass_flags) and all(
                dataset_gates[f"{ds}__{mod}"]["delta_vs_s1_5s"] <= VAL_GATE_MAX_OTHER_REGRESSION_RAD
                and dataset_gates[f"{ds}__{mod}"]["delta_vs_s0_5s"] <= VAL_GATE_MAX_OTHER_REGRESSION_RAD
                for ds in ds_list
            )
        mod_passed = bool(macro_ok and split_ok)
        if mod_passed:
            any_backbone_passed = True
        macro_gates[mod] = {
            "model": mod,
            "macro_fusion_5s": macro_f_5s,
            "macro_s1_5s": macro_s1_5s,
            "macro_s0_static_5s": macro_s0_5s,
            "macro_target_5s": macro_target,
            "macro_margin_ok": bool(macro_ok),
            "dataset_split_rule_ok": bool(split_ok),
            "passed": mod_passed,
        }

    verdict = "PASS_TO_FREEZE" if any_backbone_passed else "STOP_FOR_RESEARCHER"
    return {
        "val_gate_verdict": verdict,
        "gate_models": gate_models,
        "dataset_gates": dataset_gates,
        "macro_gates": macro_gates,
    }


def probe_fusion_latency_bs1(
    method: str,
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
    """Measure single-origin (`bs=1`) fusion CPU latency including `[oi+1:oi+1+H]` saliency indexing."""
    validate_fusion_method(method)
    n_avail, horizon, _ = pred_xyz.shape
    if n_avail == 0:
        raise ValueError("Cannot probe fusion latency on zero origins")

    q_u = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    probe_indices = np.linspace(0, n_avail - 1, num=min(n_probe, n_avail), dtype=np.int64)
    warmup_indices = np.arange(min(n_warmup, n_avail), dtype=np.int64)

    def _run_one(idx: int) -> None:
        oi = int(origin_indices[idx])
        pk = pair_keys[idx]
        m_1 = pred_xyz[idx : idx + 1]
        s_1 = pred_spread_rad[idx : idx + 1]
        p0_1 = static_xyz[idx : idx + 1]
        if method == "vmf_bayes":
            assert sal_seq_by_pair is not None
            sal_1 = sal_seq_by_pair[pk][oi + 1 : oi + 1 + horizon][None, :, :]
            fuse_vmf_bayes(
                m_1,
                s_1,
                sal_1,
                kappa_0=float(params["kappa_0"]),
                beta=float(params["beta"]),
                q=q_u,
            )
            return
        assert peak1_seq_by_pair is not None and conc_seq_by_pair is not None
        pk1_1 = peak1_seq_by_pair[pk][oi + 1 : oi + 1 + horizon][None, :, :]
        conc_1 = conc_seq_by_pair[pk][oi + 1 : oi + 1 + horizon][None, :]
        if method == "ugate_slerp":
            fuse_ugate_slerp(
                m_1,
                s_1,
                pk1_1,
                conc_1,
                alpha=float(params["alpha"]),
                tau=float(params["tau"]),
            )
        elif method == "tri_anchor_blend":
            fuse_tri_anchor_blend(
                m_1,
                s_1,
                p0_1,
                pk1_1,
                conc_1,
                lambda_s=float(params["lambda_s"]),
                lambda_c=float(params["lambda_c"]),
            )
        else:
            fuse_tangent_residual(
                m_1,
                s_1,
                p0_1,
                pk1_1,
                conc_1,
                gamma_c=float(params["gamma_c"]),
                gamma_s=float(params["gamma_s"]),
            )

    for idx in warmup_indices.tolist():
        _run_one(idx)

    times_ms: list[float] = []
    for idx in probe_indices.tolist():
        t0 = time.perf_counter()
        _run_one(idx)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(times_ms, 50))
    p95 = float(np.percentile(times_ms, 95))
    return round(p50, 6), round(p95, 6)
