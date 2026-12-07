"""Extended Step 2 CPU baselines: horizon-wise selection and CUB360-style cross-user KNN.

All operations use pure NumPy in float64 on S^2 with zero torch or TSFM imports.
Implements:
- `horizon_select`: hard per-horizon binary switching between a motion predictor and
  known-future saliency peak (`sal_only_peak1`), calibrated strictly on `val`.
- `cub360_style`: damped geodesic own-motion extrapolation combined with spherical
  K-nearest-neighbor cross-user trajectories (`hist_knn` and `future_knn`) via SLERP,
  with strict leave-one-user-out (`U_train \\ {u}`) on `val` and `U_train` only on `test`.
"""

from __future__ import annotations

import math
import time
from typing import Any, Mapping, Sequence

import numpy as np

from vpf.baselines import predict_linear_ls, predict_static
from vpf.data import SplitEntry, load_trace
from vpf.fusion import slerp_unit
from vpf.metrics import orthodromic_distance_rad
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, normalize_xyz

HSELECT_BACKBONES: dict[str, str] = {
    "hselect_chronos3_base": "chronos3_base",
    "hselect_chronos2": "chronos2",
    "hselect_static": "static",
}
HSELECT_METHODS: tuple[str, ...] = tuple(HSELECT_BACKBONES.keys())

CUB360_KNN_MODES: tuple[str, ...] = ("hist_knn", "future_knn")
CUB360_K_GRID: tuple[int, ...] = (3, 5, 10, 999)
CUB360_TAU_KNN_GRID: tuple[float, ...] = (0.25, 0.50, math.inf)
CUB360_RHO_GRID: tuple[float, ...] = (0.0, 0.5, 0.85, 1.0)
CUB360_TAU_MIX_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
CUB360_M_LR: int = 5
CUB360_W_KNN: int = 5
CUB360_TIE_BAND_RAD: float = 1e-4


def parse_tau_knn(val: float | str) -> float:
    """Parse `tau_knn` value supporting numeric strings and `'inf'`."""
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("inf", "+inf", "infinity"):
            return math.inf
        return float(s)
    f = float(val)
    return math.inf if math.isinf(f) else f


def format_tau_knn(val: float) -> float | str:
    """Serialize `tau_knn` cleanly for JSON configs."""
    return "inf" if math.isinf(float(val)) else float(val)


def _pair_ortho_rad(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized great-circle distance in radians between broadcast-compatible `(..., 3)` unit vectors."""
    dots = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    cross_norm = np.linalg.norm(np.cross(a, b), axis=-1)
    return np.arctan2(cross_norm, dots)


# ---------------------------------------------------------------------------
# Baseline #3: Horizon-Wise Choose-the-Better (`horizon_select`)
# ---------------------------------------------------------------------------


def calibrate_horizon_select_val(
    mot_pred_xyz: np.ndarray,
    sal_pred_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    *,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> dict[str, Any]:
    """Calibrate binary per-horizon selection mask strictly on `val` (ties break to motion `0`)."""
    mot = normalize_xyz(np.asarray(mot_pred_xyz, dtype=np.float64))
    sal = normalize_xyz(np.asarray(sal_pred_xyz, dtype=np.float64))
    gt = normalize_xyz(np.asarray(gt_xyz, dtype=np.float64))
    if mot.shape != gt.shape or sal.shape != gt.shape or gt.ndim != 3 or gt.shape[2] != 3:
        raise ValueError(f"Expected matching (N, H, 3) arrays; got mot={mot.shape}, sal={sal.shape}, gt={gt.shape}")

    e_mot = np.mean(orthodromic_distance_rad(mot, gt), axis=0)
    e_sal = np.mean(orthodromic_distance_rad(sal, gt), axis=0)
    horizon = gt.shape[1]
    choice_mask = [1 if bool(e_sal[h] < e_mot[h]) else 0 for h in range(horizon)]
    first_sal = next((h for h, b in enumerate(choice_mask) if b == 1), None)
    crossover_sec = None if first_sal is None else round(float((first_sal + 1) * dt_sec), 6)

    return {
        "choice_mask": choice_mask,
        "crossover_horizon_sec": crossover_sec,
        "n_sal_horizons": int(sum(choice_mask)),
        "e_mot_val": [float(x) for x in e_mot],
        "e_sal_val": [float(x) for x in e_sal],
    }


def calibrate_horizon_select_pooled_diagnostic(
    per_ds_cal: Mapping[str, Mapping[str, Any]],
    *,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> dict[str, Any]:
    """Compute macro-averaged diagnostic choice mask across available val datasets."""
    if not per_ds_cal:
        raise ValueError("per_ds_cal cannot be empty")
    e_mot_macro = np.mean([np.asarray(v["e_mot_val"], dtype=np.float64) for v in per_ds_cal.values()], axis=0)
    e_sal_macro = np.mean([np.asarray(v["e_sal_val"], dtype=np.float64) for v in per_ds_cal.values()], axis=0)
    choice_mask = [1 if bool(e_sal_macro[h] < e_mot_macro[h]) else 0 for h in range(len(e_mot_macro))]
    first_sal = next((h for h, b in enumerate(choice_mask) if b == 1), None)
    crossover_sec = None if first_sal is None else round(float((first_sal + 1) * dt_sec), 6)
    return {
        "choice_mask": choice_mask,
        "crossover_horizon_sec": crossover_sec,
        "n_sal_horizons": int(sum(choice_mask)),
        "e_mot_macro_val": [float(x) for x in e_mot_macro],
        "e_sal_macro_val": [float(x) for x in e_sal_macro],
    }


def apply_horizon_select(
    mot_pred_xyz: np.ndarray,
    sal_pred_xyz: np.ndarray,
    choice_mask: Sequence[int | bool],
) -> np.ndarray:
    """Apply frozen per-horizon binary mask (`0=motion`, `1=saliency`) across `(N, H, 3)` arrays."""
    mot = normalize_xyz(np.asarray(mot_pred_xyz, dtype=np.float64))
    sal = normalize_xyz(np.asarray(sal_pred_xyz, dtype=np.float64))
    if mot.shape != sal.shape or mot.ndim != 3 or mot.shape[2] != 3:
        raise ValueError(f"Expected matching (N, H, 3) arrays; got mot={mot.shape}, sal={sal.shape}")
    horizon = mot.shape[1]
    if len(choice_mask) != horizon:
        raise ValueError(f"choice_mask length {len(choice_mask)} != horizon {horizon}")
    mask_arr = np.asarray([bool(int(b)) for b in choice_mask], dtype=bool).reshape(1, horizon, 1)
    return np.where(mask_arr, sal, mot)


def probe_horizon_select_latency_bs1(
    *,
    mot_pred_xyz: np.ndarray,
    choice_mask: Sequence[int | bool],
    origin_indices: np.ndarray,
    pair_keys: Sequence[tuple[str, str]],
    peak1_seq_by_pair: Mapping[tuple[str, str], np.ndarray] | None = None,
    sal_pred_xyz: np.ndarray | None = None,
    n_warmup: int = 10,
    n_probe: int = 200,
) -> tuple[float, float]:
    """Measure single-origin (`bs=1`) CPU latency for indexing + binary mask assembly."""
    n_avail, horizon, _ = mot_pred_xyz.shape
    if n_avail == 0:
        raise ValueError("Cannot probe horizon_select latency on zero origins")
    if peak1_seq_by_pair is None and sal_pred_xyz is None:
        raise ValueError("Either peak1_seq_by_pair or sal_pred_xyz must be provided")

    mask_arr = np.asarray([bool(int(b)) for b in choice_mask], dtype=bool).reshape(1, horizon, 1)
    warmup_idx = np.arange(min(n_warmup, n_avail), dtype=np.int64)
    probe_idx = np.linspace(0, n_avail - 1, num=min(n_probe, n_avail), dtype=np.int64)

    def _run_one(idx: int) -> np.ndarray:
        m_1 = mot_pred_xyz[idx : idx + 1]
        if peak1_seq_by_pair is not None:
            oi = int(origin_indices[idx])
            s_1 = peak1_seq_by_pair[pair_keys[idx]][oi + 1 : oi + 1 + horizon][None, :, :]
        else:
            assert sal_pred_xyz is not None
            s_1 = sal_pred_xyz[idx : idx + 1]
        return np.where(mask_arr, s_1, m_1)

    for idx in warmup_idx.tolist():
        _run_one(idx)

    times_ms: list[float] = []
    for idx in probe_idx.tolist():
        t0 = time.perf_counter()
        _run_one(idx)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return round(float(np.percentile(times_ms, 50)), 6), round(float(np.percentile(times_ms, 95)), 6)


# ---------------------------------------------------------------------------
# Baseline #4: CUB360-Style Cross-User Neighbor Baseline (`cub360_style`)
# ---------------------------------------------------------------------------


def predict_own_damped(
    hist: np.ndarray,
    *,
    rho: float,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
    k: int = CUB360_M_LR,
) -> np.ndarray:
    """Own-trajectory damped geodesic extrapolation matching `predict_linear_ls` at rho=1 and `predict_static` at rho=0."""
    if rho < 0.0 or rho > 1.0:
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    if rho == 0.0:
        return predict_static(hist, horizon=horizon, dt=dt)
    if rho == 1.0:
        return predict_linear_ls(hist, horizon=horizon, dt=dt, k=k)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")

    arr = normalize_xyz(np.asarray(hist, dtype=np.float64))
    was_2d = arr.ndim == 2
    if was_2d:
        arr = arr[None, :, :]
    elif arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D history array, got shape {arr.shape}")
    if arr.shape[1] < k + 1:
        raise ValueError(f"Need at least k + 1 = {k + 1} history points, got {arr.shape[1]}")

    p_t = arr[:, -1, :]
    v_num = np.zeros_like(p_t)
    denom = 0.0

    for j in range(1, k + 1):
        p_prev = arr[:, -1 - j, :]
        c_j = np.clip(np.sum(p_t * p_prev, axis=-1), -1.0, 1.0)
        w_j = p_prev - c_j[:, None] * p_t
        w_norm = np.linalg.norm(w_j, axis=-1)
        alpha_j = np.arctan2(w_norm, c_j)

        valid = (w_norm >= 1e-8) & (alpha_j >= 1e-8) & (alpha_j <= np.pi - 1e-6)
        u_j = np.zeros_like(p_t)
        if np.any(valid):
            u_j[valid] = alpha_j[valid, None] * (w_j[valid] / w_norm[valid, None])

        tj = -float(j) * dt
        v_num += tj * u_j
        denom += tj * tj

    v_t = v_num / denom
    v_t = v_t - np.sum(v_t * p_t, axis=-1, keepdims=True) * p_t
    omega = np.linalg.norm(v_t, axis=-1)

    dir_t = np.zeros_like(v_t)
    moving = omega >= 1e-8
    if np.any(moving):
        dir_t[moving] = v_t[moving] / omega[moving, None]

    h_steps = np.arange(1, horizon + 1, dtype=np.float64)
    damp_sum = (1.0 - np.power(float(rho), h_steps)) / (1.0 - float(rho))
    theta_h = omega[:, None] * (dt * damp_sum)[None, :]  # (B, H)
    preds = np.cos(theta_h)[:, :, None] * p_t[:, None, :] + np.sin(theta_h)[:, :, None] * dir_t[:, None, :]
    if np.any(~moving):
        preds[~moving] = p_t[~moving, None, :]
    preds = normalize_xyz(preds)
    return preds[0] if was_2d else preds


def build_cub360_reference_pool(
    dataset: str,
    *,
    split: str,
    entries: Sequence[SplitEntry],
    u_train_users: Sequence[str],
    u_test_users: Sequence[str] | None = None,
    root=None,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
) -> dict[str, dict[str, Any]]:
    """Load strictly non-test same-video reference traces (`U_train` only) with leakage guards.

    Returns `{video_id: {"user_ids": tuple[str, ...], "xyz": np.ndarray (R, T, 3), "user_index": dict}}`.
    """
    u_train_sorted = tuple(sorted({str(u) for u in u_train_users}))
    if not u_train_sorted:
        raise ValueError(f"Empty u_train_users for {dataset}")
    u_train_set = set(u_train_sorted)

    if u_test_users is not None:
        overlap = sorted(u_train_set & {str(u) for u in u_test_users})
        if overlap:
            raise AssertionError(f"CUB360 leakage guard: U_train overlaps U_test: {overlap}")

    eval_users = {str(e.user_id) for e in entries}
    if split in ("test", "test_4vid", "test_nossdav_csv"):
        leaked = sorted(eval_users & u_train_set)
        if leaked:
            raise AssertionError(f"CUB360 leakage guard: test split {dataset}/{split} contains U_train users {leaked}")
    elif split == "val":
        if u_test_users is not None:
            test_in_val = sorted(eval_users & {str(u) for u in u_test_users})
            if test_in_val:
                raise AssertionError(f"CUB360 leakage guard: val split {dataset} contains U_test users {test_in_val}")
        if len(u_train_sorted) < 2:
            raise ValueError(f"Need >= 2 U_train users for val LOO in CUB360, got {len(u_train_sorted)}")

    videos = sorted({str(e.video_id) for e in entries})
    pool: dict[str, dict[str, Any]] = {}
    for vid in videos:
        traces = []
        for uid in u_train_sorted:
            _, xyz = load_trace(dataset, vid, uid, root=root, cfg=cfg, validate=True)
            traces.append(np.asarray(xyz, dtype=np.float64))
        min_len = min(tr.shape[0] for tr in traces)
        stacked = normalize_xyz(np.stack([tr[:min_len] for tr in traces], axis=0))
        pool[vid] = {
            "user_ids": u_train_sorted,
            "xyz": stacked,
            "user_index": {uid: idx for idx, uid in enumerate(u_train_sorted)},
        }
    return pool


def _kernel_weights(d_sel: np.ndarray, tau_knn: float) -> np.ndarray:
    """Normalized exponential kernel weights along the last axis (`d_sel` sorted ascending)."""
    k_eff = d_sel.shape[-1]
    if math.isinf(tau_knn):
        return np.full_like(d_sel, 1.0 / float(k_eff), dtype=np.float64)
    if tau_knn <= 0.0:
        raise ValueError(f"tau_knn must be positive or inf, got {tau_knn}")
    scaled = -d_sel / float(tau_knn)
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    w = np.exp(scaled)
    denom = np.sum(w, axis=-1, keepdims=True)
    return w / np.maximum(denom, 1e-12)


def _aggregate_knn_centroid(
    ref_fut_sel: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute kernel-weighted extrinsic spherical centroid with nearest-neighbor fallback.

    `ref_fut_sel`: `(..., K_eff, 3)` (index 0 along `K_eff` is nearest neighbor)
    `weights`: `(..., K_eff)`
    """
    r_vec = np.sum(weights[..., None] * ref_fut_sel, axis=-2)
    norms = np.linalg.norm(r_vec, axis=-1)
    bad = (~np.all(np.isfinite(r_vec), axis=-1)) | (norms < 1e-8)
    out = r_vec / np.maximum(norms[..., None], 1e-12)
    if np.any(bad):
        nn_fallback = ref_fut_sel[..., 0, :]
        out = np.where(bad[..., None], nn_fallback, out)
    return normalize_xyz(out)


def _compute_hist_knn_bank(
    *,
    hist_xyz: np.ndarray,
    video_ids: Sequence[str],
    user_ids: Sequence[str],
    origin_indices: np.ndarray,
    ref_pool: Mapping[str, Mapping[str, Any]],
    k_values: Sequence[int],
    tau_values: Sequence[float],
    horizon: int,
    w_knn: int = CUB360_W_KNN,
) -> dict[tuple[int, float], np.ndarray]:
    """Precompute `(N, H, 3)` `hist_knn` predictions across `(K, tau_knn)` with strict LOO exclusion."""
    n_origins = hist_xyz.shape[0]
    if hist_xyz.shape[1] < w_knn:
        raise ValueError(f"Need at least w_knn={w_knn} history points, got {hist_xyz.shape[1]}")

    hist_win = normalize_xyz(hist_xyz[:, -w_knn:, :])
    tau_keys = [parse_tau_knn(t) for t in tau_values]
    out: dict[tuple[int, float], np.ndarray] = {
        (int(k), t): np.empty((n_origins, horizon, 3), dtype=np.float64)
        for k in k_values
        for t in tau_keys
    }

    # Group by (video_id, target_user_id_if_in_ref_else_"*") so LOO slice is computed identically per pool.
    groups: dict[tuple[str, int], list[int]] = {}
    for idx in range(n_origins):
        vid = str(video_ids[idx])
        uid = str(user_ids[idx])
        excl_idx = ref_pool[vid]["user_index"].get(uid, -1)
        groups.setdefault((vid, excl_idx), []).append(idx)

    for (vid, excl_idx), idx_list in groups.items():
        ref_xyz_all = ref_pool[vid]["xyz"]
        n_total_ref = ref_xyz_all.shape[0]
        if excl_idx >= 0:
            keep = np.ones(n_total_ref, dtype=bool)
            keep[excl_idx] = False
            ref_xyz = ref_xyz_all[keep]
        else:
            ref_xyz = ref_xyz_all
        n_ref = ref_xyz.shape[0]
        if n_ref == 0:
            raise ValueError(f"No reference users remaining for video={vid!r} after excluding index {excl_idx}")

        idx_arr = np.asarray(idx_list, dtype=np.int64)
        ois = origin_indices[idx_arr]
        tgt_hw = hist_win[idx_arr]  # (G, W, 3)

        # Gather reference history and future slices for this group's origin indices.
        hist_offsets = np.arange(-w_knn + 1, 1, dtype=np.int64)[None, :] + ois[:, None]  # (G, W)
        fut_offsets = np.arange(1, horizon + 1, dtype=np.int64)[None, :] + ois[:, None]  # (G, H)
        ref_hw = ref_xyz[:, hist_offsets, :]  # (R, G, W, 3)
        ref_fw = ref_xyz[:, fut_offsets, :]   # (R, G, H, 3)

        # Transpose to (G, R, ...) for clean sorting per origin.
        ref_hw_g = np.transpose(ref_hw, (1, 0, 2, 3))  # (G, R, W, 3)
        ref_fw_g = np.transpose(ref_fw, (1, 0, 2, 3))  # (G, R, H, 3)

        dists_step = _pair_ortho_rad(ref_hw_g, tgt_hw[:, None, :, :])  # (G, R, W)
        dists = np.mean(dists_step, axis=-1)  # (G, R)
        order = np.argsort(dists, axis=-1, kind="stable")  # (G, R) deterministic tie-break by sorted user_id

        g_idx = np.arange(len(idx_list))[:, None]
        sorted_dists = dists[g_idx, order]  # (G, R)
        sorted_fut = ref_fw_g[g_idx, order]  # (G, R, H, 3)

        for k in k_values:
            k_eff = min(int(k), n_ref)
            d_k = sorted_dists[:, :k_eff]  # (G, K_eff)
            f_k = sorted_fut[:, :k_eff, :, :]  # (G, K_eff, H, 3)
            for tau_v in tau_keys:
                w = _kernel_weights(d_k, tau_v)  # (G, K_eff)
                # Broadcast weight across horizon H: w[:, None, :] against f_k transposed -> (G, H, K_eff, 3)
                f_kh = np.transpose(f_k, (0, 2, 1, 3))
                w_kh = np.broadcast_to(w[:, None, :], (len(idx_list), horizon, k_eff))
                out[(int(k), tau_v)][idx_arr] = _aggregate_knn_centroid(f_kh, w_kh)

    return out


def _compute_future_knn_bank(
    *,
    own_preds: np.ndarray,
    video_ids: Sequence[str],
    user_ids: Sequence[str],
    origin_indices: np.ndarray,
    ref_pool: Mapping[str, Mapping[str, Any]],
    k_values: Sequence[int],
    tau_values: Sequence[float],
    horizon: int,
) -> dict[tuple[int, float], np.ndarray]:
    """Precompute `(N, H, 3)` `future_knn` predictions for one `own_preds` across `(K, tau_knn)`."""
    n_origins = own_preds.shape[0]
    own_u = normalize_xyz(own_preds)
    tau_keys = [parse_tau_knn(t) for t in tau_values]
    out: dict[tuple[int, float], np.ndarray] = {
        (int(k), t): np.empty((n_origins, horizon, 3), dtype=np.float64)
        for k in k_values
        for t in tau_keys
    }

    groups: dict[tuple[str, int], list[int]] = {}
    for idx in range(n_origins):
        vid = str(video_ids[idx])
        uid = str(user_ids[idx])
        excl_idx = ref_pool[vid]["user_index"].get(uid, -1)
        groups.setdefault((vid, excl_idx), []).append(idx)

    for (vid, excl_idx), idx_list in groups.items():
        ref_xyz_all = ref_pool[vid]["xyz"]
        n_total_ref = ref_xyz_all.shape[0]
        if excl_idx >= 0:
            keep = np.ones(n_total_ref, dtype=bool)
            keep[excl_idx] = False
            ref_xyz = ref_xyz_all[keep]
        else:
            ref_xyz = ref_xyz_all
        n_ref = ref_xyz.shape[0]
        if n_ref == 0:
            raise ValueError(f"No reference users remaining for video={vid!r} after excluding index {excl_idx}")

        idx_arr = np.asarray(idx_list, dtype=np.int64)
        ois = origin_indices[idx_arr]
        own_g = own_u[idx_arr]  # (G, H, 3)

        fut_offsets = np.arange(1, horizon + 1, dtype=np.int64)[None, :] + ois[:, None]  # (G, H)
        ref_fw = ref_xyz[:, fut_offsets, :]  # (R, G, H, 3)
        ref_ghr = np.transpose(ref_fw, (1, 2, 0, 3))  # (G, H, R, 3)

        dists = _pair_ortho_rad(ref_ghr, own_g[:, :, None, :])  # (G, H, R)
        order = np.argsort(dists, axis=-1, kind="stable")  # (G, H, R)

        g_idx = np.arange(len(idx_list))[:, None, None]
        h_idx = np.arange(horizon)[None, :, None]
        sorted_dists = dists[g_idx, h_idx, order]  # (G, H, R)
        sorted_fut = ref_ghr[g_idx, h_idx, order]  # (G, H, R, 3)

        for k in k_values:
            k_eff = min(int(k), n_ref)
            d_k = sorted_dists[:, :, :k_eff]  # (G, H, K_eff)
            f_k = sorted_fut[:, :, :k_eff, :]  # (G, H, K_eff, 3)
            for tau_v in tau_keys:
                w = _kernel_weights(d_k, tau_v)  # (G, H, K_eff)
                out[(int(k), tau_v)][idx_arr] = _aggregate_knn_centroid(f_k, w)

    return out


def mix_own_and_knn(
    own_preds: np.ndarray,
    knn_preds: np.ndarray,
    *,
    tau_mix: float,
    dt: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> np.ndarray:
    """Horizon-decaying geodesic SLERP mixing between own extrapolation and KNN prediction."""
    if tau_mix < 0.0:
        raise ValueError(f"tau_mix must be >= 0, got {tau_mix}")
    horizon = own_preds.shape[-2]
    if float(tau_mix) == 0.0:
        return normalize_xyz(knn_preds)
    h_sec = np.arange(1, horizon + 1, dtype=np.float64) * float(dt)
    w_own = np.exp(-h_sec / float(tau_mix))
    w_knn = np.broadcast_to((1.0 - w_own)[None, :], own_preds.shape[:-1])
    return slerp_unit(own_preds, knn_preds, w_knn)


def predict_cub360_style(
    *,
    hist_xyz: np.ndarray,
    video_ids: Sequence[str],
    user_ids: Sequence[str],
    origin_indices: np.ndarray,
    ref_pool: Mapping[str, Mapping[str, Any]],
    knn_mode: str,
    K: int,
    tau_knn: float | str,
    rho: float,
    tau_mix: float,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
    w_knn: int = CUB360_W_KNN,
) -> np.ndarray:
    """Evaluate `cub360_style` predictions `(N, H, 3)` for a single hyperparameter configuration."""
    if knn_mode not in CUB360_KNN_MODES:
        raise ValueError(f"Unknown knn_mode {knn_mode!r}; expected one of {CUB360_KNN_MODES}")
    tau_v = parse_tau_knn(tau_knn)
    own_preds = predict_own_damped(hist_xyz, rho=float(rho), horizon=horizon, dt=dt, k=CUB360_M_LR)
    if knn_mode == "hist_knn":
        knn_bank = _compute_hist_knn_bank(
            hist_xyz=hist_xyz,
            video_ids=video_ids,
            user_ids=user_ids,
            origin_indices=origin_indices,
            ref_pool=ref_pool,
            k_values=(int(K),),
            tau_values=(tau_v,),
            horizon=horizon,
            w_knn=w_knn,
        )
    else:
        knn_bank = _compute_future_knn_bank(
            own_preds=own_preds,
            video_ids=video_ids,
            user_ids=user_ids,
            origin_indices=origin_indices,
            ref_pool=ref_pool,
            k_values=(int(K),),
            tau_values=(tau_v,),
            horizon=horizon,
        )
    knn_preds = knn_bank[(int(K), tau_v)]
    return mix_own_and_knn(own_preds, knn_preds, tau_mix=float(tau_mix), dt=dt)


def _cub360_rank_key(row: Mapping[str, Any]) -> tuple[float, float, int, int, float, float, float]:
    return (
        float(row["ortho_rad_5s"]),
        float(row["ortho_rad_1s"]),
        0 if row["knn_mode"] == "hist_knn" else 1,
        int(row["K"]),
        parse_tau_knn(row["tau_knn"]),
        float(row["rho"]),
        float(row["tau_mix"]),
    )


def select_cub360_best(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Select winning `cub360_style` config minimizing `ortho_rad_mean_all` with 1e-4 rad tie-breaking."""
    if not rows:
        raise ValueError("Cannot select best from empty rows")
    best_all = min(float(r["ortho_rad_mean_all"]) for r in rows)
    tie_band = [r for r in rows if float(r["ortho_rad_mean_all"]) <= best_all + CUB360_TIE_BAND_RAD]
    winner = min(tie_band, key=_cub360_rank_key)
    return dict(winner)


def calibrate_cub360_val(
    *,
    hist_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    video_ids: Sequence[str],
    user_ids: Sequence[str],
    origin_indices: np.ndarray,
    ref_pool: Mapping[str, Mapping[str, Any]],
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
    k_grid: Sequence[int] = CUB360_K_GRID,
    tau_knn_grid: Sequence[float] = CUB360_TAU_KNN_GRID,
    rho_grid: Sequence[float] = CUB360_RHO_GRID,
    tau_mix_grid: Sequence[float] = CUB360_TAU_MIX_GRID,
) -> dict[str, Any]:
    """Sweep all 672 `cub360_style` configurations on `val` and select the best configuration."""
    gt_u = normalize_xyz(np.asarray(gt_xyz, dtype=np.float64))
    tau_keys = [parse_tau_knn(t) for t in tau_knn_grid]

    own_by_rho = {
        float(rho): predict_own_damped(hist_xyz, rho=float(rho), horizon=horizon, dt=dt, k=CUB360_M_LR)
        for rho in rho_grid
    }
    hist_knn_bank = _compute_hist_knn_bank(
        hist_xyz=hist_xyz,
        video_ids=video_ids,
        user_ids=user_ids,
        origin_indices=origin_indices,
        ref_pool=ref_pool,
        k_values=k_grid,
        tau_values=tau_keys,
        horizon=horizon,
    )
    future_knn_by_rho = {
        float(rho): _compute_future_knn_bank(
            own_preds=own_by_rho[float(rho)],
            video_ids=video_ids,
            user_ids=user_ids,
            origin_indices=origin_indices,
            ref_pool=ref_pool,
            k_values=k_grid,
            tau_values=tau_keys,
            horizon=horizon,
        )
        for rho in rho_grid
    }

    h_sec = np.arange(1, horizon + 1, dtype=np.float64) * float(dt)
    w_knn_by_tmix: dict[float, np.ndarray] = {}
    for tm in tau_mix_grid:
        tm_f = float(tm)
        if tm_f == 0.0:
            w_knn_by_tmix[tm_f] = np.ones((1, horizon), dtype=np.float64)
        else:
            w_knn_by_tmix[tm_f] = (1.0 - np.exp(-h_sec / tm_f))[None, :]

    grid_rows: list[dict[str, Any]] = []
    for knn_mode in CUB360_KNN_MODES:
        for rho in rho_grid:
            rho_f = float(rho)
            own_p = own_by_rho[rho_f]
            knn_bank = hist_knn_bank if knn_mode == "hist_knn" else future_knn_by_rho[rho_f]
            for k in k_grid:
                k_i = int(k)
                for tau_v in tau_keys:
                    knn_p = knn_bank[(k_i, tau_v)]
                    for tm in tau_mix_grid:
                        tm_f = float(tm)
                        if tm_f == 0.0:
                            pred = knn_p
                        else:
                            pred = slerp_unit(own_p, knn_p, w_knn_by_tmix[tm_f])
                        errs = orthodromic_distance_rad(pred, gt_u)
                        grid_rows.append(
                            {
                                "knn_mode": knn_mode,
                                "K": k_i,
                                "tau_knn": format_tau_knn(tau_v),
                                "rho": rho_f,
                                "tau_mix": tm_f,
                                "ortho_rad_1s": float(np.mean(errs[:, 4])),
                                "ortho_rad_5s": float(np.mean(errs[:, 24])),
                                "ortho_rad_mean_all": float(np.mean(errs)),
                            }
                        )

    best = select_cub360_best(grid_rows)
    best_per_mode = {
        mode: select_cub360_best([r for r in grid_rows if r["knn_mode"] == mode])
        for mode in CUB360_KNN_MODES
    }
    sorted_rows = sorted(
        grid_rows,
        key=lambda r: (float(r["ortho_rad_mean_all"]), *_cub360_rank_key(r)),
    )
    return {
        "best": best,
        "best_per_mode": best_per_mode,
        "top_20": sorted_rows[:20],
        "n_grid_total": len(grid_rows),
        "grid_rows": grid_rows,
    }


def calibrate_cub360_pooled_diagnostic(per_ds_cal: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Compute macro-averaged diagnostic `cub360_style` config across available val datasets."""
    if not per_ds_cal:
        raise ValueError("per_ds_cal cannot be empty")
    datasets = sorted(per_ds_cal)
    first_rows = per_ds_cal[datasets[0]]["grid_rows"]
    pooled_rows: list[dict[str, Any]] = []
    for idx, r0 in enumerate(first_rows):
        rows_i = [per_ds_cal[ds]["grid_rows"][idx] for ds in datasets]
        pooled_rows.append(
            {
                "knn_mode": r0["knn_mode"],
                "K": int(r0["K"]),
                "tau_knn": r0["tau_knn"],
                "rho": float(r0["rho"]),
                "tau_mix": float(r0["tau_mix"]),
                "ortho_rad_1s": float(np.mean([r["ortho_rad_1s"] for r in rows_i])),
                "ortho_rad_5s": float(np.mean([r["ortho_rad_5s"] for r in rows_i])),
                "ortho_rad_mean_all": float(np.mean([r["ortho_rad_mean_all"] for r in rows_i])),
            }
        )
    best = select_cub360_best(pooled_rows)
    sorted_rows = sorted(
        pooled_rows,
        key=lambda r: (float(r["ortho_rad_mean_all"]), *_cub360_rank_key(r)),
    )
    return {
        "best": best,
        "top_20": sorted_rows[:20],
        "n_grid_total": len(pooled_rows),
    }


def probe_cub360_latency_bs1(
    *,
    hist_xyz: np.ndarray,
    video_ids: Sequence[str],
    user_ids: Sequence[str],
    origin_indices: np.ndarray,
    ref_pool: Mapping[str, Mapping[str, Any]],
    params: Mapping[str, Any],
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    dt: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
    w_knn: int = CUB360_W_KNN,
    n_warmup: int = 10,
    n_probe: int = 200,
) -> tuple[float, float]:
    """Measure single-origin (`bs=1`) CPU latency for `cub360_style`."""
    n_avail = hist_xyz.shape[0]
    if n_avail == 0:
        raise ValueError("Cannot probe cub360_style latency on zero origins")

    knn_mode = str(params["knn_mode"])
    k_val = int(params["K"])
    tau_v = parse_tau_knn(params["tau_knn"])
    rho_v = float(params["rho"])
    tmix_v = float(params["tau_mix"])
    h_sec = np.arange(1, horizon + 1, dtype=np.float64) * float(dt)
    w_knn_vec = np.ones(horizon, dtype=np.float64) if tmix_v == 0.0 else (1.0 - np.exp(-h_sec / tmix_v))

    # Pre-filter reference pools per (vid, uid) so LOO check isn't repeated with dict lookups inside loop,
    # while keeping distance calculation, top-K selection, weighted centroid, and SLERP timed inside `_run_one`.
    warmup_idx = np.arange(min(n_warmup, n_avail), dtype=np.int64)
    probe_idx = np.linspace(0, n_avail - 1, num=min(n_probe, n_avail), dtype=np.int64)

    def _run_one(idx: int) -> np.ndarray:
        vid = str(video_ids[idx])
        uid = str(user_ids[idx])
        oi = int(origin_indices[idx])
        h_1 = hist_xyz[idx : idx + 1]
        own_1 = predict_own_damped(h_1, rho=rho_v, horizon=horizon, dt=dt, k=CUB360_M_LR)[0]

        pool_v = ref_pool[vid]
        ref_xyz_all = pool_v["xyz"]
        excl = pool_v["user_index"].get(uid, -1)
        if excl >= 0:
            ref_xyz = np.delete(ref_xyz_all, excl, axis=0)
        else:
            ref_xyz = ref_xyz_all
        k_eff = min(k_val, ref_xyz.shape[0])
        ref_fut = ref_xyz[:, oi + 1 : oi + 1 + horizon, :]  # (R, H, 3)

        if knn_mode == "hist_knn":
            tgt_hw = h_1[0, -w_knn:, :]  # (W, 3)
            ref_hw = ref_xyz[:, oi - w_knn + 1 : oi + 1, :]  # (R, W, 3)
            dists = np.mean(_pair_ortho_rad(ref_hw, tgt_hw[None, :, :]), axis=-1)  # (R,)
            top_idx = np.argsort(dists, kind="stable")[:k_eff]
            w = _kernel_weights(dists[top_idx], tau_v)  # (K_eff,)
            knn_1 = _aggregate_knn_centroid(np.transpose(ref_fut[top_idx], (1, 0, 2)), np.broadcast_to(w[None, :], (horizon, k_eff)))
        else:
            dists = _pair_ortho_rad(ref_fut, own_1[None, :, :])  # (R, H)
            order = np.argsort(dists, axis=0, kind="stable")[:k_eff, :]  # (K_eff, H)
            h_cols = np.arange(horizon)[None, :]
            d_k = dists[order, h_cols].T  # (H, K_eff)
            f_k = np.transpose(ref_fut[order, h_cols], (1, 0, 2))  # (H, K_eff, 3)
            w = _kernel_weights(d_k, tau_v)  # (H, K_eff)
            knn_1 = _aggregate_knn_centroid(f_k, w)

        if tmix_v == 0.0:
            return knn_1
        return slerp_unit(own_1, knn_1, w_knn_vec)

    for idx in warmup_idx.tolist():
        _run_one(idx)

    times_ms: list[float] = []
    for idx in probe_idx.tolist():
        t0 = time.perf_counter()
        _run_one(idx)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return round(float(np.percentile(times_ms, 50)), 6), round(float(np.percentile(times_ms, 95)), 6)
