"""Spherical viewport evaluation metrics and horizon aggregation.

Implements:
- Orthodromic (great-circle) distance in radians and degrees
- Area-preserving spherical rectilinear FoV IoU (110 deg H x 90 deg V) via Fibonacci lattice
- 4 x 8 equirectangular tile hit rate (and optional Tile F1)
- Sample-level, video-macro, and trace-level horizon aggregation
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Sequence

import numpy as np

from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, cartesian_to_eulerian, normalize_xyz


def orthodromic_distance_rad(pred_xyz: np.ndarray, true_xyz: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Great-circle angular distance in radians over (..., 3) vectors.

    Uses atan2(||p_hat x p_true||, p_hat . p_true), which equals arccos(p_hat . p_true)
    while avoiding sqrt(eps) precision loss near 0 and pi.
    """
    p_hat = normalize_xyz(pred_xyz, eps=eps)
    p_true = normalize_xyz(true_xyz, eps=eps)
    dots = np.clip(np.sum(p_hat * p_true, axis=-1), -1.0, 1.0)
    cross_norm = np.linalg.norm(np.cross(p_hat, p_true), axis=-1)
    return np.arctan2(cross_norm, dots)


def orthodromic_distance_deg(pred_xyz: np.ndarray, true_xyz: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Great-circle angular distance in degrees over (..., 3) vectors."""
    return np.degrees(orthodromic_distance_rad(pred_xyz, true_xyz, eps=eps))


@lru_cache(maxsize=8)
def _fibonacci_sphere_cached(n: int) -> np.ndarray:
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    idx = np.arange(n, dtype=np.float64)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    z = 1.0 - 2.0 * (idx + 0.5) / float(n)
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = golden_angle * idx
    pts = np.stack((np.cos(theta) * radius, np.sin(theta) * radius, z), axis=-1)
    pts.setflags(write=False)
    return pts


def fibonacci_sphere(n: int = DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) -> np.ndarray:
    """Deterministic equal-area Fibonacci sphere lattice of shape (n, 3)."""
    return _fibonacci_sphere_cached(int(n)).copy()


def _camera_basis(p_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct orthonormal camera basis (r, e, p) with zero head roll and pole fallback."""
    p_u = normalize_xyz(p_flat)
    z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_alt = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    near_pole = np.abs(p_u[:, 2]) >= (1.0 - 1e-6)
    up_ref = np.where(near_pole[:, None], z_alt[None, :], z_up[None, :])
    right = normalize_xyz(np.cross(up_ref, p_u))
    elev = normalize_xyz(np.cross(p_u, right))
    return right, elev, p_u


def _fov_mask_flat(
    p_flat: np.ndarray,
    q: np.ndarray,
    tan_half_h: float,
    tan_half_v: float,
) -> np.ndarray:
    right, elev, fwd = _camera_basis(p_flat)
    q_t = q.T
    qp = fwd @ q_t
    qr = right @ q_t
    qe = elev @ q_t
    return (qp > 0.0) & (np.abs(qr) <= tan_half_h * qp) & (np.abs(qe) <= tan_half_v * qp)


def fov_mask_rectilinear(
    p: np.ndarray,
    q: np.ndarray,
    h_fov_deg: float = DEFAULT_PROTOCOL.FOV_HORIZONTAL_DEG,
    v_fov_deg: float = DEFAULT_PROTOCOL.FOV_VERTICAL_DEG,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Boolean mask of lattice points q inside rectilinear FoV(p), shape (*p.shape[:-1], len(q))."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = normalize_xyz(np.asarray(q, dtype=np.float64))
    if p_arr.shape[-1] != 3 or q_arr.ndim != 2 or q_arr.shape[1] != 3:
        raise ValueError(f"Invalid shapes p={p_arr.shape}, q={q_arr.shape}")
    lead_shape = p_arr.shape[:-1]
    p_flat = p_arr.reshape(-1, 3)
    n_items = p_flat.shape[0]
    n_quad = q_arr.shape[0]
    tan_half_h = float(np.tan(np.radians(h_fov_deg * 0.5)))
    tan_half_v = float(np.tan(np.radians(v_fov_deg * 0.5)))

    out = np.empty((n_items, n_quad), dtype=bool)
    for start in range(0, n_items, chunk_size):
        end = min(n_items, start + chunk_size)
        out[start:end] = _fov_mask_flat(p_flat[start:end], q_arr, tan_half_h, tan_half_v)
    return out.reshape(*lead_shape, n_quad)


def tile_grid_ids(
    q: np.ndarray,
    rows: int = DEFAULT_PROTOCOL.TILE_ROWS,
    cols: int = DEFAULT_PROTOCOL.TILE_COLS,
) -> np.ndarray:
    """Assign 3D unit vectors q (N, 3) to equirectangular tile IDs in {0, ..., rows*cols - 1}."""
    theta, phi = cartesian_to_eulerian(q)
    row_idx = np.clip(np.floor((phi / np.pi) * rows).astype(np.int64), 0, rows - 1)
    col_idx = np.clip(np.floor((theta / (2.0 * np.pi)) * cols).astype(np.int64), 0, cols - 1)
    return row_idx * cols + col_idx


@lru_cache(maxsize=16)
def _tile_indicator_matrix(n_quad: int, rows: int, cols: int) -> np.ndarray:
    q = _fibonacci_sphere_cached(n_quad)
    ids = tile_grid_ids(q, rows=rows, cols=cols)
    mat = np.zeros((n_quad, rows * cols), dtype=np.float32)
    mat[np.arange(n_quad), ids] = 1.0
    mat.setflags(write=False)
    return mat


def _validate_pred_true_pair(pred_xyz: np.ndarray, true_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    pred = np.asarray(pred_xyz, dtype=np.float64)
    true = np.asarray(true_xyz, dtype=np.float64)
    if pred.shape != true.shape or pred.shape[-1] != 3:
        raise ValueError(f"Expected matching (..., 3) shapes, got {pred.shape} and {true.shape}")
    return pred.reshape(-1, 3), true.reshape(-1, 3), pred.shape[:-1]


def viewport_overlap_and_tile_hit(
    pred_xyz: np.ndarray,
    true_xyz: np.ndarray,
    h_fov_deg: float = DEFAULT_PROTOCOL.FOV_HORIZONTAL_DEG,
    v_fov_deg: float = DEFAULT_PROTOCOL.FOV_VERTICAL_DEG,
    rows: int = DEFAULT_PROTOCOL.TILE_ROWS,
    cols: int = DEFAULT_PROTOCOL.TILE_COLS,
    q: np.ndarray | None = None,
    n_quad: int = DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (fov_iou, tile_hit_recall, tile_f1) in a single chunked pass."""
    pred_flat, true_flat, lead_shape = _validate_pred_true_pair(pred_xyz, true_xyz)
    if q is None:
        q_arr = _fibonacci_sphere_cached(int(n_quad))
        tile_mat = _tile_indicator_matrix(int(n_quad), int(rows), int(cols))
    else:
        q_arr = normalize_xyz(np.asarray(q, dtype=np.float64))
        ids = tile_grid_ids(q_arr, rows=rows, cols=cols)
        tile_mat = np.zeros((q_arr.shape[0], rows * cols), dtype=np.float32)
        tile_mat[np.arange(q_arr.shape[0]), ids] = 1.0

    tan_half_h = float(np.tan(np.radians(h_fov_deg * 0.5)))
    tan_half_v = float(np.tan(np.radians(v_fov_deg * 0.5)))

    n_items = pred_flat.shape[0]
    iou_out = np.empty(n_items, dtype=np.float64)
    hit_out = np.empty(n_items, dtype=np.float64)
    f1_out = np.empty(n_items, dtype=np.float64)

    for start in range(0, n_items, chunk_size):
        end = min(n_items, start + chunk_size)
        m_pred = _fov_mask_flat(pred_flat[start:end], q_arr, tan_half_h, tan_half_v)
        m_true = _fov_mask_flat(true_flat[start:end], q_arr, tan_half_h, tan_half_v)

        inter = np.sum(m_pred & m_true, axis=1, dtype=np.float64)
        union = np.sum(m_pred | m_true, axis=1, dtype=np.float64)
        iou_out[start:end] = np.where(union > 0.0, inter / np.maximum(union, 1.0), 0.0)

        t_pred = (m_pred.astype(np.float32) @ tile_mat) > 0.0
        t_true = (m_true.astype(np.float32) @ tile_mat) > 0.0
        t_inter = np.sum(t_pred & t_true, axis=1, dtype=np.float64)
        n_true_tiles = np.sum(t_true, axis=1, dtype=np.float64)
        n_pred_tiles = np.sum(t_pred, axis=1, dtype=np.float64)
        hit_out[start:end] = np.where(n_true_tiles > 0.0, t_inter / np.maximum(n_true_tiles, 1.0), 0.0)
        denom = n_pred_tiles + n_true_tiles
        f1_out[start:end] = np.where(denom > 0.0, (2.0 * t_inter) / np.maximum(denom, 1.0), 0.0)

    if lead_shape == ():
        return (
            np.asarray(iou_out[0], dtype=np.float64),
            np.asarray(hit_out[0], dtype=np.float64),
            np.asarray(f1_out[0], dtype=np.float64),
        )
    return iou_out.reshape(lead_shape), hit_out.reshape(lead_shape), f1_out.reshape(lead_shape)


def spherical_fov_iou(
    pred_xyz: np.ndarray,
    true_xyz: np.ndarray,
    h_fov_deg: float = DEFAULT_PROTOCOL.FOV_HORIZONTAL_DEG,
    v_fov_deg: float = DEFAULT_PROTOCOL.FOV_VERTICAL_DEG,
    q: np.ndarray | None = None,
    n_quad: int = DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Area-preserving spherical rectilinear FoV IoU in [0, 1]."""
    iou, _, _ = viewport_overlap_and_tile_hit(
        pred_xyz,
        true_xyz,
        h_fov_deg=h_fov_deg,
        v_fov_deg=v_fov_deg,
        q=q,
        n_quad=n_quad,
        chunk_size=chunk_size,
    )
    return iou


def tile_hit_rate(
    pred_xyz: np.ndarray,
    true_xyz: np.ndarray,
    h_fov_deg: float = DEFAULT_PROTOCOL.FOV_HORIZONTAL_DEG,
    v_fov_deg: float = DEFAULT_PROTOCOL.FOV_VERTICAL_DEG,
    rows: int = DEFAULT_PROTOCOL.TILE_ROWS,
    cols: int = DEFAULT_PROTOCOL.TILE_COLS,
    q: np.ndarray | None = None,
    n_quad: int = DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS,
    return_f1: bool = False,
    chunk_size: int = 4096,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Equirectangular tile hit recall (and optional Tile F1) in [0, 1]."""
    _, hit, f1 = viewport_overlap_and_tile_hit(
        pred_xyz,
        true_xyz,
        h_fov_deg=h_fov_deg,
        v_fov_deg=v_fov_deg,
        rows=rows,
        cols=cols,
        q=q,
        n_quad=n_quad,
        chunk_size=chunk_size,
    )
    return (hit, f1) if return_f1 else hit


def aggregate_horizon_metrics(
    pred_xyz: np.ndarray,
    true_xyz: np.ndarray,
    video_ids: Sequence[str] | None = None,
    user_ids: Sequence[str] | None = None,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
) -> dict[str, Any]:
    """Aggregate sample-level, video-macro, and trace-level horizon curves and summary scalars.

    Expects `pred_xyz` and `true_xyz` of shape (n_origins, H, 3).
    """
    pred = np.asarray(pred_xyz, dtype=np.float64)
    true = np.asarray(true_xyz, dtype=np.float64)
    if pred.ndim != 3 or pred.shape != true.shape or pred.shape[2] != 3:
        raise ValueError(f"Expected (n_origins, H, 3) arrays, got {pred.shape} and {true.shape}")
    n_origins, horizon, _ = pred.shape
    if n_origins == 0:
        raise ValueError("Cannot aggregate metrics over zero origins")

    ortho_rad = orthodromic_distance_rad(pred, true)
    fov_iou, tile_hit, tile_f1 = viewport_overlap_and_tile_hit(
        pred,
        true,
        h_fov_deg=cfg.FOV_HORIZONTAL_DEG,
        v_fov_deg=cfg.FOV_VERTICAL_DEG,
        rows=cfg.TILE_ROWS,
        cols=cfg.TILE_COLS,
        n_quad=cfg.FOV_QUADRATURE_POINTS,
    )

    ortho_rad_mean = np.mean(ortho_rad, axis=0)
    fov_iou_mean = np.mean(fov_iou, axis=0)
    tile_hit_mean = np.mean(tile_hit, axis=0)
    tile_f1_mean = np.mean(tile_f1, axis=0)

    if video_ids is not None:
        if len(video_ids) != n_origins:
            raise ValueError(f"video_ids length {len(video_ids)} != n_origins {n_origins}")
        v_arr = np.asarray([str(v) for v in video_ids])
        unique_videos = sorted(set(v_arr.tolist()))
        per_video_means = [np.mean(ortho_rad[v_arr == vid], axis=0) for vid in unique_videos]
        ortho_rad_video_macro = np.mean(np.stack(per_video_means, axis=0), axis=0)
    else:
        v_arr = np.asarray(["all"] * n_origins)
        ortho_rad_video_macro = ortho_rad_mean.copy()

    if user_ids is not None:
        if len(user_ids) != n_origins:
            raise ValueError(f"user_ids length {len(user_ids)} != n_origins {n_origins}")
        u_arr = np.asarray([str(u) for u in user_ids])
    else:
        u_arr = np.asarray(["all"] * n_origins)

    # Trace-level clustering preserves deterministic ordering by (video_id, user_id).
    trace_groups: dict[tuple[str, str], list[int]] = {}
    for idx, (vid, uid) in enumerate(zip(v_arr.tolist(), u_arr.tolist())):
        trace_groups.setdefault((vid, uid), []).append(idx)
    trace_keys = sorted(trace_groups)
    trace_ortho_rad_mean = np.stack(
        [np.mean(ortho_rad[trace_groups[k]], axis=0) for k in trace_keys], axis=0
    ).astype(np.float32)
    trace_video_ids = np.asarray([k[0] for k in trace_keys], dtype=str)
    trace_user_ids = np.asarray([k[1] for k in trace_keys], dtype=str)

    horizons_sec = np.arange(1, horizon + 1, dtype=np.float64) * cfg.SAMPLING_RATE_SEC
    summary: dict[str, float] = {
        "ortho_rad_h02s": float(ortho_rad_mean[0]),
        "ortho_rad_mean_all": float(np.mean(ortho_rad_mean)),
    }
    for sec, h_idx in zip(cfg.SUMMARY_HORIZONS_SEC, cfg.summary_horizon_indices):
        if h_idx < horizon:
            tag = f"{int(round(sec))}s" if abs(sec - round(sec)) < 1e-6 else f"{sec:g}s"
            summary[f"ortho_rad_{tag}"] = float(ortho_rad_mean[h_idx])
            summary[f"ortho_deg_{tag}"] = float(np.degrees(ortho_rad_mean[h_idx]))
            if tag in ("1s", "3s", "5s"):
                summary[f"fov_iou_{tag}"] = float(fov_iou_mean[h_idx])
                summary[f"tile_hit_{tag}"] = float(tile_hit_mean[h_idx])

    return {
        "arrays": {
            "horizons_sec": horizons_sec,
            "ortho_rad_mean": ortho_rad_mean,
            "ortho_rad_video_macro": ortho_rad_video_macro,
            "fov_iou_mean": fov_iou_mean,
            "tile_hit_mean": tile_hit_mean,
            "tile_f1_mean": tile_f1_mean,
            "trace_ortho_rad_mean": trace_ortho_rad_mean,
            "trace_video_ids": trace_video_ids,
            "trace_user_ids": trace_user_ids,
        },
        "summary": summary,
    }
