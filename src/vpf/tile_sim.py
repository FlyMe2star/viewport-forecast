"""Pure-NumPy trace-driven 360-degree tiled transmission simulator (`tile_sim`).

All simulation parameters are locked prior to execution and hashed via `params_sha256`
to guarantee identical evaluation across predictors with zero model re-inference and
zero torch imports.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from vpf.fusion import paired_bootstrap_ci
from vpf.metrics import _fibonacci_sphere_cached, _fov_mask_flat, _tile_indicator_matrix
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, normalize_xyz

# ---------------------------------------------------------------------------
# Pre-Registered Locked Simulation Constants
# ---------------------------------------------------------------------------

TILE_ROWS: int = DEFAULT_PROTOCOL.TILE_ROWS
TILE_COLS: int = DEFAULT_PROTOCOL.TILE_COLS
N_TILES: int = TILE_ROWS * TILE_COLS  # 4 x 8 = 32

H_FOV_DEG: float = DEFAULT_PROTOCOL.FOV_HORIZONTAL_DEG  # 110.0
V_FOV_DEG: float = DEFAULT_PROTOCOL.FOV_VERTICAL_DEG    # 90.0
N_QUAD: int = DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS    # 2048

DT_SEC: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC      # 0.2 s (5 Hz)
SEG_FRAMES: int = 5
SEG_DURATION_SEC: float = 1.0

R_FULL_MBPS: tuple[float, ...] = (4.0, 8.0, 12.0, 18.0, 27.0)
R_TILE_MBPS: tuple[float, ...] = tuple(r / float(N_TILES) for r in R_FULL_MBPS)

INIT_PLAY_IDX: int = DEFAULT_PROTOCOL.INIT_WINDOW       # 30 (t_0 = 6.0 s)
INIT_SEG_IDX: int = 40                                  # t_s = 8.0 s
B_INIT_SEC: float = 2.0
B_MAX_SEC: float = 5.0
B_SLEEP_THRESH_SEC: float = 4.0
B_LOW_SEC: float = 1.5
T_TARGET_LOW_SEC: float = 0.70
T_TARGET_NORM_SEC: float = 1.00

W_BW_SEGS: int = 3
ALPHA_BW: float = 0.85
RTT_SEC: float = 0.040

MU_STALL: float = 27.0
MU_VAR: float = 1.0
MU_SPATIAL: float = 0.5

BW_CYCLE_LEN: int = 20
BW_SCHEDULES: dict[str, tuple[float, ...]] = {
    "bw_low_lte": (
        10.0, 9.5, 8.5, 7.0, 6.0, 5.0, 4.5, 5.5, 7.5, 9.0,
        11.0, 10.5, 9.5, 8.0, 6.5, 5.5, 6.0, 8.0, 9.5, 10.5,
    ),
    "bw_med_lte": (
        16.0, 17.5, 18.0, 16.5, 14.0, 11.0, 7.0, 6.5, 9.0, 12.5,
        15.5, 18.5, 19.0, 17.0, 15.0, 13.0, 11.5, 13.5, 15.0, 16.5,
    ),
    "bw_high_lte": (
        24.0, 26.0, 27.5, 25.0, 22.0, 18.0, 14.0, 15.5, 19.0, 23.0,
        26.5, 28.0, 25.5, 23.5, 20.5, 17.5, 19.5, 22.0, 24.5, 26.0,
    ),
}
BW_REGIMES: tuple[str, ...] = ("bw_low_lte", "bw_med_lte", "bw_high_lte")

BOOTSTRAP_SAMPLES: int = 4000
BOOTSTRAP_SEED: int = DEFAULT_PROTOCOL.RANDOM_SEED


def locked_sim_params_dict() -> dict[str, Any]:
    """Return canonical dictionary of all locked tile simulation parameters."""
    return {
        "tile_rows": TILE_ROWS,
        "tile_cols": TILE_COLS,
        "n_tiles": N_TILES,
        "h_fov_deg": H_FOV_DEG,
        "v_fov_deg": V_FOV_DEG,
        "n_quad": N_QUAD,
        "dt_sec": DT_SEC,
        "seg_frames": SEG_FRAMES,
        "seg_duration_sec": SEG_DURATION_SEC,
        "r_full_mbps": list(R_FULL_MBPS),
        "r_tile_mbps": list(R_TILE_MBPS),
        "init_play_idx": INIT_PLAY_IDX,
        "init_seg_idx": INIT_SEG_IDX,
        "b_init_sec": B_INIT_SEC,
        "b_max_sec": B_MAX_SEC,
        "b_sleep_thresh_sec": B_SLEEP_THRESH_SEC,
        "b_low_sec": B_LOW_SEC,
        "t_target_low_sec": T_TARGET_LOW_SEC,
        "t_target_norm_sec": T_TARGET_NORM_SEC,
        "w_bw_segs": W_BW_SEGS,
        "alpha_bw": ALPHA_BW,
        "rtt_sec": RTT_SEC,
        "mu_stall": MU_STALL,
        "mu_var": MU_VAR,
        "mu_spatial": MU_SPATIAL,
        "bw_cycle_len": BW_CYCLE_LEN,
        "bw_schedules": {k: list(v) for k, v in BW_SCHEDULES.items()},
        "bw_regimes": list(BW_REGIMES),
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }


def params_sha256() -> str:
    """Deterministic SHA-256 hex digest of the locked simulation parameter specification."""
    canonical = json.dumps(locked_sim_params_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def trace_bw_phase(dataset: str, video_id: str, user_id: str) -> int:
    """Deterministic paired start phase offset in `{0, ..., 19}` for `(dataset, video_id, user_id)`."""
    digest = hashlib.sha256(f"{dataset}:{video_id}:{user_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % BW_CYCLE_LEN


def frame_tile_overlap_weights(
    directions_xyz: np.ndarray,
    *,
    h_fov_deg: float = H_FOV_DEG,
    v_fov_deg: float = V_FOV_DEG,
    rows: int = TILE_ROWS,
    cols: int = TILE_COLS,
    n_quad: int = N_QUAD,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Compute per-frame tile overlap fractions `(pts in tile k & FoV(p)) / |FoV(p)|`.

    Returns shape `(*directions_xyz.shape[:-1], rows * cols)` in float64 with rows summing to 1.
    """
    pts = np.asarray(directions_xyz, dtype=np.float64)
    if pts.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3, got shape {pts.shape}")
    lead_shape = pts.shape[:-1]
    n_tiles = int(rows) * int(cols)
    p_flat = normalize_xyz(pts.reshape(-1, 3))
    n_items = int(p_flat.shape[0])
    if n_items == 0:
        return np.zeros((*lead_shape, n_tiles), dtype=np.float64)

    q_arr = _fibonacci_sphere_cached(int(n_quad))
    tile_mat = _tile_indicator_matrix(int(n_quad), int(rows), int(cols))
    tan_half_h = float(np.tan(np.radians(float(h_fov_deg) * 0.5)))
    tan_half_v = float(np.tan(np.radians(float(v_fov_deg) * 0.5)))

    out = np.empty((n_items, n_tiles), dtype=np.float64)
    for start in range(0, n_items, int(chunk_size)):
        end = min(n_items, start + int(chunk_size))
        m_fov = _fov_mask_flat(p_flat[start:end], q_arr, tan_half_h, tan_half_v).astype(np.float32)
        counts = (m_fov @ tile_mat).astype(np.float64)
        totals = np.sum(counts, axis=1, keepdims=True)
        out[start:end] = np.where(totals > 0.0, counts / np.maximum(totals, 1.0), 0.0)
    return out.reshape(*lead_shape, n_tiles)


def harmonic_mean_throughput(
    hist_bw: Sequence[float],
    *,
    initial_bw: float,
    w_bw: int = W_BW_SEGS,
) -> float:
    """Harmonic mean of last `min(w_bw, len(hist_bw))` measured rates, or `initial_bw` at `s=0`."""
    if not hist_bw:
        return float(initial_bw)
    recent = hist_bw[-int(w_bw) :]
    inv_sum = sum(1.0 / max(float(rate), 1e-12) for rate in recent)
    return float(len(recent)) / inv_sum


def integrate_download_time(
    size_mb: float,
    t_wall: float,
    schedule: Sequence[float],
    phase_sec: int,
    *,
    rtt_sec: float = RTT_SEC,
) -> tuple[float, float, float, float]:
    """Integrate `size_mb` across piecewise-constant 1 s intervals starting at `t_wall + rtt_sec`.

    Returns `(t_dl_sec, t_data_sec, c_meas_mbps, integrated_mb)`.
    """
    rem = float(size_mb)
    if rem < 0.0:
        raise ValueError(f"Segment size_mb must be >= 0, got {rem}")
    if rem == 0.0:
        return float(rtt_sec), 0.0, 0.0, 0.0

    cyc = len(schedule)
    t_cur = float(t_wall) + float(rtt_sec)
    t_data = 0.0
    integrated = 0.0

    while rem > 1e-12:
        k = int(math.floor(t_cur))
        bw = float(schedule[(int(phase_sec) + k) % cyc])
        if bw <= 0.0:
            raise ValueError(f"Bandwidth schedule entries must be positive, got {bw}")
        interval_end = float(k + 1)
        dt_avail = interval_end - t_cur
        if dt_avail <= 1e-15:
            t_cur = interval_end
            continue
        mb_avail = bw * dt_avail
        if rem <= mb_avail + 1e-12:
            dt_used = min(dt_avail, rem / bw)
            t_data += dt_used
            integrated += bw * dt_used
            rem = 0.0
            break
        t_data += dt_avail
        integrated += mb_avail
        rem -= mb_avail
        t_cur = interval_end

    t_dl = float(rtt_sec) + t_data
    c_meas = float(size_mb) / t_dl
    return t_dl, t_data, c_meas, integrated


def allocate_tile_qualities(
    v_hat: np.ndarray,
    buffer_sec: float,
    c_hat_mbps: float,
    *,
    uniform_all: bool = False,
) -> np.ndarray:
    """Base + viewport-priority ABR tile quality allocation returning integer rung IDs in `0..4`."""
    weights = np.asarray(v_hat, dtype=np.float64)
    if weights.shape != (N_TILES,):
        raise ValueError(f"Expected v_hat shape ({N_TILES},), got {weights.shape}")

    t_target = T_TARGET_LOW_SEC if float(buffer_sec) < B_LOW_SEC else T_TARGET_NORM_SEC
    budget_mb = max(0.0, ALPHA_BW * float(c_hat_mbps) * max(t_target - RTT_SEC, 0.1))

    q = np.zeros(N_TILES, dtype=np.int64)
    base_cost = float(N_TILES) * R_TILE_MBPS[0] * SEG_DURATION_SEC
    rem = max(0.0, budget_mb - base_cost)

    if uniform_all:
        vis_tiles = list(range(N_TILES))
        rank_weights = np.full(N_TILES, 1.0 / float(N_TILES), dtype=np.float64)
    else:
        vis_tiles = [k for k in range(N_TILES) if weights[k] > 0.0]
        rank_weights = weights

    if not vis_tiles:
        return q

    n_vis = float(len(vis_tiles))
    q_vp = 0
    for rung in range(1, len(R_FULL_MBPS)):
        upgrade_cost = n_vis * (R_TILE_MBPS[rung] - R_TILE_MBPS[0]) * SEG_DURATION_SEC
        if upgrade_cost <= rem + 1e-12:
            q_vp = rung
        else:
            break

    if q_vp > 0:
        for k in vis_tiles:
            q[k] = q_vp
        rem = max(0.0, rem - n_vis * (R_TILE_MBPS[q_vp] - R_TILE_MBPS[0]) * SEG_DURATION_SEC)

    max_rung = len(R_FULL_MBPS) - 1
    if q_vp < max_rung:
        step_cost = (R_TILE_MBPS[q_vp + 1] - R_TILE_MBPS[q_vp]) * SEG_DURATION_SEC
        sorted_tiles = sorted(vis_tiles, key=lambda k: (-float(rank_weights[k]), int(k)))
        for k in sorted_tiles:
            if rem + 1e-12 >= step_cost:
                q[k] = q_vp + 1
                rem = max(0.0, rem - step_cost)
            else:
                break

    return q


def simulate_trace(
    *,
    gt_xyz: np.ndarray,
    origin_start: int,
    origin_end_exclusive: int,
    bw_regime: str,
    phase_sec: int,
    mode: str,
    pred_xyz: np.ndarray | None = None,
    gt_tile_weights: np.ndarray | None = None,
    pred_tile_cache: dict[tuple[int, int], np.ndarray] | None = None,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
) -> dict[str, Any]:
    """Run trace-driven tiled transmission simulation for one trace under one bandwidth regime."""
    if bw_regime not in BW_SCHEDULES:
        raise ValueError(f"Unknown bw_regime {bw_regime!r}; expected one of {BW_REGIMES}")
    if mode not in ("pred", "oracle_gt", "uniform_all_tiles"):
        raise ValueError(f"Unknown simulation mode {mode!r}")

    gt_u = normalize_xyz(np.asarray(gt_xyz, dtype=np.float64))
    n_steps = int(gt_u.shape[0])
    if mode == "pred":
        if pred_xyz is None:
            raise ValueError("pred_xyz is required when mode='pred'")
        expected_origins = origin_end_exclusive - origin_start
        if pred_xyz.shape[0] != expected_origins or pred_xyz.shape[2] != 3:
            raise ValueError(
                f"Expected pred_xyz ({expected_origins}, >=24, 3), got {pred_xyz.shape}"
            )

    gt_w = (
        frame_tile_overlap_weights(
            gt_u,
            h_fov_deg=cfg.FOV_HORIZONTAL_DEG,
            v_fov_deg=cfg.FOV_VERTICAL_DEG,
            rows=cfg.TILE_ROWS,
            cols=cfg.TILE_COLS,
            n_quad=cfg.FOV_QUADRATURE_POINTS,
        )
        if gt_tile_weights is None
        else gt_tile_weights
    )
    local_cache: dict[tuple[int, int], np.ndarray] = {} if pred_tile_cache is None else pred_tile_cache

    schedule = BW_SCHEDULES[bw_regime]
    c_0 = float(schedule[int(phase_sec) % BW_CYCLE_LEN])
    r_full_arr = np.asarray(R_FULL_MBPS, dtype=np.float64)
    r_tile_arr = np.asarray(R_TILE_MBPS, dtype=np.float64)

    idx_play = int(origin_start)
    t_play = float(idx_play) * DT_SEC
    t_wall = 0.0
    buf = B_INIT_SEC
    idx_s = int(origin_start + 10)  # t_s = 8.0 s when origin_start == 30
    t_s = float(idx_s) * DT_SEC
    hist_bw: list[float] = []

    vp_br_list: list[float] = []
    vp_log_list: list[float] = []
    waste_tot_list: list[float] = []
    waste_up_list: list[float] = []
    stall_list: list[float] = []
    sp_std_list: list[float] = []
    alloc_mb_total = 0.0
    dl_mb_total = 0.0
    min_h_seen = 10_000
    max_h_seen = -1

    while idx_play < origin_end_exclusive and (idx_s + SEG_FRAMES - 1) < n_steps:
        if buf > B_SLEEP_THRESH_SEC:
            t_sleep = buf - B_SLEEP_THRESH_SEC
            t_wall += t_sleep
            t_play += t_sleep
            buf = B_SLEEP_THRESH_SEC
            idx_play = int(round(t_play / DT_SEC))
            if idx_play >= origin_end_exclusive:
                break

        d_idx = idx_s - idx_play
        if d_idx < 5 or d_idx > 20:
            raise AssertionError(
                f"Horizon offset d_idx={d_idx} outside [5, 20] "
                f"(buf={buf:.6f}, idx_s={idx_s}, idx_play={idx_play})"
            )
        origin_row = idx_play - origin_start
        h_indices = [d_idx + f - 1 for f in range(SEG_FRAMES)]
        if h_indices[0] < 4 or h_indices[-1] > 23:
            raise AssertionError(f"Horizon indices {h_indices} out of [4, 23] bounds")
        min_h_seen = min(min_h_seen, h_indices[0])
        max_h_seen = max(max_h_seen, h_indices[-1])

        v_true = np.mean(gt_w[idx_s : idx_s + SEG_FRAMES], axis=0)
        if mode == "oracle_gt":
            v_hat = v_true
            uniform_all = False
        elif mode == "uniform_all_tiles":
            v_hat = np.full(N_TILES, 1.0 / float(N_TILES), dtype=np.float64)
            uniform_all = True
        else:
            missing_h = [h for h in h_indices if (origin_row, h) not in local_cache]
            if missing_h:
                assert pred_xyz is not None
                computed = frame_tile_overlap_weights(
                    pred_xyz[origin_row, missing_h, :],
                    h_fov_deg=cfg.FOV_HORIZONTAL_DEG,
                    v_fov_deg=cfg.FOV_VERTICAL_DEG,
                    rows=cfg.TILE_ROWS,
                    cols=cfg.TILE_COLS,
                    n_quad=cfg.FOV_QUADRATURE_POINTS,
                )
                for pos, h in enumerate(missing_h):
                    local_cache[(origin_row, h)] = computed[pos]
            v_hat = np.mean([local_cache[(origin_row, h)] for h in h_indices], axis=0)
            uniform_all = False

        c_hat = harmonic_mean_throughput(hist_bw, initial_bw=c_0, w_bw=W_BW_SEGS)
        q_s = allocate_tile_qualities(v_hat, buf, c_hat, uniform_all=uniform_all)

        r_s = r_tile_arr[q_s]
        R_s = r_full_arr[q_s]
        size_mb = float(np.sum(r_s) * SEG_DURATION_SEC)
        t_dl, _, c_meas, integrated_mb = integrate_download_time(
            size_mb, t_wall, schedule, phase_sec, rtt_sec=RTT_SEC
        )
        alloc_mb_total += size_mb
        dl_mb_total += integrated_mb
        hist_bw.append(c_meas)

        stall_s = max(0.0, t_dl - buf)
        stall_list.append(stall_s)

        vp_br_s = float(np.sum(v_true * R_s))
        vp_log_s = float(np.sum(v_true * np.log(R_s / r_full_arr[0])))
        true_vis = v_true > 0.0
        waste_tot_s = float(np.sum(r_s[~true_vis]) / np.sum(r_s))
        up_s = r_s - r_tile_arr[0]
        up_sum = float(np.sum(up_s))
        waste_up_s = 0.0 if up_sum <= 0.0 else float(np.sum(up_s[~true_vis]) / (up_sum + 1e-12))
        var_s = float(np.sum(v_true * ((R_s - vp_br_s) ** 2)))
        sp_std_s = float(math.sqrt(max(0.0, var_s)))

        vp_br_list.append(vp_br_s)
        vp_log_list.append(vp_log_s)
        waste_tot_list.append(waste_tot_s)
        waste_up_list.append(waste_up_s)
        sp_std_list.append(sp_std_s)

        t_play += min(buf, t_dl)
        buf = max(0.0, buf - t_dl) + SEG_DURATION_SEC
        t_wall += t_dl
        t_s += SEG_DURATION_SEC
        idx_s += SEG_FRAMES
        idx_play = int(round(t_play / DT_SEC))

    n_seg = len(vp_br_list)
    if n_seg == 0:
        raise RuntimeError(f"Zero simulated segments (n_steps={n_steps}, origin_end={origin_end_exclusive})")

    vp_bitrate = float(np.mean(vp_br_list))
    vp_log_q = float(np.mean(vp_log_list))
    bw_waste_total = float(np.mean(waste_tot_list))
    bw_waste_upgrade = float(np.mean(waste_up_list))
    total_stall = float(np.sum(stall_list))
    stall_ratio = total_stall / (float(n_seg) * SEG_DURATION_SEC)
    stall_per_seg = total_stall / float(n_seg)
    vp_var_mbps = float(np.mean(np.abs(np.diff(vp_br_list)))) if n_seg >= 2 else 0.0
    vp_spatial_std_mbps = float(np.mean(sp_std_list))
    qoe_score = (
        vp_bitrate
        - MU_STALL * stall_per_seg
        - MU_VAR * vp_var_mbps
        - MU_SPATIAL * vp_spatial_std_mbps
    )

    return {
        "n_segments": n_seg,
        "vp_bitrate_mbps": vp_bitrate,
        "vp_log_q": vp_log_q,
        "bw_waste_total": bw_waste_total,
        "bw_waste_upgrade": bw_waste_upgrade,
        "stall_ratio": stall_ratio,
        "vp_var_mbps": vp_var_mbps,
        "vp_spatial_std_mbps": vp_spatial_std_mbps,
        "qoe_score": qoe_score,
        "allocated_mb": alloc_mb_total,
        "downloaded_mb": dl_mb_total,
        "byte_conservation_err_mb": abs(dl_mb_total - alloc_mb_total),
        "min_h_idx": min_h_seen,
        "max_h_idx": max_h_seen,
    }


def compute_video_clustered_bootstrap(
    *,
    method_vals: np.ndarray,
    method_vids: Sequence[str],
    method_uids: Sequence[str] | None,
    main_vals: np.ndarray,
    main_vids: Sequence[str],
    main_uids: Sequence[str] | None,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute paired video-clustered bootstrap 95% CI comparing `method` vs `main`."""
    m_vals = np.asarray(method_vals, dtype=np.float64)
    b_vals = np.asarray(main_vals, dtype=np.float64)
    m_v = np.asarray([str(v) for v in method_vids], dtype=str)
    b_v = np.asarray([str(v) for v in main_vids], dtype=str)

    if set(m_v.tolist()) != set(b_v.tolist()):
        raise AssertionError("Video set mismatch in video-clustered bootstrap")
    if method_uids is not None and main_uids is not None:
        m_pairs = set(zip(m_v.tolist(), [str(u) for u in method_uids]))
        b_pairs = set(zip(b_v.tolist(), [str(u) for u in main_uids]))
        if m_pairs != b_pairs:
            raise AssertionError("Trace (video_id, user_id) mismatch in video-clustered bootstrap")

    unique_videos = sorted(set(m_v.tolist()))
    vec_method = np.empty(len(unique_videos), dtype=np.float64)
    vec_main = np.empty(len(unique_videos), dtype=np.float64)

    for idx, vid in enumerate(unique_videos):
        vec_method[idx] = float(np.mean(m_vals[m_v == vid]))
        vec_main[idx] = float(np.mean(b_vals[b_v == vid]))

    d_mm_mean, d_mm_lo, d_mm_hi = paired_bootstrap_ci(
        vec_method, vec_main, n_boot=int(n_boot), seed=int(seed)
    )
    return {
        "n_videos": len(unique_videos),
        "n_traces": int(m_vals.size),
        "bootstrap": {"n_boot": int(n_boot), "seed": int(seed), "clustering": "video"},
        "video_macro_method": float(np.mean(vec_method)),
        "video_macro_main": float(np.mean(vec_main)),
        "delta_method_minus_main": float(d_mm_mean),
        "ci95_method_minus_main": [float(d_mm_lo), float(d_mm_hi)],
        "delta_main_minus_method": -float(d_mm_mean),
        "ci95_main_minus_method": [-float(d_mm_hi), -float(d_mm_lo)],
        "wins_videos_method_gt_main": int(np.sum(vec_method > vec_main)),
        "wins_videos_method_lt_main": int(np.sum(vec_method < vec_main)),
        "ties_videos": int(np.sum(vec_method == vec_main)),
    }
