"""Leak-free spherical saliency maps, covariate encodings, and RQ2 counterfactuals.

Implements:
- Leak-free GT_Sal on the locked 2048-point Fibonacci sphere (`U_train` for `test`,
  leave-one-user-out `U_train \\ {u}` for `val`, zero `U_test` trace access)
- Compact spherical covariate representations (`peak1`, `res_peak1`) aligned to coord mode
- Input-level counterfactuals (`cf_other_video` cyclic derangement, `cf_time_shuffle`
  via 1.0 s contiguous `block_video` derangement or `frame_future`)
- CPU reference predictor `sal_only_peak1`
- Equirectangular-to-Fibonacci adapter and probe helpers for optional `CB_Sal`
"""

from __future__ import annotations

import hashlib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from vpf.coords import coord_num_channels, serialize_history, validate_coord_mode
from vpf.data import (
    DAVID_U_TEST,
    DAVID_U_TRAIN,
    FAN_U_TEST,
    FAN_U_TRAIN,
    data_root,
    dataset_dir,
    load_split,
    load_trace,
)
from vpf.metrics import fibonacci_sphere
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, cartesian_to_eulerian, normalize_xyz

GT_SAL_SIGMA_RAD: float = 0.1
SAL_SOURCES: tuple[str, ...] = ("gt_sal", "cb_sal")
COV_REPRS: tuple[str, ...] = ("peak1", "res_peak1")
CF_CONDITIONS: tuple[str, ...] = ("no_content", "factual", "cf_other_video", "cf_time_shuffle")
SHUFFLE_MODES: tuple[str, ...] = ("block_video", "frame_future")
BLOCK_SIZE_STEPS: int = 5  # 1.0 s contiguous block at 5 Hz

CB_SAL_CANDIDATE_URLS: dict[str, list[dict[str, str]]] = {
    "david_mmsys18": [
        {
            "name": "track_gitlab",
            "url": "https://gitlab.com/miguelfromeror/head-motion-prediction/-/tree/master/David_MMSys_18",
            "note": "Repository contains head traces and flipped 9x16 all-user mm18_true_saliency; no extract_saliency.",
        },
        {
            "name": "zenodo_10650505",
            "url": "https://zenodo.org/records/10650505",
            "note": "Raw Video_Stimuli source for potential offline 360 saliency extraction.",
        },
    ],
    "fan_nossdav17": [
        {
            "name": "track_gitlab",
            "url": "https://gitlab.com/miguelfromeror/head-motion-prediction/-/tree/master/Fan_NOSSDAV_17",
            "note": "Repository contains head traces; extract_saliency resides in external archive.",
        },
        {
            "name": "fan_drive_archive",
            "url": "https://drive.google.com/uc?id=1s_EEUjUTa_N5u94Nuwir9gl3pwDEY_7_",
            "note": "Upstream dataset archive containing per-frame saliency and motion maps.",
        },
    ],
    "xu_pami18": [
        {
            "name": "track_gitlab",
            "url": "https://gitlab.com/miguelfromeror/head-motion-prediction/-/tree/master/Xu_PAMI_18",
            "note": "Repository contains 5 Hz unit-sphere head traces (sampled_dataset); raw stimuli reside in upstream archive.",
        },
        {
            "name": "dhp_upstream",
            "url": "https://github.com/YuhangSong/DHP",
            "note": "Upstream repository documenting PVS-HM.tar.gz panoramic MP4 stimuli for Step 5 saliency extraction.",
        },
    ],
}


def validate_sal_source(signal: str) -> str:
    if signal not in SAL_SOURCES:
        raise ValueError(f"Unknown saliency source {signal!r}; expected one of {SAL_SOURCES}")
    return signal


def validate_cov_repr(cov_repr: str) -> str:
    if cov_repr not in COV_REPRS:
        raise ValueError(f"Unknown covariate representation {cov_repr!r}; expected one of {COV_REPRS}")
    return cov_repr


def cov_dim_for(coord_mode: str, cov_repr: str) -> int:
    """Return number of covariate channels for `(coord_mode, cov_repr)`."""
    if cov_repr == "none":
        return 0
    validate_cov_repr(cov_repr)
    base_c = coord_num_channels(coord_mode) + 1  # peak coords + normalized concentration
    return base_c if cov_repr == "peak1" else base_c + 3


def cov_channel_names(coord_mode: str, cov_repr: str) -> tuple[str, ...]:
    """Return deterministic covariate channel names."""
    if cov_repr == "none":
        return ()
    validate_cov_repr(cov_repr)
    validate_coord_mode(coord_mode)
    if coord_mode == "xyz_renorm":
        base = ("s1_x", "s1_y", "s1_z", "sal_conc")
    else:
        base = ("s1_lon_unwrap", "s1_lat", "sal_conc")
    if cov_repr == "peak1":
        return base
    return (*base, "res_x", "res_y", "res_z")


def saliency_dir(dataset: str, signal: str = "gt_sal", root: Path | None = None) -> Path:
    """Canonical saliency cache directory: `<VPF_DATA_DIR>/<dataset>/saliency/<signal>`."""
    validate_sal_source(signal)
    return dataset_dir(dataset, root=root) / "saliency" / signal


def _resolve_saliency_dir(dataset: str, signal: str = "gt_sal", root: Path | None = None) -> Path:
    canonical = saliency_dir(dataset, signal=signal, root=root)
    if canonical.is_dir():
        return canonical
    legacy = dataset_dir(dataset, root=root) / signal
    if legacy.is_dir():
        return legacy
    return canonical


def compute_gaussian_saliency_kernel(
    xyz: np.ndarray,
    q: np.ndarray | None = None,
    sigma_rad: float = GT_SAL_SIGMA_RAD,
) -> np.ndarray:
    """Compute spherical Gaussian RBF map exp(-d_ortho(p_t, q_j)^2 / (2 * sigma^2)).

    Accepts `xyz` of shape `(T, 3)` or `(3,)` and returns `(T, N_q)` or `(N_q,)` float64.
    """
    if sigma_rad <= 0.0:
        raise ValueError(f"sigma_rad must be positive, got {sigma_rad}")
    q_arr = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    pts = normalize_xyz(np.asarray(xyz, dtype=np.float64))
    was_1d = pts.ndim == 1
    if was_1d:
        pts = pts[None, :]
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (T, 3) or (3,) xyz array, got {pts.shape}")

    dots = np.clip(pts @ q_arr.T, -1.0, 1.0)
    dist_rad = np.arccos(dots)
    kernel = np.exp(-0.5 * (dist_rad / float(sigma_rad)) ** 2)
    return kernel[0] if was_1d else kernel


def compute_gt_saliency_sphere(
    user_traces: Sequence[np.ndarray] | Mapping[str, np.ndarray],
    target_user_id: str | None = None,
    q: np.ndarray | None = None,
    sigma_rad: float = GT_SAL_SIGMA_RAD,
) -> np.ndarray:
    """Compute leak-free `GT_Sal` `(T, N_q)` from reference viewer traces.

    When `user_traces` is a mapping `{user_id: xyz}` and `target_user_id` is in `user_traces`,
    that user is strictly excluded (leave-one-user-out).
    """
    q_arr = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    if isinstance(user_traces, Mapping):
        excl = str(target_user_id) if target_user_id is not None else None
        selected = [np.asarray(xyz, dtype=np.float64) for uid, xyz in sorted(user_traces.items()) if str(uid) != excl]
        if not selected:
            raise ValueError(f"No reference users left after excluding target_user_id={target_user_id!r}")
    else:
        selected = [np.asarray(xyz, dtype=np.float64) for xyz in user_traces]
        if not selected:
            raise ValueError("user_traces cannot be empty")

    acc = None
    for xyz in selected:
        k = compute_gaussian_saliency_kernel(xyz, q=q_arr, sigma_rad=sigma_rad)
        acc = k if acc is None else acc + k
    assert acc is not None
    return acc / float(len(selected))


def get_u_train_users(dataset: str, root: Path | None = None) -> tuple[str, ...]:
    """Return strictly non-test reference pool `U_train` for `dataset` and verify zero test overlap."""
    ds_dir = dataset_dir(dataset, root=root)
    splits_dir = ds_dir / "splits"
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    test_csv = splits_dir / "test.csv"

    if train_csv.is_file():
        u_train = tuple(sorted({e.user_id for e in load_split(dataset, "train", root=root)}))
    elif val_csv.is_file():
        u_train = tuple(sorted({e.user_id for e in load_split(dataset, "val", root=root)}))
    elif dataset == "david_mmsys18":
        u_train = tuple(sorted(DAVID_U_TRAIN))
    elif dataset == "fan_nossdav17":
        u_train = tuple(sorted(FAN_U_TRAIN))
    else:
        raise FileNotFoundError(f"No train/val split CSV found under {splits_dir} for {dataset}")

    if not u_train:
        raise ValueError(f"Empty U_train pool for dataset={dataset!r}")

    test_users: set[str] = set()
    if test_csv.is_file():
        test_users = {e.user_id for e in load_split(dataset, "test", root=root)}
    elif dataset == "david_mmsys18":
        test_users = set(DAVID_U_TEST)
    elif dataset == "fan_nossdav17":
        test_users = set(FAN_U_TEST)

    overlap = sorted(set(u_train) & test_users)
    if overlap:
        raise AssertionError(f"U_train overlaps U_test for {dataset}: {overlap}")
    return u_train


def _eval_videos_for_dataset(dataset: str, root: Path | None, quick: bool = False) -> list[str]:
    splits_dir = dataset_dir(dataset, root=root) / "splits"
    vids: set[str] = set()
    split_order = ("val", "test") if quick else ("val", "test", "train")
    for sp in split_order:
        if (splits_dir / f"{sp}.csv").is_file():
            entries = load_split(dataset, sp, root=root)
            sp_vids = sorted({e.video_id for e in entries})
            if quick:
                sp_vids = sp_vids[:2]
            vids.update(sp_vids)
    return sorted(vids)


def build_and_cache_gt_sal(
    dataset: str,
    root: Path | None = None,
    videos: Sequence[str] | None = None,
    quick: bool = False,
    force: bool = False,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
) -> dict[str, Any]:
    """Compute and cache leak-free `GT_Sal` sums using strictly `U_train` traces."""
    u_train = get_u_train_users(dataset, root=root)
    u_train_arr = np.asarray(u_train, dtype=str)
    q_arr = fibonacci_sphere(cfg.FOV_QUADRATURE_POINTS)

    target_videos = sorted(set(videos)) if videos is not None else _eval_videos_for_dataset(dataset, root, quick=quick)
    if not target_videos:
        raise RuntimeError(f"No videos found to build GT_Sal for dataset={dataset!r}")

    out_dir = saliency_dir(dataset, signal="gt_sal", root=root)
    out_dir.mkdir(parents=True, exist_ok=True)

    built = 0
    skipped = 0
    video_meta: dict[str, dict[str, Any]] = {}
    for vid in target_videos:
        out_path = out_dir / f"{vid}__u_train_sum.npz"
        if out_path.is_file() and not force:
            skipped += 1
            with np.load(out_path) as d:
                video_meta[vid] = {
                    "n_steps": int(d["sum_map"].shape[0]),
                    "n_u_train": int(len(d["u_train_ids"])),
                    "cached": True,
                }
            continue

        sum_map: np.ndarray | None = None
        for uid in u_train:
            _, xyz = load_trace(dataset, vid, uid, root=root, cfg=cfg, validate=True)
            k = compute_gaussian_saliency_kernel(xyz, q=q_arr, sigma_rad=GT_SAL_SIGMA_RAD)
            if sum_map is None:
                sum_map = k
            else:
                if k.shape != sum_map.shape:
                    raise ValueError(
                        f"Trace length mismatch in build_and_cache_gt_sal for {dataset}/{vid}: "
                        f"got kernel shape {k.shape}, expected {sum_map.shape} "
                        f"(align per-video lengths via prepare_datasets.py)"
                    )
                sum_map = sum_map + k
        assert sum_map is not None

        tmp_path = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp_path,
            sum_map=sum_map.astype(np.float32),
            u_train_ids=u_train_arr,
            sigma_rad=np.asarray(GT_SAL_SIGMA_RAD, dtype=np.float64),
            n_quad=np.asarray(cfg.FOV_QUADRATURE_POINTS, dtype=np.int64),
        )
        tmp_path.replace(out_path)
        built += 1
        video_meta[vid] = {
            "n_steps": int(sum_map.shape[0]),
            "n_u_train": len(u_train),
            "cached": False,
        }

    return {
        "dataset": dataset,
        "signal": "gt_sal",
        "status": "active",
        "saliency_dir": str(out_dir),
        "u_train_count": len(u_train),
        "u_train_ids": list(u_train),
        "sigma_rad": GT_SAL_SIGMA_RAD,
        "n_quad": int(cfg.FOV_QUADRATURE_POINTS),
        "n_videos": len(target_videos),
        "n_built": built,
        "n_skipped": skipped,
        "videos": video_meta,
    }


def load_saliency_map(
    dataset: str,
    video_id: str,
    user_id: str | None = None,
    signal: str = "gt_sal",
    root: Path | None = None,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
    q: np.ndarray | None = None,
) -> np.ndarray:
    """Load `(T, N_q)` spherical saliency map for `(dataset, video_id, user_id)`.

    Enforces leave-one-user-out exclusion whenever `user_id` is part of `U_train`.
    """
    validate_sal_source(signal)
    sal_dir = _resolve_saliency_dir(dataset, signal=signal, root=root)
    q_arr = fibonacci_sphere(cfg.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)

    if signal == "cb_sal":
        cb_path = sal_dir / f"{video_id}.npz"
        if not cb_path.is_file():
            raise FileNotFoundError(
                f"CB_Sal cache missing: {cb_path}. "
                f"Run `python scripts/prepare_saliency.py --dataset {dataset} --signal cb_sal --stimuli <path>` first."
            )
        with np.load(cb_path) as d:
            if "sal_map" not in d:
                raise KeyError(f"CB_Sal cache {cb_path} missing required key 'sal_map'")
            sal = np.maximum(np.asarray(d["sal_map"], dtype=np.float64), 0.0)
            if sal.ndim != 2 or sal.shape[1] != q_arr.shape[0]:
                raise ValueError(
                    f"CB_Sal cache {cb_path} has shape {sal.shape}, expected (T, {q_arr.shape[0]})"
                )
            return sal

    if user_id is not None:
        explicit_path = sal_dir / f"{video_id}__{user_id}.npz"
        if explicit_path.is_file():
            with np.load(explicit_path) as d:
                return np.maximum(np.asarray(d["sal_map"], dtype=np.float64), 0.0)

    sum_path = sal_dir / f"{video_id}__u_train_sum.npz"
    if not sum_path.is_file():
        raise FileNotFoundError(
            f"GT_Sal cache missing: {sum_path}. Run `python scripts/prepare_saliency.py --dataset {dataset}` first."
        )

    with np.load(sum_path) as d:
        sum_map = np.asarray(d["sum_map"], dtype=np.float64)
        u_train_ids = [str(u) for u in d["u_train_ids"].tolist()]
        sigma_rad = float(d["sigma_rad"]) if "sigma_rad" in d else GT_SAL_SIGMA_RAD

    if user_id is not None and str(user_id) in set(u_train_ids):
        if len(u_train_ids) <= 1:
            raise ValueError(f"Need >= 2 U_train users for LOO GT_Sal on {dataset}/{video_id}")
        _, u_xyz = load_trace(dataset, video_id, str(user_id), root=root, cfg=cfg, validate=True)
        u_kernel = compute_gaussian_saliency_kernel(u_xyz, q=q_arr, sigma_rad=sigma_rad)
        return np.maximum((sum_map - u_kernel) / float(len(u_train_ids) - 1), 0.0)

    return np.maximum(sum_map / float(len(u_train_ids)), 0.0)


def extract_spherical_saliency_features(
    sal_map: np.ndarray,
    q: np.ndarray | None = None,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Extract framewise `(peak1_xyz, concentration, resultant_xyz)` from `(..., N_q)` maps."""
    q_arr = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    sal = np.maximum(np.asarray(sal_map, dtype=np.float64), 0.0)
    if sal.shape[-1] != q_arr.shape[0]:
        raise ValueError(f"Expected saliency last dim {q_arr.shape[0]}, got {sal.shape[-1]}")

    n_q = float(q_arr.shape[0])
    peak_idx = np.argmax(sal, axis=-1)
    peak1_xyz = normalize_xyz(q_arr[peak_idx])

    denom = np.sum(sal, axis=-1, keepdims=True)
    uniform = np.full_like(sal, 1.0 / n_q)
    p_tilde = np.where(denom > eps, sal / np.maximum(denom, eps), uniform)

    entropy = -np.sum(p_tilde * np.log(p_tilde + eps), axis=-1)
    conc = np.clip(1.0 - (entropy / np.log(n_q)), 0.0, 1.0)
    conc = np.where(denom[..., 0] > eps, conc, 0.0)

    resultant_xyz = p_tilde @ q_arr
    return {
        "peak1_xyz": peak1_xyz,
        "concentration": conc,
        "resultant_xyz": resultant_xyz,
    }


def _assemble_covariates_from_features(
    peak1_xyz: np.ndarray,
    concentration: np.ndarray,
    resultant_xyz: np.ndarray,
    coord_mode: str,
    cov_repr: str,
) -> np.ndarray:
    """Encode pre-extracted spherical features `(..., T, ...)` into `(..., T, cov_dim)`."""
    validate_coord_mode(coord_mode)
    validate_cov_repr(cov_repr)
    peak_ch = serialize_history(peak1_xyz, coord_mode)  # (..., T, 3 or 2)
    parts = [peak_ch, concentration[..., None]]
    if cov_repr == "res_peak1":
        parts.append(resultant_xyz)
    return np.concatenate(parts, axis=-1)


def extract_covariates(
    sal_map: np.ndarray,
    coord_mode: str,
    cov_repr: str = "peak1",
    q: np.ndarray | None = None,
) -> np.ndarray:
    """Extract target-aligned `(..., T, cov_dim)` numerical covariates from `(..., T, N_q)` maps."""
    feats = extract_spherical_saliency_features(sal_map, q=q)
    return _assemble_covariates_from_features(
        feats["peak1_xyz"],
        feats["concentration"],
        feats["resultant_xyz"],
        coord_mode=coord_mode,
        cov_repr=cov_repr,
    )


def build_cf_other_video_map(video_ids: Sequence[str]) -> dict[str, str]:
    """Deterministic cyclic derangement `v_k -> v_{(k+1) mod K}` over sorted video IDs."""
    uniq = sorted({str(v) for v in video_ids})
    if len(uniq) < 2:
        raise ValueError(f"Need at least 2 distinct videos for cf_other_video derangement, got {uniq}")
    return {uniq[k]: uniq[(k + 1) % len(uniq)] for k in range(len(uniq))}


def build_cf_other_video(
    past_sal: np.ndarray,
    other_future_sal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pair factual past saliency with mismatched video's future saliency."""
    return np.asarray(past_sal, dtype=np.float64), np.asarray(other_future_sal, dtype=np.float64)


def cf_origin_seed(
    cf_seed: int,
    dataset: str,
    video_id: str,
    user_id: str,
    origin_idx: int,
) -> int:
    """Process-independent deterministic 64-bit seed for an origin counterfactual."""
    key = f"{int(cf_seed)}|{dataset}|{video_id}|{user_id}|{int(origin_idx)}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "little")


def _derangement_perm(n: int, rng: np.random.Generator, avoid_adjacent: bool) -> np.ndarray:
    if n < 2:
        raise ValueError(f"Cannot build derangement of size {n}")
    if n == 2:
        return np.array([1, 0], dtype=np.int64)

    idx = np.arange(n, dtype=np.int64)
    min_gap = 2 if (avoid_adjacent and n >= 5) else 1

    for _ in range(128):
        perm = rng.permutation(n)
        if np.all(np.abs(perm - idx) >= min_gap):
            return perm

    # Guaranteed fallback: cyclic shift by valid offset + valid transpositions.
    shift = int(rng.integers(min_gap, n - min_gap + 1))
    perm = (idx + shift) % n
    for _ in range(2 * n):
        a = int(rng.integers(0, n))
        b = int(rng.integers(0, n))
        if a == b:
            continue
        if abs(int(perm[a]) - b) >= min_gap and abs(int(perm[b]) - a) >= min_gap:
            perm[a], perm[b] = perm[b], perm[a]
    return perm


def build_cf_time_shuffle(
    sal_seq: np.ndarray,
    origin_idx: int,
    m_history: int,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    mode: str = "block_video",
    block_size: int = BLOCK_SIZE_STEPS,
    cf_seed: int = DEFAULT_PROTOCOL.RANDOM_SEED,
    dataset: str = "",
    video_id: str = "",
    user_id: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Construct `(past_sal, future_sal)` with factual past and temporally shuffled future from same video."""
    if mode not in SHUFFLE_MODES:
        raise ValueError(f"Unknown shuffle mode {mode!r}; expected one of {SHUFFLE_MODES}")
    seq = np.asarray(sal_seq, dtype=np.float64)
    if origin_idx < m_history or origin_idx + 1 + horizon > seq.shape[0]:
        raise ValueError(f"Invalid origin_idx={origin_idx} for seq len={seq.shape[0]}, m={m_history}, H={horizon}")

    past = seq[origin_idx - m_history : origin_idx + 1]
    seed = cf_origin_seed(cf_seed, dataset, video_id, user_id, origin_idx)
    rng = np.random.default_rng(seed)

    if mode == "block_video":
        n_blocks = seq.shape[0] // block_size
        if n_blocks < 2:
            raise ValueError(f"Sequence length {seq.shape[0]} too short for block_size={block_size}")
        usable = n_blocks * block_size
        perm = _derangement_perm(n_blocks, rng, avoid_adjacent=True)
        blocks = seq[:usable].reshape(n_blocks, block_size, *seq.shape[1:])
        deranged = blocks[perm].reshape(usable, *seq.shape[1:])
        fut_indices = (origin_idx + 1 + np.arange(horizon)) % usable
        future = deranged[fut_indices]
    else:
        fut_raw = seq[origin_idx + 1 : origin_idx + 1 + horizon]
        perm = _derangement_perm(horizon, rng, avoid_adjacent=False)
        future = fut_raw[perm]

    return past, future


def slice_future_wrap(arr: np.ndarray, origin_i: int, horizon: int) -> np.ndarray:
    """Return `arr[origin_i + 1 : origin_i + 1 + horizon]`, wrapping modulo `arr.shape[0]` only when shorter.

    Used strictly by variable-length `cf_other_video` counterfactuals so fixed-length
    datasets and long-enough donor sequences remain bit-for-bit identical.
    """
    a = np.asarray(arr)
    t_len = int(a.shape[0])
    if t_len <= 0:
        raise ValueError(f"Cannot slice empty sequence with shape {a.shape}")
    start = int(origin_i) + 1
    end = start + int(horizon)
    if 0 <= start and end <= t_len:
        return a[start:end]
    idx = (start + np.arange(int(horizon), dtype=np.int64)) % t_len
    return a[idx]


def build_condition_covariate_arrays(
    *,
    dataset: str,
    video_ids: Sequence[str],
    user_ids: Sequence[str],
    origin_indices: np.ndarray,
    m_history: int,
    horizon: int,
    coord_mode: str,
    cov_repr: str,
    condition: str,
    features_by_pair: Mapping[tuple[str, str], dict[str, np.ndarray]],
    other_video_map: Mapping[str, str] | None = None,
    shuffle_mode: str = "block_video",
    cf_seed: int = DEFAULT_PROTOCOL.RANDOM_SEED,
    shared_user_key: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble aligned `(past_cov, future_cov)` arrays `(N, M+1, K)` and `(N, H, K)` for a condition."""
    if condition not in ("factual", "cf_other_video", "cf_time_shuffle"):
        raise ValueError(f"Condition {condition!r} does not produce covariate arrays")

    n_origins = len(origin_indices)
    cov_dim = cov_dim_for(coord_mode, cov_repr)
    past_out = np.empty((n_origins, m_history + 1, cov_dim), dtype=np.float64)
    fut_out = np.empty((n_origins, horizon, cov_dim), dtype=np.float64)

    for idx in range(n_origins):
        vid = str(video_ids[idx])
        uid = str(user_ids[idx])
        origin_i = int(origin_indices[idx])
        key_u = "*" if shared_user_key and (vid, "*") in features_by_pair else uid
        feat_v = features_by_pair[(vid, key_u)]

        p_peak = feat_v["peak1_xyz"][origin_i - m_history : origin_i + 1]
        p_conc = feat_v["concentration"][origin_i - m_history : origin_i + 1]
        p_res = feat_v["resultant_xyz"][origin_i - m_history : origin_i + 1]

        if condition == "factual":
            if origin_i < m_history or origin_i + 1 + horizon > feat_v["peak1_xyz"].shape[0]:
                raise ValueError(
                    f"Factual origin_i={origin_i} out of bounds for sequence len={feat_v['peak1_xyz'].shape[0]}, "
                    f"m_history={m_history}, horizon={horizon}"
                )
            f_peak = feat_v["peak1_xyz"][origin_i + 1 : origin_i + 1 + horizon]
            f_conc = feat_v["concentration"][origin_i + 1 : origin_i + 1 + horizon]
            f_res = feat_v["resultant_xyz"][origin_i + 1 : origin_i + 1 + horizon]
        elif condition == "cf_other_video":
            if other_video_map is None or vid not in other_video_map:
                raise KeyError(f"Missing cf_other_video mapping for video_id={vid!r}")
            other_vid = other_video_map[vid]
            other_key_u = "*" if shared_user_key and (other_vid, "*") in features_by_pair else uid
            feat_o = features_by_pair[(other_vid, other_key_u)]
            f_peak = slice_future_wrap(feat_o["peak1_xyz"], origin_i, horizon)
            f_conc = slice_future_wrap(feat_o["concentration"], origin_i, horizon)
            f_res = slice_future_wrap(feat_o["resultant_xyz"], origin_i, horizon)
        else:
            stacked_v = np.concatenate(
                [feat_v["peak1_xyz"], feat_v["concentration"][:, None], feat_v["resultant_xyz"]],
                axis=-1,
            )
            _, f_stacked = build_cf_time_shuffle(
                stacked_v,
                origin_idx=origin_i,
                m_history=m_history,
                horizon=horizon,
                mode=shuffle_mode,
                block_size=BLOCK_SIZE_STEPS,
                cf_seed=cf_seed,
                dataset=dataset,
                video_id=vid,
                user_id=uid,
            )
            f_peak = normalize_xyz(f_stacked[:, :3])
            f_conc = f_stacked[:, 3]
            f_res = f_stacked[:, 4:7]

        # Encode [past ; future] together so `yaw_pitch_unwrap` unwraps continuously across origin `i`
        # while keeping the past slice [0 : m_history + 1] strictly invariant to future counterfactuals.
        full_peak = np.concatenate([p_peak, f_peak], axis=0)
        full_conc = np.concatenate([p_conc, f_conc], axis=0)
        full_res = np.concatenate([p_res, f_res], axis=0)
        full_cov = _assemble_covariates_from_features(
            full_peak, full_conc, full_res, coord_mode=coord_mode, cov_repr=cov_repr
        )
        past_out[idx] = full_cov[: m_history + 1]
        fut_out[idx] = full_cov[m_history + 1 :]

    return past_out, fut_out


def predict_sal_only_peak1(
    future_sal_maps: np.ndarray,
    q: np.ndarray | None = None,
) -> np.ndarray:
    """CPU reference predictor: forecast top-1 saliency peak direction directly on S^2."""
    q_arr = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    sal = np.asarray(future_sal_maps, dtype=np.float64)
    if sal.shape[-1] != q_arr.shape[0]:
        raise ValueError(f"Expected saliency last dim {q_arr.shape[0]}, got {sal.shape[-1]}")
    idx = np.argmax(sal, axis=-1)
    return normalize_xyz(q_arr[idx])


def equirect_to_fibonacci_saliency(
    sal_2d: np.ndarray,
    q: np.ndarray | None = None,
) -> np.ndarray:
    """Resample `(..., H_img, W_img)` equirectangular saliency maps onto the Fibonacci sphere lattice."""
    arr = np.asarray(sal_2d, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D equirectangular map, got {arr.shape}")
    was_2d = arr.ndim == 2
    if was_2d:
        arr = arr[None, :, :]
    lead_shape = arr.shape[:-2]
    h_img, w_img = arr.shape[-2], arr.shape[-1]
    flat = arr.reshape(-1, h_img, w_img)

    q_arr = fibonacci_sphere(DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS) if q is None else normalize_xyz(q)
    theta, phi = cartesian_to_eulerian(q_arr)  # theta in [0, 2pi), phi in [0, pi]
    u = (theta / (2.0 * np.pi)) * w_img - 0.5
    v = (phi / np.pi) * h_img - 0.5

    x0 = np.floor(u).astype(np.int64) % w_img
    x1 = (x0 + 1) % w_img
    wx = u - np.floor(u)

    y0 = np.clip(np.floor(v).astype(np.int64), 0, h_img - 1)
    y1 = np.clip(y0 + 1, 0, h_img - 1)
    wy = np.clip(v - np.floor(v), 0.0, 1.0)

    v00 = flat[:, y0, x0]
    v01 = flat[:, y0, x1]
    v10 = flat[:, y1, x0]
    v11 = flat[:, y1, x1]

    sampled = (
        (1.0 - wy)[None, :] * ((1.0 - wx)[None, :] * v00 + wx[None, :] * v01)
        + wy[None, :] * ((1.0 - wx)[None, :] * v10 + wx[None, :] * v11)
    )
    sampled = np.maximum(sampled, 0.0)
    if was_2d:
        return sampled[0]
    return sampled.reshape(*lead_shape, q_arr.shape[0])


def probe_cb_sal_sources(dataset: str, timeout_sec: float = 10.0) -> dict[str, Any]:
    """Non-interactive HTTP availability probe for optional `CB_Sal` candidate sources."""
    candidates = CB_SAL_CANDIDATE_URLS.get(dataset, [])
    checks: list[dict[str, Any]] = []
    for item in candidates:
        url = item["url"]
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "vpf-saliency-probe/1.0"})
        status: int | str
        detail = ""
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status = int(resp.status)
                detail = str(resp.reason)
        except urllib.error.HTTPError as err:
            status = int(err.code)
            detail = str(err.reason)
        except Exception as err:  # noqa: BLE001
            status = "error"
            detail = f"{type(err).__name__}: {err}"
        checks.append({"name": item["name"], "url": url, "status": status, "detail": detail, "note": item["note"]})
    return {
        "dataset": dataset,
        "signal": "cb_sal",
        "status": "deferred_to_S2",
        "checks": checks,
    }


from vpf.cb_sal import (  # noqa: E402, F401
    CB_SAL_CITATIONS,
    CB_SAL_DEFAULT_METHOD,
    CB_SAL_METHODS,
    build_and_cache_cb_sal,
    compute_cb_saliency_2d,
    compute_cb_saliency_sphere,
    save_cb_saliency_map,
)
