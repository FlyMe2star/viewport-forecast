"""Content-based 360-degree spherical saliency extraction (`CB_Sal`) from equirectangular video frames.

Computes frame-level saliency strictly from video pixels (zero viewer-trace access)
using public classical algorithms and projects onto the locked 2048-point Fibonacci sphere
via `vpf.saliency.equirect_to_fibonacci_saliency`.

Supported methods:
- `pqft` (default): Spatio-Temporal Phase Spectrum of Quaternion Fourier Transform
  (Guo, Ma, and Zhang, IEEE CVPR 2008, pp. 1-8). Combines opponent color channels
  (RG, BY), intensity (I), and inter-frame motion (M) with 360-degree equirectangular
  vertical-reflection FFT padding, circular-horizontal Gaussian smoothing, and
  spherical area Jacobian weighting `sin(phi)`.
- `spectral_residual`: Spectral Residual Saliency
  (Hou and Zhang, IEEE CVPR 2007, pp. 1-8) with the same 360-degree equirectangular
  boundary handling and `sin(phi)` Jacobian correction.
"""

from __future__ import annotations

import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from vpf.data import (
    XU_PAMI_MP4_ALIASES,
    dataset_dir,
    discover_sampled_traces,
    load_split,
    load_trace,
)
from vpf.metrics import fibonacci_sphere
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig

CB_SAL_DEFAULT_METHOD: str = "pqft"
CB_SAL_METHODS: tuple[str, ...] = ("pqft", "spectral_residual")
CB_SAL_WORK_HEIGHT: int = 64
CB_SAL_WORK_WIDTH: int = 128
CB_SAL_GAUSS_SIGMA: float = 2.5

CB_SAL_CITATIONS: dict[str, str] = {
    "pqft": (
        "C. Guo, Q. Ma, and L. Zhang, 'Spatio-temporal Saliency Detection Using Phase "
        "Spectrum of Quaternion Fourier Transform,' Proc. IEEE CVPR, 2008, pp. 1-8 "
        "(360-deg equirectangular vertical-reflection FFT + circular Gaussian + sin(phi) Jacobian)."
    ),
    "spectral_residual": (
        "X. Hou and L. Zhang, 'Saliency Detection: A Spectral Residual Approach,' "
        "Proc. IEEE CVPR, 2007, pp. 1-8 "
        "(360-deg equirectangular vertical-reflection FFT + circular Gaussian + sin(phi) Jacobian)."
    ),
}

DAVID_ZENODO_STIMULI_URL: str = "https://zenodo.org/api/records/10650505/files/Video_Stimuli.zip/content"
VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mkv", ".avi", ".mov", ".webm")


def validate_cb_sal_method(method: str) -> str:
    if method not in CB_SAL_METHODS:
        raise ValueError(f"Unknown CB_Sal method {method!r}; expected one of {CB_SAL_METHODS}")
    return method


def compute_cb_saliency_2d(
    frames_rgb: np.ndarray,
    *,
    method: str = CB_SAL_DEFAULT_METHOD,
    sigma: float = CB_SAL_GAUSS_SIGMA,
    spherical_jacobian: bool = True,
) -> np.ndarray:
    """Compute `(T, H, W)` equirectangular content-based saliency maps from `(T, H, W, 3)` RGB frames.

    Uses vertical reflection padding before 2D FFT so horizontal 360-degree longitude wrap
    is exact while avoiding an artificial north-to-south pole jump, followed by circular-horizontal
    Gaussian smoothing and optional `sin(phi)` spherical area weighting.
    """
    validate_cb_sal_method(method)
    arr = np.asarray(frames_rgb)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"Expected frames_rgb with shape (T, H, W, 3), got {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] == 0:
        raise ValueError(f"Empty frame dimensions in frames_rgb: {arr.shape}")

    f = arr.astype(np.float64)
    if np.issubdtype(arr.dtype, np.integer) or float(np.nanmax(f)) > 1.5:
        f = f / 255.0
    f = np.clip(np.nan_to_num(f, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

    t_len, h_img, w_img, _ = f.shape
    out = np.empty((t_len, h_img, w_img), dtype=np.float64)

    if spherical_jacobian:
        phi = (np.arange(h_img, dtype=np.float64) + 0.5) / float(h_img) * np.pi
        w_lat = np.sin(phi)[:, None]
    else:
        w_lat = np.ones((h_img, 1), dtype=np.float64)

    eps = 1e-8
    if method == "spectral_residual":
        gray = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
        for t in range(t_len):
            g_pad = np.concatenate([gray[t], gray[t][::-1]], axis=0)
            fft = np.fft.fft2(g_pad)
            log_amp = np.log(np.abs(fft) + eps)
            phase = np.angle(fft)
            avg_log_amp = uniform_filter(log_amp, size=3, mode="nearest")
            residual = log_amp - avg_log_amp
            sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
            sal = sal[:h_img]
            if sigma > 0.0:
                sal = gaussian_filter(sal, sigma=float(sigma), mode=("nearest", "wrap"))
            out[t] = np.maximum(sal * w_lat, 0.0)
        return out

    # PQFT (Guo, Ma & Zhang, CVPR 2008): Itti-Koch opponent color + intensity + motion.
    r = f[..., 0]
    g = f[..., 1]
    b = f[..., 2]
    intensity = (r + g + b) / 3.0
    r_op = np.maximum(r - 0.5 * (g + b), 0.0)
    g_op = np.maximum(g - 0.5 * (r + b), 0.0)
    b_op = np.maximum(b - 0.5 * (r + g), 0.0)
    y_op = np.maximum(0.5 * (r + g) - 0.5 * np.abs(r - g) - b, 0.0)
    rg = r_op - g_op
    by = b_op - y_op

    motion = np.zeros_like(intensity)
    if t_len > 1:
        motion[1:] = np.abs(intensity[1:] - intensity[:-1])

    for t in range(t_len):
        # Cayley-Dickson form of quaternion q = (M + i*RG) + j*(BY + i*I).
        c1 = motion[t] + 1j * rg[t]
        c2 = by[t] + 1j * intensity[t]
        c1_pad = np.concatenate([c1, c1[::-1]], axis=0)
        c2_pad = np.concatenate([c2, c2[::-1]], axis=0)
        f1 = np.fft.fft2(c1_pad)
        f2 = np.fft.fft2(c2_pad)
        mag = np.sqrt(np.abs(f1) ** 2 + np.abs(f2) ** 2) + eps
        r1 = np.fft.ifft2(f1 / mag)
        r2 = np.fft.ifft2(f2 / mag)
        sal = (np.abs(r1) ** 2 + np.abs(r2) ** 2)[:h_img]
        if sigma > 0.0:
            sal = gaussian_filter(sal, sigma=float(sigma), mode=("nearest", "wrap"))
        out[t] = np.maximum(sal * w_lat, 0.0)

    return out


def compute_cb_saliency_sphere(
    frames_rgb: np.ndarray,
    *,
    method: str = CB_SAL_DEFAULT_METHOD,
    q: np.ndarray | None = None,
    sigma: float = CB_SAL_GAUSS_SIGMA,
    spherical_jacobian: bool = True,
) -> np.ndarray:
    """Compute `(T, N_q)` spherical content-based saliency maps from `(T, H, W, 3)` RGB frames."""
    from vpf.saliency import equirect_to_fibonacci_saliency

    sal_2d = compute_cb_saliency_2d(
        frames_rgb,
        method=method,
        sigma=sigma,
        spherical_jacobian=spherical_jacobian,
    )
    return equirect_to_fibonacci_saliency(sal_2d, q=q)


def decode_video_frames_5hz(
    video_path: Path,
    n_steps: int,
    *,
    fps: float = 5.0,
    width: int = CB_SAL_WORK_WIDTH,
    height: int = CB_SAL_WORK_HEIGHT,
) -> np.ndarray:
    """Decode equirectangular RGB frames at `fps` (default 5 Hz) and align length to `n_steps`."""
    if n_steps <= 0:
        raise ValueError(f"n_steps must be positive, got {n_steps}")
    if not video_path.is_file():
        raise FileNotFoundError(f"Stimulus video file not found: {video_path}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary not found in PATH; install ffmpeg to extract CB_Sal from videos.")

    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps:g},scale={int(width)}:{int(height)}:flags=area",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err_txt = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed (rc={proc.returncode}) decoding {video_path}: {err_txt}")

    frame_bytes = int(height) * int(width) * 3
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames == 0 or n_frames < max(1, n_steps // 2):
        raise RuntimeError(
            f"Decoded too few frames from {video_path}: got {n_frames} frames at {fps} Hz, expected ~{n_steps}"
        )

    frames = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape(
        n_frames, int(height), int(width), 3
    )
    if n_frames < n_steps:
        pad = np.repeat(frames[-1:], n_steps - n_frames, axis=0)
        frames = np.concatenate([frames, pad], axis=0)
    return np.ascontiguousarray(frames[:n_steps])


def resolve_video_filename(dataset: str, video_id: str, available_names: Sequence[str]) -> str | None:
    """Resolve `video_id` against candidate file paths or archive member names."""
    vid_names = [
        name
        for name in available_names
        if Path(name).suffix.lower() in VIDEO_EXTENSIONS and not Path(name).name.startswith(".")
    ]
    if not vid_names:
        return None

    by_basename = {Path(name).name: name for name in vid_names}
    if dataset == "xu_pami18" and video_id in XU_PAMI_MP4_ALIASES:
        alias = XU_PAMI_MP4_ALIASES[video_id]
        if alias in by_basename:
            return by_basename[alias]

    # 1. Exact stem match (case-sensitive, then case-insensitive).
    for name in vid_names:
        if Path(name).stem == video_id:
            return name
    vid_low = video_id.lower()
    for name in vid_names:
        if Path(name).stem.lower() == vid_low:
            return name

    # 2. Prefix match (e.g., `1_PortoRiverside_3840x1920_...mp4`).
    prefixes = (f"{vid_low}_", f"{vid_low}-", f"{vid_low}.")
    matches = [name for name in vid_names if Path(name).stem.lower().startswith(prefixes)]
    if matches:
        return sorted(matches, key=len)[0]

    return None


def save_cb_saliency_map(
    out_path: Path,
    sal_map: np.ndarray,
    *,
    method: str = CB_SAL_DEFAULT_METHOD,
    fps: float = 5.0,
    work_height: int = CB_SAL_WORK_HEIGHT,
    work_width: int = CB_SAL_WORK_WIDTH,
    source_video: str = "",
) -> None:
    """Atomically persist `(T, N_q)` CB_Sal array to `<video_id>.npz` with key `sal_map`."""
    arr = np.asarray(sal_map, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected 2D non-empty sal_map (T, N_q), got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"sal_map contains non-finite values for {out_path}")
    arr = np.maximum(arr, 0.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_path,
        sal_map=arr,
        method=np.asarray(str(method)),
        n_quad=np.asarray(int(arr.shape[1]), dtype=np.int64),
        fps=np.asarray(float(fps), dtype=np.float64),
        work_height=np.asarray(int(work_height), dtype=np.int64),
        work_width=np.asarray(int(work_width), dtype=np.int64),
        source_video=np.asarray(str(source_video)),
    )
    tmp_path.replace(out_path)


def _target_videos_and_lengths(
    dataset: str,
    root: Path | None,
    videos: Sequence[str] | None,
    quick: bool,
    cfg: ProtocolConfig,
) -> dict[str, int]:
    """Return sorted `{video_id: T}` aligned to each video's 5 Hz sampled traces."""
    ds_dir = dataset_dir(dataset, root=root)
    splits_dir = ds_dir / "splits"
    split_lens: dict[str, int] = {}
    split_order = ("val", "test") if quick else ("val", "test", "train")
    for sp in split_order:
        if (splits_dir / f"{sp}.csv").is_file():
            entries = load_split(dataset, sp, root=root)
            sp_vids = sorted({e.video_id for e in entries})
            if quick:
                sp_vids = sp_vids[:2]
            keep = set(sp_vids)
            for e in entries:
                if e.video_id in keep:
                    split_lens.setdefault(e.video_id, int(e.n_steps))

    if videos is not None:
        target_vids = sorted({str(v) for v in videos})
    elif split_lens:
        target_vids = sorted(split_lens)
    else:
        tree = discover_sampled_traces(dataset, root=root)
        target_vids = sorted(tree)[:4] if quick else sorted(tree)

    if not target_vids:
        raise RuntimeError(f"No videos found to build CB_Sal for dataset={dataset!r}")

    tree: dict[str, list[str]] | None = None
    out: dict[str, int] = {}
    for vid in target_vids:
        if vid in split_lens:
            out[vid] = split_lens[vid]
            continue
        if tree is None:
            tree = discover_sampled_traces(dataset, root=root)
        if vid not in tree or not tree[vid]:
            raise FileNotFoundError(f"No sampled traces found for {dataset}/{vid} to align CB_Sal length T")
        t_arr, _ = load_trace(dataset, vid, tree[vid][0], root=root, cfg=cfg, validate=True)
        out[vid] = int(len(t_arr))
    return out


def _is_tar_archive(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".tar.gz") or name.endswith(".tgz") or name.endswith(".tar")


def build_and_cache_cb_sal(
    dataset: str,
    stimuli_path: Path,
    *,
    root: Path | None = None,
    videos: Sequence[str] | None = None,
    method: str = CB_SAL_DEFAULT_METHOD,
    quick: bool = False,
    force: bool = False,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
    width: int = CB_SAL_WORK_WIDTH,
    height: int = CB_SAL_WORK_HEIGHT,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Extract and cache content-based spherical saliency `(T, 2048)` maps from equirectangular videos.

    `stimuli_path` may be a directory of video files, a `.tar`/`.tar.gz`/`.tgz` archive
    (e.g. `PVS-HM.tar.gz`), or a `.zip` archive (e.g. Zenodo `Video_Stimuli.zip`).
    """
    from vpf.saliency import saliency_dir

    validate_cb_sal_method(method)
    stim_path = Path(stimuli_path).expanduser()
    if not stim_path.exists():
        raise FileNotFoundError(f"CB_Sal stimuli path does not exist: {stim_path}")

    vid_lengths = _target_videos_and_lengths(dataset, root=root, videos=videos, quick=quick, cfg=cfg)
    target_videos = sorted(vid_lengths)
    q_arr = fibonacci_sphere(cfg.FOV_QUADRATURE_POINTS)
    fps = 1.0 / float(cfg.SAMPLING_RATE_SEC)

    out_dir = saliency_dir(dataset, signal="cb_sal", root=root)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Identify which videos actually need extraction before scanning large archives.
    built = 0
    skipped = 0
    video_meta: dict[str, dict[str, Any]] = {}
    to_build: list[str] = []
    for vid in target_videos:
        out_path = out_dir / f"{vid}.npz"
        expected_t = vid_lengths[vid]
        if out_path.is_file() and not force:
            with np.load(out_path) as d:
                cached_shape = tuple(int(x) for x in d["sal_map"].shape)
                cached_method = str(d["method"].item()) if "method" in d else "unknown"
            if cached_shape == (expected_t, int(cfg.FOV_QUADRATURE_POINTS)):
                skipped += 1
                video_meta[vid] = {
                    "n_steps": expected_t,
                    "method": cached_method,
                    "cached": True,
                }
                continue
        to_build.append(vid)

    missing_videos: list[str] = []
    if to_build:
        if stim_path.is_dir():
            candidates = sorted(
                str(p) for p in stim_path.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
            )
            for vid in to_build:
                matched = resolve_video_filename(dataset, vid, candidates)
                if matched is None:
                    missing_videos.append(vid)
                    continue
                frames = decode_video_frames_5hz(
                    Path(matched), vid_lengths[vid], fps=fps, width=width, height=height
                )
                sal_sph = compute_cb_saliency_sphere(frames, method=method, q=q_arr)
                save_cb_saliency_map(
                    out_dir / f"{vid}.npz",
                    sal_sph,
                    method=method,
                    fps=fps,
                    work_height=height,
                    work_width=width,
                    source_video=Path(matched).name,
                )
                built += 1
                video_meta[vid] = {
                    "n_steps": int(sal_sph.shape[0]),
                    "method": method,
                    "source_video": Path(matched).name,
                    "cached": False,
                }
        elif zipfile.is_zipfile(stim_path):
            with zipfile.ZipFile(stim_path, "r") as zf:
                members = [m for m in zf.namelist() if not m.endswith("/")]
                for vid in to_build:
                    matched = resolve_video_filename(dataset, vid, members)
                    if matched is None:
                        missing_videos.append(vid)
                        continue
                    with tempfile.TemporaryDirectory(prefix="vpf_cbsal_") as td:
                        tmp_vid = Path(td) / Path(matched).name
                        with zf.open(matched, "r") as src_f, tmp_vid.open("wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
                        frames = decode_video_frames_5hz(
                            tmp_vid, vid_lengths[vid], fps=fps, width=width, height=height
                        )
                    sal_sph = compute_cb_saliency_sphere(frames, method=method, q=q_arr)
                    save_cb_saliency_map(
                        out_dir / f"{vid}.npz",
                        sal_sph,
                        method=method,
                        fps=fps,
                        work_height=height,
                        work_width=width,
                        source_video=Path(matched).name,
                    )
                    built += 1
                    video_meta[vid] = {
                        "n_steps": int(sal_sph.shape[0]),
                        "method": method,
                        "source_video": Path(matched).name,
                        "cached": False,
                    }
        elif _is_tar_archive(stim_path):
            remaining = set(to_build)
            with tarfile.open(stim_path, "r:*") as tf:
                for member in tf:
                    if not remaining:
                        break
                    if not member.isfile():
                        continue
                    if Path(member.name).suffix.lower() not in VIDEO_EXTENSIONS:
                        continue
                    matched_vid: str | None = None
                    for vid in sorted(remaining):
                        if resolve_video_filename(dataset, vid, [member.name]) is not None:
                            matched_vid = vid
                            break
                    if matched_vid is None:
                        continue
                    with tempfile.TemporaryDirectory(prefix="vpf_cbsal_") as td:
                        tmp_vid = Path(td) / Path(member.name).name
                        src_f = tf.extractfile(member)
                        if src_f is None:
                            continue
                        with src_f, tmp_vid.open("wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
                        frames = decode_video_frames_5hz(
                            tmp_vid, vid_lengths[matched_vid], fps=fps, width=width, height=height
                        )
                    sal_sph = compute_cb_saliency_sphere(frames, method=method, q=q_arr)
                    save_cb_saliency_map(
                        out_dir / f"{matched_vid}.npz",
                        sal_sph,
                        method=method,
                        fps=fps,
                        work_height=height,
                        work_width=width,
                        source_video=Path(member.name).name,
                    )
                    built += 1
                    remaining.remove(matched_vid)
                    video_meta[matched_vid] = {
                        "n_steps": int(sal_sph.shape[0]),
                        "method": method,
                        "source_video": Path(member.name).name,
                        "cached": False,
                    }
            missing_videos.extend(sorted(remaining))
        else:
            raise ValueError(
                f"Unsupported stimuli_path {stim_path}; expected a directory, .zip, or .tar/.tar.gz archive."
            )

    if missing_videos and not allow_missing:
        raise FileNotFoundError(
            f"Missing {len(missing_videos)} stimuli video(s) for {dataset} in {stim_path}: {missing_videos[:10]}"
        )

    return {
        "dataset": dataset,
        "signal": "cb_sal",
        "status": "active" if (built + skipped) > 0 and not missing_videos else "partial",
        "method": method,
        "citation": CB_SAL_CITATIONS[method],
        "saliency_dir": str(out_dir),
        "stimuli_source": str(stim_path),
        "fps": fps,
        "work_resolution": [int(height), int(width)],
        "n_quad": int(cfg.FOV_QUADRATURE_POINTS),
        "n_videos": len(target_videos),
        "n_built": built,
        "n_skipped": skipped,
        "missing_videos": missing_videos,
        "videos": video_meta,
    }
