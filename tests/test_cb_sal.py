"""Unit and smoke tests for content-based spherical saliency (`CB_Sal`) extraction and caching."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest

from vpf.cb_sal import (
    CB_SAL_METHODS,
    build_and_cache_cb_sal,
    compute_cb_saliency_2d,
    compute_cb_saliency_sphere,
    resolve_video_filename,
    save_cb_saliency_map,
)
from vpf.data import DAVID_U_TEST, DAVID_U_TRAIN, SplitEntry, write_split_csv
from vpf.io_utils import REPO_ROOT
from vpf.metrics import fibonacci_sphere
from vpf.protocol import normalize_xyz
from vpf.saliency import load_saliency_map, saliency_dir


def _write_trace(path: Path, n_steps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(n_steps, dtype=np.float64) * 0.2
    ang = np.linspace(0.0, 0.3, n_steps)
    xyz = normalize_xyz(np.stack([np.cos(ang), np.sin(ang), np.zeros(n_steps)], axis=-1))
    np.savetxt(path, np.column_stack([t, xyz]), delimiter=",")


def _make_synthetic_mp4(path: Path, duration_sec: float = 12.0, color: str = "blue") -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg not available")
    path.parent.mkdir(parents=True, exist_ok=True)
    # 128x64 equirectangular synthetic moving pattern via ffmpeg's built-in testsrc2.
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=128x64:rate=5:duration={duration_sec:g}",
        "-vf",
        f"drawbox=x=56:y=26:w=16:h=12:color={color}@0.9:t=fill",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, check=True)


@pytest.mark.parametrize("method", CB_SAL_METHODS)
def test_compute_cb_saliency_localization_and_blank_frames(method: str) -> None:
    q = fibonacci_sphere(2048)
    frames = np.zeros((4, 32, 64, 3), dtype=np.uint8)
    # Frame 0: uniform gray background; frames 1-3: bright red/yellow blob at equator center (theta=pi -> (-1, 0, 0)).
    frames[:, :, :, :] = 20
    frames[1:, 13:19, 29:35, 0] = 255
    frames[1:, 13:19, 29:35, 1] = 220

    sal_2d = compute_cb_saliency_2d(frames, method=method)
    assert sal_2d.shape == (4, 32, 64)
    assert np.all(np.isfinite(sal_2d))
    assert np.all(sal_2d >= 0.0)

    sal_sph = compute_cb_saliency_sphere(frames, method=method, q=q)
    assert sal_sph.shape == (4, 2048)
    assert np.all(np.isfinite(sal_sph))
    assert np.all(sal_sph >= 0.0)
    # Peak on frame with salient blob at (y=16, x=32) must point near (-1, 0, 0).
    peak_xyz = q[int(np.argmax(sal_sph[1]))]
    assert peak_xyz[0] < -0.75
    assert abs(peak_xyz[2]) < 0.45

    # Completely blank frames stay finite & non-negative.
    blank = np.zeros((2, 32, 64, 3), dtype=np.uint8)
    sal_blank = compute_cb_saliency_sphere(blank, method=method, q=q)
    assert sal_blank.shape == (2, 2048)
    assert np.all(np.isfinite(sal_blank))
    assert np.all(sal_blank >= 0.0)

    with pytest.raises(ValueError, match="Unknown CB_Sal method"):
        compute_cb_saliency_2d(frames, method="nonexistent_method")


def test_cb_sal_save_load_roundtrip_and_missing_cache_errors(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ds = "david_mmsys18"
    vid = "1_PortoRiverside"
    q = fibonacci_sphere(2048)

    # Missing cache raises clear actionable FileNotFoundError.
    with pytest.raises(FileNotFoundError, match=r"CB_Sal cache missing.*prepare_saliency\.py"):
        load_saliency_map(ds, vid, user_id=None, signal="cb_sal", root=data_dir, q=q)

    # Save & load roundtrip preserves shape and float32 precision.
    rng = np.random.default_rng(123)
    raw = rng.uniform(0.0, 2.0, size=(60, 2048)).astype(np.float64)
    out_path = saliency_dir(ds, signal="cb_sal", root=data_dir) / f"{vid}.npz"
    save_cb_saliency_map(out_path, raw, method="pqft", source_video="1_PortoRiverside.mp4")

    loaded = load_saliency_map(ds, vid, user_id=None, signal="cb_sal", root=data_dir, q=q)
    assert loaded.shape == (60, 2048)
    assert loaded.dtype == np.float64
    assert np.allclose(loaded, raw.astype(np.float32), atol=1e-6)

    # Missing 'sal_map' key raises clear KeyError.
    bad_key_path = saliency_dir(ds, signal="cb_sal", root=data_dir) / "bad_key.npz"
    np.savez_compressed(bad_key_path, wrong_key=np.zeros((10, 2048), dtype=np.float32))
    with pytest.raises(KeyError, match="sal_map"):
        load_saliency_map(ds, "bad_key", signal="cb_sal", root=data_dir, q=q)

    # Wrong quadrature dim raises clear ValueError.
    bad_shape_path = saliency_dir(ds, signal="cb_sal", root=data_dir) / "bad_shape.npz"
    np.savez_compressed(bad_shape_path, sal_map=np.zeros((10, 128), dtype=np.float32))
    with pytest.raises(ValueError, match="expected"):
        load_saliency_map(ds, "bad_shape", signal="cb_sal", root=data_dir, q=q)


def test_resolve_video_filename_aliases_and_archives() -> None:
    xu_members = [
        "PVS-HM/A380.mp4",
        "PVS-HM/Let'sNotBeAloneTonight.mp4",
        "PVS-HM/Waterfall.mp4",
    ]
    assert resolve_video_filename("xu_pami18", "NotBeAloneTonight", xu_members) == "PVS-HM/Let'sNotBeAloneTonight.mp4"
    assert resolve_video_filename("xu_pami18", "A380", xu_members) == "PVS-HM/A380.mp4"
    assert resolve_video_filename("xu_pami18", "MissingVideo", xu_members) is None

    david_members = [
        "Stimuli/1_PortoRiverside.mp4",
        "Stimuli/7_GazaFishermen_3840x1920.mp4",
        "Stimuli/fps",
    ]
    assert resolve_video_filename("david_mmsys18", "1_PortoRiverside", david_members) == "Stimuli/1_PortoRiverside.mp4"
    assert resolve_video_filename("david_mmsys18", "7_GazaFishermen", david_members) == "Stimuli/7_GazaFishermen_3840x1920.mp4"


def test_build_cb_sal_from_dir_zip_tar_and_cli_smoke(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    stim_dir = tmp_path / "stim_dir"
    n_steps = 60  # 12.0s at 5 Hz

    # 1. Populate minimal synthetic david_mmsys18 traces + splits and synthetic MP4s.
    ds = "david_mmsys18"
    v_val, v_test = "7_GazaFishermen", "1_PortoRiverside"
    u_tr, u_te = DAVID_U_TRAIN[0], DAVID_U_TEST[0]
    _write_trace(data_dir / ds / "sampled" / v_val / u_tr, n_steps)
    _write_trace(data_dir / ds / "sampled" / v_test / u_te, n_steps)
    write_split_csv(data_dir / ds / "splits" / "val.csv", [SplitEntry(v_val, u_tr, n_steps, 30, 35)])
    write_split_csv(data_dir / ds / "splits" / "test.csv", [SplitEntry(v_test, u_te, n_steps, 30, 35)])

    mp4_val = stim_dir / f"{v_val}.mp4"
    mp4_test = stim_dir / f"{v_test}.mp4"
    _make_synthetic_mp4(mp4_val, duration_sec=12.0, color="navy")
    _make_synthetic_mp4(mp4_test, duration_sec=11.6, color="darkgreen")  # tests edge-padding to 60 steps

    # Build via CLI prepare_saliency.py --signal cb_sal --stimuli <dir>.
    env = dict(os.environ, VPF_DATA_DIR=str(data_dir))
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_saliency.py"),
            "--dataset",
            ds,
            "--signal",
            "cb_sal",
            "--stimuli",
            str(stim_dir),
            "--cb-method",
            "pqft",
        ],
        env=env,
        check=True,
    )
    manifest = json.loads((data_dir / ds / "meta" / "saliency_manifest.json").read_text(encoding="utf-8"))
    cb_info = manifest["signals"]["cb_sal"]
    assert cb_info["status"] == "active"
    assert cb_info["method"] == "pqft"
    assert cb_info["n_built"] == 2
    assert "CVPR, 2008" in cb_info["citation"]

    for vid in (v_val, v_test):
        sal = load_saliency_map(ds, vid, signal="cb_sal", root=data_dir)
        assert sal.shape == (n_steps, 2048)
        assert np.all(np.isfinite(sal)) and np.all(sal >= 0.0)
        assert float(np.max(sal)) > 0.0

    # Re-run without --force skips cached files.
    info_skip = build_and_cache_cb_sal(ds, stim_dir, root=data_dir, method="pqft")
    assert info_skip["n_built"] == 0 and info_skip["n_skipped"] == 2

    # 2. Verify .zip archive extraction (David Zenodo layout).
    zip_path = tmp_path / "Video_Stimuli.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(mp4_val, arcname=f"Stimuli/{v_val}.mp4")
        zf.write(mp4_test, arcname=f"Stimuli/{v_test}.mp4")
    info_zip = build_and_cache_cb_sal(ds, zip_path, root=data_dir, method="spectral_residual", force=True)
    assert info_zip["n_built"] == 2 and info_zip["status"] == "active"

    # 3. Verify .tar.gz single-pass extraction + XU_PAMI_MP4_ALIASES.
    xu_ds = "xu_pami18"
    xu_vid = "NotBeAloneTonight"
    _write_trace(data_dir / xu_ds / "sampled" / xu_vid / "u0", n_steps)
    write_split_csv(data_dir / xu_ds / "splits" / "val.csv", [SplitEntry(xu_vid, "u0", n_steps, 30, 35)])
    tar_path = tmp_path / "PVS-HM.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(mp4_val, arcname="PVS-HM/Let'sNotBeAloneTonight.mp4")

    info_tar = build_and_cache_cb_sal(xu_ds, tar_path, root=data_dir, method="pqft")
    assert info_tar["n_built"] == 1 and info_tar["status"] == "active"
    sal_xu = load_saliency_map(xu_ds, xu_vid, signal="cb_sal", root=data_dir)
    assert sal_xu.shape == (n_steps, 2048)

    # 4. Missing stimulus video raises clear FileNotFoundError when allow_missing=False.
    empty_dir = tmp_path / "empty_stim"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="Missing 1 stimuli video"):
        build_and_cache_cb_sal(xu_ds, empty_dir, root=data_dir, force=True)
