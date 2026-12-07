"""Fast CPU tests for xu_pami18 split hygiene, Waterfall/cf fixes, gt_sal LOO, and anonymity."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import vpf.data as vpf_data
from vpf.data import (
    DATASETS,
    XU_PAMI_MP4_ALIASES,
    XU_PAMI_V_TEST,
    build_dataset_splits,
    check_val_test_disjoint,
    discover_sampled_traces,
    load_split,
)
from vpf.fusion import fuse_vmf_bayes_from_sequences, gather_origin_slices
from vpf.io_utils import REPO_ROOT
from vpf.metrics import fibonacci_sphere
from vpf.protocol import DEFAULT_PROTOCOL, normalize_xyz
from vpf.saliency import (
    build_and_cache_gt_sal,
    build_cf_other_video_map,
    build_condition_covariate_arrays,
    compute_gaussian_saliency_kernel,
    compute_gt_saliency_sphere,
    extract_spherical_saliency_features,
    get_u_train_users,
    load_saliency_map,
    slice_future_wrap,
)


def _write_csv_trace(path: Path, n_steps: int, omega: float = 0.25, t0: float = 0.0167) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = t0 + np.arange(n_steps, dtype=np.float64) * 0.2
    ang = np.arange(n_steps, dtype=np.float64) * (omega * 0.2)
    xyz = normalize_xyz(np.stack([np.cos(ang), np.sin(ang), np.full(n_steps, 0.15)], axis=-1))
    np.savetxt(path, np.column_stack([t, xyz]), delimiter=",")
    return xyz


def _populate_synthetic_track_xu(track_root: Path, users: list[str]) -> None:
    sampled = track_root / "Xu_PAMI_18" / "sampled_dataset"
    videos_and_lens = {
        "StarWars2": 51,       # < 56 -> must be excluded
        "Waterfall": 101,      # 4 users get 102 -> must trim to 101
        "KingKong": 92,
        "SpaceWar": 86,
        "A380": 110,
        "Bicycle": 105,
        "Castle": 90,
        "Egypt": 120,
        "Lion": 80,
        "Yacht": 125,
    }
    for v_idx, (vid, base_len) in enumerate(videos_and_lens.items()):
        for u_idx, uid in enumerate(users):
            n_steps = base_len + (1 if vid == "Waterfall" and u_idx < 4 else 0)
            _write_csv_trace(sampled / vid / uid, n_steps=n_steps, omega=0.15 + 0.02 * v_idx + 0.005 * u_idx)


def test_prepare_xu_pami18_excludes_short_trims_waterfall_and_splits_disjoint(tmp_path: Path):
    track_root = tmp_path / "track"
    data_dir = tmp_path / "data"
    users = [f"synth_subj_{i:02d}" for i in range(10)]
    _populate_synthetic_track_xu(track_root, users)

    env = dict(os.environ)
    env["VPF_DATA_DIR"] = str(data_dir)
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_datasets.py"),
            "--dataset",
            "xu_pami18",
            "--track-root",
            str(track_root),
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )

    ds_dir = data_dir / "xu_pami18"
    assert not (ds_dir / "sampled" / "StarWars2").exists()
    manifest = json.loads((ds_dir / "meta" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_videos"] == 9
    assert manifest["n_users"] == 10
    assert manifest["excluded_videos"] == [
        {"video_id": "StarWars2", "min_steps": 51, "reason": "n_steps < 56 (0 valid origins)"}
    ]
    assert manifest["trimmed_traces"] == 4
    assert manifest["trimmed_videos"] == [
        {"video_id": "Waterfall", "n_trimmed_traces": 4, "common_steps": 101, "max_original_steps": 102}
    ]

    # Verify all Waterfall files in sampled/ now have exact common length 101 (source track_root untouched).
    wf_lens = {
        sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        for p in (ds_dir / "sampled" / "Waterfall").iterdir()
        if p.is_file()
    }
    assert wf_lens == {101}
    src_wf_lens = sorted(
        sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        for p in (track_root / "Xu_PAMI_18" / "sampled_dataset" / "Waterfall").iterdir()
        if p.is_file()
    )
    assert src_wf_lens.count(102) == 4 and src_wf_lens.count(101) == 6

    train_e = load_split("xu_pami18", "train", root=data_dir)
    val_e = load_split("xu_pami18", "val", root=data_dir)
    test_e = load_split("xu_pami18", "test", root=data_dir)

    check_val_test_disjoint(val_e, test_e)
    check_val_test_disjoint(train_e, test_e)

    u_train = {e.user_id for e in train_e}
    u_val = {e.user_id for e in val_e}
    u_test = {e.user_id for e in test_e}
    assert len(u_train) == 5 and len(u_test) == 5
    assert u_train == u_val
    assert not (u_train & u_test)

    v_train = {e.video_id for e in train_e}
    v_val = {e.video_id for e in val_e}
    v_test = {e.video_id for e in test_e}
    assert v_test == {"KingKong", "SpaceWar", "Waterfall"}
    assert "StarWars2" not in (v_train | v_val | v_test)
    assert not (v_train & v_val) and not (v_train & v_test) and not (v_val & v_test)
    assert "(backup)" not in DATASETS["xu_pami18"].citation_note


def test_prepare_local_sanitize_and_direct_split_filter(tmp_path: Path):
    data_dir = tmp_path / "data"
    sampled = data_dir / "xu_pami18" / "sampled"
    users = [f"local_u_{i:02d}" for i in range(6)]
    for vid, n_steps in (("StarWars2", 51), ("Waterfall", 101), ("KingKong", 88), ("A380", 95), ("Bicycle", 98), ("Lion", 92)):
        for i, uid in enumerate(users):
            _write_csv_trace(sampled / vid / uid, n_steps=n_steps + (1 if vid == "Waterfall" and i < 2 else 0))

    # Defensive filter inside build_dataset_splits ignores StarWars2 even before prepare_datasets runs.
    splits_direct = build_dataset_splits("xu_pami18", root=data_dir, cfg=DEFAULT_PROTOCOL)
    all_vids = {e.video_id for sp in splits_direct.values() for e in sp}
    assert "StarWars2" not in all_vids

    # Running prepare_datasets --source local sanitizes sampled/ in place.
    env = dict(os.environ, VPF_DATA_DIR=str(data_dir))
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_datasets.py"), "--dataset", "xu_pami18", "--source", "local"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    tree = discover_sampled_traces("xu_pami18", root=data_dir)
    assert "StarWars2" not in tree
    manifest = json.loads((data_dir / "xu_pami18" / "meta" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["trimmed_traces"] == 2
    assert manifest["excluded_videos"][0]["video_id"] == "StarWars2"


def test_xu_pami18_gt_sal_loo_and_mismatch_guard(tmp_path: Path):
    track_root = tmp_path / "track"
    data_dir = tmp_path / "data"
    users = [f"viewer_{i:02d}" for i in range(8)]
    _populate_synthetic_track_xu(track_root, users)

    env = dict(os.environ, VPF_DATA_DIR=str(data_dir))
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_datasets.py"),
            "--dataset",
            "xu_pami18",
            "--track-root",
            str(track_root),
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )

    u_train = get_u_train_users("xu_pami18", root=data_dir)
    val_entries = load_split("xu_pami18", "val", root=data_dir)
    test_entries = load_split("xu_pami18", "test", root=data_dir)
    u_test = sorted({e.user_id for e in test_entries})
    assert len(u_train) == 4 and len(u_test) == 4 and not (set(u_train) & set(u_test))

    # Corrupt U_test trace on val video to verify build_and_cache_gt_sal never touches U_test.
    v_val0 = val_entries[0].video_id
    np.savetxt(data_dir / "xu_pami18" / "sampled" / v_val0 / u_test[0], np.full((80, 4), np.nan), delimiter=",")

    info = build_and_cache_gt_sal("xu_pami18", root=data_dir)
    assert info["u_train_count"] == 4
    q = fibonacci_sphere(2048)

    # Verify LOO on val matches naive exclusion of target user.
    target_u = u_train[0]
    sal_loo = load_saliency_map("xu_pami18", v_val0, user_id=target_u, signal="gt_sal", root=data_dir, q=q)
    raw_traces = {
        uid: np.loadtxt(data_dir / "xu_pami18" / "sampled" / v_val0 / uid, delimiter=",", dtype=np.float64)[:, 1:4]
        for uid in u_train
    }
    sal_naive = compute_gt_saliency_sphere(raw_traces, target_user_id=target_u, q=q)
    assert np.allclose(sal_loo, sal_naive, atol=1e-6)

    # Verify Waterfall gt_sal has shape (101, 2048) and matches across U_test users.
    wf_a = load_saliency_map("xu_pami18", "Waterfall", user_id=u_test[0], signal="gt_sal", root=data_dir, q=q)
    wf_b = load_saliency_map("xu_pami18", "Waterfall", user_id=u_test[1], signal="gt_sal", root=data_dir, q=q)
    assert wf_a.shape == (101, 2048)
    assert np.allclose(wf_a, wf_b, atol=1e-12)

    # Deliberately introduce an untrimmed trace mismatch on Waterfall -> must raise ValueError cleanly.
    _write_csv_trace(data_dir / "xu_pami18" / "sampled" / "Waterfall" / u_train[0], n_steps=102)
    with pytest.raises(ValueError, match="Trace length mismatch"):
        build_and_cache_gt_sal("xu_pami18", root=data_dir, videos=["Waterfall"], force=True)


def test_variable_length_cf_other_video_wrap_and_strict_factual():
    q = fibonacci_sphere(2048)
    sal_long = np.stack([compute_gaussian_saliency_kernel(q[(t * 17) % 2048], q=q) for t in range(130)], axis=0)
    sal_short = np.stack([compute_gaussian_saliency_kernel(q[(300 + t * 23) % 2048], q=q) for t in range(86)], axis=0)

    # Long slice is identical to direct slicing; short donor wraps modulo 86.
    assert np.array_equal(slice_future_wrap(sal_long, 95, 25), sal_long[96:121])
    wrapped = slice_future_wrap(sal_short, 95, 25)
    assert wrapped.shape == (25, 2048)
    assert np.array_equal(wrapped, sal_short[(96 + np.arange(25)) % 86])

    feats = {
        ("v_long", "*"): extract_spherical_saliency_features(sal_long, q=q),
        ("v_short", "*"): extract_spherical_saliency_features(sal_short, q=q),
    }
    ov_map = build_cf_other_video_map(["v_long", "v_short"])
    assert ov_map == {"v_long": "v_short", "v_short": "v_long"}

    # origin_i=95 on v_long pairs against donor v_short (len=86 < 95+1+25=121).
    p_fac, f_fac = build_condition_covariate_arrays(
        dataset="xu_pami18",
        video_ids=["v_long", "v_short"],
        user_ids=["u0", "u0"],
        origin_indices=np.array([95, 45]),
        m_history=15,
        horizon=25,
        coord_mode="xyz_renorm",
        cov_repr="res_peak1",
        condition="factual",
        features_by_pair=feats,
        shared_user_key=True,
    )
    p_ov, f_ov = build_condition_covariate_arrays(
        dataset="xu_pami18",
        video_ids=["v_long", "v_short"],
        user_ids=["u0", "u0"],
        origin_indices=np.array([95, 45]),
        m_history=15,
        horizon=25,
        coord_mode="xyz_renorm",
        cov_repr="res_peak1",
        condition="cf_other_video",
        features_by_pair=feats,
        other_video_map=ov_map,
        shared_user_key=True,
    )
    assert np.allclose(p_fac, p_ov, atol=1e-12)
    assert f_ov.shape == (2, 25, 7)
    assert np.all(np.isfinite(f_ov))
    assert not np.allclose(f_fac, f_ov)

    # Factual out-of-bounds must still raise ValueError.
    with pytest.raises(ValueError, match="out of bounds"):
        build_condition_covariate_arrays(
            dataset="xu_pami18",
            video_ids=["v_short"],
            user_ids=["u0"],
            origin_indices=np.array([95]),
            m_history=15,
            horizon=25,
            coord_mode="xyz_renorm",
            cov_repr="res_peak1",
            condition="factual",
            features_by_pair=feats,
            shared_user_key=True,
        )

    # Fusion helpers preserve strict bounds check when wrap=False and wrap cleanly when wrap=True.
    seq_by_pair = {("v_long", "*"): sal_long, ("v_short", "*"): sal_short}
    with pytest.raises(ValueError, match="out of bounds"):
        gather_origin_slices(seq_by_pair, [("v_short", "*")], np.array([95]), horizon=25, wrap=False)

    g_wrap = gather_origin_slices(seq_by_pair, [("v_short", "*")], np.array([95]), horizon=25, wrap=True)
    assert g_wrap.shape == (1, 25, 2048)
    assert np.array_equal(g_wrap[0], wrapped)

    pred_xyz = np.tile(np.array([1.0, 0.0, 0.0]), (1, 25, 1))
    spread = np.full((1, 25), 0.3, dtype=np.float64)
    fused, _ = fuse_vmf_bayes_from_sequences(
        pred_xyz,
        spread,
        sal_seq_by_pair=seq_by_pair,
        pair_keys=[("v_short", "*")],
        origin_indices=np.array([95]),
        kappa_0=1.0,
        beta=1.0,
        wrap=True,
        q=q,
    )
    assert fused.shape == (1, 25, 3)
    assert np.allclose(np.linalg.norm(fused, axis=-1), 1.0, atol=1e-12)


def test_no_subject_names_hardcoded_and_repo_anonymity(tmp_path: Path):
    assert not hasattr(vpf_data, "XU_PAMI_U_TRAIN")
    assert not hasattr(vpf_data, "XU_PAMI_U_TEST")
    assert len(XU_PAMI_V_TEST) == 15
    assert XU_PAMI_MP4_ALIASES["NotBeAloneTonight"] == "Let'sNotBeAloneTonight.mp4"

    # Prove dynamic user splitting works on arbitrary discovered user IDs.
    for idx, prefix in enumerate(("alpha_u", "beta_u")):
        d_root = tmp_path / f"dyn_{idx}"
        users = [f"{prefix}_{i:02d}" for i in range(6)]
        for vid in ("KingKong", "A380", "Bicycle", "Lion"):
            for uid in users:
                _write_csv_trace(d_root / "xu_pami18" / "sampled" / vid / uid, n_steps=88)
        sp = build_dataset_splits("xu_pami18", root=d_root)
        u_tr = {e.user_id for e in sp["train"]}
        u_te = {e.user_id for e in sp["test"]}
        assert len(u_tr) == 3 and len(u_te) == 3 and not (u_tr & u_te)
        assert (u_tr | u_te) == set(users)

    # Check anonymity and absence of subject-ID patterns across all repo files.
    restricted_tokens = [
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
    pat_anon = re.compile(r"\b(" + "|".join(restricted_tokens) + r")\b", re.IGNORECASE)
    pat_subj = re.compile(r"\b[a-z]{3,20}_[mw]1(?:_\d+)?\b")
    anon_files = [
        REPO_ROOT / "README.md",
        *sorted((REPO_ROOT / "src" / "vpf").glob("*.py")),
        *sorted((REPO_ROOT / "scripts").glob("*.py")),
        *sorted((REPO_ROOT / "docs").glob("*.md")),
        *sorted((REPO_ROOT / "tools").glob("*.py")),
        *sorted((REPO_ROOT / "colab").glob("*.ipynb")),
        Path(__file__),
    ]
    for p in anon_files:
        txt = p.read_text(encoding="utf-8")
        m_anon = pat_anon.search(txt)
        assert not m_anon, f"Non-anonymous token {m_anon.group(0)!r} found in {p}"

    subj_files = [*anon_files, *sorted((REPO_ROOT / "tests").glob("*.py"))]
    for p in subj_files:
        txt = p.read_text(encoding="utf-8")
        m_subj = pat_subj.search(txt)
        assert not m_subj, f"Subject-like identifier {m_subj.group(0)!r} found in {p}"
