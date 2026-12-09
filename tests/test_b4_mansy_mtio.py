"""CPU unit and smoke tests for Batch 4 `mansy_mtio`."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vpf.data import (
    DAVID_U_TEST,
    DAVID_U_TRAIN,
    DAVID_V_TEST,
    DAVID_V_TEST_4VID,
    DAVID_V_TRAIN,
    DAVID_V_VAL,
    load_split,
)
from vpf.io_utils import REPO_ROOT
from vpf.metrics import orthodromic_distance_rad
from vpf.protocol import normalize_xyz

_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import exp_b4_mansy_mtio as b4_mm  # noqa: E402
import exp_b4_track_fair as b4_tf  # noqa: E402


def _write_trace(path: Path, xyz: np.ndarray, t0: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = t0 + np.arange(xyz.shape[0], dtype=np.float64) * 0.2
    np.savetxt(path, np.column_stack([t, normalize_xyz(xyz)]), delimiter=",")


def _attractor_xyz(n_steps: int, target_vec: np.ndarray, jitter: float = 0.0) -> np.ndarray:
    start_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    tgt = normalize_xyz(target_vec)
    xyz = np.empty((n_steps, 3), dtype=np.float64)
    for i in range(n_steps):
        frac = 0.05 * (i / 30.0) if i <= 30 else min(1.0, 0.05 + 0.95 * ((i - 30) / 25.0))
        vec = (1.0 - frac) * start_vec + frac * tgt
        vec[2] += jitter * np.sin(0.1 * i)
        xyz[i] = normalize_xyz(vec)
    return xyz


def test_lazy_torch_import_and_anonymity():
    code = (
        "import sys; sys.path.insert(0, 'scripts'); "
        "import vpf.mansy_mtio; import exp_b4_mansy_mtio; "
        "loaded = [m for m in ('torch', 'chronos', 'timesfm', 'pandas') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True)

    restricted = [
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
    pat_anon = re.compile(r"\b(" + "|".join(restricted) + r")\b", re.IGNORECASE)
    pat_subj = re.compile(r"\b[a-z]{3,20}_[mw]1(?:_\d+)?\b")
    for p in (
        REPO_ROOT / "src" / "vpf" / "mansy_mtio.py",
        REPO_ROOT / "scripts" / "exp_b4_mansy_mtio.py",
        REPO_ROOT / "docs" / "third_party_notices.md",
        Path(__file__),
    ):
        txt = p.read_text(encoding="utf-8")
        assert not pat_anon.search(txt), f"Non-anonymous token in {p}"
        assert not pat_subj.search(txt), f"Subject-like token in {p}"


def test_xyz_uv_roundtrip_and_seam_invariance():
    import torch

    import vpf.mansy_mtio as mm

    rng = np.random.default_rng(7)
    pts = normalize_xyz(rng.normal(size=(64, 3)))
    special = normalize_xyz(
        np.array(
            [
                [1.0, 1e-5, 0.0],
                [1.0, -1e-5, 0.0],
                [-1.0, 1e-5, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
    )
    all_pts = np.concatenate([pts, special], axis=0)
    uv = mm.xyz_to_uv(all_pts)
    assert uv.shape == (all_pts.shape[0], 2)
    assert np.all((uv[:, 0] >= 0.0) & (uv[:, 0] < 1.0))
    assert np.all((uv[:, 1] >= 0.0) & (uv[:, 1] <= 1.0))
    rec = mm.uv_to_xyz(uv)
    assert np.max(orthodromic_distance_rad(rec, all_pts)) < 1e-12

    # Heads straddling the +/-180 deg (u=0/1) seam must average near u=0 (+X), not 120 deg!
    uv_seam = np.array([[0.005, 0.5], [0.995, 0.5], [0.0, 0.5]], dtype=np.float64)[None, :, :]
    p_seam, n_fb = mm.ensemble_uv_to_xyz(uv_seam)
    assert n_fb == 0
    assert orthodromic_distance_rad(p_seam[0], np.array([1.0, 0.0, 0.0])) < 1e-12

    # Exact azimuth rotation equivariance across arbitrary seam shifts (NumPy & Torch).
    uv_rand = np.stack(
        [
            rng.uniform(0.0, 1.0, size=(12, 25, 3)),
            rng.uniform(0.05, 0.95, size=(12, 25, 3)),
        ],
        axis=-1,
    )
    delta_u = 0.437
    ang = 2.0 * np.pi * delta_u
    c, s = np.cos(ang), np.sin(ang)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    p0, _ = mm.ensemble_uv_to_xyz(uv_rand)
    uv_rot = uv_rand.copy()
    uv_rot[..., 0] = np.mod(uv_rot[..., 0] + delta_u, 1.0)
    p1, _ = mm.ensemble_uv_to_xyz(uv_rot)
    assert np.max(orthodromic_distance_rad(p1, p0 @ rot_z.T)) < 1e-12

    p0_t = mm.MansyMTIONet.uv_heads_to_xyz(torch.from_numpy(uv_rand)).numpy()
    p1_t = mm.MansyMTIONet.uv_heads_to_xyz(torch.from_numpy(uv_rot)).numpy()
    assert np.max(orthodromic_distance_rad(p1_t, p0_t @ rot_z.T)) < 1e-12

    # Antipodal cancellation falls back cleanly to head 0 with unit norm.
    uv_antipodal = np.array([[0.0, 0.5], [1.0 / 3.0, 0.5], [2.0 / 3.0, 0.5]], dtype=np.float64)[None, :, :]
    p_anti, n_fb_anti = mm.ensemble_uv_to_xyz(uv_antipodal)
    assert n_fb_anti == 1
    assert np.isclose(np.linalg.norm(p_anti[0]), 1.0)
    assert orthodromic_distance_rad(p_anti[0], np.array([1.0, 0.0, 0.0])) < 1e-12


def test_mansy_shapes_distill_loss_and_cached_equals_uncached():
    import torch

    import vpf.mansy_mtio as mm

    rng = np.random.default_rng(11)
    for m_hist, d_model, exp_mem_len in ((5, 128, 3), (15, 256, 8)):
        model = mm.build_mansy_model(m_history=m_hist, horizon=25, d_model=d_model, seed=42)
        model.eval()
        hist_xyz = torch.from_numpy(normalize_xyz(rng.normal(size=(4, m_hist + 1, 3))).astype(np.float32))
        hist_uv = torch.from_numpy(mm.xyz_to_uv(hist_xyz.numpy()).astype(np.float32))[:, :-1, :]
        cur_uv = torch.from_numpy(mm.xyz_to_uv(hist_xyz.numpy()).astype(np.float32))[:, -1:, :]
        fut_uv = cur_uv.repeat(1, 25, 1)

        src = hist_uv.repeat(1, 1, 3)
        mem = model.encode_memory(src)
        assert mem.shape == (4, exp_mem_len, d_model)

        with torch.inference_mode():
            uv_cached = model.predict_uv_heads(hist_uv, cur_uv, use_cache=True)
            uv_uncached = model.predict_uv_heads(hist_uv, cur_uv, use_cache=False)
            assert uv_cached.shape == (4, 25, 3, 2)
            assert torch.allclose(uv_cached, uv_uncached, atol=1e-6, rtol=1e-6)

            xyz_cached = model.predict_xyz(hist_xyz, use_cache=True)
            xyz_uncached = model.predict_xyz(hist_xyz, use_cache=False)
            xyz_fwd = model(hist_xyz)
            assert xyz_cached.shape == (4, 25, 3)
            assert torch.all(torch.isfinite(xyz_cached))
            assert torch.allclose(torch.linalg.norm(xyz_cached, dim=-1), torch.ones((4, 25)), atol=1e-6)
            assert torch.allclose(xyz_cached, xyz_uncached, atol=1e-6, rtol=1e-6)
            assert torch.allclose(xyz_cached, xyz_fwd, atol=1e-6, rtol=1e-6)

        model.train()
        pred_multi, gt_multi = model.forward_train(hist_uv, cur_uv, fut_uv)
        assert pred_multi.shape == (4, 25, 6)
        assert gt_multi.shape == (4, 25, 6)
        assert torch.all((pred_multi > 0.0) & (pred_multi < 1.0))

    # Loss: azimuth u is periodic across 0/1 while colatitude v is strictly non-periodic.
    pred_u_wrap = torch.tensor([[[0.01, 0.50, 0.01, 0.50, 0.01, 0.50]]], dtype=torch.float32)
    gt_u_wrap = torch.tensor([[[0.99, 0.50, 0.99, 0.50, 0.99, 0.50]]], dtype=torch.float32)
    loss_u = mm.mansy_uv_loss(pred_u_wrap, gt_u_wrap, num_head=3, in_channel=2)
    assert float(loss_u.item()) == pytest.approx(3.0 * 0.5 * (0.02**2), rel=1e-5)

    pred_v_pole = torch.tensor([[[0.50, 0.01, 0.50, 0.01, 0.50, 0.01]]], dtype=torch.float32)
    gt_v_pole = torch.tensor([[[0.50, 0.99, 0.50, 0.99, 0.50, 0.99]]], dtype=torch.float32)
    loss_v = mm.mansy_uv_loss(pred_v_pole, gt_v_pole, num_head=3, in_channel=2)
    assert float(loss_v.item()) == pytest.approx(3.0 * 0.5 * (0.98**2), rel=1e-5)


def test_mansy_repeat_prob_and_seed_determinism(tmp_path: Path):
    import torch

    import vpf.mansy_mtio as mm

    rng = np.random.default_rng(19)
    hist_uv = torch.from_numpy(rng.uniform(0.05, 0.95, size=(8, 5, 2)).astype(np.float32))
    cur_uv = torch.from_numpy(rng.uniform(0.05, 0.95, size=(8, 1, 2)).astype(np.float32))
    fut_uv = torch.from_numpy(rng.uniform(0.05, 0.95, size=(8, 25, 2)).astype(np.float32))

    m_rep = mm.build_mansy_model(m_history=5, d_model=128, repeat_prob=1.0, seed=42)
    _, gt_rep = m_rep.forward_train(hist_uv, cur_uv, fut_uv)
    assert torch.equal(gt_rep[..., 0:2], fut_uv)
    assert torch.equal(gt_rep[..., 2:4], fut_uv)
    assert torch.equal(gt_rep[..., 4:6], fut_uv)

    m_mix = mm.build_mansy_model(m_history=5, d_model=128, repeat_prob=0.0, seed=42)
    _, gt_mix = m_mix.forward_train(hist_uv, cur_uv, fut_uv)
    assert torch.equal(gt_mix[..., 0:2], fut_uv)
    assert not (torch.equal(gt_mix[..., 2:4], fut_uv) and torch.equal(gt_mix[..., 4:6], fut_uv))

    # Full training determinism under identical seed=42.
    tr_hist = normalize_xyz(rng.normal(size=(10, 6, 3)))
    tr_gt = np.broadcast_to(tr_hist[:, -1:, :], (10, 25, 3)).copy()
    va_hist = normalize_xyz(rng.normal(size=(4, 6, 3)))
    va_gt = np.broadcast_to(va_hist[:, -1:, :], (4, 25, 3)).copy()

    tr_ds = mm.MansyDataset(tr_hist, tr_gt)
    va_ds = mm.MansyDataset(va_hist, va_gt)

    res_a = mm.train_and_evaluate_mansy(
        dataset_name="synth",
        m_history=5,
        d_model=128,
        lr=1e-4,
        train_ds=tr_ds,
        val_ds=va_ds,
        val_hist_xyz=va_hist,
        val_gt_xyz=va_gt,
        checkpoint_path=tmp_path / "m_a.pt",
        max_epochs=2,
        patience=5,
        batch_size=4,
        seed=42,
        device="cpu",
        latency_probe=False,
    )
    res_b = mm.train_and_evaluate_mansy(
        dataset_name="synth",
        m_history=5,
        d_model=128,
        lr=1e-4,
        train_ds=tr_ds,
        val_ds=va_ds,
        val_hist_xyz=va_hist,
        val_gt_xyz=va_gt,
        checkpoint_path=tmp_path / "m_b.pt",
        max_epochs=2,
        patience=5,
        batch_size=4,
        seed=42,
        device="cpu",
        latency_probe=False,
    )
    assert res_a["history"] == res_b["history"]
    assert res_a["best_epoch"] == res_b["best_epoch"]
    assert np.array_equal(res_a["val_pred_xyz_64"], res_b["val_pred_xyz_64"])
    sd_a = torch.load(tmp_path / "m_a.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    sd_b = torch.load(tmp_path / "m_b.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_b[k])


def test_mansy_grid_tie_breakers_and_stop_sign(tmp_path: Path):
    grid = b4_mm.MANSY_GRID
    assert len(grid) == 8
    assert [r["config_id"] for r in grid] == [f"M{i:02d}" for i in range(1, 9)]
    expected = {
        "M01": (5, 128, 1e-4),
        "M02": (5, 128, 3e-4),
        "M03": (5, 256, 1e-4),
        "M04": (5, 256, 3e-4),
        "M05": (15, 128, 1e-4),
        "M06": (15, 128, 3e-4),
        "M07": (15, 256, 1e-4),
        "M08": (15, 256, 3e-4),
    }
    for row in grid:
        m_h, dm, lr = expected[row["config_id"]]
        assert row["m_history"] == m_h
        assert row["d_model"] == dm
        assert row["lr"] == pytest.approx(lr)

    # Tie-breaker levels within 1e-6 rad.
    w_5s = b4_mm.select_best_mansy_config(
        [
            {"config_id": "M01", "val_ortho_rad_mean_all": 0.4000000, "val_ortho_rad_5s": 0.85, "d_model": 128, "m_history": 5, "lr": 1e-4},
            {"config_id": "M08", "val_ortho_rad_mean_all": 0.4000005, "val_ortho_rad_5s": 0.80, "d_model": 256, "m_history": 15, "lr": 3e-4},
        ]
    )
    assert w_5s["config_id"] == "M08"

    w_dm = b4_mm.select_best_mansy_config(
        [
            {"config_id": "M03", "val_ortho_rad_mean_all": 0.4000000, "val_ortho_rad_5s": 0.80, "d_model": 256, "m_history": 5, "lr": 1e-4},
            {"config_id": "M06", "val_ortho_rad_mean_all": 0.4000005, "val_ortho_rad_5s": 0.80, "d_model": 128, "m_history": 15, "lr": 3e-4},
        ]
    )
    assert w_dm["config_id"] == "M06"

    w_m = b4_mm.select_best_mansy_config(
        [
            {"config_id": "M05", "val_ortho_rad_mean_all": 0.4000000, "val_ortho_rad_5s": 0.80, "d_model": 128, "m_history": 15, "lr": 1e-4},
            {"config_id": "M02", "val_ortho_rad_mean_all": 0.4000005, "val_ortho_rad_5s": 0.80, "d_model": 128, "m_history": 5, "lr": 3e-4},
        ]
    )
    assert w_m["config_id"] == "M02"

    w_lr = b4_mm.select_best_mansy_config(
        [
            {"config_id": "M02", "val_ortho_rad_mean_all": 0.4000000, "val_ortho_rad_5s": 0.80, "d_model": 128, "m_history": 5, "lr": 3e-4},
            {"config_id": "M01", "val_ortho_rad_mean_all": 0.4000005, "val_ortho_rad_5s": 0.80, "d_model": 128, "m_history": 5, "lr": 1e-4},
        ]
    )
    assert w_lr["config_id"] == "M01"

    # Stop sign verification with new_method="mansy_mtio".
    main_p = tmp_path / "main.npz"
    new_p = tmp_path / "new.npz"
    vids = [f"v{i:02d}" for i in range(15) for _ in range(4)]
    uids = [f"u{u:02d}" for _ in range(15) for u in range(4)]
    np.savez_compressed(
        main_p,
        trace_ortho_rad_mean=np.full((60, 25), 0.35, dtype=np.float32),
        trace_video_ids=np.asarray(vids, dtype=str),
        trace_user_ids=np.asarray(uids, dtype=str),
    )
    np.savez_compressed(
        new_p,
        trace_ortho_rad_mean=np.full((60, 25), 0.25, dtype=np.float32),
        trace_video_ids=np.asarray(vids, dtype=str),
        trace_user_ids=np.asarray(uids, dtype=str),
    )
    sc = b4_tf.compute_video_clustered_stop_check(
        new_cell_path=new_p, main_cell_path=main_p, new_method=b4_mm.METHOD_KEY
    )
    assert sc["new_method"] == "mansy_mtio"
    assert sc["stop_triggered"] is True
    assert sc["delta_main_minus_new"] == pytest.approx(0.10, abs=1e-6)
    assert sc["ci95_new_minus_main"][1] < 0.0


def test_exp_b4_mansy_mtio_cli_end_to_end_and_resume(tmp_path: Path):
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    targets = [
        np.array([0.0, 1.0, 0.2]),
        np.array([0.0, -1.0, 0.2]),
        np.array([0.0, 0.2, 1.0]),
        np.array([0.0, -0.2, -1.0]),
        np.array([-1.0, 0.3, 0.2]),
        np.array([0.2, 1.0, -0.4]),
    ]

    for v_idx, v in enumerate((*DAVID_V_TRAIN[:2], *DAVID_V_VAL[:2], *DAVID_V_TEST)):
        tgt = targets[v_idx % len(targets)]
        for u_idx, u in enumerate((*DAVID_U_TRAIN[:4], *DAVID_U_TEST[:4])):
            _write_trace(
                data_dir / "david_mmsys18" / "sampled" / v / u,
                _attractor_xyz(62, tgt, jitter=0.02 * ((u_idx % 3) - 1)),
            )

    xu_videos = ("KingKong", "SpaceWar", "A380", "Bicycle", "Lion")
    xu_users = [f"viewer_{i:02d}" for i in range(6)]
    for v_idx, v in enumerate(xu_videos):
        tgt = targets[v_idx % len(targets)]
        for u_idx, u in enumerate(xu_users):
            _write_trace(
                data_dir / "xu_pami18" / "sampled" / v / u,
                _attractor_xyz(62, tgt, jitter=0.02 * ((u_idx % 3) - 1)),
            )

    env = dict(os.environ, VPF_DATA_DIR=str(data_dir), RESULTS_DIR=str(results_dir))
    for ds_arg in ("david_mmsys18", "xu_pami18"):
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "prepare_datasets.py"), "--dataset", ds_arg, "--source", "local"],
            env=env,
            cwd=REPO_ROOT,
            check=True,
        )

    xu_test_entries = load_split("xu_pami18", "test", root=data_dir)
    main_cell_path = results_dir / b4_mm.DEFAULT_MAIN_CELL_REL
    main_cell_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        main_cell_path,
        trace_ortho_rad_mean=np.full((len(xu_test_entries), 25), 0.12, dtype=np.float32),
        trace_video_ids=np.asarray([e.video_id for e in xu_test_entries], dtype=str),
        trace_user_ids=np.asarray([e.user_id for e in xu_test_entries], dtype=str),
    )

    script = str(REPO_ROOT / "scripts" / "exp_b4_mansy_mtio.py")

    # Guardrails.
    assert subprocess.run([sys.executable, script, "--mode", "val_cal", "--splits", "test"], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, script, "--mode", "test_frozen", "--quick"], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, script, "--mode", "test_frozen"], env=env, cwd=REPO_ROOT).returncode != 0

    # Stage 1: val_cal quick on xu_pami18.
    subprocess.run(
        [
            sys.executable,
            script,
            "--mode",
            "val_cal",
            "--datasets",
            "xu_pami18",
            "--quick",
            "--batch-size",
            "16",
            "--device",
            "cpu",
            "--no-latency-probe",
            "--run-name",
            "qsmoke",
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    qdir = results_dir / "exp_b4_mansy_mtio" / "qsmoke"
    assert (qdir / "done.marker").is_file()
    grid_rows_1 = [json.loads(l) for l in (qdir / "grid_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(grid_rows_1) == 2

    # Stage 2: --resume adding david_mmsys18.
    subprocess.run(
        [
            sys.executable,
            script,
            "--mode",
            "val_cal",
            "--datasets",
            "xu_pami18",
            "david_mmsys18",
            "--quick",
            "--resume",
            "--batch-size",
            "16",
            "--device",
            "cpu",
            "--no-latency-probe",
            "--run-name",
            "qsmoke",
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    grid_rows_2 = [json.loads(l) for l in (qdir / "grid_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(grid_rows_2) == 4
    val_recs = [json.loads(l) for l in (qdir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(val_recs) == 2
    for r in val_recs:
        assert r["method"] == "mansy_mtio"
        assert r["sal_source"] == "none"
        assert r["has_pred_xyz_q50"] is True
        assert r["selected_config_id"] in ("M01", "M05")
        with np.load(qdir / r["cell_relpath"]) as npz:
            assert "pred_xyz_q50" in npz
            assert "trace_ortho_rad_mean" in npz

    frozen_path = qdir / "frozen_mansy_mtio.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    assert set(frozen["per_dataset"].keys()) == {"xu_pami18", "david_mmsys18"}

    # Stage 3: test_frozen + --summary-only.
    test_cmd = [
        sys.executable,
        script,
        "--mode",
        "test_frozen",
        "--datasets",
        "xu_pami18,david_mmsys18",
        "--frozen-spec",
        str(frozen_path),
        "--batch-size",
        "16",
        "--device",
        "cpu",
        "--no-latency-probe",
        "--run-name",
        "tsmoke",
    ]
    subprocess.run(test_cmd, env=env, cwd=REPO_ROOT, check=True)
    tdir = results_dir / "exp_b4_mansy_mtio" / "tsmoke"
    assert (tdir / "done.marker").is_file()
    test_recs = [json.loads(l) for l in (tdir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(test_recs) == 3
    by_key = {r["key"]: r for r in test_recs}
    assert by_key["xu_pami18__test__mansy_mtio__none"]["test_provenance"] == "unseen_official_holdout"
    assert by_key["david_mmsys18__test__mansy_mtio__none"]["test_provenance"] == "already_seen_2026_12_07"
    t4 = by_key["david_mmsys18__test_4vid__mansy_mtio__none"]
    assert t4["derived_from_key"] == "david_mmsys18__test__mansy_mtio__none"
    assert t4["n_videos"] == len(DAVID_V_TEST_4VID)

    stop_file = tdir / "stop_check_xu_test.json"
    assert stop_file.is_file()
    stop_data = json.loads(stop_file.read_text(encoding="utf-8"))
    assert stop_data["schema_version"] == "b4.mansy_mtio.stop_check.v1"
    assert stop_data["stop_triggered"] is False

    subprocess.run([*test_cmd, "--resume"], env=env, cwd=REPO_ROOT, check=True)
    assert len([l for l in (tdir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]) == 3

    sum_res = subprocess.run(
        [sys.executable, script, "--mode", "test_frozen", "--summary-only", "--run-name", "tsmoke"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Stop Check (xu_pami18/test)" in sum_res.stdout


def test_mansy_epoch_resume_matches_uninterrupted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import torch

    import vpf.mansy_mtio as mm

    rng = np.random.default_rng(23)
    tr_hist = normalize_xyz(rng.normal(size=(10, 6, 3)))
    tr_gt = np.broadcast_to(tr_hist[:, -1:, :], (10, 25, 3)).copy()
    va_hist = normalize_xyz(rng.normal(size=(4, 6, 3)))
    va_gt = np.broadcast_to(va_hist[:, -1:, :], (4, 25, 3)).copy()

    tr_ds = mm.MansyDataset(tr_hist, tr_gt)
    va_ds = mm.MansyDataset(va_hist, va_gt)

    ckpt_full = tmp_path / "full.pt"
    resume_full = mm.mansy_resume_state_path(ckpt_full)
    res_full = mm.train_and_evaluate_mansy(
        dataset_name="synth",
        m_history=5,
        d_model=128,
        lr=1e-4,
        train_ds=tr_ds,
        val_ds=va_ds,
        val_hist_xyz=va_hist,
        val_gt_xyz=va_gt,
        checkpoint_path=ckpt_full,
        max_epochs=4,
        patience=10,
        batch_size=4,
        seed=42,
        device="cpu",
        latency_probe=False,
        resume_state_path=resume_full,
        resume=False,
    )
    state_full = mm.load_mansy_resume_state(resume_full)
    assert state_full["epoch"] == 4
    full_opt_steps = [
        int(v["step"].item())
        for v in state_full["optimizer_state_dict"]["state"].values()
        if "step" in v
    ]
    assert full_opt_steps and all(s == 12 for s in full_opt_steps)

    # Interrupted run: simulate disconnect right after epoch 2 resume save.
    ckpt_res = tmp_path / "resumed.pt"
    resume_res = mm.mansy_resume_state_path(ckpt_res)
    orig_save = mm.save_mansy_resume_state

    def _save_and_abort(path: Path, **kwargs):
        orig_save(path, **kwargs)
        if int(kwargs["epoch"]) == 2:
            raise RuntimeError("simulated disconnect after epoch 2")

    monkeypatch.setattr(mm, "save_mansy_resume_state", _save_and_abort)
    with pytest.raises(RuntimeError, match="simulated disconnect after epoch 2"):
        mm.train_and_evaluate_mansy(
            dataset_name="synth",
            m_history=5,
            d_model=128,
            lr=1e-4,
            train_ds=tr_ds,
            val_ds=va_ds,
            val_hist_xyz=va_hist,
            val_gt_xyz=va_gt,
            checkpoint_path=ckpt_res,
            max_epochs=4,
            patience=10,
            batch_size=4,
            seed=42,
            device="cpu",
            latency_probe=False,
            resume_state_path=resume_res,
            resume=False,
        )

    assert not ckpt_res.exists()
    assert resume_res.is_file()
    mid_state = mm.load_mansy_resume_state(resume_res)
    assert mid_state["epoch"] == 2
    assert len(mid_state["history"]) == 2
    assert mid_state["history"] == res_full["history"][:2]
    assert mid_state["scheduler_state_dict"]["last_epoch"] == 2
    assert mid_state["best_state_dict"] is not None
    mid_opt_steps = [
        int(v["step"].item())
        for v in mid_state["optimizer_state_dict"]["state"].values()
        if "step" in v
    ]
    assert mid_opt_steps and all(s == 6 for s in mid_opt_steps)
    for rng_key in ("rng_python", "rng_numpy", "rng_torch_cpu", "rng_dl_gen", "rng_model"):
        assert rng_key in mid_state

    # Metadata mismatch must fail loudly rather than silently resuming wrong config.
    monkeypatch.setattr(mm, "save_mansy_resume_state", orig_save)
    with pytest.raises(RuntimeError, match="metadata mismatch"):
        mm.train_and_evaluate_mansy(
            dataset_name="synth",
            m_history=5,
            d_model=128,
            lr=3e-4,
            train_ds=tr_ds,
            val_ds=va_ds,
            val_hist_xyz=va_hist,
            val_gt_xyz=va_gt,
            checkpoint_path=ckpt_res,
            max_epochs=4,
            patience=10,
            batch_size=4,
            seed=42,
            device="cpu",
            latency_probe=False,
            resume_state_path=resume_res,
            resume=True,
        )

    # Resume from epoch 3 through 4 and verify exact equivalence with uninterrupted run.
    resumed_epochs: list[int] = []

    def _spy_save(path: Path, **kwargs):
        resumed_epochs.append(int(kwargs["epoch"]))
        orig_save(path, **kwargs)

    monkeypatch.setattr(mm, "save_mansy_resume_state", _spy_save)
    res_resumed = mm.train_and_evaluate_mansy(
        dataset_name="synth",
        m_history=5,
        d_model=128,
        lr=1e-4,
        train_ds=tr_ds,
        val_ds=va_ds,
        val_hist_xyz=va_hist,
        val_gt_xyz=va_gt,
        checkpoint_path=ckpt_res,
        max_epochs=4,
        patience=10,
        batch_size=4,
        seed=42,
        device="cpu",
        latency_probe=False,
        resume_state_path=resume_res,
        resume=True,
    )

    assert resumed_epochs == [3, 4]
    assert res_resumed["history"] == res_full["history"]
    assert res_resumed["best_epoch"] == res_full["best_epoch"]
    assert res_resumed["best_val_loss"] == res_full["best_val_loss"]
    assert res_resumed["val_ortho_rad_mean_all"] == res_full["val_ortho_rad_mean_all"]
    assert res_resumed["val_ortho_rad_5s"] == res_full["val_ortho_rad_5s"]
    assert np.array_equal(res_resumed["val_pred_xyz_64"], res_full["val_pred_xyz_64"])

    sd_full = torch.load(ckpt_full, map_location="cpu", weights_only=True)["model_state_dict"]
    sd_res = torch.load(ckpt_res, map_location="cpu", weights_only=True)["model_state_dict"]
    for k in sd_full:
        assert torch.equal(sd_full[k], sd_res[k])

    end_state = mm.load_mansy_resume_state(resume_res)
    end_opt_steps = [
        int(v["step"].item())
        for v in end_state["optimizer_state_dict"]["state"].values()
        if "step" in v
    ]
    assert end_opt_steps == full_opt_steps

    # Resuming an already-finished epoch-4 state runs zero extra epochs and reproduces checkpoint.
    resumed_epochs.clear()
    ckpt_fin = tmp_path / "finalized.pt"
    res_fin = mm.train_and_evaluate_mansy(
        dataset_name="synth",
        m_history=5,
        d_model=128,
        lr=1e-4,
        train_ds=tr_ds,
        val_ds=va_ds,
        val_hist_xyz=va_hist,
        val_gt_xyz=va_gt,
        checkpoint_path=ckpt_fin,
        max_epochs=4,
        patience=10,
        batch_size=4,
        seed=42,
        device="cpu",
        latency_probe=False,
        resume_state_path=resume_res,
        resume=True,
    )
    assert resumed_epochs == []
    assert res_fin["history"] == res_full["history"]
    assert res_fin["best_epoch"] == res_full["best_epoch"]
    assert np.array_equal(res_fin["val_pred_xyz_64"], res_full["val_pred_xyz_64"])


def test_exp_b4_mansy_mtio_cli_mid_trial_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import vpf.mansy_mtio as mm
    from vpf.data import load_split_windows_with_indices, select_quick_subset
    from vpf.protocol import DEFAULT_PROTOCOL

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    targets = [
        np.array([0.0, 1.0, 0.2]),
        np.array([0.0, -1.0, 0.2]),
        np.array([0.0, 0.2, 1.0]),
        np.array([0.0, -0.2, -1.0]),
        np.array([-1.0, 0.3, 0.2]),
    ]
    xu_videos = ("KingKong", "SpaceWar", "A380", "Bicycle", "Lion")
    xu_users = [f"viewer_{i:02d}" for i in range(6)]
    for v_idx, v in enumerate(xu_videos):
        tgt = targets[v_idx % len(targets)]
        for u_idx, u in enumerate(xu_users):
            _write_trace(
                data_dir / "xu_pami18" / "sampled" / v / u,
                _attractor_xyz(62, tgt, jitter=0.02 * ((u_idx % 3) - 1)),
            )

    env = dict(os.environ, VPF_DATA_DIR=str(data_dir), RESULTS_DIR=str(results_dir))
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_datasets.py"), "--dataset", "xu_pami18", "--source", "local"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )

    script = str(REPO_ROOT / "scripts" / "exp_b4_mansy_mtio.py")
    common_args = [
        sys.executable,
        script,
        "--mode",
        "val_cal",
        "--datasets",
        "xu_pami18",
        "--quick",
        "--max-epochs",
        "2",
        "--batch-size",
        "16",
        "--device",
        "cpu",
        "--no-latency-probe",
    ]

    # Reference uninterrupted run.
    subprocess.run([*common_args, "--run-name", "ref_run"], env=env, cwd=REPO_ROOT, check=True)
    ref_dir = results_dir / "exp_b4_mansy_mtio" / "ref_run"
    ref_grid = {
        r["config_id"]: r
        for r in (json.loads(l) for l in (ref_dir / "grid_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }

    # Prepare an interrupted run dir containing only epoch-1 resume state for M01.
    mid_dir = results_dir / "exp_b4_mansy_mtio" / "mid_run"
    trial_ckpt = mid_dir / "checkpoints" / "grid" / "xu_pami18__M01__mansy_mtio__none.pt"
    trial_resume = mm.mansy_resume_state_path(trial_ckpt)

    tr_entries = select_quick_subset(load_split("xu_pami18", "train", root=data_dir), max_videos=2, max_users=5)
    va_entries = select_quick_subset(load_split("xu_pami18", "val", root=data_dir), max_videos=2, max_users=5)
    hist_tr, gt_tr, _, _, _ = load_split_windows_with_indices(
        "xu_pami18", tr_entries, m_history=5, horizon=DEFAULT_PROTOCOL.HORIZON_STEPS, root=data_dir, cfg=DEFAULT_PROTOCOL
    )
    hist_va, gt_va, _, _, _ = load_split_windows_with_indices(
        "xu_pami18", va_entries, m_history=5, horizon=DEFAULT_PROTOCOL.HORIZON_STEPS, root=data_dir, cfg=DEFAULT_PROTOCOL
    )

    orig_save = mm.save_mansy_resume_state

    def _abort_ep1(path: Path, **kwargs):
        orig_save(path, **kwargs)
        if int(kwargs["epoch"]) == 1:
            raise RuntimeError("simulated disconnect after epoch 1")

    monkeypatch.setattr(mm, "save_mansy_resume_state", _abort_ep1)
    with pytest.raises(RuntimeError, match="simulated disconnect after epoch 1"):
        mm.train_and_evaluate_mansy(
            dataset_name="xu_pami18",
            m_history=5,
            d_model=128,
            lr=1e-4,
            train_ds=mm.MansyDataset(hist_tr, gt_tr),
            val_ds=mm.MansyDataset(hist_va, gt_va),
            val_hist_xyz=hist_va,
            val_gt_xyz=gt_va,
            checkpoint_path=trial_ckpt,
            max_epochs=2,
            patience=mm.MANSY_PATIENCE,
            batch_size=16,
            seed=DEFAULT_PROTOCOL.RANDOM_SEED,
            device="cpu",
            latency_probe=False,
            resume_state_path=trial_resume,
            resume=False,
        )
    monkeypatch.setattr(mm, "save_mansy_resume_state", orig_save)
    assert trial_resume.is_file()
    assert not trial_ckpt.exists()

    # Resume via CLI and verify M01 continues from epoch 2 and matches uninterrupted reference.
    subprocess.run([*common_args, "--resume", "--run-name", "mid_run"], env=env, cwd=REPO_ROOT, check=True)
    log_txt = (mid_dir / "log.txt").read_text(encoding="utf-8")
    assert "Resuming xu_pami18/mansy_mtio" in log_txt
    assert "after epoch 1/2" in log_txt
    assert not trial_resume.exists()

    mid_grid = {
        r["config_id"]: r
        for r in (json.loads(l) for l in (mid_dir / "grid_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    assert set(mid_grid.keys()) == {"M01", "M05"}
    assert mid_grid["M01"]["history"] == ref_grid["M01"]["history"]
    assert mid_grid["M01"]["best_epoch"] == ref_grid["M01"]["best_epoch"]
    assert mid_grid["M01"]["val_ortho_rad_mean_all"] == ref_grid["M01"]["val_ortho_rad_mean_all"]
    assert mid_grid["M01"]["val_ortho_rad_5s"] == ref_grid["M01"]["val_ortho_rad_5s"]
    assert mid_grid["M01"]["checkpoint_sha256"] == ref_grid["M01"]["checkpoint_sha256"]
