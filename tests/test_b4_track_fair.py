"""CPU unit and smoke tests for Batch 4 `track_pytorch_fair`."""

from __future__ import annotations

import inspect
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
from vpf.protocol import normalize_xyz

_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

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


def test_lazy_torch_import_and_b4_anonymity():
    code = (
        "import sys; sys.path.insert(0, 'scripts'); import exp_b4_track_fair; "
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
        REPO_ROOT / "src" / "vpf" / "neural_baselines.py",
        REPO_ROOT / "scripts" / "exp_b4_track_fair.py",
        Path(__file__),
    ):
        txt = p.read_text(encoding="utf-8")
        assert not pat_anon.search(txt), f"Non-anonymous token in {p}"
        assert not pat_subj.search(txt), f"Subject-like token in {p}"


def test_track_fair_grid_uniqueness_and_design_values():
    grid = b4_tf.TRACK_FAIR_GRID
    assert len(grid) == 12
    cids = [row["config_id"] for row in grid]
    assert len(set(cids)) == 12
    assert cids == [f"C{i:02d}" for i in range(1, 13)]

    expected = {
        "C01": (3e-5, 1e-3, 256, 1.0),
        "C02": (3e-5, 1e-2, 256, 1.0),
        "C03": (3e-5, 5e-2, 256, 1.0),
        "C04": (1e-4, 1e-3, 256, 1.0),
        "C05": (1e-4, 1e-2, 256, 1.0),
        "C06": (1e-4, 5e-2, 256, 1.0),
        "C07": (3e-4, 1e-3, 256, 1.0),
        "C08": (3e-4, 1e-2, 256, 1.0),
        "C09": (3e-4, 5e-2, 256, 1.0),
        "C10": (1e-4, 1e-2, 128, 1.0),
        "C11": (1e-4, 1e-2, 256, 0.5),
        "C12": (1e-4, 1e-2, 512, 1.0),
    }
    for row in grid:
        lr, wd, bs, clip = expected[row["config_id"]]
        assert row["lr"] == pytest.approx(lr)
        assert row["weight_decay"] == pytest.approx(wd)
        assert row["batch_size"] == bs
        assert row["grad_clip"] == pytest.approx(clip)

    assert b4_tf.FAIR_OPTIMIZER_NAME == "adamw"
    assert b4_tf.FAIR_SCHEDULER_FACTOR == pytest.approx(0.5)
    assert b4_tf.FAIR_SCHEDULER_PATIENCE == 3
    assert b4_tf.FAIR_SCHEDULER_MIN_LR == pytest.approx(1e-6)
    assert b4_tf.FAIR_MAX_EPOCHS == 40
    assert b4_tf.FAIR_PATIENCE == 8
    assert b4_tf.M_HISTORY == 5
    assert b4_tf.EXPECTED_TRACK_N_PARAMS == 6_900_739


def test_track_fair_selection_tie_breaking():
    # Level 0: clear winner outside 1e-6 tolerance.
    win_clear = b4_tf.select_best_track_fair_config(
        [
            {"config_id": "C01", "val_ortho_rad_mean_all": 0.400000, "val_ortho_rad_5s": 0.80, "weight_decay": 1e-3, "lr": 3e-5},
            {"config_id": "C05", "val_ortho_rad_mean_all": 0.399990, "val_ortho_rad_5s": 0.90, "weight_decay": 1e-2, "lr": 1e-4},
        ]
    )
    assert win_clear["config_id"] == "C05"

    # Level 1 (within 1e-6): lower val_ortho_rad_5s wins.
    win_5s = b4_tf.select_best_track_fair_config(
        [
            {"config_id": "C02", "val_ortho_rad_mean_all": 0.4000000, "val_ortho_rad_5s": 0.85, "weight_decay": 5e-2, "lr": 3e-5},
            {"config_id": "C04", "val_ortho_rad_mean_all": 0.4000005, "val_ortho_rad_5s": 0.80, "weight_decay": 1e-3, "lr": 1e-4},
        ]
    )
    assert win_5s["config_id"] == "C04"

    # Level 2 (same 5s within 1e-6 mean_all): higher weight_decay wins.
    win_wd = b4_tf.select_best_track_fair_config(
        [
            {"config_id": "C04", "val_ortho_rad_mean_all": 0.4000000, "val_ortho_rad_5s": 0.80, "weight_decay": 1e-3, "lr": 1e-4},
            {"config_id": "C06", "val_ortho_rad_mean_all": 0.4000005, "val_ortho_rad_5s": 0.80, "weight_decay": 5e-2, "lr": 3e-4},
        ]
    )
    assert win_wd["config_id"] == "C06"

    # Level 3 (same 5s and weight_decay): lower lr wins.
    win_lr = b4_tf.select_best_track_fair_config(
        [
            {"config_id": "C08", "val_ortho_rad_mean_all": 0.4000000, "val_ortho_rad_5s": 0.80, "weight_decay": 1e-2, "lr": 3e-4},
            {"config_id": "C02", "val_ortho_rad_mean_all": 0.4000005, "val_ortho_rad_5s": 0.80, "weight_decay": 1e-2, "lr": 3e-5},
        ]
    )
    assert win_lr["config_id"] == "C02"

    # Level 4 (all else equal): lower config_id wins (C05 < C10).
    win_cid = b4_tf.select_best_track_fair_config(
        [
            {"config_id": "C10", "val_ortho_rad_mean_all": 0.4000000, "val_ortho_rad_5s": 0.80, "weight_decay": 1e-2, "lr": 1e-4},
            {"config_id": "C05", "val_ortho_rad_mean_all": 0.4000005, "val_ortho_rad_5s": 0.80, "weight_decay": 1e-2, "lr": 1e-4},
        ]
    )
    assert win_cid["config_id"] == "C05"


def _write_synthetic_trace_cell(path: Path, video_errs: dict[str, np.ndarray]) -> None:
    rows = []
    vids = []
    uids = []
    for vid in sorted(video_errs):
        arr = np.asarray(video_errs[vid], dtype=np.float32)
        for u_idx in range(arr.shape[0]):
            rows.append(arr[u_idx])
            vids.append(vid)
            uids.append(f"u_{u_idx:02d}")
    np.savez_compressed(
        path,
        trace_ortho_rad_mean=np.stack(rows, axis=0),
        trace_video_ids=np.asarray(vids, dtype=str),
        trace_user_ids=np.asarray(uids, dtype=str),
    )


def test_stop_condition_sign_and_video_clustered_bootstrap(tmp_path: Path):
    videos = [f"v{i:02d}" for i in range(15)]
    n_u = 29
    rng = np.random.default_rng(123)
    main_errs = {v: np.full((n_u, 25), 0.34 + 0.01 * i, dtype=np.float32) + rng.normal(0.0, 0.002, (n_u, 25)).astype(np.float32) for i, v in enumerate(videos)}

    main_p = tmp_path / "main.npz"
    _write_synthetic_trace_cell(main_p, main_errs)

    # Case 1: New strictly better than main across all 15 videos -> stop_triggered True.
    new_better_errs = {v: arr - 0.08 for v, arr in main_errs.items()}
    new_better_p = tmp_path / "new_better.npz"
    _write_synthetic_trace_cell(new_better_p, new_better_errs)
    res_better = b4_tf.compute_video_clustered_stop_check(new_cell_path=new_better_p, main_cell_path=main_p)
    assert res_better["stop_triggered"] is True
    assert res_better["delta_main_minus_new"] > 0.0
    assert res_better["ci95_main_minus_new"][0] > 0.0
    assert res_better["delta_new_minus_main"] < 0.0
    assert res_better["ci95_new_minus_main"][1] < 0.0
    assert res_better["wins_videos_main_vs_new"] == 0
    assert res_better["wins_videos_new_vs_main"] == 15
    assert res_better["bootstrap"] == {"n_boot": 4000, "seed": 42, "clustering": "video"}

    # Case 2: Main strictly better than new across all 15 videos -> stop_triggered False.
    new_worse_errs = {v: arr + 0.06 for v, arr in main_errs.items()}
    new_worse_p = tmp_path / "new_worse.npz"
    _write_synthetic_trace_cell(new_worse_p, new_worse_errs)
    res_worse = b4_tf.compute_video_clustered_stop_check(new_cell_path=new_worse_p, main_cell_path=main_p)
    assert res_worse["stop_triggered"] is False
    assert res_worse["delta_main_minus_new"] < 0.0
    assert res_worse["ci95_main_minus_new"][1] < 0.0
    assert res_worse["delta_new_minus_main"] > 0.0
    assert res_worse["ci95_new_minus_main"][0] > 0.0
    assert res_worse["wins_videos_main_vs_new"] == 15
    assert res_worse["wins_videos_new_vs_main"] == 0

    # Case 3: New slightly better on average, but mixed across videos so CI crosses zero -> stop_triggered False.
    new_mixed_errs = {
        v: arr + (-0.03 if i % 2 == 0 else +0.025)
        for i, (v, arr) in enumerate(main_errs.items())
    }
    new_mixed_p = tmp_path / "new_mixed.npz"
    _write_synthetic_trace_cell(new_mixed_p, new_mixed_errs)
    res_mixed = b4_tf.compute_video_clustered_stop_check(new_cell_path=new_mixed_p, main_cell_path=main_p)
    assert res_mixed["delta_new_minus_main"] < 0.0
    assert res_mixed["ci95_new_minus_main"][1] >= 0.0
    assert res_mixed["ci95_main_minus_new"][0] <= 0.0
    assert res_mixed["stop_triggered"] is False

    # Case 4: Video-level weighting (unequal traces/video still weights each video equally).
    main_unbal = {"v0": np.full((1, 25), 0.20), "v1": np.full((10, 25), 0.50)}
    new_unbal = {"v0": np.full((1, 25), 0.40), "v1": np.full((10, 25), 0.50)}
    mu_p = tmp_path / "mu.npz"
    nu_p = tmp_path / "nu.npz"
    _write_synthetic_trace_cell(mu_p, main_unbal)
    _write_synthetic_trace_cell(nu_p, new_unbal)
    res_unbal = b4_tf.compute_video_clustered_stop_check(new_cell_path=nu_p, main_cell_path=mu_p, n_boot=200, seed=42)
    assert res_unbal["video_macro_mean_main"] == pytest.approx(0.35, abs=1e-6)
    assert res_unbal["video_macro_mean_new"] == pytest.approx(0.45, abs=1e-6)
    assert res_unbal["delta_main_minus_new"] == pytest.approx(-0.10, abs=1e-6)


def test_neural_baseline_kwargs_default_parity_and_adamw_overrides(tmp_path: Path):
    import torch
    from torch.utils.data import Dataset

    import vpf.neural_baselines as nb

    sig = inspect.signature(nb.train_and_evaluate_neural_baseline)
    for kw in (
        "lr",
        "weight_decay",
        "grad_clip",
        "optimizer_name",
        "scheduler_patience",
        "scheduler_factor",
        "scheduler_min_lr",
        "num_workers",
    ):
        assert kw in sig.parameters
    assert sig.parameters["num_workers"].default == 0

    class _MiniTrackDS(Dataset):
        def __init__(self, n_items: int, seed: int) -> None:
            rng = np.random.default_rng(seed)
            self.enc_pos = torch.from_numpy(normalize_xyz(rng.normal(size=(n_items, 5, 3))).astype(np.float32))
            self.dec_pos_0 = self.enc_pos[:, -1:, :].clone()
            self.enc_sal = torch.from_numpy(rng.uniform(0.0, 1.0, size=(n_items, 5, 2048)).astype(np.float32))
            self.dec_sal = torch.from_numpy(rng.uniform(0.0, 1.0, size=(n_items, 25, 2048)).astype(np.float32))
            self.gt_xyz = self.dec_pos_0.repeat(1, 25, 1)

        def __len__(self) -> int:
            return int(self.enc_pos.shape[0])

        def __getitem__(self, idx: int):
            return (
                self.enc_pos[idx],
                self.enc_sal[idx],
                self.dec_pos_0[idx],
                self.dec_sal[idx],
                self.gt_xyz[idx],
            )

    tr_ds = _MiniTrackDS(8, seed=1)
    va_ds = _MiniTrackDS(4, seed=2)
    va_hist = np.concatenate([va_ds.enc_pos.numpy(), va_ds.dec_pos_0.numpy()], axis=1).astype(np.float64)
    va_gt = va_ds.gt_xyz.numpy().astype(np.float64)

    ckpt_default = tmp_path / "track_default.pt"
    res_default = nb.train_and_evaluate_neural_baseline(
        model_name="track_pytorch",
        dataset_name="synth",
        sal_source="gt_sal",
        m_history=5,
        train_ds=tr_ds,
        val_ds=va_ds,
        val_hist_xyz=va_hist,
        val_gt_xyz=va_gt,
        checkpoint_path=ckpt_default,
        max_epochs=2,
        patience=5,
        batch_size=4,
        seed=42,
        device="cpu",
        latency_probe=False,
    )

    ckpt_explicit = tmp_path / "track_explicit_b2.pt"
    res_explicit = nb.train_and_evaluate_neural_baseline(
        model_name="track_pytorch",
        dataset_name="synth",
        sal_source="gt_sal",
        m_history=5,
        train_ds=tr_ds,
        val_ds=va_ds,
        val_hist_xyz=va_hist,
        val_gt_xyz=va_gt,
        checkpoint_path=ckpt_explicit,
        max_epochs=2,
        patience=5,
        batch_size=4,
        seed=42,
        device="cpu",
        latency_probe=False,
        lr=nb.TRACK_LR,
        weight_decay=nb.TRACK_WEIGHT_DECAY,
        grad_clip=nb.NEURAL_GRAD_CLIP,
        optimizer_name="adam",
        scheduler_patience=nb.TRACK_LR_PATIENCE,
        scheduler_factor=nb.TRACK_LR_FACTOR,
        scheduler_min_lr=nb.TRACK_LR_MIN,
        num_workers=0,
    )

    assert res_default["n_params"] == 6_900_739
    assert res_default["optimizer_name"] == "adam"
    assert res_default["lr"] == pytest.approx(nb.TRACK_LR)
    assert res_default["weight_decay"] == pytest.approx(nb.TRACK_WEIGHT_DECAY)
    assert res_default["history"] == res_explicit["history"]
    assert res_default["best_epoch"] == res_explicit["best_epoch"]
    assert np.array_equal(res_default["val_pred_xyz_64"], res_explicit["val_pred_xyz_64"])

    sd_a = torch.load(ckpt_default, map_location="cpu", weights_only=True)["model_state_dict"]
    sd_b = torch.load(ckpt_explicit, map_location="cpu", weights_only=True)["model_state_dict"]
    assert set(sd_a) == set(sd_b)
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_b[k])

    # Custom AdamW fair-tune overrides.
    ckpt_fair = tmp_path / "track_fair.pt"
    res_fair = nb.train_and_evaluate_neural_baseline(
        model_name="track_pytorch",
        dataset_name="synth",
        sal_source="gt_sal",
        m_history=5,
        train_ds=tr_ds,
        val_ds=va_ds,
        val_hist_xyz=va_hist,
        val_gt_xyz=va_gt,
        checkpoint_path=ckpt_fair,
        max_epochs=2,
        patience=5,
        batch_size=4,
        seed=42,
        device="cpu",
        latency_probe=False,
        lr=1e-4,
        weight_decay=1e-2,
        grad_clip=0.5,
        optimizer_name="adamw",
        scheduler_patience=3,
        scheduler_factor=0.5,
        scheduler_min_lr=1e-6,
        num_workers=0,
    )
    assert res_fair["n_params"] == 6_900_739
    assert res_fair["optimizer_name"] == "adamw"
    assert np.all(np.isfinite(res_fair["val_pred_xyz_64"]))
    assert np.allclose(np.linalg.norm(res_fair["val_pred_xyz_64"], axis=-1), 1.0, atol=1e-6)
    ckpt_meta = torch.load(ckpt_fair, map_location="cpu", weights_only=True)["config"]
    assert ckpt_meta["optimizer_name"] == "adamw"
    assert ckpt_meta["lr"] == pytest.approx(1e-4)
    assert ckpt_meta["weight_decay"] == pytest.approx(1e-2)
    assert ckpt_meta["grad_clip"] == pytest.approx(0.5)
    assert ckpt_meta["scheduler_patience"] == 3
    assert ckpt_meta["scheduler_min_lr"] == pytest.approx(1e-6)

    with pytest.raises(ValueError, match="Unknown optimizer_name"):
        nb.train_and_evaluate_neural_baseline(
            model_name="track_pytorch",
            dataset_name="synth",
            sal_source="gt_sal",
            m_history=5,
            train_ds=tr_ds,
            val_ds=va_ds,
            val_hist_xyz=va_hist,
            val_gt_xyz=va_gt,
            checkpoint_path=tmp_path / "bad.pt",
            max_epochs=1,
            batch_size=4,
            device="cpu",
            latency_probe=False,
            optimizer_name="sgd",
        )


def test_exp_b4_track_fair_cli_end_to_end_and_resume(tmp_path: Path):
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

    # Populate synthetic david_mmsys18 (2 train, 2 val, 5 test videos x 4 train / 4 test users).
    for v_idx, v in enumerate((*DAVID_V_TRAIN[:2], *DAVID_V_VAL[:2], *DAVID_V_TEST)):
        tgt = targets[v_idx % len(targets)]
        for u_idx, u in enumerate((*DAVID_U_TRAIN[:4], *DAVID_U_TEST[:4])):
            _write_trace(
                data_dir / "david_mmsys18" / "sampled" / v / u,
                _attractor_xyz(62, tgt, jitter=0.02 * ((u_idx % 3) - 1)),
            )

    # Populate synthetic xu_pami18 (2 test + 3 non-test videos x 6 users -> 3 train / 3 test).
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
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "prepare_saliency.py"), "--dataset", ds_arg, "--signal", "gt_sal"],
            env=env,
            cwd=REPO_ROOT,
            check=True,
        )

    # Create synthetic stored main cell for xu_pami18/test at default path.
    xu_test_entries = load_split("xu_pami18", "test", root=data_dir)
    main_cell_path = results_dir / b4_tf.DEFAULT_MAIN_CELL_REL
    main_cell_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        main_cell_path,
        trace_ortho_rad_mean=np.full((len(xu_test_entries), 25), 0.15, dtype=np.float32),
        trace_video_ids=np.asarray([e.video_id for e in xu_test_entries], dtype=str),
        trace_user_ids=np.asarray([e.user_id for e in xu_test_entries], dtype=str),
    )

    script = str(REPO_ROOT / "scripts" / "exp_b4_track_fair.py")

    # Guardrails.
    assert subprocess.run([sys.executable, script, "--mode", "val_cal", "--splits", "test"], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, script, "--mode", "val_cal", "--frozen-spec", str(tmp_path / "x.json")], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, script, "--mode", "test_frozen", "--quick"], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, script, "--mode", "test_frozen"], env=env, cwd=REPO_ROOT).returncode != 0

    # Stage 1: val_cal quick on xu_pami18 only.
    subprocess.run(
        [
            sys.executable,
            script,
            "--mode",
            "val_cal",
            "--datasets",
            "xu_pami18",
            "--quick",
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
    qdir = results_dir / "exp_b4_track_fair" / "qsmoke"
    assert (qdir / "done.marker").is_file()
    grid_rows_1 = [json.loads(l) for l in (qdir / "grid_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(grid_rows_1) == 2

    # Stage 2: --resume adding david_mmsys18 in the same RunDir.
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
        assert r["method"] == "track_pytorch_fair"
        assert r["has_pred_xyz_q50"] is True
        assert r["test_provenance"] == "val_calibration"
        assert r["selected_config_id"] in ("C01", "C02")
        assert isinstance(r["trace_ortho_rad_mean_all"], list) and len(r["trace_ortho_rad_mean_all"]) > 0
        with np.load(qdir / r["cell_relpath"]) as npz:
            assert "pred_xyz_q50" in npz
            assert "trace_ortho_rad_mean" in npz

    frozen_path = qdir / "frozen_track_fair.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    assert set(frozen["per_dataset"].keys()) == {"xu_pami18", "david_mmsys18"}

    # Stage 3: test_frozen using frozen_track_fair.json + default --main-cell resolution.
    test_cmd = [
        sys.executable,
        script,
        "--mode",
        "test_frozen",
        "--datasets",
        "xu_pami18,david_mmsys18",
        "--frozen-spec",
        str(frozen_path),
        "--device",
        "cpu",
        "--no-latency-probe",
        "--run-name",
        "tsmoke",
    ]
    subprocess.run(test_cmd, env=env, cwd=REPO_ROOT, check=True)
    tdir = results_dir / "exp_b4_track_fair" / "tsmoke"
    assert (tdir / "done.marker").is_file()
    test_recs = [json.loads(l) for l in (tdir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(test_recs) == 3  # xu_pami18/test, david_mmsys18/test, david_mmsys18/test_4vid
    by_key = {r["key"]: r for r in test_recs}
    assert by_key["xu_pami18__test__track_pytorch_fair__gt_sal"]["test_provenance"] == "unseen_official_holdout"
    assert by_key["david_mmsys18__test__track_pytorch_fair__gt_sal"]["test_provenance"] == "already_seen_2026_12_07"
    t4 = by_key["david_mmsys18__test_4vid__track_pytorch_fair__gt_sal"]
    assert t4["derived_from_key"] == "david_mmsys18__test__track_pytorch_fair__gt_sal"
    assert t4["n_videos"] == len(DAVID_V_TEST_4VID)

    for r in test_recs:
        with np.load(tdir / r["cell_relpath"]) as npz:
            assert "pred_xyz_q50" in npz
            assert "trace_ortho_rad_mean" in npz

    stop_file = tdir / "stop_check_xu_test.json"
    assert stop_file.is_file()
    stop_data = json.loads(stop_file.read_text(encoding="utf-8"))
    assert stop_data["bootstrap"] == {"n_boot": 4000, "seed": 42, "clustering": "video"}
    assert stop_data["stop_triggered"] is False

    # Resume on test_frozen is a clean no-op, and --summary-only prints cleanly.
    subprocess.run([*test_cmd, "--resume"], env=env, cwd=REPO_ROOT, check=True)
    test_recs_2 = [json.loads(l) for l in (tdir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(test_recs_2) == 3

    sum_res = subprocess.run(
        [sys.executable, script, "--mode", "test_frozen", "--summary-only", "--run-name", "tsmoke"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Stop Check (xu_pami18/test)" in sum_res.stdout
