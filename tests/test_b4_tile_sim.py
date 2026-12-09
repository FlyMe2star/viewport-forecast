"""Pure-CPU unit and CLI smoke tests for Batch 4 `tile_sim`."""

from __future__ import annotations

import hashlib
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
    DAVID_V_TRAIN,
    DAVID_V_VAL,
    load_split,
    load_split_windows_with_indices,
)
from vpf.io_utils import REPO_ROOT
from vpf.metrics import fibonacci_sphere, fov_mask_rectilinear, tile_grid_ids
from vpf.protocol import normalize_xyz
import vpf.tile_sim as ts

_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import exp_b4_tile_sim as b4_ts  # noqa: E402


def _write_trace(path: Path, xyz: np.ndarray, t0: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = t0 + np.arange(xyz.shape[0], dtype=np.float64) * 0.2
    np.savetxt(path, np.column_stack([t, normalize_xyz(xyz)]), delimiter=",")


def _moving_xyz(n_steps: int, phase: float = 0.0) -> np.ndarray:
    t = np.arange(n_steps, dtype=np.float64) * 0.2
    lon = 0.80 * np.sin(0.45 * t + phase) + 0.22 * t
    lat = 0.45 * np.cos(0.35 * t + phase)
    c_lat = np.cos(lat)
    xyz = np.stack([c_lat * np.cos(lon), c_lat * np.sin(lon), np.sin(lat)], axis=-1)
    return normalize_xyz(xyz)


def test_zero_torch_import_and_anonymity():
    code = (
        "import sys; sys.path.insert(0, 'scripts'); "
        "import vpf.tile_sim; import exp_b4_tile_sim; "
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
        REPO_ROOT / "src" / "vpf" / "tile_sim.py",
        REPO_ROOT / "scripts" / "exp_b4_tile_sim.py",
        Path(__file__),
    ):
        txt = p.read_text(encoding="utf-8")
        assert not pat_anon.search(txt), f"Non-anonymous token in {p}"
        assert not pat_subj.search(txt), f"Subject-like token in {p}"


def test_locked_constants_and_params_sha256_stable():
    assert ts.TILE_ROWS == 4
    assert ts.TILE_COLS == 8
    assert ts.N_TILES == 32
    assert ts.H_FOV_DEG == pytest.approx(110.0)
    assert ts.V_FOV_DEG == pytest.approx(90.0)
    assert ts.N_QUAD == 2048
    assert ts.DT_SEC == pytest.approx(0.2)
    assert ts.SEG_FRAMES == 5
    assert ts.SEG_DURATION_SEC == pytest.approx(1.0)
    assert ts.R_FULL_MBPS == (4.0, 8.0, 12.0, 18.0, 27.0)
    assert ts.R_TILE_MBPS == pytest.approx((0.125, 0.250, 0.375, 0.5625, 0.84375))
    assert ts.B_INIT_SEC == pytest.approx(2.0)
    assert ts.B_MAX_SEC == pytest.approx(5.0)
    assert ts.B_SLEEP_THRESH_SEC == pytest.approx(4.0)
    assert ts.B_LOW_SEC == pytest.approx(1.5)
    assert ts.T_TARGET_LOW_SEC == pytest.approx(0.70)
    assert ts.T_TARGET_NORM_SEC == pytest.approx(1.00)
    assert ts.W_BW_SEGS == 3
    assert ts.ALPHA_BW == pytest.approx(0.85)
    assert ts.RTT_SEC == pytest.approx(0.040)
    assert (ts.MU_STALL, ts.MU_VAR, ts.MU_SPATIAL) == pytest.approx((27.0, 1.0, 0.5))
    assert ts.BOOTSTRAP_SAMPLES == 4000
    assert ts.BOOTSTRAP_SEED == 42

    assert np.mean(ts.BW_SCHEDULES["bw_low_lte"]) == pytest.approx(7.875)
    assert np.mean(ts.BW_SCHEDULES["bw_med_lte"]) == pytest.approx(14.125)
    assert np.mean(ts.BW_SCHEDULES["bw_high_lte"]) == pytest.approx(22.375)
    for k, sched in ts.BW_SCHEDULES.items():
        assert len(sched) == 20, f"Unexpected schedule len for {k}"

    sha_1 = ts.params_sha256()
    sha_2 = ts.params_sha256()
    assert sha_1 == sha_2
    assert len(sha_1) == 64 and all(c in "0123456789abcdef" for c in sha_1)
    expected_sha = hashlib.sha256(
        json.dumps(ts.locked_sim_params_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert sha_1 == expected_sha

    p_ref = int(hashlib.sha256(b"xu_pami18:KingKong:viewer_01").hexdigest()[:8], 16) % 20
    assert ts.trace_bw_phase("xu_pami18", "KingKong", "viewer_01") == p_ref


def test_fov_overlap_weights_parity_abr_and_stall_integrator():
    rng = np.random.default_rng(5)
    dirs = normalize_xyz(rng.normal(size=(12, 3)))
    fast_w = ts.frame_tile_overlap_weights(dirs)
    assert fast_w.shape == (12, 32)
    assert np.all(fast_w >= 0.0)
    assert np.allclose(np.sum(fast_w, axis=-1), 1.0, atol=1e-12)

    q = fibonacci_sphere(2048)
    t_ids = tile_grid_ids(q, rows=4, cols=8)
    masks = fov_mask_rectilinear(dirs, q, h_fov_deg=110.0, v_fov_deg=90.0)
    naive_w = np.zeros((12, 32), dtype=np.float64)
    for i in range(12):
        tot = float(np.sum(masks[i]))
        for k in range(32):
            naive_w[i, k] = float(np.sum(masks[i] & (t_ids == k))) / tot
    assert np.max(np.abs(fast_w - naive_w)) < 1e-14

    # Piecewise download integration crossing a 1-second boundary with RTT=0.040s:
    # t_wall=0.86 -> t_start=0.90; in [0.90, 1.00) bw=10 Mbps transfers 1.0 Mb in 0.10 s;
    # remaining 1.0 Mb in [1.00, 2.00) at bw=5 Mbps takes 0.20 s -> t_data=0.30, t_dl=0.34.
    sched = [10.0, 5.0] + [10.0] * 18
    t_dl, t_data, c_meas, integrated = ts.integrate_download_time(2.0, 0.86, sched, phase_sec=0)
    assert t_data == pytest.approx(0.30, abs=1e-12)
    assert t_dl == pytest.approx(0.34, abs=1e-12)
    assert c_meas == pytest.approx(2.0 / 0.34, abs=1e-12)
    assert integrated == pytest.approx(2.0, abs=1e-12)

    # ABR allocator checks: uniform base + greedy marginal upgrade + low-buffer target.
    v_hat = np.zeros(32, dtype=np.float64)
    v_hat[2] = 0.50
    v_hat[5] = 0.30
    v_hat[9] = 0.20
    # Normal buffer (T_target=1.00): budget = 0.85 * 10.0 * 0.96 = 8.16 Mb; rem = 4.16 Mb.
    # Uniform q_vp=3 costs 3 * (0.5625 - 0.125) = 1.3125 Mb; q_vp=4 costs 3 * 0.71875 = 2.15625 <= 4.16 -> all 3 at q=4!
    q_high = ts.allocate_tile_qualities(v_hat, buffer_sec=2.5, c_hat_mbps=10.0)
    assert q_high[2] == 4 and q_high[5] == 4 and q_high[9] == 4
    assert np.all(np.delete(q_high, [2, 5, 9]) == 0)

    # Tight budget (c_hat=6.0, buffer=1.0 -> T_target=0.70): budget = 0.85 * 6.0 * 0.66 = 3.366 Mb < 4.0 -> all base q=0.
    q_low = ts.allocate_tile_qualities(v_hat, buffer_sec=1.0, c_hat_mbps=6.0)
    assert np.all(q_low == 0)

    # Greedy tie-breaking by lower tile ID when marginal weights are equal.
    v_tie = np.zeros(32, dtype=np.float64)
    v_tie[10] = 0.25
    v_tie[11] = 0.25
    v_tie[12] = 0.25
    v_tie[13] = 0.25
    # c_hat = 5.5, buffer=2.0 -> budget = 0.85 * 5.5 * 0.96 = 4.488 Mb -> rem = 0.488 Mb;
    # uniform q_vp=1 costs 4 * 0.125 = 0.50 > 0.488 -> q_vp=0, upgrade 3 tiles (0.375 Mb) -> IDs 10, 11, 12.
    q_tie = ts.allocate_tile_qualities(v_tie, buffer_sec=2.0, c_hat_mbps=5.5)
    assert q_tie[10] == 1 and q_tie[11] == 1 and q_tie[12] == 1 and q_tie[13] == 0


def test_simulate_trace_oracle_zero_waste_monotonicity_and_horizon_bounds():
    n_steps = 120
    gt_xyz = _moving_xyz(n_steps, phase=0.2)
    origin_start = 30
    origin_end = n_steps - 25
    n_origins = origin_end - origin_start

    # Exact antipodal bad predictor for sensitivity verification.
    anti_pred = np.stack([-gt_xyz[oi + 1 : oi + 26] for oi in range(origin_start, origin_end)], axis=0)

    orc_by_reg = {}
    uni_by_reg = {}
    for reg in ts.BW_REGIMES:
        orc = ts.simulate_trace(
            gt_xyz=gt_xyz,
            origin_start=origin_start,
            origin_end_exclusive=origin_end,
            bw_regime=reg,
            phase_sec=3,
            mode="oracle_gt",
        )
        uni = ts.simulate_trace(
            gt_xyz=gt_xyz,
            origin_start=origin_start,
            origin_end_exclusive=origin_end,
            bw_regime=reg,
            phase_sec=3,
            mode="uniform_all_tiles",
        )
        bad = ts.simulate_trace(
            gt_xyz=gt_xyz,
            origin_start=origin_start,
            origin_end_exclusive=origin_end,
            bw_regime=reg,
            phase_sec=3,
            mode="pred",
            pred_xyz=anti_pred,
        )
        assert orc["bw_waste_upgrade"] == pytest.approx(0.0, abs=1e-12)
        assert orc["byte_conservation_err_mb"] < 1e-12
        assert uni["byte_conservation_err_mb"] < 1e-12
        assert bad["byte_conservation_err_mb"] < 1e-12
        assert 4 <= orc["min_h_idx"] <= orc["max_h_idx"] <= 23
        assert 4 <= bad["min_h_idx"] <= bad["max_h_idx"] <= 23
        assert orc["vp_bitrate_mbps"] >= bad["vp_bitrate_mbps"]
        assert bad["bw_waste_upgrade"] > 0.5
        assert 0.0 <= orc["bw_waste_total"] <= 1.0
        assert 4.0 <= orc["vp_bitrate_mbps"] <= 27.0
        orc_by_reg[reg] = orc["vp_bitrate_mbps"]
        uni_by_reg[reg] = uni["vp_bitrate_mbps"]

    assert orc_by_reg["bw_low_lte"] < orc_by_reg["bw_med_lte"] < orc_by_reg["bw_high_lte"]
    assert uni_by_reg["bw_low_lte"] < uni_by_reg["bw_med_lte"] < uni_by_reg["bw_high_lte"]


def test_exp_b4_tile_sim_cli_val_sanity_skip_and_test_frozen(tmp_path: Path):
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"

    for v_idx, v in enumerate((*DAVID_V_TRAIN[:2], *DAVID_V_VAL[:2], *DAVID_V_TEST)):
        for u_idx, u in enumerate((*DAVID_U_TRAIN[:4], *DAVID_U_TEST[:4])):
            _write_trace(
                data_dir / "david_mmsys18" / "sampled" / v / u,
                _moving_xyz(100, phase=0.2 * v_idx + 0.05 * u_idx),
            )

    xu_videos = ("KingKong", "SpaceWar", "A380", "Bicycle", "Lion")
    xu_users = [f"viewer_{i:02d}" for i in range(6)]
    for v_idx, v in enumerate(xu_videos):
        for u_idx, u in enumerate(xu_users):
            _write_trace(
                data_dir / "xu_pami18" / "sampled" / v / u,
                _moving_xyz(160, phase=0.3 * v_idx + 0.05 * u_idx),
            )

    env = dict(os.environ, VPF_DATA_DIR=str(data_dir), RESULTS_DIR=str(results_dir))
    for ds_arg in ("david_mmsys18", "xu_pami18"):
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "prepare_datasets.py"), "--dataset", ds_arg, "--source", "local"],
            env=env,
            cwd=REPO_ROOT,
            check=True,
        )

    # Materialize exp0_baselines static cells so S6 static cross-check runs end-to-end.
    for ds_arg, rname in (("david_mmsys18", "main"), ("xu_pami18", "xu_pami18")):
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "exp0_baselines.py"),
                "--datasets",
                ds_arg,
                "--baselines",
                "static",
                "--run-name",
                rname,
            ],
            env=env,
            cwd=REPO_ROOT,
            check=True,
        )

    # Create stored pred_xyz_q50 cells for val (chronos3_zeroshot) and a cell WITHOUT pred_xyz_q50 (cub360_style).
    for ds_arg, run_sub in (("david_mmsys18", "val_grid"), ("xu_pami18", "xu_val")):
        val_entries = load_split(ds_arg, "val", root=data_dir)
        _, gt_va, vid_va, usr_va, orig_va = load_split_windows_with_indices(
            ds_arg, val_entries, m_history=5, horizon=25, root=data_dir
        )
        zs_cell = results_dir / "exp1_zeroshot" / run_sub / "cells" / f"{ds_arg}__val__chronos3_base__xyz_renorm__m15.npz"
        zs_cell.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            zs_cell,
            pred_xyz_q50=gt_va.astype(np.float16),
            origin_video_ids=np.asarray(vid_va, dtype=str),
            origin_user_ids=np.asarray(usr_va, dtype=str),
            origin_indices=np.asarray(orig_va, dtype=np.int64),
        )
        no_pred_cell = results_dir / "exp_b2_baselines" / "val_cal" / "cells" / f"{ds_arg}__val__cub360_style__gt_sal.npz"
        no_pred_cell.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(no_pred_cell, ortho_rad_mean=np.zeros(25, dtype=np.float64))

    script = str(REPO_ROOT / "scripts" / "exp_b4_tile_sim.py")

    # Guardrail: --quick forbidden on test_frozen, test split forbidden on val_sanity.
    assert subprocess.run([sys.executable, script, "--mode", "test_frozen", "--quick"], env=env, cwd=REPO_ROOT).returncode != 0
    assert subprocess.run([sys.executable, script, "--mode", "val_sanity", "--splits", "test"], env=env, cwd=REPO_ROOT).returncode != 0

    # Run val_sanity across all default val_sanity methods (some missing -> recorded in skipped_methods.json).
    subprocess.run(
        [
            sys.executable,
            script,
            "--mode",
            "val_sanity",
            "--datasets",
            "xu_pami18",
            "david_mmsys18",
            "--require-exp0-check",
            "--run-name",
            "val_sanity",
        ],
        env=env,
        cwd=REPO_ROOT,
        check=True,
    )
    vdir = results_dir / "exp_b4_tile_sim" / "val_sanity"
    assert (vdir / "done.marker").is_file()
    sanity = json.loads((vdir / "sanity_report.json").read_text(encoding="utf-8"))
    assert sanity["all_passed"] is True
    assert sanity["S6_origin_alignment_and_static_exp0"]["passed"] is True
    skipped_val = json.loads((vdir / "skipped_methods.json").read_text(encoding="utf-8"))
    reasons = {(x["dataset"], x["method"]): x["reason"] for x in skipped_val["skipped"]}
    assert reasons[("xu_pami18", "cub360_style")] == "cell_lacks_pred_xyz_q50"
    assert reasons[("xu_pami18", "mansy_mtio")] == "missing_cell_file"

    # Populate stored test predictions for nblend_ugate_chronos3 and mansy_mtio on xu_pami18/test.
    xu_test_entries = load_split("xu_pami18", "test", root=data_dir)
    hist_xu, gt_xu, vid_xu, usr_xu, orig_xu = load_split_windows_with_indices(
        "xu_pami18", xu_test_entries, m_history=5, horizon=25, root=data_dir
    )
    main_cell = (
        results_dir
        / "exp_b3_neighbor_blend"
        / "test_frozen_gt"
        / "cells"
        / "xu_pami18__test__chronos3_base__gt_sal__nblend_ugate__main.npz"
    )
    main_cell.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        main_cell,
        pred_xyz_q50=gt_xu.astype(np.float16),
        origin_video_ids=np.asarray(vid_xu, dtype=str),
        origin_user_ids=np.asarray(usr_xu, dtype=str),
        origin_indices=np.asarray(orig_xu, dtype=np.int64),
    )
    mansy_cell = (
        results_dir / "exp_b4_mansy_mtio" / "test_frozen" / "cells" / "xu_pami18__test__mansy_mtio__none.npz"
    )
    mansy_cell.parent.mkdir(parents=True, exist_ok=True)
    # Slightly perturbed predictions (static).
    np.savez_compressed(
        mansy_cell,
        pred_xyz_q50=np.broadcast_to(hist_xu[:, -1:, :], gt_xu.shape).astype(np.float16),
        origin_video_ids=np.asarray(vid_xu, dtype=str),
        origin_user_ids=np.asarray(usr_xu, dtype=str),
        origin_indices=np.asarray(orig_xu, dtype=np.int64),
    )

    test_cmd = [
        sys.executable,
        script,
        "--mode",
        "test_frozen",
        "--datasets",
        "xu_pami18",
        "--run-name",
        "test_frozen",
    ]
    subprocess.run(test_cmd, env=env, cwd=REPO_ROOT, check=True)
    tdir = results_dir / "exp_b4_tile_sim" / "test_frozen"
    assert (tdir / "done.marker").is_file()

    cfg_json = json.loads((tdir / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["config"]["params_sha256"] == ts.params_sha256()

    boot = json.loads((tdir / "bootstrap_vs_main_xu.json").read_text(encoding="utf-8"))
    assert boot["status"] == "ok"
    assert boot["bootstrap"] == {"n_boot": 4000, "seed": 42, "clustering": "video"}
    assert "macro_3lte" in boot["comparisons"]
    assert "mansy_mtio" in boot["comparisons"]["macro_3lte"]
    for m_metric in ("vp_bitrate_mbps", "bw_waste_upgrade", "qoe_score"):
        assert m_metric in boot["comparisons"]["macro_3lte"]["mansy_mtio"]

    t_recs = [json.loads(l) for l in (tdir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # 5 present methods (oracle_gt, uniform_all_tiles, static, nblend_ugate_chronos3, mansy_mtio) x 4 (3 regimes + macro) = 20
    assert len(t_recs) == 20
    for r in t_recs:
        assert r["test_provenance"] == "unseen_official_holdout"
        assert (tdir / r["cell_relpath"]).is_file()

    # Resume and summary-only work cleanly.
    subprocess.run([*test_cmd, "--resume"], env=env, cwd=REPO_ROOT, check=True)
    t_recs_2 = [json.loads(l) for l in (tdir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(t_recs_2) == 20

    sum_res = subprocess.run(
        [sys.executable, script, "--mode", "test_frozen", "--summary-only", "--run-name", "test_frozen"],
        env=env,
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Bootstrap vs nblend_ugate_chronos3" in sum_res.stdout


def test_val_candidate_cell_paths_nblend_ugate():
    res_root = Path("/tmp/dummy_results")
    for ds in ("xu_pami18", "david_mmsys18", "fan_nossdav17"):
        c3 = b4_ts._candidate_cell_paths(
            res_root=res_root, ds=ds, sp="val", method="nblend_ugate_chronos3"
        )
        assert c3 == [
            res_root
            / "exp_b3_neighbor_blend"
            / "val_cal_gt_b4_savepreds"
            / "cells"
            / f"{ds}__val__chronos3_base__gt_sal__nblend_ugate__main.npz"
        ]
        c2 = b4_ts._candidate_cell_paths(
            res_root=res_root, ds=ds, sp="val", method="nblend_ugate_chronos2"
        )
        assert c2 == [
            res_root
            / "exp_b3_neighbor_blend"
            / "val_cal_gt_b4_savepreds"
            / "cells"
            / f"{ds}__val__chronos2__gt_sal__nblend_ugate__main.npz"
        ]
    assert "nblend_ugate_chronos3" not in b4_ts.VAL_SANITY_METHODS
    assert "nblend_ugate_chronos2" not in b4_ts.VAL_SANITY_METHODS
