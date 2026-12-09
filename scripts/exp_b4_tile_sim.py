#!/usr/bin/env python3
"""Batch 4 pure-CPU CLI for trace-driven 360-degree tiled transmission simulation (`exp_b4_tile_sim`).

Reads ONLY already-frozen stored prediction cells (`pred_xyz_q50`) plus deterministic
baselines (`oracle_gt`, `uniform_all_tiles`, `static`) — ZERO model re-inference and
ZERO torch imports.

Supports:
- `--mode val_sanity`: evaluates already-stored `val` prediction cells across the 3
  piecewise-constant 4G/LTE bandwidth schedules + `macro_3lte`, enforces Sanity Gates S1-S6
  (`sanity_report.json`), and records any absent cells in `skipped_methods.json`.
- `--mode test_frozen`: evaluates stored `test` prediction cells once under the identical
  locked parameters (`params_sha256`), computes video-clustered paired bootstrap 95% CIs
  vs frozen main `nblend_ugate_chronos3` on `xu_pami18/test` (`bootstrap_vs_main_xu.json`),
  and records any missing cells in `skipped_methods.json`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import exp_b2_baselines as b2  # noqa: E402
from vpf.baselines import predict_static  # noqa: E402
from vpf.data import (  # noqa: E402
    DATASETS,
    SplitEntry,
    data_root,
    load_split,
    load_split_windows_with_indices,
    load_trace,
    select_quick_subset,
)
from vpf.io_utils import RunDir, results_root, setup_logging  # noqa: E402
from vpf.metrics import aggregate_horizon_metrics  # noqa: E402
from vpf.neural_baselines import compute_file_sha256  # noqa: E402
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, normalize_xyz  # noqa: E402
from vpf.tile_sim import (  # noqa: E402
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    BW_REGIMES,
    R_FULL_MBPS,
    compute_video_clustered_bootstrap,
    frame_tile_overlap_weights,
    locked_sim_params_dict,
    params_sha256,
    simulate_trace,
    trace_bw_phase,
)

log = logging.getLogger("vpf.exp_b4_tile_sim")

DEFAULT_DATASETS: tuple[str, ...] = ("xu_pami18", "david_mmsys18", "fan_nossdav17")
MAIN_SIM_METHOD: str = "nblend_ugate_chronos3"

VAL_SANITY_METHODS: tuple[str, ...] = (
    "oracle_gt",
    "uniform_all_tiles",
    "static",
    "chronos3_zeroshot",
    "cub360_style",
    "track_pytorch_fair",
    "mansy_mtio",
)

TEST_FROZEN_METHODS: tuple[str, ...] = (
    "oracle_gt",
    "uniform_all_tiles",
    "static",
    "nblend_ugate_chronos3",
    "nblend_ugate_chronos2",
    "chronos3_zeroshot",
    "cub360_style",
    "pos_transformer",
    "pos_lstm",
    "track_pytorch",
    "track_pytorch_fair",
    "mansy_mtio",
)

DETERMINISTIC_METHODS: tuple[str, ...] = ("oracle_gt", "uniform_all_tiles", "static")


def _test_provenance_for(ds: str, sp: str) -> str:
    if sp == "val":
        return "val_sanity"
    if ds == "xu_pami18" and sp == "test":
        return "unseen_official_holdout"
    return "already_seen_2026_12_07"


def _subtask_key(ds: str, sp: str, method: str, bw_regime: str) -> str:
    return f"{ds}__{sp}__{method}__{bw_regime}"


def _candidate_cell_paths(
    *,
    res_root: Path,
    ds: str,
    sp: str,
    method: str,
    extra_cell_dirs: Sequence[Path] = (),
) -> list[Path]:
    cands: list[Path] = []
    if sp == "val":
        rel_map: dict[str, list[Path]] = {
            "nblend_ugate_chronos3": [
                Path("exp_b3_neighbor_blend/val_cal_gt_b4_savepreds/cells")
                / f"{ds}__val__chronos3_base__gt_sal__nblend_ugate__main.npz",
            ],
            "nblend_ugate_chronos2": [
                Path("exp_b3_neighbor_blend/val_cal_gt_b4_savepreds/cells")
                / f"{ds}__val__chronos2__gt_sal__nblend_ugate__main.npz",
            ],
            "chronos3_zeroshot": [
                Path("exp1_zeroshot/val_grid/cells") / f"{ds}__val__chronos3_base__xyz_renorm__m15.npz",
                Path("exp1_zeroshot/xu_val/cells") / f"{ds}__val__chronos3_base__xyz_renorm__m15.npz",
            ],
            "cub360_style": [
                Path("exp_b3_pred_cache/val_preds/cells") / f"{ds}__val__cub360_style__gt_sal.npz",
                Path("exp_b2_baselines/val_cal/cells") / f"{ds}__val__cub360_style__gt_sal.npz",
                Path("exp_b2_baselines/val_cal_xu/cells") / f"{ds}__val__cub360_style__gt_sal.npz",
            ],
            "pos_transformer": [
                Path("exp_b3_pred_cache/val_preds/cells") / f"{ds}__val__pos_transformer__none.npz",
                Path("exp_b2_baselines/val_cal/cells") / f"{ds}__val__pos_transformer__none.npz",
                Path("exp_b2_baselines/val_cal_xu/cells") / f"{ds}__val__pos_transformer__none.npz",
            ],
            "pos_lstm": [
                Path("exp_b3_pred_cache/val_preds/cells") / f"{ds}__val__pos_lstm__none.npz",
                Path("exp_b2_baselines/val_cal/cells") / f"{ds}__val__pos_lstm__none.npz",
                Path("exp_b2_baselines/val_cal_xu/cells") / f"{ds}__val__pos_lstm__none.npz",
            ],
            "track_pytorch": [
                Path("exp_b3_pred_cache/val_preds/cells") / f"{ds}__val__track_pytorch__gt_sal.npz",
                Path("exp_b2_baselines/val_cal/cells") / f"{ds}__val__track_pytorch__gt_sal.npz",
                Path("exp_b2_baselines/val_cal_xu/cells") / f"{ds}__val__track_pytorch__gt_sal.npz",
            ],
            "track_pytorch_fair": [
                Path("exp_b4_track_fair/val_cal/cells") / f"{ds}__val__track_pytorch_fair__gt_sal.npz",
            ],
            "mansy_mtio": [
                Path("exp_b4_mansy_mtio/val_cal/cells") / f"{ds}__val__mansy_mtio__none.npz",
            ],
        }
    else:
        rel_map = {
            "nblend_ugate_chronos3": [
                Path("exp_b3_neighbor_blend/test_frozen_gt/cells")
                / f"{ds}__{sp}__chronos3_base__gt_sal__nblend_ugate__main.npz",
            ],
            "nblend_ugate_chronos2": [
                Path("exp_b3_neighbor_blend/test_frozen_gt/cells")
                / f"{ds}__{sp}__chronos2__gt_sal__nblend_ugate__main.npz",
            ],
            "chronos3_zeroshot": [
                Path("exp_b3_neighbor_blend/test_frozen_gt/cells")
                / f"{ds}__{sp}__chronos3_base__gt_sal__nblend_ugate__ablate_no_neighbor.npz",
                Path("exp1_zeroshot/test_frozen/cells") / f"{ds}__{sp}__chronos3_base__xyz_renorm__m15.npz",
                Path("exp1_zeroshot/xu_test/cells") / f"{ds}__{sp}__chronos3_base__xyz_renorm__m15.npz",
            ],
            "cub360_style": [
                Path("exp_b2_baselines/test_frozen/cells") / f"{ds}__{sp}__cub360_style__gt_sal.npz",
                Path("exp_b2_baselines/test_frozen_xu/cells") / f"{ds}__{sp}__cub360_style__gt_sal.npz",
            ],
            "pos_transformer": [
                Path("exp_b2_baselines/test_frozen/cells") / f"{ds}__{sp}__pos_transformer__none.npz",
                Path("exp_b2_baselines/test_frozen_xu/cells") / f"{ds}__{sp}__pos_transformer__none.npz",
            ],
            "pos_lstm": [
                Path("exp_b2_baselines/test_frozen/cells") / f"{ds}__{sp}__pos_lstm__none.npz",
                Path("exp_b2_baselines/test_frozen_xu/cells") / f"{ds}__{sp}__pos_lstm__none.npz",
            ],
            "track_pytorch": [
                Path("exp_b2_baselines/test_frozen/cells") / f"{ds}__{sp}__track_pytorch__gt_sal.npz",
                Path("exp_b2_baselines/test_frozen_xu/cells") / f"{ds}__{sp}__track_pytorch__gt_sal.npz",
            ],
            "track_pytorch_fair": [
                Path("exp_b4_track_fair/test_frozen/cells") / f"{ds}__{sp}__track_pytorch_fair__gt_sal.npz",
            ],
            "mansy_mtio": [
                Path("exp_b4_mansy_mtio/test_frozen/cells") / f"{ds}__{sp}__mansy_mtio__none.npz",
            ],
        }

    rels = rel_map.get(method, [])
    for r in rels:
        cands.append(res_root / r)
    for extra_dir in extra_cell_dirs:
        for r in rels:
            cands.append(extra_dir / r.name)
    return cands


def _exp0_static_candidates(res_root: Path, ds: str, sp: str, extra_dirs: Sequence[Path] = ()) -> list[Path]:
    rels = [
        Path("exp0_baselines/main/cells") / f"{ds}__{sp}__static.npz",
        Path("exp0_baselines/xu_pami18/cells") / f"{ds}__{sp}__static.npz",
    ]
    out = [res_root / r for r in rels]
    for d in extra_dirs:
        out.append(d / f"{ds}__{sp}__static.npz")
    return out


def _load_stored_pred_cell(
    *,
    res_root: Path,
    ds: str,
    sp: str,
    method: str,
    expected_vids: Sequence[str],
    expected_usrs: Sequence[str],
    expected_orig_idx: np.ndarray,
    allow_quick_subset: bool,
    extra_cell_dirs: Sequence[Path] = (),
) -> tuple[np.ndarray | None, dict[str, Any]]:
    candidates = _candidate_cell_paths(
        res_root=res_root, ds=ds, sp=sp, method=method, extra_cell_dirs=extra_cell_dirs
    )
    if not candidates:
        return None, {
            "dataset": ds,
            "split": sp,
            "method": method,
            "reason": "unknown_method_no_candidate_paths",
            "searched_paths": [],
        }

    missing_pred_paths: list[str] = []
    for path in candidates:
        if not path.is_file():
            continue
        with np.load(path) as d:
            if "pred_xyz_q50" not in d:
                missing_pred_paths.append(str(path))
                continue
            for req in ("origin_video_ids", "origin_user_ids", "origin_indices"):
                if req not in d:
                    raise KeyError(f"Stored cell {path} missing required field {req!r}")
            c_vids = [str(v) for v in d["origin_video_ids"].tolist()]
            c_usrs = [str(u) for u in d["origin_user_ids"].tolist()]
            c_orig = np.asarray(d["origin_indices"], dtype=np.int64)

            exact = (
                len(c_vids) == len(expected_vids)
                and c_vids == list(expected_vids)
                and c_usrs == list(expected_usrs)
                and np.array_equal(c_orig, expected_orig_idx)
            )
            if exact:
                sel_idx = None
            elif allow_quick_subset and len(c_vids) >= len(expected_vids):
                lookup = {(v, u, int(o)): i for i, (v, u, o) in enumerate(zip(c_vids, c_usrs, c_orig.tolist()))}
                try:
                    sel_idx = np.array(
                        [
                            lookup[(str(v), str(u), int(o))]
                            for v, u, o in zip(expected_vids, expected_usrs, expected_orig_idx.tolist())
                        ],
                        dtype=np.int64,
                    )
                except KeyError as err:
                    raise AssertionError(f"Quick subset origin {err} missing from {path}") from err
            else:
                raise AssertionError(
                    f"Origin alignment mismatch in {path}: cell={len(c_vids)} vs expected={len(expected_vids)}"
                )

            raw_xyz = np.asarray(d["pred_xyz_q50"], dtype=np.float64)
            if sel_idx is not None:
                raw_xyz = raw_xyz[sel_idx]
            if not np.all(np.isfinite(raw_xyz)):
                raise ValueError(f"Non-finite pred_xyz_q50 in {path}")
            if float(np.min(np.linalg.norm(raw_xyz, axis=-1))) < 1e-6:
                raise ValueError(f"Degenerate zero-norm vector in pred_xyz_q50 in {path}")
            pred_xyz = normalize_xyz(raw_xyz)
            max_norm_err = float(np.max(np.abs(np.linalg.norm(pred_xyz, axis=-1) - 1.0)))
            if max_norm_err >= 1e-6:
                raise ValueError(f"Unit-norm error {max_norm_err:.3e} >= 1e-6 in {path}")

            return pred_xyz, {
                "source_cell_path": str(path),
                "source_cell_sha256": compute_file_sha256(path),
                "aligned_exact": bool(exact),
                "alignment_checked": True,
                "max_norm_err": max_norm_err,
            }

    reason = (
        "cell_lacks_pred_xyz_q50"
        if missing_pred_paths
        else "missing_cell_file"
    )
    return None, {
        "dataset": ds,
        "split": sp,
        "method": method,
        "reason": reason,
        "searched_paths": [str(p) for p in candidates],
        "cells_lacking_pred_xyz_q50": missing_pred_paths,
    }


def _evaluate_sanity_gates(
    *,
    records: Sequence[Mapping[str, Any]],
    alignment_reports: Sequence[Mapping[str, Any]],
    static_crosschecks: Sequence[Mapping[str, Any]],
    require_exp0_check: bool,
) -> dict[str, Any]:
    # S1: Zero NaN/Inf across all segments, traces, and summary metrics.
    s1_ok = True
    s1_bad: list[str] = []
    for r in records:
        try:
            b2._check_finite_record(r)
        except ValueError:
            s1_ok = False
            s1_bad.append(str(r.get("key")))
        for arr_key in ("trace_vp_bitrate_mbps", "trace_bw_waste_upgrade", "trace_qoe_score"):
            vals = r.get(arr_key, [])
            if not vals or any(not math.isfinite(float(x)) for x in vals):
                s1_ok = False
                s1_bad.append(f"{r.get('key')}:{arr_key}")

    # S2: Exact byte conservation (< 1e-9 Mb).
    max_byte_err = max(
        (float(r["byte_conservation_max_err_mb"]) for r in records if r.get("bw_regime") != "macro_3lte"),
        default=0.0,
    )
    s2_ok = bool(records) and (max_byte_err < 1e-9)

    # S3: oracle_gt achieves highest vp_bitrate_mbps and bw_waste_upgrade == 0.0 on every (ds, sp, bw_regime).
    s3_ok = True
    s3_details: dict[str, Any] = {}
    by_slice: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for r in records:
        if r.get("bw_regime") == "macro_3lte":
            continue
        by_slice.setdefault((str(r["dataset"]), str(r["split"]), str(r["bw_regime"])), []).append(r)
    for slice_key, rows in sorted(by_slice.items()):
        by_m = {str(r["method"]): r for r in rows}
        orc = by_m.get("oracle_gt")
        if orc is None:
            s3_ok = False
            s3_details["::".join(slice_key)] = {"passed": False, "reason": "missing_oracle_gt"}
            continue
        orc_br = float(orc["vp_bitrate_mbps"])
        orc_up = float(orc["bw_waste_upgrade"])
        max_br = max(float(r["vp_bitrate_mbps"]) for r in rows)
        is_best = orc_br + 1e-12 >= max_br
        zero_up = abs(orc_up) <= 1e-12
        passed = bool(is_best and zero_up)
        if not passed:
            s3_ok = False
        s3_details["::".join(slice_key)] = {
            "oracle_vp_bitrate_mbps": orc_br,
            "max_vp_bitrate_mbps": max_br,
            "oracle_bw_waste_upgrade": orc_up,
            "passed": passed,
        }

    # S4: Monotonicity across bandwidth regimes (low < med < high) on vp_bitrate_mbps for oracle_gt and uniform_all_tiles.
    s4_ok = True
    s4_details: dict[str, Any] = {}
    by_dm: dict[tuple[str, str, str], dict[str, float]] = {}
    for r in records:
        reg = str(r["bw_regime"])
        if reg in BW_REGIMES:
            by_dm.setdefault((str(r["dataset"]), str(r["split"]), str(r["method"])), {})[reg] = float(
                r["vp_bitrate_mbps"]
            )
    for (ds, sp, mname), reg_map in sorted(by_dm.items()):
        if mname not in ("oracle_gt", "uniform_all_tiles"):
            continue
        if all(reg in reg_map for reg in BW_REGIMES):
            low, med, high = reg_map["bw_low_lte"], reg_map["bw_med_lte"], reg_map["bw_high_lte"]
            mono = bool(low < med < high)
        else:
            low, med, high = 0.0, 0.0, 0.0
            mono = False
        if not mono:
            s4_ok = False
        s4_details[f"{ds}::{sp}::{mname}"] = {
            "bw_low_lte": low,
            "bw_med_lte": med,
            "bw_high_lte": high,
            "passed": mono,
        }
    if not s4_details:
        s4_ok = False

    # S5: Range invariants.
    s5_ok = bool(records)
    s5_bad: list[str] = []
    r_min, r_max = float(R_FULL_MBPS[0]), float(R_FULL_MBPS[-1])
    for r in records:
        wt = float(r["bw_waste_total"])
        wu = float(r["bw_waste_upgrade"])
        sr = float(r["stall_ratio"])
        br = float(r["vp_bitrate_mbps"])
        ok_r = (
            (0.0 <= wt <= 1.0)
            and (0.0 <= wu <= 1.0)
            and (sr >= 0.0)
            and (r_min - 1e-9 <= br <= r_max + 1e-9)
        )
        if not ok_r:
            s5_ok = False
            s5_bad.append(str(r.get("key")))

    # S6: Alignment + static vs exp0_baselines cross-check (< 1e-9 rad).
    s6_align_ok = all(bool(a.get("alignment_checked", False)) for a in alignment_reports)
    s6_static_ok = True
    for sc in static_crosschecks:
        if sc.get("exp0_found"):
            if float(sc["max_diff_rad"]) >= 1e-9:
                s6_static_ok = False
        elif require_exp0_check:
            s6_static_ok = False
    s6_ok = bool(s6_align_ok and s6_static_ok)

    all_passed = bool(s1_ok and s2_ok and s3_ok and s4_ok and s5_ok and s6_ok)
    return {
        "S1_finite_metrics": {"passed": s1_ok, "bad_entries": s1_bad},
        "S2_byte_conservation": {"passed": s2_ok, "max_err_mb": max_byte_err},
        "S3_oracle_upper_bound_zero_upgrade_waste": {"passed": s3_ok, "details": s3_details},
        "S4_bandwidth_monotonicity": {"passed": s4_ok, "details": s4_details},
        "S5_metric_ranges": {"passed": s5_ok, "bad_entries": s5_bad},
        "S6_origin_alignment_and_static_exp0": {
            "passed": s6_ok,
            "alignment_reports": list(alignment_reports),
            "static_crosschecks": list(static_crosschecks),
        },
        "all_passed": all_passed,
    }


def _format_tile_sim_summary(records: Sequence[Mapping[str, Any]]) -> str:
    headers = [
        "dataset",
        "method",
        "regime",
        "vp_br",
        "vp_logq",
        "w_tot",
        "w_up",
        "stall",
        "vp_var",
        "sp_std",
        "qoe",
    ]
    rows: list[list[str]] = []
    for r in records:
        rows.append(
            [
                f"{r['dataset']}/{r['split']}",
                str(r["method"]),
                str(r["bw_regime"]),
                f"{r['vp_bitrate_mbps']:.3f}",
                f"{r['vp_log_q']:.4f}",
                f"{r['bw_waste_total']:.4f}",
                f"{r['bw_waste_upgrade']:.4f}",
                f"{r['stall_ratio']:.4f}",
                f"{r['vp_var_mbps']:.3f}",
                f"{r['vp_spatial_std_mbps']:.3f}",
                f"{r['qoe_score']:.3f}",
            ]
        )
    return b2._format_table(headers, rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Batch 4 tile-based 360-degree transmission simulation.")
    parser.add_argument("--mode", choices=["val_sanity", "test_frozen"], default="val_sanity")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets (default: xu_pami18,david_mmsys18,fan_nossdav17).")
    parser.add_argument("--splits", nargs="+", default=None, help="Splits (validated against --mode).")
    parser.add_argument("--methods", nargs="+", default=None, help="Override method list.")
    parser.add_argument(
        "--extra-cell-dirs",
        nargs="+",
        default=None,
        help="Optional extra cell directories searched after canonical results_dir paths.",
    )
    parser.add_argument("--require-exp0-check", action="store_true", help="Fail S6 if exp0_baselines static cell is absent.")
    parser.add_argument("--quick", action="store_true", help="Quick subset (2 videos x 5 users; allowed on val_sanity only).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = DEFAULT_PROTOCOL
    res_root = (args.results_dir or results_root()).expanduser()

    if args.summary_only:
        run_name = args.run_name or ("quick_sanity" if args.quick else args.mode)
        run = RunDir("exp_b4_tile_sim", run_name, root=res_root)
        records = run.read_metrics()
        if not records:
            raise FileNotFoundError(f"No metrics found in {run.metrics_file}")
        for r in records:
            b2._check_finite_record(r)
        macro_rows = [r for r in records if r.get("bw_regime") == "macro_3lte"]
        print(_format_tile_sim_summary(macro_rows or records))
        boot_path = run.path / "bootstrap_vs_main_xu.json"
        if boot_path.is_file():
            boot = json.loads(boot_path.read_text(encoding="utf-8"))
            print(f"\nBootstrap vs {MAIN_SIM_METHOD} (xu_pami18/test): status={boot.get('status')}")
        return 0

    explicit_splits = b2._parse_tokens(args.splits, ()) if args.splits else None
    if args.mode == "val_sanity":
        if explicit_splits is not None and any(sp != "val" for sp in explicit_splits):
            raise ValueError(f"--mode val_sanity hard-locks splits=('val',); got {explicit_splits}")
        active_splits = ("val",)
        default_methods = VAL_SANITY_METHODS
        run_name = args.run_name or ("quick_sanity" if args.quick else "val_sanity")
    else:
        if args.quick:
            raise ValueError("--quick is forbidden in --mode test_frozen")
        if explicit_splits is not None and any(sp not in ("test", "test_4vid") for sp in explicit_splits):
            raise ValueError(f"--mode test_frozen allows only test/test_4vid; got {explicit_splits}")
        active_splits = ("test",) if explicit_splits is None else explicit_splits
        default_methods = TEST_FROZEN_METHODS
        run_name = args.run_name or "test_frozen"

    datasets = b2._parse_tokens(args.datasets, DEFAULT_DATASETS)
    for ds in datasets:
        if ds not in DATASETS:
            raise ValueError(f"Unknown dataset {ds!r}; choose from {sorted(DATASETS)}")
    methods = b2._parse_tokens(args.methods, default_methods)
    extra_dirs = [Path(p).expanduser() for p in b2._parse_tokens(args.extra_cell_dirs, ())]

    vpf_data_dir = (args.data_dir or data_root()).expanduser()
    run = RunDir("exp_b4_tile_sim", run_name, root=res_root)
    setup_logging(run.path / "log.txt")

    locked_params = locked_sim_params_dict()
    locked_sha = params_sha256()
    config_payload = {
        "protocol": dataclasses.asdict(cfg),
        "mode": args.mode,
        "quick": bool(args.quick),
        "params_sha256": locked_sha,
        "sim_params": locked_params,
        "datasets": list(datasets),
        "splits": list(active_splits),
        "methods": list(methods),
    }
    run.write_config(
        config_payload,
        resume=args.resume,
        ignore_keys=("datasets", "splits", "methods"),
    )

    done = run.done_keys() if args.resume else set()
    skipped_entries: list[dict[str, Any]] = []
    alignment_reports: list[dict[str, Any]] = []
    static_crosschecks: list[dict[str, Any]] = []

    for ds in datasets:
        for sp in active_splits:
            entries = load_split(ds, sp, root=vpf_data_dir)
            if args.quick:
                entries = select_quick_subset(entries, max_videos=2, max_users=5)

            hist_5, gt_5, win_vids, win_usrs, win_orig = load_split_windows_with_indices(
                ds, entries, m_history=cfg.M_HISTORY_DEFAULT, horizon=cfg.HORIZON_STEPS, root=vpf_data_dir, cfg=cfg
            )
            if hist_5.shape[0] == 0:
                raise RuntimeError(f"Split {ds}/{sp} yielded zero valid origins")

            # Load full ground-truth trace trajectories and precompute FoV tile weights once per trace.
            trace_gt_xyz: list[np.ndarray] = []
            trace_gt_weights: list[np.ndarray] = []
            trace_slices: list[tuple[int, int]] = []
            trace_phases: list[int] = []
            cursor = 0
            for entry in entries:
                _, full_xyz = load_trace(ds, entry.video_id, entry.user_id, root=vpf_data_dir, cfg=cfg, validate=True)
                full_u = normalize_xyz(full_xyz)
                trace_gt_xyz.append(full_u)
                trace_gt_weights.append(
                    frame_tile_overlap_weights(
                        full_u,
                        h_fov_deg=cfg.FOV_HORIZONTAL_DEG,
                        v_fov_deg=cfg.FOV_VERTICAL_DEG,
                        rows=cfg.TILE_ROWS,
                        cols=cfg.TILE_COLS,
                        n_quad=cfg.FOV_QUADRATURE_POINTS,
                    )
                )
                n_ori = entry.n_origins
                trace_slices.append((cursor, cursor + n_ori))
                trace_phases.append(trace_bw_phase(ds, entry.video_id, entry.user_id))
                cursor += n_ori

            trace_vids_arr = np.asarray([e.video_id for e in entries], dtype=str)
            trace_usrs_arr = np.asarray([e.user_id for e in entries], dtype=str)

            # Static cross-check vs exp0_baselines (S6).
            static_pred_all = predict_static(hist_5, horizon=cfg.HORIZON_STEPS)
            static_agg = aggregate_horizon_metrics(
                static_pred_all, gt_5, video_ids=win_vids, user_ids=win_usrs, cfg=cfg
            )
            static_tr_f32 = np.asarray(static_agg["arrays"]["trace_ortho_rad_mean"], dtype=np.float32)
            static_tr_map = {
                (str(v), str(u)): static_tr_f32[i]
                for i, (v, u) in enumerate(
                    zip(static_agg["arrays"]["trace_video_ids"].tolist(), static_agg["arrays"]["trace_user_ids"].tolist())
                )
            }
            exp0_found_path: Path | None = None
            for cand in _exp0_static_candidates(res_root, ds, sp, extra_dirs):
                if cand.is_file():
                    exp0_found_path = cand
                    break
            if exp0_found_path is not None:
                with np.load(exp0_found_path) as d0:
                    e0_tr = np.asarray(d0["trace_ortho_rad_mean"], dtype=np.float32)
                    e0_vids = [str(v) for v in d0["trace_video_ids"].tolist()]
                    e0_usrs = [str(u) for u in d0["trace_user_ids"].tolist()]
                e0_map = {(v, u): e0_tr[i] for i, (v, u) in enumerate(zip(e0_vids, e0_usrs))}
                diffs = [
                    float(np.max(np.abs(static_tr_map[(e.video_id, e.user_id)] - e0_map[(e.video_id, e.user_id)])))
                    for e in entries
                ]
                max_diff = max(diffs) if diffs else 0.0
                static_crosschecks.append(
                    {
                        "dataset": ds,
                        "split": sp,
                        "exp0_found": True,
                        "exp0_cell_path": str(exp0_found_path),
                        "max_diff_rad": max_diff,
                        "passed": bool(max_diff < 1e-9),
                    }
                )
            else:
                static_crosschecks.append(
                    {
                        "dataset": ds,
                        "split": sp,
                        "exp0_found": False,
                        "exp0_cell_path": None,
                        "max_diff_rad": None,
                        "passed": not bool(args.require_exp0_check),
                    }
                )

            for method in methods:
                planned_method_keys = [_subtask_key(ds, sp, method, r) for r in (*BW_REGIMES, "macro_3lte")]
                if all(k in done for k in planned_method_keys):
                    log.info("Skipping completed tile_sim method %s/%s/%s", ds, sp, method)
                    continue

                if method in DETERMINISTIC_METHODS:
                    sim_mode = "oracle_gt" if method == "oracle_gt" else ("uniform_all_tiles" if method == "uniform_all_tiles" else "pred")
                    pred_all = static_pred_all if method == "static" else None
                    cell_meta: dict[str, Any] = {
                        "source_cell_path": None,
                        "source_cell_sha256": None,
                        "aligned_exact": True,
                        "alignment_checked": True,
                    }
                else:
                    sim_mode = "pred"
                    pred_all, cell_meta = _load_stored_pred_cell(
                        res_root=res_root,
                        ds=ds,
                        sp=sp,
                        method=method,
                        expected_vids=win_vids,
                        expected_usrs=win_usrs,
                        expected_orig_idx=win_orig,
                        allow_quick_subset=bool(args.quick),
                        extra_cell_dirs=extra_dirs,
                    )
                    if pred_all is None:
                        log.warning(
                            "Skipping %s/%s/%s (%s): searched %s",
                            ds,
                            sp,
                            method,
                            cell_meta.get("reason"),
                            cell_meta.get("searched_paths"),
                        )
                        skipped_entries.append(cell_meta)
                        continue

                alignment_reports.append(
                    {
                        "dataset": ds,
                        "split": sp,
                        "method": method,
                        **cell_meta,
                    }
                )

                # Per-trace FoV overlap cache shared across the 3 bandwidth regimes.
                pred_trace_caches: list[dict[tuple[int, int], np.ndarray]] = [{} for _ in entries]
                regime_trace_results: dict[str, dict[str, np.ndarray]] = {}
                prov = _test_provenance_for(ds, sp)

                for bw_regime in BW_REGIMES:
                    t0 = time.perf_counter()
                    n_tr = len(entries)
                    arr_vp_br = np.empty(n_tr, dtype=np.float64)
                    arr_vp_log = np.empty(n_tr, dtype=np.float64)
                    arr_w_tot = np.empty(n_tr, dtype=np.float64)
                    arr_w_up = np.empty(n_tr, dtype=np.float64)
                    arr_stall = np.empty(n_tr, dtype=np.float64)
                    arr_vp_var = np.empty(n_tr, dtype=np.float64)
                    arr_sp_std = np.empty(n_tr, dtype=np.float64)
                    arr_qoe = np.empty(n_tr, dtype=np.float64)
                    arr_n_seg = np.empty(n_tr, dtype=np.int64)
                    arr_alloc = np.empty(n_tr, dtype=np.float64)
                    arr_dl = np.empty(n_tr, dtype=np.float64)
                    max_byte_err = 0.0
                    min_h_idx = 10_000
                    max_h_idx = -1

                    for tr_i, entry in enumerate(entries):
                        s_i, e_i = trace_slices[tr_i]
                        tr_pred = None if pred_all is None else pred_all[s_i:e_i]
                        sim_out = simulate_trace(
                            gt_xyz=trace_gt_xyz[tr_i],
                            origin_start=entry.origin_start,
                            origin_end_exclusive=entry.origin_end_exclusive,
                            bw_regime=bw_regime,
                            phase_sec=trace_phases[tr_i],
                            mode=sim_mode,
                            pred_xyz=tr_pred,
                            gt_tile_weights=trace_gt_weights[tr_i],
                            pred_tile_cache=pred_trace_caches[tr_i],
                            cfg=cfg,
                        )
                        arr_vp_br[tr_i] = sim_out["vp_bitrate_mbps"]
                        arr_vp_log[tr_i] = sim_out["vp_log_q"]
                        arr_w_tot[tr_i] = sim_out["bw_waste_total"]
                        arr_w_up[tr_i] = sim_out["bw_waste_upgrade"]
                        arr_stall[tr_i] = sim_out["stall_ratio"]
                        arr_vp_var[tr_i] = sim_out["vp_var_mbps"]
                        arr_sp_std[tr_i] = sim_out["vp_spatial_std_mbps"]
                        arr_qoe[tr_i] = sim_out["qoe_score"]
                        arr_n_seg[tr_i] = sim_out["n_segments"]
                        arr_alloc[tr_i] = sim_out["allocated_mb"]
                        arr_dl[tr_i] = sim_out["downloaded_mb"]
                        max_byte_err = max(max_byte_err, float(sim_out["byte_conservation_err_mb"]))
                        min_h_idx = min(min_h_idx, int(sim_out["min_h_idx"]))
                        max_h_idx = max(max_h_idx, int(sim_out["max_h_idx"]))

                    trace_bundle = {
                        "trace_vp_bitrate_mbps": arr_vp_br,
                        "trace_vp_log_q": arr_vp_log,
                        "trace_bw_waste_total": arr_w_tot,
                        "trace_bw_waste_upgrade": arr_w_up,
                        "trace_stall_ratio": arr_stall,
                        "trace_vp_var_mbps": arr_vp_var,
                        "trace_vp_spatial_std_mbps": arr_sp_std,
                        "trace_qoe_score": arr_qoe,
                        "trace_n_segments": arr_n_seg,
                        "trace_allocated_mb": arr_alloc,
                        "trace_downloaded_mb": arr_dl,
                        "trace_video_ids": trace_vids_arr,
                        "trace_user_ids": trace_usrs_arr,
                    }
                    regime_trace_results[bw_regime] = trace_bundle

                    key = _subtask_key(ds, sp, method, bw_regime)
                    if key not in done:
                        cell_path = run.save_arrays(key, **trace_bundle)
                        rec = {
                            "key": key,
                            "dataset": ds,
                            "split": sp,
                            "method": method,
                            "bw_regime": bw_regime,
                            "test_provenance": prov,
                            "params_sha256": locked_sha,
                            "cell_relpath": str(cell_path.relative_to(run.path)),
                            "source_cell_path": cell_meta.get("source_cell_path"),
                            "source_cell_sha256": cell_meta.get("source_cell_sha256"),
                            "n_videos": len({e.video_id for e in entries}),
                            "n_users": len({e.user_id for e in entries}),
                            "n_traces": n_tr,
                            "n_segments_total": int(np.sum(arr_n_seg)),
                            "vp_bitrate_mbps": float(np.mean(arr_vp_br)),
                            "vp_log_q": float(np.mean(arr_vp_log)),
                            "bw_waste_total": float(np.mean(arr_w_tot)),
                            "bw_waste_upgrade": float(np.mean(arr_w_up)),
                            "stall_ratio": float(np.mean(arr_stall)),
                            "vp_var_mbps": float(np.mean(arr_vp_var)),
                            "vp_spatial_std_mbps": float(np.mean(arr_sp_std)),
                            "qoe_score": float(np.mean(arr_qoe)),
                            "byte_conservation_max_err_mb": max_byte_err,
                            "min_h_idx": min_h_idx,
                            "max_h_idx": max_h_idx,
                            "trace_vp_bitrate_mbps": arr_vp_br.tolist(),
                            "trace_bw_waste_upgrade": arr_w_up.tolist(),
                            "trace_qoe_score": arr_qoe.tolist(),
                            "elapsed_sec": round(time.perf_counter() - t0, 4),
                        }
                        b2._check_finite_record(rec)
                        run.append_metrics(rec)

                # Macro-average over the 3 bandwidth regimes.
                macro_key = _subtask_key(ds, sp, method, "macro_3lte")
                if macro_key not in done:
                    macro_bundle: dict[str, np.ndarray] = {
                        "trace_video_ids": trace_vids_arr,
                        "trace_user_ids": trace_usrs_arr,
                    }
                    for field in (
                        "trace_vp_bitrate_mbps",
                        "trace_vp_log_q",
                        "trace_bw_waste_total",
                        "trace_bw_waste_upgrade",
                        "trace_stall_ratio",
                        "trace_vp_var_mbps",
                        "trace_vp_spatial_std_mbps",
                        "trace_qoe_score",
                    ):
                        macro_bundle[field] = np.mean(
                            np.stack([regime_trace_results[reg][field] for reg in BW_REGIMES], axis=0),
                            axis=0,
                        )
                    cell_path = run.save_arrays(macro_key, **macro_bundle)
                    macro_rec = {
                        "key": macro_key,
                        "dataset": ds,
                        "split": sp,
                        "method": method,
                        "bw_regime": "macro_3lte",
                        "test_provenance": prov,
                        "params_sha256": locked_sha,
                        "cell_relpath": str(cell_path.relative_to(run.path)),
                        "source_cell_path": cell_meta.get("source_cell_path"),
                        "source_cell_sha256": cell_meta.get("source_cell_sha256"),
                        "n_videos": len({e.video_id for e in entries}),
                        "n_users": len({e.user_id for e in entries}),
                        "n_traces": len(entries),
                        "vp_bitrate_mbps": float(np.mean(macro_bundle["trace_vp_bitrate_mbps"])),
                        "vp_log_q": float(np.mean(macro_bundle["trace_vp_log_q"])),
                        "bw_waste_total": float(np.mean(macro_bundle["trace_bw_waste_total"])),
                        "bw_waste_upgrade": float(np.mean(macro_bundle["trace_bw_waste_upgrade"])),
                        "stall_ratio": float(np.mean(macro_bundle["trace_stall_ratio"])),
                        "vp_var_mbps": float(np.mean(macro_bundle["trace_vp_var_mbps"])),
                        "vp_spatial_std_mbps": float(np.mean(macro_bundle["trace_vp_spatial_std_mbps"])),
                        "qoe_score": float(np.mean(macro_bundle["trace_qoe_score"])),
                        "trace_vp_bitrate_mbps": macro_bundle["trace_vp_bitrate_mbps"].tolist(),
                        "trace_bw_waste_upgrade": macro_bundle["trace_bw_waste_upgrade"].tolist(),
                        "trace_qoe_score": macro_bundle["trace_qoe_score"].tolist(),
                    }
                    b2._check_finite_record(macro_rec)
                    run.append_metrics(macro_rec)
                    log.info(
                        "Finished %s/%s/%s (macro_3lte) | vp_br=%.3f w_up=%.4f stall=%.4f qoe=%.3f",
                        ds,
                        sp,
                        method,
                        macro_rec["vp_bitrate_mbps"],
                        macro_rec["bw_waste_upgrade"],
                        macro_rec["stall_ratio"],
                        macro_rec["qoe_score"],
                    )

    skipped_payload = {
        "schema_version": "b4.tile_sim.skipped.v1",
        "mode": args.mode,
        "n_skipped": len(skipped_entries),
        "skipped": skipped_entries,
    }
    b2._atomic_write_json(run.path / "skipped_methods.json", skipped_payload)

    all_records = run.read_metrics()
    if args.mode == "val_sanity":
        sanity_report = _evaluate_sanity_gates(
            records=all_records,
            alignment_reports=alignment_reports,
            static_crosschecks=static_crosschecks,
            require_exp0_check=bool(args.require_exp0_check),
        )
        b2._atomic_write_json(run.path / "sanity_report.json", sanity_report)
        macro_rows = [r for r in all_records if r.get("bw_regime") == "macro_3lte"]
        print(_format_tile_sim_summary(macro_rows or all_records))
        print(f"\nSanity Gates (all_passed={sanity_report['all_passed']}):")
        for gname, gval in sanity_report.items():
            if isinstance(gval, Mapping):
                print(f"  - {gname}: passed={gval.get('passed')}")
        if not sanity_report["all_passed"]:
            raise RuntimeError("Tile simulation val sanity gates S1-S6 FAILED")
        run.mark_done(
            {
                "n_rows": len(all_records),
                "n_skipped": len(skipped_entries),
                "params_sha256": locked_sha,
                "sanity_all_passed": sanity_report["all_passed"],
            }
        )
        return 0

    # Test mode: paired video-clustered bootstrap on xu_pami18/test vs frozen main nblend_ugate_chronos3.
    xu_rows = [
        r
        for r in all_records
        if r.get("dataset") == "xu_pami18" and r.get("split") == "test"
    ]
    boot_report: dict[str, Any] = {
        "schema_version": "b4.tile_sim.bootstrap.v1",
        "dataset": "xu_pami18",
        "split": "test",
        "main_method": MAIN_SIM_METHOD,
        "params_sha256": locked_sha,
        "bootstrap": {"n_boot": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "clustering": "video"},
        "comparisons": {},
    }
    xu_by_mr = {(str(r["method"]), str(r["bw_regime"])): r for r in xu_rows}
    if any(m == MAIN_SIM_METHOD for m, _ in xu_by_mr):
        boot_report["status"] = "ok"
        eval_methods = sorted({m for m, _ in xu_by_mr if m != MAIN_SIM_METHOD})
        for reg in (*BW_REGIMES, "macro_3lte"):
            main_rec = xu_by_mr.get((MAIN_SIM_METHOD, reg))
            if main_rec is None:
                continue
            with np.load(run.path / str(main_rec["cell_relpath"])) as md:
                main_vids = [str(v) for v in md["trace_video_ids"].tolist()]
                main_uids = [str(u) for u in md["trace_user_ids"].tolist()]
                main_arrays = {
                    "vp_bitrate_mbps": np.asarray(md["trace_vp_bitrate_mbps"], dtype=np.float64),
                    "bw_waste_upgrade": np.asarray(md["trace_bw_waste_upgrade"], dtype=np.float64),
                    "qoe_score": np.asarray(md["trace_qoe_score"], dtype=np.float64),
                }
            reg_comp: dict[str, Any] = {}
            for mname in eval_methods:
                m_rec = xu_by_mr.get((mname, reg))
                if m_rec is None:
                    continue
                with np.load(run.path / str(m_rec["cell_relpath"])) as kd:
                    m_vids = [str(v) for v in kd["trace_video_ids"].tolist()]
                    m_uids = [str(u) for u in kd["trace_user_ids"].tolist()]
                    m_comp: dict[str, Any] = {}
                    for metric_name, arr_key in (
                        ("vp_bitrate_mbps", "trace_vp_bitrate_mbps"),
                        ("bw_waste_upgrade", "trace_bw_waste_upgrade"),
                        ("qoe_score", "trace_qoe_score"),
                    ):
                        m_comp[metric_name] = compute_video_clustered_bootstrap(
                            method_vals=np.asarray(kd[arr_key], dtype=np.float64),
                            method_vids=m_vids,
                            method_uids=m_uids,
                            main_vals=main_arrays[metric_name],
                            main_vids=main_vids,
                            main_uids=main_uids,
                            n_boot=BOOTSTRAP_SAMPLES,
                            seed=BOOTSTRAP_SEED,
                        )
                    reg_comp[mname] = m_comp
            boot_report["comparisons"][reg] = reg_comp
    else:
        boot_report["status"] = "skipped_missing_main"
        log.warning("Bootstrap vs %s skipped on xu_pami18/test (main cell not present)", MAIN_SIM_METHOD)

    b2._atomic_write_json(run.path / "bootstrap_vs_main_xu.json", boot_report)
    run.mark_done(
        {
            "n_rows": len(all_records),
            "n_skipped": len(skipped_entries),
            "params_sha256": locked_sha,
            "bootstrap_status": boot_report["status"],
        }
    )
    macro_rows = [r for r in all_records if r.get("bw_regime") == "macro_3lte"]
    print(_format_tile_sim_summary(macro_rows or all_records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
