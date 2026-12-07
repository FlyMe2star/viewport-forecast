#!/usr/bin/env python3
"""Unified Step 2 CLI for extended mandatory baselines (CPU + GPU) under RunDir contract.

Supports:
- Baseline #3: `hselect_{chronos3_base,chronos2,static}` (horizon-wise selection)
- Baseline #4: `cub360_style` (damped geodesic own-motion + spherical cross-user KNN)
- Baseline #5: `track_pytorch` (PyTorch port of dual-stream LSTM baseline on 2048-pt maps)
- Baseline #6: `pos_lstm`, `pos_transformer` (trained pure-position neural models)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from vpf.baselines import predict_linear_ls, predict_static
from vpf.baselines_ext import (
    CUB360_M_LR,
    HSELECT_BACKBONES,
    HSELECT_METHODS,
    apply_horizon_select,
    build_cub360_reference_pool,
    calibrate_cub360_pooled_diagnostic,
    calibrate_cub360_val,
    calibrate_horizon_select_pooled_diagnostic,
    calibrate_horizon_select_val,
    predict_cub360_style,
    probe_cub360_latency_bs1,
    probe_horizon_select_latency_bs1,
)
from vpf.data import (
    DATASETS,
    DAVID_V_TEST_4VID,
    PRIMARY_DATASETS,
    SplitEntry,
    data_root,
    dataset_dir,
    load_split,
    load_split_windows_with_indices,
    select_quick_subset,
)
from vpf.io_utils import RunDir, _jsonable, fmt_seconds, git_commit, results_root, setup_logging
from vpf.metrics import aggregate_horizon_metrics, fibonacci_sphere, orthodromic_distance_rad
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, normalize_xyz
from vpf.saliency import (
    extract_spherical_saliency_features,
    get_u_train_users,
    load_saliency_map,
    validate_sal_source,
)

log = logging.getLogger("vpf.exp_b2_baselines")

CPU_METHODS: tuple[str, ...] = (*HSELECT_METHODS, "cub360_style")
GPU_METHODS: tuple[str, ...] = ("pos_lstm", "pos_transformer", "track_pytorch")
ALL_METHODS: tuple[str, ...] = (*CPU_METHODS, *GPU_METHODS)
REALTIME_BUDGET_MS: float = 200.0


def _parse_tokens(values: list[str] | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if not values:
        return default
    out: list[str] = []
    for item in values:
        for tok in item.split(","):
            tok = tok.strip()
            if tok and tok not in out:
                out.append(tok)
    return tuple(out)


def _check_finite_record(rec: Mapping[str, Any]) -> None:
    for k, v in rec.items():
        if v is None or isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and not math.isfinite(float(v)):
            raise ValueError(f"Non-finite metric {k}={v} in subtask {rec.get('key')}")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_optional_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _read_jsonl_by_key(metrics_file: Path) -> dict[str, dict[str, Any]]:
    if not metrics_file.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in metrics_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rec = json.loads(line)
            out[str(rec["key"])] = rec
    return out


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = (
        [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
        if rows
        else [len(h) for h in headers]
    )
    fmt_row = lambda cols: "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)) + " |"  # noqa: E731
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    return "\n".join([fmt_row(headers), sep, *(fmt_row(r) for r in rows)])


def _format_summary_table(records: Sequence[Mapping[str, Any]]) -> str:
    headers = [
        "key",
        "family",
        "M",
        "n_origins",
        "ortho_1s",
        "ortho_3s",
        "ortho_5s",
        "mean_all",
        "fov_iou_5s",
        "tile_hit_5s",
        "e2e_bs1_p50",
        "ep/params",
    ]
    rows: list[list[str]] = []
    for r in records:
        e2e = r.get("e2e_online_bs1_ms_p50")
        e2e_str = "-" if e2e is None else f"{float(e2e):.3f}"
        ep = r.get("best_epoch")
        np_ = r.get("n_params")
        ep_str = "-" if ep is None else f"e{ep}/{int(np_) // 1000}k"
        rows.append(
            [
                str(r["key"]),
                str(r["baseline_family"]),
                str(r["m_history"]),
                str(r["n_origins"]),
                f"{r['ortho_rad_1s']:.4f}",
                f"{r['ortho_rad_3s']:.4f}",
                f"{r['ortho_rad_5s']:.4f}",
                f"{r['ortho_rad_mean_all']:.4f}",
                f"{r['fov_iou_5s']:.4f}",
                f"{r['tile_hit_5s']:.4f}",
                e2e_str,
                ep_str,
            ]
        )
    return _format_table(headers, rows)


def _subtask_key(ds: str, sp: str, method: str, sal_source: str) -> str:
    return f"{ds}__{sp}__{method}__{sal_source}"


def _baseline_family_for(method: str) -> str:
    if method in HSELECT_BACKBONES:
        return "horizon_select"
    if method == "cub360_style":
        return "cub360_style"
    if method in ("pos_lstm", "pos_transformer"):
        return "trained_pos_only"
    if method == "track_pytorch":
        return "track"
    raise ValueError(f"Unknown method {method!r}")


def _base_model_for(method: str) -> str:
    return HSELECT_BACKBONES.get(method, "none")


def _select_cell_alignment(
    *,
    cell_path: Path,
    field_names: Sequence[str],
    expected_vids: Sequence[str],
    expected_usrs: Sequence[str],
    expected_orig_idx: np.ndarray,
    allow_quick_subset: bool,
) -> dict[str, np.ndarray]:
    with np.load(cell_path) as d:
        for req in ("origin_video_ids", "origin_user_ids", "origin_indices", *field_names):
            if req not in d:
                raise KeyError(f"Cell {cell_path} missing required field {req!r}")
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
                    [lookup[(str(v), str(u), int(o))] for v, u, o in zip(expected_vids, expected_usrs, expected_orig_idx.tolist())],
                    dtype=np.int64,
                )
            except KeyError as err:
                raise AssertionError(f"Quick origin {err} missing from {cell_path}") from err
        else:
            raise AssertionError(
                f"Alignment mismatch between {cell_path} (len={len(c_vids)}) and windows (len={len(expected_vids)})"
            )

        out: dict[str, np.ndarray] = {}
        for fn in field_names:
            arr = np.asarray(d[fn], dtype=np.float64)
            out[fn] = arr[sel_idx] if sel_idx is not None else arr
        return out


def _load_s1_motion_bundle(
    *,
    ds: str,
    sp: str,
    base_model: str,
    hist_xyz: np.ndarray,
    horizon: int,
    s1_coord: str,
    s1_m_hist: int,
    s1_zeroshot_dir: Path,
    vid_ids: Sequence[str],
    usr_ids: Sequence[str],
    orig_idx: np.ndarray,
    allow_quick_subset: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    if base_model == "static":
        pred = predict_static(hist_xyz, horizon=horizon)
        return pred, {"online_bs1_ms_p50": 0.0, "online_bs1_ms_p95": 0.0, "gpu_name": None}

    s1_key = f"{ds}__{sp}__{base_model}__{s1_coord}__m{s1_m_hist}"
    s1_npz = s1_zeroshot_dir / "cells" / f"{s1_key}.npz"
    if not s1_npz.is_file():
        raise FileNotFoundError(f"Missing S1 motion cell required for horizon_select: {s1_npz}")
    loaded = _select_cell_alignment(
        cell_path=s1_npz,
        field_names=("pred_xyz_q50",),
        expected_vids=vid_ids,
        expected_usrs=usr_ids,
        expected_orig_idx=orig_idx,
        allow_quick_subset=allow_quick_subset,
    )
    pred = normalize_xyz(loaded["pred_xyz_q50"])
    s1_rec = _read_jsonl_by_key(s1_zeroshot_dir / "metrics.jsonl").get(s1_key, {})
    return pred, s1_rec


def _load_sal_peak1_bundle(
    *,
    ds: str,
    sp: str,
    sal_source: str,
    entries: Sequence[SplitEntry],
    vid_ids: Sequence[str],
    usr_ids: Sequence[str],
    orig_idx: np.ndarray,
    horizon: int,
    vpf_data_dir: Path,
    s1_content_cf_dir: Path | None,
    allow_quick_subset: bool,
    cfg: ProtocolConfig,
    q_arr: np.ndarray,
) -> tuple[np.ndarray, dict[tuple[str, str], np.ndarray], list[tuple[str, str]]]:
    u_train = set(get_u_train_users(ds, root=vpf_data_dir)) if sal_source == "gt_sal" else set()
    if sp in ("test", "test_4vid") and sal_source == "gt_sal":
        leak = sorted({e.user_id for e in entries} & u_train)
        if leak:
            raise AssertionError(f"GT_Sal leakage guard: {ds}/{sp} includes U_train users {leak}")

    shared_user = sal_source == "cb_sal" or not any(e.user_id in u_train for e in entries)
    peak1_seq_by_pair: dict[tuple[str, str], np.ndarray] = {}
    if shared_user:
        for vid in sorted({e.video_id for e in entries}):
            sal_map = load_saliency_map(ds, vid, user_id=None, signal=sal_source, root=vpf_data_dir, cfg=cfg, q=q_arr)
            peak1_seq_by_pair[(vid, "*")] = extract_spherical_saliency_features(sal_map, q=q_arr)["peak1_xyz"]
    else:
        for e in entries:
            sal_map = load_saliency_map(
                ds, e.video_id, user_id=e.user_id, signal=sal_source, root=vpf_data_dir, cfg=cfg, q=q_arr
            )
            peak1_seq_by_pair[(e.video_id, e.user_id)] = extract_spherical_saliency_features(sal_map, q=q_arr)["peak1_xyz"]

    pair_keys = [
        (str(v), "*" if shared_user and (str(v), "*") in peak1_seq_by_pair else str(u))
        for v, u in zip(vid_ids, usr_ids)
    ]
    sal_peak1 = np.empty((len(orig_idx), horizon, 3), dtype=np.float64)
    for i, (pk, oi) in enumerate(zip(pair_keys, orig_idx.tolist())):
        sal_peak1[i] = peak1_seq_by_pair[pk][oi + 1 : oi + 1 + horizon]
    sal_peak1 = normalize_xyz(sal_peak1)

    if s1_content_cf_dir is not None:
        sal_cell = s1_content_cf_dir / "cells" / f"{ds}__{sp}__sal_only_peak1__{sal_source}__peak1__factual.npz"
        if sal_cell.is_file():
            loaded = _select_cell_alignment(
                cell_path=sal_cell,
                field_names=("pred_xyz_q50",),
                expected_vids=vid_ids,
                expected_usrs=usr_ids,
                expected_orig_idx=orig_idx,
                allow_quick_subset=allow_quick_subset,
            )
            cell_pk1 = normalize_xyz(loaded["pred_xyz_q50"])
            max_diff = float(np.max(orthodromic_distance_rad(cell_pk1, sal_peak1)))
            if max_diff >= 1e-2:
                raise AssertionError(
                    f"sal_only_peak1 cell {sal_cell} diverges from load_saliency_map by {max_diff:.4e} >= 1e-2 rad"
                )
            sal_peak1 = cell_pk1

    return sal_peak1, peak1_seq_by_pair, pair_keys


def _evaluate_sanity_gates(
    *,
    run: RunDir,
    records: Sequence[Mapping[str, Any]],
    cal_table: Mapping[str, Any],
    frozen_spec: Mapping[str, Any],
    linear_ls5_val_by_ds: Mapping[str, Mapping[str, float]],
    norm_err_by_key: Mapping[str, float],
    cub360_leakage_checked: bool,
) -> dict[str, Any]:
    """Verify Sanity Gates G1-G4 on `val_cal` and return structured report."""
    # G1: No NaN / unit norm (< 1e-6)
    g1_details: dict[str, Any] = {}
    g1_ok = True
    for r in records:
        k = str(r["key"])
        _check_finite_record(r)
        n_err = norm_err_by_key.get(k)
        ok_k = True if n_err is None else (n_err < 1e-6)
        if not ok_k:
            g1_ok = False
        g1_details[k] = {"finite": True, "max_norm_err": n_err, "passed": ok_k}

    # G2: horizon_select optimality on val (< 1e-6 rad at every horizon h=0..24)
    g2_details: dict[str, Any] = {}
    g2_ok = True
    hs_per_ds = cal_table.get("horizon_select", {}).get("per_dataset", {})
    for sal_src, ds_map in hs_per_ds.items():
        for ds, meth_map in ds_map.items():
            for meth, entry in meth_map.items():
                key = _subtask_key(ds, "val", meth, sal_src)
                cell_p = run.cell_path(key)
                if not cell_p.is_file():
                    continue
                with np.load(cell_p) as d:
                    hs_curve = np.asarray(d["ortho_rad_mean"], dtype=np.float64)
                e_mot = np.asarray(entry["e_mot_val"], dtype=np.float64)
                e_sal = np.asarray(entry["e_sal_val"], dtype=np.float64)
                max_diff = float(np.max(np.abs(hs_curve - np.minimum(e_mot, e_sal))))
                passed = max_diff < 1e-6
                if not passed:
                    g2_ok = False
                g2_details[key] = {"max_diff_rad": max_diff, "passed": passed}

    # G3: CUB360-Style leakage & non-triviality (beats linear_ls5 on val ortho_rad_mean_all)
    g3_details: dict[str, Any] = {"leakage_guard_checked": bool(cub360_leakage_checked), "per_dataset": {}}
    g3_ok = bool(cub360_leakage_checked)
    for r in records:
        if r.get("split") == "val" and r.get("method") == "cub360_style":
            ds = str(r["dataset"])
            ls5 = linear_ls5_val_by_ds.get(ds)
            if ls5 is None:
                continue
            cub_all = float(r["ortho_rad_mean_all"])
            ls5_all = float(ls5["ortho_rad_mean_all"])
            passed = cub_all < ls5_all
            if not passed:
                g3_ok = False
            g3_details["per_dataset"][ds] = {
                "cub360_val_mean_all": cub_all,
                "linear_ls5_val_mean_all": ls5_all,
                "delta": cub_all - ls5_all,
                "passed": passed,
            }

    # G4: Neural training sanity (finite loss, mean_all < pi/2, 5s < linear_ls5@5s)
    g4_details: dict[str, Any] = {}
    g4_ok = True
    neural_cal = cal_table.get("neural_models", {})
    for r in records:
        if r.get("split") == "val" and r.get("method") in GPU_METHODS:
            ds = str(r["dataset"])
            meth = str(r["method"])
            sal_src = str(r["sal_source"])
            key = str(r["key"])
            ls5 = linear_ls5_val_by_ds.get(ds)
            mean_all = float(r["ortho_rad_mean_all"])
            ortho_5s = float(r["ortho_rad_5s"])
            below_random = mean_all < (0.5 * math.pi)
            beats_ls5_5s = True if ls5 is None else (ortho_5s < float(ls5["ortho_rad_5s"]))

            cal_key = f"{ds}__{meth}__{sal_src}"
            cal_info = neural_cal.get(cal_key, {})
            hist_list = cal_info.get("selected_history") or cal_info.get("history") or []
            loss_finite = all(
                math.isfinite(float(h["train_loss"])) and math.isfinite(float(h["val_loss"])) for h in hist_list
            )
            loss_improved = True
            if len(hist_list) >= 2:
                best_vl = min(float(h["val_loss"]) for h in hist_list)
                loss_improved = best_vl <= float(hist_list[0]["val_loss"]) + 1e-9

            passed = bool(below_random and beats_ls5_5s and loss_finite and loss_improved)
            if not passed:
                g4_ok = False
            g4_details[key] = {
                "val_ortho_mean_all": mean_all,
                "below_random_pi_over_2": below_random,
                "val_ortho_5s": ortho_5s,
                "linear_ls5_val_5s": None if ls5 is None else float(ls5["ortho_rad_5s"]),
                "beats_linear_ls5_5s": beats_ls5_5s,
                "loss_finite": loss_finite,
                "val_loss_improved": loss_improved,
                "passed": passed,
            }

    return {
        "G1_finite_unit_norm": {"passed": g1_ok, "details": g1_details},
        "G2_hselect_optimality": {"passed": g2_ok, "details": g2_details},
        "G3_cub360_leakage_and_nontrivial": {"passed": g3_ok, "details": g3_details},
        "G4_neural_training_sanity": {"passed": g4_ok, "details": g4_details},
        "all_passed": bool(g1_ok and g2_ok and g3_ok and g4_ok),
        "has_cpu_frozen": bool(frozen_spec.get("cub360_style") or frozen_spec.get("horizon_select")),
        "has_gpu_frozen": bool(frozen_spec.get("neural")),
    }


def _format_sanity_gates(gates: Mapping[str, Any]) -> str:
    lines = [f"Sanity Gates Summary (all_passed={gates.get('all_passed')}):"]
    for gname in (
        "G1_finite_unit_norm",
        "G2_hselect_optimality",
        "G3_cub360_leakage_and_nontrivial",
        "G4_neural_training_sanity",
    ):
        g = gates.get(gname, {})
        lines.append(f"  - {gname}: passed={g.get('passed')}")
        if gname == "G3_cub360_leakage_and_nontrivial":
            for ds, info in g.get("details", {}).get("per_dataset", {}).items():
                lines.append(
                    f"      {ds}: cub360={info['cub360_val_mean_all']:.4f} vs ls5={info['linear_ls5_val_mean_all']:.4f} "
                    f"(delta={info['delta']:+.4f}, passed={info['passed']})"
                )
        elif gname == "G4_neural_training_sanity":
            for key, info in g.get("details", {}).items():
                lines.append(
                    f"      {key}: mean_all={info['val_ortho_mean_all']:.4f} (<pi/2={info['below_random_pi_over_2']}), "
                    f"5s={info['val_ortho_5s']:.4f} vs ls5_5s={info['linear_ls5_val_5s']}, passed={info['passed']}"
                )
    return "\n".join(lines)


def _save_and_record_subtask(
    *,
    run: RunDir,
    key: str,
    ds: str,
    sp: str,
    method: str,
    sal_source: str,
    m_history: int,
    params: Mapping[str, Any],
    derived_from_key: str | None,
    entries: Sequence[SplitEntry],
    pred_xyz_64: np.ndarray,
    gt_xyz: np.ndarray,
    vid_ids: Sequence[str],
    usr_ids: Sequence[str],
    orig_idx: np.ndarray,
    elapsed_sec: float,
    infer_sec: float,
    train_sec: float | None,
    best_epoch: int | None,
    n_params: int | None,
    checkpoint_sha256: str | None,
    online_p50: float | None,
    online_p95: float | None,
    e2e_p50: float | None,
    e2e_p95: float | None,
    gpu_name: str | None,
    n_norm_fallbacks: int,
    save_preds: bool,
    extra_fields: Mapping[str, Any] | None,
    cfg: ProtocolConfig,
) -> tuple[dict[str, Any], float]:
    if not np.all(np.isfinite(pred_xyz_64)):
        raise ValueError(f"Non-finite predictions in {key}")
    max_norm_err = float(np.max(np.abs(np.linalg.norm(pred_xyz_64, axis=-1) - 1.0)))
    if max_norm_err >= 1e-6:
        raise ValueError(f"Predictions not unit-normalized in {key}: max_norm_err={max_norm_err:.3e}")

    agg = aggregate_horizon_metrics(pred_xyz_64, gt_xyz, video_ids=vid_ids, user_ids=usr_ids, cfg=cfg)
    arrays = dict(agg["arrays"])
    if save_preds:
        arrays.update(
            {
                "pred_xyz_q50": pred_xyz_64.astype(np.float16),
                "origin_video_ids": np.asarray([str(v) for v in vid_ids], dtype=str),
                "origin_user_ids": np.asarray([str(u) for u in usr_ids], dtype=str),
                "origin_indices": np.asarray(orig_idx, dtype=np.int64),
            }
        )

    n_origins = int(pred_xyz_64.shape[0])
    meets_rt = None if e2e_p95 is None else bool(float(e2e_p95) < REALTIME_BUDGET_MS)
    run.save_arrays(key, **arrays)

    record: dict[str, Any] = {
        "key": key,
        "dataset": ds,
        "split": sp,
        "method": method,
        "baseline_family": _baseline_family_for(method),
        "base_model": _base_model_for(method),
        "sal_source": sal_source,
        "m_history": int(m_history),
        "params": dict(params),
        "derived_from_key": derived_from_key,
        "n_videos": len({e.video_id for e in entries}),
        "n_users": len({e.user_id for e in entries}),
        "n_traces": len(entries),
        "n_origins": n_origins,
        "elapsed_sec": round(float(elapsed_sec), 4),
        "train_sec": None if train_sec is None else round(float(train_sec), 4),
        "best_epoch": best_epoch,
        "n_params": n_params,
        "checkpoint_sha256": checkpoint_sha256,
        "latency_ms_per_origin": round((float(infer_sec) * 1000.0) / float(max(1, n_origins)), 6),
        "online_bs1_ms_p50": online_p50,
        "online_bs1_ms_p95": online_p95,
        "e2e_online_bs1_ms_p50": e2e_p50,
        "e2e_online_bs1_ms_p95": e2e_p95,
        "meets_5hz_realtime": meets_rt,
        "gpu_name": gpu_name,
        "n_norm_fallbacks": int(n_norm_fallbacks),
        **agg["summary"],
        **dict(extra_fields or {}),
    }
    _check_finite_record(record)
    run.append_metrics(record)
    return record, max_norm_err


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Batch 2 Step 2 mandatory baselines.")
    parser.add_argument("--mode", choices=["val_cal", "test_frozen"], default="val_cal")
    parser.add_argument("--family", choices=["cpu", "gpu", "all"], default="all")
    parser.add_argument("--methods", nargs="+", default=None, help="Explicit subset of methods to run.")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets (default: david_mmsys18,fan_nossdav17).")
    parser.add_argument("--splits", nargs="+", default=None, help="Splits (validated against --mode).")
    parser.add_argument("--sal-sources", nargs="+", default=None, help="Saliency sources (default: gt_sal).")
    parser.add_argument("--s1-coord", type=str, default="xyz_renorm")
    parser.add_argument("--s1-m-history", type=int, default=15)
    parser.add_argument("--s1-zeroshot-dir", type=Path, default=None)
    parser.add_argument("--s1-content-cf-dir", type=Path, default=None)
    parser.add_argument("--s0-run-dir", type=Path, default=None)
    parser.add_argument("--frozen-spec", type=Path, default=None, help="Path to val_cal/frozen_baselines.json.")
    parser.add_argument("--latency-probe", dest="latency_probe", action="store_true", default=True)
    parser.add_argument("--no-latency-probe", dest="latency_probe", action="store_false")
    parser.add_argument("--save-preds", dest="save_preds", action="store_true", default=None)
    parser.add_argument("--no-save-preds", dest="save_preds", action="store_false")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs-pos", type=int, default=None)
    parser.add_argument("--epochs-track", type=int, default=None)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=DEFAULT_PROTOCOL.RANDOM_SEED)
    parser.add_argument("--amp", dest="use_amp", action="store_true", default=None)
    parser.add_argument("--no-amp", dest="use_amp", action="store_false")
    parser.add_argument("--quick", action="store_true")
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
        run_name = args.run_name or ("colab_quick" if args.quick else args.mode)
        run = RunDir("exp_b2_baselines", run_name, root=res_root)
        records = run.read_metrics()
        if not records:
            raise FileNotFoundError(f"No metrics found in {run.metrics_file}")
        for r in records:
            _check_finite_record(r)
        print(_format_summary_table(records))
        spec_path = args.frozen_spec or (run.path / "frozen_baselines.json")
        if spec_path.is_file():
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if "sanity_gates" in spec:
                print("\n" + _format_sanity_gates(spec["sanity_gates"]))
        return 0

    explicit_splits = _parse_tokens(args.splits, ()) if args.splits else None
    if args.mode == "val_cal":
        if args.frozen_spec is not None:
            raise ValueError("--frozen-spec is forbidden in --mode val_cal")
        if explicit_splits is not None and any(sp != "val" for sp in explicit_splits):
            raise ValueError(f"--mode val_cal hard-locks splits=('val',); got {explicit_splits}")
        active_splits = ("val",)
        run_name = args.run_name or ("colab_quick" if args.quick else "val_cal")
        save_preds = bool(args.save_preds) if args.save_preds is not None else False
        s1_zeroshot_dir = (args.s1_zeroshot_dir or (res_root / "exp1_zeroshot" / "val_grid")).expanduser()
        s1_content_cf_dir = (args.s1_content_cf_dir or (res_root / "exp1_content_cf" / "val_dev")).expanduser()
        frozen_path: Path | None = None
        frozen_spec: dict[str, Any] = {}
    else:
        if args.quick:
            raise ValueError("--quick is forbidden in --mode test_frozen")
        if explicit_splits is not None and any(sp not in ("test", "test_4vid") for sp in explicit_splits):
            raise ValueError(f"--mode test_frozen allows only test/test_4vid; got {explicit_splits}")
        if args.frozen_spec is None:
            raise ValueError("--frozen-spec is required in --mode test_frozen")
        frozen_path = args.frozen_spec.expanduser()
        if not frozen_path.is_file():
            raise FileNotFoundError(f"Missing --frozen-spec file: {frozen_path}")
        frozen_spec = json.loads(frozen_path.read_text(encoding="utf-8"))
        active_splits = ("test",) if explicit_splits is None else explicit_splits
        run_name = args.run_name or "test_frozen"
        save_preds = bool(args.save_preds) if args.save_preds is not None else True
        s1_zeroshot_dir = (args.s1_zeroshot_dir or (res_root / "exp1_zeroshot" / "test_frozen")).expanduser()
        s1_content_cf_dir = (args.s1_content_cf_dir or (res_root / "exp1_content_cf" / "test_frozen")).expanduser()

    datasets = _parse_tokens(args.datasets, PRIMARY_DATASETS)
    for ds in datasets:
        if ds not in DATASETS:
            raise ValueError(f"Unknown dataset {ds!r}; choose from {sorted(DATASETS)}")

    sal_sources = _parse_tokens(args.sal_sources, ("gt_sal",))
    for s in sal_sources:
        validate_sal_source(s)

    if args.family == "cpu":
        default_methods = CPU_METHODS
    elif args.family == "gpu":
        default_methods = GPU_METHODS
    else:
        default_methods = ALL_METHODS
    methods = _parse_tokens(args.methods, default_methods)
    for m in methods:
        if m not in ALL_METHODS:
            raise ValueError(f"Unknown method {m!r}; expected one of {ALL_METHODS}")

    s0_run_dir = (args.s0_run_dir or (res_root / "exp0_baselines" / "main")).expanduser()
    vpf_data_dir = (args.data_dir or data_root()).expanduser()
    run = RunDir("exp_b2_baselines", run_name, root=res_root)
    setup_logging(run.path / "log.txt")

    config_payload = {
        "protocol": dataclasses.asdict(cfg),
        "mode": args.mode,
        "quick": bool(args.quick),
        "s1_coord": args.s1_coord,
        "s1_m_history": int(args.s1_m_history),
        "datasets": list(datasets),
        "splits": list(active_splits),
        "sal_sources": list(sal_sources),
        "family": args.family,
        "methods": list(methods),
        "latency_probe": bool(args.latency_probe),
        "save_preds": bool(save_preds),
        "batch_size": int(args.batch_size),
        "patience": int(args.patience),
        "seed": int(args.seed),
    }
    run.write_config(
        config_payload,
        resume=args.resume,
        ignore_keys=(
            "datasets",
            "splits",
            "sal_sources",
            "family",
            "methods",
            "latency_probe",
            "save_preds",
            "batch_size",
            "device",
            "epochs_pos",
            "epochs_track",
            "amp",
        ),
    )

    done = run.done_keys() if args.resume else set()
    rec_by_key = _read_jsonl_by_key(run.metrics_file)
    q_arr = fibonacci_sphere(cfg.FOV_QUADRATURE_POINTS)

    needs_gpu = any(m in GPU_METHODS for m in methods)
    nb: Any = None
    if needs_gpu:
        import vpf.neural_baselines as nb_mod

        nb = nb_mod

    window_cache: dict[tuple[str, str, int], tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]] = {}

    def _get_windows(ds: str, sp: str, m_hist: int) -> tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]:
        ck = (ds, sp, int(m_hist))
        if ck not in window_cache:
            entries = load_split(ds, sp, root=vpf_data_dir)
            if args.quick:
                entries = select_quick_subset(entries, max_videos=2, max_users=5)
            hist, gt, vid_ids, usr_ids, orig_idx = load_split_windows_with_indices(
                ds, entries, m_history=int(m_hist), horizon=cfg.HORIZON_STEPS, root=vpf_data_dir, cfg=cfg
            )
            if hist.shape[0] == 0:
                raise RuntimeError(f"Split {ds}/{sp} yielded zero valid origins")
            window_cache[ck] = (entries, hist, gt, vid_ids, usr_ids, orig_idx)
        return window_cache[ck]

    # =====================================================================
    # MODE 1: VAL_CAL (strictly on `val`, writes calibration_table + frozen_baselines)
    # =====================================================================
    if args.mode == "val_cal":
        sp = "val"
        cal_path = run.path / "calibration_table.json"
        frozen_out_path = run.path / "frozen_baselines.json"
        cal_table = _read_optional_json(cal_path) if args.resume else {}
        frozen_out = _read_optional_json(frozen_out_path) if args.resume else {}

        cal_table.setdefault("horizon_select", {"per_dataset": {}, "pooled_diagnostic": {}})
        cal_table.setdefault("cub360_style", {"per_dataset": {}, "pooled_diagnostic": {}})
        cal_table.setdefault("neural_models", {})

        frozen_out.update(
            {
                "mode": "val_cal",
                "quick": bool(args.quick),
                "coord": args.s1_coord,
                "s1_m_history": int(args.s1_m_history),
                "datasets": sorted(set(frozen_out.get("datasets", [])) | set(datasets)),
                "sal_sources": sorted(set(frozen_out.get("sal_sources", [])) | set(sal_sources)),
                "val_run_dir": str(run.path),
                "git_commit": git_commit(),
                "updated_at": time.ctime(),
            }
        )
        frozen_out.setdefault("horizon_select", {})
        frozen_out.setdefault("cub360_style", {})
        frozen_out.setdefault("neural", {})

        planned_keys: list[str] = []
        norm_err_by_key: dict[str, float] = {}
        cub360_leakage_checked = bool(frozen_out.get("cub360_style"))

        # Compute linear_ls5 reference metrics on exact active val windows for G3/G4 checks.
        linear_ls5_val_by_ds: dict[str, dict[str, float]] = {}
        for ds in datasets:
            _, hist_5, gt_5, _, _, _ = _get_windows(ds, sp, CUB360_M_LR)
            ls5_pred = predict_linear_ls(hist_5, horizon=cfg.HORIZON_STEPS, dt=cfg.SAMPLING_RATE_SEC, k=CUB360_M_LR)
            ls5_errs = orthodromic_distance_rad(ls5_pred, gt_5)
            linear_ls5_val_by_ds[ds] = {
                "ortho_rad_mean_all": float(np.mean(ls5_errs)),
                "ortho_rad_5s": float(np.mean(ls5_errs[:, 24])),
                "ortho_rad_1s": float(np.mean(ls5_errs[:, 4])),
            }

        # 1. Baseline #3: horizon_select
        active_hs = [m for m in methods if m in HSELECT_BACKBONES]
        for sal_src in sal_sources:
            cal_hs_sal = cal_table["horizon_select"]["per_dataset"].setdefault(sal_src, {})
            fzn_hs_sal = frozen_out["horizon_select"].setdefault(sal_src, {})
            for ds in datasets:
                entries, hist_15, gt_15, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp, int(args.s1_m_history))
                sal_pk1, pk1_seq_by_pair, pair_keys = _load_sal_peak1_bundle(
                    ds=ds,
                    sp=sp,
                    sal_source=sal_src,
                    entries=entries,
                    vid_ids=vid_ids,
                    usr_ids=usr_ids,
                    orig_idx=orig_idx,
                    horizon=cfg.HORIZON_STEPS,
                    vpf_data_dir=vpf_data_dir,
                    s1_content_cf_dir=s1_content_cf_dir if s1_content_cf_dir.is_dir() else None,
                    allow_quick_subset=bool(args.quick),
                    cfg=cfg,
                    q_arr=q_arr,
                )
                cal_hs_ds = cal_hs_sal.setdefault(ds, {})
                fzn_hs_ds = fzn_hs_sal.setdefault(ds, {})

                for meth in active_hs:
                    key = _subtask_key(ds, sp, meth, sal_src)
                    planned_keys.append(key)
                    if key in done and key in rec_by_key and meth in fzn_hs_ds:
                        log.info("Skipping completed val_cal subtask %s", key)
                        continue

                    t0 = time.perf_counter()
                    base_mod = HSELECT_BACKBONES[meth]
                    mot_pred, s1_rec = _load_s1_motion_bundle(
                        ds=ds,
                        sp=sp,
                        base_model=base_mod,
                        hist_xyz=hist_15,
                        horizon=cfg.HORIZON_STEPS,
                        s1_coord=args.s1_coord,
                        s1_m_hist=int(args.s1_m_history),
                        s1_zeroshot_dir=s1_zeroshot_dir,
                        vid_ids=vid_ids,
                        usr_ids=usr_ids,
                        orig_idx=orig_idx,
                        allow_quick_subset=bool(args.quick),
                    )
                    t_inf0 = time.perf_counter()
                    cal_res = calibrate_horizon_select_val(mot_pred, sal_pk1, gt_15, dt_sec=cfg.SAMPLING_RATE_SEC)
                    pred_hs = apply_horizon_select(mot_pred, sal_pk1, cal_res["choice_mask"])
                    infer_sec = time.perf_counter() - t_inf0

                    sel_p50, sel_p95 = (None, None)
                    e2e_p50, e2e_p95 = (None, None)
                    if args.latency_probe:
                        sel_p50, sel_p95 = probe_horizon_select_latency_bs1(
                            mot_pred_xyz=mot_pred,
                            choice_mask=cal_res["choice_mask"],
                            origin_indices=orig_idx,
                            pair_keys=pair_keys,
                            peak1_seq_by_pair=pk1_seq_by_pair,
                        )
                        s1_p50 = s1_rec.get("online_bs1_ms_p50")
                        s1_p95 = s1_rec.get("online_bs1_ms_p95")
                        if s1_p50 is not None:
                            e2e_p50 = round(float(s1_p50) + float(sel_p50), 6)
                        if s1_p95 is not None:
                            e2e_p95 = round(float(s1_p95) + float(sel_p95), 6)

                    m_hist_eff = 5 if base_mod == "static" else int(args.s1_m_history)
                    params_out = {
                        "choice_mask": cal_res["choice_mask"],
                        "crossover_horizon_sec": cal_res["crossover_horizon_sec"],
                        "n_sal_horizons": cal_res["n_sal_horizons"],
                    }
                    rec, n_err = _save_and_record_subtask(
                        run=run,
                        key=key,
                        ds=ds,
                        sp=sp,
                        method=meth,
                        sal_source=sal_src,
                        m_history=m_hist_eff,
                        params=params_out,
                        derived_from_key=None,
                        entries=entries,
                        pred_xyz_64=pred_hs,
                        gt_xyz=gt_15,
                        vid_ids=vid_ids,
                        usr_ids=usr_ids,
                        orig_idx=orig_idx,
                        elapsed_sec=time.perf_counter() - t0,
                        infer_sec=infer_sec,
                        train_sec=None,
                        best_epoch=None,
                        n_params=0,
                        checkpoint_sha256=None,
                        online_p50=sel_p50,
                        online_p95=sel_p95,
                        e2e_p50=e2e_p50,
                        e2e_p95=e2e_p95,
                        gpu_name=s1_rec.get("gpu_name"),
                        n_norm_fallbacks=0,
                        save_preds=save_preds,
                        extra_fields={"select_bs1_ms_p50": sel_p50, "select_bs1_ms_p95": sel_p95},
                        cfg=cfg,
                    )
                    rec_by_key[key] = rec
                    norm_err_by_key[key] = n_err
                    cal_hs_ds[meth] = cal_res
                    fzn_hs_ds[meth] = {
                        "base_model": base_mod,
                        "sal_source": sal_src,
                        "m_history": m_hist_eff,
                        **params_out,
                        "val_ortho_rad_mean_all": rec["ortho_rad_mean_all"],
                        "val_ortho_rad_5s": rec["ortho_rad_5s"],
                        "val_ortho_rad_1s": rec["ortho_rad_1s"],
                    }
                    log.info(
                        "Calibrated %s | n_sal=%d crossover=%s | mean_all=%.4f 5s=%.4f",
                        key,
                        cal_res["n_sal_horizons"],
                        cal_res["crossover_horizon_sec"],
                        rec["ortho_rad_mean_all"],
                        rec["ortho_rad_5s"],
                    )

            # Pooled diagnostic across datasets per method
            pooled_sal = cal_table["horizon_select"]["pooled_diagnostic"].setdefault(sal_src, {})
            for meth in active_hs:
                per_ds_for_m = {
                    ds_k: cal_hs_sal[ds_k][meth]
                    for ds_k in sorted(cal_hs_sal)
                    if meth in cal_hs_sal[ds_k]
                }
                if per_ds_for_m:
                    pooled_sal[meth] = calibrate_horizon_select_pooled_diagnostic(
                        per_ds_for_m, dt_sec=cfg.SAMPLING_RATE_SEC
                    )

        # 2. Baseline #4: cub360_style (gt_sal only)
        if "cub360_style" in methods:
            if "gt_sal" not in sal_sources:
                log.info("Skipping cub360_style: requires gt_sal (not in --sal-sources=%s)", sal_sources)
            else:
                sal_src = "gt_sal"
                for ds in datasets:
                    key = _subtask_key(ds, sp, "cub360_style", sal_src)
                    planned_keys.append(key)
                    if (
                        key in done
                        and key in rec_by_key
                        and ds in frozen_out["cub360_style"]
                        and ds in cal_table["cub360_style"]["per_dataset"]
                    ):
                        cub360_leakage_checked = True
                        log.info("Skipping completed val_cal subtask %s", key)
                        continue

                    t0 = time.perf_counter()
                    entries, hist_5, gt_5, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp, CUB360_M_LR)
                    u_train = get_u_train_users(ds, root=vpf_data_dir)
                    # Verify val traces are strictly in U_train (zero test trace access) and LOO will exclude self.
                    eval_users = {str(e.user_id) for e in entries}
                    if not eval_users.issubset(set(u_train)):
                        raise AssertionError(
                            f"CUB360 val leakage guard: val users {sorted(eval_users - set(u_train))} not in U_train"
                        )
                    ref_pool = build_cub360_reference_pool(
                        ds,
                        split=sp,
                        entries=entries,
                        u_train_users=u_train,
                        u_test_users=None,
                        root=vpf_data_dir,
                        cfg=cfg,
                    )
                    for vid in sorted({e.video_id for e in entries}):
                        for uid in eval_users:
                            if uid not in ref_pool[vid]["user_index"]:
                                raise AssertionError(f"Missing {uid} in ref_pool[{vid}] for LOO check")
                    cub360_leakage_checked = True

                    cal_res = calibrate_cub360_val(
                        hist_xyz=hist_5,
                        gt_xyz=gt_5,
                        video_ids=vid_ids,
                        user_ids=usr_ids,
                        origin_indices=orig_idx,
                        ref_pool=ref_pool,
                        horizon=cfg.HORIZON_STEPS,
                        dt=cfg.SAMPLING_RATE_SEC,
                    )
                    best_p = cal_res["best"]
                    t_inf0 = time.perf_counter()
                    pred_cub = predict_cub360_style(
                        hist_xyz=hist_5,
                        video_ids=vid_ids,
                        user_ids=usr_ids,
                        origin_indices=orig_idx,
                        ref_pool=ref_pool,
                        knn_mode=str(best_p["knn_mode"]),
                        K=int(best_p["K"]),
                        tau_knn=best_p["tau_knn"],
                        rho=float(best_p["rho"]),
                        tau_mix=float(best_p["tau_mix"]),
                        horizon=cfg.HORIZON_STEPS,
                        dt=cfg.SAMPLING_RATE_SEC,
                    )
                    infer_sec = time.perf_counter() - t_inf0

                    p50, p95 = (None, None)
                    if args.latency_probe:
                        p50, p95 = probe_cub360_latency_bs1(
                            hist_xyz=hist_5,
                            video_ids=vid_ids,
                            user_ids=usr_ids,
                            origin_indices=orig_idx,
                            ref_pool=ref_pool,
                            params=best_p,
                            horizon=cfg.HORIZON_STEPS,
                            dt=cfg.SAMPLING_RATE_SEC,
                        )

                    params_out = {
                        "knn_mode": str(best_p["knn_mode"]),
                        "K": int(best_p["K"]),
                        "tau_knn": best_p["tau_knn"],
                        "rho": float(best_p["rho"]),
                        "tau_mix": float(best_p["tau_mix"]),
                    }
                    rec, n_err = _save_and_record_subtask(
                        run=run,
                        key=key,
                        ds=ds,
                        sp=sp,
                        method="cub360_style",
                        sal_source=sal_src,
                        m_history=CUB360_M_LR,
                        params=params_out,
                        derived_from_key=None,
                        entries=entries,
                        pred_xyz_64=pred_cub,
                        gt_xyz=gt_5,
                        vid_ids=vid_ids,
                        usr_ids=usr_ids,
                        orig_idx=orig_idx,
                        elapsed_sec=time.perf_counter() - t0,
                        infer_sec=infer_sec,
                        train_sec=None,
                        best_epoch=None,
                        n_params=0,
                        checkpoint_sha256=None,
                        online_p50=p50,
                        online_p95=p95,
                        e2e_p50=p50,
                        e2e_p95=p95,
                        gpu_name=None,
                        n_norm_fallbacks=0,
                        save_preds=save_preds,
                        extra_fields=None,
                        cfg=cfg,
                    )
                    rec_by_key[key] = rec
                    norm_err_by_key[key] = n_err
                    cal_table["cub360_style"]["per_dataset"][ds] = cal_res
                    frozen_out["cub360_style"][ds] = {
                        **params_out,
                        "val_ortho_rad_mean_all": rec["ortho_rad_mean_all"],
                        "val_ortho_rad_5s": rec["ortho_rad_5s"],
                        "val_ortho_rad_1s": rec["ortho_rad_1s"],
                    }
                    log.info(
                        "Calibrated %s | %s | mean_all=%.4f 5s=%.4f bs1_p50=%s ms",
                        key,
                        params_out,
                        rec["ortho_rad_mean_all"],
                        rec["ortho_rad_5s"],
                        p50,
                    )

                per_ds_cub = cal_table["cub360_style"]["per_dataset"]
                if len(per_ds_cub) >= 1:
                    cal_table["cub360_style"]["pooled_diagnostic"] = calibrate_cub360_pooled_diagnostic(per_ds_cub)

        # 3. Baseline #6: Trained Pure Position Models (pos_lstm, pos_transformer)
        pos_methods = [m for m in methods if m in ("pos_lstm", "pos_transformer")]
        if pos_methods:
            assert nb is not None
            epochs_pos = args.epochs_pos if args.epochs_pos is not None else (2 if args.quick else nb.POS_ONLY_MAX_EPOCHS)
            for ds in datasets:
                for meth in pos_methods:
                    key = _subtask_key(ds, sp, meth, "none")
                    planned_keys.append(key)
                    cal_key = f"{ds}__{meth}__none"
                    if key in done and key in rec_by_key and cal_key in frozen_out["neural"]:
                        log.info("Skipping completed val_cal subtask %s", key)
                        continue

                    t0 = time.perf_counter()
                    trials: list[dict[str, Any]] = []
                    total_train_sec = 0.0
                    for m_cand in nb.POS_ONLY_M_GRID:
                        entries_tr, hist_tr, gt_tr, _, _, _ = _get_windows(ds, "train", m_cand)
                        entries_va, hist_va, gt_va, vid_va, usr_va, orig_va = _get_windows(ds, "val", m_cand)
                        _ = entries_tr
                        tr_ds = nb.PosOnlyDataset(hist_tr, gt_tr)
                        va_ds = nb.PosOnlyDataset(hist_va, gt_va)
                        trial_ckpt = run.path / "checkpoints" / f"{ds}__{meth}__m{m_cand}__none.pt"
                        res_m = nb.train_and_evaluate_neural_baseline(
                            model_name=meth,
                            dataset_name=ds,
                            sal_source="none",
                            m_history=m_cand,
                            train_ds=tr_ds,
                            val_ds=va_ds,
                            val_hist_xyz=hist_va,
                            val_gt_xyz=gt_va,
                            checkpoint_path=trial_ckpt,
                            max_epochs=int(epochs_pos),
                            patience=int(args.patience),
                            batch_size=int(args.batch_size),
                            seed=int(args.seed),
                            device=args.device,
                            use_amp=args.use_amp,
                            latency_probe=bool(args.latency_probe),
                            horizon=cfg.HORIZON_STEPS,
                        )
                        total_train_sec += float(res_m["train_sec"])
                        res_m["val_entries"] = entries_va
                        res_m["val_gt_xyz"] = gt_va
                        res_m["val_vid_ids"] = vid_va
                        res_m["val_usr_ids"] = usr_va
                        res_m["val_orig_idx"] = orig_va
                        trials.append(res_m)

                    # Select M* strictly on val (tie-break: 5s, then M=15 for parity with M_STAR).
                    winner = min(
                        trials,
                        key=lambda r: (
                            round(float(r["val_ortho_rad_mean_all"]), 12),
                            round(float(r["val_ortho_rad_5s"]), 12),
                            0 if int(r["m_history"]) == 15 else 1,
                        ),
                    )
                    canon_ckpt = run.path / "checkpoints" / f"{ds}__{meth}__none.pt"
                    shutil.copy2(winner["checkpoint_path"], canon_ckpt)
                    canon_sha = nb.compute_file_sha256(canon_ckpt)
                    canon_rel = str(canon_ckpt.relative_to(run.path))

                    params_out = {
                        "m_history": int(winner["m_history"]),
                        "lr": nb.POS_ONLY_LR,
                        "weight_decay": nb.POS_ONLY_WEIGHT_DECAY,
                        "batch_size": int(args.batch_size),
                        "max_epochs": int(epochs_pos),
                        "patience": int(args.patience),
                        "seed": int(args.seed),
                    }
                    rec, n_err = _save_and_record_subtask(
                        run=run,
                        key=key,
                        ds=ds,
                        sp=sp,
                        method=meth,
                        sal_source="none",
                        m_history=int(winner["m_history"]),
                        params=params_out,
                        derived_from_key=None,
                        entries=winner["val_entries"],
                        pred_xyz_64=winner["val_pred_xyz_64"],
                        gt_xyz=winner["val_gt_xyz"],
                        vid_ids=winner["val_vid_ids"],
                        usr_ids=winner["val_usr_ids"],
                        orig_idx=winner["val_orig_idx"],
                        elapsed_sec=time.perf_counter() - t0,
                        infer_sec=float(winner["infer_sec"]),
                        train_sec=total_train_sec,
                        best_epoch=int(winner["best_epoch"]),
                        n_params=int(winner["n_params"]),
                        checkpoint_sha256=canon_sha,
                        online_p50=winner["online_bs1_ms_p50"],
                        online_p95=winner["online_bs1_ms_p95"],
                        e2e_p50=winner["online_bs1_ms_p50"],
                        e2e_p95=winner["online_bs1_ms_p95"],
                        gpu_name=winner["gpu_name"],
                        n_norm_fallbacks=int(winner["n_norm_fallbacks"]),
                        save_preds=save_preds,
                        extra_fields={"checkpoint_relpath": canon_rel},
                        cfg=cfg,
                    )
                    rec_by_key[key] = rec
                    norm_err_by_key[key] = n_err
                    cal_table["neural_models"][cal_key] = {
                        "selected_m_history": int(winner["m_history"]),
                        "selected_history": winner["history"],
                        "trials": [
                            {
                                "m_history": int(tr["m_history"]),
                                "n_params": int(tr["n_params"]),
                                "best_epoch": int(tr["best_epoch"]),
                                "train_sec": float(tr["train_sec"]),
                                "val_ortho_rad_mean_all": float(tr["val_ortho_rad_mean_all"]),
                                "val_ortho_rad_5s": float(tr["val_ortho_rad_5s"]),
                                "val_ortho_rad_1s": float(tr["val_ortho_rad_1s"]),
                                "history": tr["history"],
                            }
                            for tr in trials
                        ],
                    }
                    frozen_out["neural"][cal_key] = {
                        "dataset": ds,
                        "method": meth,
                        "sal_source": "none",
                        "m_history": int(winner["m_history"]),
                        "best_epoch": int(winner["best_epoch"]),
                        "n_params": int(winner["n_params"]),
                        "train_sec": round(total_train_sec, 4),
                        "checkpoint_relpath": canon_rel,
                        "checkpoint_sha256": canon_sha,
                        "val_ortho_rad_mean_all": rec["ortho_rad_mean_all"],
                        "val_ortho_rad_5s": rec["ortho_rad_5s"],
                        "val_ortho_rad_1s": rec["ortho_rad_1s"],
                    }
                    log.info(
                        "Calibrated %s | M*=%d ep=%d | mean_all=%.4f 5s=%.4f bs1_p50=%s ms",
                        key,
                        int(winner["m_history"]),
                        int(winner["best_epoch"]),
                        rec["ortho_rad_mean_all"],
                        rec["ortho_rad_5s"],
                        winner["online_bs1_ms_p50"],
                    )

        # 4. Baseline #5: TRACK (`track_pytorch`)
        if "track_pytorch" in methods:
            assert nb is not None
            epochs_track = args.epochs_track if args.epochs_track is not None else (2 if args.quick else nb.TRACK_MAX_EPOCHS)
            for sal_src in sal_sources:
                for ds in datasets:
                    key = _subtask_key(ds, sp, "track_pytorch", sal_src)
                    planned_keys.append(key)
                    cal_key = f"{ds}__track_pytorch__{sal_src}"
                    if key in done and key in rec_by_key and cal_key in frozen_out["neural"]:
                        log.info("Skipping completed val_cal subtask %s", key)
                        continue

                    t0 = time.perf_counter()
                    m_tr = nb.TRACK_M_HISTORY
                    entries_tr, _, _, _, _, _ = _get_windows(ds, "train", m_tr)
                    entries_va, hist_va, gt_va, vid_va, usr_va, orig_va = _get_windows(ds, "val", m_tr)

                    tr_ds = nb.TrackDataset(
                        dataset=ds,
                        split="train",
                        entries=entries_tr,
                        sal_source=sal_src,
                        data_dir=vpf_data_dir,
                        m_history=m_tr,
                        horizon=cfg.HORIZON_STEPS,
                        cfg=cfg,
                        q_arr=q_arr,
                    )
                    va_ds = nb.TrackDataset(
                        dataset=ds,
                        split="val",
                        entries=entries_va,
                        sal_source=sal_src,
                        data_dir=vpf_data_dir,
                        m_history=m_tr,
                        horizon=cfg.HORIZON_STEPS,
                        cfg=cfg,
                        q_arr=q_arr,
                    )

                    ckpt_path = run.path / "checkpoints" / f"{ds}__track_pytorch__{sal_src}.pt"
                    res_t = nb.train_and_evaluate_neural_baseline(
                        model_name="track_pytorch",
                        dataset_name=ds,
                        sal_source=sal_src,
                        m_history=m_tr,
                        train_ds=tr_ds,
                        val_ds=va_ds,
                        val_hist_xyz=hist_va,
                        val_gt_xyz=gt_va,
                        checkpoint_path=ckpt_path,
                        max_epochs=int(epochs_track),
                        patience=int(args.patience),
                        batch_size=int(args.batch_size),
                        seed=int(args.seed),
                        device=args.device,
                        use_amp=args.use_amp,
                        latency_probe=bool(args.latency_probe),
                        horizon=cfg.HORIZON_STEPS,
                    )
                    ckpt_rel = str(ckpt_path.relative_to(run.path))
                    params_out = {
                        "m_history": m_tr,
                        "lr": nb.TRACK_LR,
                        "weight_decay": nb.TRACK_WEIGHT_DECAY,
                        "batch_size": int(args.batch_size),
                        "max_epochs": int(epochs_track),
                        "patience": int(args.patience),
                        "seed": int(args.seed),
                        "amp": bool(res_t["amp"]),
                    }
                    rec, n_err = _save_and_record_subtask(
                        run=run,
                        key=key,
                        ds=ds,
                        sp=sp,
                        method="track_pytorch",
                        sal_source=sal_src,
                        m_history=m_tr,
                        params=params_out,
                        derived_from_key=None,
                        entries=entries_va,
                        pred_xyz_64=res_t["val_pred_xyz_64"],
                        gt_xyz=gt_va,
                        vid_ids=vid_va,
                        usr_ids=usr_va,
                        orig_idx=orig_va,
                        elapsed_sec=time.perf_counter() - t0,
                        infer_sec=float(res_t["infer_sec"]),
                        train_sec=float(res_t["train_sec"]),
                        best_epoch=int(res_t["best_epoch"]),
                        n_params=int(res_t["n_params"]),
                        checkpoint_sha256=str(res_t["checkpoint_sha256"]),
                        online_p50=res_t["online_bs1_ms_p50"],
                        online_p95=res_t["online_bs1_ms_p95"],
                        e2e_p50=res_t["online_bs1_ms_p50"],
                        e2e_p95=res_t["online_bs1_ms_p95"],
                        gpu_name=res_t["gpu_name"],
                        n_norm_fallbacks=int(res_t["n_norm_fallbacks"]),
                        save_preds=save_preds,
                        extra_fields={"checkpoint_relpath": ckpt_rel},
                        cfg=cfg,
                    )
                    rec_by_key[key] = rec
                    norm_err_by_key[key] = n_err
                    cal_table["neural_models"][cal_key] = {
                        "m_history": m_tr,
                        "n_params": int(res_t["n_params"]),
                        "best_epoch": int(res_t["best_epoch"]),
                        "train_sec": float(res_t["train_sec"]),
                        "val_ortho_rad_mean_all": float(res_t["val_ortho_rad_mean_all"]),
                        "val_ortho_rad_5s": float(res_t["val_ortho_rad_5s"]),
                        "val_ortho_rad_1s": float(res_t["val_ortho_rad_1s"]),
                        "history": res_t["history"],
                    }
                    frozen_out["neural"][cal_key] = {
                        "dataset": ds,
                        "method": "track_pytorch",
                        "sal_source": sal_src,
                        "m_history": m_tr,
                        "best_epoch": int(res_t["best_epoch"]),
                        "n_params": int(res_t["n_params"]),
                        "train_sec": float(res_t["train_sec"]),
                        "checkpoint_relpath": ckpt_rel,
                        "checkpoint_sha256": str(res_t["checkpoint_sha256"]),
                        "val_ortho_rad_mean_all": rec["ortho_rad_mean_all"],
                        "val_ortho_rad_5s": rec["ortho_rad_5s"],
                        "val_ortho_rad_1s": rec["ortho_rad_1s"],
                    }
                    log.info(
                        "Calibrated %s | ep=%d | mean_all=%.4f 5s=%.4f bs1_p50=%s ms",
                        key,
                        int(res_t["best_epoch"]),
                        rec["ortho_rad_mean_all"],
                        rec["ortho_rad_5s"],
                        res_t["online_bs1_ms_p50"],
                    )

        final_done = run.done_keys()
        missing = [k for k in planned_keys if k not in final_done]
        if missing:
            raise RuntimeError(f"Missing subtasks after val_cal: {missing}")

        all_records = run.read_metrics()
        gates = _evaluate_sanity_gates(
            run=run,
            records=all_records,
            cal_table=cal_table,
            frozen_spec=frozen_out,
            linear_ls5_val_by_ds=linear_ls5_val_by_ds,
            norm_err_by_key=norm_err_by_key,
            cub360_leakage_checked=cub360_leakage_checked,
        )
        frozen_out["sanity_gates"] = gates
        _atomic_write_json(cal_path, cal_table)
        _atomic_write_json(frozen_out_path, frozen_out)
        run.mark_done({"n_subtasks": len(all_records), "sanity_all_passed": gates["all_passed"]})

        print(_format_summary_table(all_records))
        print("\n" + _format_sanity_gates(gates))
        if not gates["G1_finite_unit_norm"]["passed"]:
            raise RuntimeError("Sanity Gate G1 (finite & unit-norm) FAILED")
        if not gates["G2_hselect_optimality"]["passed"]:
            raise RuntimeError("Sanity Gate G2 (horizon_select optimality) FAILED")
        if not gates["G3_cub360_leakage_and_nontrivial"]["passed"] and not args.quick:
            raise RuntimeError("Sanity Gate G3 (CUB360 leakage / non-triviality) FAILED")
        return 0

    # =====================================================================
    # MODE 2: TEST_FROZEN (strictly once on `test` + derived `test_4vid`, zero search)
    # =====================================================================
    assert frozen_path is not None
    frozen_dir = frozen_path.parent
    planned_test: list[tuple[str, str, str, str, str | None]] = []

    for ds in datasets:
        ds_splits = list(active_splits)
        if (
            explicit_splits is None
            and ds == "david_mmsys18"
            and (dataset_dir(ds, root=vpf_data_dir) / "splits" / "test_4vid.csv").is_file()
        ):
            ds_splits.append("test_4vid")

        for meth in methods:
            sal_list = ("none",) if meth in ("pos_lstm", "pos_transformer") else (
                ("gt_sal",) if meth == "cub360_style" else sal_sources
            )
            for sal_src in sal_list:
                if meth == "cub360_style" and sal_src not in sal_sources:
                    continue
                for sp in ds_splits:
                    key = _subtask_key(ds, sp, meth, sal_src)
                    parent_key = (
                        _subtask_key(ds, "test", meth, sal_src)
                        if (ds == "david_mmsys18" and sp == "test_4vid" and "test" in ds_splits)
                        else None
                    )
                    planned_test.append((ds, sp, meth, sal_src, parent_key))

    parent_pred_cache: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}

    for ds, sp, meth, sal_src, parent_key in planned_test:
        key = _subtask_key(ds, sp, meth, sal_src)
        if key in done:
            log.info("Skipping completed test_frozen subtask %s", key)
            continue

        t0 = time.perf_counter()

        # Derive david_mmsys18/test_4vid from test predictions without redundant inference.
        if parent_key is not None:
            entries_t, _, gt_t, vid_ids_t, usr_ids_t, orig_idx_t = _get_windows(ds, "test", 5)
            entries_4 = [e for e in entries_t if e.video_id in set(DAVID_V_TEST_4VID)]
            mask = np.isin(np.asarray(vid_ids_t), list(DAVID_V_TEST_4VID))
            if not np.any(mask):
                raise RuntimeError(f"Cannot derive {key}: empty DAVID_V_TEST_4VID mask")

            if parent_key in parent_pred_cache:
                p_xyz_all, p_rec = parent_pred_cache[parent_key]
            else:
                p_npz = run.cell_path(parent_key)
                if not p_npz.is_file() or parent_key not in rec_by_key:
                    raise RuntimeError(f"Cannot derive {key} on resume: missing parent cell/record {parent_key}")
                with np.load(p_npz) as pd:
                    if "pred_xyz_q50" not in pd:
                        raise RuntimeError(f"Cannot derive {key} on resume: {p_npz} lacks pred_xyz_q50")
                    p_xyz_all = normalize_xyz(np.asarray(pd["pred_xyz_q50"], dtype=np.float64))
                p_rec = rec_by_key[parent_key]

            sub_vids = [v for v, m in zip(vid_ids_t, mask) if bool(m)]
            sub_usrs = [u for u, m in zip(usr_ids_t, mask) if bool(m)]
            sub_orig = orig_idx_t[mask]
            sub_pred = p_xyz_all[mask]
            sub_gt = gt_t[mask]
            prop_infer = (float(p_rec["latency_ms_per_origin"]) * float(sub_pred.shape[0])) / 1000.0

            rec, _ = _save_and_record_subtask(
                run=run,
                key=key,
                ds=ds,
                sp=sp,
                method=meth,
                sal_source=sal_src,
                m_history=int(p_rec["m_history"]),
                params=p_rec["params"],
                derived_from_key=parent_key,
                entries=entries_4,
                pred_xyz_64=sub_pred,
                gt_xyz=sub_gt,
                vid_ids=sub_vids,
                usr_ids=sub_usrs,
                orig_idx=sub_orig,
                elapsed_sec=time.perf_counter() - t0,
                infer_sec=prop_infer,
                train_sec=p_rec.get("train_sec"),
                best_epoch=p_rec.get("best_epoch"),
                n_params=p_rec.get("n_params"),
                checkpoint_sha256=p_rec.get("checkpoint_sha256"),
                online_p50=p_rec.get("online_bs1_ms_p50"),
                online_p95=p_rec.get("online_bs1_ms_p95"),
                e2e_p50=p_rec.get("e2e_online_bs1_ms_p50"),
                e2e_p95=p_rec.get("e2e_online_bs1_ms_p95"),
                gpu_name=p_rec.get("gpu_name"),
                n_norm_fallbacks=0,
                save_preds=save_preds,
                extra_fields=(
                    {"select_bs1_ms_p50": p_rec["select_bs1_ms_p50"], "select_bs1_ms_p95": p_rec["select_bs1_ms_p95"]}
                    if "select_bs1_ms_p50" in p_rec
                    else None
                ),
                cfg=cfg,
            )
            rec_by_key[key] = rec
            log.info("Derived %s from %s | ortho@5s=%.4f mean_all=%.4f", key, parent_key, rec["ortho_rad_5s"], rec["ortho_rad_mean_all"])
            continue

        if meth in HSELECT_BACKBONES:
            fzn = frozen_spec.get("horizon_select", {}).get(sal_src, {}).get(ds, {}).get(meth)
            if not fzn:
                raise KeyError(f"frozen_baselines.json missing horizon_select[{sal_src}][{ds}][{meth}]")
            choice_mask = list(fzn["choice_mask"])
            base_mod = HSELECT_BACKBONES[meth]
            s1_m = int(frozen_spec.get("s1_m_history", args.s1_m_history))
            s1_coord = str(frozen_spec.get("coord", args.s1_coord))

            entries, hist_15, gt_15, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp, s1_m)
            sal_pk1, pk1_seq_by_pair, pair_keys = _load_sal_peak1_bundle(
                ds=ds,
                sp=sp,
                sal_source=sal_src,
                entries=entries,
                vid_ids=vid_ids,
                usr_ids=usr_ids,
                orig_idx=orig_idx,
                horizon=cfg.HORIZON_STEPS,
                vpf_data_dir=vpf_data_dir,
                s1_content_cf_dir=s1_content_cf_dir if s1_content_cf_dir.is_dir() else None,
                allow_quick_subset=False,
                cfg=cfg,
                q_arr=q_arr,
            )
            mot_pred, s1_rec = _load_s1_motion_bundle(
                ds=ds,
                sp=sp,
                base_model=base_mod,
                hist_xyz=hist_15,
                horizon=cfg.HORIZON_STEPS,
                s1_coord=s1_coord,
                s1_m_hist=s1_m,
                s1_zeroshot_dir=s1_zeroshot_dir,
                vid_ids=vid_ids,
                usr_ids=usr_ids,
                orig_idx=orig_idx,
                allow_quick_subset=False,
            )
            t_inf0 = time.perf_counter()
            pred_out = apply_horizon_select(mot_pred, sal_pk1, choice_mask)
            infer_sec = time.perf_counter() - t_inf0

            sel_p50, sel_p95 = (None, None)
            e2e_p50, e2e_p95 = (None, None)
            if args.latency_probe:
                sel_p50, sel_p95 = probe_horizon_select_latency_bs1(
                    mot_pred_xyz=mot_pred,
                    choice_mask=choice_mask,
                    origin_indices=orig_idx,
                    pair_keys=pair_keys,
                    peak1_seq_by_pair=pk1_seq_by_pair,
                )
                s1_p50 = s1_rec.get("online_bs1_ms_p50")
                s1_p95 = s1_rec.get("online_bs1_ms_p95")
                if s1_p50 is not None:
                    e2e_p50 = round(float(s1_p50) + float(sel_p50), 6)
                if s1_p95 is not None:
                    e2e_p95 = round(float(s1_p95) + float(sel_p95), 6)

            m_hist_eff = 5 if base_mod == "static" else s1_m
            params_out = {
                "choice_mask": choice_mask,
                "crossover_horizon_sec": fzn.get("crossover_horizon_sec"),
                "n_sal_horizons": int(fzn.get("n_sal_horizons", sum(choice_mask))),
            }
            rec, _ = _save_and_record_subtask(
                run=run,
                key=key,
                ds=ds,
                sp=sp,
                method=meth,
                sal_source=sal_src,
                m_history=m_hist_eff,
                params=params_out,
                derived_from_key=None,
                entries=entries,
                pred_xyz_64=pred_out,
                gt_xyz=gt_15,
                vid_ids=vid_ids,
                usr_ids=usr_ids,
                orig_idx=orig_idx,
                elapsed_sec=time.perf_counter() - t0,
                infer_sec=infer_sec,
                train_sec=None,
                best_epoch=None,
                n_params=0,
                checkpoint_sha256=None,
                online_p50=sel_p50,
                online_p95=sel_p95,
                e2e_p50=e2e_p50,
                e2e_p95=e2e_p95,
                gpu_name=s1_rec.get("gpu_name"),
                n_norm_fallbacks=0,
                save_preds=save_preds,
                extra_fields={"select_bs1_ms_p50": sel_p50, "select_bs1_ms_p95": sel_p95},
                cfg=cfg,
            )
        elif meth == "cub360_style":
            fzn = frozen_spec.get("cub360_style", {}).get(ds)
            if not fzn:
                raise KeyError(f"frozen_baselines.json missing cub360_style[{ds}]")
            entries, hist_5, gt_5, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp, CUB360_M_LR)
            u_train = get_u_train_users(ds, root=vpf_data_dir)
            ref_pool = build_cub360_reference_pool(
                ds,
                split=sp,
                entries=entries,
                u_train_users=u_train,
                u_test_users=sorted({str(e.user_id) for e in entries}),
                root=vpf_data_dir,
                cfg=cfg,
            )
            t_inf0 = time.perf_counter()
            pred_out = predict_cub360_style(
                hist_xyz=hist_5,
                video_ids=vid_ids,
                user_ids=usr_ids,
                origin_indices=orig_idx,
                ref_pool=ref_pool,
                knn_mode=str(fzn["knn_mode"]),
                K=int(fzn["K"]),
                tau_knn=fzn["tau_knn"],
                rho=float(fzn["rho"]),
                tau_mix=float(fzn["tau_mix"]),
                horizon=cfg.HORIZON_STEPS,
                dt=cfg.SAMPLING_RATE_SEC,
            )
            infer_sec = time.perf_counter() - t_inf0

            p50, p95 = (None, None)
            if args.latency_probe:
                p50, p95 = probe_cub360_latency_bs1(
                    hist_xyz=hist_5,
                    video_ids=vid_ids,
                    user_ids=usr_ids,
                    origin_indices=orig_idx,
                    ref_pool=ref_pool,
                    params=fzn,
                    horizon=cfg.HORIZON_STEPS,
                    dt=cfg.SAMPLING_RATE_SEC,
                )
            params_out = {
                "knn_mode": str(fzn["knn_mode"]),
                "K": int(fzn["K"]),
                "tau_knn": fzn["tau_knn"],
                "rho": float(fzn["rho"]),
                "tau_mix": float(fzn["tau_mix"]),
            }
            rec, _ = _save_and_record_subtask(
                run=run,
                key=key,
                ds=ds,
                sp=sp,
                method=meth,
                sal_source=sal_src,
                m_history=CUB360_M_LR,
                params=params_out,
                derived_from_key=None,
                entries=entries,
                pred_xyz_64=pred_out,
                gt_xyz=gt_5,
                vid_ids=vid_ids,
                usr_ids=usr_ids,
                orig_idx=orig_idx,
                elapsed_sec=time.perf_counter() - t0,
                infer_sec=infer_sec,
                train_sec=None,
                best_epoch=None,
                n_params=0,
                checkpoint_sha256=None,
                online_p50=p50,
                online_p95=p95,
                e2e_p50=p50,
                e2e_p95=p95,
                gpu_name=None,
                n_norm_fallbacks=0,
                save_preds=save_preds,
                extra_fields=None,
                cfg=cfg,
            )
        else:
            assert nb is not None
            fzn_key = f"{ds}__{meth}__{sal_src}"
            fzn = frozen_spec.get("neural", {}).get(fzn_key)
            if not fzn:
                raise KeyError(f"frozen_baselines.json missing neural[{fzn_key}]")
            m_hist = int(fzn["m_history"])
            ckpt_path = (frozen_dir / str(fzn["checkpoint_relpath"])).resolve()
            ckpt_sha = str(fzn["checkpoint_sha256"])

            entries, hist_m, gt_m, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp, m_hist)
            if meth in ("pos_lstm", "pos_transformer"):
                eval_ds = nb.PosOnlyDataset(hist_m, gt_m)
            else:
                eval_ds = nb.TrackDataset(
                    dataset=ds,
                    split=sp,
                    entries=entries,
                    sal_source=sal_src,
                    data_dir=vpf_data_dir,
                    m_history=m_hist,
                    horizon=cfg.HORIZON_STEPS,
                    cfg=cfg,
                    q_arr=q_arr,
                )
            eval_res = nb.evaluate_neural_checkpoint(
                checkpoint_path=ckpt_path,
                expected_sha256=ckpt_sha,
                eval_ds=eval_ds,
                eval_hist_xyz=hist_m,
                batch_size=int(args.batch_size),
                device=args.device,
                latency_probe=bool(args.latency_probe),
            )
            pred_out = eval_res["pred_xyz_64"]
            params_out = {"m_history": m_hist, "checkpoint_relpath": str(fzn["checkpoint_relpath"])}
            rec, _ = _save_and_record_subtask(
                run=run,
                key=key,
                ds=ds,
                sp=sp,
                method=meth,
                sal_source=sal_src,
                m_history=m_hist,
                params=params_out,
                derived_from_key=None,
                entries=entries,
                pred_xyz_64=pred_out,
                gt_xyz=gt_m,
                vid_ids=vid_ids,
                usr_ids=usr_ids,
                orig_idx=orig_idx,
                elapsed_sec=time.perf_counter() - t0,
                infer_sec=float(eval_res["infer_sec"]),
                train_sec=fzn.get("train_sec"),
                best_epoch=int(eval_res["best_epoch"]),
                n_params=int(eval_res["n_params"]),
                checkpoint_sha256=str(eval_res["checkpoint_sha256"]),
                online_p50=eval_res["online_bs1_ms_p50"],
                online_p95=eval_res["online_bs1_ms_p95"],
                e2e_p50=eval_res["online_bs1_ms_p50"],
                e2e_p95=eval_res["online_bs1_ms_p95"],
                gpu_name=eval_res["gpu_name"],
                n_norm_fallbacks=int(eval_res["n_norm_fallbacks"]),
                save_preds=save_preds,
                extra_fields=None,
                cfg=cfg,
            )

        rec_by_key[key] = rec
        if ds == "david_mmsys18" and sp == "test":
            parent_pred_cache[key] = (pred_out, rec)
        log.info(
            "Evaluated %s | ortho@1s=%.4f 5s=%.4f mean_all=%.4f e2e_p50=%s ms",
            key,
            rec["ortho_rad_1s"],
            rec["ortho_rad_5s"],
            rec["ortho_rad_mean_all"],
            rec["e2e_online_bs1_ms_p50"],
        )

    final_done = run.done_keys()
    missing = [_subtask_key(ds, sp, meth, sal_src) for ds, sp, meth, sal_src, _ in planned_test if _subtask_key(ds, sp, meth, sal_src) not in final_done]
    if missing:
        raise RuntimeError(f"Missing subtasks after test_frozen: {missing}")

    all_records = run.read_metrics()
    run.mark_done({"n_subtasks": len(all_records), "frozen_spec": str(frozen_path)})
    print(_format_summary_table(all_records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
