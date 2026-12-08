#!/usr/bin/env python3
"""Batch 3 pure-CPU CLI for neighbor-TSFM horizon-adaptive fusion (`exp_b3_neighbor_blend`).

Reads stored prediction arrays (`pred_xyz_q50`) ONLY — zero neural training, zero TSFM
inference, zero neighbor re-search. Supports:
- `--mode val_cal`: strictly on `val`, calibrates `H0_neighbor` + candidate ladder under
  within-`val` LOVO-CV, evaluates locked Batch 3 Val Gate -> `PASS_TO_FREEZE` or `STOP_FOR_RESEARCHER`,
  and writes `frozen_spec.json`, `val_gate_report.json`, and `frozen_weights_curves.json`.
- `--mode test_frozen`: strictly once on `test` (plus derived `david_mmsys18/test_4vid`),
  refuses execution unless `frozen_spec.json` has `val_gate_verdict == "PASS_TO_FREEZE"`.
- `--sal-source cb_sal`: new-video hook fusing TSFM with predicted saliency when no neighbors exist.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from vpf.coords import validate_coord_mode
from vpf.data import (
    DATASETS,
    DAVID_V_TEST_4VID,
    SplitEntry,
    data_root,
    dataset_dir,
    load_split,
    load_split_windows_with_indices,
    select_quick_subset,
)
from vpf.fusion import REALTIME_BUDGET_MS, gather_origin_slices, static_motion_proxy, validate_cal_scope
from vpf.io_utils import RunDir, _jsonable, git_commit, results_root, setup_logging
from vpf.metrics import aggregate_horizon_metrics, fibonacci_sphere, orthodromic_distance_rad
from vpf.models import MODEL_REGISTRY
from vpf.neighbor_blend import (
    B3_ABLATIONS,
    B3_ALL_DATASETS,
    B3_PRIMARY_MODEL,
    apply_neighbor_blend,
    build_frozen_weights_curves_b3,
    calibrate_neighbor_blend_scope,
    evaluate_test_gate_b3,
    evaluate_val_gate_b3,
    probe_neighbor_blend_latency_bs1,
    select_scope_b3,
)
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, normalize_xyz
from vpf.saliency import extract_spherical_saliency_features, load_saliency_map, validate_sal_source

log = logging.getLogger("vpf.exp_b3_neighbor_blend")

DEFAULT_MODELS: tuple[str, ...] = ("chronos3_base", "chronos2")


def _parse_tokens(values: Sequence[str] | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if not values:
        return default
    out: list[str] = []
    for item in values:
        for tok in item.split(","):
            tok = tok.strip()
            if tok and tok not in out:
                out.append(tok)
    return tuple(out)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _check_finite_record(rec: Mapping[str, Any]) -> None:
    for k, v in rec.items():
        if v is None or isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and not math.isfinite(float(v)):
            raise ValueError(f"Non-finite metric {k}={v} in subtask {rec.get('key')}")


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


def _format_summary_table(records: Sequence[Mapping[str, Any]]) -> str:
    headers = [
        "key", "method", "scope", "prov", "n_orig",
        "1s", "3s", "5s", "mean_all", "fus_p50", "e2e_p50",
    ]
    rows: list[list[str]] = []
    for r in records:
        fp = r.get("fusion_bs1_ms_p50")
        ep = r.get("e2e_online_bs1_ms_p50")
        rows.append([
            str(r["key"]),
            str(r["fusion_method"]),
            str(r["cal_scope"]),
            str(r["test_provenance"]),
            str(r["n_origins"]),
            f"{r['ortho_rad_1s']:.4f}",
            f"{r['ortho_rad_3s']:.4f}",
            f"{r['ortho_rad_5s']:.4f}",
            f"{r['ortho_rad_mean_all']:.4f}",
            "-" if fp is None else f"{float(fp):.3f}",
            "-" if ep is None else f"{float(ep):.3f}",
        ])
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)] if rows else [len(h) for h in headers]
    fmt = lambda cols: "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)) + " |"  # noqa: E731
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    return "\n".join([fmt(headers), sep, *(fmt(r) for r in rows)])


def _subtask_key(ds: str, sp: str, base_model: str, sal_source: str, fusion_method: str, variant: str) -> str:
    return f"{ds}__{sp}__{base_model}__{sal_source}__{fusion_method}__{variant}"


def _test_provenance_for(sp: str, ds: str, sal_source: str) -> str:
    if sp == "val":
        return "val_calibration"
    if sal_source == "cb_sal":
        return "unseen_cb_sal_holdout"
    if ds == "xu_pami18":
        return "unseen_official_holdout"
    return "already_seen_2026_12_07"


def _parse_dir_specs(
    raw_items: Sequence[str] | None,
    default_paths: Sequence[Path],
    *,
    forbid_test_basename: bool,
    flag_name: str,
) -> tuple[list[Path], dict[str, list[Path]]]:
    tokens = _parse_tokens(raw_items, ()) if raw_items else tuple(str(p) for p in default_paths)
    global_dirs: list[Path] = []
    per_ds: dict[str, list[Path]] = {}
    for tok in tokens:
        if "=" in tok and tok.split("=", 1)[0] in DATASETS:
            ds_name, raw_p = tok.split("=", 1)
            p = Path(raw_p).expanduser()
            if forbid_test_basename and "test" in p.name.lower():
                raise ValueError(f"Refusing test RunDir {p} in --mode val_cal ({flag_name})")
            per_ds.setdefault(ds_name, []).append(p)
        else:
            p = Path(tok).expanduser()
            if forbid_test_basename and "test" in p.name.lower():
                raise ValueError(f"Refusing test RunDir {p} in --mode val_cal ({flag_name})")
            global_dirs.append(p)
    return global_dirs, per_ds


def _candidate_dirs_for(ds: str, global_dirs: Sequence[Path], per_ds: Mapping[str, Sequence[Path]]) -> list[Path]:
    return [*per_ds.get(ds, ()), *global_dirs]


def _resolve_cell_across_dirs(
    ds: str,
    cell_key: str,
    global_dirs: Sequence[Path],
    per_ds: Mapping[str, Sequence[Path]],
    *,
    require_pred_xyz: bool = False,
) -> tuple[Path, Path] | None:
    for rdir in _candidate_dirs_for(ds, global_dirs, per_ds):
        cpath = rdir / "cells" / f"{cell_key}.npz"
        if not cpath.is_file():
            continue
        if require_pred_xyz:
            with np.load(cpath) as d:
                if "pred_xyz_q50" not in d:
                    continue
        return rdir, cpath
    return None


def _align_trace_all(
    tr_mat: np.ndarray,
    trace_vids: Sequence[str],
    trace_usrs: Sequence[str],
    entries: Sequence[SplitEntry],
) -> np.ndarray:
    """Align `(T_traces, H)` trace errors to exact `entries` `(video_id, user_id)` order."""
    tr = np.asarray(tr_mat, dtype=np.float64)
    tmap = {(str(v), str(u)): float(np.mean(tr[i])) for i, (v, u) in enumerate(zip(trace_vids, trace_usrs))}
    return np.asarray([tmap[(str(e.video_id), str(e.user_id))] for e in entries], dtype=np.float64)


def _align_agg_trace_all(agg_arrays: Mapping[str, Any], entries: Sequence[SplitEntry]) -> np.ndarray:
    return _align_trace_all(
        agg_arrays["trace_ortho_rad_mean"],
        [str(v) for v in agg_arrays["trace_video_ids"].tolist()],
        [str(u) for u in agg_arrays["trace_user_ids"].tolist()],
        entries,
    )


def _load_trace_errors_subset(
    npz_path: Path,
    expected_entries: Sequence[SplitEntry],
    *,
    allow_subset: bool,
) -> np.ndarray:
    with np.load(npz_path) as d:
        errs = np.asarray(d["trace_ortho_rad_mean"], dtype=np.float64)
        vids = [str(v) for v in d["trace_video_ids"].tolist()]
        uids = [str(u) for u in d["trace_user_ids"].tolist()]
    tmap = {(v, u): errs[i] for i, (v, u) in enumerate(zip(vids, uids))}
    exp_keys = [(str(e.video_id), str(e.user_id)) for e in expected_entries]
    if not allow_subset and set(tmap) != set(exp_keys):
        raise AssertionError(f"Trace set mismatch in {npz_path}: got {len(tmap)}, expected {len(exp_keys)}")
    missing = [k for k in exp_keys if k not in tmap]
    if missing:
        raise AssertionError(f"Missing expected traces in {npz_path}: {missing[:5]}")
    return np.stack([tmap[k] for k in exp_keys], axis=0)


def _load_stored_pred_cell(
    *,
    ds: str,
    cell_key: str,
    dir_specs: tuple[list[Path], dict[str, list[Path]]],
    expected_vids: Sequence[str],
    expected_usrs: Sequence[str],
    expected_orig_idx: np.ndarray,
    allow_quick_subset: bool,
    resolved_inputs: dict[str, dict[str, str]],
    need_spread: bool = False,
    missing_hint: str = "",
) -> dict[str, Any]:
    found = _resolve_cell_across_dirs(ds, cell_key, *dir_specs, require_pred_xyz=True)
    if found is None:
        hint = f" {missing_hint}" if missing_hint else ""
        raise FileNotFoundError(
            f"Missing stored pred_xyz_q50 cell {cell_key}.npz across dirs {_candidate_dirs_for(ds, *dir_specs)}.{hint}"
        )
    rdir, npz_path = found
    resolved_inputs[cell_key] = {"path": str(npz_path), "sha256": _sha256_file(npz_path)}

    with np.load(npz_path) as d:
        req = ["pred_xyz_q50", "origin_video_ids", "origin_user_ids", "origin_indices"]
        if need_spread:
            req.append("pred_spread_rad")
        for field in req:
            if field not in d:
                raise KeyError(f"Cell {npz_path} missing required field {field!r}")
        c_vids = [str(v) for v in d["origin_video_ids"].tolist()]
        c_usrs = [str(u) for u in d["origin_user_ids"].tolist()]
        c_orig = np.asarray(d["origin_indices"], dtype=np.int64)

        exact_match = (
            len(c_vids) == len(expected_vids)
            and c_vids == list(expected_vids)
            and c_usrs == list(expected_usrs)
            and np.array_equal(c_orig, expected_orig_idx)
        )
        if exact_match:
            sel_idx = None
        elif allow_quick_subset and len(c_vids) >= len(expected_vids):
            lookup = {(v, u, int(o)): i for i, (v, u, o) in enumerate(zip(c_vids, c_usrs, c_orig.tolist()))}
            try:
                sel_idx = np.array(
                    [lookup[(str(v), str(u), int(o))] for v, u, o in zip(expected_vids, expected_usrs, expected_orig_idx.tolist())],
                    dtype=np.int64,
                )
            except KeyError as err:
                raise AssertionError(f"Quick subset origin {err} missing from {npz_path}") from err
        else:
            raise AssertionError(
                f"Origin alignment mismatch in {npz_path}: cell={len(c_vids)} vs windows={len(expected_vids)}"
            )

        raw_xyz = np.asarray(d["pred_xyz_q50"], dtype=np.float64)
        if sel_idx is not None:
            raw_xyz = raw_xyz[sel_idx]
        pred_xyz = normalize_xyz(raw_xyz)
        max_norm_err = float(np.max(np.abs(np.linalg.norm(pred_xyz, axis=-1) - 1.0)))
        if max_norm_err >= 1e-12:
            raise AssertionError(f"pred_xyz normalization error {max_norm_err:.3e} >= 1e-12 in {npz_path}")

        pred_spread = None
        if "pred_spread_rad" in d:
            raw_sp = np.asarray(d["pred_spread_rad"], dtype=np.float64)
            if sel_idx is not None:
                raw_sp = raw_sp[sel_idx]
            pred_spread = np.clip(raw_sp, 0.0, np.pi)

        trace_errs = None
        if sel_idx is None and "trace_ortho_rad_mean" in d and "trace_video_ids" in d and "trace_user_ids" in d:
            trace_errs = np.asarray(d["trace_ortho_rad_mean"], dtype=np.float64)
            trace_vids = [str(v) for v in d["trace_video_ids"].tolist()]
            trace_usrs = [str(u) for u in d["trace_user_ids"].tolist()]
        else:
            trace_errs = None
            trace_vids, trace_usrs = None, None

    rec = {} if sel_idx is not None else _read_jsonl_by_key(rdir / "metrics.jsonl").get(cell_key, {})
    return {
        "cell_key": cell_key,
        "pred_xyz": pred_xyz,
        "pred_spread_rad": pred_spread,
        "trace_ortho_rad_mean": trace_errs,
        "trace_video_ids": trace_vids,
        "trace_user_ids": trace_usrs,
        "metrics_record": rec,
    }


def _load_baseline_rec_and_traces(
    *,
    ds: str,
    cell_key: str,
    dir_specs: tuple[list[Path], dict[str, list[Path]]],
    entries: Sequence[SplitEntry],
    allow_subset: bool,
    resolved_inputs: dict[str, dict[str, str]],
) -> tuple[dict[str, Any] | None, np.ndarray | None]:
    found = _resolve_cell_across_dirs(ds, cell_key, *dir_specs)
    if found is None:
        return None, None
    rdir, cpath = found
    resolved_inputs[cell_key] = {"path": str(cpath), "sha256": _sha256_file(cpath)}
    tr_mat = _load_trace_errors_subset(cpath, entries, allow_subset=allow_subset)
    tr_all = np.mean(tr_mat, axis=1)
    rec = _read_jsonl_by_key(rdir / "metrics.jsonl").get(cell_key)
    if rec is None or allow_subset:
        rec = {
            "key": cell_key,
            "ortho_rad_mean_all": float(np.mean(tr_all)),
            "ortho_rad_5s": float(np.mean(tr_mat[:, 24])),
            "ortho_rad_1s": float(np.mean(tr_mat[:, 4])),
        }
    return rec, tr_all


def _compose_latency_summary(
    *,
    fusion_sec: float,
    n_origins: int,
    fusion_p50: float | None,
    fusion_p95: float | None,
    s1_rec: Mapping[str, Any] | None,
    is_static_control: bool,
) -> dict[str, Any]:
    s1_p50 = None if (is_static_control or not s1_rec) else s1_rec.get("online_bs1_ms_p50")
    s1_p95 = None if (is_static_control or not s1_rec) else s1_rec.get("online_bs1_ms_p95")
    s1_per_orig = None if (is_static_control or not s1_rec) else s1_rec.get("latency_ms_per_origin")
    s1_gpu = None if (is_static_control or not s1_rec) else s1_rec.get("gpu_name")

    e2e_p50 = None if (fusion_p50 is None or s1_p50 is None) else round(float(s1_p50) + float(fusion_p50), 6)
    e2e_p95 = None if (fusion_p95 is None or s1_p95 is None) else round(float(s1_p95) + float(fusion_p95), 6)
    meets_rt = None if e2e_p95 is None else bool(e2e_p95 < REALTIME_BUDGET_MS)
    return {
        "fusion_sec": round(float(fusion_sec), 6),
        "latency_ms_per_origin": round((float(fusion_sec) * 1000.0) / float(max(1, n_origins)), 6),
        "fusion_bs1_ms_p50": fusion_p50,
        "fusion_bs1_ms_p95": fusion_p95,
        "s1_online_bs1_ms_p50": s1_p50,
        "s1_online_bs1_ms_p95": s1_p95,
        "s1_latency_ms_per_origin": s1_per_orig,
        "e2e_online_bs1_ms_p50": e2e_p50,
        "e2e_online_bs1_ms_p95": e2e_p95,
        "meets_5hz_realtime": meets_rt,
        "realtime_budget_ms": REALTIME_BUDGET_MS,
        "s1_gpu_name": s1_gpu,
    }


def _apply_variant_to_params_b3(params: Mapping[str, Any], variant: str) -> dict[str, Any]:
    p = dict(params)
    horizon = len(p["w_motion"])
    if variant == "main":
        return p
    if variant == "ablate_no_neighbor":
        p.update(
            {
                "geom": "chordal",
                "w_motion": [1.0] * horizon,
                "w_neighbor": [0.0] * horizon,
                "w_third": [0.0] * horizon,
                "third_anchor": "none",
                "eta_max": 0.0,
                "gamma_u": 0.0,
                "gamma_d": 0.0,
                "alpha_max": 0.0,
            }
        )
        return p
    if variant == "ablate_pure_neighbor":
        p.update(
            {
                "geom": "chordal",
                "w_motion": [0.0] * horizon,
                "w_neighbor": [1.0] * horizon,
                "w_third": [0.0] * horizon,
                "third_anchor": "none",
                "eta_max": 0.0,
                "gamma_u": 0.0,
                "gamma_d": 0.0,
                "alpha_max": 0.0,
            }
        )
        return p
    if variant == "ablate_equal_weights":
        p.update(
            {
                "geom": "chordal",
                "w_motion": [0.5] * horizon,
                "w_neighbor": [0.5] * horizon,
                "w_third": [0.0] * horizon,
                "third_anchor": "none",
                "eta_max": 0.0,
                "gamma_u": 0.0,
                "gamma_d": 0.0,
                "alpha_max": 0.0,
            }
        )
        return p
    raise ValueError(f"Unsupported variant {variant!r}")


def _evaluate_and_save_subtask(
    *,
    run: RunDir,
    key: str,
    ds: str,
    sp: str,
    base_model: str,
    coord: str,
    m_hist: int,
    sal_source: str,
    fusion_method: str,
    variant: str,
    cal_scope: str,
    test_provenance: str,
    frozen_spec_sha256: str | None,
    params: Mapping[str, Any],
    s1_parent_key: str | None,
    derived_from_key: str | None,
    pred_xyz_64: np.ndarray,
    pred_spread_64: np.ndarray,
    gt_xyz: np.ndarray,
    vid_ids: Sequence[str],
    usr_ids: Sequence[str],
    orig_idx: np.ndarray,
    entries: Sequence[SplitEntry],
    n_norm_fallbacks: int,
    fusion_sec: float,
    fusion_p50: float | None,
    fusion_p95: float | None,
    s1_rec: Mapping[str, Any] | None,
    save_preds: bool,
    cfg: ProtocolConfig,
    t0: float,
) -> tuple[dict[str, Any], np.ndarray]:
    if not np.all(np.isfinite(pred_xyz_64)):
        raise ValueError(f"Non-finite fused predictions in {key}")
    max_norm_err = float(np.max(np.abs(np.linalg.norm(pred_xyz_64, axis=-1) - 1.0)))
    if max_norm_err >= 1e-6:
        raise ValueError(f"Fused predictions not unit-normalized in {key}: max_norm_err={max_norm_err:.3e}")

    agg = aggregate_horizon_metrics(pred_xyz_64, gt_xyz, video_ids=vid_ids, user_ids=usr_ids, cfg=cfg)
    arrays = dict(agg["arrays"])
    if save_preds:
        arrays.update(
            {
                "pred_xyz_q50": pred_xyz_64.astype(np.float16),
                "pred_spread_rad": pred_spread_64.astype(np.float16),
                "origin_video_ids": np.asarray([str(v) for v in vid_ids], dtype=str),
                "origin_user_ids": np.asarray([str(u) for u in usr_ids], dtype=str),
                "origin_indices": np.asarray(orig_idx, dtype=np.int64),
            }
        )

    n_origins = int(pred_xyz_64.shape[0])
    lat_summary = _compose_latency_summary(
        fusion_sec=fusion_sec,
        n_origins=n_origins,
        fusion_p50=fusion_p50,
        fusion_p95=fusion_p95,
        s1_rec=s1_rec,
        is_static_control=(base_model == "static"),
    )
    run.save_arrays(key, **arrays)

    record = {
        "key": key,
        "dataset": ds,
        "split": sp,
        "base_model": base_model,
        "coord": coord,
        "m_history": int(m_hist),
        "sal_source": sal_source,
        "fusion_method": fusion_method,
        "variant": variant,
        "cal_scope": cal_scope,
        "test_provenance": test_provenance,
        "frozen_spec_sha256": frozen_spec_sha256,
        "s1_parent_key": s1_parent_key,
        "derived_from_key": derived_from_key,
        "params": dict(params),
        "n_videos": len({e.video_id for e in entries}),
        "n_users": len({e.user_id for e in entries}),
        "n_traces": len(entries),
        "n_origins": n_origins,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "n_norm_fallbacks": int(n_norm_fallbacks),
        "max_norm_err": max_norm_err,
        **agg["summary"],
        **lat_summary,
    }
    _check_finite_record(record)
    run.append_metrics(record)
    trace_all = _align_agg_trace_all(agg["arrays"], entries)
    return record, trace_all


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Batch 3 pure-CPU neighbor-TSFM horizon-adaptive fusion.")
    parser.add_argument("--mode", choices=["val_cal", "test_frozen"], default="val_cal")
    parser.add_argument("--sal-source", type=str, default="gt_sal", help="gt_sal (neighbor+TSFM) or cb_sal (new-video hook).")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--coord", type=str, default=None)
    parser.add_argument("--m-history", type=int, default=None)
    parser.add_argument("--cal-scopes", nargs="+", default=None)
    parser.add_argument("--include-static-control", dest="include_static_control", action="store_true", default=True)
    parser.add_argument("--no-static-control", dest="include_static_control", action="store_false")
    parser.add_argument("--include-sal-candidate", dest="include_sal_candidate", action="store_true", default=True)
    parser.add_argument("--no-sal-candidate", dest="include_sal_candidate", action="store_false")
    parser.add_argument("--ablations", nargs="+", default=None)
    parser.add_argument("--s0-run-dirs", nargs="+", default=None)
    parser.add_argument("--s1-zeroshot-dirs", nargs="+", default=None)
    parser.add_argument("--s1-content-cf-dirs", nargs="+", default=None)
    parser.add_argument("--pred-cache-dirs", nargs="+", default=None)
    parser.add_argument("--b2-baselines-dirs", nargs="+", default=None)
    parser.add_argument("--frozen-spec", type=Path, default=None)
    parser.add_argument("--latency-probe", dest="latency_probe", action="store_true", default=True)
    parser.add_argument("--no-latency-probe", dest="latency_probe", action="store_false")
    parser.add_argument("--save-preds", dest="save_preds", action="store_true", default=None)
    parser.add_argument("--no-save-preds", dest="save_preds", action="store_false")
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
    sal_source = validate_sal_source(str(args.sal_source).split(",")[0].strip())

    if args.summary_only:
        default_rn = f"quick_{sal_source}" if args.quick else f"{args.mode}_{sal_source}"
        run = RunDir("exp_b3_neighbor_blend", args.run_name or default_rn, root=res_root)
        records = run.read_metrics()
        if not records:
            raise FileNotFoundError(f"No metrics found in {run.metrics_file}")
        for r in records:
            _check_finite_record(r)
        print(_format_summary_table(records))
        gate_p = run.path / ("test_gate_check.json" if args.mode == "test_frozen" else "val_gate_report.json")
        if gate_p.is_file():
            print(f"\nGate artifact: {gate_p}")
            print(gate_p.read_text(encoding="utf-8"))
        return 0

    explicit_splits = _parse_tokens(args.splits, ()) if args.splits else None
    forbid_test = args.mode == "val_cal"

    if args.mode == "val_cal":
        if args.frozen_spec is not None:
            raise ValueError("--frozen-spec is forbidden in --mode val_cal")
        if explicit_splits is not None and any(sp != "val" for sp in explicit_splits):
            raise ValueError(f"--mode val_cal hard-locks splits=('val',); got {explicit_splits}")
        active_splits = ("val",)
        default_s0 = [res_root / "exp0_baselines" / "main", res_root / "exp0_baselines" / "xu_pami18"]
        default_s1_zs = [res_root / "exp1_zeroshot" / "val_grid", res_root / "exp1_zeroshot" / "xu_val"]
        default_s1_cf = [res_root / "exp1_content_cf" / "val_dev", res_root / "exp1_content_cf" / "xu_val"]
        default_pc = [res_root / "exp_b3_pred_cache" / ("quick" if args.quick else "val_preds")]
        default_b2 = [res_root / "exp_b2_baselines" / "val_cal", res_root / "exp_b2_baselines" / "val_cal_xu"]
        frozen_spec_in: dict[str, Any] = {}
        frozen_sha256: str | None = None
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
        frozen_sha256 = _sha256_file(frozen_path)
        frozen_spec_in = json.loads(frozen_path.read_text(encoding="utf-8"))
        if frozen_spec_in.get("val_gate_verdict") != "PASS_TO_FREEZE":
            raise RuntimeError(
                f"Refusing --mode test_frozen: val_gate_verdict={frozen_spec_in.get('val_gate_verdict')!r} != 'PASS_TO_FREEZE'"
            )
        if str(frozen_spec_in.get("sal_source", sal_source)) != sal_source:
            raise ValueError(
                f"--sal-source={sal_source!r} mismatches frozen_spec sal_source={frozen_spec_in.get('sal_source')!r}"
            )
        active_splits = ("test",) if explicit_splits is None else explicit_splits
        default_s0 = [res_root / "exp0_baselines" / "main", res_root / "exp0_baselines" / "xu_pami18"]
        default_s1_zs = [res_root / "exp1_zeroshot" / "test_frozen", res_root / "exp1_zeroshot" / "xu_test"]
        default_s1_cf = [res_root / "exp1_content_cf" / "test_frozen", res_root / "exp1_content_cf" / "xu_test"]
        default_pc = []
        default_b2 = [res_root / "exp_b2_baselines" / "test_frozen", res_root / "exp_b2_baselines" / "test_frozen_xu"]

    s0_dirs = _parse_dir_specs(args.s0_run_dirs, default_s0, forbid_test_basename=forbid_test, flag_name="--s0-run-dirs")
    s1_zs_dirs = _parse_dir_specs(args.s1_zeroshot_dirs, default_s1_zs, forbid_test_basename=forbid_test, flag_name="--s1-zeroshot-dirs")
    s1_cf_dirs = _parse_dir_specs(args.s1_content_cf_dirs, default_s1_cf, forbid_test_basename=forbid_test, flag_name="--s1-content-cf-dirs")
    pc_dirs = _parse_dir_specs(args.pred_cache_dirs, default_pc, forbid_test_basename=forbid_test, flag_name="--pred-cache-dirs")
    b2_dirs = _parse_dir_specs(args.b2_baselines_dirs, default_b2, forbid_test_basename=forbid_test, flag_name="--b2-baselines-dirs")
    pred_and_b2_dirs = (pc_dirs[0] + b2_dirs[0], {ds: pc_dirs[1].get(ds, []) + b2_dirs[1].get(ds, []) for ds in DATASETS})

    datasets = _parse_tokens(args.datasets, B3_ALL_DATASETS)
    for ds in datasets:
        if ds not in DATASETS:
            raise ValueError(f"Unknown dataset {ds!r}; choose from {sorted(DATASETS)}")

    if args.mode == "val_cal":
        models = _parse_tokens(args.models, DEFAULT_MODELS)
        for mod in models:
            if mod not in MODEL_REGISTRY:
                raise ValueError(f"Unknown model {mod!r}; choose from {sorted(MODEL_REGISTRY)}")
        coord = validate_coord_mode(args.coord or "xyz_renorm")
        m_hist = int(args.m_history if args.m_history is not None else 15)
        cal_scopes = _parse_tokens(args.cal_scopes, ("per_dataset", "pooled"))
        for sc in cal_scopes:
            validate_cal_scope(sc)
        save_preds = bool(args.save_preds) if args.save_preds is not None else False
        run_name = args.run_name or (f"quick_{sal_source}" if args.quick else f"val_cal_{sal_source}")
    else:
        spec_models = tuple(str(m) for m in frozen_spec_in["models"])
        models = _parse_tokens(args.models, spec_models)
        for mod in models:
            if mod not in spec_models:
                raise ValueError(f"Model {mod!r} not in frozen_spec['models']={spec_models}")
        coord = validate_coord_mode(args.coord or str(frozen_spec_in["coord"]))
        if coord != str(frozen_spec_in["coord"]):
            raise ValueError(f"--coord={coord!r} mismatches frozen_spec coord={frozen_spec_in['coord']!r}")
        m_hist = int(args.m_history if args.m_history is not None else frozen_spec_in["m_history"])
        if m_hist != int(frozen_spec_in["m_history"]):
            raise ValueError(f"--m-history={m_hist} mismatches frozen_spec m_history={frozen_spec_in['m_history']}")
        cal_scopes = (validate_cal_scope(str(frozen_spec_in["cal_scope"])),)
        save_preds = bool(args.save_preds) if args.save_preds is not None else True
        run_name = args.run_name or f"test_frozen_{sal_source}"

    vpf_data_dir = (args.data_dir or data_root()).expanduser()
    run = RunDir("exp_b3_neighbor_blend", run_name, root=res_root)
    setup_logging(run.path / "log.txt")

    config_payload = {
        "protocol": dataclasses.asdict(cfg),
        "mode": args.mode,
        "quick": bool(args.quick),
        "sal_source": sal_source,
        "datasets": list(datasets),
        "splits": list(active_splits),
        "models": list(models),
        "coord": coord,
        "m_history": int(m_hist),
        "cal_scopes": list(cal_scopes),
        "include_static_control": bool(args.include_static_control),
        "include_sal_candidate": bool(args.include_sal_candidate and sal_source == "gt_sal"),
        "latency_probe": bool(args.latency_probe),
        "save_preds": bool(save_preds),
        "frozen_spec_sha256": frozen_sha256,
    }
    run.write_config(
        config_payload,
        resume=args.resume,
        ignore_keys=("datasets", "models", "ablations", "latency_probe", "save_preds"),
    )

    done = run.done_keys() if args.resume else set()
    rec_by_key = _read_jsonl_by_key(run.metrics_file)
    resolved_inputs: dict[str, dict[str, str]] = {}
    q_arr = fibonacci_sphere(cfg.FOV_QUADRATURE_POINTS) if sal_source == "cb_sal" else None

    window_cache: dict[tuple[str, str], tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]] = {}
    s1_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    nbr_cache: dict[tuple[str, str], dict[str, Any]] = {}
    sal_cache: dict[tuple[str, str], np.ndarray | None] = {}

    def _get_windows(ds: str, sp: str):
        ck = (ds, sp)
        if ck not in window_cache:
            entries = load_split(ds, sp, root=vpf_data_dir)
            if args.quick:
                entries = select_quick_subset(entries, max_videos=2, max_users=5)
            hist, gt, vids, usrs, orig_idx = load_split_windows_with_indices(
                ds, entries, m_history=m_hist, horizon=cfg.HORIZON_STEPS, root=vpf_data_dir, cfg=cfg
            )
            if hist.shape[0] == 0:
                raise RuntimeError(f"Split {ds}/{sp} yielded zero valid origins")
            window_cache[ck] = (entries, hist, gt, vids, usrs, orig_idx)
        return window_cache[ck]

    def _get_s1(ds: str, sp: str, mod: str) -> dict[str, Any]:
        ck = (ds, sp, mod)
        if ck not in s1_cache:
            _, _, _, vids, usrs, orig_idx = _get_windows(ds, sp)
            s1_key = f"{ds}__{sp}__{mod}__{coord}__m{m_hist}"
            s1_cache[ck] = _load_stored_pred_cell(
                ds=ds,
                cell_key=s1_key,
                dir_specs=s1_zs_dirs,
                expected_vids=vids,
                expected_usrs=usrs,
                expected_orig_idx=orig_idx,
                allow_quick_subset=bool(args.quick),
                resolved_inputs=resolved_inputs,
                need_spread=True,
            )
        return s1_cache[ck]

    def _get_sal_peak1(ds: str, sp: str, *, required: bool) -> np.ndarray | None:
        ck = (ds, sp)
        if ck not in sal_cache:
            entries, _, _, vids, usrs, orig_idx = _get_windows(ds, sp)
            sal_key = f"{ds}__{sp}__sal_only_peak1__{sal_source}__peak1__factual"
            found = _resolve_cell_across_dirs(ds, sal_key, *s1_cf_dirs, require_pred_xyz=True)
            if found is not None:
                loaded = _load_stored_pred_cell(
                    ds=ds, cell_key=sal_key, dir_specs=s1_cf_dirs,
                    expected_vids=vids, expected_usrs=usrs, expected_orig_idx=orig_idx,
                    allow_quick_subset=bool(args.quick), resolved_inputs=resolved_inputs,
                )
                sal_cache[ck] = loaded["pred_xyz"]
            elif sal_source == "cb_sal":
                # New-video hook: compute cb_sal peak1 directly from <data_dir>/<ds>/saliency/cb_sal.
                assert q_arr is not None
                pk1_by_pair: dict[tuple[str, str], np.ndarray] = {}
                for vid in sorted({e.video_id for e in entries}):
                    smap = load_saliency_map(ds, vid, user_id=None, signal="cb_sal", root=vpf_data_dir, cfg=cfg, q=q_arr)
                    pk1_by_pair[(vid, "*")] = extract_spherical_saliency_features(smap, q=q_arr)["peak1_xyz"]
                pair_keys = [(str(v), "*") for v in vids]
                sal_cache[ck] = normalize_xyz(
                    gather_origin_slices(pk1_by_pair, pair_keys, orig_idx, horizon=cfg.HORIZON_STEPS)
                )
            elif required:
                raise FileNotFoundError(f"Required stored saliency cell {sal_key}.npz missing")
            else:
                sal_cache[ck] = None
        return sal_cache[ck]

    def _get_neighbor_or_cbsal(ds: str, sp: str) -> dict[str, Any]:
        ck = (ds, sp)
        if ck not in nbr_cache:
            entries, _, gt, vids, usrs, orig_idx = _get_windows(ds, sp)
            if sal_source == "cb_sal":
                pk1 = _get_sal_peak1(ds, sp, required=True)
                assert pk1 is not None
                agg_s = aggregate_horizon_metrics(pk1, gt, video_ids=vids, user_ids=usrs, cfg=cfg)
                nbr_cache[ck] = {
                    "pred_xyz": pk1,
                    "trace_ortho_rad_mean": agg_s["arrays"]["trace_ortho_rad_mean"],
                    "trace_video_ids": [str(v) for v in agg_s["arrays"]["trace_video_ids"].tolist()],
                    "trace_user_ids": [str(u) for u in agg_s["arrays"]["trace_user_ids"].tolist()],
                    "metrics_record": agg_s["summary"],
                }
            else:
                cub_key = f"{ds}__{sp}__cub360_style__gt_sal"
                loaded = _load_stored_pred_cell(
                    ds=ds,
                    cell_key=cub_key,
                    dir_specs=pred_and_b2_dirs,
                    expected_vids=vids,
                    expected_usrs=usrs,
                    expected_orig_idx=orig_idx,
                    allow_quick_subset=bool(args.quick),
                    resolved_inputs=resolved_inputs,
                    missing_hint="Run scripts/exp_b3_pred_cache.py first to materialize val pred_xyz_q50.",
                )
                if loaded["trace_ortho_rad_mean"] is None or not loaded["metrics_record"]:
                    agg_c = aggregate_horizon_metrics(loaded["pred_xyz"], gt, video_ids=vids, user_ids=usrs, cfg=cfg)
                    loaded["trace_ortho_rad_mean"] = agg_c["arrays"]["trace_ortho_rad_mean"]
                    loaded["trace_video_ids"] = [str(v) for v in agg_c["arrays"]["trace_video_ids"].tolist()]
                    loaded["trace_user_ids"] = [str(u) for u in agg_c["arrays"]["trace_user_ids"].tolist()]
                    loaded["metrics_record"] = agg_c["summary"]
                nbr_cache[ck] = loaded
        return nbr_cache[ck]

    def _static_and_sal_recs(ds: str, sp: str) -> tuple[dict[str, Any], np.ndarray, dict[str, Any] | None, np.ndarray | None]:
        entries, hist, gt, vids, usrs, _ = _get_windows(ds, sp)
        st_r, st_t = _load_baseline_rec_and_traces(
            ds=ds, cell_key=f"{ds}__{sp}__static", dir_specs=s0_dirs,
            entries=entries, allow_subset=bool(args.quick), resolved_inputs=resolved_inputs,
        )
        if st_r is None or st_t is None:
            p_st = np.repeat(normalize_xyz(hist[:, -1, :])[:, None, :], cfg.HORIZON_STEPS, axis=1)
            agg_st = aggregate_horizon_metrics(p_st, gt, video_ids=vids, user_ids=usrs, cfg=cfg)
            st_r = agg_st["summary"]
            st_t = _align_agg_trace_all(agg_st["arrays"], entries)

        sal_key = f"{ds}__{sp}__sal_only_peak1__{sal_source}__peak1__factual"
        sal_r, sal_t = _load_baseline_rec_and_traces(
            ds=ds, cell_key=sal_key, dir_specs=s1_cf_dirs,
            entries=entries, allow_subset=bool(args.quick), resolved_inputs=resolved_inputs,
        )
        if (sal_r is None or sal_t is None) and sal_source == "cb_sal":
            pk1 = _get_sal_peak1(ds, sp, required=True)
            assert pk1 is not None
            agg_sal = aggregate_horizon_metrics(pk1, gt, video_ids=vids, user_ids=usrs, cfg=cfg)
            sal_r = agg_sal["summary"]
            sal_t = _align_agg_trace_all(agg_sal["arrays"], entries)
        return st_r, st_t, sal_r, sal_t

    # =========================================================================
    # MODE 1: VAL_CAL (strictly on `val`, zero test contact)
    # =========================================================================
    if args.mode == "val_cal":
        sp = "val"
        primary_model = B3_PRIMARY_MODEL if B3_PRIMARY_MODEL in models else models[0]
        include_sal_cand = bool(args.include_sal_candidate and sal_source == "gt_sal")

        cub_val_rec: dict[str, Any] = {}
        cub_val_tr: dict[str, np.ndarray] = {}
        cub_val_mean: dict[str, float] = {}
        pos_val_rec: dict[str, Any] = {}
        pos_val_tr: dict[str, np.ndarray] = {}
        pos_val_mean: dict[str, float] = {}
        static_val_rec: dict[str, Any] = {}
        static_val_tr: dict[str, np.ndarray] = {}
        sal_val_rec: dict[str, Any] = {}
        sal_val_tr: dict[str, np.ndarray] = {}

        for ds in datasets:
            entries, _, _, _, _, _ = _get_windows(ds, sp)
            st_r, st_t, sal_r, sal_t = _static_and_sal_recs(ds, sp)
            static_val_rec[ds], static_val_tr[ds] = st_r, st_t
            if sal_r is not None and sal_t is not None:
                sal_val_rec[ds], sal_val_tr[ds] = sal_r, sal_t

            if sal_source == "gt_sal":
                # Prefer canonical B2 baseline cell metrics/traces if present, else pred_cache cell.
                cr, ct = _load_baseline_rec_and_traces(
                    ds=ds, cell_key=f"{ds}__{sp}__cub360_style__gt_sal", dir_specs=b2_dirs,
                    entries=entries, allow_subset=bool(args.quick), resolved_inputs=resolved_inputs,
                )
                if cr is None or ct is None:
                    nb_b = _get_neighbor_or_cbsal(ds, sp)
                    cr = nb_b["metrics_record"]
                    ct = _align_trace_all(nb_b["trace_ortho_rad_mean"], nb_b["trace_video_ids"], nb_b["trace_user_ids"], entries)
                cub_val_rec[ds] = cr
                cub_val_tr[ds] = ct
                cub_val_mean[ds] = float(cr["ortho_rad_mean_all"])

            pr, pt = _load_baseline_rec_and_traces(
                ds=ds, cell_key=f"{ds}__{sp}__pos_transformer__none", dir_specs=b2_dirs,
                entries=entries, allow_subset=bool(args.quick), resolved_inputs=resolved_inputs,
            )
            if pr is None or pt is None:
                pr, pt = _load_baseline_rec_and_traces(
                    ds=ds, cell_key=f"{ds}__{sp}__pos_transformer__none", dir_specs=pc_dirs,
                    entries=entries, allow_subset=bool(args.quick), resolved_inputs=resolved_inputs,
                )
            if pr is not None and pt is not None:
                pos_val_rec[ds] = pr
                pos_val_tr[ds] = pt
                pos_val_mean[ds] = float(pr["ortho_rad_mean_all"])

        def _build_val_inputs(mod: str):
            ds_inps: dict[str, dict[str, Any]] = {}
            guard_1s: dict[str, float] = {}
            s1_rec_ds: dict[str, dict[str, Any]] = {}
            s1_tr_ds: dict[str, np.ndarray] = {}
            for ds in datasets:
                entries, hist, gt, vids, usrs, orig_idx = _get_windows(ds, sp)
                static_xyz = normalize_xyz(hist[:, -1, :])
                nb_b = _get_neighbor_or_cbsal(ds, sp)
                sal_pk1 = _get_sal_peak1(ds, sp, required=False) if include_sal_cand else None

                if mod == "static":
                    pred_xyz, pred_sp = static_motion_proxy(static_xyz, horizon=cfg.HORIZON_STEPS)
                    s1_rec = dict(static_val_rec[ds])
                    s1_tr = static_val_tr[ds]
                    guard_1s[ds] = float(static_val_rec[ds]["ortho_rad_1s"])
                    s1_key = None
                else:
                    s1_b = _get_s1(ds, sp, mod)
                    pred_xyz = s1_b["pred_xyz"]
                    pred_sp = s1_b["pred_spread_rad"]
                    errs = orthodromic_distance_rad(pred_xyz, gt)
                    o1 = float(s1_b["metrics_record"].get("ortho_rad_1s", float(np.mean(errs[:, 4]))))
                    oall = float(s1_b["metrics_record"].get("ortho_rad_mean_all", float(np.mean(errs))))
                    guard_1s[ds] = o1
                    s1_rec = {"ortho_rad_1s": o1, "ortho_rad_mean_all": oall, **s1_b["metrics_record"]}
                    if s1_b["trace_ortho_rad_mean"] is not None:
                        s1_tr = _align_trace_all(s1_b["trace_ortho_rad_mean"], s1_b["trace_video_ids"], s1_b["trace_user_ids"], entries)
                    else:
                        agg_s1 = aggregate_horizon_metrics(pred_xyz, gt, video_ids=vids, user_ids=usrs, cfg=cfg)
                        s1_tr = _align_agg_trace_all(agg_s1["arrays"], entries)
                    s1_key = s1_b["cell_key"]

                s1_rec_ds[ds] = s1_rec
                s1_tr_ds[ds] = s1_tr
                ds_inps[ds] = {
                    "pred_xyz": pred_xyz,
                    "neighbor_xyz": nb_b["pred_xyz"],
                    "pred_spread_rad": pred_sp,
                    "static_xyz": static_xyz,
                    "sal_peak1_xyz": sal_pk1,
                    "gt_xyz": gt,
                    "video_ids": vids,
                    "user_ids": usrs,
                    "origin_indices": orig_idx,
                    "s1_key": s1_key,
                    "s1_metrics_record": s1_rec,
                }
            return ds_inps, guard_1s, s1_rec_ds, s1_tr_ds

        prim_inps, prim_guard_1s, prim_s1_rec, prim_s1_tr = _build_val_inputs(primary_model)
        scope_results: dict[str, Any] = {}
        gate_by_scope: dict[str, Any] = {}

        for sc in cal_scopes:
            cal_sc = calibrate_neighbor_blend_scope(
                scope=sc,
                dataset_inputs=prim_inps,
                tsfm_val_1s_by_ds=prim_guard_1s,
                cub360_val_by_ds=cub_val_mean if cub_val_mean else None,
                pos_transformer_val_by_ds=pos_val_mean if pos_val_mean else None,
                include_saliency_candidate=include_sal_cand,
                dt_sec=cfg.SAMPLING_RATE_SEC,
            )
            scope_results[sc] = cal_sc
            win = cal_sc["winner"]

            cand_rec_ds: dict[str, Any] = {}
            cand_tr_ds: dict[str, np.ndarray] = {}
            for ds in datasets:
                entries, _, gt, vids, usrs, _ = _get_windows(ds, sp)
                inp = prim_inps[ds]
                p_ds = win["params_by_ds"][ds]
                pred_f, n_fb = apply_neighbor_blend(
                    inp["pred_xyz"],
                    inp["neighbor_xyz"],
                    params=p_ds,
                    pred_spread_rad=inp["pred_spread_rad"],
                    static_xyz=inp["static_xyz"],
                    sal_peak1_xyz=inp["sal_peak1_xyz"],
                    dt_sec=cfg.SAMPLING_RATE_SEC,
                    return_fallbacks=True,
                )
                norm_err = float(np.max(np.abs(np.linalg.norm(pred_f, axis=-1) - 1.0)))
                agg_f = aggregate_horizon_metrics(pred_f, gt, video_ids=vids, user_ids=usrs, cfg=cfg)
                p50, p95 = (
                    probe_neighbor_blend_latency_bs1(
                        pred_xyz=inp["pred_xyz"],
                        neighbor_xyz=inp["neighbor_xyz"],
                        pred_spread_rad=inp["pred_spread_rad"],
                        static_xyz=inp["static_xyz"],
                        params=p_ds,
                        sal_peak1_xyz=inp["sal_peak1_xyz"],
                        dt_sec=cfg.SAMPLING_RATE_SEC,
                    )
                    if args.latency_probe
                    else (None, None)
                )
                cand_rec_ds[ds] = {
                    **agg_f["summary"],
                    "n_norm_fallbacks": n_fb,
                    "max_norm_err": norm_err,
                    "n_origins": int(gt.shape[0]),
                    "horizon_steps": cfg.HORIZON_STEPS,
                    "fusion_bs1_ms_p50": p50,
                    "fusion_bs1_ms_p95": p95,
                }
                cand_tr_ds[ds] = _align_agg_trace_all(agg_f["arrays"], entries)

            gate_by_scope[sc] = evaluate_val_gate_b3(
                datasets=datasets,
                sal_source=sal_source,
                primary_model=primary_model,
                cand_val_by_ds=cand_rec_ds,
                cand_trace_all_by_ds=cand_tr_ds,
                tsfm_val_by_ds=prim_s1_rec,
                tsfm_trace_all_by_ds=prim_s1_tr,
                static_val_by_ds=static_val_rec,
                static_trace_all_by_ds=static_val_tr,
                cub360_val_by_ds=cub_val_rec if cub_val_rec else None,
                cub360_trace_all_by_ds=cub_val_tr if cub_val_tr else None,
                pos_transformer_val_by_ds=pos_val_rec if pos_val_rec else None,
                pos_transformer_trace_all_by_ds=pos_val_tr if pos_val_tr else None,
                sal_peak1_val_by_ds=sal_val_rec if sal_val_rec else None,
                sal_peak1_trace_all_by_ds=sal_val_tr if sal_val_tr else None,
                lovo_oof_by_ds=win["lovo_per_dataset"],
                lovo_trace_all_by_ds=win["_lovo_traces_by_ds"],
            )

        scope_sel = select_scope_b3(scope_results=scope_results, gate_by_scope=gate_by_scope, datasets=datasets)
        locked_scope = scope_sel["locked_scope"]
        locked_cid = scope_sel["locked_method_id"]
        locked_method = scope_sel["locked_method_name"]
        log.info(
            "Batch 3 Val Lock (%s): method*=%s (%s) | scope*=%s | verdict=%s",
            sal_source, locked_cid, locked_method, locked_scope, scope_sel["val_gate_verdict"],
        )

        # Calibrate all active models (+ static control) under locked method* and scopes.
        all_models_cal: list[str] = list(models)
        if args.include_static_control and "static" not in all_models_cal:
            all_models_cal.append("static")

        params_by_model_scope: dict[str, dict[str, Any]] = {m: {} for m in all_models_cal}
        h0_params_by_model: dict[str, dict[str, Any]] = {}
        h0_weights_by_model_ds: dict[str, dict[str, list[float]]] = {m: {} for m in all_models_cal}
        val_metrics_msd: dict[tuple[str, str, str], dict[str, Any]] = {}
        val_inputs_by_model: dict[str, dict[str, dict[str, Any]]] = {}

        for mod in all_models_cal:
            if mod == primary_model:
                inps_m, g1s_m = prim_inps, prim_guard_1s
            else:
                inps_m, g1s_m, _, _ = _build_val_inputs(mod)
            val_inputs_by_model[mod] = inps_m

            for sc in cal_scopes:
                if mod == primary_model:
                    res_sc = scope_results[sc]
                else:
                    res_sc = calibrate_neighbor_blend_scope(
                        scope=sc,
                        dataset_inputs=inps_m,
                        tsfm_val_1s_by_ds=g1s_m,
                        cub360_val_by_ds=cub_val_mean if cub_val_mean else None,
                        pos_transformer_val_by_ds=pos_val_mean if pos_val_mean else None,
                        force_candidate_id=locked_cid,
                        include_saliency_candidate=include_sal_cand,
                        dt_sec=cfg.SAMPLING_RATE_SEC,
                    )
                win_m = res_sc["winner"]
                if sc == "pooled":
                    params_by_model_scope[mod]["pooled"] = {"pooled": dict(win_m["params_by_ds"][datasets[0]])}
                else:
                    params_by_model_scope[mod]["per_dataset"] = {ds: dict(win_m["params_by_ds"][ds]) for ds in datasets}
                for ds in datasets:
                    val_metrics_msd[(mod, sc, ds)] = dict(win_m["per_dataset"][ds])
                if sc == locked_scope:
                    h0_m = res_sc["h0"]
                    h0_params_by_model[mod] = (
                        {"pooled": dict(h0_m["params_by_ds"][datasets[0]])}
                        if sc == "pooled"
                        else {"per_dataset": {ds: dict(h0_m["params_by_ds"][ds]) for ds in datasets}}
                    )
                    for ds in datasets:
                        h0_weights_by_model_ds[mod][ds] = list(h0_m["params_by_ds"][ds]["w_motion"])

        default_abls: list[str] = []
        if locked_cid != "H0_neighbor":
            default_abls.append("ablate_simple_h0")
        if locked_scope == "per_dataset" and "pooled" in cal_scopes:
            default_abls.append("ablate_pooled_scope")
        default_abls.extend(["ablate_no_neighbor", "ablate_pure_neighbor", "ablate_equal_weights"])
        ablations = _parse_tokens(args.ablations, tuple(default_abls))

        planned_keys: list[str] = []
        for mod in all_models_cal:
            inps_m = val_inputs_by_model[mod]
            variants_m = ("main",) if mod == "static" else ("main", *ablations)
            for var in variants_m:
                if var == "ablate_pooled_scope" and "pooled" not in params_by_model_scope[mod]:
                    continue
                meth_for_var = "nblend_simple" if var == "ablate_simple_h0" else locked_method
                scope_for_var = "pooled" if var == "ablate_pooled_scope" else locked_scope

                for ds in datasets:
                    key = _subtask_key(ds, sp, mod, sal_source, meth_for_var, var)
                    planned_keys.append(key)
                    if key in done and key in rec_by_key:
                        continue

                    t0 = time.perf_counter()
                    entries, _, gt, vids, usrs, orig_idx = _get_windows(ds, sp)
                    inp = inps_m[ds]
                    if var == "ablate_simple_h0":
                        p_map = h0_params_by_model[mod]
                        p_ds = p_map["pooled"] if locked_scope == "pooled" else p_map["per_dataset"][ds]
                    elif var == "ablate_pooled_scope":
                        p_ds = params_by_model_scope[mod]["pooled"]["pooled"]
                    else:
                        p_map = params_by_model_scope[mod][locked_scope]
                        p_raw = p_map["pooled"] if locked_scope == "pooled" else p_map[ds]
                        p_ds = _apply_variant_to_params_b3(p_raw, var)

                    t_f0 = time.perf_counter()
                    pred_v, n_fb = apply_neighbor_blend(
                        inp["pred_xyz"],
                        inp["neighbor_xyz"],
                        params=p_ds,
                        pred_spread_rad=inp["pred_spread_rad"],
                        static_xyz=inp["static_xyz"],
                        sal_peak1_xyz=inp["sal_peak1_xyz"],
                        dt_sec=cfg.SAMPLING_RATE_SEC,
                        return_fallbacks=True,
                    )
                    fusion_sec = time.perf_counter() - t_f0

                    fp50, fp95 = (None, None)
                    if args.latency_probe and var in ("main", "ablate_simple_h0", "ablate_pooled_scope"):
                        fp50, fp95 = probe_neighbor_blend_latency_bs1(
                            pred_xyz=inp["pred_xyz"],
                            neighbor_xyz=inp["neighbor_xyz"],
                            pred_spread_rad=inp["pred_spread_rad"],
                            static_xyz=inp["static_xyz"],
                            params=p_ds,
                            sal_peak1_xyz=inp["sal_peak1_xyz"],
                            dt_sec=cfg.SAMPLING_RATE_SEC,
                        )

                    rec, _ = _evaluate_and_save_subtask(
                        run=run, key=key, ds=ds, sp=sp, base_model=mod, coord=coord,
                        m_hist=5 if mod == "static" else m_hist, sal_source=sal_source,
                        fusion_method=meth_for_var, variant=var, cal_scope=scope_for_var,
                        test_provenance="val_calibration", frozen_spec_sha256=None,
                        params=p_ds, s1_parent_key=inp["s1_key"], derived_from_key=None,
                        pred_xyz_64=pred_v, pred_spread_64=inp["pred_spread_rad"],
                        gt_xyz=gt, vid_ids=vids, usr_ids=usrs, orig_idx=orig_idx, entries=entries,
                        n_norm_fallbacks=n_fb, fusion_sec=fusion_sec, fusion_p50=fp50, fusion_p95=fp95,
                        s1_rec=None if mod == "static" else inp["s1_metrics_record"],
                        save_preds=save_preds, cfg=cfg, t0=t0,
                    )
                    rec_by_key[key] = rec

        missing = [k for k in planned_keys if k not in run.done_keys()]
        if missing:
            raise RuntimeError(f"Missing subtasks after val_cal: {missing}")

        # Strip private numpy buffers before JSON serialization of scope_results.
        clean_scope_results = {
            sc: {
                "scope": res["scope"],
                "lovo_degenerate": res["lovo_degenerate"],
                "tie_band_ids": res.get("tie_band_ids", [res["winner"]["candidate_id"]]),
                "candidates": res["candidates"],
                "winner": {k: v for k, v in res["winner"].items() if not str(k).startswith("_")},
            }
            for sc, res in scope_results.items()
        }
        cal_table_out = {
            "sal_source": sal_source,
            "primary_model": primary_model,
            "datasets": list(datasets),
            "models": list(all_models_cal),
            "scope_selection": scope_sel,
            "primary_scope_results": clean_scope_results,
            "val_metrics_by_model_scope_ds": {
                f"{m}__{sc}__{ds}": val_metrics_msd[(m, sc, ds)] for (m, sc, ds) in sorted(val_metrics_msd)
            },
            "h0_weights_by_model_and_ds": h0_weights_by_model_ds,
        }
        val_gate_report = {
            "schema_version": "b3.1.0",
            "sal_source": sal_source,
            "primary_model": primary_model,
            "val_gate_verdict": scope_sel["val_gate_verdict"],
            "stop_reasons": list(gate_by_scope[locked_scope]["stop_reasons"]),
            "scope_selection": scope_sel,
            "gates_by_scope": gate_by_scope,
            "locked_gate": gate_by_scope[locked_scope],
        }
        uses_sal_third = any(
            (params_by_model_scope[primary_model][locked_scope][k].get("third_anchor") == "sal_peak1")
            or (float(params_by_model_scope[primary_model][locked_scope][k].get("alpha_max", 0.0)) > 0.0)
            for k in params_by_model_scope[primary_model][locked_scope]
        )
        frozen_spec_out = {
            "schema_version": "b3.1.0",
            "val_gate_verdict": scope_sel["val_gate_verdict"],
            "sal_source": sal_source,
            "coord": coord,
            "m_history": int(m_hist),
            "datasets": list(datasets),
            "models": list(models),
            "include_static_control": bool(args.include_static_control),
            "uses_sal_third_component": bool(uses_sal_third),
            "primary_model": primary_model,
            "candidate_id": locked_cid,
            "fusion_method": locked_method,
            "cal_scope": locked_scope,
            "params_by_model": {m: params_by_model_scope[m][locked_scope] for m in models},
            "pooled_params_by_model": {
                m: params_by_model_scope[m]["pooled"] for m in models if "pooled" in params_by_model_scope[m]
            },
            "h0_params_by_model": {m: h0_params_by_model[m] for m in models},
            "static_params": params_by_model_scope["static"][locked_scope] if "static" in params_by_model_scope else None,
            "default_ablations": list(default_abls),
            "scope_selection": scope_sel,
            "val_gate": gate_by_scope[locked_scope],
            "resolved_inputs": resolved_inputs,
            "val_run_dir": str(run.path),
            "git_commit": git_commit(),
            "created_at": time.ctime(),
        }
        curves_out = build_frozen_weights_curves_b3(
            sal_source=sal_source,
            locked_method_name=locked_method,
            locked_scope=locked_scope,
            datasets=datasets,
            models=all_models_cal,
            params_by_model_and_scope=params_by_model_scope,
            val_metrics_by_model_scope_ds=val_metrics_msd,
            h0_weights_by_model_and_ds=h0_weights_by_model_ds,
            val_inputs_by_model=val_inputs_by_model,
            horizon=cfg.HORIZON_STEPS,
            dt_sec=cfg.SAMPLING_RATE_SEC,
        )

        _atomic_write_json(run.path / "calibration_table.json", cal_table_out)
        _atomic_write_json(run.path / "val_gate_report.json", val_gate_report)
        _atomic_write_json(run.path / "frozen_spec.json", frozen_spec_out)
        _atomic_write_json(run.path / "frozen_weights_curves.json", curves_out)
        cfg_file = run.path / "config.json"
        if cfg_file.is_file():
            cfg_disk = json.loads(cfg_file.read_text(encoding="utf-8"))
            cfg_disk["resolved_inputs"] = resolved_inputs
            _atomic_write_json(cfg_file, cfg_disk)
        run.mark_done({"n_subtasks": len(planned_keys), "val_gate_verdict": scope_sel["val_gate_verdict"]})

        print(_format_summary_table(run.read_metrics()))
        print(
            f"\nBatch 3 Val Gate Verdict: {scope_sel['val_gate_verdict']} | "
            f"method*={locked_method} ({locked_cid}) | cal_scope*={locked_scope} | "
            f"stop_reasons={gate_by_scope[locked_scope]['stop_reasons']}"
        )
        return 0

    # =========================================================================
    # MODE 2: TEST_FROZEN (strictly once on `test` + derived `test_4vid`, zero search)
    # =========================================================================
    locked_method = str(frozen_spec_in["fusion_method"])
    locked_scope = str(frozen_spec_in["cal_scope"])
    locked_cid = str(frozen_spec_in["candidate_id"])
    primary_model = str(frozen_spec_in.get("primary_model", B3_PRIMARY_MODEL if B3_PRIMARY_MODEL in models else models[0]))
    uses_sal_third = bool(frozen_spec_in.get("uses_sal_third_component", False))

    default_test_abls = tuple(frozen_spec_in.get("default_ablations", B3_ABLATIONS))
    ablations = _parse_tokens(args.ablations, default_test_abls)
    for ab in ablations:
        if ab not in (*B3_ABLATIONS, "ablate_simple_h0", "ablate_pooled_scope"):
            raise ValueError(f"Unknown ablation {ab!r}")

    planned_test: list[tuple[str, str, str, str, str, str, str | None]] = []
    for ds in datasets:
        ds_splits = list(active_splits)
        if (
            explicit_splits is None
            and ds == "david_mmsys18"
            and (dataset_dir(ds, root=vpf_data_dir) / "splits" / "test_4vid.csv").is_file()
        ):
            ds_splits.append("test_4vid")

        for mod in models:
            for var in ("main", *ablations):
                if var == "ablate_pooled_scope" and (locked_scope != "per_dataset" or mod not in frozen_spec_in.get("pooled_params_by_model", {})):
                    continue
                meth = "nblend_simple" if var == "ablate_simple_h0" else locked_method
                for sp in ds_splits:
                    pk = (
                        _subtask_key(ds, "test", mod, sal_source, meth, var)
                        if (ds == "david_mmsys18" and sp == "test_4vid" and "test" in ds_splits)
                        else None
                    )
                    planned_test.append((ds, sp, mod, meth, var, _subtask_key(ds, sp, mod, sal_source, meth, var), pk))

        if args.include_static_control and frozen_spec_in.get("static_params") is not None:
            for sp in ds_splits:
                pk = (
                    _subtask_key(ds, "test", "static", sal_source, locked_method, "main")
                    if (ds == "david_mmsys18" and sp == "test_4vid" and "test" in ds_splits)
                    else None
                )
                planned_test.append(
                    (ds, sp, "static", locked_method, "main", _subtask_key(ds, sp, "static", sal_source, locked_method, "main"), pk)
                )

    parent_pred_cache: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    trace_all_by_key: dict[str, np.ndarray] = {}

    for ds, sp, mod, meth, var, key, parent_key in planned_test:
        prov = _test_provenance_for(sp, ds, sal_source)
        if key in done and key in rec_by_key:
            cell_p = run.cell_path(key)
            if cell_p.is_file():
                entries_res, _, _, _, _, _ = _get_windows(ds, sp)
                trace_all_by_key[key] = _load_trace_errors_subset(
                    cell_p, entries_res, allow_subset=bool(args.quick)
                ).mean(axis=1)
            continue

        t0 = time.perf_counter()
        scope_for_var = "pooled" if var == "ablate_pooled_scope" else locked_scope

        if parent_key is not None:
            entries_t, _, gt_t, vids_t, usrs_t, orig_t = _get_windows(ds, "test")
            entries_4 = [e for e in entries_t if e.video_id in set(DAVID_V_TEST_4VID)]
            mask = np.isin(np.asarray(vids_t), list(DAVID_V_TEST_4VID))
            if parent_key in parent_pred_cache:
                p_xyz_all, p_sp_all, p_fsec = parent_pred_cache[parent_key]
            else:
                with np.load(run.cell_path(parent_key)) as pd:
                    p_xyz_all = normalize_xyz(np.asarray(pd["pred_xyz_q50"], dtype=np.float64))
                    p_sp_all = np.asarray(pd["pred_spread_rad"], dtype=np.float64)
                p_fsec = float(rec_by_key[parent_key]["fusion_sec"])
            p_rec = rec_by_key[parent_key]
            sub_pred = p_xyz_all[mask]
            prop_fsec = p_fsec * (float(sub_pred.shape[0]) / float(max(1, p_xyz_all.shape[0])))

            rec, tr_all = _evaluate_and_save_subtask(
                run=run, key=key, ds=ds, sp=sp, base_model=mod, coord=coord,
                m_hist=5 if mod == "static" else m_hist, sal_source=sal_source,
                fusion_method=meth, variant=var, cal_scope=scope_for_var, test_provenance=prov,
                frozen_spec_sha256=frozen_sha256, params=p_rec["params"],
                s1_parent_key=None if mod == "static" else f"{ds}__test_4vid__{mod}__{coord}__m{m_hist}",
                derived_from_key=parent_key, pred_xyz_64=sub_pred, pred_spread_64=p_sp_all[mask],
                gt_xyz=gt_t[mask], vid_ids=[v for v, m in zip(vids_t, mask) if bool(m)],
                usr_ids=[u for u, m in zip(usrs_t, mask) if bool(m)], orig_idx=orig_t[mask],
                entries=entries_4, n_norm_fallbacks=0, fusion_sec=prop_fsec,
                fusion_p50=p_rec.get("fusion_bs1_ms_p50"), fusion_p95=p_rec.get("fusion_bs1_ms_p95"),
                s1_rec=None if mod == "static" else {
                    "online_bs1_ms_p50": p_rec.get("s1_online_bs1_ms_p50"),
                    "online_bs1_ms_p95": p_rec.get("s1_online_bs1_ms_p95"),
                    "latency_ms_per_origin": p_rec.get("s1_latency_ms_per_origin"),
                    "gpu_name": p_rec.get("s1_gpu_name"),
                },
                save_preds=save_preds, cfg=cfg, t0=t0,
            )
            rec_by_key[key] = rec
            trace_all_by_key[key] = tr_all
            continue

        entries, hist, gt, vids, usrs, orig_idx = _get_windows(ds, sp)
        static_xyz = normalize_xyz(hist[:, -1, :])
        nb_b = _get_neighbor_or_cbsal(ds, sp)
        sal_pk1 = _get_sal_peak1(ds, sp, required=uses_sal_third) if (sal_source == "gt_sal" and uses_sal_third) else None

        if mod == "static":
            pred_in, spread_in = static_motion_proxy(static_xyz, horizon=cfg.HORIZON_STEPS)
            s1_rec = None
            s1_key = None
            st_map = frozen_spec_in["static_params"]
            p_ds = st_map["pooled"] if locked_scope == "pooled" else st_map[ds]
        else:
            s1_b = _get_s1(ds, sp, mod)
            pred_in = s1_b["pred_xyz"]
            spread_in = s1_b["pred_spread_rad"]
            s1_rec = s1_b["metrics_record"]
            s1_key = s1_b["cell_key"]
            if var == "ablate_simple_h0":
                h0_map = frozen_spec_in["h0_params_by_model"][mod]
                p_ds = h0_map["pooled"] if locked_scope == "pooled" else h0_map["per_dataset"][ds]
            elif var == "ablate_pooled_scope":
                p_ds = frozen_spec_in["pooled_params_by_model"][mod]["pooled"]
            else:
                p_map = frozen_spec_in["params_by_model"][mod]
                p_raw = p_map["pooled"] if locked_scope == "pooled" else p_map[ds]
                p_ds = _apply_variant_to_params_b3(p_raw, var)

        t_f0 = time.perf_counter()
        pred_out, n_fb = apply_neighbor_blend(
            pred_in,
            nb_b["pred_xyz"],
            params=p_ds,
            pred_spread_rad=spread_in,
            static_xyz=static_xyz,
            sal_peak1_xyz=sal_pk1,
            dt_sec=cfg.SAMPLING_RATE_SEC,
            return_fallbacks=True,
        )
        fusion_sec = time.perf_counter() - t_f0

        fp50, fp95 = (None, None)
        if args.latency_probe and var in ("main", "ablate_simple_h0", "ablate_pooled_scope"):
            fp50, fp95 = probe_neighbor_blend_latency_bs1(
                pred_xyz=pred_in,
                neighbor_xyz=nb_b["pred_xyz"],
                pred_spread_rad=spread_in,
                static_xyz=static_xyz,
                params=p_ds,
                sal_peak1_xyz=sal_pk1,
                dt_sec=cfg.SAMPLING_RATE_SEC,
            )

        rec, tr_all = _evaluate_and_save_subtask(
            run=run, key=key, ds=ds, sp=sp, base_model=mod, coord=coord,
            m_hist=5 if mod == "static" else m_hist, sal_source=sal_source,
            fusion_method=meth, variant=var, cal_scope=scope_for_var, test_provenance=prov,
            frozen_spec_sha256=frozen_sha256, params=p_ds, s1_parent_key=s1_key, derived_from_key=None,
            pred_xyz_64=pred_out, pred_spread_64=spread_in, gt_xyz=gt, vid_ids=vids, usr_ids=usrs,
            orig_idx=orig_idx, entries=entries, n_norm_fallbacks=n_fb, fusion_sec=fusion_sec,
            fusion_p50=fp50, fusion_p95=fp95, s1_rec=s1_rec, save_preds=save_preds, cfg=cfg, t0=t0,
        )
        rec_by_key[key] = rec
        trace_all_by_key[key] = tr_all
        if ds == "david_mmsys18" and sp == "test":
            parent_pred_cache[key] = (pred_out, spread_in, fusion_sec)

    missing = [item[5] for item in planned_test if item[5] not in run.done_keys()]
    if missing:
        raise RuntimeError(f"Missing subtasks after test_frozen: {missing}")

    # Post-test baseline comparison audit (`test_gate_check.json`).
    ds_sp_list = sorted({(ds, sp) for ds, sp, _, _, _, _, _ in planned_test})
    main_recs_ds_sp = {}
    main_traces_ds_sp = {}
    prov_ds_sp = {}
    base_names = (
        "cub360_style", "pos_transformer", "pos_lstm", "track_pytorch",
        "hselect", "s1_zeroshot", "static", "sal_only_peak1",
        "ablate_simple_h0", "ablate_no_neighbor", "ablate_pure_neighbor", "ablate_equal_weights",
    )
    base_recs: dict[str, dict[tuple[str, str], Any]] = {b: {} for b in base_names}
    base_traces: dict[str, dict[tuple[str, str], np.ndarray]] = {b: {} for b in base_names}

    for ds, sp in ds_sp_list:
        entries, _, gt, vids, usrs, _ = _get_windows(ds, sp)
        m_key = _subtask_key(ds, sp, primary_model, sal_source, locked_method, "main")
        main_recs_ds_sp[(ds, sp)] = rec_by_key[m_key]
        main_traces_ds_sp[(ds, sp)] = trace_all_by_key[m_key]
        prov_ds_sp[(ds, sp)] = _test_provenance_for(sp, ds, sal_source)

        st_r, st_t, sal_r, sal_t = _static_and_sal_recs(ds, sp)
        base_recs["static"][(ds, sp)], base_traces["static"][(ds, sp)] = st_r, st_t
        if sal_r is not None and sal_t is not None:
            base_recs["sal_only_peak1"][(ds, sp)], base_traces["sal_only_peak1"][(ds, sp)] = sal_r, sal_t

        s1_b = _get_s1(ds, sp, primary_model)
        base_recs["s1_zeroshot"][(ds, sp)] = s1_b["metrics_record"] or {
            "ortho_rad_mean_all": float(np.mean(orthodromic_distance_rad(s1_b["pred_xyz"], gt))),
            "ortho_rad_5s": float(np.mean(orthodromic_distance_rad(s1_b["pred_xyz"], gt)[:, 24])),
        }
        if s1_b["trace_ortho_rad_mean"] is not None:
            base_traces["s1_zeroshot"][(ds, sp)] = _align_trace_all(
                s1_b["trace_ortho_rad_mean"], s1_b["trace_video_ids"], s1_b["trace_user_ids"], entries
            )
        else:
            agg_s1 = aggregate_horizon_metrics(s1_b["pred_xyz"], gt, video_ids=vids, user_ids=usrs, cfg=cfg)
            base_traces["s1_zeroshot"][(ds, sp)] = _align_agg_trace_all(agg_s1["arrays"], entries)

        b2_key_map = [
            ("cub360_style", f"{ds}__{sp}__cub360_style__gt_sal"),
            ("pos_transformer", f"{ds}__{sp}__pos_transformer__none"),
            ("pos_lstm", f"{ds}__{sp}__pos_lstm__none"),
            ("track_pytorch", f"{ds}__{sp}__track_pytorch__{sal_source}"),
            ("hselect", f"{ds}__{sp}__hselect_{primary_model}__{sal_source}"),
        ]
        for bname, bkey in b2_key_map:
            if bname == "cub360_style" and sal_source != "gt_sal":
                continue
            br, bt = _load_baseline_rec_and_traces(
                ds=ds, cell_key=bkey, dir_specs=b2_dirs,
                entries=entries, allow_subset=False, resolved_inputs=resolved_inputs,
            )
            if br is not None and bt is not None:
                base_recs[bname][(ds, sp)] = br
                base_traces[bname][(ds, sp)] = bt

        for ab_v in ("ablate_simple_h0", "ablate_no_neighbor", "ablate_pure_neighbor", "ablate_equal_weights"):
            meth_ab = "nblend_simple" if ab_v == "ablate_simple_h0" else locked_method
            k_ab = _subtask_key(ds, sp, primary_model, sal_source, meth_ab, ab_v)
            if k_ab in rec_by_key and k_ab in trace_all_by_key:
                base_recs[ab_v][(ds, sp)] = rec_by_key[k_ab]
                base_traces[ab_v][(ds, sp)] = trace_all_by_key[k_ab]

    test_gate = evaluate_test_gate_b3(
        ds_split_pairs=ds_sp_list,
        sal_source=sal_source,
        primary_model=primary_model,
        main_rec_by_ds_sp=main_recs_ds_sp,
        main_trace_all_by_ds_sp=main_traces_ds_sp,
        baseline_recs_by_name=base_recs,
        baseline_traces_by_name=base_traces,
        provenance_by_ds_sp=prov_ds_sp,
    )
    _atomic_write_json(run.path / "test_gate_check.json", test_gate)
    _atomic_write_json(run.path / "resolved_inputs.json", resolved_inputs)
    run.mark_done(
        {
            "n_subtasks": len(planned_test),
            "fusion_method": locked_method,
            "cal_scope": locked_scope,
            "frozen_spec_sha256": frozen_sha256,
        }
    )

    print(_format_summary_table(run.read_metrics()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
