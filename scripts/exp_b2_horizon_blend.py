#!/usr/bin/env python3
"""Batch 2 Step 4 CLI: horizon-adaptive training-free spherical fusion (100% pure CPU).

Implements `--mode {val_cal, test_frozen}` with multi-RunDir resolution across Stage S0/S1
and Step 2/Step 3 baseline directories, strict test-path guards in `val_cal`, support for
both `gt_sal` and `cb_sal`, candidate ladder H0..H4, Every-Dataset Val Gate (V1-V5),
Step 6 `frozen_weights_curves.json`, and single-pass `test_frozen` + `test_gate_check.json`.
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

from vpf.baselines_ext import calibrate_horizon_select_val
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
from vpf.fusion import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    CAL_SCOPES,
    REALTIME_BUDGET_MS,
    gather_origin_slices,
    static_motion_proxy,
    validate_cal_scope,
)
from vpf.horizon_blend import (
    HBLEND_ABLATIONS,
    apply_horizon_blend,
    build_frozen_weights_curves,
    calibrate_horizon_blend_scope,
    candidate_method_name,
    evaluate_test_gate_b2,
    evaluate_val_gate_b2,
    global_sal_params_b2,
    no_conc_params_b2,
    no_content_params_b2,
    no_static_params_b2,
    no_ugate_params_b2,
    precompute_val_saliency_sweep,
    probe_horizon_blend_latency_bs1,
    select_scope_b2,
)
from vpf.io_utils import RunDir, _jsonable, git_commit, results_root, setup_logging
from vpf.metrics import aggregate_horizon_metrics, fibonacci_sphere, orthodromic_distance_rad
from vpf.models import MODEL_REGISTRY
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, normalize_xyz
from vpf.saliency import (
    BLOCK_SIZE_STEPS,
    SHUFFLE_MODES,
    build_cf_other_video_map,
    extract_spherical_saliency_features,
    get_u_train_users,
    load_saliency_map,
    validate_sal_source,
)

log = logging.getLogger("vpf.exp_b2_horizon_blend")

DEFAULT_DATASETS: tuple[str, ...] = ("david_mmsys18", "fan_nossdav17", "xu_pami18")
DEFAULT_MODELS: tuple[str, ...] = ("chronos3_base", "chronos2")
ALL_OPTIONAL_ABLATIONS: tuple[str, ...] = (
    "ablate_simple_h0",
    "ablate_pooled_scope",
    "ablate_no_content",
    "ablate_global_sal",
    "ablate_no_static",
    "ablate_no_ugate",
    "ablate_no_conc",
    "ablate_cf_other_video",
    "ablate_cf_time_shuffle",
)


def _parse_tokens(values: Sequence[str] | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if not values:
        return default
    out: list[str] = []
    for item in values:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok and tok not in out:
                out.append(tok)
    return tuple(out)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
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
        "scope",
        "prov",
        "n_origins",
        "ortho_1s",
        "ortho_3s",
        "ortho_5s",
        "mean_all",
        "fov_iou_5s",
        "bs1_p50_ms",
    ]
    rows: list[list[str]] = []
    for r in records:
        p50 = r.get("fusion_bs1_ms_p50")
        rows.append(
            [
                str(r["key"]),
                str(r.get("cal_scope", "-")),
                str(r.get("test_provenance", "-")),
                str(r["n_origins"]),
                f"{r['ortho_rad_1s']:.4f}",
                f"{r['ortho_rad_3s']:.4f}",
                f"{r['ortho_rad_5s']:.4f}",
                f"{r['ortho_rad_mean_all']:.4f}",
                f"{r['fov_iou_5s']:.4f}",
                "-" if p50 is None else f"{float(p50):.3f}",
            ]
        )
    return _format_table(headers, rows)


def _subtask_key(
    ds: str,
    sp: str,
    base_model: str,
    sal_source: str,
    fusion_method: str,
    variant: str,
) -> str:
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
    """Parse ordered RunDir list supporting optional `ds=path` bindings."""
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
) -> tuple[Path, Path] | None:
    for rdir in _candidate_dirs_for(ds, global_dirs, per_ds):
        cpath = rdir / "cells" / f"{cell_key}.npz"
        if cpath.is_file():
            return rdir, cpath
    return None


def _load_trace_errors_subset(
    npz_path: Path,
    expected_entries: Sequence[SplitEntry],
    *,
    allow_subset: bool,
) -> tuple[np.ndarray, dict[tuple[str, str], np.ndarray]]:
    """Load per-trace `(T_traces, H)` errors aligned strictly to `expected_entries` order."""
    with np.load(npz_path) as d:
        errs = np.asarray(d["trace_ortho_rad_mean"], dtype=np.float64)
        vids = [str(v) for v in d["trace_video_ids"].tolist()]
        uids = [str(u) for u in d["trace_user_ids"].tolist()]
    tmap = {(v, u): errs[i] for i, (v, u) in enumerate(zip(vids, uids))}
    exp_keys = [(str(e.video_id), str(e.user_id)) for e in expected_entries]
    if not allow_subset and set(tmap) != set(exp_keys):
        raise AssertionError(
            f"Trace set mismatch in {npz_path}: got {len(tmap)} traces, expected {len(exp_keys)}"
        )
    missing = [k for k in exp_keys if k not in tmap]
    if missing:
        raise AssertionError(f"Missing expected traces in {npz_path}: {missing[:5]}")
    aligned = np.stack([tmap[k] for k in exp_keys], axis=0)
    return aligned, tmap


def _load_s1_motion_bundle(
    *,
    ds: str,
    sp: str,
    model_key: str,
    coord: str,
    m_hist: int,
    sal_source: str,
    motion_variant: str,
    s1_zs_dirs: tuple[list[Path], dict[str, list[Path]]],
    s1_cf_dirs: tuple[list[Path], dict[str, list[Path]]],
    expected_vids: Sequence[str],
    expected_usrs: Sequence[str],
    expected_orig_idx: np.ndarray,
    allow_quick_subset: bool,
    resolved_inputs: dict[str, dict[str, str]],
) -> dict[str, Any]:
    if motion_variant == "no_content":
        s1_key = f"{ds}__{sp}__{model_key}__{coord}__m{m_hist}"
        found = _resolve_cell_across_dirs(ds, s1_key, *s1_zs_dirs)
        if found is None:
            raise FileNotFoundError(
                f"Missing S1 zeroshot cell {s1_key}.npz across dirs {_candidate_dirs_for(ds, *s1_zs_dirs)}"
            )
    else:
        s1_key = f"{ds}__{sp}__{model_key}__{sal_source}__res_peak1__factual"
        found = _resolve_cell_across_dirs(ds, s1_key, *s1_cf_dirs)
        if found is None:
            raise FileNotFoundError(
                f"Missing S1 res_peak1 cell {s1_key}.npz across dirs {_candidate_dirs_for(ds, *s1_cf_dirs)}"
            )

    rdir, npz_path = found
    resolved_inputs[s1_key] = {"path": str(npz_path), "sha256": _sha256_file(npz_path)}

    with np.load(npz_path) as d:
        for req in ("pred_xyz_q50", "pred_spread_rad", "origin_video_ids", "origin_user_ids", "origin_indices"):
            if req not in d:
                raise KeyError(f"S1 cell {npz_path} missing required field {req!r}")
        s1_vids = [str(v) for v in d["origin_video_ids"].tolist()]
        s1_usrs = [str(u) for u in d["origin_user_ids"].tolist()]
        s1_orig = np.asarray(d["origin_indices"], dtype=np.int64)

        exact_match = (
            len(s1_vids) == len(expected_vids)
            and s1_vids == list(expected_vids)
            and s1_usrs == list(expected_usrs)
            and np.array_equal(s1_orig, expected_orig_idx)
        )
        if exact_match:
            sel_idx = None
        elif allow_quick_subset and len(s1_vids) >= len(expected_vids):
            lookup = {(v, u, int(o)): i for i, (v, u, o) in enumerate(zip(s1_vids, s1_usrs, s1_orig.tolist()))}
            try:
                sel_idx = np.array(
                    [lookup[(str(v), str(u), int(o))] for v, u, o in zip(expected_vids, expected_usrs, expected_orig_idx.tolist())],
                    dtype=np.int64,
                )
            except KeyError as err:
                raise AssertionError(f"Quick subset origin {err} missing from {npz_path}") from err
        else:
            raise AssertionError(
                f"Origin alignment mismatch in {npz_path}: S1={len(s1_vids)} vs windows={len(expected_vids)}"
            )

        raw_xyz = np.asarray(d["pred_xyz_q50"], dtype=np.float64)
        raw_sp = np.asarray(d["pred_spread_rad"], dtype=np.float64)
        if sel_idx is not None:
            raw_xyz = raw_xyz[sel_idx]
            raw_sp = raw_sp[sel_idx]

        pred_xyz = normalize_xyz(raw_xyz)
        max_norm_err = float(np.max(np.abs(np.linalg.norm(pred_xyz, axis=-1) - 1.0)))
        if max_norm_err >= 1e-12:
            raise AssertionError(f"S1 pred_xyz normalization exceeded 1e-12 ({max_norm_err:.3e}) in {npz_path}")
        pred_spread = np.clip(raw_sp, 0.0, np.pi)

        trace_errs = None
        if sel_idx is None and "trace_ortho_rad_mean" in d:
            trace_errs = np.asarray(d["trace_ortho_rad_mean"], dtype=np.float64)

    s1_rec = {} if sel_idx is not None else _read_jsonl_by_key(rdir / "metrics.jsonl").get(s1_key, {})
    return {
        "s1_key": s1_key,
        "pred_xyz": pred_xyz,
        "pred_spread_rad": pred_spread,
        "trace_ortho_rad_mean": trace_errs,
        "metrics_record": s1_rec,
    }


def _load_split_saliency(
    *,
    ds: str,
    sp: str,
    sal_source: str,
    entries: Sequence[SplitEntry],
    vid_ids: Sequence[str],
    usr_ids: Sequence[str],
    vpf_data_dir: Path,
    cfg: ProtocolConfig,
    q_arr: np.ndarray,
) -> dict[str, Any]:
    u_train = set(get_u_train_users(ds, root=vpf_data_dir)) if sal_source == "gt_sal" else set()
    eval_users = {str(e.user_id) for e in entries}
    if sp in ("test", "test_4vid") and sal_source == "gt_sal":
        leak = sorted(eval_users & u_train)
        if leak:
            raise AssertionError(f"GT_Sal leakage guard: test split {ds}/{sp} includes U_train users {leak}")
    if sp == "val" and sal_source == "gt_sal":
        if not eval_users.issubset(u_train):
            raise AssertionError(f"GT_Sal val guard: non-U_train users in {ds}/val: {sorted(eval_users - u_train)}")

    shared_user = sal_source == "cb_sal" or not any(e.user_id in u_train for e in entries)
    sal_seq_by_pair: dict[tuple[str, str], np.ndarray] = {}
    peak1_seq_by_pair: dict[tuple[str, str], np.ndarray] = {}
    conc_seq_by_pair: dict[tuple[str, str], np.ndarray] = {}

    if shared_user:
        for vid in sorted({e.video_id for e in entries}):
            sal_map = load_saliency_map(ds, vid, user_id=None, signal=sal_source, root=vpf_data_dir, cfg=cfg, q=q_arr)
            feats = extract_spherical_saliency_features(sal_map, q=q_arr)
            pk = (vid, "*")
            sal_seq_by_pair[pk] = sal_map.astype(np.float32)
            peak1_seq_by_pair[pk] = feats["peak1_xyz"]
            conc_seq_by_pair[pk] = feats["concentration"]
    else:
        for e in entries:
            sal_map = load_saliency_map(
                ds, e.video_id, user_id=e.user_id, signal=sal_source, root=vpf_data_dir, cfg=cfg, q=q_arr
            )
            feats = extract_spherical_saliency_features(sal_map, q=q_arr)
            pk = (e.video_id, e.user_id)
            sal_seq_by_pair[pk] = sal_map.astype(np.float32)
            peak1_seq_by_pair[pk] = feats["peak1_xyz"]
            conc_seq_by_pair[pk] = feats["concentration"]

    pair_keys = [
        (str(v), "*" if shared_user and (str(v), "*") in sal_seq_by_pair else str(u))
        for v, u in zip(vid_ids, usr_ids)
    ]
    return {
        "shared_user": shared_user,
        "sal_seq_by_pair": sal_seq_by_pair,
        "peak1_seq_by_pair": peak1_seq_by_pair,
        "conc_seq_by_pair": conc_seq_by_pair,
        "pair_keys": pair_keys,
    }


def _crosscheck_sal_only_peak1(
    *,
    ds: str,
    sp: str,
    sal_source: str,
    s1_cf_dirs: tuple[list[Path], dict[str, list[Path]]],
    peak1_factual: np.ndarray,
    vid_ids: Sequence[str],
    usr_ids: Sequence[str],
    orig_idx: np.ndarray,
) -> Path | None:
    sal_key = f"{ds}__{sp}__sal_only_peak1__{sal_source}__peak1__factual"
    found = _resolve_cell_across_dirs(ds, sal_key, *s1_cf_dirs)
    if found is None:
        return None
    _, sal_cell = found
    with np.load(sal_cell) as d:
        if "pred_xyz_q50" not in d or "origin_indices" not in d:
            return None
        ref_v = [str(v) for v in d["origin_video_ids"].tolist()]
        ref_u = [str(u) for u in d["origin_user_ids"].tolist()]
        ref_o = np.asarray(d["origin_indices"], dtype=np.int64)
        if ref_v != list(vid_ids) or ref_u != list(usr_ids) or not np.array_equal(ref_o, orig_idx):
            return None
        ref_pk1 = normalize_xyz(np.asarray(d["pred_xyz_q50"], dtype=np.float64))
        max_diff = float(np.max(orthodromic_distance_rad(peak1_factual, ref_pk1)))
        if max_diff >= 1e-2:
            raise AssertionError(f"Saliency peak1 mismatch vs {sal_cell}: {max_diff:.4e} >= 1e-2 rad")
    return sal_cell


def _load_baseline_rec_and_traces(
    *,
    ds: str,
    sp: str,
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
    tr_mat, _ = _load_trace_errors_subset(cpath, entries, allow_subset=allow_subset)
    tr_all = np.mean(tr_mat, axis=1)
    rec = _read_jsonl_by_key(rdir / "metrics.jsonl").get(cell_key)
    if rec is None or allow_subset:
        # In quick mode or if metrics.jsonl lacks the line, report trace-aligned scalar summary.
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
    s1_dtype = None if (is_static_control or not s1_rec) else s1_rec.get("dtype")
    s1_bs = None if (is_static_control or not s1_rec) else s1_rec.get("batch_size")

    e2e_p50 = None
    e2e_p95 = None
    overhead_pct = None
    meets_rt = None
    if fusion_p50 is not None and s1_p50 is not None:
        e2e_p50 = round(float(s1_p50) + float(fusion_p50), 6)
        overhead_pct = round(100.0 * float(fusion_p50) / max(e2e_p50, 1e-12), 4)
    if fusion_p95 is not None and s1_p95 is not None:
        e2e_p95 = round(float(s1_p95) + float(fusion_p95), 6)
        meets_rt = bool(e2e_p95 < REALTIME_BUDGET_MS)

    return {
        "fusion_sec": round(float(fusion_sec), 6),
        "latency_ms_per_origin": round((float(fusion_sec) * 1000.0) / float(max(1, n_origins)), 6),
        "origins_per_sec": round(float(n_origins) / max(float(fusion_sec), 1e-12), 4),
        "fusion_bs1_ms_p50": fusion_p50,
        "fusion_bs1_ms_p95": fusion_p95,
        "s1_online_bs1_ms_p50": s1_p50,
        "s1_online_bs1_ms_p95": s1_p95,
        "s1_latency_ms_per_origin": s1_per_orig,
        "e2e_online_bs1_ms_p50": e2e_p50,
        "e2e_online_bs1_ms_p95": e2e_p95,
        "fusion_overhead_pct": overhead_pct,
        "meets_5hz_realtime": meets_rt,
        "realtime_budget_ms": REALTIME_BUDGET_MS,
        "s1_gpu_name": s1_gpu,
        "s1_dtype": s1_dtype,
        "s1_batch_size": s1_bs,
    }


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
    shuffle_mode: str,
    cf_seed: int,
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
    elapsed = time.perf_counter() - t0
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
        "shuffle_mode": shuffle_mode,
        "cf_seed": int(cf_seed),
        "params": dict(params),
        "n_videos": len({e.video_id for e in entries}),
        "n_users": len({e.user_id for e in entries}),
        "n_traces": len(entries),
        "n_origins": n_origins,
        "elapsed_sec": round(elapsed, 4),
        "n_norm_fallbacks": int(n_norm_fallbacks),
        "max_norm_err": max_norm_err,
        **agg["summary"],
        **lat_summary,
    }
    _check_finite_record(record)
    run.append_metrics(record)
    trace_all = np.mean(np.asarray(agg["arrays"]["trace_ortho_rad_mean"], dtype=np.float64), axis=1)
    return record, trace_all


def _apply_variant_to_params(params: Mapping[str, Any], variant: str) -> dict[str, Any]:
    if variant == "ablate_no_content":
        return no_content_params_b2(params)
    if variant == "ablate_global_sal":
        return global_sal_params_b2(params)
    if variant == "ablate_no_static":
        return no_static_params_b2(params)
    if variant == "ablate_no_ugate":
        return no_ugate_params_b2(params)
    if variant == "ablate_no_conc":
        return no_conc_params_b2(params)
    return dict(params)


def _default_ablations_for_candidate(candidate_id: str, scope: str) -> list[str]:
    abls = []
    if candidate_id != "H0":
        abls.append("ablate_simple_h0")
    if scope == "per_dataset":
        abls.append("ablate_pooled_scope")
    abls.append("ablate_no_content")
    if "H2b" in candidate_id:
        abls.append("ablate_global_sal")
    if "H3" in candidate_id:
        abls.append("ablate_no_static")
    if "H4" in candidate_id:
        abls.extend(["ablate_no_ugate", "ablate_no_conc"])
    abls.extend(["ablate_cf_other_video", "ablate_cf_time_shuffle"])
    return abls


def _build_cf_inputs(
    *,
    ds: str,
    variant: str,
    entries: Sequence[SplitEntry],
    vid_ids: Sequence[str],
    usr_ids: Sequence[str],
    orig_idx: np.ndarray,
    sb: Mapping[str, Any],
    m_hist: int,
    horizon: int,
    shuffle_mode: str,
    cf_seed: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str]], list[dict[str, Any]] | None, bool, str]:
    """Prepare saliency pair keys / features / shuffle kwargs for factual or CF variants."""
    if variant == "ablate_cf_other_video":
        other_map = build_cf_other_video_map([e.video_id for e in entries])
        eff_keys = [
            (other_map[str(v)], "*" if sb["shared_user"] and (other_map[str(v)], "*") in sb["sal_seq_by_pair"] else str(u))
            for v, u in zip(vid_ids, usr_ids)
        ]
        eff_pk1 = normalize_xyz(
            gather_origin_slices(sb["peak1_seq_by_pair"], eff_keys, orig_idx, horizon=horizon, wrap=True)
        )
        eff_conc = np.clip(
            gather_origin_slices(sb["conc_seq_by_pair"], eff_keys, orig_idx, horizon=horizon, wrap=True), 0.0, 1.0
        )
        return eff_pk1, eff_conc, eff_keys, None, True, "none"

    if variant == "ablate_cf_time_shuffle":
        from vpf.saliency import build_cf_time_shuffle

        n_origins = len(orig_idx)
        eff_pk1 = np.empty((n_origins, horizon, 3), dtype=np.float64)
        eff_conc = np.empty((n_origins, horizon), dtype=np.float64)
        ts_kwargs: list[dict[str, Any]] = []
        for i in range(n_origins):
            pk = sb["pair_keys"][i]
            kw = {
                "origin_idx": int(orig_idx[i]),
                "m_history": int(m_hist),
                "horizon": int(horizon),
                "mode": shuffle_mode,
                "block_size": BLOCK_SIZE_STEPS,
                "cf_seed": int(cf_seed),
                "dataset": ds,
                "video_id": str(vid_ids[i]),
                "user_id": str(usr_ids[i]),
            }
            ts_kwargs.append(kw)
            stacked = np.column_stack([sb["peak1_seq_by_pair"][pk], sb["conc_seq_by_pair"][pk]])
            _, fut = build_cf_time_shuffle(stacked, **kw)
            eff_pk1[i] = normalize_xyz(fut[:, :3])
            eff_conc[i] = np.clip(fut[:, 3], 0.0, 1.0)
        return eff_pk1, eff_conc, list(sb["pair_keys"]), ts_kwargs, False, shuffle_mode

    return sb["peak1_factual"], sb["conc_factual"], list(sb["pair_keys"]), None, False, "none"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch 2 Step 4 horizon-adaptive training-free spherical fusion.")
    parser.add_argument("--mode", choices=["val_cal", "test_frozen"], default="val_cal")
    parser.add_argument("--sal-source", "--sal-sources", dest="sal_source", default="gt_sal")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--coord", type=str, default=None)
    parser.add_argument("--m-history", type=int, default=None)
    parser.add_argument("--motion-variant", choices=["no_content", "res_peak1"], default="no_content")
    parser.add_argument("--cal-scopes", nargs="+", default=None)
    parser.add_argument("--ablations", nargs="+", default=None)
    parser.add_argument("--include-static-control", dest="include_static_control", action="store_true", default=True)
    parser.add_argument("--no-include-static-control", dest="include_static_control", action="store_false")
    parser.add_argument("--s0-run-dirs", "--s0-run-dir", nargs="+", dest="s0_run_dirs", default=None)
    parser.add_argument("--s1-zeroshot-dirs", "--s1-zeroshot-dir", nargs="+", dest="s1_zeroshot_dirs", default=None)
    parser.add_argument("--s1-content-cf-dirs", "--s1-content-cf-dir", nargs="+", dest="s1_content_cf_dirs", default=None)
    parser.add_argument("--b2-baselines-dirs", "--b2-baselines-dir", nargs="+", dest="b2_baselines_dirs", default=None)
    parser.add_argument("--frozen-spec", type=Path, default=None)
    parser.add_argument("--shuffle-mode", choices=list(SHUFFLE_MODES), default="block_video")
    parser.add_argument("--cf-seed", type=int, default=DEFAULT_PROTOCOL.RANDOM_SEED)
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
        run = RunDir("exp_b2_horizon_blend", args.run_name or default_rn, root=res_root)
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
        default_b2 = [res_root / "exp_b2_baselines" / "test_frozen", res_root / "exp_b2_baselines" / "test_frozen_xu"]

    s0_dirs = _parse_dir_specs(args.s0_run_dirs, default_s0, forbid_test_basename=forbid_test, flag_name="--s0-run-dirs")
    s1_zs_dirs = _parse_dir_specs(args.s1_zeroshot_dirs, default_s1_zs, forbid_test_basename=forbid_test, flag_name="--s1-zeroshot-dirs")
    s1_cf_dirs = _parse_dir_specs(args.s1_content_cf_dirs, default_s1_cf, forbid_test_basename=forbid_test, flag_name="--s1-content-cf-dirs")
    b2_dirs = _parse_dir_specs(args.b2_baselines_dirs, default_b2, forbid_test_basename=forbid_test, flag_name="--b2-baselines-dirs")

    datasets = _parse_tokens(args.datasets, DEFAULT_DATASETS)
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

    if m_hist < 1 or m_hist > cfg.INIT_WINDOW:
        raise ValueError(f"m_history={m_hist} must be in [1, {cfg.INIT_WINDOW}]")

    vpf_data_dir = (args.data_dir or data_root()).expanduser()
    run = RunDir("exp_b2_horizon_blend", run_name, root=res_root)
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
        "motion_variant": args.motion_variant,
        "cal_scopes": list(cal_scopes),
        "include_static_control": bool(args.include_static_control),
        "shuffle_mode": args.shuffle_mode,
        "cf_seed": int(args.cf_seed),
        "latency_probe": bool(args.latency_probe),
        "save_preds": bool(save_preds),
        "frozen_spec_sha256": frozen_sha256,
        "input_dirs": {
            "s0": [str(p) for p in s0_dirs[0]] + [f"{k}={p}" for k, ps in s0_dirs[1].items() for p in ps],
            "s1_zeroshot": [str(p) for p in s1_zs_dirs[0]] + [f"{k}={p}" for k, ps in s1_zs_dirs[1].items() for p in ps],
            "s1_content_cf": [str(p) for p in s1_cf_dirs[0]] + [f"{k}={p}" for k, ps in s1_cf_dirs[1].items() for p in ps],
            "b2_baselines": [str(p) for p in b2_dirs[0]] + [f"{k}={p}" for k, ps in b2_dirs[1].items() for p in ps],
        },
    }
    run.write_config(
        config_payload,
        resume=args.resume,
        ignore_keys=("datasets", "models", "ablations", "latency_probe", "save_preds"),
    )

    done = run.done_keys() if args.resume else set()
    rec_by_key = _read_jsonl_by_key(run.metrics_file)
    resolved_inputs: dict[str, dict[str, str]] = {}
    q_arr = fibonacci_sphere(cfg.FOV_QUADRATURE_POINTS)

    window_cache: dict[tuple[str, str], tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]] = {}
    sal_cache: dict[tuple[str, str], dict[str, Any]] = {}
    s1_cache: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _get_windows(ds: str, sp: str) -> tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]:
        ck = (ds, sp)
        if ck not in window_cache:
            entries = load_split(ds, sp, root=vpf_data_dir)
            if args.quick:
                entries = select_quick_subset(entries, max_videos=2, max_users=5)
            hist, gt, vid_ids, usr_ids, orig_idx = load_split_windows_with_indices(
                ds, entries, m_history=m_hist, horizon=cfg.HORIZON_STEPS, root=vpf_data_dir, cfg=cfg
            )
            if hist.shape[0] == 0:
                raise RuntimeError(f"Split {ds}/{sp} yielded zero valid origins")
            window_cache[ck] = (entries, hist, gt, vid_ids, usr_ids, orig_idx)
        return window_cache[ck]

    def _get_saliency(ds: str, sp: str) -> dict[str, Any]:
        ck = (ds, sp)
        if ck not in sal_cache:
            entries, _, _, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
            sb = _load_split_saliency(
                ds=ds,
                sp=sp,
                sal_source=sal_source,
                entries=entries,
                vid_ids=vid_ids,
                usr_ids=usr_ids,
                vpf_data_dir=vpf_data_dir,
                cfg=cfg,
                q_arr=q_arr,
            )
            pk1_fac = normalize_xyz(
                gather_origin_slices(sb["peak1_seq_by_pair"], sb["pair_keys"], orig_idx, horizon=cfg.HORIZON_STEPS)
            )
            conc_fac = np.clip(
                gather_origin_slices(sb["conc_seq_by_pair"], sb["pair_keys"], orig_idx, horizon=cfg.HORIZON_STEPS),
                0.0,
                1.0,
            )
            _crosscheck_sal_only_peak1(
                ds=ds,
                sp=sp,
                sal_source=sal_source,
                s1_cf_dirs=s1_cf_dirs,
                peak1_factual=pk1_fac,
                vid_ids=vid_ids,
                usr_ids=usr_ids,
                orig_idx=orig_idx,
            )
            sb["peak1_factual"] = pk1_fac
            sb["conc_factual"] = conc_fac
            sal_cache[ck] = sb
        return sal_cache[ck]

    def _get_s1(ds: str, sp: str, mod: str) -> dict[str, Any]:
        ck = (ds, sp, mod)
        if ck not in s1_cache:
            _, _, _, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
            s1_cache[ck] = _load_s1_motion_bundle(
                ds=ds,
                sp=sp,
                model_key=mod,
                coord=coord,
                m_hist=m_hist,
                sal_source=sal_source,
                motion_variant=args.motion_variant,
                s1_zs_dirs=s1_zs_dirs,
                s1_cf_dirs=s1_cf_dirs,
                expected_vids=vid_ids,
                expected_usrs=usr_ids,
                expected_orig_idx=orig_idx,
                allow_quick_subset=bool(args.quick),
                resolved_inputs=resolved_inputs,
            )
        return s1_cache[ck]

    def _static_and_sal_baselines(ds: str, sp: str) -> tuple[dict[str, Any], np.ndarray, dict[str, Any], np.ndarray]:
        entries, hist, gt, vid_ids, usr_ids, _ = _get_windows(ds, sp)
        sb = _get_saliency(ds, sp)

        # Static S0 baseline (cross-check S0 cell if available, else compute directly on active split).
        st_rec, st_tr = _load_baseline_rec_and_traces(
            ds=ds,
            sp=sp,
            cell_key=f"{ds}__{sp}__static",
            dir_specs=s0_dirs,
            entries=entries,
            allow_subset=bool(args.quick),
            resolved_inputs=resolved_inputs,
        )
        if st_rec is None or st_tr is None:
            p_st = np.repeat(normalize_xyz(hist[:, -1, :])[:, None, :], cfg.HORIZON_STEPS, axis=1)
            agg_st = aggregate_horizon_metrics(p_st, gt, video_ids=vid_ids, user_ids=usr_ids, cfg=cfg)
            st_rec = agg_st["summary"]
            st_tr = np.mean(np.asarray(agg_st["arrays"]["trace_ortho_rad_mean"], dtype=np.float64), axis=1)

        # sal_only_peak1 (cell if available, else compute directly from factual saliency peaks).
        sal_rec, sal_tr = _load_baseline_rec_and_traces(
            ds=ds,
            sp=sp,
            cell_key=f"{ds}__{sp}__sal_only_peak1__{sal_source}__peak1__factual",
            dir_specs=s1_cf_dirs,
            entries=entries,
            allow_subset=bool(args.quick),
            resolved_inputs=resolved_inputs,
        )
        if sal_rec is None or sal_tr is None:
            agg_sal = aggregate_horizon_metrics(sb["peak1_factual"], gt, video_ids=vid_ids, user_ids=usr_ids, cfg=cfg)
            sal_rec = agg_sal["summary"]
            sal_tr = np.mean(np.asarray(agg_sal["arrays"]["trace_ortho_rad_mean"], dtype=np.float64), axis=1)

        return st_rec, st_tr, sal_rec, sal_tr

    # =========================================================================
    # MODE 1: VAL_CAL (strictly on `val`, zero test contact)
    # =========================================================================
    if args.mode == "val_cal":
        sp = "val"
        primary_model = "chronos3_base" if "chronos3_base" in models else models[0]
        sal_bundles = {ds: _get_saliency(ds, sp) for ds in datasets}

        # Load reference baselines for Val Gates V1-V3 and candidate tie-breaking.
        cub_val_rec: dict[str, Any] = {}
        cub_val_tr: dict[str, np.ndarray] = {}
        cub_val_mean: dict[str, float] = {}
        hselect_val_rec: dict[str, dict[str, Any]] = {m: {} for m in (*models, "static")}
        hselect_val_tr: dict[str, dict[str, np.ndarray]] = {m: {} for m in (*models, "static")}
        hselect_xover: dict[str, dict[str, float | None]] = {m: {} for m in (*models, "static")}
        track_val_rec: dict[str, Any] = {}
        track_val_tr: dict[str, np.ndarray] = {}
        static_val_rec: dict[str, Any] = {}
        static_val_tr: dict[str, np.ndarray] = {}
        sal_pk1_val_rec: dict[str, Any] = {}
        sal_pk1_val_tr: dict[str, np.ndarray] = {}

        for ds in datasets:
            entries, _, _, _, _, _ = _get_windows(ds, sp)
            st_r, st_t, sal_r, sal_t = _static_and_sal_baselines(ds, sp)
            static_val_rec[ds], static_val_tr[ds] = st_r, st_t
            sal_pk1_val_rec[ds], sal_pk1_val_tr[ds] = sal_r, sal_t

            if sal_source == "gt_sal":
                cr, ct = _load_baseline_rec_and_traces(
                    ds=ds,
                    sp=sp,
                    cell_key=f"{ds}__{sp}__cub360_style__gt_sal",
                    dir_specs=b2_dirs,
                    entries=entries,
                    allow_subset=bool(args.quick),
                    resolved_inputs=resolved_inputs,
                )
                if cr is not None and ct is not None:
                    cub_val_rec[ds] = cr
                    cub_val_tr[ds] = ct
                    cub_val_mean[ds] = float(cr["ortho_rad_mean_all"])

            if ds == "xu_pami18":
                tr_r, tr_t = _load_baseline_rec_and_traces(
                    ds=ds,
                    sp=sp,
                    cell_key=f"{ds}__{sp}__track_pytorch__{sal_source}",
                    dir_specs=b2_dirs,
                    entries=entries,
                    allow_subset=bool(args.quick),
                    resolved_inputs=resolved_inputs,
                )
                if tr_r is not None and tr_t is not None:
                    track_val_rec[ds] = tr_r
                    track_val_tr[ds] = tr_t

            for mod in (*models, "static"):
                hr, ht = _load_baseline_rec_and_traces(
                    ds=ds,
                    sp=sp,
                    cell_key=f"{ds}__{sp}__hselect_{mod}__{sal_source}",
                    dir_specs=b2_dirs,
                    entries=entries,
                    allow_subset=bool(args.quick),
                    resolved_inputs=resolved_inputs,
                )
                if hr is not None and ht is not None:
                    hselect_val_rec[mod][ds] = hr
                    hselect_val_tr[mod][ds] = ht
                    xover_v = hr.get("params", {}).get("crossover_horizon_sec") if isinstance(hr.get("params"), Mapping) else None
                    hselect_xover[mod][ds] = xover_v

        def _build_val_inputs(mod: str) -> tuple[dict[str, dict[str, Any]], dict[str, float], dict[str, dict[str, Any]], dict[str, np.ndarray]]:
            ds_inps: dict[str, dict[str, Any]] = {}
            guard_1s: dict[str, float] = {}
            s1_rec_ds: dict[str, dict[str, Any]] = {}
            s1_tr_ds: dict[str, np.ndarray] = {}
            for ds in datasets:
                _, hist, gt, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
                static_xyz = normalize_xyz(hist[:, -1, :])
                sb = sal_bundles[ds]
                if mod == "static":
                    pred_xyz, pred_sp = static_motion_proxy(static_xyz, horizon=cfg.HORIZON_STEPS)
                    s1_rec = {"ortho_rad_1s": float(static_val_rec[ds]["ortho_rad_1s"])}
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
                    s1_rec = {
                        "ortho_rad_1s": o1,
                        "ortho_rad_mean_all": oall,
                        **s1_b["metrics_record"],
                    }
                    if s1_b["trace_ortho_rad_mean"] is not None:
                        s1_tr = np.mean(s1_b["trace_ortho_rad_mean"], axis=1)
                    else:
                        agg_s1 = aggregate_horizon_metrics(pred_xyz, gt, video_ids=vid_ids, user_ids=usr_ids, cfg=cfg)
                        s1_tr = np.mean(np.asarray(agg_s1["arrays"]["trace_ortho_rad_mean"], dtype=np.float64), axis=1)
                    s1_key = s1_b["s1_key"]

                # Ensure hselect_val_rec and hselect_xover are populated even if b2 cell missing (e.g. cb_sal).
                if ds not in hselect_val_rec[mod]:
                    hs_cal = calibrate_horizon_select_val(pred_xyz, sb["peak1_factual"], gt, dt_sec=cfg.SAMPLING_RATE_SEC)
                    from vpf.baselines_ext import apply_horizon_select

                    pred_hs = apply_horizon_select(pred_xyz, sb["peak1_factual"], hs_cal["choice_mask"])
                    agg_hs = aggregate_horizon_metrics(pred_hs, gt, video_ids=vid_ids, user_ids=usr_ids, cfg=cfg)
                    hselect_val_rec[mod][ds] = agg_hs["summary"]
                    hselect_val_tr[mod][ds] = np.mean(np.asarray(agg_hs["arrays"]["trace_ortho_rad_mean"], dtype=np.float64), axis=1)
                    hselect_xover[mod][ds] = hs_cal["crossover_horizon_sec"]
                elif hselect_xover[mod].get(ds) is None:
                    hs_cal = calibrate_horizon_select_val(pred_xyz, sb["peak1_factual"], gt, dt_sec=cfg.SAMPLING_RATE_SEC)
                    hselect_xover[mod][ds] = hs_cal["crossover_horizon_sec"]

                s1_rec_ds[ds] = s1_rec
                s1_tr_ds[ds] = s1_tr
                ds_inps[ds] = {
                    "pred_xyz": pred_xyz,
                    "pred_spread_rad": pred_sp,
                    "static_xyz": static_xyz,
                    "peak1_xyz": sb["peak1_factual"],
                    "concentration": sb["conc_factual"],
                    "gt_xyz": gt,
                    "video_ids": vid_ids,
                    "sal_seq_by_pair": sb["sal_seq_by_pair"],
                    "pair_keys": sb["pair_keys"],
                    "origin_indices": orig_idx,
                    "s1_key": s1_key,
                    "s1_metrics_record": s1_rec,
                }
            return ds_inps, guard_1s, s1_rec_ds, s1_tr_ds

        # 1. Calibrate primary model across active scopes, run candidate ladder + Val Gate + Scope Lock.
        prim_inps, prim_guard_1s, prim_s1_rec, prim_s1_tr = _build_val_inputs(primary_model)
        prim_sbeta, prim_sweep = precompute_val_saliency_sweep(prim_inps, q=q_arr)

        scope_results: dict[str, Any] = {}
        gate_by_scope: dict[str, Any] = {}

        for sc in cal_scopes:
            cal_sc = calibrate_horizon_blend_scope(
                scope=sc,
                dataset_inputs=prim_inps,
                s1_val_1s_by_ds=prim_guard_1s,
                cub360_val_by_ds=cub_val_mean if cub_val_mean else None,
                q=q_arr,
                precomputed_sweep_by_ds=prim_sweep,
                precomputed_s_beta=prim_sbeta,
            )
            scope_results[sc] = cal_sc
            win_cand = cal_sc["winner"]

            # In-memory factual, CF, and latency check on primary model for Val Gate V1-V5.
            cand_rec_ds: dict[str, Any] = {}
            cand_tr_ds: dict[str, np.ndarray] = {}
            cf_ov_ds: dict[str, Any] = {}
            cf_ts_ds: dict[str, Any] = {}

            for ds in datasets:
                entries, _, gt, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
                inp = prim_inps[ds]
                sb = sal_bundles[ds]
                p_ds = win_cand["params_by_ds"][ds]

                pred_f, n_fb = apply_horizon_blend(
                    inp["pred_xyz"],
                    inp["pred_spread_rad"],
                    inp["static_xyz"],
                    params=p_ds,
                    peak1_xyz=inp["peak1_xyz"],
                    concentration=inp["concentration"],
                    sal_seq_by_pair=inp["sal_seq_by_pair"],
                    pair_keys=inp["pair_keys"],
                    origin_indices=orig_idx,
                    q=q_arr,
                    return_fallbacks=True,
                )
                norm_err = float(np.max(np.abs(np.linalg.norm(pred_f, axis=-1) - 1.0)))
                agg_f = aggregate_horizon_metrics(pred_f, gt, video_ids=vid_ids, user_ids=usr_ids, cfg=cfg)
                p50, p95 = (
                    probe_horizon_blend_latency_bs1(
                        pred_xyz=inp["pred_xyz"],
                        pred_spread_rad=inp["pred_spread_rad"],
                        static_xyz=inp["static_xyz"],
                        origin_indices=orig_idx,
                        pair_keys=inp["pair_keys"],
                        params=p_ds,
                        peak1_seq_by_pair=sb["peak1_seq_by_pair"],
                        conc_seq_by_pair=sb["conc_seq_by_pair"],
                        sal_seq_by_pair=sb["sal_seq_by_pair"],
                        q=q_arr,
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
                cand_tr_ds[ds] = np.mean(np.asarray(agg_f["arrays"]["trace_ortho_rad_mean"], dtype=np.float64), axis=1)

                for cf_var, target_map in (("ablate_cf_other_video", cf_ov_ds), ("ablate_cf_time_shuffle", cf_ts_ds)):
                    e_pk1, e_conc, e_keys, ts_kw, wrap_f, _ = _build_cf_inputs(
                        ds=ds,
                        variant=cf_var,
                        entries=entries,
                        vid_ids=vid_ids,
                        usr_ids=usr_ids,
                        orig_idx=orig_idx,
                        sb=sb,
                        m_hist=m_hist,
                        horizon=cfg.HORIZON_STEPS,
                        shuffle_mode=args.shuffle_mode,
                        cf_seed=int(args.cf_seed),
                    )
                    pred_cf = apply_horizon_blend(
                        inp["pred_xyz"],
                        inp["pred_spread_rad"],
                        inp["static_xyz"],
                        params=p_ds,
                        peak1_xyz=e_pk1,
                        concentration=e_conc,
                        sal_seq_by_pair=sb["sal_seq_by_pair"],
                        pair_keys=e_keys,
                        origin_indices=orig_idx,
                        wrap=wrap_f,
                        time_shuffle_kwargs=ts_kw,
                        q=q_arr,
                    )
                    errs_cf = orthodromic_distance_rad(pred_cf, gt)
                    target_map[ds] = {"ortho_rad_mean_all": float(np.mean(errs_cf))}

            gate_by_scope[sc] = evaluate_val_gate_b2(
                datasets=datasets,
                sal_source=sal_source,
                primary_model=primary_model,
                cand_val_by_ds=cand_rec_ds,
                cand_trace_all_by_ds=cand_tr_ds,
                s1_val_by_ds=prim_s1_rec,
                s1_trace_all_by_ds=prim_s1_tr,
                static_val_by_ds=static_val_rec,
                static_trace_all_by_ds=static_val_tr,
                sal_peak1_val_by_ds=sal_pk1_val_rec,
                sal_peak1_trace_all_by_ds=sal_pk1_val_tr,
                hselect_val_by_ds=hselect_val_rec[primary_model],
                hselect_trace_all_by_ds=hselect_val_tr[primary_model],
                cub360_val_by_ds=cub_val_rec if cub_val_rec else None,
                cub360_trace_all_by_ds=cub_val_tr if cub_val_tr else None,
                track_val_by_ds=track_val_rec if track_val_rec else None,
                track_trace_all_by_ds=track_val_tr if track_val_tr else None,
                cf_other_val_by_ds=cf_ov_ds,
                cf_time_val_by_ds=cf_ts_ds,
            )

        scope_sel = select_scope_b2(scope_results=scope_results, gate_by_scope=gate_by_scope, datasets=datasets)
        locked_scope = scope_sel["locked_scope"]
        locked_cid = scope_sel["locked_method_id"]
        locked_method = scope_sel["locked_method_name"]
        log.info(
            "Step 4 Val Lock (%s): method*=%s (%s) | scope*=%s | verdict=%s",
            sal_source,
            locked_cid,
            locked_method,
            locked_scope,
            scope_sel["val_gate_verdict"],
        )

        # 2. Calibrate all active models (+ static control) under locked method* and scopes, save cells & metrics.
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
                sb_m, sw_m = prim_sbeta, prim_sweep
            else:
                inps_m, g1s_m, _, _ = _build_val_inputs(mod)
                sb_m, sw_m = precompute_val_saliency_sweep(inps_m, q=q_arr)
            val_inputs_by_model[mod] = inps_m

            for sc in cal_scopes:
                if mod == primary_model:
                    res_sc = scope_results[sc]
                else:
                    res_sc = calibrate_horizon_blend_scope(
                        scope=sc,
                        dataset_inputs=inps_m,
                        s1_val_1s_by_ds=g1s_m,
                        cub360_val_by_ds=cub_val_mean if cub_val_mean else None,
                        q=q_arr,
                        precomputed_sweep_by_ds=sw_m,
                        precomputed_s_beta=sb_m,
                        force_candidate_id=locked_cid,
                    )
                win_m = res_sc["winner"]
                if sc == "pooled":
                    params_by_model_scope[mod]["pooled"] = {"pooled": dict(win_m["params_by_ds"][datasets[0]])}
                else:
                    params_by_model_scope[mod]["per_dataset"] = {
                        ds: dict(win_m["params_by_ds"][ds]) for ds in datasets
                    }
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

        # 3. Evaluate & persist val_cal subtasks (main + static + requested/default ablations).
        default_abls = tuple(_default_ablations_for_candidate(locked_cid, locked_scope))
        ablations = _parse_tokens(args.ablations, default_abls)
        planned_keys: list[str] = []

        for mod in all_models_cal:
            inps_m = val_inputs_by_model[mod]
            mod_abls: tuple[str, ...] = () if mod == "static" else ablations
            variants_m = ("main", *mod_abls)

            for var in variants_m:
                if var == "ablate_pooled_scope" and "pooled" not in params_by_model_scope[mod]:
                    continue
                meth_for_var = "hblend_simple" if var == "ablate_simple_h0" else locked_method
                scope_for_var = "pooled" if var == "ablate_pooled_scope" else locked_scope

                for ds in datasets:
                    key = _subtask_key(ds, sp, mod, sal_source, meth_for_var, var)
                    planned_keys.append(key)
                    if key in done and key in rec_by_key:
                        continue

                    t0 = time.perf_counter()
                    entries, _, gt, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
                    inp = inps_m[ds]
                    sb = sal_bundles[ds]

                    if var == "ablate_simple_h0":
                        p_map = h0_params_by_model[mod]
                        p_ds = p_map["pooled"] if locked_scope == "pooled" else p_map["per_dataset"][ds]
                    elif var == "ablate_pooled_scope":
                        p_ds = params_by_model_scope[mod]["pooled"]["pooled"]
                    else:
                        p_map = params_by_model_scope[mod][locked_scope]
                        p_raw = p_map["pooled"] if locked_scope == "pooled" else p_map["per_dataset"][ds]
                        p_ds = _apply_variant_to_params(p_raw, var)

                    e_pk1, e_conc, e_keys, ts_kw, wrap_f, shuf_tag = _build_cf_inputs(
                        ds=ds,
                        variant=var,
                        entries=entries,
                        vid_ids=vid_ids,
                        usr_ids=usr_ids,
                        orig_idx=orig_idx,
                        sb=sb,
                        m_hist=m_hist,
                        horizon=cfg.HORIZON_STEPS,
                        shuffle_mode=args.shuffle_mode,
                        cf_seed=int(args.cf_seed),
                    )
                    t_f0 = time.perf_counter()
                    pred_v, n_fb = apply_horizon_blend(
                        inp["pred_xyz"],
                        inp["pred_spread_rad"],
                        inp["static_xyz"],
                        params=p_ds,
                        peak1_xyz=e_pk1,
                        concentration=e_conc,
                        sal_seq_by_pair=sb["sal_seq_by_pair"],
                        pair_keys=e_keys,
                        origin_indices=orig_idx,
                        wrap=wrap_f,
                        time_shuffle_kwargs=ts_kw,
                        q=q_arr,
                        return_fallbacks=True,
                    )
                    fusion_sec = time.perf_counter() - t_f0

                    fp50, fp95 = (None, None)
                    if args.latency_probe and var in ("main", "ablate_simple_h0", "ablate_pooled_scope"):
                        fp50, fp95 = probe_horizon_blend_latency_bs1(
                            pred_xyz=inp["pred_xyz"],
                            pred_spread_rad=inp["pred_spread_rad"],
                            static_xyz=inp["static_xyz"],
                            origin_indices=orig_idx,
                            pair_keys=e_keys,
                            params=p_ds,
                            peak1_seq_by_pair=sb["peak1_seq_by_pair"],
                            conc_seq_by_pair=sb["conc_seq_by_pair"],
                            sal_seq_by_pair=sb["sal_seq_by_pair"],
                            q=q_arr,
                        )

                    rec, _ = _evaluate_and_save_subtask(
                        run=run,
                        key=key,
                        ds=ds,
                        sp=sp,
                        base_model=mod,
                        coord=coord,
                        m_hist=5 if mod == "static" else m_hist,
                        sal_source=sal_source,
                        fusion_method=meth_for_var,
                        variant=var,
                        cal_scope=scope_for_var,
                        test_provenance="val_calibration",
                        frozen_spec_sha256=None,
                        params=p_ds,
                        s1_parent_key=inp["s1_key"],
                        derived_from_key=None,
                        shuffle_mode=shuf_tag,
                        cf_seed=int(args.cf_seed),
                        pred_xyz_64=pred_v,
                        pred_spread_64=inp["pred_spread_rad"],
                        gt_xyz=gt,
                        vid_ids=vid_ids,
                        usr_ids=usr_ids,
                        orig_idx=orig_idx,
                        entries=entries,
                        n_norm_fallbacks=n_fb,
                        fusion_sec=fusion_sec,
                        fusion_p50=fp50,
                        fusion_p95=fp95,
                        s1_rec=None if mod == "static" else inp["s1_metrics_record"],
                        save_preds=save_preds,
                        cfg=cfg,
                        t0=t0,
                    )
                    rec_by_key[key] = rec

        final_done = run.done_keys()
        missing = [k for k in planned_keys if k not in final_done]
        if missing:
            raise RuntimeError(f"Missing subtasks after val_cal: {missing}")

        cal_table_out = {
            "sal_source": sal_source,
            "primary_model": primary_model,
            "datasets": list(datasets),
            "models": list(all_models_cal),
            "scope_selection": scope_sel,
            "primary_scope_results": scope_results,
            "val_metrics_by_model_scope_ds": {
                f"{m}__{sc}__{ds}": val_metrics_msd[(m, sc, ds)]
                for (m, sc, ds) in sorted(val_metrics_msd)
            },
            "h0_weights_by_model_and_ds": h0_weights_by_model_ds,
            "hselect_crossover_by_model_and_ds": hselect_xover,
        }
        val_gate_report = {
            "sal_source": sal_source,
            "primary_model": primary_model,
            "scope_selection": scope_sel,
            "val_gate_verdict": scope_sel["val_gate_verdict"],
            "gates_by_scope": gate_by_scope,
            "locked_gate": gate_by_scope[locked_scope],
        }
        frozen_spec_out = {
            "schema_version": "1.0",
            "val_gate_verdict": scope_sel["val_gate_verdict"],
            "sal_source": sal_source,
            "coord": coord,
            "m_history": int(m_hist),
            "motion_variant": args.motion_variant,
            "datasets": list(datasets),
            "models": list(models),
            "include_static_control": bool(args.include_static_control),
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
        curves_out = build_frozen_weights_curves(
            sal_source=sal_source,
            locked_method_name=locked_method,
            locked_scope=locked_scope,
            datasets=datasets,
            models=all_models_cal,
            params_by_model_and_scope=params_by_model_scope,
            val_metrics_by_model_scope_ds=val_metrics_msd,
            h0_weights_by_model_and_ds=h0_weights_by_model_ds,
            hselect_xover_by_model_and_ds=hselect_xover,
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

        all_records = run.read_metrics()
        print(_format_summary_table(all_records))
        print(
            f"\nVal Gate Verdict: {scope_sel['val_gate_verdict']} | "
            f"method*={locked_method} ({locked_cid}) | cal_scope*={locked_scope}"
        )
        return 0

    # =========================================================================
    # MODE 2: TEST_FROZEN (strictly once on `test` + derived `test_4vid`, zero search)
    # =========================================================================
    locked_method = str(frozen_spec_in["fusion_method"])
    locked_scope = str(frozen_spec_in["cal_scope"])
    locked_cid = str(frozen_spec_in["candidate_id"])
    primary_model = str(frozen_spec_in.get("primary_model", "chronos3_base" if "chronos3_base" in models else models[0]))

    default_test_abls = tuple(frozen_spec_in.get("default_ablations", _default_ablations_for_candidate(locked_cid, locked_scope)))
    ablations = _parse_tokens(args.ablations, default_test_abls)
    for ab in ablations:
        if ab not in ALL_OPTIONAL_ABLATIONS and ab not in HBLEND_ABLATIONS:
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

        variants_order = ("main", *ablations)
        for mod in models:
            for var in variants_order:
                if var == "ablate_pooled_scope" and (locked_scope != "per_dataset" or mod not in frozen_spec_in.get("pooled_params_by_model", {})):
                    continue
                meth = "hblend_simple" if var == "ablate_simple_h0" else locked_method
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
                with np.load(cell_p) as d_ex:
                    trace_all_by_key[key] = np.mean(np.asarray(d_ex["trace_ortho_rad_mean"], dtype=np.float64), axis=1)
            log.info("Skipping completed test_frozen subtask %s", key)
            continue

        t0 = time.perf_counter()
        scope_for_var = "pooled" if var == "ablate_pooled_scope" else locked_scope

        if parent_key is not None:
            entries_t, _, gt_t, vid_ids_t, usr_ids_t, orig_idx_t = _get_windows(ds, "test")
            entries_4 = [e for e in entries_t if e.video_id in set(DAVID_V_TEST_4VID)]
            mask = np.isin(np.asarray(vid_ids_t), list(DAVID_V_TEST_4VID))
            if not np.any(mask):
                raise RuntimeError(f"Cannot derive {key}: empty DAVID_V_TEST_4VID mask")

            if parent_key in parent_pred_cache:
                p_xyz_all, p_sp_all, p_fsec = parent_pred_cache[parent_key]
            else:
                p_npz = run.cell_path(parent_key)
                with np.load(p_npz) as pd:
                    if "pred_xyz_q50" not in pd:
                        raise RuntimeError(f"Cannot derive {key} on resume: {p_npz} lacks pred_xyz_q50")
                    p_xyz_all = normalize_xyz(np.asarray(pd["pred_xyz_q50"], dtype=np.float64))
                    p_sp_all = np.asarray(pd["pred_spread_rad"], dtype=np.float64)
                p_fsec = float(rec_by_key[parent_key]["fusion_sec"])

            p_rec = rec_by_key[parent_key]
            sub_vids = [v for v, m in zip(vid_ids_t, mask) if bool(m)]
            sub_usrs = [u for u, m in zip(usr_ids_t, mask) if bool(m)]
            sub_orig = orig_idx_t[mask]
            sub_pred = p_xyz_all[mask]
            sub_sp = p_sp_all[mask]
            sub_gt = gt_t[mask]
            prop_fsec = p_fsec * (float(sub_pred.shape[0]) / float(max(1, p_xyz_all.shape[0])))

            s1_t4_rec = None
            if mod != "static":
                s1_t4_key = f"{ds}__test_4vid__{mod}__{coord}__m{m_hist}"
                found_t4 = _resolve_cell_across_dirs(ds, s1_t4_key, *s1_zs_dirs)
                if found_t4 is not None:
                    s1_t4_rec = _read_jsonl_by_key(found_t4[0] / "metrics.jsonl").get(s1_t4_key)
                if s1_t4_rec is None:
                    s1_t4_rec = {
                        "online_bs1_ms_p50": p_rec.get("s1_online_bs1_ms_p50"),
                        "online_bs1_ms_p95": p_rec.get("s1_online_bs1_ms_p95"),
                        "latency_ms_per_origin": p_rec.get("s1_latency_ms_per_origin"),
                        "gpu_name": p_rec.get("s1_gpu_name"),
                        "dtype": p_rec.get("s1_dtype"),
                        "batch_size": p_rec.get("s1_batch_size"),
                    }

            rec, tr_all = _evaluate_and_save_subtask(
                run=run,
                key=key,
                ds=ds,
                sp=sp,
                base_model=mod,
                coord=coord,
                m_hist=5 if mod == "static" else m_hist,
                sal_source=sal_source,
                fusion_method=meth,
                variant=var,
                cal_scope=scope_for_var,
                test_provenance=prov,
                frozen_spec_sha256=frozen_sha256,
                params=p_rec["params"],
                s1_parent_key=None if mod == "static" else f"{ds}__test_4vid__{mod}__{coord}__m{m_hist}",
                derived_from_key=parent_key,
                shuffle_mode=str(p_rec["shuffle_mode"]),
                cf_seed=int(p_rec["cf_seed"]),
                pred_xyz_64=sub_pred,
                pred_spread_64=sub_sp,
                gt_xyz=sub_gt,
                vid_ids=sub_vids,
                usr_ids=sub_usrs,
                orig_idx=sub_orig,
                entries=entries_4,
                n_norm_fallbacks=0,
                fusion_sec=prop_fsec,
                fusion_p50=p_rec.get("fusion_bs1_ms_p50"),
                fusion_p95=p_rec.get("fusion_bs1_ms_p95"),
                s1_rec=s1_t4_rec,
                save_preds=save_preds,
                cfg=cfg,
                t0=t0,
            )
            rec_by_key[key] = rec
            trace_all_by_key[key] = tr_all
            continue

        entries, hist, gt, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
        static_xyz = normalize_xyz(hist[:, -1, :])
        sb = _get_saliency(ds, sp)

        if mod == "static":
            pred_in, spread_in = static_motion_proxy(static_xyz, horizon=cfg.HORIZON_STEPS)
            s1_rec = None
            s1_key = None
            st_map = frozen_spec_in["static_params"]
            p_ds = st_map["pooled"] if locked_scope == "pooled" else st_map["per_dataset"][ds]
        else:
            s1_b = _get_s1(ds, sp, mod)
            pred_in = s1_b["pred_xyz"]
            spread_in = s1_b["pred_spread_rad"]
            s1_rec = s1_b["metrics_record"]
            s1_key = s1_b["s1_key"]
            if var == "ablate_simple_h0":
                h0_map = frozen_spec_in["h0_params_by_model"][mod]
                p_ds = h0_map["pooled"] if locked_scope == "pooled" else h0_map["per_dataset"][ds]
            elif var == "ablate_pooled_scope":
                p_ds = frozen_spec_in["pooled_params_by_model"][mod]["pooled"]
            else:
                p_map = frozen_spec_in["params_by_model"][mod]
                p_raw = p_map["pooled"] if locked_scope == "pooled" else p_map["per_dataset"][ds]
                p_ds = _apply_variant_to_params(p_raw, var)

        e_pk1, e_conc, e_keys, ts_kw, wrap_f, shuf_tag = _build_cf_inputs(
            ds=ds,
            variant=var,
            entries=entries,
            vid_ids=vid_ids,
            usr_ids=usr_ids,
            orig_idx=orig_idx,
            sb=sb,
            m_hist=m_hist,
            horizon=cfg.HORIZON_STEPS,
            shuffle_mode=args.shuffle_mode,
            cf_seed=int(args.cf_seed),
        )
        t_f0 = time.perf_counter()
        pred_out, n_fb = apply_horizon_blend(
            pred_in,
            spread_in,
            static_xyz,
            params=p_ds,
            peak1_xyz=e_pk1,
            concentration=e_conc,
            sal_seq_by_pair=sb["sal_seq_by_pair"],
            pair_keys=e_keys,
            origin_indices=orig_idx,
            wrap=wrap_f,
            time_shuffle_kwargs=ts_kw,
            q=q_arr,
            return_fallbacks=True,
        )
        fusion_sec = time.perf_counter() - t_f0

        fp50, fp95 = (None, None)
        if args.latency_probe and var in ("main", "ablate_simple_h0", "ablate_pooled_scope"):
            fp50, fp95 = probe_horizon_blend_latency_bs1(
                pred_xyz=pred_in,
                pred_spread_rad=spread_in,
                static_xyz=static_xyz,
                origin_indices=orig_idx,
                pair_keys=e_keys,
                params=p_ds,
                peak1_seq_by_pair=sb["peak1_seq_by_pair"],
                conc_seq_by_pair=sb["conc_seq_by_pair"],
                sal_seq_by_pair=sb["sal_seq_by_pair"],
                q=q_arr,
            )

        rec, tr_all = _evaluate_and_save_subtask(
            run=run,
            key=key,
            ds=ds,
            sp=sp,
            base_model=mod,
            coord=coord,
            m_hist=5 if mod == "static" else m_hist,
            sal_source=sal_source,
            fusion_method=meth,
            variant=var,
            cal_scope=scope_for_var,
            test_provenance=prov,
            frozen_spec_sha256=frozen_sha256,
            params=p_ds,
            s1_parent_key=s1_key,
            derived_from_key=None,
            shuffle_mode=shuf_tag,
            cf_seed=int(args.cf_seed),
            pred_xyz_64=pred_out,
            pred_spread_64=spread_in,
            gt_xyz=gt,
            vid_ids=vid_ids,
            usr_ids=usr_ids,
            orig_idx=orig_idx,
            entries=entries,
            n_norm_fallbacks=n_fb,
            fusion_sec=fusion_sec,
            fusion_p50=fp50,
            fusion_p95=fp95,
            s1_rec=s1_rec,
            save_preds=save_preds,
            cfg=cfg,
            t0=t0,
        )
        rec_by_key[key] = rec
        trace_all_by_key[key] = tr_all
        if ds == "david_mmsys18" and sp == "test":
            parent_pred_cache[key] = (pred_out, spread_in, fusion_sec)

    final_done = run.done_keys()
    missing = [item[5] for item in planned_test if item[5] not in final_done]
    if missing:
        raise RuntimeError(f"Missing subtasks after test_frozen: {missing}")

    # Post-test TRACK & baseline delta audit (`test_gate_check.json`).
    ds_sp_list = sorted({(ds, sp) for ds, sp, _, _, _, _, _ in planned_test})
    main_recs_ds_sp = {}
    main_traces_ds_sp = {}
    prov_ds_sp = {}
    base_recs: dict[str, dict[tuple[str, str], Any]] = {
        "cub360_style": {},
        "track_pytorch": {},
        "hselect": {},
        "s1_zeroshot": {},
        "static": {},
        "sal_only_peak1": {},
        "ablate_simple_h0": {},
        "ablate_no_content": {},
        "ablate_cf_other_video": {},
        "ablate_cf_time_shuffle": {},
    }
    base_traces: dict[str, dict[tuple[str, str], np.ndarray]] = {k: {} for k in base_recs}

    for ds, sp in ds_sp_list:
        entries, _, gt, vid_ids, usr_ids, _ = _get_windows(ds, sp)
        m_key = _subtask_key(ds, sp, primary_model, sal_source, locked_method, "main")
        main_recs_ds_sp[(ds, sp)] = rec_by_key[m_key]
        main_traces_ds_sp[(ds, sp)] = trace_all_by_key[m_key]
        prov_ds_sp[(ds, sp)] = _test_provenance_for(sp, ds, sal_source)

        st_r, st_t, sal_r, sal_t = _static_and_sal_baselines(ds, sp)
        base_recs["static"][(ds, sp)], base_traces["static"][(ds, sp)] = st_r, st_t
        base_recs["sal_only_peak1"][(ds, sp)], base_traces["sal_only_peak1"][(ds, sp)] = sal_r, sal_t

        s1_b = _get_s1(ds, sp, primary_model)
        if s1_b["metrics_record"]:
            base_recs["s1_zeroshot"][(ds, sp)] = s1_b["metrics_record"]
        else:
            errs_s1 = orthodromic_distance_rad(s1_b["pred_xyz"], gt)
            base_recs["s1_zeroshot"][(ds, sp)] = {
                "ortho_rad_mean_all": float(np.mean(errs_s1)),
                "ortho_rad_5s": float(np.mean(errs_s1[:, 24])),
            }
        if s1_b["trace_ortho_rad_mean"] is not None:
            base_traces["s1_zeroshot"][(ds, sp)] = np.mean(s1_b["trace_ortho_rad_mean"], axis=1)
        else:
            agg_s1 = aggregate_horizon_metrics(s1_b["pred_xyz"], gt, video_ids=vid_ids, user_ids=usr_ids, cfg=cfg)
            base_traces["s1_zeroshot"][(ds, sp)] = np.mean(np.asarray(agg_s1["arrays"]["trace_ortho_rad_mean"], dtype=np.float64), axis=1)

        if sal_source == "gt_sal":
            cr, ct = _load_baseline_rec_and_traces(
                ds=ds, sp=sp, cell_key=f"{ds}__{sp}__cub360_style__gt_sal", dir_specs=b2_dirs, entries=entries, allow_subset=False, resolved_inputs=resolved_inputs
            )
            if cr is not None and ct is not None:
                base_recs["cub360_style"][(ds, sp)], base_traces["cub360_style"][(ds, sp)] = cr, ct

        tr_r, tr_t = _load_baseline_rec_and_traces(
            ds=ds, sp=sp, cell_key=f"{ds}__{sp}__track_pytorch__{sal_source}", dir_specs=b2_dirs, entries=entries, allow_subset=False, resolved_inputs=resolved_inputs
        )
        if tr_r is not None and tr_t is not None:
            base_recs["track_pytorch"][(ds, sp)], base_traces["track_pytorch"][(ds, sp)] = tr_r, tr_t

        hs_r, hs_t = _load_baseline_rec_and_traces(
            ds=ds, sp=sp, cell_key=f"{ds}__{sp}__hselect_{primary_model}__{sal_source}", dir_specs=b2_dirs, entries=entries, allow_subset=False, resolved_inputs=resolved_inputs
        )
        if hs_r is not None and hs_t is not None:
            base_recs["hselect"][(ds, sp)], base_traces["hselect"][(ds, sp)] = hs_r, hs_t

        for ab_v in ("ablate_simple_h0", "ablate_no_content", "ablate_cf_other_video", "ablate_cf_time_shuffle"):
            meth_ab = "hblend_simple" if ab_v == "ablate_simple_h0" else locked_method
            k_ab = _subtask_key(ds, sp, primary_model, sal_source, meth_ab, ab_v)
            if k_ab in rec_by_key and k_ab in trace_all_by_key:
                base_recs[ab_v][(ds, sp)] = rec_by_key[k_ab]
                base_traces[ab_v][(ds, sp)] = trace_all_by_key[k_ab]

    test_gate = evaluate_test_gate_b2(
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
    cfg_file = run.path / "config.json"
    if cfg_file.is_file():
        cfg_disk = json.loads(cfg_file.read_text(encoding="utf-8"))
        cfg_disk["resolved_inputs"] = resolved_inputs
        _atomic_write_json(cfg_file, cfg_disk)
    run.mark_done(
        {
            "n_subtasks": len(planned_test),
            "fusion_method": locked_method,
            "cal_scope": locked_scope,
            "frozen_spec_sha256": frozen_sha256,
            "post_test_verdict": test_gate["post_test_verdict"],
        }
    )

    print(_format_summary_table(run.read_metrics()))
    print(f"\nPost-Test Gate Verdict: {test_gate['post_test_verdict']} | TRACK={test_gate['xu_pami18_track_check']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
