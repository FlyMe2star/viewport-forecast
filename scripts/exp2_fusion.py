#!/usr/bin/env python3
"""Stage S2 RQ3: Training-free spherical fusion, val-only calibration, ablations & CPU latency."""

from __future__ import annotations

import argparse
import dataclasses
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
    PRIMARY_DATASETS,
    SplitEntry,
    data_root,
    dataset_dir,
    load_split,
    load_split_windows_with_indices,
    select_quick_subset,
)
from vpf.fusion import (
    ABLATION_VARIANTS,
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    CAL_SCOPES,
    FUSION_METHODS,
    REALTIME_BUDGET_MS,
    TRI_SPREAD_REF_RAD,
    apply_fusion,
    calibrate_method_val,
    equal_weights_params,
    evaluate_val_gate,
    fuse_equal_weights,
    fuse_vmf_bayes_from_sequences,
    gather_origin_slices,
    no_content_params,
    paired_bootstrap_ci,
    probe_fusion_latency_bs1,
    select_scope_and_method,
    static_motion_proxy,
    validate_cal_scope,
    validate_fusion_method,
)
from vpf.io_utils import RunDir, _jsonable, fmt_seconds, git_commit, results_root, setup_logging
from vpf.metrics import aggregate_horizon_metrics, fibonacci_sphere, orthodromic_distance_rad
from vpf.models import MODEL_REGISTRY
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, normalize_xyz
from vpf.saliency import (
    BLOCK_SIZE_STEPS,
    SAL_SOURCES,
    SHUFFLE_MODES,
    build_cf_other_video_map,
    build_cf_time_shuffle,
    extract_spherical_saliency_features,
    get_u_train_users,
    load_saliency_map,
    validate_sal_source,
)

log = logging.getLogger("vpf.exp2_fusion")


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


def _check_finite_record(rec: dict[str, Any]) -> None:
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


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = (
        [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
        if rows
        else [len(h) for h in headers]
    )
    fmt_row = lambda cols: "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)) + " |"  # noqa: E731
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    return "\n".join([fmt_row(headers), sep, *(fmt_row(r) for r in rows)])


def _subtask_key(
    ds: str,
    sp: str,
    base_model: str,
    sal_source: str,
    fusion_method: str,
    variant: str,
) -> str:
    return f"{ds}__{sp}__{base_model}__{sal_source}__{fusion_method}__{variant}"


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


def _load_trace_errors_from_cell(npz_path: Path) -> tuple[dict[tuple[str, str], np.ndarray], np.ndarray]:
    with np.load(npz_path) as d:
        errs = np.asarray(d["trace_ortho_rad_mean"], dtype=np.float64)
        vids = [str(v) for v in d["trace_video_ids"].tolist()]
        uids = [str(u) for u in d["trace_user_ids"].tolist()]
    return {(v, u): errs[i] for i, (v, u) in enumerate(zip(vids, uids))}, errs


def _load_s1_bundle(
    *,
    ds: str,
    sp: str,
    model_key: str,
    coord: str,
    m_hist: int,
    s1_zeroshot_dir: Path,
    expected_vids: Sequence[str],
    expected_usrs: Sequence[str],
    expected_orig_idx: np.ndarray,
    allow_quick_subset: bool = False,
) -> dict[str, Any]:
    s1_key = f"{ds}__{sp}__{model_key}__{coord}__m{m_hist}"
    s1_npz = s1_zeroshot_dir / "cells" / f"{s1_key}.npz"
    if not s1_npz.is_file():
        raise FileNotFoundError(f"Missing S1 zeroshot prediction artefact: {s1_npz}")

    with np.load(s1_npz) as d:
        required = ("pred_xyz_q50", "pred_spread_rad", "origin_video_ids", "origin_user_ids", "origin_indices")
        for field in required:
            if field not in d:
                raise KeyError(f"S1 cell {s1_npz} missing required field {field!r}")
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
                raise AssertionError(
                    f"Quick subset origin {err} missing from S1 artefact {s1_npz}"
                ) from err
        else:
            if len(s1_vids) != len(expected_vids):
                raise AssertionError(
                    f"Alignment length mismatch for {s1_key}: S1={len(s1_vids)} vs windows={len(expected_vids)}"
                )
            raise AssertionError(f"Alignment key/order mismatch between {s1_npz} and load_split_windows_with_indices")

        raw_xyz = np.asarray(d["pred_xyz_q50"], dtype=np.float64)
        raw_sp = np.asarray(d["pred_spread_rad"], dtype=np.float64)
        if sel_idx is not None:
            raw_xyz = raw_xyz[sel_idx]
            raw_sp = raw_sp[sel_idx]

        pred_xyz = normalize_xyz(raw_xyz)
        max_norm_err = float(np.max(np.abs(np.linalg.norm(pred_xyz, axis=-1) - 1.0)))
        if max_norm_err >= 1e-12:
            raise AssertionError(f"S1 pred_xyz normalization exceeded 1e-12 ({max_norm_err:.3e}) for {s1_key}")
        pred_spread = np.clip(raw_sp, 0.0, np.pi)

        if sel_idx is None and "trace_ortho_rad_mean" in d:
            trace_errs = np.asarray(d["trace_ortho_rad_mean"], dtype=np.float64)
            trace_vids = [str(v) for v in d["trace_video_ids"].tolist()] if "trace_video_ids" in d else None
            trace_usrs = [str(u) for u in d["trace_user_ids"].tolist()] if "trace_user_ids" in d else None
        else:
            trace_errs = None
            trace_vids = None
            trace_usrs = None

    s1_recs = _read_jsonl_by_key(s1_zeroshot_dir / "metrics.jsonl")
    s1_rec = {} if sel_idx is not None else s1_recs.get(s1_key, {})
    return {
        "s1_key": s1_key,
        "pred_xyz": pred_xyz,
        "pred_spread_rad": pred_spread,
        "trace_ortho_rad_mean": trace_errs,
        "trace_video_ids": trace_vids,
        "trace_user_ids": trace_usrs,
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
    if sp in ("test", "test_4vid") and sal_source == "gt_sal":
        leak = sorted({e.user_id for e in entries} & u_train)
        if leak:
            raise AssertionError(f"GT_Sal leakage guard: test split {ds}/{sp} includes U_train users {leak}")

    any_in_u_train = any(e.user_id in u_train for e in entries)
    shared_user = sal_source == "cb_sal" or not any_in_u_train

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
    s1_content_cf_dir: Path | None,
    peak1_factual: np.ndarray,
    vid_ids: Sequence[str],
    usr_ids: Sequence[str],
    orig_idx: np.ndarray,
) -> None:
    if s1_content_cf_dir is None:
        return
    sal_cell = s1_content_cf_dir / "cells" / f"{ds}__{sp}__sal_only_peak1__{sal_source}__peak1__factual.npz"
    if not sal_cell.is_file():
        return
    with np.load(sal_cell) as d:
        if "pred_xyz_q50" not in d or "origin_indices" not in d:
            return
        ref_v = [str(v) for v in d["origin_video_ids"].tolist()]
        ref_u = [str(u) for u in d["origin_user_ids"].tolist()]
        ref_o = np.asarray(d["origin_indices"], dtype=np.int64)
        if ref_v != list(vid_ids) or ref_u != list(usr_ids) or not np.array_equal(ref_o, orig_idx):
            return
        ref_pk1 = normalize_xyz(np.asarray(d["pred_xyz_q50"], dtype=np.float64))
        max_diff = float(np.max(orthodromic_distance_rad(peak1_factual, ref_pk1)))
        if max_diff >= 1e-2:
            raise AssertionError(
                f"Saliency peak1 mismatch vs {sal_cell}: max orthodromic diff {max_diff:.4e} >= 1e-2 rad"
            )


def _compute_static_baseline_5s_and_1s(
    *,
    ds: str,
    sp: str,
    hist_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    s0_run_dir: Path | None,
    is_quick: bool,
) -> tuple[float, float, dict[tuple[str, str], np.ndarray] | None]:
    p_static = np.repeat(normalize_xyz(hist_xyz[:, -1, :])[:, None, :], gt_xyz.shape[1], axis=1)
    errs = orthodromic_distance_rad(p_static, gt_xyz)
    static_1s = float(np.mean(errs[:, 4]))
    static_5s = float(np.mean(errs[:, 24]))

    s0_trace_map: dict[tuple[str, str], np.ndarray] | None = None
    if not is_quick and s0_run_dir is not None:
        s0_recs = _read_jsonl_by_key(s0_run_dir / "metrics.jsonl")
        s0_key = f"{ds}__{sp}__static"
        if s0_key in s0_recs and int(s0_recs[s0_key]["n_origins"]) == int(gt_xyz.shape[0]):
            static_1s = float(s0_recs[s0_key]["ortho_rad_1s"])
            static_5s = float(s0_recs[s0_key]["ortho_rad_5s"])
            s0_cell = s0_run_dir / "cells" / f"{s0_key}.npz"
            if s0_cell.is_file():
                s0_trace_map, _ = _load_trace_errors_from_cell(s0_cell)
    return static_1s, static_5s, s0_trace_map


def _build_time_shuffled_features(
    *,
    ds: str,
    vid_ids: Sequence[str],
    usr_ids: Sequence[str],
    orig_idx: np.ndarray,
    pair_keys: Sequence[tuple[str, str]],
    peak1_seq_by_pair: Mapping[tuple[str, str], np.ndarray],
    conc_seq_by_pair: Mapping[tuple[str, str], np.ndarray],
    m_hist: int,
    horizon: int,
    shuffle_mode: str,
    cf_seed: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    n_origins = len(orig_idx)
    pk1_out = np.empty((n_origins, horizon, 3), dtype=np.float64)
    conc_out = np.empty((n_origins, horizon), dtype=np.float64)
    kw_list: list[dict[str, Any]] = []
    for i in range(n_origins):
        pk = pair_keys[i]
        vid = str(vid_ids[i])
        uid = str(usr_ids[i])
        oi = int(orig_idx[i])
        kw = {
            "origin_idx": oi,
            "m_history": m_hist,
            "horizon": horizon,
            "mode": shuffle_mode,
            "block_size": BLOCK_SIZE_STEPS,
            "cf_seed": cf_seed,
            "dataset": ds,
            "video_id": vid,
            "user_id": uid,
        }
        kw_list.append(kw)
        stacked = np.column_stack([peak1_seq_by_pair[pk], conc_seq_by_pair[pk]])
        _, fut = build_cf_time_shuffle(stacked, **kw)
        pk1_out[i] = normalize_xyz(fut[:, :3])
        conc_out[i] = np.clip(fut[:, 3], 0.0, 1.0)
    return pk1_out, conc_out, kw_list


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
        "latency_ms_per_origin": round((float(fusion_sec) * 1000.0) / float(n_origins), 6),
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
    cov_repr_ref: str,
    sal_source: str,
    fusion_method: str,
    variant: str,
    cal_scope: str,
    params: Mapping[str, Any],
    n_free_params: int,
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
) -> dict[str, Any]:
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
        "cov_repr_ref": cov_repr_ref,
        "sal_source": sal_source,
        "fusion_method": fusion_method,
        "variant": variant,
        "cal_scope": cal_scope,
        "params": dict(params),
        "n_free_params": int(n_free_params),
        "s1_parent_key": s1_parent_key,
        "derived_from_key": derived_from_key,
        "shuffle_mode": shuffle_mode,
        "cf_seed": int(cf_seed),
        "n_norm_fallbacks": int(n_norm_fallbacks),
        "n_videos": len({e.video_id for e in entries}),
        "n_users": len({e.user_id for e in entries}),
        "n_traces": len(entries),
        "n_origins": n_origins,
        "elapsed_sec": round(elapsed, 4),
        **agg["summary"],
        **lat_summary,
    }
    _check_finite_record(record)
    run.append_metrics(record)
    return record


def _run_fusion_variant(
    *,
    method: str,
    params: Mapping[str, Any],
    pred_xyz: np.ndarray,
    pred_spread_rad: np.ndarray,
    static_xyz: np.ndarray,
    peak1_xyz: np.ndarray,
    concentration: np.ndarray,
    sal_seq_by_pair: Mapping[tuple[str, str], np.ndarray],
    pair_keys: Sequence[tuple[str, str]],
    origin_indices: np.ndarray,
    variant: str,
    q_arr: np.ndarray,
    time_shuffle_kwargs: Sequence[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, int]:
    if variant == "ablate_equal_weights":
        if method == "vmf_bayes":
            return fuse_vmf_bayes_from_sequences(
                pred_xyz,
                pred_spread_rad,
                sal_seq_by_pair=sal_seq_by_pair,
                pair_keys=pair_keys,
                origin_indices=origin_indices,
                kappa_0=1.0,
                beta=1.0,
                q=q_arr,
            )
        return fuse_equal_weights(
            method,
            pred_xyz,
            pred_spread_rad,
            static_xyz,
            peak1_xyz,
            concentration,
            q=q_arr,
            return_fallbacks=True,
        )

    eff_params = no_content_params(method, params) if variant == "ablate_no_content" else params
    if method == "vmf_bayes":
        return fuse_vmf_bayes_from_sequences(
            pred_xyz,
            pred_spread_rad,
            sal_seq_by_pair=sal_seq_by_pair,
            pair_keys=pair_keys,
            origin_indices=origin_indices,
            kappa_0=float(eff_params["kappa_0"]),
            beta=float(eff_params["beta"]),
            peak1_xyz=peak1_xyz,
            single_peak_mode=(variant == "ablate_no_conc"),
            time_shuffle_kwargs=time_shuffle_kwargs if variant == "ablate_cf_time_shuffle" else None,
            wrap=(variant == "ablate_cf_other_video"),
            q=q_arr,
        )

    return apply_fusion(
        method,
        pred_xyz=pred_xyz,
        pred_spread_rad=pred_spread_rad,
        static_xyz=static_xyz,
        peak1_xyz=peak1_xyz,
        concentration=concentration,
        params=eff_params,
        q=q_arr,
        return_fallbacks=True,
    )


def _n_free_params_for(method: str, variant: str) -> int:
    if variant in ("ablate_equal_weights", "ablate_cf_other_video", "ablate_cf_time_shuffle"):
        return 0
    if variant == "ablate_no_content":
        return 1 if method in ("tri_anchor_blend", "tangent_residual") else 0
    return 2


def _extract_params_for_ds(param_spec: Mapping[str, Any], cal_scope: str, ds: str) -> dict[str, Any]:
    if cal_scope in param_spec and isinstance(param_spec[cal_scope], Mapping):
        inner = param_spec[cal_scope]
        if cal_scope == "per_dataset":
            return dict(inner[ds])
        return dict(inner)
    if ds in param_spec and isinstance(param_spec[ds], Mapping):
        return dict(param_spec[ds])
    return dict(param_spec)


def _format_summary_table(records: list[dict[str, Any]]) -> str:
    headers = [
        "key",
        "n_traces",
        "n_origins",
        "ortho_1s",
        "ortho_3s",
        "ortho_5s",
        "mean_all",
        "fov_iou_5s",
        "tile_hit_5s",
        "e2e_bs1_p50_ms",
    ]
    rows: list[list[str]] = []
    for r in records:
        e2e = r.get("e2e_online_bs1_ms_p50")
        e2e_str = "-" if e2e is None else f"{float(e2e):.3f}"
        rows.append(
            [
                str(r["key"]),
                str(r["n_traces"]),
                str(r["n_origins"]),
                f"{r['ortho_rad_1s']:.4f}",
                f"{r['ortho_rad_3s']:.4f}",
                f"{r['ortho_rad_5s']:.4f}",
                f"{r['ortho_rad_mean_all']:.4f}",
                f"{r['fov_iou_5s']:.4f}",
                f"{r['tile_hit_5s']:.4f}",
                e2e_str,
            ]
        )
    return _format_table(headers, rows)


def _format_baseline_deltas_table(
    run: RunDir,
    records: list[dict[str, Any]],
    *,
    s1_zeroshot_dir: Path | None,
    s0_run_dir: Path | None,
) -> str | None:
    target_rows = [r for r in records if r.get("variant") in ("main", "pooled", "per_dataset", "static_plus_sal")]
    if not target_rows:
        return None
    rows: list[list[str]] = []
    for r in target_rows:
        cell_path = run.cell_path(r["key"])
        if not cell_path.is_file():
            continue
        f_map, _ = _load_trace_errors_from_cell(cell_path)
        keys_ord = sorted(f_map)
        f_5s = np.array([f_map[k][24] for k in keys_ord])
        f_all = np.array([np.mean(f_map[k]) for k in keys_ord])

        def _delta_vs_cell(other_npz: Path | None) -> tuple[str, str]:
            if other_npz is None or not other_npz.is_file():
                return "-", "-"
            o_map, _ = _load_trace_errors_from_cell(other_npz)
            if set(o_map) != set(f_map):
                return "mismatch", "mismatch"
            o_5s = np.array([o_map[k][24] for k in keys_ord])
            o_all = np.array([np.mean(o_map[k]) for k in keys_ord])
            m5, l5, h5 = paired_bootstrap_ci(f_5s, o_5s, n_boot=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED)
            ma, la, ha = paired_bootstrap_ci(f_all, o_all, n_boot=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED)
            return f"{m5:+.4f} [{l5:+.4f},{h5:+.4f}]", f"{ma:+.4f} [{la:+.4f},{ha:+.4f}]"

        s1_npz = None
        if s1_zeroshot_dir is not None and r.get("s1_parent_key"):
            s1_npz = s1_zeroshot_dir / "cells" / f"{r['s1_parent_key']}.npz"
        s0_npz = None
        if s0_run_dir is not None:
            s0_npz = s0_run_dir / "cells" / f"{r['dataset']}__{r['split']}__static.npz"

        d_s1_5, d_s1_a = _delta_vs_cell(s1_npz)
        d_s0_5, d_s0_a = _delta_vs_cell(s0_npz)
        if d_s1_5 == "-" and d_s0_5 == "-":
            continue
        rows.append([str(r["key"]), d_s1_5, d_s1_a, d_s0_5, d_s0_a])

    if not rows:
        return None
    headers = ["key", "d_vs_S1@5s", "d_vs_S1@all", "d_vs_S0_static@5s", "d_vs_S0_static@all"]
    return _format_table(headers, rows)


def _format_ablation_and_cf_table(
    run: RunDir,
    records: list[dict[str, Any]],
    *,
    s1_content_cf_dir: Path | None,
) -> str | None:
    by_tuple: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    main_variant_by_group: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for r in records:
        tup = (r["dataset"], r["split"], r["base_model"], r["sal_source"], r["fusion_method"], r["variant"])
        by_tuple[tup] = r
        if r["variant"] in ("main", r.get("cal_scope")):
            if r["variant"] == "main" or (r["dataset"], r["split"], r["base_model"], r["sal_source"], r["fusion_method"]) not in main_variant_by_group:
                main_variant_by_group[(r["dataset"], r["split"], r["base_model"], r["sal_source"], r["fusion_method"])] = r

    s1_cf_by_tuple: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    if s1_content_cf_dir is not None and (s1_content_cf_dir / "metrics.jsonl").is_file():
        for rr in _read_jsonl_by_key(s1_content_cf_dir / "metrics.jsonl").values():
            s1_cf_by_tuple[(rr["dataset"], rr["split"], rr["model"], rr["sal_source"], rr["condition"])] = rr

    rows: list[list[str]] = []
    for (ds, sp, mod, sal_src, method), r_main in sorted(main_variant_by_group.items()):
        if mod == "static":
            continue
        main_cell = run.cell_path(r_main["key"])
        if not main_cell.is_file():
            continue
        m_map, _ = _load_trace_errors_from_cell(main_cell)
        keys_ord = sorted(m_map)
        m_5s = np.array([m_map[k][24] for k in keys_ord])

        def _ci_diff(other_rec: dict[str, Any] | None, other_dir: Path | None, base_vals: np.ndarray) -> str:
            if other_rec is None:
                return "-"
            cpath = (other_dir / "cells" / f"{other_rec['key']}.npz") if other_dir else run.cell_path(other_rec["key"])
            if not cpath.is_file():
                return "-"
            omap, _ = _load_trace_errors_from_cell(cpath)
            if set(omap) != set(m_map):
                return "mismatch"
            ovals = np.array([omap[k][24] for k in keys_ord])
            m, lo, hi = paired_bootstrap_ci(base_vals, ovals, n_boot=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED)
            return f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]"

        r_nc = by_tuple.get((ds, sp, mod, sal_src, method, "ablate_no_content"))
        r_ov = by_tuple.get((ds, sp, mod, sal_src, method, "ablate_cf_other_video"))
        r_ts = by_tuple.get((ds, sp, mod, sal_src, method, "ablate_cf_time_shuffle"))
        s2_gain = _ci_diff(r_nc, None, m_5s)
        s2_vid = _ci_diff(r_ov, None, m_5s)
        s2_time = _ci_diff(r_ts, None, m_5s)

        s1_gain = "-"
        s1_vid = "-"
        s1_time = "-"
        s1_fac = s1_cf_by_tuple.get((ds, sp, mod, sal_src, "factual"))
        if s1_fac is not None and s1_content_cf_dir is not None:
            s1_fcell = s1_content_cf_dir / "cells" / f"{s1_fac['key']}.npz"
            if s1_fcell.is_file():
                f1_map, _ = _load_trace_errors_from_cell(s1_fcell)
                if set(f1_map) == set(m_map):
                    f1_5s = np.array([f1_map[k][24] for k in keys_ord])
                    s1_nc = s1_cf_by_tuple.get((ds, sp, mod, sal_src, "no_content"))
                    s1_ov = s1_cf_by_tuple.get((ds, sp, mod, sal_src, "cf_other_video"))
                    s1_ts = s1_cf_by_tuple.get((ds, sp, mod, sal_src, "cf_time_shuffle"))
                    s1_gain = _ci_diff(s1_nc, s1_content_cf_dir, f1_5s)
                    s1_vid = _ci_diff(s1_ov, s1_content_cf_dir, f1_5s)
                    s1_time = _ci_diff(s1_ts, s1_content_cf_dir, f1_5s)

        rows.append([f"{ds}/{sp}/{mod}/{sal_src}/{method}", s2_gain, s2_vid, s2_time, s1_gain, s1_vid, s1_time])

    if not rows:
        return None
    headers = ["group", "S2_d_gain@5s", "S2_d_vid@5s", "S2_d_time@5s", "S1_d_gain@5s", "S1_d_vid@5s", "S1_d_time@5s"]
    return _format_table(headers, rows)


def _format_val_gate_report(frozen_spec: Mapping[str, Any]) -> str:
    lines = [
        f"Val-Gate Verdict: {frozen_spec.get('val_gate_verdict')} | method*={frozen_spec.get('fusion_method')} | cal_scope*={frozen_spec.get('cal_scope')}"
    ]
    per_sal = frozen_spec.get("per_sal_source", {})
    for sal_src, block in per_sal.items():
        gate = block.get("val_gate", {})
        lines.append(f"  [sal_source={sal_src}] verdict={gate.get('val_gate_verdict', frozen_spec.get('val_gate_verdict'))}")
        for mod, mg in gate.get("macro_gates", {}).items():
            lines.append(
                f"    macro({mod}): 5s={mg['macro_fusion_5s']:.4f} vs target<={mg['macro_target_5s']:.4f} "
                f"(margin_ok={mg['macro_margin_ok']}, split_ok={mg['dataset_split_rule_ok']}, passed={mg['passed']})"
            )
        for dm_key, dg in gate.get("dataset_gates", {}).items():
            chk = dg["checks"]
            ci = dg["bootstrap_delta_vs_s1_5s"]
            lines.append(
                f"    {dm_key}: 5s={dg['fusion_5s']:.4f} (dS1={dg['delta_vs_s1_5s']:+.4f} "
                f"[{ci[1]:+.4f},{ci[2]:+.4f}], dS0={dg['delta_vs_s0_5s']:+.4f}, "
                f"d1s={dg['delta_vs_s1_1s']:+.4f}, dCF={dg['delta_cf_vid_5s']:+.4f}) "
                f"checks={chk} -> passed={dg['passed']}"
            )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage S2 training-free spherical fusion experiments.")
    parser.add_argument("--mode", choices=["val_cal", "test_frozen"], default="val_cal")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets (default: david_mmsys18,fan_nossdav17).")
    parser.add_argument("--splits", nargs="+", default=None, help="Splits (validated against --mode).")
    parser.add_argument("--models", nargs="+", default=None, help="Base motion models (default: chronos2,chronos3_base).")
    parser.add_argument("--coord", type=str, default=None, help="Coordinate mode (default: xyz_renorm or from frozen_spec).")
    parser.add_argument("--m-history", type=int, default=None, help="History length M (default: 15 or from frozen_spec).")
    parser.add_argument("--cov-repr-ref", type=str, default="none", help="Reference S1 cov_repr label for provenance.")
    parser.add_argument("--sal-sources", nargs="+", default=None, help="Saliency sources (default: gt_sal).")
    parser.add_argument("--methods", nargs="+", default=None, help="Candidate fusion methods.")
    parser.add_argument("--cal-scopes", nargs="+", default=None, help="Calibration scopes (pooled,per_dataset).")
    parser.add_argument("--ablations", nargs="+", default=None, help="Ablation variants to run.")
    parser.add_argument("--include-static-control", dest="include_static_control", action="store_true", default=True)
    parser.add_argument("--no-include-static-control", dest="include_static_control", action="store_false")
    parser.add_argument("--s1-zeroshot-dir", type=Path, default=None, help="Path to S1 exp1_zeroshot run dir.")
    parser.add_argument("--s1-content-cf-dir", type=Path, default=None, help="Optional S1 exp1_content_cf run dir.")
    parser.add_argument("--s0-run-dir", type=Path, default=None, help="Optional S0 exp0_baselines run dir.")
    parser.add_argument("--frozen-spec", type=Path, default=None, help="Path to val_cal/frozen_spec.json (required in test_frozen).")
    parser.add_argument("--shuffle-mode", choices=list(SHUFFLE_MODES), default="block_video")
    parser.add_argument("--cf-seed", type=int, default=DEFAULT_PROTOCOL.RANDOM_SEED)
    parser.add_argument("--latency-probe", action="store_true", help="Measure single-origin bs=1 fusion latency.")
    parser.add_argument("--save-preds", dest="save_preds", action="store_true", default=None)
    parser.add_argument("--no-save-preds", dest="save_preds", action="store_false")
    parser.add_argument("--quick", action="store_true", help="Cap val to 2 videos x 5 users (val_cal only).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-name", type=str, default=None, help="Run name under results/exp2_fusion/.")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override VPF_DATA_DIR.")
    parser.add_argument("--results-dir", type=Path, default=None, help="Override RESULTS_DIR.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = DEFAULT_PROTOCOL
    res_root = (args.results_dir or results_root()).expanduser()

    # Summary-only path works without strict mode validation against splits/frozen-spec.
    if args.summary_only:
        run_name = args.run_name or ("colab_quick" if args.quick else args.mode)
        run = RunDir("exp2_fusion", run_name, root=res_root)
        records = run.read_metrics()
        if not records:
            raise FileNotFoundError(f"No metrics found in {run.metrics_file}")
        for r in records:
            _check_finite_record(r)

        s1_zs_dir = (args.s1_zeroshot_dir or (res_root / "exp1_zeroshot" / ("test_frozen" if args.mode == "test_frozen" else "val_grid"))).expanduser()
        s1_cf_dir = (args.s1_content_cf_dir or (res_root / "exp1_content_cf" / ("test_frozen" if args.mode == "test_frozen" else "val_dev"))).expanduser()
        s0_dir = (args.s0_run_dir or (res_root / "exp0_baselines" / "main")).expanduser()

        print(_format_summary_table(records))
        d_tbl = _format_baseline_deltas_table(run, records, s1_zeroshot_dir=s1_zs_dir, s0_run_dir=s0_dir)
        if d_tbl:
            print("\nTrace-clustered paired bootstrap 95% CI deltas vs S1 & S0 static (B=2000, seed=42):")
            print(d_tbl)
        ab_tbl = _format_ablation_and_cf_table(run, records, s1_content_cf_dir=s1_cf_dir)
        if ab_tbl:
            print("\nAblation & S2-vs-S1 counterfactual deltas (95% CI, B=2000, seed=42):")
            print(ab_tbl)
        spec_path = args.frozen_spec or (run.path / "frozen_spec.json")
        if spec_path.is_file():
            print("\n" + _format_val_gate_report(json.loads(spec_path.read_text(encoding="utf-8"))))
        return 0

    # Strict mode & leakage guardrails.
    explicit_splits = _parse_tokens(args.splits, ()) if args.splits else None
    if args.mode == "val_cal":
        if args.frozen_spec is not None:
            raise ValueError("--frozen-spec is forbidden in --mode val_cal")
        if explicit_splits is not None and any(sp != "val" for sp in explicit_splits):
            raise ValueError(f"--mode val_cal hard-locks splits=('val',); got {explicit_splits}")
        active_splits = ("val",)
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
        verdict = frozen_spec.get("val_gate_verdict")
        if verdict != "PASS_TO_FREEZE":
            raise RuntimeError(
                f"Refusing --mode test_frozen: val_gate_verdict={verdict!r} != 'PASS_TO_FREEZE' in {frozen_path}"
            )
        active_splits = ("test",)

    datasets = _parse_tokens(args.datasets, PRIMARY_DATASETS)
    for ds in datasets:
        if ds not in DATASETS:
            raise ValueError(f"Unknown dataset {ds!r}; choose from {sorted(DATASETS)}")

    if args.mode == "val_cal":
        models = _parse_tokens(args.models, ("chronos2", "chronos3_base"))
        for mod in models:
            if mod not in MODEL_REGISTRY:
                raise ValueError(f"Unknown model {mod!r}; choose from {sorted(MODEL_REGISTRY)}")
        coord = validate_coord_mode(args.coord or "xyz_renorm")
        m_hist = int(args.m_history if args.m_history is not None else 15)
        sal_sources = _parse_tokens(args.sal_sources, ("gt_sal",))
        for s in sal_sources:
            validate_sal_source(s)
        methods = _parse_tokens(args.methods, FUSION_METHODS)
        for m in methods:
            validate_fusion_method(m)
        cal_scopes = _parse_tokens(args.cal_scopes, ("pooled",) if args.quick else CAL_SCOPES)
        for sc in cal_scopes:
            validate_cal_scope(sc)
        default_abls: tuple[str, ...] = () if args.quick else ABLATION_VARIANTS
        ablations = _parse_tokens(args.ablations, default_abls)
        for ab in ablations:
            if ab not in ABLATION_VARIANTS:
                raise ValueError(f"Unknown ablation {ab!r}; expected one of {ABLATION_VARIANTS}")
        save_preds = bool(args.save_preds) if args.save_preds is not None else False
        run_name = args.run_name or ("colab_quick" if args.quick else "val_cal")
        s1_zeroshot_dir = (args.s1_zeroshot_dir or (res_root / "exp1_zeroshot" / "val_grid")).expanduser()
        s1_content_cf_dir = (args.s1_content_cf_dir or (res_root / "exp1_content_cf" / "val_dev")).expanduser()
    else:
        spec_models = tuple(str(m) for m in frozen_spec["models"])
        models = _parse_tokens(args.models, spec_models)
        for mod in models:
            if mod not in spec_models:
                raise ValueError(f"Model {mod!r} not in frozen_spec['models']={spec_models}")
        coord = validate_coord_mode(args.coord or str(frozen_spec["coord"]))
        if coord != str(frozen_spec["coord"]):
            raise ValueError(f"--coord={coord!r} does not match frozen_spec coord={frozen_spec['coord']!r}")
        m_hist = int(args.m_history if args.m_history is not None else frozen_spec["m_history"])
        if m_hist != int(frozen_spec["m_history"]):
            raise ValueError(f"--m-history={m_hist} does not match frozen_spec m_history={frozen_spec['m_history']}")
        spec_sal = tuple(str(s) for s in frozen_spec["sal_sources"])
        sal_sources = _parse_tokens(args.sal_sources, spec_sal)
        for s in sal_sources:
            validate_sal_source(s)
            if s not in spec_sal:
                raise ValueError(f"sal_source {s!r} not in frozen_spec['sal_sources']={spec_sal}")
        methods = (validate_fusion_method(str(frozen_spec["fusion_method"])),)
        cal_scopes = (validate_cal_scope(str(frozen_spec["cal_scope"])),)
        ablations = _parse_tokens(args.ablations, ABLATION_VARIANTS)
        for ab in ablations:
            if ab not in ABLATION_VARIANTS:
                raise ValueError(f"Unknown ablation {ab!r}; expected one of {ABLATION_VARIANTS}")
        save_preds = bool(args.save_preds) if args.save_preds is not None else True
        run_name = args.run_name or "test_frozen"
        s1_zeroshot_dir = (args.s1_zeroshot_dir or (res_root / "exp1_zeroshot" / "test_frozen")).expanduser()
        s1_content_cf_dir = (args.s1_content_cf_dir or (res_root / "exp1_content_cf" / "test_frozen")).expanduser()

    if m_hist < 1 or m_hist > cfg.INIT_WINDOW:
        raise ValueError(f"m_history={m_hist} must be in [1, {cfg.INIT_WINDOW}]")

    s0_run_dir = (args.s0_run_dir or (res_root / "exp0_baselines" / "main")).expanduser()
    vpf_data_dir = (args.data_dir or data_root()).expanduser()
    run = RunDir("exp2_fusion", run_name, root=res_root)
    setup_logging(run.path / "log.txt")

    config_payload = {
        "protocol": dataclasses.asdict(cfg),
        "mode": args.mode,
        "quick": bool(args.quick),
        "datasets": list(datasets),
        "splits": list(active_splits),
        "models": list(models),
        "coord": coord,
        "m_history": int(m_hist),
        "cov_repr_ref": args.cov_repr_ref,
        "sal_sources": list(sal_sources),
        "methods": list(methods),
        "cal_scopes": list(cal_scopes),
        "ablations": list(ablations),
        "include_static_control": bool(args.include_static_control),
        "shuffle_mode": args.shuffle_mode,
        "cf_seed": int(args.cf_seed),
        "latency_probe": bool(args.latency_probe),
        "save_preds": bool(save_preds),
    }
    run.write_config(
        config_payload,
        resume=args.resume,
        ignore_keys=("datasets", "models", "sal_sources", "ablations", "latency_probe", "save_preds", "cov_repr_ref"),
    )

    done = run.done_keys() if args.resume else set()
    existing_records_by_key = run.read_metrics()
    rec_by_key: dict[str, dict[str, Any]] = {str(r["key"]): r for r in existing_records_by_key}

    q_arr = fibonacci_sphere(cfg.FOV_QUADRATURE_POINTS)
    window_cache: dict[tuple[str, str], tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]] = {}
    sal_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    s1_cache: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _get_windows(ds: str, sp: str) -> tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]:
        ck = (ds, sp)
        if ck not in window_cache:
            entries = load_split(ds, sp, root=vpf_data_dir)
            if args.quick:
                entries = select_quick_subset(entries, max_videos=2, max_users=5)
            hist, gt, vid_ids, usr_ids, orig_idx = load_split_windows_with_indices(
                ds,
                entries,
                m_history=m_hist,
                horizon=cfg.HORIZON_STEPS,
                root=vpf_data_dir,
                cfg=cfg,
            )
            if hist.shape[0] == 0:
                raise RuntimeError(f"Split {ds}/{sp} yielded zero valid origins")
            window_cache[ck] = (entries, hist, gt, vid_ids, usr_ids, orig_idx)
        return window_cache[ck]

    def _get_saliency(ds: str, sp: str, sal_src: str) -> dict[str, Any]:
        ck = (ds, sp, sal_src)
        if ck not in sal_cache:
            entries, _, _, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
            sal_bundle = _load_split_saliency(
                ds=ds,
                sp=sp,
                sal_source=sal_src,
                entries=entries,
                vid_ids=vid_ids,
                usr_ids=usr_ids,
                vpf_data_dir=vpf_data_dir,
                cfg=cfg,
                q_arr=q_arr,
            )
            peak1_fac = normalize_xyz(
                gather_origin_slices(sal_bundle["peak1_seq_by_pair"], sal_bundle["pair_keys"], orig_idx, horizon=cfg.HORIZON_STEPS)
            )
            conc_fac = np.clip(
                gather_origin_slices(sal_bundle["conc_seq_by_pair"], sal_bundle["pair_keys"], orig_idx, horizon=cfg.HORIZON_STEPS),
                0.0,
                1.0,
            )
            _crosscheck_sal_only_peak1(
                ds=ds,
                sp=sp,
                sal_source=sal_src,
                s1_content_cf_dir=s1_content_cf_dir if s1_content_cf_dir.is_dir() else None,
                peak1_factual=peak1_fac,
                vid_ids=vid_ids,
                usr_ids=usr_ids,
                orig_idx=orig_idx,
            )
            sal_bundle["peak1_factual"] = peak1_fac
            sal_bundle["conc_factual"] = conc_fac
            sal_cache[ck] = sal_bundle
        return sal_cache[ck]

    def _get_s1(ds: str, sp: str, mod: str) -> dict[str, Any]:
        ck = (ds, sp, mod)
        if ck not in s1_cache:
            _, _, _, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
            s1_cache[ck] = _load_s1_bundle(
                ds=ds,
                sp=sp,
                model_key=mod,
                coord=coord,
                m_hist=m_hist,
                s1_zeroshot_dir=s1_zeroshot_dir,
                expected_vids=vid_ids,
                expected_usrs=usr_ids,
                expected_orig_idx=orig_idx,
                allow_quick_subset=bool(args.quick),
            )
        return s1_cache[ck]

    # =====================================================================
    # MODE 1: VAL_CAL (strictly on `val`, writes calibration_table + frozen_spec)
    # =====================================================================
    if args.mode == "val_cal":
        sp = "val"
        planned_keys: list[str] = []
        cal_records_all: list[dict[str, Any]] = []
        per_sal_frozen: dict[str, Any] = {}

        # Load S0 static anchors & S1 val anchors.
        s0_val_1s: dict[str, float] = {}
        s0_val_5s: dict[str, float] = {}
        for ds in datasets:
            _, hist, gt, _, _, _ = _get_windows(ds, sp)
            s0_1s, s0_5s, _ = _compute_static_baseline_5s_and_1s(
                ds=ds, sp=sp, hist_xyz=hist, gt_xyz=gt, s0_run_dir=s0_run_dir, is_quick=args.quick
            )
            s0_val_1s[ds] = s0_1s
            s0_val_5s[ds] = s0_5s

        for sal_src in sal_sources:
            sal_bundles = {ds: _get_saliency(ds, sp, sal_src) for ds in datasets}

            def _build_ds_inputs(mod: str | None) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
                ds_inps: dict[str, dict[str, Any]] = {}
                guard_1s: dict[str, float] = {}
                for ds in datasets:
                    _, hist, gt, _, _, orig_idx = _get_windows(ds, sp)
                    static_xyz = normalize_xyz(hist[:, -1, :])
                    sb = sal_bundles[ds]
                    if mod is None:
                        pred_xyz, pred_spread = static_motion_proxy(static_xyz, horizon=cfg.HORIZON_STEPS)
                        guard_1s[ds] = s0_val_1s[ds]
                    else:
                        s1_b = _get_s1(ds, sp, mod)
                        pred_xyz = s1_b["pred_xyz"]
                        pred_spread = s1_b["pred_spread_rad"]
                        errs = orthodromic_distance_rad(pred_xyz, gt)
                        guard_1s[ds] = float(s1_b["metrics_record"].get("ortho_rad_1s", float(np.mean(errs[:, 4]))))
                    ds_inps[ds] = {
                        "pred_xyz": pred_xyz,
                        "pred_spread_rad": pred_spread,
                        "static_xyz": static_xyz,
                        "peak1_xyz": sb["peak1_factual"],
                        "concentration": sb["conc_factual"],
                        "gt_xyz": gt,
                        "sal_seq_by_pair": sb["sal_seq_by_pair"],
                        "pair_keys": sb["pair_keys"],
                        "origin_indices": orig_idx,
                    }
                return ds_inps, guard_1s

            # Phase 1: Candidate sweep (models x methods x cal_scopes).
            sweep_records_sal: list[dict[str, Any]] = []
            params_by_mod_meth_scope: dict[tuple[str, str, str], dict[str, Any]] = {}

            for mod in models:
                ds_inps, guard_1s = _build_ds_inputs(mod)
                for method in methods:
                    for scope in cal_scopes:
                        keys_ms = [_subtask_key(ds, sp, mod, sal_src, method, scope) for ds in datasets]
                        planned_keys.extend(keys_ms)
                        if all(k in done and k in rec_by_key for k in keys_ms):
                            for ds, k in zip(datasets, keys_ms):
                                rec = rec_by_key[k]
                                sweep_records_sal.append(rec)
                            if scope == "pooled":
                                params_by_mod_meth_scope[(mod, method, scope)] = {
                                    "pooled": dict(rec_by_key[keys_ms[0]]["params"])
                                }
                            else:
                                params_by_mod_meth_scope[(mod, method, scope)] = {
                                    "per_dataset": {ds: dict(rec_by_key[k]["params"]) for ds, k in zip(datasets, keys_ms)}
                                }
                            continue

                        t_cal0 = time.perf_counter()
                        cal_res = calibrate_method_val(method, scope, ds_inps, guard_1s, q=q_arr)
                        cal_sec = time.perf_counter() - t_cal0
                        params_by_mod_meth_scope[(mod, method, scope)] = cal_res["params"]
                        cal_records_all.append({"model": mod, "sal_source": sal_src, **cal_res})

                        for ds, k in zip(datasets, keys_ms):
                            if k in done and k in rec_by_key:
                                sweep_records_sal.append(rec_by_key[k])
                                continue
                            t0 = time.perf_counter()
                            entries, hist, gt, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
                            inp = ds_inps[ds]
                            s1_b = _get_s1(ds, sp, mod)
                            p_ds = _extract_params_for_ds(cal_res["params"], scope, ds)

                            t_f0 = time.perf_counter()
                            pred_fused, n_fb = _run_fusion_variant(
                                method=method,
                                params=p_ds,
                                pred_xyz=inp["pred_xyz"],
                                pred_spread_rad=inp["pred_spread_rad"],
                                static_xyz=inp["static_xyz"],
                                peak1_xyz=inp["peak1_xyz"],
                                concentration=inp["concentration"],
                                sal_seq_by_pair=inp["sal_seq_by_pair"],
                                pair_keys=inp["pair_keys"],
                                origin_indices=orig_idx,
                                variant="main",
                                q_arr=q_arr,
                            )
                            fusion_sec = time.perf_counter() - t_f0
                            fp50, fp95 = (
                                probe_fusion_latency_bs1(
                                    method,
                                    pred_xyz=inp["pred_xyz"],
                                    pred_spread_rad=inp["pred_spread_rad"],
                                    static_xyz=inp["static_xyz"],
                                    origin_indices=orig_idx,
                                    pair_keys=inp["pair_keys"],
                                    params=p_ds,
                                    peak1_seq_by_pair=sal_bundles[ds]["peak1_seq_by_pair"],
                                    conc_seq_by_pair=sal_bundles[ds]["conc_seq_by_pair"],
                                    sal_seq_by_pair=sal_bundles[ds]["sal_seq_by_pair"],
                                    q=q_arr,
                                )
                                if args.latency_probe
                                else (None, None)
                            )
                            rec = _evaluate_and_save_subtask(
                                run=run,
                                key=k,
                                ds=ds,
                                sp=sp,
                                base_model=mod,
                                coord=coord,
                                m_hist=m_hist,
                                cov_repr_ref=args.cov_repr_ref,
                                sal_source=sal_src,
                                fusion_method=method,
                                variant=scope,
                                cal_scope=scope,
                                params=p_ds,
                                n_free_params=2,
                                s1_parent_key=s1_b["s1_key"],
                                derived_from_key=None,
                                shuffle_mode="none",
                                cf_seed=int(args.cf_seed),
                                pred_xyz_64=pred_fused,
                                pred_spread_64=inp["pred_spread_rad"],
                                gt_xyz=gt,
                                vid_ids=vid_ids,
                                usr_ids=usr_ids,
                                orig_idx=orig_idx,
                                entries=entries,
                                n_norm_fallbacks=n_fb,
                                fusion_sec=fusion_sec + cal_sec / float(len(datasets)),
                                fusion_p50=fp50,
                                fusion_p95=fp95,
                                s1_rec=s1_b["metrics_record"],
                                save_preds=save_preds,
                                cfg=cfg,
                                t0=t0,
                            )
                            rec_by_key[k] = rec
                            sweep_records_sal.append(rec)
                            log.info(
                                "Calibrated %s | ortho@5s=%.4f mean_all=%.4f params=%s",
                                k,
                                rec["ortho_rad_5s"],
                                rec["ortho_rad_mean_all"],
                                p_ds,
                            )

            # Phase 2: Lock winning cal_scope* and method* strictly on val.
            sel_res = select_scope_and_method(sweep_records_sal, methods=methods, cal_scopes=cal_scopes)
            scope_star = sel_res["cal_scope"]
            method_star = sel_res["fusion_method"]
            log.info(
                "Val selection (%s): cal_scope*=%s (gain=%.4f rad) | method*=%s",
                sal_src,
                scope_star,
                sel_res["scope_gain_rad"],
                method_star,
            )

            # Phase 3: static_plus_sal control on val under method_star.
            static_params_by_scope: dict[str, Any] = {}
            if args.include_static_control:
                st_inps, st_guard = _build_ds_inputs(None)
                for scope in cal_scopes:
                    st_var = f"static_plus_sal_{scope}"
                    keys_st = [_subtask_key(ds, sp, "static", sal_src, method_star, st_var) for ds in datasets]
                    planned_keys.extend(keys_st)
                    if all(k in done and k in rec_by_key for k in keys_st):
                        if scope == "pooled":
                            static_params_by_scope[scope] = {"pooled": dict(rec_by_key[keys_st[0]]["params"])}
                        else:
                            static_params_by_scope[scope] = {
                                "per_dataset": {ds: dict(rec_by_key[k]["params"]) for ds, k in zip(datasets, keys_st)}
                            }
                        continue

                    cal_st = calibrate_method_val(method_star, scope, st_inps, st_guard, q=q_arr)
                    static_params_by_scope[scope] = cal_st["params"]
                    cal_records_all.append({"model": "static", "sal_source": sal_src, **cal_st})
                    for ds, k in zip(datasets, keys_st):
                        if k in done and k in rec_by_key:
                            continue
                        t0 = time.perf_counter()
                        entries, _, gt, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
                        inp = st_inps[ds]
                        p_ds = _extract_params_for_ds(cal_st["params"], scope, ds)
                        t_f0 = time.perf_counter()
                        pred_st, n_fb = _run_fusion_variant(
                            method=method_star,
                            params=p_ds,
                            pred_xyz=inp["pred_xyz"],
                            pred_spread_rad=inp["pred_spread_rad"],
                            static_xyz=inp["static_xyz"],
                            peak1_xyz=inp["peak1_xyz"],
                            concentration=inp["concentration"],
                            sal_seq_by_pair=inp["sal_seq_by_pair"],
                            pair_keys=inp["pair_keys"],
                            origin_indices=orig_idx,
                            variant="main",
                            q_arr=q_arr,
                        )
                        fusion_sec = time.perf_counter() - t_f0
                        rec = _evaluate_and_save_subtask(
                            run=run,
                            key=k,
                            ds=ds,
                            sp=sp,
                            base_model="static",
                            coord=coord,
                            m_hist=m_hist,
                            cov_repr_ref=args.cov_repr_ref,
                            sal_source=sal_src,
                            fusion_method=method_star,
                            variant=st_var,
                            cal_scope=scope,
                            params=p_ds,
                            n_free_params=2,
                            s1_parent_key=None,
                            derived_from_key=None,
                            shuffle_mode="none",
                            cf_seed=int(args.cf_seed),
                            pred_xyz_64=pred_st,
                            pred_spread_64=inp["pred_spread_rad"],
                            gt_xyz=gt,
                            vid_ids=vid_ids,
                            usr_ids=usr_ids,
                            orig_idx=orig_idx,
                            entries=entries,
                            n_norm_fallbacks=n_fb,
                            fusion_sec=fusion_sec,
                            fusion_p50=None,
                            fusion_p95=None,
                            s1_rec=None,
                            save_preds=save_preds,
                            cfg=cfg,
                            t0=t0,
                        )
                        rec_by_key[k] = rec

            # Phase 4: Mandatory Val Ablations on (method_star, scope_star) + in-memory cf_other_video for Val-Gate.
            s_bar_val_by_model: dict[str, Any] = {}
            ablation_cal_params: dict[str, dict[str, Any]] = {"ablate_no_ugate": {}, "ablate_no_conc": {}}
            val_main_by_dm: dict[tuple[str, str], dict[str, Any]] = {}
            val_cf_other_by_dm: dict[tuple[str, str], dict[str, Any]] = {}
            val_main_trace_5s_by_dm: dict[tuple[str, str], np.ndarray] = {}
            s1_val_by_dm: dict[tuple[str, str], dict[str, Any]] = {}
            s1_val_trace_5s_by_dm: dict[tuple[str, str], np.ndarray] = {}

            for mod in models:
                ds_inps, guard_1s = _build_ds_inputs(mod)
                winner_param_spec = params_by_mod_meth_scope[(mod, method_star, scope_star)]

                for ds in datasets:
                    k_win = _subtask_key(ds, sp, mod, sal_src, method_star, scope_star)
                    val_main_by_dm[(ds, mod)] = rec_by_key[k_win]
                    _, val_errs = _load_trace_errors_from_cell(run.cell_path(k_win))
                    val_main_trace_5s_by_dm[(ds, mod)] = val_errs[:, 24]

                    s1_b = _get_s1(ds, sp, mod)
                    gt = ds_inps[ds]["gt_xyz"]
                    s1_errs = orthodromic_distance_rad(s1_b["pred_xyz"], gt)
                    s1_val_by_dm[(ds, mod)] = {
                        "ortho_rad_1s": float(s1_b["metrics_record"].get("ortho_rad_1s", float(np.mean(s1_errs[:, 4])))),
                        "ortho_rad_5s": float(s1_b["metrics_record"].get("ortho_rad_5s", float(np.mean(s1_errs[:, 24])))),
                    }
                    if s1_b["trace_ortho_rad_mean"] is not None:
                        s1_val_trace_5s_by_dm[(ds, mod)] = s1_b["trace_ortho_rad_mean"][:, 24]
                    else:
                        agg_s1 = aggregate_horizon_metrics(
                            s1_b["pred_xyz"],
                            gt,
                            video_ids=_get_windows(ds, sp)[3],
                            user_ids=_get_windows(ds, sp)[4],
                            cfg=cfg,
                        )
                        s1_val_trace_5s_by_dm[(ds, mod)] = agg_s1["arrays"]["trace_ortho_rad_mean"][:, 24].astype(np.float64)

                # Constant spread s_bar_val for ablate_no_ugate.
                if scope_star == "pooled":
                    s_bar_val = float(np.mean([float(np.mean(ds_inps[ds]["pred_spread_rad"])) for ds in datasets]))
                    s_bar_val_by_model[mod] = s_bar_val
                    spread_const_by_ds = {
                        ds: np.full_like(
                            ds_inps[ds]["pred_spread_rad"],
                            TRI_SPREAD_REF_RAD if method_star in ("tri_anchor_blend", "tangent_residual") else s_bar_val,
                        )
                        for ds in datasets
                    }
                else:
                    s_bar_map = {ds: float(np.mean(ds_inps[ds]["pred_spread_rad"])) for ds in datasets}
                    s_bar_val_by_model[mod] = s_bar_map
                    spread_const_by_ds = {
                        ds: np.full_like(
                            ds_inps[ds]["pred_spread_rad"],
                            TRI_SPREAD_REF_RAD if method_star in ("tri_anchor_blend", "tangent_residual") else s_bar_map[ds],
                        )
                        for ds in datasets
                    }

                # Run requested ablations.
                for ab in ablations:
                    keys_ab = [_subtask_key(ds, sp, mod, sal_src, method_star, ab) for ds in datasets]
                    planned_keys.extend(keys_ab)

                    if all(k in done and k in rec_by_key for k in keys_ab):
                        if ab in ("ablate_no_ugate", "ablate_no_conc"):
                            if scope_star == "pooled":
                                ablation_cal_params[ab][mod] = {"pooled": dict(rec_by_key[keys_ab[0]]["params"])}
                            else:
                                ablation_cal_params[ab][mod] = {
                                    "per_dataset": {ds: dict(rec_by_key[k]["params"]) for ds, k in zip(datasets, keys_ab)}
                                }
                        if ab == "ablate_cf_other_video":
                            for ds, k in zip(datasets, keys_ab):
                                val_cf_other_by_dm[(ds, mod)] = rec_by_key[k]
                        continue

                    if ab == "ablate_no_ugate":
                        cal_ab = calibrate_method_val(
                            method_star, scope_star, ds_inps, guard_1s, q=q_arr, spread_override_by_ds=spread_const_by_ds
                        )
                        ablation_cal_params[ab][mod] = cal_ab["params"]
                    elif ab == "ablate_no_conc":
                        conc_ones = {ds: np.ones_like(ds_inps[ds]["concentration"]) for ds in datasets}
                        cal_ab = calibrate_method_val(
                            method_star,
                            scope_star,
                            ds_inps,
                            guard_1s,
                            q=q_arr,
                            conc_override_by_ds=None if method_star == "vmf_bayes" else conc_ones,
                            single_peak_mode=(method_star == "vmf_bayes"),
                        )
                        ablation_cal_params[ab][mod] = cal_ab["params"]
                    else:
                        cal_ab = None

                    for ds, k in zip(datasets, keys_ab):
                        if k in done and k in rec_by_key:
                            if ab == "ablate_cf_other_video":
                                val_cf_other_by_dm[(ds, mod)] = rec_by_key[k]
                            continue

                        t0 = time.perf_counter()
                        entries, _, gt, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
                        inp = ds_inps[ds]
                        s1_b = _get_s1(ds, sp, mod)
                        sb = sal_bundles[ds]

                        eff_spread = inp["pred_spread_rad"]
                        eff_peak1 = inp["peak1_xyz"]
                        eff_conc = inp["concentration"]
                        eff_pair_keys = inp["pair_keys"]
                        ts_kwargs = None
                        shuf_tag = "none"

                        if ab == "ablate_no_ugate":
                            assert cal_ab is not None
                            p_ds = _extract_params_for_ds(cal_ab["params"], scope_star, ds)
                            eff_spread = spread_const_by_ds[ds]
                        elif ab == "ablate_no_conc":
                            assert cal_ab is not None
                            p_ds = _extract_params_for_ds(cal_ab["params"], scope_star, ds)
                            if method_star != "vmf_bayes":
                                eff_conc = np.ones_like(eff_conc)
                        elif ab == "ablate_equal_weights":
                            p_ds = equal_weights_params(method_star)
                        elif ab == "ablate_no_content":
                            p_ds = no_content_params(method_star, _extract_params_for_ds(winner_param_spec, scope_star, ds))
                        elif ab == "ablate_cf_other_video":
                            p_ds = _extract_params_for_ds(winner_param_spec, scope_star, ds)
                            other_map = build_cf_other_video_map([e.video_id for e in entries])
                            eff_pair_keys = [
                                (other_map[str(v)], "*" if sb["shared_user"] and (other_map[str(v)], "*") in sb["sal_seq_by_pair"] else str(u))
                                for v, u in zip(vid_ids, usr_ids)
                            ]
                            eff_peak1 = normalize_xyz(
                                gather_origin_slices(
                                    sb["peak1_seq_by_pair"],
                                    eff_pair_keys,
                                    orig_idx,
                                    horizon=cfg.HORIZON_STEPS,
                                    wrap=True,
                                )
                            )
                            eff_conc = np.clip(
                                gather_origin_slices(
                                    sb["conc_seq_by_pair"],
                                    eff_pair_keys,
                                    orig_idx,
                                    horizon=cfg.HORIZON_STEPS,
                                    wrap=True,
                                ),
                                0.0,
                                1.0,
                            )
                        else:  # ablate_cf_time_shuffle
                            p_ds = _extract_params_for_ds(winner_param_spec, scope_star, ds)
                            eff_peak1, eff_conc, ts_kwargs = _build_time_shuffled_features(
                                ds=ds,
                                vid_ids=vid_ids,
                                usr_ids=usr_ids,
                                orig_idx=orig_idx,
                                pair_keys=inp["pair_keys"],
                                peak1_seq_by_pair=sb["peak1_seq_by_pair"],
                                conc_seq_by_pair=sb["conc_seq_by_pair"],
                                m_hist=m_hist,
                                horizon=cfg.HORIZON_STEPS,
                                shuffle_mode=args.shuffle_mode,
                                cf_seed=int(args.cf_seed),
                            )
                            shuf_tag = args.shuffle_mode

                        t_f0 = time.perf_counter()
                        pred_ab, n_fb = _run_fusion_variant(
                            method=method_star,
                            params=p_ds,
                            pred_xyz=inp["pred_xyz"],
                            pred_spread_rad=eff_spread,
                            static_xyz=inp["static_xyz"],
                            peak1_xyz=eff_peak1,
                            concentration=eff_conc,
                            sal_seq_by_pair=sb["sal_seq_by_pair"],
                            pair_keys=eff_pair_keys,
                            origin_indices=orig_idx,
                            variant=ab,
                            q_arr=q_arr,
                            time_shuffle_kwargs=ts_kwargs,
                        )
                        fusion_sec = time.perf_counter() - t_f0
                        rec = _evaluate_and_save_subtask(
                            run=run,
                            key=k,
                            ds=ds,
                            sp=sp,
                            base_model=mod,
                            coord=coord,
                            m_hist=m_hist,
                            cov_repr_ref=args.cov_repr_ref,
                            sal_source=sal_src,
                            fusion_method=method_star,
                            variant=ab,
                            cal_scope=scope_star,
                            params=p_ds,
                            n_free_params=_n_free_params_for(method_star, ab),
                            s1_parent_key=s1_b["s1_key"],
                            derived_from_key=None,
                            shuffle_mode=shuf_tag,
                            cf_seed=int(args.cf_seed),
                            pred_xyz_64=pred_ab,
                            pred_spread_64=eff_spread,
                            gt_xyz=gt,
                            vid_ids=vid_ids,
                            usr_ids=usr_ids,
                            orig_idx=orig_idx,
                            entries=entries,
                            n_norm_fallbacks=n_fb,
                            fusion_sec=fusion_sec,
                            fusion_p50=None,
                            fusion_p95=None,
                            s1_rec=s1_b["metrics_record"],
                            save_preds=save_preds,
                            cfg=cfg,
                            t0=t0,
                        )
                        rec_by_key[k] = rec
                        if ab == "ablate_cf_other_video":
                            val_cf_other_by_dm[(ds, mod)] = rec

                # If ablate_cf_other_video wasn't in ablations (e.g. --quick), evaluate it in memory for gate diagnostics.
                for ds in datasets:
                    if (ds, mod) not in val_cf_other_by_dm:
                        entries, _, gt, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
                        inp = ds_inps[ds]
                        sb = sal_bundles[ds]
                        p_ds = _extract_params_for_ds(winner_param_spec, scope_star, ds)
                        other_map = build_cf_other_video_map([e.video_id for e in entries])
                        eff_pair_keys = [
                            (other_map[str(v)], "*" if sb["shared_user"] and (other_map[str(v)], "*") in sb["sal_seq_by_pair"] else str(u))
                            for v, u in zip(vid_ids, usr_ids)
                        ]
                        eff_pk1 = normalize_xyz(
                            gather_origin_slices(
                                sb["peak1_seq_by_pair"],
                                eff_pair_keys,
                                orig_idx,
                                horizon=cfg.HORIZON_STEPS,
                                wrap=True,
                            )
                        )
                        eff_conc = np.clip(
                            gather_origin_slices(
                                sb["conc_seq_by_pair"],
                                eff_pair_keys,
                                orig_idx,
                                horizon=cfg.HORIZON_STEPS,
                                wrap=True,
                            ),
                            0.0,
                            1.0,
                        )
                        pred_ov, _ = _run_fusion_variant(
                            method=method_star,
                            params=p_ds,
                            pred_xyz=inp["pred_xyz"],
                            pred_spread_rad=inp["pred_spread_rad"],
                            static_xyz=inp["static_xyz"],
                            peak1_xyz=eff_pk1,
                            concentration=eff_conc,
                            sal_seq_by_pair=sb["sal_seq_by_pair"],
                            pair_keys=eff_pair_keys,
                            origin_indices=orig_idx,
                            variant="ablate_cf_other_video",
                            q_arr=q_arr,
                        )
                        errs_ov = orthodromic_distance_rad(pred_ov, gt)
                        val_cf_other_by_dm[(ds, mod)] = {"ortho_rad_5s": float(np.mean(errs_ov[:, 24]))}

            # If ablations lacked ablate_no_ugate/ablate_no_conc (e.g. --quick), ensure cal params populated if needed.
            val_gate = evaluate_val_gate(
                datasets=datasets,
                models=models,
                val_main_by_dm=val_main_by_dm,
                val_cf_other_by_dm=val_cf_other_by_dm,
                val_main_trace_5s_by_dm=val_main_trace_5s_by_dm,
                s1_val_by_dm=s1_val_by_dm,
                s1_val_trace_5s_by_dm=s1_val_trace_5s_by_dm,
                s0_static_val_5s_by_ds=s0_val_5s,
            )

            per_sal_frozen[sal_src] = {
                "cal_scope": scope_star,
                "fusion_method": method_star,
                "scope_selection": sel_res,
                "params_by_model": {mod: params_by_mod_meth_scope[(mod, method_star, scope_star)] for mod in models},
                "static_plus_sal_params": static_params_by_scope.get(scope_star),
                "ablation_cal_params": ablation_cal_params,
                "s_bar_val_by_model": s_bar_val_by_model,
                "val_gate": val_gate,
            }

        final_done = run.done_keys()
        missing = [k for k in planned_keys if k not in final_done]
        if missing:
            raise RuntimeError(f"Missing subtasks after val_cal run: {missing}")

        primary_sal = "gt_sal" if "gt_sal" in per_sal_frozen else sal_sources[0]
        primary_block = per_sal_frozen[primary_sal]
        frozen_spec_out = {
            "val_gate_verdict": primary_block["val_gate"]["val_gate_verdict"],
            "coord": coord,
            "m_history": int(m_hist),
            "cov_repr_ref": args.cov_repr_ref,
            "models": list(models),
            "sal_sources": list(sal_sources),
            "cal_scope": primary_block["cal_scope"],
            "fusion_method": primary_block["fusion_method"],
            "per_sal_source": per_sal_frozen,
            "val_run_dir": str(run.path),
            "s1_zeroshot_val_dir": str(s1_zeroshot_dir),
            "git_commit": git_commit(),
            "created_at": time.ctime(),
        }
        _atomic_write_json(run.path / "calibration_table.json", {"entries": cal_records_all, "selection": per_sal_frozen})
        _atomic_write_json(run.path / "frozen_spec.json", frozen_spec_out)
        run.mark_done({"n_subtasks": len(planned_keys), "val_gate_verdict": frozen_spec_out["val_gate_verdict"]})

        all_records = run.read_metrics()
        print(_format_summary_table(all_records))
        d_tbl = _format_baseline_deltas_table(run, all_records, s1_zeroshot_dir=s1_zeroshot_dir, s0_run_dir=s0_run_dir)
        if d_tbl:
            print("\nTrace-clustered paired bootstrap 95% CI deltas vs S1 & S0 static (B=2000, seed=42):")
            print(d_tbl)
        ab_tbl = _format_ablation_and_cf_table(
            run, all_records, s1_content_cf_dir=s1_content_cf_dir if s1_content_cf_dir.is_dir() else None
        )
        if ab_tbl:
            print("\nAblation & S2-vs-S1 counterfactual deltas (95% CI, B=2000, seed=42):")
            print(ab_tbl)
        print("\n" + _format_val_gate_report(frozen_spec_out))
        return 0

    # =====================================================================
    # MODE 2: TEST_FROZEN (strictly once on `test` + derived `test_4vid`, zero search)
    # =====================================================================
    planned_test: list[tuple[str, str, str, str, str, str, str, str | None]] = []
    for ds in datasets:
        ds_splits = ["test"]
        if ds == "david_mmsys18" and (dataset_dir(ds, root=vpf_data_dir) / "splits" / "test_4vid.csv").is_file():
            ds_splits.append("test_4vid")

        for sal_src in sal_sources:
            sal_block = frozen_spec["per_sal_source"][sal_src]
            method_star = str(sal_block["fusion_method"])
            variants_order = ("main", *ablations)
            for mod in models:
                for var in variants_order:
                    for sp in ds_splits:
                        pk = (
                            _subtask_key(ds, "test", mod, sal_src, method_star, var)
                            if (ds == "david_mmsys18" and sp == "test_4vid")
                            else None
                        )
                        planned_test.append(
                            (ds, sp, mod, sal_src, method_star, var, _subtask_key(ds, sp, mod, sal_src, method_star, var), pk)
                        )
            if args.include_static_control:
                for sp in ds_splits:
                    pk = (
                        _subtask_key(ds, "test", "static", sal_src, method_star, "static_plus_sal")
                        if (ds == "david_mmsys18" and sp == "test_4vid")
                        else None
                    )
                    planned_test.append(
                        (
                            ds,
                            sp,
                            "static",
                            sal_src,
                            method_star,
                            "static_plus_sal",
                            _subtask_key(ds, sp, "static", sal_src, method_star, "static_plus_sal"),
                            pk,
                        )
                    )

    parent_pred_cache: dict[str, tuple[np.ndarray, np.ndarray, int, float]] = {}

    for ds, sp, mod, sal_src, method_star, var, key, parent_key in planned_test:
        if key in done:
            log.info("Skipping completed test_frozen subtask %s", key)
            continue

        sal_block = frozen_spec["per_sal_source"][sal_src]
        scope_star = str(sal_block["cal_scope"])
        t0 = time.perf_counter()

        if parent_key is not None:
            entries_t, hist_t, gt_t, vid_ids_t, usr_ids_t, orig_idx_t = _get_windows(ds, "test")
            entries_4 = [e for e in entries_t if e.video_id in set(DAVID_V_TEST_4VID)]
            mask = np.isin(np.asarray(vid_ids_t), list(DAVID_V_TEST_4VID))
            if not np.any(mask):
                raise RuntimeError(f"Cannot derive {key}: empty DAVID_V_TEST_4VID mask")

            if parent_key in parent_pred_cache:
                p_xyz_all, p_sp_all, _, p_fsec = parent_pred_cache[parent_key]
            else:
                p_npz = run.cell_path(parent_key)
                if not p_npz.is_file():
                    raise RuntimeError(f"Cannot derive {key} on resume: missing parent cell {p_npz}")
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

            s1_test4_rec = None
            if mod != "static":
                s1_t4_key = f"{ds}__test_4vid__{mod}__{coord}__m{m_hist}"
                s1_test4_rec = _read_jsonl_by_key(s1_zeroshot_dir / "metrics.jsonl").get(s1_t4_key) or {
                    "online_bs1_ms_p50": p_rec.get("s1_online_bs1_ms_p50"),
                    "online_bs1_ms_p95": p_rec.get("s1_online_bs1_ms_p95"),
                    "latency_ms_per_origin": p_rec.get("s1_latency_ms_per_origin"),
                    "gpu_name": p_rec.get("s1_gpu_name"),
                    "dtype": p_rec.get("s1_dtype"),
                    "batch_size": p_rec.get("s1_batch_size"),
                }

            rec = _evaluate_and_save_subtask(
                run=run,
                key=key,
                ds=ds,
                sp=sp,
                base_model=mod,
                coord=coord,
                m_hist=m_hist,
                cov_repr_ref=args.cov_repr_ref,
                sal_source=sal_src,
                fusion_method=method_star,
                variant=var,
                cal_scope=scope_star,
                params=p_rec["params"],
                n_free_params=int(p_rec["n_free_params"]),
                s1_parent_key=f"{ds}__test_4vid__{mod}__{coord}__m{m_hist}" if mod != "static" else None,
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
                s1_rec=s1_test4_rec,
                save_preds=save_preds,
                cfg=cfg,
                t0=t0,
            )
            rec_by_key[key] = rec
            log.info("Derived %s from %s | ortho@5s=%.4f mean_all=%.4f", key, parent_key, rec["ortho_rad_5s"], rec["ortho_rad_mean_all"])
            continue

        entries, hist, gt, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)
        static_xyz = normalize_xyz(hist[:, -1, :])
        sb = _get_saliency(ds, sp, sal_src)

        if mod == "static":
            pred_in, spread_in = static_motion_proxy(static_xyz, horizon=cfg.HORIZON_STEPS)
            s1_rec = None
            s1_key = None
            st_spec = sal_block.get("static_plus_sal_params")
            if not st_spec:
                raise KeyError(f"frozen_spec missing static_plus_sal_params for sal_source={sal_src!r}")
            p_ds = _extract_params_for_ds(st_spec, scope_star, ds)
        else:
            s1_b = _get_s1(ds, sp, mod)
            pred_in = s1_b["pred_xyz"]
            spread_in = s1_b["pred_spread_rad"]
            s1_rec = s1_b["metrics_record"]
            s1_key = s1_b["s1_key"]
            winner_spec = sal_block["params_by_model"][mod]
            if var == "main":
                p_ds = _extract_params_for_ds(winner_spec, scope_star, ds)
            elif var == "ablate_no_content":
                p_ds = no_content_params(method_star, _extract_params_for_ds(winner_spec, scope_star, ds))
            elif var == "ablate_equal_weights":
                p_ds = equal_weights_params(method_star)
            elif var in ("ablate_no_ugate", "ablate_no_conc"):
                ab_spec = sal_block["ablation_cal_params"].get(var, {}).get(mod)
                if not ab_spec:
                    raise KeyError(f"frozen_spec missing ablation_cal_params[{var!r}][{mod!r}]")
                p_ds = _extract_params_for_ds(ab_spec, scope_star, ds)
            else:
                p_ds = _extract_params_for_ds(winner_spec, scope_star, ds)

        eff_spread = spread_in
        eff_peak1 = sb["peak1_factual"]
        eff_conc = sb["conc_factual"]
        eff_pair_keys = sb["pair_keys"]
        eff_pk1_seq = sb["peak1_seq_by_pair"]
        eff_conc_seq = sb["conc_seq_by_pair"]
        ts_kwargs = None
        shuf_tag = "none"

        if var == "ablate_no_ugate":
            if method_star in ("tri_anchor_blend", "tangent_residual"):
                const_s = TRI_SPREAD_REF_RAD
            else:
                sb_val_mod = sal_block["s_bar_val_by_model"][mod]
                const_s = float(sb_val_mod[ds] if isinstance(sb_val_mod, Mapping) else sb_val_mod)
            eff_spread = np.full_like(spread_in, const_s)
        elif var == "ablate_no_conc":
            if method_star != "vmf_bayes":
                eff_conc = np.ones_like(eff_conc)
                eff_conc_seq = {k_seq: np.ones_like(v_seq) for k_seq, v_seq in eff_conc_seq.items()}
        elif var == "ablate_cf_other_video":
            other_map = build_cf_other_video_map([e.video_id for e in entries])
            eff_pair_keys = [
                (other_map[str(v)], "*" if sb["shared_user"] and (other_map[str(v)], "*") in sb["sal_seq_by_pair"] else str(u))
                for v, u in zip(vid_ids, usr_ids)
            ]
            eff_peak1 = normalize_xyz(
                gather_origin_slices(
                    sb["peak1_seq_by_pair"],
                    eff_pair_keys,
                    orig_idx,
                    horizon=cfg.HORIZON_STEPS,
                    wrap=True,
                )
            )
            eff_conc = np.clip(
                gather_origin_slices(
                    sb["conc_seq_by_pair"],
                    eff_pair_keys,
                    orig_idx,
                    horizon=cfg.HORIZON_STEPS,
                    wrap=True,
                ),
                0.0,
                1.0,
            )
        elif var == "ablate_cf_time_shuffle":
            eff_peak1, eff_conc, ts_kwargs = _build_time_shuffled_features(
                ds=ds,
                vid_ids=vid_ids,
                usr_ids=usr_ids,
                orig_idx=orig_idx,
                pair_keys=sb["pair_keys"],
                peak1_seq_by_pair=sb["peak1_seq_by_pair"],
                conc_seq_by_pair=sb["conc_seq_by_pair"],
                m_hist=m_hist,
                horizon=cfg.HORIZON_STEPS,
                shuffle_mode=args.shuffle_mode,
                cf_seed=int(args.cf_seed),
            )
            shuf_tag = args.shuffle_mode

        t_f0 = time.perf_counter()
        pred_fused, n_fb = _run_fusion_variant(
            method=method_star,
            params=p_ds,
            pred_xyz=pred_in,
            pred_spread_rad=eff_spread,
            static_xyz=static_xyz,
            peak1_xyz=eff_peak1,
            concentration=eff_conc,
            sal_seq_by_pair=sb["sal_seq_by_pair"],
            pair_keys=eff_pair_keys,
            origin_indices=orig_idx,
            variant=var,
            q_arr=q_arr,
            time_shuffle_kwargs=ts_kwargs,
        )
        fusion_sec = time.perf_counter() - t_f0

        fp50, fp95 = (None, None)
        if args.latency_probe and var in ("main", "static_plus_sal"):
            fp50, fp95 = probe_fusion_latency_bs1(
                method_star,
                pred_xyz=pred_in,
                pred_spread_rad=eff_spread,
                static_xyz=static_xyz,
                origin_indices=orig_idx,
                pair_keys=eff_pair_keys,
                params=p_ds,
                peak1_seq_by_pair=eff_pk1_seq,
                conc_seq_by_pair=eff_conc_seq,
                sal_seq_by_pair=sb["sal_seq_by_pair"],
                q=q_arr,
            )
        elif args.latency_probe:
            # Measure latency for ablations using the same bs=1 probe when applicable (skip slow per-origin time-shuffle setup).
            if var == "ablate_no_content":
                probe_p = no_content_params(method_star, p_ds)
                fp50, fp95 = probe_fusion_latency_bs1(
                    method_star,
                    pred_xyz=pred_in,
                    pred_spread_rad=eff_spread,
                    static_xyz=static_xyz,
                    origin_indices=orig_idx,
                    pair_keys=eff_pair_keys,
                    params=probe_p,
                    peak1_seq_by_pair=eff_pk1_seq,
                    conc_seq_by_pair=eff_conc_seq,
                    sal_seq_by_pair=sb["sal_seq_by_pair"],
                    q=q_arr,
                )
            elif var != "ablate_cf_time_shuffle" and var != "ablate_equal_weights" and not (var == "ablate_no_conc" and method_star == "vmf_bayes"):
                fp50, fp95 = probe_fusion_latency_bs1(
                    method_star,
                    pred_xyz=pred_in,
                    pred_spread_rad=eff_spread,
                    static_xyz=static_xyz,
                    origin_indices=orig_idx,
                    pair_keys=eff_pair_keys,
                    params=p_ds,
                    peak1_seq_by_pair=eff_pk1_seq,
                    conc_seq_by_pair=eff_conc_seq,
                    sal_seq_by_pair=sb["sal_seq_by_pair"],
                    q=q_arr,
                )

        rec = _evaluate_and_save_subtask(
            run=run,
            key=key,
            ds=ds,
            sp=sp,
            base_model=mod,
            coord=coord,
            m_hist=m_hist,
            cov_repr_ref=args.cov_repr_ref,
            sal_source=sal_src,
            fusion_method=method_star,
            variant=var,
            cal_scope=scope_star,
            params=p_ds,
            n_free_params=2 if var == "static_plus_sal" else _n_free_params_for(method_star, var),
            s1_parent_key=s1_key,
            derived_from_key=None,
            shuffle_mode=shuf_tag,
            cf_seed=int(args.cf_seed),
            pred_xyz_64=pred_fused,
            pred_spread_64=eff_spread,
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
        if ds == "david_mmsys18" and sp == "test":
            parent_pred_cache[key] = (pred_fused, eff_spread, n_fb, fusion_sec)
        log.info(
            "Finished %s | ortho@5s=%.4f mean_all=%.4f e2e_p50=%s",
            key,
            rec["ortho_rad_5s"],
            rec["ortho_rad_mean_all"],
            rec.get("e2e_online_bs1_ms_p50"),
        )

    final_done = run.done_keys()
    missing = [item[6] for item in planned_test if item[6] not in final_done]
    if missing:
        raise RuntimeError(f"Missing subtasks after test_frozen run: {missing}")

    run.mark_done({"n_subtasks": len(planned_test), "fusion_method": frozen_spec["fusion_method"], "cal_scope": frozen_spec["cal_scope"]})
    all_records = run.read_metrics()
    print(_format_summary_table(all_records))
    d_tbl = _format_baseline_deltas_table(run, all_records, s1_zeroshot_dir=s1_zeroshot_dir, s0_run_dir=s0_run_dir)
    if d_tbl:
        print("\nTrace-clustered paired bootstrap 95% CI deltas vs S1 & S0 static (B=2000, seed=42):")
        print(d_tbl)
    ab_tbl = _format_ablation_and_cf_table(
        run, all_records, s1_content_cf_dir=s1_content_cf_dir if s1_content_cf_dir.is_dir() else None
    )
    if ab_tbl:
        print("\nAblation & S2-vs-S1 counterfactual deltas (95% CI, B=2000, seed=42):")
        print(ab_tbl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
