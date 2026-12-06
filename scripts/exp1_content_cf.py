#!/usr/bin/env python3
"""Stage S1 RQ2: Known-future video-content covariate utilization & 4-way counterfactuals."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from vpf.coords import QUANTILE_LEVELS, serialize_history, validate_coord_mode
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
from vpf.io_utils import RunDir, fmt_seconds, results_root, setup_logging
from vpf.metrics import aggregate_horizon_metrics, fibonacci_sphere
from vpf.models import (
    MODEL_REGISTRY,
    ZeroShotForecaster,
    build_forecaster,
    derive_subset_evaluation,
    evaluate_forecaster_on_windows,
    get_model_spec,
)
from vpf.protocol import DEFAULT_PROTOCOL, normalize_xyz
from vpf.saliency import (
    CF_CONDITIONS,
    COV_REPRS,
    SAL_SOURCES,
    SHUFFLE_MODES,
    build_cf_other_video_map,
    build_condition_covariate_arrays,
    cov_dim_for,
    extract_spherical_saliency_features,
    get_u_train_users,
    load_saliency_map,
    validate_cov_repr,
    validate_sal_source,
)

log = logging.getLogger("vpf.exp1_content_cf")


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


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)] if rows else [len(h) for h in headers]
    fmt_row = lambda cols: "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)) + " |"  # noqa: E731
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    return "\n".join([fmt_row(headers), sep, *(fmt_row(r) for r in rows)])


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
        "spread_5s",
    ]
    rows: list[list[str]] = []
    for r in records:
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
                f"{r['pred_spread_rad_5s']:.4f}",
            ]
        )
    return _format_table(headers, rows)


def _load_trace_errors(run: RunDir, key: str) -> tuple[dict[tuple[str, str], np.ndarray], np.ndarray]:
    npz_path = run.cell_path(key)
    with np.load(npz_path) as d:
        errs = np.asarray(d["trace_ortho_rad_mean"], dtype=np.float64)
        vids = [str(v) for v in d["trace_video_ids"].tolist()]
        uids = [str(u) for u in d["trace_user_ids"].tolist()]
    return {(v, u): errs[i] for i, (v, u) in enumerate(zip(vids, uids))}, errs


def _paired_bootstrap_ci(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    n = len(diff)
    mean_d = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_d, float(lo), float(hi)


def _format_cf_delta_table(run: RunDir, records: list[dict[str, Any]]) -> str | None:
    by_tuple: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    no_content_by_group: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in records:
        by_tuple[(r["dataset"], r["split"], r["model"], r["sal_source"], r["cov_repr"], r["condition"])] = r
        if r["condition"] == "no_content":
            no_content_by_group[(r["dataset"], r["split"], r["model"])] = r

    groups = sorted(
        {
            (r["dataset"], r["split"], r["model"], r["sal_source"], r["cov_repr"])
            for r in records
            if r["condition"] != "no_content" and r["model"] != "sal_only_peak1"
        }
    )
    rows: list[list[str]] = []
    for ds, sp, mod, sal_src, cov_repr in groups:
        r_fac = by_tuple.get((ds, sp, mod, sal_src, cov_repr, "factual"))
        if r_fac is None or not run.cell_path(r_fac["key"]).is_file():
            continue
        fac_map, _ = _load_trace_errors(run, r_fac["key"])
        keys_ordered = sorted(fac_map)
        fac_5s = np.array([fac_map[k][24] for k in keys_ordered])
        fac_all = np.array([np.mean(fac_map[k]) for k in keys_ordered])

        def _delta_str(other_rec: dict[str, Any] | None, use_all: bool) -> str:
            if other_rec is None or not run.cell_path(other_rec["key"]).is_file():
                return "-"
            omap, _ = _load_trace_errors(run, other_rec["key"])
            if set(omap) != set(fac_map):
                return "mismatch"
            ovals = np.array([np.mean(omap[k]) if use_all else omap[k][24] for k in keys_ordered])
            fvals = fac_all if use_all else fac_5s
            m, lo, hi = _paired_bootstrap_ci(fvals, ovals, n_boot=2000, seed=42)
            return f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]"

        r_nc = by_tuple.get((ds, sp, mod, sal_src, "none", "no_content")) or no_content_by_group.get((ds, sp, mod))
        r_ov = by_tuple.get((ds, sp, mod, sal_src, cov_repr, "cf_other_video"))
        r_ts = by_tuple.get((ds, sp, mod, sal_src, cov_repr, "cf_time_shuffle"))
        rows.append(
            [
                f"{ds}/{sp}/{mod}/{sal_src}/{cov_repr}",
                _delta_str(r_nc, use_all=False),
                _delta_str(r_ov, use_all=False),
                _delta_str(r_ts, use_all=False),
                _delta_str(r_nc, use_all=True),
                _delta_str(r_ov, use_all=True),
                _delta_str(r_ts, use_all=True),
            ]
        )

    if not rows:
        return None
    headers = [
        "group",
        "d_gain@5s",
        "d_vid@5s",
        "d_time@5s",
        "d_gain@all",
        "d_vid@all",
        "d_time@all",
    ]
    return _format_table(headers, rows)


def _format_cov_repr_val_summary(records: list[dict[str, Any]]) -> str | None:
    fac_val = [r for r in records if r["split"] == "val" and r["condition"] == "factual" and r["model"] != "sal_only_peak1"]
    if not fac_val:
        return None
    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    for r in fac_val:
        grouped.setdefault((r["model"], r["sal_source"], r["cov_repr"]), {})[r["dataset"]] = r
    rows: list[list[str]] = []
    for (mod, sal_src, cov_repr), ds_map in sorted(grouped.items()):
        d_val = f"{ds_map['david_mmsys18']['ortho_rad_mean_all']:.4f}" if "david_mmsys18" in ds_map else "-"
        f_val = f"{ds_map['fan_nossdav17']['ortho_rad_mean_all']:.4f}" if "fan_nossdav17" in ds_map else "-"
        macro = float(np.mean([v["ortho_rad_mean_all"] for v in ds_map.values()]))
        rows.append([mod, sal_src, cov_repr, d_val, f_val, f"{macro:.4f}"])
    return _format_table(["model", "sal_source", "cov_repr", "david_all", "fan_all", "macro_all"], rows)


def _subtask_key(ds: str, sp: str, model: str, sal_source: str, cov_repr: str, condition: str) -> str:
    return f"{ds}__{sp}__{model}__{sal_source}__{cov_repr}__{condition}"


def _build_record(
    *,
    key: str,
    ds: str,
    sp: str,
    model_key: str,
    model_id: str,
    coord: str,
    m_hist: int,
    dtype_name: str,
    batch_size: int,
    gpu_name: str | None,
    derived_from_key: str | None,
    sal_source: str,
    cov_repr: str,
    cov_dim: int,
    condition: str,
    shuffle_mode: str | None,
    cf_seed: int,
    entries: list[SplitEntry],
    n_origins: int,
    elapsed_sec: float,
    summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "key": key,
        "dataset": ds,
        "split": sp,
        "model": model_key,
        "model_id": model_id,
        "coord": coord,
        "m_history": int(m_hist),
        "dtype": dtype_name,
        "batch_size": int(batch_size),
        "gpu_name": gpu_name,
        "derived_from_key": derived_from_key,
        "sal_source": sal_source,
        "cov_repr": cov_repr,
        "cov_dim": int(cov_dim),
        "condition": condition,
        "shuffle_mode": shuffle_mode,
        "cf_seed": int(cf_seed),
        "n_videos": len({e.video_id for e in entries}),
        "n_users": len({e.user_id for e in entries}),
        "n_traces": len(entries),
        "n_origins": int(n_origins),
        "elapsed_sec": round(elapsed_sec, 4),
        **summary,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage S1 RQ2 content counterfactual experiments.")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets (default: david_mmsys18,fan_nossdav17).")
    parser.add_argument("--splits", nargs="+", default=None, help="Splits (default: val on --quick, else val,test).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model keys (default: chronos2,chronos3_base,sal_only_peak1).",
    )
    parser.add_argument("--coord", type=str, default="xyz_renorm", help="Coordinate mode (default: xyz_renorm).")
    parser.add_argument("--m-history", type=int, default=DEFAULT_PROTOCOL.M_HISTORY_DEFAULT, help="History length M.")
    parser.add_argument("--sal-sources", nargs="+", default=None, help="Saliency sources (default: gt_sal).")
    parser.add_argument(
        "--cov-reprs",
        nargs="+",
        default=None,
        help="Covariate encodings (default: peak1 on --quick, else peak1,res_peak1).",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help="Counterfactual conditions (default: no_content,factual,cf_other_video,cf_time_shuffle).",
    )
    parser.add_argument("--shuffle-mode", choices=list(SHUFFLE_MODES), default="block_video")
    parser.add_argument("--cf-seed", type=int, default=DEFAULT_PROTOCOL.RANDOM_SEED)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--api-mode", choices=["quantiles", "df"], default="quantiles")
    parser.add_argument("--save-preds", dest="save_preds", action="store_true", default=True)
    parser.add_argument("--no-save-preds", dest="save_preds", action="store_false")
    parser.add_argument("--latency-probe", action="store_true")
    parser.add_argument("--rq1-run-dir", type=Path, default=None, help="Optional RQ1 RunDir to reuse no_content predictions.")
    parser.add_argument("--quick", action="store_true", help="Cap each split to 2 videos x 5 users on val.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = DEFAULT_PROTOCOL
    validate_coord_mode(args.coord)
    if args.m_history < 1 or args.m_history > cfg.INIT_WINDOW:
        raise ValueError(f"m_history={args.m_history} must be in [1, {cfg.INIT_WINDOW}]")

    datasets = _parse_tokens(args.datasets, PRIMARY_DATASETS)
    for ds in datasets:
        if ds not in DATASETS:
            raise ValueError(f"Unknown dataset {ds!r}")

    models = _parse_tokens(args.models, ("chronos2", "chronos3_base", "sal_only_peak1"))
    for mod in models:
        if mod != "sal_only_peak1" and mod not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model {mod!r}")

    sal_sources = _parse_tokens(args.sal_sources, ("gt_sal",))
    for s in sal_sources:
        validate_sal_source(s)

    cov_reprs = _parse_tokens(args.cov_reprs, ("peak1",) if args.quick else COV_REPRS)
    for cr in cov_reprs:
        validate_cov_repr(cr)

    conditions = _parse_tokens(args.conditions, CF_CONDITIONS)
    for cond in conditions:
        if cond not in CF_CONDITIONS:
            raise ValueError(f"Unknown condition {cond!r}; expected one of {CF_CONDITIONS}")

    explicit_splits = _parse_tokens(args.splits, ()) if args.splits else None
    run_name = args.run_name or ("quick" if args.quick else "main")
    res_root = (args.results_dir or results_root()).expanduser()
    run = RunDir("exp1_content_cf", run_name, root=res_root)

    if args.summary_only:
        records = run.read_metrics()
        if not records:
            raise FileNotFoundError(f"No metrics found in {run.metrics_file}")
        for r in records:
            _check_finite_record(r)
        print(_format_summary_table(records))
        cov_tbl = _format_cov_repr_val_summary(records)
        if cov_tbl:
            print("\nVal cov_repr comparison (factual):")
            print(cov_tbl)
        cf_tbl = _format_cf_delta_table(run, records)
        if cf_tbl:
            print("\nCounterfactual trace-clustered deltas (95% bootstrap CI, B=2000, seed=42):")
            print(cf_tbl)
        return 0

    vpf_data_dir = (args.data_dir or data_root()).expanduser()
    setup_logging(run.path / "log.txt")

    # Plan subtasks cleanly, deduplicating `no_content` across cov_reprs/sal_sources per (ds, sp, mod).
    planned: list[tuple[str, str, str, str, str, str, str, str | None]] = []
    for ds in datasets:
        if explicit_splits is not None:
            raw_splits = list(explicit_splits)
        elif args.quick:
            raw_splits = ["val"]
        else:
            raw_splits = [
                sp
                for sp in ("val", "test")
                if (dataset_dir(ds, root=vpf_data_dir) / "splits" / f"{sp}.csv").is_file()
            ]
        has_test = ds == "david_mmsys18" and "test" in raw_splits
        ds_splits: list[str] = []
        for sp in raw_splits:
            if ds == "david_mmsys18" and sp == "test_4vid" and has_test:
                continue
            ds_splits.append(sp)
            if ds == "david_mmsys18" and sp == "test" and not args.quick:
                if (dataset_dir(ds, root=vpf_data_dir) / "splits" / "test_4vid.csv").is_file():
                    ds_splits.append("test_4vid")

        for mod in models:
            if mod == "sal_only_peak1":
                if "factual" not in conditions:
                    continue
                for sal_src in sal_sources:
                    for sp in ds_splits:
                        pk = (
                            _subtask_key(ds, "test", mod, sal_src, "peak1", "factual")
                            if (ds == "david_mmsys18" and sp == "test_4vid" and has_test)
                            else None
                        )
                        planned.append(
                            (ds, sp, mod, sal_src, "peak1", "factual", _subtask_key(ds, sp, mod, sal_src, "peak1", "factual"), pk)
                        )
                continue

            if "no_content" in conditions:
                nc_sal = sal_sources[0]
                for sp in ds_splits:
                    pk = (
                        _subtask_key(ds, "test", mod, nc_sal, "none", "no_content")
                        if (ds == "david_mmsys18" and sp == "test_4vid" and has_test)
                        else None
                    )
                    planned.append(
                        (ds, sp, mod, nc_sal, "none", "no_content", _subtask_key(ds, sp, mod, nc_sal, "none", "no_content"), pk)
                    )

            for sal_src in sal_sources:
                for cov_repr in cov_reprs:
                    for cond in conditions:
                        if cond == "no_content":
                            continue
                        for sp in ds_splits:
                            pk = (
                                _subtask_key(ds, "test", mod, sal_src, cov_repr, cond)
                                if (ds == "david_mmsys18" and sp == "test_4vid" and has_test)
                                else None
                            )
                            planned.append(
                                (ds, sp, mod, sal_src, cov_repr, cond, _subtask_key(ds, sp, mod, sal_src, cov_repr, cond), pk)
                            )

    config_payload = {
        "protocol": dataclasses.asdict(cfg),
        "quantile_levels": list(QUANTILE_LEVELS),
        "quick": bool(args.quick),
        "quick_max_videos": 2 if args.quick else None,
        "quick_max_users": 5 if args.quick else None,
        "datasets": list(datasets),
        "splits": list(explicit_splits) if explicit_splits is not None else ("val" if args.quick else ["val", "test"]),
        "models": list(models),
        "coord": args.coord,
        "m_history": int(args.m_history),
        "sal_sources": list(sal_sources),
        "cov_reprs": list(cov_reprs),
        "conditions": list(conditions),
        "shuffle_mode": args.shuffle_mode,
        "cf_seed": int(args.cf_seed),
        "batch_size": int(args.batch_size),
        "dtype": args.dtype,
        "device": args.device,
        "api_mode": args.api_mode,
        "save_preds": bool(args.save_preds),
    }
    run.write_config(
        config_payload,
        resume=args.resume,
        ignore_keys=(
            "datasets",
            "splits",
            "models",
            "sal_sources",
            "cov_reprs",
            "conditions",
            "batch_size",
            "dtype",
            "device",
            "api_mode",
            "save_preds",
        ),
    )

    done = run.done_keys() if args.resume else set()
    log.info("RunDir %s | planned=%d | already_done=%d | quick=%s", run.path, len(planned), len(done), args.quick)

    q_arr = fibonacci_sphere(cfg.FOV_QUADRATURE_POINTS)
    window_cache: dict[tuple[str, str], tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]] = {}
    sal_feat_cache: dict[tuple[str, str, str], tuple[dict[tuple[str, str], dict[str, np.ndarray]], bool]] = {}
    forecasters: dict[str, ZeroShotForecaster] = {}
    parent_eval_cache: dict[str, dict[str, Any]] = {}
    existing_records_by_key: dict[str, dict[str, Any]] = {r["key"]: r for r in run.read_metrics()}

    def _get_windows(ds: str, sp: str) -> tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]:
        ck = (ds, sp)
        if ck not in window_cache:
            entries = load_split(ds, sp, root=vpf_data_dir)
            if args.quick:
                entries = select_quick_subset(entries, max_videos=2, max_users=5)
            hist, gt, vid_ids, usr_ids, orig_idx = load_split_windows_with_indices(
                ds,
                entries,
                m_history=args.m_history,
                horizon=cfg.HORIZON_STEPS,
                root=vpf_data_dir,
                cfg=cfg,
            )
            if hist.shape[0] == 0:
                raise RuntimeError(f"Split {ds}/{sp} yielded zero valid origins")
            window_cache[ck] = (entries, hist, gt, vid_ids, usr_ids, orig_idx)
        return window_cache[ck]

    def _get_sal_features(ds: str, sp: str, sal_src: str) -> tuple[dict[tuple[str, str], dict[str, np.ndarray]], bool]:
        ck = (ds, sp, sal_src)
        if ck not in sal_feat_cache:
            entries, _, _, _, _, _ = _get_windows(ds, sp)
            u_train = set(get_u_train_users(ds, root=vpf_data_dir)) if sal_src == "gt_sal" else set()
            any_in_u_train = any(e.user_id in u_train for e in entries)
            shared_user = sal_src == "cb_sal" or not any_in_u_train
            feats: dict[tuple[str, str], dict[str, np.ndarray]] = {}
            if shared_user:
                for vid in sorted({e.video_id for e in entries}):
                    sal_map = load_saliency_map(ds, vid, user_id=None, signal=sal_src, root=vpf_data_dir, cfg=cfg, q=q_arr)
                    feats[(vid, "*")] = extract_spherical_saliency_features(sal_map, q=q_arr)
            else:
                for e in entries:
                    sal_map = load_saliency_map(
                        ds, e.video_id, user_id=e.user_id, signal=sal_src, root=vpf_data_dir, cfg=cfg, q=q_arr
                    )
                    feats[(e.video_id, e.user_id)] = extract_spherical_saliency_features(sal_map, q=q_arr)
            sal_feat_cache[ck] = (feats, shared_user)
        return sal_feat_cache[ck]

    def _get_forecaster(model_key: str) -> ZeroShotForecaster:
        if model_key not in forecasters:
            forecasters[model_key] = build_forecaster(
                model_key,
                device=args.device,
                dtype=args.dtype,
                batch_size=args.batch_size,
                api_mode=args.api_mode,
            )
        return forecasters[model_key]

    for ds, sp, mod, sal_src, cov_repr, cond, key, parent_key in planned:
        if key in done:
            log.info("Skipping completed subtask %s", key)
            continue

        # Also skip duplicate `no_content` if any other sal_source already logged `no_content` for (ds, sp, mod).
        if cond == "no_content" and any(
            r["dataset"] == ds and r["split"] == sp and r["model"] == mod and r["condition"] == "no_content"
            for r in existing_records_by_key.values()
        ):
            log.info("Skipping redundant no_content subtask %s (already computed for %s/%s/%s)", key, ds, sp, mod)
            continue

        t0 = time.perf_counter()
        if parent_key is not None:
            entries_t, _, gt_t, vid_ids_t, usr_ids_t, orig_idx_t = _get_windows(ds, "test")
            entries_4 = [e for e in entries_t if e.video_id in set(DAVID_V_TEST_4VID)]
            mask = np.isin(np.asarray(vid_ids_t), list(DAVID_V_TEST_4VID))

            if parent_key in parent_eval_cache:
                p_res = parent_eval_cache[parent_key]
                p_rec = existing_records_by_key[parent_key]
            else:
                parent_npz = run.cell_path(parent_key)
                if not parent_npz.is_file() or parent_key not in existing_records_by_key:
                    raise RuntimeError(f"Cannot derive {key}: missing parent {parent_key}")
                with np.load(parent_npz) as pd_npz:
                    if "pred_xyz_q50" not in pd_npz:
                        raise RuntimeError(f"Cannot derive {key} on resume: {parent_npz} lacks pred_xyz_q50")
                    p_res = {
                        "pred_xyz_64": normalize_xyz(np.asarray(pd_npz["pred_xyz_q50"], dtype=np.float64)),
                        "pred_spread_64": np.asarray(pd_npz["pred_spread_rad"], dtype=np.float64),
                        "pred_q_ch": np.asarray(pd_npz["pred_channel_quantiles"], dtype=np.float64)
                        if "pred_channel_quantiles" in pd_npz
                        else None,
                    }
                p_rec = existing_records_by_key[parent_key]

            sub_res = derive_subset_evaluation(
                mask=mask,
                pred_xyz_64=p_res["pred_xyz_64"],
                pred_spread_64=p_res["pred_spread_64"],
                pred_q_ch=p_res["pred_q_ch"],
                gt_xyz=gt_t,
                video_ids=vid_ids_t,
                user_ids=usr_ids_t,
                origin_indices=orig_idx_t,
                parent_summary=p_rec,
                n_parent_origins=int(gt_t.shape[0]),
                cfg=cfg,
                save_preds=args.save_preds,
            )
            elapsed = time.perf_counter() - t0
            run.save_arrays(key, **sub_res["arrays"])
            record = _build_record(
                key=key,
                ds=ds,
                sp=sp,
                model_key=mod,
                model_id=str(p_rec["model_id"]),
                coord=str(p_rec["coord"]),
                m_hist=int(p_rec["m_history"]),
                dtype_name=str(p_rec["dtype"]),
                batch_size=int(p_rec["batch_size"]),
                gpu_name=p_rec.get("gpu_name"),
                derived_from_key=parent_key,
                sal_source=sal_src,
                cov_repr=cov_repr,
                cov_dim=int(p_rec["cov_dim"]),
                condition=cond,
                shuffle_mode=p_rec.get("shuffle_mode"),
                cf_seed=int(args.cf_seed),
                entries=entries_4,
                n_origins=int(np.sum(mask)),
                elapsed_sec=elapsed,
                summary=sub_res["summary"],
            )
            _check_finite_record(record)
            run.append_metrics(record)
            existing_records_by_key[key] = record
            log.info("Derived %s from %s | ortho@5s=%.4f mean_all=%.4f", key, parent_key, record["ortho_rad_5s"], record["ortho_rad_mean_all"])
            continue

        entries, hist, gt, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp)

        if mod == "sal_only_peak1":
            feats, shared_user = _get_sal_features(ds, sp, sal_src)
            n_origins = int(hist.shape[0])
            t_inf0 = time.perf_counter()
            pred_xyz_64 = np.empty((n_origins, cfg.HORIZON_STEPS, 3), dtype=np.float64)
            for idx in range(n_origins):
                vid = str(vid_ids[idx])
                uid = str(usr_ids[idx])
                oi = int(orig_idx[idx])
                key_u = "*" if shared_user and (vid, "*") in feats else uid
                pred_xyz_64[idx] = feats[(vid, key_u)]["peak1_xyz"][oi + 1 : oi + 1 + cfg.HORIZON_STEPS]
            pred_xyz_64 = normalize_xyz(pred_xyz_64)
            infer_sec = float(time.perf_counter() - t_inf0)

            agg = aggregate_horizon_metrics(pred_xyz_64, gt, video_ids=vid_ids, user_ids=usr_ids, cfg=cfg)
            pred_spread_64 = np.zeros((n_origins, cfg.HORIZON_STEPS), dtype=np.float64)
            arrays = dict(agg["arrays"])
            if args.save_preds:
                pred_ch_q = np.repeat(serialize_history(pred_xyz_64, args.coord)[..., None], len(QUANTILE_LEVELS), axis=-1)
                arrays.update(
                    {
                        "pred_xyz_q50": pred_xyz_64.astype(np.float16),
                        "pred_spread_rad": pred_spread_64.astype(np.float16),
                        "pred_channel_quantiles": pred_ch_q.astype(np.float16),
                        "origin_video_ids": np.asarray(vid_ids, dtype=str),
                        "origin_user_ids": np.asarray(usr_ids, dtype=str),
                        "origin_indices": np.asarray(orig_idx, dtype=np.int64),
                    }
                )
            else:
                pred_ch_q = None

            summary = dict(agg["summary"])
            summary.update(
                {
                    "pred_spread_rad_1s": 0.0,
                    "pred_spread_rad_3s": 0.0,
                    "pred_spread_rad_5s": 0.0,
                    "infer_sec": round(infer_sec, 6),
                    "latency_ms_per_origin": round((infer_sec * 1000.0) / float(n_origins), 6),
                    "origins_per_sec": round(float(n_origins) / max(infer_sec, 1e-12), 4),
                    "online_bs1_ms_p50": None,
                    "online_bs1_ms_p95": None,
                    "n_norm_fallbacks": 0,
                }
            )
            elapsed = time.perf_counter() - t0
            run.save_arrays(key, **arrays)
            record = _build_record(
                key=key,
                ds=ds,
                sp=sp,
                model_key=mod,
                model_id="cpu_reference/sal_only_peak1",
                coord=args.coord,
                m_hist=args.m_history,
                dtype_name="float64",
                batch_size=n_origins,
                gpu_name=None,
                derived_from_key=None,
                sal_source=sal_src,
                cov_repr="peak1",
                cov_dim=0,
                condition="factual",
                shuffle_mode="none",
                cf_seed=int(args.cf_seed),
                entries=entries,
                n_origins=n_origins,
                elapsed_sec=elapsed,
                summary=summary,
            )
            _check_finite_record(record)
            run.append_metrics(record)
            existing_records_by_key[key] = record
            if ds == "david_mmsys18" and sp == "test":
                parent_eval_cache[key] = {
                    "pred_xyz_64": pred_xyz_64,
                    "pred_spread_64": pred_spread_64,
                    "pred_q_ch": pred_ch_q,
                }
            log.info("Finished %s (CPU ref) | ortho@5s=%.4f mean_all=%.4f", key, record["ortho_rad_5s"], record["ortho_rad_mean_all"])
            continue

        # Optional RQ1 reuse for `no_content`.
        if cond == "no_content" and args.rq1_run_dir is not None:
            rq1_key = f"{ds}__{sp}__{mod}__{args.coord}__m{args.m_history}"
            rq1_npz = args.rq1_run_dir / "cells" / f"{rq1_key}.npz"
            rq1_metrics_file = args.rq1_run_dir / "metrics.jsonl"
            if rq1_npz.is_file() and rq1_metrics_file.is_file():
                rq1_recs: dict[str, dict[str, Any]] = {}

                for line in rq1_metrics_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rr = json.loads(line)
                        rq1_recs[rr["key"]] = rr
                if rq1_key in rq1_recs:
                    with np.load(rq1_npz) as rq1_d:
                        if "pred_xyz_q50" in rq1_d and len(rq1_d["origin_indices"]) == len(orig_idx):
                            r_p = rq1_recs[rq1_key]
                            p_xyz = normalize_xyz(np.asarray(rq1_d["pred_xyz_q50"], dtype=np.float64))
                            p_spread = np.asarray(rq1_d["pred_spread_rad"], dtype=np.float64)
                            p_q = np.asarray(rq1_d["pred_channel_quantiles"], dtype=np.float64) if "pred_channel_quantiles" in rq1_d else None
                            mask_all = np.ones(len(orig_idx), dtype=bool)
                            sub_res = derive_subset_evaluation(
                                mask=mask_all,
                                pred_xyz_64=p_xyz,
                                pred_spread_64=p_spread,
                                pred_q_ch=p_q,
                                gt_xyz=gt,
                                video_ids=vid_ids,
                                user_ids=usr_ids,
                                origin_indices=orig_idx,
                                parent_summary=r_p,
                                n_parent_origins=len(orig_idx),
                                cfg=cfg,
                                save_preds=args.save_preds,
                            )
                            elapsed = time.perf_counter() - t0
                            run.save_arrays(key, **sub_res["arrays"])
                            record = _build_record(
                                key=key,
                                ds=ds,
                                sp=sp,
                                model_key=mod,
                                model_id=str(r_p["model_id"]),
                                coord=args.coord,
                                m_hist=args.m_history,
                                dtype_name=str(r_p["dtype"]),
                                batch_size=int(r_p["batch_size"]),
                                gpu_name=r_p.get("gpu_name"),
                                derived_from_key=rq1_key,
                                sal_source=sal_src,
                                cov_repr="none",
                                cov_dim=0,
                                condition="no_content",
                                shuffle_mode="none",
                                cf_seed=int(args.cf_seed),
                                entries=entries,
                                n_origins=len(orig_idx),
                                elapsed_sec=elapsed,
                                summary=sub_res["summary"],
                            )
                            _check_finite_record(record)
                            run.append_metrics(record)
                            existing_records_by_key[key] = record
                            if ds == "david_mmsys18" and sp == "test":
                                parent_eval_cache[key] = {
                                    "pred_xyz_64": p_xyz,
                                    "pred_spread_64": p_spread,
                                    "pred_q_ch": p_q,
                                }
                            log.info("Reused RQ1 %s for %s", rq1_key, key)
                            continue

        if cond == "no_content":
            past_cov = None
            fut_cov = None
            cov_dim = 0
            shuf_tag = "none"
        else:
            feats, shared_user = _get_sal_features(ds, sp, sal_src)
            other_map = build_cf_other_video_map([e.video_id for e in entries]) if cond == "cf_other_video" else None
            past_cov, fut_cov = build_condition_covariate_arrays(
                dataset=ds,
                video_ids=vid_ids,
                user_ids=usr_ids,
                origin_indices=orig_idx,
                m_history=args.m_history,
                horizon=cfg.HORIZON_STEPS,
                coord_mode=args.coord,
                cov_repr=cov_repr,
                condition=cond,
                features_by_pair=feats,
                other_video_map=other_map,
                shuffle_mode=args.shuffle_mode,
                cf_seed=args.cf_seed,
                shared_user_key=shared_user,
            )
            cov_dim = cov_dim_for(args.coord, cov_repr)
            shuf_tag = args.shuffle_mode if cond == "cf_time_shuffle" else "none"

        fc = _get_forecaster(mod)
        eval_res = evaluate_forecaster_on_windows(
            fc,
            hist_xyz=hist,
            gt_xyz=gt,
            video_ids=vid_ids,
            user_ids=usr_ids,
            origin_indices=orig_idx,
            coord_mode=args.coord,
            past_cov=past_cov,
            future_cov=fut_cov,
            quantile_levels=QUANTILE_LEVELS,
            cfg=cfg,
            latency_probe=args.latency_probe,
            save_preds=args.save_preds,
        )
        elapsed = time.perf_counter() - t0
        run.save_arrays(key, **eval_res["arrays"])
        spec = get_model_spec(mod)
        record = _build_record(
            key=key,
            ds=ds,
            sp=sp,
            model_key=mod,
            model_id=fc.model_id or spec.hf_id,
            coord=args.coord,
            m_hist=args.m_history,
            dtype_name=fc.dtype_name,
            batch_size=fc.batch_size,
            gpu_name=fc.gpu_name,
            derived_from_key=None,
            sal_source=sal_src,
            cov_repr=cov_repr,
            cov_dim=cov_dim,
            condition=cond,
            shuffle_mode=shuf_tag,
            cf_seed=int(args.cf_seed),
            entries=entries,
            n_origins=int(hist.shape[0]),
            elapsed_sec=elapsed,
            summary=eval_res["summary"],
        )
        _check_finite_record(record)
        run.append_metrics(record)
        existing_records_by_key[key] = record
        if ds == "david_mmsys18" and sp == "test":
            parent_eval_cache[key] = eval_res

        log.info(
            "Finished %s (%d traces, %d origins) in %s | ortho@1s=%.4f ortho@5s=%.4f mean_all=%.4f",
            key,
            record["n_traces"],
            record["n_origins"],
            fmt_seconds(elapsed),
            record["ortho_rad_1s"],
            record["ortho_rad_5s"],
            record["ortho_rad_mean_all"],
        )

    final_done = run.done_keys()
    # Count a deduplicated `no_content` key as satisfied if any matching (ds, sp, mod, no_content) exists.
    missing = []
    for ds, sp, mod, sal_src, cov_repr, cond, key, _ in planned:
        if key in final_done:
            continue
        if cond == "no_content" and any(
            r["dataset"] == ds and r["split"] == sp and r["model"] == mod and r["condition"] == "no_content"
            for r in existing_records_by_key.values()
        ):
            continue
        missing.append(key)
    if missing:
        raise RuntimeError(f"Missing subtasks after run: {missing}")

    run.mark_done({"n_subtasks": len(planned)})
    all_records = run.read_metrics()
    print(_format_summary_table(all_records))
    cov_tbl = _format_cov_repr_val_summary(all_records)
    if cov_tbl:
        print("\nVal cov_repr comparison (factual):")
        print(cov_tbl)
    cf_tbl = _format_cf_delta_table(run, all_records)
    if cf_tbl:
        print("\nCounterfactual trace-clustered deltas (95% bootstrap CI, B=2000, seed=42):")
        print(cf_tbl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
