#!/usr/bin/env python3
"""Stage S1 RQ1: Zero-shot time-series foundation models on head-motion history only (no text)."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from vpf.coords import COORD_MODES, QUANTILE_LEVELS, validate_coord_mode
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
from vpf.models import (
    MODEL_REGISTRY,
    ZeroShotForecaster,
    build_forecaster,
    derive_subset_evaluation,
    evaluate_forecaster_on_windows,
    get_model_spec,
)
from vpf.protocol import DEFAULT_PROTOCOL, normalize_xyz

log = logging.getLogger("vpf.exp1_zeroshot")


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


def _parse_int_tokens(values: list[str] | None, default: tuple[int, ...]) -> tuple[int, ...]:
    if not values:
        return default
    out: list[int] = []
    for item in values:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                val = int(tok)
                if val not in out:
                    out.append(val)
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
        "ortho_0.2s",
        "ortho_1s",
        "ortho_3s",
        "ortho_5s",
        "mean_all",
        "fov_iou_5s",
        "tile_hit_5s",
        "spread_5s",
        "ms/orig",
    ]
    rows: list[list[str]] = []
    for r in records:
        rows.append(
            [
                str(r["key"]),
                str(r["n_traces"]),
                str(r["n_origins"]),
                f"{r['ortho_rad_h02s']:.4f}",
                f"{r['ortho_rad_1s']:.4f}",
                f"{r['ortho_rad_3s']:.4f}",
                f"{r['ortho_rad_5s']:.4f}",
                f"{r['ortho_rad_mean_all']:.4f}",
                f"{r['fov_iou_5s']:.4f}",
                f"{r['tile_hit_5s']:.4f}",
                f"{r['pred_spread_rad_5s']:.4f}",
                f"{r['latency_ms_per_origin']:.3f}",
            ]
        )
    return _format_table(headers, rows)


def _format_s0_comparison(records: list[dict[str, Any]], res_root: Path, s0_run_name: str) -> str | None:
    s0_file = res_root / "exp0_baselines" / s0_run_name / "metrics.jsonl"
    if not s0_file.is_file():
        return None
    s0_run = RunDir("exp0_baselines", s0_run_name, root=res_root)
    s0_by_ds_sp_b = {(r["dataset"], r["split"], r["baseline"]): r for r in s0_run.read_metrics()}
    headers = ["key", "mean_all", "d_static_all", "d_ls5_all", "ortho_5s", "d_static_5s", "d_ls5_5s"]
    rows: list[list[str]] = []
    for r in records:
        st = s0_by_ds_sp_b.get((r["dataset"], r["split"], "static"))
        ls = s0_by_ds_sp_b.get((r["dataset"], r["split"], "linear_ls5"))
        if st is None and ls is None:
            continue
        d_st_all = f"{r['ortho_rad_mean_all'] - st['ortho_rad_mean_all']:+.4f}" if st else "-"
        d_ls_all = f"{r['ortho_rad_mean_all'] - ls['ortho_rad_mean_all']:+.4f}" if ls else "-"
        d_st_5 = f"{r['ortho_rad_5s'] - st['ortho_rad_5s']:+.4f}" if st else "-"
        d_ls_5 = f"{r['ortho_rad_5s'] - ls['ortho_rad_5s']:+.4f}" if ls else "-"
        rows.append(
            [
                str(r["key"]),
                f"{r['ortho_rad_mean_all']:.4f}",
                d_st_all,
                d_ls_all,
                f"{r['ortho_rad_5s']:.4f}",
                d_st_5,
                d_ls_5,
            ]
        )
    return _format_table(headers, rows) if rows else None


def _format_val_selection_table(records: list[dict[str, Any]]) -> str | None:
    val_rows = [r for r in records if r["split"] == "val"]
    if not val_rows:
        return None
    grouped: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    for r in val_rows:
        grouped.setdefault((r["model"], r["coord"], int(r["m_history"])), {})[r["dataset"]] = r

    models = sorted({k[0] for k in grouped})
    lines: list[str] = []
    for model in models:
        cands = [(coord, m, ds_map) for (mod, coord, m), ds_map in grouped.items() if mod == model]
        ranked: list[tuple[float, float, float, int, int, str, int, dict[str, dict[str, Any]]]] = []
        for coord, m, ds_map in cands:
            if "david_mmsys18" in ds_map and "fan_nossdav17" in ds_map:
                j_all = 0.5 * (
                    ds_map["david_mmsys18"]["ortho_rad_mean_all"] + ds_map["fan_nossdav17"]["ortho_rad_mean_all"]
                )
                j_5s = 0.5 * (ds_map["david_mmsys18"]["ortho_rad_5s"] + ds_map["fan_nossdav17"]["ortho_rad_5s"])
                j_1s = 0.5 * (ds_map["david_mmsys18"]["ortho_rad_1s"] + ds_map["fan_nossdav17"]["ortho_rad_1s"])
            else:
                vals = list(ds_map.values())
                j_all = float(np.mean([v["ortho_rad_mean_all"] for v in vals]))
                j_5s = float(np.mean([v["ortho_rad_5s"] for v in vals]))
                j_1s = float(np.mean([v["ortho_rad_1s"] for v in vals]))
            coord_pref = 0 if coord == "xyz_renorm" else 1
            ranked.append((j_all, j_5s, j_1s, coord_pref, m, coord, m, ds_map))
        ranked.sort()
        best = ranked[0]
        rows: list[list[str]] = []
        for idx, (j_all, j_5s, j_1s, _, _, coord, m, ds_map) in enumerate(ranked):
            d_val = f"{ds_map['david_mmsys18']['ortho_rad_mean_all']:.4f}" if "david_mmsys18" in ds_map else "-"
            f_val = f"{ds_map['fan_nossdav17']['ortho_rad_mean_all']:.4f}" if "fan_nossdav17" in ds_map else "-"
            tag = "WINNER" if idx == 0 else ("TIE_BAND" if abs(j_all - best[0]) < 0.005 else "")
            rows.append([model, coord, str(m), d_val, f_val, f"{j_all:.4f}", f"{j_5s:.4f}", f"{j_1s:.4f}", tag])
        lines.append(
            _format_table(
                ["model", "coord", "M", "david_all", "fan_all", "macro_all", "macro_5s", "macro_1s", "status"],
                rows,
            )
        )
    return "\n\n".join(lines) if lines else None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage S1 RQ1 zero-shot viewport forecasting.")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets (default: david_mmsys18,fan_nossdav17).")
    parser.add_argument("--splits", nargs="+", default=None, help="Splits (default: val on --quick, else val,test).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model keys (default: chronos2,chronos3_base).",
    )
    parser.add_argument(
        "--coords",
        "--coord",
        nargs="+",
        dest="coords",
        default=None,
        help="Coordinate modes (default: xyz_renorm on --quick, else xyz_renorm,yaw_pitch_unwrap).",
    )
    parser.add_argument(
        "--m-grid",
        "--m-history",
        nargs="+",
        dest="m_grid",
        default=None,
        help="History lengths M in steps (default: 5 on --quick, else 5,15,30).",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Series batch size (default: 256).")
    parser.add_argument("--dtype", type=str, default="auto", help="Model dtype: auto, bfloat16, float16, float32.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu.")
    parser.add_argument("--api-mode", choices=["quantiles", "df"], default="quantiles", help="Chronos API path.")
    parser.add_argument("--save-preds", dest="save_preds", action="store_true", default=True, help="Save S2-ready quantile predictions in cells/*.npz (default: on).")
    parser.add_argument("--no-save-preds", dest="save_preds", action="store_false", help="Omit per-origin prediction tensors from cells/*.npz.")
    parser.add_argument("--latency-probe", action="store_true", help="Measure online batch_size=1 streaming latency.")
    parser.add_argument("--quick", action="store_true", help="Cap each split to 2 videos x 5 users on val.")
    parser.add_argument("--resume", action="store_true", help="Resume an existing run directory.")
    parser.add_argument("--run-name", type=str, default=None, help="Run name under results/exp1_zeroshot/.")
    parser.add_argument("--summary-only", action="store_true", help="Print summary tables from metrics.jsonl and exit.")
    parser.add_argument("--compare-s0", action="store_true", help="Compare against Stage S0 baselines.")
    parser.add_argument("--s0-run-name", type=str, default="main", help="Stage S0 run name for --compare-s0.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override VPF_DATA_DIR.")
    parser.add_argument("--results-dir", type=Path, default=None, help="Override RESULTS_DIR.")
    return parser.parse_args(argv)


def _subtask_key(ds: str, sp: str, model: str, coord: str, m_hist: int) -> str:
    return f"{ds}__{sp}__{model}__{coord}__m{m_hist}"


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
        "n_videos": len({e.video_id for e in entries}),
        "n_users": len({e.user_id for e in entries}),
        "n_traces": len(entries),
        "n_origins": int(n_origins),
        "elapsed_sec": round(elapsed_sec, 4),
        **summary,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = DEFAULT_PROTOCOL

    datasets = _parse_tokens(args.datasets, PRIMARY_DATASETS)
    for ds in datasets:
        if ds not in DATASETS:
            raise ValueError(f"Unknown dataset {ds!r}; choose from {sorted(DATASETS)}")

    models = _parse_tokens(args.models, ("chronos2", "chronos3_base"))
    for mod in models:
        if mod not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model {mod!r}; choose from {sorted(MODEL_REGISTRY)}")

    coords = _parse_tokens(args.coords, ("xyz_renorm",) if args.quick else COORD_MODES)
    for coord in coords:
        validate_coord_mode(coord)

    m_grid = _parse_int_tokens(args.m_grid, (cfg.M_HISTORY_DEFAULT,) if args.quick else cfg.M_HISTORY_GRID_S1)
    for m_hist in m_grid:
        if m_hist < 1 or m_hist > cfg.INIT_WINDOW:
            raise ValueError(f"m_history={m_hist} must be in [1, {cfg.INIT_WINDOW}]")

    explicit_splits = _parse_tokens(args.splits, ()) if args.splits else None
    run_name = args.run_name or ("quick" if args.quick else "main")
    res_root = (args.results_dir or results_root()).expanduser()
    run = RunDir("exp1_zeroshot", run_name, root=res_root)

    if args.summary_only:
        records = run.read_metrics()
        if not records:
            raise FileNotFoundError(f"No metrics found in {run.metrics_file}")
        for r in records:
            _check_finite_record(r)
        print(_format_summary_table(records))
        if args.compare_s0:
            comp = _format_s0_comparison(records, res_root, args.s0_run_name)
            if comp:
                print("\nComparison vs S0:")
                print(comp)
        val_tbl = _format_val_selection_table(records)
        if val_tbl:
            print("\nVal selection ranking (macro ortho_rad_mean_all):")
            print(val_tbl)
        return 0

    vpf_data_dir = (args.data_dir or data_root()).expanduser()
    setup_logging(run.path / "log.txt")

    # Build subtask plan; derive david_mmsys18/test_4vid from test when test is evaluated.
    planned: list[tuple[str, str, str, str, int, str, str | None]] = []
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
                continue  # derived deterministically right after test
            ds_splits.append(sp)
            if ds == "david_mmsys18" and sp == "test" and not args.quick:
                if (dataset_dir(ds, root=vpf_data_dir) / "splits" / "test_4vid.csv").is_file():
                    ds_splits.append("test_4vid")

        for mod in models:
            for coord in coords:
                for m_hist in m_grid:
                    for sp in ds_splits:
                        parent_key = (
                            _subtask_key(ds, "test", mod, coord, m_hist)
                            if (ds == "david_mmsys18" and sp == "test_4vid" and has_test)
                            else None
                        )
                        planned.append((ds, sp, mod, coord, m_hist, _subtask_key(ds, sp, mod, coord, m_hist), parent_key))

    config_payload = {
        "protocol": dataclasses.asdict(cfg),
        "quantile_levels": list(QUANTILE_LEVELS),
        "quick": bool(args.quick),
        "quick_max_videos": 2 if args.quick else None,
        "quick_max_users": 5 if args.quick else None,
        "datasets": list(datasets),
        "splits": list(explicit_splits) if explicit_splits is not None else ("val" if args.quick else ["val", "test"]),
        "models": list(models),
        "coords": list(coords),
        "m_grid": list(m_grid),
        "batch_size": int(args.batch_size),
        "dtype": args.dtype,
        "device": args.device,
        "api_mode": args.api_mode,
        "save_preds": bool(args.save_preds),
        "latency_probe": bool(args.latency_probe),
    }
    run.write_config(
        config_payload,
        resume=args.resume,
        ignore_keys=(
            "datasets",
            "splits",
            "models",
            "coords",
            "m_grid",
            "batch_size",
            "dtype",
            "device",
            "api_mode",
            "save_preds",
            "latency_probe",
        ),
    )

    done = run.done_keys() if args.resume else set()
    log.info("RunDir %s | planned=%d | already_done=%d | quick=%s", run.path, len(planned), len(done), args.quick)

    window_cache: dict[tuple[str, str, int], tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]] = {}
    forecasters: dict[str, ZeroShotForecaster] = {}
    parent_eval_cache: dict[str, dict[str, Any]] = {}
    existing_records_by_key: dict[str, dict[str, Any]] = {r["key"]: r for r in run.read_metrics()}

    def _get_windows(ds: str, sp: str, m_hist: int) -> tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]:
        ck = (ds, sp, m_hist)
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

    for ds, sp, mod, coord, m_hist, key, parent_key in planned:
        if key in done:
            log.info("Skipping completed subtask %s", key)
            continue

        t0 = time.perf_counter()
        if parent_key is not None:
            # Derive david_mmsys18/test_4vid deterministically from test without GPU re-inference.
            entries_t, _, gt_t, vid_ids_t, usr_ids_t, orig_idx_t = _get_windows(ds, "test", m_hist)
            entries_4 = [e for e in entries_t if e.video_id in set(DAVID_V_TEST_4VID)]
            mask = np.isin(np.asarray(vid_ids_t), list(DAVID_V_TEST_4VID))

            if parent_key in parent_eval_cache:
                p_res = parent_eval_cache[parent_key]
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
            else:
                parent_npz = run.cell_path(parent_key)
                if not parent_npz.is_file() or parent_key not in existing_records_by_key:
                    raise RuntimeError(f"Cannot derive {key}: missing parent {parent_key}")
                with np.load(parent_npz) as pd_npz:
                    if "pred_xyz_q50" not in pd_npz:
                        raise RuntimeError(f"Cannot derive {key} on resume: {parent_npz} lacks pred_xyz_q50")
                    p_xyz = normalize_xyz(np.asarray(pd_npz["pred_xyz_q50"], dtype=np.float64))
                    p_spread = np.asarray(pd_npz["pred_spread_rad"], dtype=np.float64)
                    p_q = np.asarray(pd_npz["pred_channel_quantiles"], dtype=np.float64) if "pred_channel_quantiles" in pd_npz else None
                p_rec = existing_records_by_key[parent_key]
                sub_res = derive_subset_evaluation(
                    mask=mask,
                    pred_xyz_64=p_xyz,
                    pred_spread_64=p_spread,
                    pred_q_ch=p_q,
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
                coord=coord,
                m_hist=m_hist,
                dtype_name=str(p_rec["dtype"]),
                batch_size=int(p_rec["batch_size"]),
                gpu_name=p_rec.get("gpu_name"),
                derived_from_key=parent_key,
                entries=entries_4,
                n_origins=int(np.sum(mask)),
                elapsed_sec=elapsed,
                summary=sub_res["summary"],
            )
            _check_finite_record(record)
            run.append_metrics(record)
            existing_records_by_key[key] = record
            log.info(
                "Derived %s from %s (%d origins) | ortho@1s=%.4f ortho@5s=%.4f mean_all=%.4f",
                key,
                parent_key,
                record["n_origins"],
                record["ortho_rad_1s"],
                record["ortho_rad_5s"],
                record["ortho_rad_mean_all"],
            )
            continue

        entries, hist, gt, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp, m_hist)
        fc = _get_forecaster(mod)
        eval_res = evaluate_forecaster_on_windows(
            fc,
            hist_xyz=hist,
            gt_xyz=gt,
            video_ids=vid_ids,
            user_ids=usr_ids,
            origin_indices=orig_idx,
            coord_mode=coord,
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
            coord=coord,
            m_hist=m_hist,
            dtype_name=fc.dtype_name,
            batch_size=fc.batch_size,
            gpu_name=fc.gpu_name,
            derived_from_key=None,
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
            "Finished %s (%d traces, %d origins) in %s | ortho@1s=%.4f ortho@5s=%.4f mean_all=%.4f ms/orig=%.3f",
            key,
            record["n_traces"],
            record["n_origins"],
            fmt_seconds(elapsed),
            record["ortho_rad_1s"],
            record["ortho_rad_5s"],
            record["ortho_rad_mean_all"],
            record["latency_ms_per_origin"],
        )

    final_done = run.done_keys()
    missing = [item[5] for item in planned if item[5] not in final_done]
    if missing:
        raise RuntimeError(f"Missing subtasks after run: {missing}")

    run.mark_done({"n_subtasks": len(planned)})
    all_records = run.read_metrics()
    print(_format_summary_table(all_records))
    if args.compare_s0:
        comp = _format_s0_comparison(all_records, res_root, args.s0_run_name)
        if comp:
            print("\nComparison vs S0:")
            print(comp)
    val_tbl = _format_val_selection_table(all_records)
    if val_tbl:
        print("\nVal selection ranking (macro ortho_rad_mean_all):")
        print(val_tbl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
