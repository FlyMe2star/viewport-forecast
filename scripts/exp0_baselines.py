#!/usr/bin/env python3
"""Stage S0 baseline evaluation (`static`, `linear_ls5`, `linear_1step`) with RunDir contract."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from vpf.baselines import BASELINES
from vpf.data import (
    DATASETS,
    PRIMARY_DATASETS,
    SplitEntry,
    data_root,
    dataset_dir,
    load_split,
    load_split_windows,
    select_quick_subset,
)
from vpf.io_utils import RunDir, fmt_seconds, results_root, setup_logging
from vpf.metrics import aggregate_horizon_metrics
from vpf.protocol import DEFAULT_PROTOCOL

log = logging.getLogger("vpf.exp0")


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
        if isinstance(v, (int, float)) and not math.isfinite(float(v)):
            raise ValueError(f"Non-finite metric {k}={v} in subtask {rec.get('key')}")


def _format_summary_table(records: list[dict[str, Any]]) -> str:
    headers = [
        "key",
        "n_traces",
        "n_origins",
        "ortho_0.2s",
        "ortho_1s",
        "ortho_2s",
        "ortho_3s",
        "ortho_5s",
        "mean_all",
        "fov_iou_1s",
        "fov_iou_5s",
        "tile_hit_1s",
        "tile_hit_5s",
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
                f"{r['ortho_rad_2s']:.4f}",
                f"{r['ortho_rad_3s']:.4f}",
                f"{r['ortho_rad_5s']:.4f}",
                f"{r['ortho_rad_mean_all']:.4f}",
                f"{r['fov_iou_1s']:.4f}",
                f"{r['fov_iou_5s']:.4f}",
                f"{r['tile_hit_1s']:.4f}",
                f"{r['tile_hit_5s']:.4f}",
            ]
        )
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)] if rows else [len(h) for h in headers]
    fmt_row = lambda cols: "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)) + " |"  # noqa: E731
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    return "\n".join([fmt_row(headers), sep, *(fmt_row(r) for r in rows)])


def _criterion_b_checks(records: list[dict[str, Any]]) -> list[str]:
    by_key = {r["key"]: r for r in records}
    notes: list[str] = []
    for ds_split in sorted({(r["dataset"], r["split"]) for r in records}):
        ds, sp = ds_split
        st = by_key.get(f"{ds}__{sp}__static")
        ls = by_key.get(f"{ds}__{sp}__linear_ls5")
        if st is not None:
            mono = st["ortho_rad_5s"] > st["ortho_rad_1s"] > st["ortho_rad_h02s"] > 0.0
            bounds = (
                0.0 <= st["fov_iou_5s"] <= st["fov_iou_1s"] <= 1.0
                and 0.0 <= st["tile_hit_5s"] <= st["tile_hit_1s"] <= 1.0
            )
            notes.append(
                f"{ds}/{sp} static: 5s={st['ortho_rad_5s']:.4f} rad, monotonic={mono}, overlap_bounds={bounds}"
            )
        if st is not None and ls is not None:
            short_ok = ls["ortho_rad_h02s"] < st["ortho_rad_h02s"]
            notes.append(
                f"{ds}/{sp} h=0.2s: linear_ls5={ls['ortho_rad_h02s']:.4f} < static={st['ortho_rad_h02s']:.4f} -> {short_ok}"
            )

    for sp in ("test", "test_4vid"):
        r = by_key.get(f"david_mmsys18__{sp}__static")
        if r is not None:
            ok = 1.10 <= r["ortho_rad_5s"] <= 1.70
            notes.append(f"Criterion B David {sp} static 5s={r['ortho_rad_5s']:.4f} in [1.10, 1.70] -> {ok}")
    for sp in ("test", "test_nossdav_csv"):
        r = by_key.get(f"fan_nossdav17__{sp}__static")
        if r is not None:
            ok = 0.35 <= r["ortho_rad_5s"] <= 1.15
            notes.append(f"Criterion B Fan {sp} static 5s={r['ortho_rad_5s']:.4f} in [0.35, 1.15] -> {ok}")
    return notes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage S0 simple viewport baselines.")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets (default: david_mmsys18,fan_nossdav17).")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Splits to evaluate (default: dataset defaults on full run, val on --quick).",
    )
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=None,
        help="Baselines to run (default: static,linear_ls5,linear_1step).",
    )
    parser.add_argument("--quick", action="store_true", help="Cap each split to 2 videos x 5 users on val.")
    parser.add_argument("--resume", action="store_true", help="Resume an existing run directory.")
    parser.add_argument("--run-name", type=str, default=None, help="Run name under results/exp0_baselines/ (default: main or quick).")
    parser.add_argument("--summary-only", action="store_true", help="Print summary table from existing metrics.jsonl and exit.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override VPF_DATA_DIR.")
    parser.add_argument("--results-dir", type=Path, default=None, help="Override RESULTS_DIR.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = DEFAULT_PROTOCOL
    datasets = _parse_tokens(args.datasets, PRIMARY_DATASETS)
    for ds in datasets:
        if ds not in DATASETS:
            raise ValueError(f"Unknown dataset {ds!r}; choose from {sorted(DATASETS)}")
    baselines = _parse_tokens(args.baselines, ("static", "linear_ls5", "linear_1step"))
    for b in baselines:
        if b not in BASELINES:
            raise ValueError(f"Unknown baseline {b!r}; choose from {sorted(BASELINES)}")

    explicit_splits = _parse_tokens(args.splits, ()) if args.splits else None
    run_name = args.run_name or ("quick" if args.quick else "main")
    res_root = (args.results_dir or results_root()).expanduser()
    run = RunDir("exp0_baselines", run_name, root=res_root)

    if args.summary_only:
        records = run.read_metrics()
        if not records:
            raise FileNotFoundError(f"No metrics found in {run.metrics_file}")
        for r in records:
            _check_finite_record(r)
        print(_format_summary_table(records))
        notes = _criterion_b_checks(records)
        if notes:
            print("\nSanity checks:")
            for line in notes:
                print(f"  - {line}")
        return 0

    vpf_data_dir = (args.data_dir or data_root()).expanduser()
    setup_logging(run.path / "log.txt")

    planned: list[tuple[str, str, str, str]] = []
    for ds in datasets:
        if explicit_splits is not None:
            ds_splits = explicit_splits
        elif args.quick:
            ds_splits = ("val",)
        else:
            ds_splits = tuple(
                sp
                for sp in DATASETS[ds].default_splits
                if (dataset_dir(ds, root=vpf_data_dir) / "splits" / f"{sp}.csv").exists()
            )
            if not ds_splits:
                raise FileNotFoundError(f"No split CSVs found under {dataset_dir(ds, root=vpf_data_dir) / 'splits'}")
        for sp in ds_splits:
            for b in baselines:
                planned.append((ds, sp, b, f"{ds}__{sp}__{b}"))

    config_payload = {
        "protocol": dataclasses.asdict(cfg),
        "quick": bool(args.quick),
        "quick_max_videos": 2 if args.quick else None,
        "quick_max_users": 5 if args.quick else None,
        "datasets": list(datasets),
        "splits": list(explicit_splits) if explicit_splits is not None else ("val" if args.quick else "default"),
        "baselines": list(baselines),
    }
    run.write_config(config_payload, resume=args.resume, ignore_keys=("datasets", "splits", "baselines"))

    done = run.done_keys() if args.resume else set()
    log.info("RunDir %s | planned=%d | already_done=%d | quick=%s", run.path, len(planned), len(done), args.quick)

    split_cache: dict[tuple[str, str], tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str]]] = {}

    for ds, sp, bname, key in planned:
        if key in done:
            log.info("Skipping completed subtask %s", key)
            continue

        t0 = time.perf_counter()
        if (ds, sp) not in split_cache:
            entries = load_split(ds, sp, root=vpf_data_dir)
            if args.quick:
                entries = select_quick_subset(entries, max_videos=2, max_users=5)
            hist, gt, vid_ids, usr_ids = load_split_windows(
                ds,
                entries,
                m_history=cfg.M_HISTORY_DEFAULT,
                horizon=cfg.HORIZON_STEPS,
                root=vpf_data_dir,
                cfg=cfg,
            )
            split_cache[(ds, sp)] = (entries, hist, gt, vid_ids, usr_ids)
        else:
            entries, hist, gt, vid_ids, usr_ids = split_cache[(ds, sp)]

        if hist.shape[0] == 0:
            raise RuntimeError(f"Split {ds}/{sp} yielded zero valid forecast origins")

        pred = BASELINES[bname](hist, horizon=cfg.HORIZON_STEPS, dt=cfg.SAMPLING_RATE_SEC)
        if pred.shape != gt.shape or not np.all(np.isfinite(pred)):
            raise ValueError(f"Invalid predictions for {key}: shape={pred.shape}")
        max_norm_err = float(np.max(np.abs(np.linalg.norm(pred, axis=-1) - 1.0)))
        if max_norm_err >= 1e-6:
            raise ValueError(f"Predictions not unit-normalized for {key}: max_norm_err={max_norm_err:.3e}")

        agg = aggregate_horizon_metrics(pred, gt, video_ids=vid_ids, user_ids=usr_ids, cfg=cfg)
        elapsed = time.perf_counter() - t0

        run.save_arrays(key, **agg["arrays"])
        record: dict[str, Any] = {
            "key": key,
            "dataset": ds,
            "split": sp,
            "baseline": bname,
            "n_videos": len({e.video_id for e in entries}),
            "n_users": len({e.user_id for e in entries}),
            "n_traces": len(entries),
            "n_origins": int(hist.shape[0]),
            "elapsed_sec": round(elapsed, 4),
            **agg["summary"],
        }
        _check_finite_record(record)
        run.append_metrics(record)
        log.info(
            "Finished %s (%d traces, %d origins) in %s | ortho@1s=%.4f ortho@5s=%.4f fov_iou@5s=%.4f",
            key,
            record["n_traces"],
            record["n_origins"],
            fmt_seconds(elapsed),
            record["ortho_rad_1s"],
            record["ortho_rad_5s"],
            record["fov_iou_5s"],
        )

    final_done = run.done_keys()
    missing = [key for _, _, _, key in planned if key not in final_done]
    if missing:
        raise RuntimeError(f"Missing subtasks after run: {missing}")

    run.mark_done({"n_subtasks": len(planned)})
    all_records = run.read_metrics()
    print(_format_summary_table(all_records))
    notes = _criterion_b_checks(all_records)
    if notes:
        print("\nSanity checks:")
        for line in notes:
            print(f"  - {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
