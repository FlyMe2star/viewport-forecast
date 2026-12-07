#!/usr/bin/env python3
"""Generate Stage S3 draft tables (Markdown, CSV, booktabs LaTeX) strictly from result files.

Reads only from `metrics.jsonl` (plus optional `config.json`, `frozen_spec.json`,
`calibration_table.json`, and `cells/*.npz`) under `--results-dir` (default: `$RESULTS_DIR`
or `./results`). Missing RunDirs are skipped cleanly with a printed notice.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from vpf.reporting import (
    BASELINE_ORDER,
    CONDITION_ORDER,
    COORD_ORDER,
    DATASET_ORDER,
    FUSION_METHOD_ORDER,
    MODEL_ORDER,
    SPLIT_ORDER,
    VARIANT_ORDER,
    RunBundle,
    compute_paired_delta,
    default_results_dir,
    finite_float,
    format_delta,
    label_condition,
    label_coord,
    label_dataset,
    label_method,
    label_split,
    label_variant,
    load_all_runs,
    order_rank,
    rank_s1_val_grid,
    write_table_bundle,
)


def _format_params_compact(params: Any) -> str:
    if not isinstance(params, Mapping) or not params:
        return "--"
    parts: list[str] = []
    for k, v in params.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            parts.append(f"{k}={float(v):.3g}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def build_s0_table(s0: RunBundle, outdir: Path) -> list[Path]:
    """Draft table for Stage S0 simple baselines."""
    records = sorted(
        s0.records,
        key=lambda r: (
            order_rank(str(r.get("dataset", "")), DATASET_ORDER),
            order_rank(str(r.get("split", "")), SPLIT_ORDER),
            order_rank(str(r.get("baseline", "")), BASELINE_ORDER),
        ),
    )
    rows: list[dict[str, Any]] = []
    for r in records:
        ds = str(r.get("dataset", ""))
        sp = str(r.get("split", ""))
        rows.append(
            {
                "group": f"{ds}__{sp}",
                "dataset": label_dataset(ds),
                "split": label_split(sp),
                "method": label_method(str(r.get("baseline", ""))),
                "n_traces": r.get("n_traces"),
                "n_origins": r.get("n_origins"),
                "ortho_rad_h02s": finite_float(r, "ortho_rad_h02s"),
                "ortho_rad_1s": finite_float(r, "ortho_rad_1s"),
                "ortho_rad_2s": finite_float(r, "ortho_rad_2s"),
                "ortho_rad_3s": finite_float(r, "ortho_rad_3s"),
                "ortho_rad_5s": finite_float(r, "ortho_rad_5s"),
                "ortho_rad_mean_all": finite_float(r, "ortho_rad_mean_all"),
                "fov_iou_1s": finite_float(r, "fov_iou_1s"),
                "fov_iou_5s": finite_float(r, "fov_iou_5s"),
                "tile_hit_1s": finite_float(r, "tile_hit_1s"),
                "tile_hit_5s": finite_float(r, "tile_hit_5s"),
            }
        )

    columns = [
        {"key": "dataset", "header": "Dataset", "align": "l"},
        {"key": "split", "header": "Split", "align": "l"},
        {"key": "method", "header": "Method", "align": "l"},
        {"key": "n_traces", "header": "Traces", "align": "r", "fmt": "d"},
        {"key": "n_origins", "header": "Origins", "align": "r", "fmt": "d"},
        {"key": "ortho_rad_h02s", "header": "0.2s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_1s", "header": "1s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_2s", "header": "2s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_3s", "header": "3s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_5s", "header": "5s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_mean_all", "header": "Mean", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "fov_iou_1s", "header": "FoV 1s", "align": "r", "fmt": ".4f", "mode": "max"},
        {"key": "fov_iou_5s", "header": "FoV 5s", "align": "r", "fmt": ".4f", "mode": "max"},
        {"key": "tile_hit_1s", "header": "Tile 1s", "align": "r", "fmt": ".4f", "mode": "max"},
        {"key": "tile_hit_5s", "header": "Tile 5s", "align": "r", "fmt": ".4f", "mode": "max"},
    ]
    return write_table_bundle(
        outdir,
        "table_s0_baselines",
        title="Stage S0 Simple Baselines",
        source_note=f"exp0_baselines/{s0.path.name}",
        columns=columns,
        rows=rows,
        group_key="group",
        notes=(
            "Orthodromic error in radians (lower is better); FoV IoU and Tile Hit in [0, 1] (higher is better).",
            "Bold marks the best value per (dataset, split) group.",
        ),
    )


def build_s1_val_grid_table(s1_val: RunBundle, outdir: Path) -> list[Path]:
    """Draft validation selection table for Stage S1 `val_grid`."""
    ranked = rank_s1_val_grid(s1_val.records)
    if not ranked:
        print("[notice] Skipping table_s1_val_grid: no validation entries found.")
        return []

    datasets = sorted(
        {ds for entry in ranked for ds in entry["by_dataset"]},
        key=lambda d: order_rank(d, DATASET_ORDER),
    )

    rows: list[dict[str, Any]] = []
    for entry in ranked:
        row: dict[str, Any] = {
            "model_key": entry["model"],
            "model": label_method(entry["model"]),
            "coord": label_coord(entry["coord"]),
            "m_history": entry["m_history"],
            "macro_1s": entry["macro_1s"],
            "macro_5s": entry["macro_5s"],
            "macro_mean_all": entry["macro_mean_all"],
            "status": entry["status"] or "--",
        }
        for ds in datasets:
            ds_rec = entry["by_dataset"].get(ds)
            row[f"{ds}__mean_all"] = finite_float(ds_rec, "ortho_rad_mean_all") if ds_rec else None
            row[f"{ds}__5s"] = finite_float(ds_rec, "ortho_rad_5s") if ds_rec else None
        rows.append(row)

    columns: list[dict[str, Any]] = [
        {"key": "model", "header": "Model", "align": "l"},
        {"key": "coord", "header": "Coord", "align": "l"},
        {"key": "m_history", "header": "M", "align": "r", "fmt": "d"},
    ]
    for ds in datasets:
        ds_lbl = label_dataset(ds)
        columns.append({"key": f"{ds}__mean_all", "header": f"{ds_lbl} Mean", "align": "r", "fmt": ".4f", "mode": "min"})
        columns.append({"key": f"{ds}__5s", "header": f"{ds_lbl} 5s", "align": "r", "fmt": ".4f", "mode": "min"})
    columns.extend(
        [
            {"key": "macro_1s", "header": "Macro 1s", "align": "r", "fmt": ".4f", "mode": "min"},
            {"key": "macro_5s", "header": "Macro 5s", "align": "r", "fmt": ".4f", "mode": "min"},
            {"key": "macro_mean_all", "header": "Macro Mean", "align": "r", "fmt": ".4f", "mode": "min"},
            {"key": "status", "header": "Status", "align": "l"},
        ]
    )
    return write_table_bundle(
        outdir,
        "table_s1_val_grid",
        title="Stage S1 Zero-Shot Validation Selection Grid",
        source_note=f"exp1_zeroshot/{s1_val.path.name}",
        columns=columns,
        rows=rows,
        group_key="model_key",
        notes=(
            "Orthodromic error in radians (lower is better).",
            "WINNER selects lowest two-dataset macro ortho_rad_mean_all per model; TIE_BAND denotes < 0.005 rad from WINNER.",
            "Bold marks the best value per model group.",
        ),
    )


def build_s1_test_frozen_table(s1_test: RunBundle, s0: RunBundle | None, outdir: Path) -> list[Path]:
    """Draft frozen-test comparison table for Stage S1 zero-shot models and optional S0 references."""
    s1_recs = sorted(
        s1_test.records,
        key=lambda r: (
            order_rank(str(r.get("dataset", "")), DATASET_ORDER),
            order_rank(str(r.get("split", "")), SPLIT_ORDER),
            order_rank(str(r.get("model", "")), MODEL_ORDER),
            order_rank(str(r.get("coord", "")), COORD_ORDER),
            int(r.get("m_history", 0)),
        ),
    )
    ds_sps = sorted(
        {(str(r.get("dataset", "")), str(r.get("split", ""))) for r in s1_recs if r.get("dataset") and r.get("split")},
        key=lambda x: (order_rank(x[0], DATASET_ORDER), order_rank(x[1], SPLIT_ORDER)),
    )

    rows: list[dict[str, Any]] = []
    for ds, sp in ds_sps:
        if s0 is not None:
            s0_matches = sorted(
                [r for r in s0.records if r.get("dataset") == ds and r.get("split") == sp],
                key=lambda r: order_rank(str(r.get("baseline", "")), BASELINE_ORDER),
            )
            for r in s0_matches:
                rows.append(
                    {
                        "group": f"{ds}__{sp}",
                        "is_candidate": True,
                        "dataset": label_dataset(ds),
                        "split": label_split(sp),
                        "method": label_method(str(r.get("baseline", ""))),
                        "coord": "--",
                        "m_history": 5,
                        "ortho_rad_h02s": finite_float(r, "ortho_rad_h02s"),
                        "ortho_rad_1s": finite_float(r, "ortho_rad_1s"),
                        "ortho_rad_3s": finite_float(r, "ortho_rad_3s"),
                        "ortho_rad_5s": finite_float(r, "ortho_rad_5s"),
                        "ortho_rad_mean_all": finite_float(r, "ortho_rad_mean_all"),
                        "fov_iou_5s": finite_float(r, "fov_iou_5s"),
                        "tile_hit_5s": finite_float(r, "tile_hit_5s"),
                        "pred_spread_rad_5s": None,
                        "latency_ms_per_origin": None,
                        "online_bs1_ms_p50": None,
                    }
                )
        for r in s1_recs:
            if r.get("dataset") != ds or r.get("split") != sp:
                continue
            rows.append(
                {
                    "group": f"{ds}__{sp}",
                    "is_candidate": True,
                    "dataset": label_dataset(ds),
                    "split": label_split(sp),
                    "method": label_method(str(r.get("model", ""))),
                    "coord": label_coord(str(r.get("coord", ""))),
                    "m_history": int(r["m_history"]) if r.get("m_history") is not None else None,
                    "ortho_rad_h02s": finite_float(r, "ortho_rad_h02s"),
                    "ortho_rad_1s": finite_float(r, "ortho_rad_1s"),
                    "ortho_rad_3s": finite_float(r, "ortho_rad_3s"),
                    "ortho_rad_5s": finite_float(r, "ortho_rad_5s"),
                    "ortho_rad_mean_all": finite_float(r, "ortho_rad_mean_all"),
                    "fov_iou_5s": finite_float(r, "fov_iou_5s"),
                    "tile_hit_5s": finite_float(r, "tile_hit_5s"),
                    "pred_spread_rad_5s": finite_float(r, "pred_spread_rad_5s"),
                    "latency_ms_per_origin": finite_float(r, "latency_ms_per_origin"),
                    "online_bs1_ms_p50": finite_float(r, "online_bs1_ms_p50"),
                }
            )

    columns = [
        {"key": "dataset", "header": "Dataset", "align": "l"},
        {"key": "split", "header": "Split", "align": "l"},
        {"key": "method", "header": "Method", "align": "l"},
        {"key": "coord", "header": "Coord", "align": "l"},
        {"key": "m_history", "header": "M", "align": "r", "fmt": "d"},
        {"key": "ortho_rad_h02s", "header": "0.2s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_1s", "header": "1s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_3s", "header": "3s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_5s", "header": "5s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_mean_all", "header": "Mean", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "fov_iou_5s", "header": "FoV 5s", "align": "r", "fmt": ".4f", "mode": "max"},
        {"key": "tile_hit_5s", "header": "Tile 5s", "align": "r", "fmt": ".4f", "mode": "max"},
        {"key": "pred_spread_rad_5s", "header": "Spread 5s", "align": "r", "fmt": ".4f"},
        {"key": "latency_ms_per_origin", "header": "ms/orig", "align": "r", "fmt": ".3f", "mode": "min"},
        {"key": "online_bs1_ms_p50", "header": "bs=1 p50", "align": "r", "fmt": ".2f", "mode": "min"},
    ]
    src = f"exp1_zeroshot/{s1_test.path.name}" + (f" + exp0_baselines/{s0.path.name}" if s0 is not None else "")
    return write_table_bundle(
        outdir,
        "table_s1_test_frozen",
        title="Stage S1 Frozen Test Evaluation",
        source_note=src,
        columns=columns,
        rows=rows,
        group_key="group",
        notes=(
            "Orthodromic error in radians (lower is better); FoV IoU and Tile Hit in [0, 1] (higher is better).",
            "Bold marks the best value per (dataset, split) group.",
        ),
    )


def build_s1_content_cf_table(cf_bundle: RunBundle, outdir: Path, stem: str, title: str) -> list[Path]:
    """Draft table for Stage S1 RQ2 content utilization and 4-way counterfactuals."""
    records = sorted(
        cf_bundle.records,
        key=lambda r: (
            order_rank(str(r.get("dataset", "")), DATASET_ORDER),
            order_rank(str(r.get("split", "")), SPLIT_ORDER),
            order_rank(str(r.get("model", "")), MODEL_ORDER),
            str(r.get("sal_source", "")),
            str(r.get("cov_repr", "")),
            order_rank(str(r.get("condition", "")), CONDITION_ORDER),
        ),
    )

    factual_lookup: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    factual_fallback: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in records:
        if r.get("condition") == "factual" and r.get("model") != "sal_only_peak1":
            ds = str(r.get("dataset", ""))
            sp = str(r.get("split", ""))
            mod = str(r.get("model", ""))
            sal = str(r.get("sal_source", ""))
            cov = str(r.get("cov_repr", ""))
            factual_lookup[(ds, sp, mod, sal, cov)] = r
            factual_fallback.setdefault((ds, sp, mod, sal), r)

    rows: list[dict[str, Any]] = []
    for r in records:
        ds = str(r.get("dataset", ""))
        sp = str(r.get("split", ""))
        mod = str(r.get("model", ""))
        sal = str(r.get("sal_source", ""))
        cov = str(r.get("cov_repr", ""))
        cond = str(r.get("condition", ""))

        delta_str = "--"
        if mod != "sal_only_peak1" and cond != "factual":
            fac = factual_lookup.get((ds, sp, mod, sal, cov)) or factual_fallback.get((ds, sp, mod, sal))
            if fac is not None:
                d = compute_paired_delta(cf_bundle, fac, cf_bundle, r, metric_field="ortho_rad_5s", horizon_idx=24)
                delta_str = format_delta(d)

        rows.append(
            {
                "group": f"{ds}__{sp}",
                "is_candidate": True,
                "dataset": label_dataset(ds),
                "split": label_split(sp),
                "model": label_method(mod),
                "sal_source": sal or "--",
                "cov_repr": cov or "--",
                "condition": label_condition(cond),
                "ortho_rad_1s": finite_float(r, "ortho_rad_1s"),
                "ortho_rad_3s": finite_float(r, "ortho_rad_3s"),
                "ortho_rad_5s": finite_float(r, "ortho_rad_5s"),
                "ortho_rad_mean_all": finite_float(r, "ortho_rad_mean_all"),
                "fov_iou_5s": finite_float(r, "fov_iou_5s"),
                "tile_hit_5s": finite_float(r, "tile_hit_5s"),
                "delta_factual_5s": delta_str,
            }
        )

    columns = [
        {"key": "dataset", "header": "Dataset", "align": "l"},
        {"key": "split", "header": "Split", "align": "l"},
        {"key": "model", "header": "Model", "align": "l"},
        {"key": "sal_source", "header": "Sal", "align": "l"},
        {"key": "cov_repr", "header": "Cov", "align": "l"},
        {"key": "condition", "header": "Condition", "align": "l"},
        {"key": "ortho_rad_1s", "header": "1s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_3s", "header": "3s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_5s", "header": "5s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_mean_all", "header": "Mean", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "fov_iou_5s", "header": "FoV 5s", "align": "r", "fmt": ".4f", "mode": "max"},
        {"key": "tile_hit_5s", "header": "Tile 5s", "align": "r", "fmt": ".4f", "mode": "max"},
        {"key": "delta_factual_5s", "header": "Factual - Cond @5s", "align": "r"},
    ]
    return write_table_bundle(
        outdir,
        stem,
        title=title,
        source_note=f"exp1_content_cf/{cf_bundle.path.name}",
        columns=columns,
        rows=rows,
        group_key="group",
        candidate_fn=lambda row: bool(row.get("is_candidate", True)),
        notes=(
            "Orthodromic error in radians (lower is better); FoV IoU and Tile Hit in [0, 1] (higher is better).",
            "Factual - Cond @5s reports (factual - row) in rad; negative values indicate lower error under factual covariates (with 95% trace-clustered bootstrap CI when cells/*.npz exist).",
            "Bold marks the best value across all listed rows (including Saliency-Only) per (dataset, split) group.",
        ),
    )


def build_s2_val_calibration_table(
    s2_val: RunBundle,
    outdir: Path,
    s1_cf_val: RunBundle | None = None,
) -> list[Path]:
    """Draft validation calibration & Val-Gate summary table for Stage S2."""
    records = sorted(
        s2_val.records,
        key=lambda r: (
            order_rank(str(r.get("dataset", "")), DATASET_ORDER),
            str(r.get("sal_source", "")),
            order_rank(str(r.get("base_model", "")), MODEL_ORDER),
            order_rank(str(r.get("fusion_method", "")), FUSION_METHOD_ORDER),
            order_rank(str(r.get("variant", "")), VARIANT_ORDER),
        ),
    )

    datasets = sorted(
        {str(r.get("dataset", "")) for r in records if r.get("dataset")},
        key=lambda d: order_rank(d, DATASET_ORDER),
    )
    rows: list[dict[str, Any]] = []
    added_sal_only = False
    for ds in datasets:
        ds_recs = [r for r in records if str(r.get("dataset", "")) == ds]
        sal_sources = sorted({str(r.get("sal_source", "gt_sal")) for r in ds_recs if r.get("sal_source")}) or ["gt_sal"]
        for r in ds_recs:
            mod = str(r.get("base_model", ""))
            var = str(r.get("variant", ""))
            rows.append(
                {
                    "group": ds,
                    "is_candidate": var in ("pooled", "per_dataset", "static_plus_sal_pooled", "static_plus_sal_per_dataset"),
                    "dataset": label_dataset(ds),
                    "sal_source": str(r.get("sal_source", "--")),
                    "base_model": label_method(mod),
                    "fusion_method": label_method(str(r.get("fusion_method", ""))),
                    "variant": label_variant(var),
                    "params": _format_params_compact(r.get("params")),
                    "ortho_rad_1s": finite_float(r, "ortho_rad_1s"),
                    "ortho_rad_3s": finite_float(r, "ortho_rad_3s"),
                    "ortho_rad_5s": finite_float(r, "ortho_rad_5s"),
                    "ortho_rad_mean_all": finite_float(r, "ortho_rad_mean_all"),
                    "fov_iou_5s": finite_float(r, "fov_iou_5s"),
                }
            )
        if s1_cf_val is not None:
            for sal_src in sal_sources:
                sal_matches = [
                    r
                    for r in s1_cf_val.records
                    if r.get("dataset") == ds
                    and r.get("split") == "val"
                    and r.get("model") == "sal_only_peak1"
                    and r.get("condition") == "factual"
                    and r.get("sal_source", "gt_sal") == sal_src
                ]
                if not sal_matches:
                    continue
                sr = sal_matches[0]
                added_sal_only = True
                rows.append(
                    {
                        "group": ds,
                        "is_candidate": True,
                        "dataset": label_dataset(ds),
                        "sal_source": sal_src,
                        "base_model": "--",
                        "fusion_method": "--",
                        "variant": label_method("sal_only_peak1"),
                        "params": "--",
                        "ortho_rad_1s": finite_float(sr, "ortho_rad_1s"),
                        "ortho_rad_3s": finite_float(sr, "ortho_rad_3s"),
                        "ortho_rad_5s": finite_float(sr, "ortho_rad_5s"),
                        "ortho_rad_mean_all": finite_float(sr, "ortho_rad_mean_all"),
                        "fov_iou_5s": finite_float(sr, "fov_iou_5s"),
                    }
                )

    notes = [
        "Orthodromic error in radians (lower is better); FoV IoU in [0, 1] (higher is better).",
        "Bold marks the best value across calibrated sweep rows and baselines (Static + Sal, Saliency-Only) per dataset.",
    ]
    if s2_val.frozen_spec:
        fs = s2_val.frozen_spec
        notes.append(
            f"frozen_spec.json: val_gate_verdict={fs.get('val_gate_verdict')}, "
            f"method*={fs.get('fusion_method')}, cal_scope*={fs.get('cal_scope')}."
        )

    columns = [
        {"key": "dataset", "header": "Dataset", "align": "l"},
        {"key": "sal_source", "header": "Sal", "align": "l"},
        {"key": "base_model", "header": "Base Model", "align": "l"},
        {"key": "fusion_method", "header": "Fusion", "align": "l"},
        {"key": "variant", "header": "Variant", "align": "l"},
        {"key": "params", "header": "Params", "align": "l"},
        {"key": "ortho_rad_1s", "header": "1s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_3s", "header": "3s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_5s", "header": "5s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_mean_all", "header": "Mean", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "fov_iou_5s", "header": "FoV 5s", "align": "r", "fmt": ".4f", "mode": "max"},
    ]
    src = f"exp2_fusion/{s2_val.path.name}" + (
        f" + exp1_content_cf/{s1_cf_val.path.name}" if added_sal_only and s1_cf_val is not None else ""
    )
    return write_table_bundle(
        outdir,
        "table_s2_val_calibration",
        title="Stage S2 Validation Calibration & Selection",
        source_note=src,
        columns=columns,
        rows=rows,
        group_key="group",
        candidate_fn=lambda row: bool(row.get("is_candidate", True)),
        notes=notes,
    )


def build_s2_fusion_table(
    s2_test: RunBundle,
    s1_test: RunBundle | None,
    s0: RunBundle | None,
    outdir: Path,
    s1_cf_test: RunBundle | None = None,
) -> list[Path]:
    """Main test comparison table: S0 static, S1 zero-shot, S2 fusion, Saliency-Only, and Static + Sal."""
    target_recs = [
        r
        for r in s2_test.records
        if r.get("variant") in ("main", "pooled", "per_dataset", "static_plus_sal")
    ]
    if not target_recs:
        print("[notice] Skipping table_s2_fusion: no main/control S2 rows found.")
        return []

    ds_sps = sorted(
        {(str(r.get("dataset", "")), str(r.get("split", ""))) for r in target_recs if r.get("dataset") and r.get("split")},
        key=lambda x: (order_rank(x[0], DATASET_ORDER), order_rank(x[1], SPLIT_ORDER)),
    )
    s1_by_key = s1_test.by_key() if s1_test is not None else {}
    multi_sal = len({str(r.get("sal_source", "")) for r in target_recs if r.get("sal_source")}) > 1

    rows: list[dict[str, Any]] = []
    added_sal_only = False
    for ds, sp in ds_sps:
        s0_static_rec = None
        if s0 is not None:
            st_matches = [r for r in s0.records if r.get("dataset") == ds and r.get("split") == sp and r.get("baseline") == "static"]
            if st_matches:
                s0_static_rec = st_matches[0]
                rows.append(
                    {
                        "group": f"{ds}__{sp}",
                        "is_candidate": True,
                        "dataset": label_dataset(ds),
                        "split": label_split(sp),
                        "base_model": "--",
                        "method": "S0 Static",
                        "ortho_rad_1s": finite_float(s0_static_rec, "ortho_rad_1s"),
                        "ortho_rad_3s": finite_float(s0_static_rec, "ortho_rad_3s"),
                        "ortho_rad_5s": finite_float(s0_static_rec, "ortho_rad_5s"),
                        "ortho_rad_mean_all": finite_float(s0_static_rec, "ortho_rad_mean_all"),
                        "fov_iou_5s": finite_float(s0_static_rec, "fov_iou_5s"),
                        "tile_hit_5s": finite_float(s0_static_rec, "tile_hit_5s"),
                        "delta_vs_s1_5s": "--",
                        "delta_vs_s0_5s": "--",
                    }
                )

        # Include matching S1 zero-shot rows referenced by S2 records when S1 test_frozen is present.
        seen_s1_keys: set[str] = set()
        sub_s2 = sorted(
            [r for r in target_recs if r.get("dataset") == ds and r.get("split") == sp],
            key=lambda r: (
                order_rank(str(r.get("base_model", "")), MODEL_ORDER),
                str(r.get("sal_source", "")),
                order_rank(str(r.get("variant", "")), VARIANT_ORDER),
            ),
        )
        for r in sub_s2:
            pk = r.get("s1_parent_key")
            if s1_test is not None and isinstance(pk, str) and pk in s1_by_key and pk not in seen_s1_keys:
                seen_s1_keys.add(pk)
                r1 = s1_by_key[pk]
                d_s0 = (
                    format_delta(compute_paired_delta(s1_test, r1, s0, s0_static_rec, metric_field="ortho_rad_5s", horizon_idx=24))
                    if s0 is not None and s0_static_rec is not None
                    else "--"
                )
                rows.append(
                    {
                        "group": f"{ds}__{sp}",
                        "is_candidate": True,
                        "dataset": label_dataset(ds),
                        "split": label_split(sp),
                        "base_model": label_method(str(r1.get("model", ""))),
                        "method": "S1 Zero-Shot",
                        "ortho_rad_1s": finite_float(r1, "ortho_rad_1s"),
                        "ortho_rad_3s": finite_float(r1, "ortho_rad_3s"),
                        "ortho_rad_5s": finite_float(r1, "ortho_rad_5s"),
                        "ortho_rad_mean_all": finite_float(r1, "ortho_rad_mean_all"),
                        "fov_iou_5s": finite_float(r1, "fov_iou_5s"),
                        "tile_hit_5s": finite_float(r1, "tile_hit_5s"),
                        "delta_vs_s1_5s": "--",
                        "delta_vs_s0_5s": d_s0,
                    }
                )

        # Emit S2 fusion rows first, then non-TSFM content controls (Saliency-Only, Static + Sal).
        fusion_recs = [r for r in sub_s2 if r.get("variant") != "static_plus_sal"]
        static_sal_recs = [r for r in sub_s2 if r.get("variant") == "static_plus_sal"]

        for r in fusion_recs:
            pk = r.get("s1_parent_key")
            r1 = s1_by_key.get(pk) if (s1_test is not None and isinstance(pk, str)) else None
            d_s1 = (
                format_delta(compute_paired_delta(s2_test, r, s1_test, r1, metric_field="ortho_rad_5s", horizon_idx=24))
                if s1_test is not None and r1 is not None
                else "--"
            )
            d_s0 = (
                format_delta(compute_paired_delta(s2_test, r, s0, s0_static_rec, metric_field="ortho_rad_5s", horizon_idx=24))
                if s0 is not None and s0_static_rec is not None
                else "--"
            )
            meth_str = f"{label_method(str(r.get('fusion_method', '')))} ({r.get('sal_source', '')})"
            rows.append(
                {
                    "group": f"{ds}__{sp}",
                    "is_candidate": True,
                    "dataset": label_dataset(ds),
                    "split": label_split(sp),
                    "base_model": label_method(str(r.get("base_model", ""))),
                    "method": meth_str,
                    "ortho_rad_1s": finite_float(r, "ortho_rad_1s"),
                    "ortho_rad_3s": finite_float(r, "ortho_rad_3s"),
                    "ortho_rad_5s": finite_float(r, "ortho_rad_5s"),
                    "ortho_rad_mean_all": finite_float(r, "ortho_rad_mean_all"),
                    "fov_iou_5s": finite_float(r, "fov_iou_5s"),
                    "tile_hit_5s": finite_float(r, "tile_hit_5s"),
                    "delta_vs_s1_5s": d_s1,
                    "delta_vs_s0_5s": d_s0,
                }
            )

        if s1_cf_test is not None:
            sal_sources = sorted({str(r.get("sal_source", "gt_sal")) for r in sub_s2 if r.get("sal_source")}) or ["gt_sal"]
            for sal_src in sal_sources:
                sal_matches = [
                    r
                    for r in s1_cf_test.records
                    if r.get("dataset") == ds
                    and r.get("split") == sp
                    and r.get("model") == "sal_only_peak1"
                    and r.get("condition") == "factual"
                    and r.get("sal_source", "gt_sal") == sal_src
                ]
                if not sal_matches:
                    continue
                sr = sal_matches[0]
                added_sal_only = True
                d_s0 = (
                    format_delta(compute_paired_delta(s1_cf_test, sr, s0, s0_static_rec, metric_field="ortho_rad_5s", horizon_idx=24))
                    if s0 is not None and s0_static_rec is not None
                    else "--"
                )
                sal_lbl = f"{label_method('sal_only_peak1')} ({sal_src})" if multi_sal else label_method("sal_only_peak1")
                rows.append(
                    {
                        "group": f"{ds}__{sp}",
                        "is_candidate": True,
                        "dataset": label_dataset(ds),
                        "split": label_split(sp),
                        "base_model": "--",
                        "method": sal_lbl,
                        "ortho_rad_1s": finite_float(sr, "ortho_rad_1s"),
                        "ortho_rad_3s": finite_float(sr, "ortho_rad_3s"),
                        "ortho_rad_5s": finite_float(sr, "ortho_rad_5s"),
                        "ortho_rad_mean_all": finite_float(sr, "ortho_rad_mean_all"),
                        "fov_iou_5s": finite_float(sr, "fov_iou_5s"),
                        "tile_hit_5s": finite_float(sr, "tile_hit_5s"),
                        "delta_vs_s1_5s": "--",
                        "delta_vs_s0_5s": d_s0,
                    }
                )

        for r in static_sal_recs:
            d_s0 = (
                format_delta(compute_paired_delta(s2_test, r, s0, s0_static_rec, metric_field="ortho_rad_5s", horizon_idx=24))
                if s0 is not None and s0_static_rec is not None
                else "--"
            )
            ss_lbl = f"Static + Sal ({r.get('sal_source', '')})" if multi_sal else "Static + Sal"
            rows.append(
                {
                    "group": f"{ds}__{sp}",
                    "is_candidate": True,
                    "dataset": label_dataset(ds),
                    "split": label_split(sp),
                    "base_model": label_method(str(r.get("base_model", ""))),
                    "method": ss_lbl,
                    "ortho_rad_1s": finite_float(r, "ortho_rad_1s"),
                    "ortho_rad_3s": finite_float(r, "ortho_rad_3s"),
                    "ortho_rad_5s": finite_float(r, "ortho_rad_5s"),
                    "ortho_rad_mean_all": finite_float(r, "ortho_rad_mean_all"),
                    "fov_iou_5s": finite_float(r, "fov_iou_5s"),
                    "tile_hit_5s": finite_float(r, "tile_hit_5s"),
                    "delta_vs_s1_5s": "--",
                    "delta_vs_s0_5s": d_s0,
                }
            )

    columns = [
        {"key": "dataset", "header": "Dataset", "align": "l"},
        {"key": "split", "header": "Split", "align": "l"},
        {"key": "base_model", "header": "Backbone", "align": "l"},
        {"key": "method", "header": "Method", "align": "l"},
        {"key": "ortho_rad_1s", "header": "1s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_3s", "header": "3s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_5s", "header": "5s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_mean_all", "header": "Mean", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "fov_iou_5s", "header": "FoV 5s", "align": "r", "fmt": ".4f", "mode": "max"},
        {"key": "tile_hit_5s", "header": "Tile 5s", "align": "r", "fmt": ".4f", "mode": "max"},
        {"key": "delta_vs_s1_5s", "header": "d vs S1 @5s", "align": "r"},
        {"key": "delta_vs_s0_5s", "header": "d vs S0 @5s", "align": "r"},
    ]
    srcs = [f"exp2_fusion/{s2_test.path.name}"]
    if s1_test is not None:
        srcs.append(f"exp1_zeroshot/{s1_test.path.name}")
    if added_sal_only and s1_cf_test is not None:
        srcs.append(f"exp1_content_cf/{s1_cf_test.path.name}")
    if s0 is not None:
        srcs.append(f"exp0_baselines/{s0.path.name}")
    return write_table_bundle(
        outdir,
        "table_s2_fusion",
        title="Stage S2 Spherical Fusion vs Baselines",
        source_note=" + ".join(srcs),
        columns=columns,
        rows=rows,
        group_key="group",
        candidate_fn=lambda row: bool(row.get("is_candidate", True)),
        notes=(
            "Orthodromic error in radians (lower is better); FoV IoU and Tile Hit in [0, 1] (higher is better).",
            "Delta columns report (row - reference) at 5s (with 95% trace-clustered bootstrap CI when cells/*.npz exist); negative indicates error reduction.",
            "Bold marks the best value across all listed baselines and fusion methods (including S0 Static, S1 Zero-Shot, Saliency-Only, Static + Sal, and S2 Fusion) per (dataset, split) group.",
        ),
    )


def build_s2_ablations_table(s2_test: RunBundle, outdir: Path) -> list[Path]:
    """Draft ablation and counterfactual sensitivity table for Stage S2."""
    ab_variants = {
        "ablate_no_content",
        "ablate_no_ugate",
        "ablate_no_conc",
        "ablate_equal_weights",
        "ablate_cf_other_video",
        "ablate_cf_time_shuffle",
    }
    if not any(r.get("variant") in ab_variants for r in s2_test.records):
        print("[notice] Skipping table_s2_ablations: no ablation variants found.")
        return []

    recs = sorted(
        [r for r in s2_test.records if r.get("base_model") != "static" and r.get("variant") != "static_plus_sal"],
        key=lambda r: (
            order_rank(str(r.get("dataset", "")), DATASET_ORDER),
            order_rank(str(r.get("split", "")), SPLIT_ORDER),
            order_rank(str(r.get("base_model", "")), MODEL_ORDER),
            str(r.get("sal_source", "")),
            order_rank(str(r.get("variant", "")), VARIANT_ORDER),
        ),
    )

    main_lookup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in recs:
        if r.get("variant") in ("main", r.get("cal_scope")):
            key_g = (str(r.get("dataset", "")), str(r.get("split", "")), str(r.get("base_model", "")), str(r.get("sal_source", "")))
            if r.get("variant") == "main" or key_g not in main_lookup:
                main_lookup[key_g] = r

    rows: list[dict[str, Any]] = []
    for r in recs:
        ds = str(r.get("dataset", ""))
        sp = str(r.get("split", ""))
        mod = str(r.get("base_model", ""))
        sal = str(r.get("sal_source", ""))
        var = str(r.get("variant", ""))

        r_main = main_lookup.get((ds, sp, mod, sal))
        delta_str = "--"
        if r_main is not None and r.get("key") != r_main.get("key"):
            delta_str = format_delta(
                compute_paired_delta(s2_test, r_main, s2_test, r, metric_field="ortho_rad_5s", horizon_idx=24)
            )

        rows.append(
            {
                "group": f"{ds}__{sp}__{mod}__{sal}",
                "dataset": label_dataset(ds),
                "split": label_split(sp),
                "base_model": label_method(mod),
                "sal_source": sal,
                "variant": label_variant(var),
                "ortho_rad_1s": finite_float(r, "ortho_rad_1s"),
                "ortho_rad_3s": finite_float(r, "ortho_rad_3s"),
                "ortho_rad_5s": finite_float(r, "ortho_rad_5s"),
                "ortho_rad_mean_all": finite_float(r, "ortho_rad_mean_all"),
                "fov_iou_5s": finite_float(r, "fov_iou_5s"),
                "delta_main_5s": delta_str,
            }
        )

    columns = [
        {"key": "dataset", "header": "Dataset", "align": "l"},
        {"key": "split", "header": "Split", "align": "l"},
        {"key": "base_model", "header": "Backbone", "align": "l"},
        {"key": "sal_source", "header": "Sal", "align": "l"},
        {"key": "variant", "header": "Variant", "align": "l"},
        {"key": "ortho_rad_1s", "header": "1s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_3s", "header": "3s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_5s", "header": "5s", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "ortho_rad_mean_all", "header": "Mean", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "fov_iou_5s", "header": "FoV 5s", "align": "r", "fmt": ".4f", "mode": "max"},
        {"key": "delta_main_5s", "header": "Full - Var @5s", "align": "r"},
    ]
    return write_table_bundle(
        outdir,
        "table_s2_ablations",
        title="Stage S2 Ablations & Counterfactual Perturbations",
        source_note=f"exp2_fusion/{s2_test.path.name}",
        columns=columns,
        rows=rows,
        group_key="group",
        notes=(
            "Orthodromic error in radians (lower is better); FoV IoU in [0, 1] (higher is better).",
            "Full - Var @5s reports (full fusion - variant) in rad; negative indicates full fusion outperforms the ablation/CF (with 95% trace-clustered bootstrap CI when cells/*.npz exist).",
            "Bold marks best variant per (dataset, split, backbone, saliency) group.",
        ),
    )


def build_s2_latency_table(s2_test: RunBundle, outdir: Path) -> list[Path]:
    """Draft online bs=1 latency breakdown table for Stage S2."""
    cand = sorted(
        [
            r
            for r in s2_test.records
            if r.get("variant") in ("main", "pooled", "per_dataset", "static_plus_sal")
            and (finite_float(r, "fusion_bs1_ms_p50") is not None or finite_float(r, "e2e_online_bs1_ms_p50") is not None)
        ],
        key=lambda r: (
            order_rank(str(r.get("dataset", "")), DATASET_ORDER),
            order_rank(str(r.get("split", "")), SPLIT_ORDER),
            order_rank(str(r.get("base_model", "")), MODEL_ORDER),
            order_rank(str(r.get("variant", "")), VARIANT_ORDER),
        ),
    )
    if not cand:
        print("[notice] Skipping table_s2_latency: no bs=1 latency metrics recorded.")
        return []

    rows: list[dict[str, Any]] = []
    for r in cand:
        meets = r.get("meets_5hz_realtime")
        meets_str = "--" if meets is None else ("Yes" if bool(meets) else "No")
        rows.append(
            {
                "group": f"{r.get('dataset', '')}__{r.get('split', '')}",
                "dataset": label_dataset(str(r.get("dataset", ""))),
                "split": label_split(str(r.get("split", ""))),
                "base_model": label_method(str(r.get("base_model", ""))),
                "fusion_method": label_method(str(r.get("fusion_method", ""))),
                "variant": label_variant(str(r.get("variant", ""))),
                "s1_online_bs1_ms_p50": finite_float(r, "s1_online_bs1_ms_p50"),
                "fusion_bs1_ms_p50": finite_float(r, "fusion_bs1_ms_p50"),
                "e2e_online_bs1_ms_p50": finite_float(r, "e2e_online_bs1_ms_p50"),
                "e2e_online_bs1_ms_p95": finite_float(r, "e2e_online_bs1_ms_p95"),
                "fusion_overhead_pct": finite_float(r, "fusion_overhead_pct"),
                "meets_5hz_realtime": meets_str,
                "latency_ms_per_origin": finite_float(r, "latency_ms_per_origin"),
            }
        )

    columns = [
        {"key": "dataset", "header": "Dataset", "align": "l"},
        {"key": "split", "header": "Split", "align": "l"},
        {"key": "base_model", "header": "Backbone", "align": "l"},
        {"key": "fusion_method", "header": "Fusion", "align": "l"},
        {"key": "variant", "header": "Variant", "align": "l"},
        {"key": "s1_online_bs1_ms_p50", "header": "S1 p50 (ms)", "align": "r", "fmt": ".3f", "mode": "min"},
        {"key": "fusion_bs1_ms_p50", "header": "Fusion p50 (ms)", "align": "r", "fmt": ".4f", "mode": "min"},
        {"key": "e2e_online_bs1_ms_p50", "header": "E2E p50 (ms)", "align": "r", "fmt": ".3f", "mode": "min"},
        {"key": "e2e_online_bs1_ms_p95", "header": "E2E p95 (ms)", "align": "r", "fmt": ".3f", "mode": "min"},
        {"key": "fusion_overhead_pct", "header": "Overhead (%)", "align": "r", "fmt": ".2f", "mode": "min"},
        {"key": "meets_5hz_realtime", "header": "<200ms", "align": "l"},
        {"key": "latency_ms_per_origin", "header": "Batch ms/orig", "align": "r", "fmt": ".4f", "mode": "min"},
    ]
    return write_table_bundle(
        outdir,
        "table_s2_latency",
        title="Stage S2 Online bs=1 Latency Decomposition",
        source_note=f"exp2_fusion/{s2_test.path.name}",
        columns=columns,
        rows=rows,
        group_key="group",
        notes=(
            "Single-origin (bs=1) latencies in milliseconds (lower is better); 5 Hz real-time budget is 200 ms.",
            "Bold marks lowest latency per (dataset, split) group.",
        ),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Stage S3 draft tables (MD/CSV/LaTeX) from result files.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Root results directory (default: $RESULTS_DIR or ./results).",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="Output directory for Markdown/CSV/LaTeX table drafts (default: <results-dir>/reports/tables).",
    )
    parser.add_argument("--s0-run", type=str, default="main", help="Run name under exp0_baselines/.")
    parser.add_argument("--s1-val-run", type=str, default="val_grid", help="Val run name under exp1_zeroshot/.")
    parser.add_argument("--s1-test-run", type=str, default="test_frozen", help="Test run name under exp1_zeroshot/.")
    parser.add_argument("--s1-cf-val-run", type=str, default="val_dev", help="Val run name under exp1_content_cf/.")
    parser.add_argument("--s1-cf-test-run", type=str, default="test_frozen", help="Test run name under exp1_content_cf/.")
    parser.add_argument("--s2-val-run", type=str, default="val_cal", help="Val run name under exp2_fusion/.")
    parser.add_argument("--s2-test-run", type=str, default="test_frozen", help="Test run name under exp2_fusion/.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = (args.results_dir or default_results_dir()).expanduser()
    outdir = (args.outdir or (results_dir / "reports" / "tables")).expanduser()

    runs = load_all_runs(
        results_dir,
        s0_run=args.s0_run,
        s1_val_run=args.s1_val_run,
        s1_test_run=args.s1_test_run,
        s1_cf_val_run=args.s1_cf_val_run,
        s1_cf_test_run=args.s1_cf_test_run,
        s2_val_run=args.s2_val_run,
        s2_test_run=args.s2_test_run,
    )

    written: list[Path] = []
    if runs["s0"] is not None:
        written.extend(build_s0_table(runs["s0"], outdir))
    if runs["s1_val"] is not None:
        written.extend(build_s1_val_grid_table(runs["s1_val"], outdir))
    if runs["s1_test"] is not None:
        written.extend(build_s1_test_frozen_table(runs["s1_test"], runs["s0"], outdir))
    if runs["s1_cf_val"] is not None:
        written.extend(
            build_s1_content_cf_table(
                runs["s1_cf_val"],
                outdir,
                "table_s1_content_cf_val",
                "Stage S1 Content Counterfactuals (Validation)",
            )
        )
    if runs["s1_cf_test"] is not None:
        written.extend(
            build_s1_content_cf_table(
                runs["s1_cf_test"],
                outdir,
                "table_s1_content_cf",
                "Stage S1 Content Counterfactuals (Frozen Test)",
            )
        )
    if runs["s2_val"] is not None:
        written.extend(build_s2_val_calibration_table(runs["s2_val"], outdir, s1_cf_val=runs["s1_cf_val"]))
    if runs["s2_test"] is not None:
        written.extend(build_s2_fusion_table(runs["s2_test"], runs["s1_test"], runs["s0"], outdir, s1_cf_test=runs["s1_cf_test"]))
        written.extend(build_s2_ablations_table(runs["s2_test"], outdir))
        written.extend(build_s2_latency_table(runs["s2_test"], outdir))

    for p in written:
        print(f"[wrote] {p}")
    print(f"[done] Generated {len(written)} table files under {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
