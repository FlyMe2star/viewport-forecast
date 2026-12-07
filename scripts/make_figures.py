#!/usr/bin/env python3
"""Generate Stage S3 draft figures (PDF + PNG) strictly from on-disk result files.

Reads only from `metrics.jsonl` (plus optional `config.json`, `frozen_spec.json`,
and `cells/*.npz`) under `--results-dir` (default: `$RESULTS_DIR` or `./results`).
Missing RunDirs are skipped cleanly with a printed notice.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
from matplotlib.lines import Line2D

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vpf import plot_utils as pu  # noqa: E402
from vpf.reporting import (  # noqa: E402
    BASELINE_ORDER,
    CONDITION_ORDER,
    COORD_ORDER,
    DATASET_ORDER,
    FUSION_METHOD_ORDER,
    MODEL_ORDER,
    SPLIT_ORDER,
    VARIANT_ORDER,
    RunBundle,
    default_results_dir,
    extract_horizon_curve,
    finite_float,
    label_condition,
    label_coord,
    label_dataset,
    label_method,
    label_split,
    label_variant,
    load_all_runs,
    order_rank,
    rank_s1_val_grid,
)


def _pick_metric_field(records: Sequence[Mapping[str, Any]], candidates: Sequence[str]) -> str | None:
    for field_name in candidates:
        if any(finite_float(r, field_name) is not None for r in records):
            return field_name
    return None


def _metric_label(field_name: str) -> str:
    labels = {
        "ortho_rad_5s": "5s ortho error (rad)",
        "ortho_rad_mean_all": "Mean ortho error (rad)",
        "ortho_rad_3s": "3s ortho error (rad)",
        "ortho_rad_1s": "1s ortho error (rad)",
        "ortho_rad_h02s": "0.2s ortho error (rad)",
    }
    return labels.get(field_name, field_name)


def _panel_grid_dims(n_panels: int) -> tuple[int, float]:
    if n_panels <= 1:
        return 1, 0.56
    if n_panels == 2:
        return 2, 0.48
    if n_panels == 3:
        return 3, 0.42
    if n_panels == 4:
        return 2, 0.40
    return 3, 0.36


def _save_and_close(fig: plt.Figure, out_pdf: Path) -> list[Path]:
    try:
        written = pu.savefig(fig, out_pdf, png=True, strict=True)
    finally:
        plt.close(fig)
    for p in written:
        print(f"[wrote] {p}")
    return written


def _sort_ds_sp(pairs: set[tuple[str, str]]) -> list[tuple[str, str]]:
    return sorted(
        pairs,
        key=lambda ds_sp: (order_rank(ds_sp[0], DATASET_ORDER), order_rank(ds_sp[1], SPLIT_ORDER)),
    )


def plot_s0_baselines(s0: RunBundle, outdir: Path) -> list[Path]:
    """Horizon curves (or checkpoint profiles) for Stage S0 simple baselines."""
    ds_sps = _sort_ds_sp({(str(r["dataset"]), str(r["split"])) for r in s0.records if "dataset" in r and "split" in r})
    if not ds_sps:
        print("[notice] Skipping fig_s0_baselines: no dataset/split records found.")
        return []

    panels: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    used_cells = False
    baselines_seen = sorted(
        {str(r.get("baseline", "")) for r in s0.records if r.get("baseline")},
        key=lambda b: order_rank(b, BASELINE_ORDER),
    )
    for ds, sp in ds_sps:
        title = f"{label_dataset(ds)} / {label_split(sp)}"
        panel_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for b in baselines_seen:
            matches = [r for r in s0.records if r.get("dataset") == ds and r.get("split") == sp and r.get("baseline") == b]
            if not matches:
                continue
            xs, ys, from_cell = extract_horizon_curve(s0, matches[0])
            if xs.size > 0:
                used_cells = used_cells or from_cell
                panel_series[label_method(b)] = (xs, ys)
        if panel_series:
            panels[title] = panel_series

    if not panels:
        print("[notice] Skipping fig_s0_baselines: no finite horizon metrics found.")
        return []

    methods = [label_method(b) for b in baselines_seen if any(label_method(b) in p for p in panels.values())]
    ncols, aspect = _panel_grid_dims(len(panels))
    fig, _ = pu.compare_panels(
        panels,
        methods=methods,
        xlabel="Horizon (s)",
        ylabel="Ortho error (rad)",
        better="lower",
        ncols=ncols,
        aspect=aspect,
        legend_ncol=min(len(methods), 3),
    )
    src_note = "full curves (cells)" if used_cells else "checkpoints (metrics.jsonl)"
    pu.corner_note(fig, f"Source: exp0_baselines/{s0.path.name} ({src_note})")
    return _save_and_close(fig, outdir / "fig_s0_baselines.pdf")


def plot_s1_val_grid(s1_val: RunBundle, s0: RunBundle | None, outdir: Path) -> list[Path]:
    """Validation selection landscape over coordinate serialization and history length M."""
    ranked = rank_s1_val_grid(s1_val.records)
    if not ranked:
        print("[notice] Skipping fig_s1_val_grid: no validation records found.")
        return []

    models = sorted({r["model"] for r in ranked}, key=lambda m: order_rank(m, MODEL_ORDER))
    coords = sorted({r["coord"] for r in ranked}, key=lambda c: order_rank(c, COORD_ORDER))

    panels: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    winners: dict[str, tuple[float, float]] = {}
    all_ms: set[int] = set()
    for mod in models:
        sub = [r for r in ranked if r["model"] == mod]
        p_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for coord in coords:
            pts = sorted(
                [(int(r["m_history"]), r["macro_mean_all"]) for r in sub if r["coord"] == coord and r["macro_mean_all"] is not None],
                key=lambda x: x[0],
            )
            if pts:
                xs = np.array([p[0] for p in pts], dtype=np.float64)
                ys = np.array([p[1] for p in pts], dtype=np.float64)
                p_map[label_coord(coord)] = (xs, ys)
                all_ms.update(int(p[0]) for p in pts)
        win = next((r for r in sub if r["rank_within_model"] == 1 and r["macro_mean_all"] is not None), None)
        if win is not None:
            winners[label_method(mod)] = (float(win["m_history"]), float(win["macro_mean_all"]))
        if p_map:
            panels[label_method(mod)] = p_map

    if not panels:
        print("[notice] Skipping fig_s1_val_grid: no finite macro_mean_all entries.")
        return []

    # Optional S0 static val macro reference only when matching S0 val records exist on disk.
    s0_static_ref: float | None = None
    if s0 is not None:
        val_ds = sorted({str(r["dataset"]) for r in s1_val.records if r.get("split") == "val" and "dataset" in r})
        st_vals = [
            v
            for ds in val_ds
            for r in s0.records
            if r.get("dataset") == ds and r.get("split") == "val" and r.get("baseline") == "static"
            if (v := finite_float(r, "ortho_rad_mean_all")) is not None
        ]
        if st_vals:
            s0_static_ref = float(np.mean(st_vals))

    coord_labels = [label_coord(c) for c in coords if any(label_coord(c) in p for p in panels.values())]
    ncols, aspect = _panel_grid_dims(len(panels))
    fig, axes = pu.compare_panels(
        panels,
        methods=coord_labels,
        ours=label_coord("xyz_renorm") if label_coord("xyz_renorm") in coord_labels else None,
        xlabel="History length M (steps @ 5 Hz)",
        ylabel="Macro mean ortho (rad)",
        better="lower",
        ncols=ncols,
        aspect=aspect,
        sharey=True,
        legend_ncol=min(len(coord_labels), 3),
    )
    sorted_ms = sorted(all_ms)
    for ax in np.ravel(axes):
        if not ax.get_visible():
            continue
        if sorted_ms:
            ax.set_xticks(sorted_ms, [str(m) for m in sorted_ms])
        title_txt = ax.get_title()
        if title_txt in winners:
            wx, wy = winners[title_txt]
            ax.scatter([wx], [wy], s=54, facecolors="none", edgecolors=pu.INK, linewidths=1.1, zorder=6)
        if s0_static_ref is not None:
            ymin, ymax = ax.get_ylim()
            top = max(ymax, s0_static_ref) + 0.06 * max(ymax - ymin, 1e-3)
            ax.set_ylim(ymin, top)
            ax.axhline(s0_static_ref, color=pu.MUTED, ls="--", lw=0.8, zorder=1)
            ax.annotate(
                f"S0 static ({s0_static_ref:.3f})",
                (0.98, s0_static_ref),
                xycoords=("axes fraction", "data"),
                xytext=(0, -2),
                textcoords="offset points",
                ha="right",
                va="top",
                fontsize=6.2,
                color=pu.MUTED,
            )

    pu.corner_note(fig, f"Source: exp1_zeroshot/{s1_val.path.name} (val macro avg; ring = lowest)")
    return _save_and_close(fig, outdir / "fig_s1_val_grid.pdf")


def plot_s1_test_frozen(s1_test: RunBundle, s0: RunBundle | None, outdir: Path) -> list[Path]:
    """Frozen test horizon curves for S1 zero-shot models alongside available S0 baselines."""
    ds_sps = _sort_ds_sp({(str(r["dataset"]), str(r["split"])) for r in s1_test.records if "dataset" in r and "split" in r})
    if not ds_sps:
        print("[notice] Skipping fig_s1_test_frozen: no dataset/split records found.")
        return []

    combos = sorted(
        {
            (str(r.get("model", "")), str(r.get("coord", "")), int(r.get("m_history", 0)))
            for r in s1_test.records
            if r.get("model")
        },
        key=lambda x: (order_rank(x[0], MODEL_ORDER), order_rank(x[1], COORD_ORDER), x[2]),
    )
    single_coord = len({c[1] for c in combos}) <= 1
    single_m = len({c[2] for c in combos}) <= 1

    def _s1_label(mod: str, coord: str, m: int) -> str:
        base = label_method(mod)
        parts: list[str] = []
        if not single_coord:
            parts.append(label_coord(coord))
        if not single_m:
            parts.append(f"M={m}")
        return f"{base} ({', '.join(parts)})" if parts else base

    panels: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    used_cells = False
    series_order: list[str] = []

    for mod, coord, m in combos:
        lbl = _s1_label(mod, coord, m)
        if lbl not in series_order:
            series_order.append(lbl)

    s0_baselines_to_show = ("static", "linear_ls5")
    if s0 is not None:
        for b in s0_baselines_to_show:
            if any(r.get("baseline") == b for r in s0.records):
                lbl = label_method(b)
                if lbl not in series_order:
                    series_order.append(lbl)

    for ds, sp in ds_sps:
        title = f"{label_dataset(ds)} / {label_split(sp)}"
        panel_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for mod, coord, m in combos:
            matches = [
                r
                for r in s1_test.records
                if r.get("dataset") == ds
                and r.get("split") == sp
                and r.get("model") == mod
                and r.get("coord") == coord
                and int(r.get("m_history", 0)) == m
            ]
            if not matches:
                continue
            xs, ys, from_cell = extract_horizon_curve(s1_test, matches[0])
            if xs.size > 0:
                used_cells = used_cells or from_cell
                panel_map[_s1_label(mod, coord, m)] = (xs, ys)
        if s0 is not None:
            for b in s0_baselines_to_show:
                matches = [r for r in s0.records if r.get("dataset") == ds and r.get("split") == sp and r.get("baseline") == b]
                if not matches:
                    continue
                xs, ys, from_cell = extract_horizon_curve(s0, matches[0])
                if xs.size > 0:
                    used_cells = used_cells or from_cell
                    panel_map[label_method(b)] = (xs, ys)
        if panel_map:
            panels[title] = panel_map

    if not panels:
        print("[notice] Skipping fig_s1_test_frozen: no finite horizon metrics found.")
        return []

    active_order = [s for s in series_order if any(s in p for p in panels.values())]
    ncols, aspect = _panel_grid_dims(len(panels))
    fig, _ = pu.compare_panels(
        panels,
        methods=active_order,
        xlabel="Horizon (s)",
        ylabel="Ortho error (rad)",
        better="lower",
        ncols=ncols,
        aspect=aspect,
        legend_ncol=min(len(active_order), 3),
    )
    src_note = "full curves (cells)" if used_cells else "checkpoints (metrics.jsonl)"
    pu.corner_note(fig, f"Source: exp1_zeroshot/{s1_test.path.name} ({src_note})")
    return _save_and_close(fig, outdir / "fig_s1_test_frozen.pdf")


def _plot_content_cf(cf_bundle: RunBundle, outdir: Path, stem: str) -> list[Path]:
    """Grouped condition bars (no_content, factual, cf_other_video, cf_time_shuffle) for RQ2."""
    metric = _pick_metric_field(
        cf_bundle.records,
        ("ortho_rad_5s", "ortho_rad_mean_all", "ortho_rad_3s", "ortho_rad_1s"),
    )
    if metric is None:
        print(f"[notice] Skipping {stem}: no finite orthodromic metric in {cf_bundle.path}")
        return []

    non_ref = [r for r in cf_bundle.records if r.get("model") != "sal_only_peak1"]
    if not non_ref:
        print(f"[notice] Skipping {stem}: no backbone counterfactual records found.")
        return []

    ds_sps = _sort_ds_sp({(str(r["dataset"]), str(r["split"])) for r in non_ref if "dataset" in r and "split" in r})
    if not ds_sps:
        print(f"[notice] Skipping {stem}: missing dataset/split metadata.")
        return []

    # Group by (ds, sp) panel; within each panel, x-groups are (model, sal_source, cov_repr).
    no_content_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    sal_only_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in cf_bundle.records:
        if r.get("condition") == "no_content":
            no_content_lookup[(str(r["dataset"]), str(r["split"]), str(r["model"]))] = r
        if r.get("model") == "sal_only_peak1" and r.get("condition") == "factual":
            sal_only_lookup[(str(r["dataset"]), str(r["split"]))] = r

    present_conds = sorted(
        {str(r["condition"]) for r in non_ref if r.get("condition")},
        key=lambda c: order_rank(c, CONDITION_ORDER),
    )
    cond_labels = [label_condition(c) for c in present_conds]

    panel_specs: list[tuple[str, dict[str, dict[str, float]], float | None]] = []
    for ds, sp in ds_sps:
        sub = [r for r in non_ref if r.get("dataset") == ds and r.get("split") == sp and r.get("condition") != "no_content"]
        combos = sorted(
            {(str(r["model"]), str(r.get("sal_source", "gt_sal")), str(r.get("cov_repr", "peak1"))) for r in sub},
            key=lambda x: (order_rank(x[0], MODEL_ORDER), x[1], x[2]),
        )
        if not combos:
            combos = sorted(
                {(str(r["model"]), str(r.get("sal_source", "gt_sal")), str(r.get("cov_repr", "none"))) for r in non_ref if r.get("dataset") == ds and r.get("split") == sp},
                key=lambda x: (order_rank(x[0], MODEL_ORDER), x[1], x[2]),
            )
        multi_sal = len({c[1] for c in combos}) > 1
        multi_cov = len({c[2] for c in combos}) > 1
        groups: dict[str, dict[str, float]] = {}
        compact_mod = {
            "chronos2": "C2",
            "chronos3_base": "C3-B",
            "chronos3_small": "C3-S",
            "timesfm25": "TFM2.5",
        }
        for mod, sal_src, cov_repr in combos:
            mod_lbl = compact_mod.get(mod, label_method(mod)) if (multi_cov or multi_sal) else label_method(mod)
            g_parts = [mod_lbl]
            if multi_sal:
                g_parts.append(sal_src)
            if multi_cov and cov_repr != "none":
                g_parts.append(cov_repr)
            g_name = " / ".join(g_parts)
            vals: dict[str, float] = {}
            r_nc = no_content_lookup.get((ds, sp, mod))
            if r_nc is not None:
                v_nc = finite_float(r_nc, metric)
                if v_nc is not None:
                    vals[label_condition("no_content")] = v_nc
            for cond in present_conds:
                if cond == "no_content":
                    continue
                matches = [
                    r
                    for r in sub
                    if r.get("model") == mod
                    and r.get("sal_source", "gt_sal") == sal_src
                    and r.get("cov_repr", "peak1") == cov_repr
                    and r.get("condition") == cond
                ]
                if matches:
                    v = finite_float(matches[0], metric)
                    if v is not None:
                        vals[label_condition(cond)] = v
            if vals:
                groups[g_name] = vals
        sal_ref = None
        if (ds, sp) in sal_only_lookup:
            sal_ref = finite_float(sal_only_lookup[(ds, sp)], metric)
        if groups:
            panel_specs.append((f"{label_dataset(ds)} / {label_split(sp)}", groups, sal_ref))

    if not panel_specs:
        print(f"[notice] Skipping {stem}: no plottable condition groups.")
        return []

    ncols = min(len(panel_specs), 2)
    aspect = 0.56 if ncols == 1 else 0.54
    nrows = int(math.ceil(len(panel_specs) / ncols))
    w, h = pu.figsize("lncs", frac=1.0, aspect=aspect)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h * nrows), squeeze=False)
    for idx, (ptitle, groups, sal_ref) in enumerate(panel_specs):
        ax = axes[idx // ncols][idx % ncols]
        pu.grouped_bars(
            ax,
            groups,
            methods=cond_labels,
            ours=label_condition("factual") if label_condition("factual") in cond_labels else None,
            better="lower",
            annotate_best=(len(groups) <= 2),
            fmt="{:.3f}",
            ylabel=_metric_label(metric),
            legend=False,
        )
        if idx % ncols > 0:
            ax.set_ylabel("")
        if len(groups) >= 3 or any(len(k.replace("\n", " ")) > 14 for k in groups):
            plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
        if sal_ref is not None:
            ax.axhline(sal_ref, color=pu.MUTED, ls="--", lw=0.8, zorder=2)
            ax.annotate(
                f"Sal-Only ({sal_ref:.3f})",
                (0.98, sal_ref),
                xycoords=("axes fraction", "data"),
                xytext=(0, 2),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=6.0,
                color=pu.MUTED,
            )
        ymax = max(v for g in groups.values() for v in g.values())
        if sal_ref is not None:
            ymax = max(ymax, sal_ref)
        ax.set_ylim(0.0, ymax * 1.22 if ymax > 0 else 1.0)
        ax.set_title(ptitle)

    for j in range(len(panel_specs), nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside upper center", ncol=min(len(labels), 4))
    pu.corner_note(fig, f"Source: exp1_content_cf/{cf_bundle.path.name}")
    return _save_and_close(fig, outdir / f"{stem}.pdf")


def plot_s2_val_calibration(
    s2_val: RunBundle,
    s1_val: RunBundle | None,
    s0: RunBundle | None,
    outdir: Path,
    s1_cf_val: RunBundle | None = None,
) -> list[Path]:
    """Compare S2 candidate fusion methods, Static + Sal, and Saliency-Only on validation."""
    metric = _pick_metric_field(s2_val.records, ("ortho_rad_5s", "ortho_rad_mean_all", "ortho_rad_1s"))
    if metric is None:
        print("[notice] Skipping fig_s2_val_calibration: no finite orthodromic metric.")
        return []

    sweep = [
        r
        for r in s2_val.records
        if r.get("base_model") != "static" and r.get("variant") in ("pooled", "per_dataset")
    ]
    if not sweep:
        print("[notice] Skipping fig_s2_val_calibration: no pooled/per_dataset calibration rows.")
        return []

    models = sorted({str(r["base_model"]) for r in sweep}, key=lambda m: order_rank(m, MODEL_ORDER))
    methods = sorted({str(r["fusion_method"]) for r in sweep}, key=lambda m: order_rank(m, FUSION_METHOD_ORDER))
    scopes = sorted({str(r["variant"]) for r in sweep}, key=lambda s: (0 if s == "pooled" else 1, s))
    sal_src = "gt_sal" if any(r.get("sal_source") == "gt_sal" for r in sweep) else str(sweep[0].get("sal_source", "gt_sal"))
    sweep_sal = [r for r in sweep if r.get("sal_source", sal_src) == sal_src]

    winner_method = None
    if s2_val.frozen_spec:
        winner_method = s2_val.frozen_spec.get("fusion_method")

    static_sal_vals: dict[str, float] = {}
    for sc, ss_var in (("pooled", "static_plus_sal_pooled"), ("per_dataset", "static_plus_sal_per_dataset")):
        if sc not in scopes:
            continue
        ss_list = [
            v
            for r in s2_val.records
            if r.get("base_model") == "static"
            and r.get("variant") == ss_var
            and r.get("sal_source", sal_src) == sal_src
            if (v := finite_float(r, metric)) is not None
        ]
        if ss_list:
            static_sal_vals[label_variant(sc)] = float(np.mean(ss_list))

    val_ds = sorted({str(r["dataset"]) for r in sweep_sal if "dataset" in r})
    sal_only_ref: float | None = None
    if s1_cf_val is not None and val_ds:
        so_vals = [
            v
            for ds in val_ds
            for r in s1_cf_val.records
            if r.get("dataset") == ds
            and r.get("split") == "val"
            and r.get("model") == "sal_only_peak1"
            and r.get("condition") == "factual"
            and r.get("sal_source", sal_src) == sal_src
            if (v := finite_float(r, metric)) is not None
        ]
        if so_vals:
            sal_only_ref = float(np.mean(so_vals))

    panels: list[tuple[str, dict[str, dict[str, float]], float | None]] = []
    for mod in models:
        sub = [r for r in sweep_sal if r.get("base_model") == mod]
        groups: dict[str, dict[str, float]] = {}
        for m in methods:
            vals: dict[str, float] = {}
            for sc in scopes:
                sc_vals = [
                    v
                    for r in sub
                    if r.get("fusion_method") == m and r.get("variant") == sc
                    if (v := finite_float(r, metric)) is not None
                ]
                if sc_vals:
                    vals[label_variant(sc)] = float(np.mean(sc_vals))
            if vals:
                m_lbl = label_method(m) + ("*" if m == winner_method else "")
                groups[m_lbl] = vals
        if static_sal_vals:
            groups["Static + Sal"] = dict(static_sal_vals)

        s1_ref = None
        if s1_val is not None:
            coord_ref = str(sub[0].get("coord", "")) if sub else ""
            m_ref = int(sub[0].get("m_history", 0)) if sub else 0
            s1_vals = [
                v
                for r in s1_val.records
                if r.get("split") == "val"
                and r.get("model") == mod
                and (not coord_ref or r.get("coord") == coord_ref)
                and (not m_ref or int(r.get("m_history", 0)) == m_ref)
                if (v := finite_float(r, metric)) is not None
            ]
            if s1_vals:
                s1_ref = float(np.mean(s1_vals))
        elif s0 is not None and mod == "static":
            s0_vals = [
                v
                for r in s0.records
                if r.get("split") == "val" and r.get("baseline") == "static"
                if (v := finite_float(r, metric)) is not None
            ]
            if s0_vals:
                s1_ref = float(np.mean(s0_vals))

        if groups:
            panels.append((label_method(mod), groups, s1_ref))

    if not panels:
        print("[notice] Skipping fig_s2_val_calibration: no plottable calibration groups.")
        return []

    scope_labels = [label_variant(sc) for sc in scopes]
    has_wide_groups = any(len(g) >= 5 for _, g, _ in panels)
    ncols = 1 if (len(panels) <= 1 or has_wide_groups) else min(len(panels), 2)
    aspect = 0.40 if (ncols == 1 and len(panels) > 1) else (0.56 if ncols == 1 else 0.54)
    nrows = int(math.ceil(len(panels) / ncols))
    w, h = pu.figsize("lncs", frac=1.0, aspect=aspect)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h * nrows), squeeze=False)
    short_y = {"ortho_rad_5s": "Val 5s ortho (rad)", "ortho_rad_mean_all": "Val mean ortho (rad)", "ortho_rad_1s": "Val 1s ortho (rad)"}.get(
        metric, f"Val {metric}"
    )
    use_supy = ncols == 1 and len(panels) > 1
    for idx, (ptitle, groups, s1_ref) in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        pu.grouped_bars(
            ax,
            groups,
            methods=scope_labels,
            ours=label_variant("pooled") if label_variant("pooled") in scope_labels else None,
            better="lower",
            fmt="{:.3f}",
            ylabel="" if use_supy else short_y,
            legend=False,
        )
        if use_supy:
            ax.set_ylabel("")
        elif idx % ncols > 0:
            ax.set_ylabel("")
        if ncols > 1 and len(groups) >= 3:
            plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
        if s1_ref is not None:
            ax.axhline(s1_ref, color=pu.MUTED, ls="--", lw=0.8, zorder=2)
            ax.annotate(
                f"S1 ZS ({s1_ref:.3f})",
                (0.98, s1_ref),
                xycoords=("axes fraction", "data"),
                xytext=(0, 3),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=6.0,
                color=pu.MUTED,
            )
        if sal_only_ref is not None:
            ax.axhline(sal_only_ref, color=pu.CYCLE[2], ls="-.", lw=1.0, zorder=4)
        ymax = max(v for g in groups.values() for v in g.values())
        if s1_ref is not None:
            ymax = max(ymax, s1_ref)
        if sal_only_ref is not None:
            ymax = max(ymax, sal_only_ref)
        ax.set_ylim(0.0, ymax * 1.28 if ymax > 0 else 1.0)
        ax.set_title(ptitle)

    for j in range(len(panels), nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    if use_supy:
        fig.supylabel(f"{short_y} (lower is better)")

    handles, labels = axes[0][0].get_legend_handles_labels()
    if sal_only_ref is not None:
        handles.append(Line2D([0], [0], color=pu.CYCLE[2], ls="-.", lw=1.0))
        labels.append(f"Sal-Only ({sal_only_ref:.3f})")
    if handles:
        fig.legend(handles, labels, loc="outside upper center", ncol=min(len(labels), 3))
    verdict = s2_val.frozen_spec.get("val_gate_verdict", "") if s2_val.frozen_spec else ""
    src_str = f"exp2_fusion/{s2_val.path.name}" + (
        f" + exp1_content_cf/{s1_cf_val.path.name}" if sal_only_ref is not None and s1_cf_val is not None else ""
    )
    note = f"Source: {src_str} ({sal_src})" + (f" | {verdict}" if verdict else "")
    pu.corner_note(fig, note)
    return _save_and_close(fig, outdir / "fig_s2_val_calibration.pdf")


def plot_s2_fusion_comparison(
    s2_test: RunBundle,
    s1_test: RunBundle | None,
    s0: RunBundle | None,
    outdir: Path,
    s1_cf_test: RunBundle | None = None,
) -> list[Path]:
    """Compare S2 fused forecasts against S1 zero-shot, Saliency-Only, Static + Sal, and S0 Static on test."""
    main_recs = [r for r in s2_test.records if r.get("variant") == "main"]
    if not main_recs:
        print("[notice] Skipping fig_s2_fusion_comparison: no variant=='main' records in S2 run.")
        return []

    ds_sps = _sort_ds_sp({(str(r["dataset"]), str(r["split"])) for r in main_recs if "dataset" in r and "split" in r})
    base_models = sorted({str(r["base_model"]) for r in main_recs}, key=lambda m: order_rank(m, MODEL_ORDER))
    sal_src = "gt_sal" if any(r.get("sal_source") == "gt_sal" for r in main_recs) else str(main_recs[0].get("sal_source", "gt_sal"))
    s1_by_key = s1_test.by_key() if s1_test is not None else {}
    fms = {str(r.get("fusion_method", "")) for r in main_recs if r.get("fusion_method")}
    s2_label = f"S2 {label_method(next(iter(fms)))}" if len(fms) == 1 else "S2 Fusion"

    # Check if we have multi-point horizon curves (cells or >=2 checkpoints) or single-point summaries.
    sample_xs, _, _ = extract_horizon_curve(s2_test, main_recs[0])
    if sample_xs.size >= 2:
        panels: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        method_order = [s2_label, "S1 Zero-Shot", "Static + Sal", "Static", "Saliency-Only"]
        pairs = {s2_label: "S1 Zero-Shot"}
        used_cells = False
        added_sal_only = False
        multi_mod = len(base_models) > 1

        for ds, sp in ds_sps:
            for mod in base_models:
                matches = [
                    r
                    for r in main_recs
                    if r.get("dataset") == ds
                    and r.get("split") == sp
                    and r.get("base_model") == mod
                    and r.get("sal_source", sal_src) == sal_src
                ]
                if not matches:
                    continue
                r_main = matches[0]
                title = (
                    f"{label_dataset(ds)} / {label_split(sp)}\n{label_method(mod)}"
                    if multi_mod
                    else f"{label_dataset(ds)} / {label_split(sp)}"
                )
                p_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                xs, ys, from_cell = extract_horizon_curve(s2_test, r_main)
                if xs.size > 0:
                    used_cells = used_cells or from_cell
                    p_map[s2_label] = (xs, ys)

                s1_parent_key = r_main.get("s1_parent_key")
                if s1_test is not None and isinstance(s1_parent_key, str) and s1_parent_key in s1_by_key:
                    xs1, ys1, fc1 = extract_horizon_curve(s1_test, s1_by_key[s1_parent_key])
                    if xs1.size > 0:
                        used_cells = used_cells or fc1
                        p_map["S1 Zero-Shot"] = (xs1, ys1)

                st_sal = [
                    r
                    for r in s2_test.records
                    if r.get("dataset") == ds
                    and r.get("split") == sp
                    and r.get("variant") == "static_plus_sal"
                    and r.get("sal_source", sal_src) == sal_src
                ]
                if st_sal:
                    xs_ss, ys_ss, fc_ss = extract_horizon_curve(s2_test, st_sal[0])
                    if xs_ss.size > 0:
                        used_cells = used_cells or fc_ss
                        p_map["Static + Sal"] = (xs_ss, ys_ss)

                if s0 is not None:
                    st_s0 = [r for r in s0.records if r.get("dataset") == ds and r.get("split") == sp and r.get("baseline") == "static"]
                    if st_s0:
                        xs_0, ys_0, fc_0 = extract_horizon_curve(s0, st_s0[0])
                        if xs_0.size > 0:
                            used_cells = used_cells or fc_0
                            p_map["Static"] = (xs_0, ys_0)

                if s1_cf_test is not None:
                    sal_only = [
                        r
                        for r in s1_cf_test.records
                        if r.get("dataset") == ds
                        and r.get("split") == sp
                        and r.get("model") == "sal_only_peak1"
                        and r.get("condition") == "factual"
                        and r.get("sal_source", sal_src) == sal_src
                    ]
                    if sal_only:
                        xs_so, ys_so, fc_so = extract_horizon_curve(s1_cf_test, sal_only[0])
                        if xs_so.size > 0:
                            used_cells = used_cells or fc_so
                            p_map["Saliency-Only"] = (xs_so, ys_so)
                            added_sal_only = True

                if p_map:
                    panels[title] = p_map

        active_methods = [m for m in method_order if any(m in p for p in panels.values())]
        active_pairs = {k: v for k, v in pairs.items() if k in active_methods and v in active_methods}
        ncols = min(len(panels), 2) if multi_mod else _panel_grid_dims(len(panels))[0]
        aspect = (0.42 if ncols == 2 else 0.56) if multi_mod else _panel_grid_dims(len(panels))[1]
        fig, _ = pu.compare_panels(
            panels,
            methods=active_methods,
            ours=s2_label if s2_label in active_methods else None,
            pairs=active_pairs,
            xlabel="Horizon (s)",
            ylabel="Ortho error (rad)",
            better="lower",
            ncols=ncols,
            aspect=aspect,
            legend_ncol=min(len(active_methods), 3),
        )
        src_note = "full curves (cells)" if used_cells else "checkpoints (metrics.jsonl)"
        src_parts = [f"exp2_fusion/{s2_test.path.name}"]
        if added_sal_only and s1_cf_test is not None:
            src_parts.append(f"exp1_content_cf/{s1_cf_test.path.name}")
        pu.corner_note(fig, f"Source: {' + '.join(src_parts)} ({src_note})")
        return _save_and_close(fig, outdir / "fig_s2_fusion_comparison.pdf")

    # Fallback for tiny fixtures providing only a single scalar metric (e.g. ortho_rad_5s).
    metric = _pick_metric_field(main_recs, ("ortho_rad_5s", "ortho_rad_mean_all", "ortho_rad_1s"))
    if metric is None:
        print("[notice] Skipping fig_s2_fusion_comparison: no finite error metric found.")
        return []

    groups: dict[str, dict[str, float]] = {}
    added_sal_only_fb = False
    for ds, sp in ds_sps:
        g_name = f"{label_dataset(ds)}\n{label_split(sp)}"
        vals: dict[str, float] = {}
        for mod in base_models:
            matches = [r for r in main_recs if r.get("dataset") == ds and r.get("split") == sp and r.get("base_model") == mod]
            if matches:
                v = finite_float(matches[0], metric)
                if v is not None:
                    vals[f"{label_method(mod)} + Fusion"] = v
                pk = matches[0].get("s1_parent_key")
                if s1_test is not None and isinstance(pk, str) and pk in s1_by_key:
                    v1 = finite_float(s1_by_key[pk], metric)
                    if v1 is not None:
                        vals[label_method(mod)] = v1
        st_sal = [
            r
            for r in s2_test.records
            if r.get("dataset") == ds
            and r.get("split") == sp
            and r.get("variant") == "static_plus_sal"
            and r.get("sal_source", sal_src) == sal_src
        ]
        if st_sal and (v_ss := finite_float(st_sal[0], metric)) is not None:
            vals["Static + Sal"] = v_ss
        if s1_cf_test is not None:
            sal_only = [
                r
                for r in s1_cf_test.records
                if r.get("dataset") == ds
                and r.get("split") == sp
                and r.get("model") == "sal_only_peak1"
                and r.get("condition") == "factual"
                and r.get("sal_source", sal_src) == sal_src
            ]
            if sal_only and (v_so := finite_float(sal_only[0], metric)) is not None:
                vals["Saliency-Only"] = v_so
                added_sal_only_fb = True
        if s0 is not None:
            st_s0 = [r for r in s0.records if r.get("dataset") == ds and r.get("split") == sp and r.get("baseline") == "static"]
            if st_s0 and (v0 := finite_float(st_s0[0], metric)) is not None:
                vals["Static"] = v0
        if vals:
            groups[g_name] = vals

    if not groups:
        print("[notice] Skipping fig_s2_fusion_comparison: no plottable values found.")
        return []

    fig, ax = plt.subplots(figsize=pu.figsize("lncs", aspect=0.52))
    pairs_fb = {
        f"{label_method(m)} + Fusion": label_method(m)
        for m in base_models
        if any(f"{label_method(m)} + Fusion" in g and label_method(m) in g for g in groups.values())
    }
    ours_fb = [f"{label_method(base_models[0])} + Fusion"] if len(base_models) == 1 else None
    pu.grouped_bars(
        ax,
        groups,
        ours=ours_fb,
        pairs=pairs_fb or None,
        better="lower",
        fmt="{:.3f}",
        ylabel=_metric_label(metric),
    )
    ymax = max(v for g in groups.values() for v in g.values())
    ax.set_ylim(0.0, ymax * 1.24 if ymax > 0 else 1.0)
    src_parts_fb = [f"exp2_fusion/{s2_test.path.name}"]
    if added_sal_only_fb and s1_cf_test is not None:
        src_parts_fb.append(f"exp1_content_cf/{s1_cf_test.path.name}")
    pu.corner_note(fig, f"Source: {' + '.join(src_parts_fb)}")
    return _save_and_close(fig, outdir / "fig_s2_fusion_comparison.pdf")


def plot_s2_ablations_cf(
    s2_test: RunBundle,
    outdir: Path,
    s1_cf_test: RunBundle | None = None,
) -> list[Path]:
    """Ranked horizontal bars for S2 ablations, counterfactuals, Static + Sal, and Saliency-Only."""
    ab_variants = {
        "ablate_no_content",
        "ablate_no_ugate",
        "ablate_no_conc",
        "ablate_equal_weights",
        "ablate_cf_other_video",
        "ablate_cf_time_shuffle",
    }
    ab_recs = [r for r in s2_test.records if r.get("variant") in ab_variants]
    if not ab_recs:
        print("[notice] Skipping fig_s2_ablations_cf: no ablation/CF variants recorded.")
        return []

    metric = _pick_metric_field(s2_test.records, ("ortho_rad_5s", "ortho_rad_mean_all", "ortho_rad_1s"))
    if metric is None:
        print("[notice] Skipping fig_s2_ablations_cf: no finite metric found.")
        return []

    sal_src = "gt_sal" if any(r.get("sal_source") == "gt_sal" for r in ab_recs) else str(ab_recs[0].get("sal_source", "gt_sal"))
    sub_all = [r for r in s2_test.records if r.get("sal_source", sal_src) == sal_src and r.get("base_model") != "static"]
    base_models = sorted({str(r["base_model"]) for r in sub_all}, key=lambda m: order_rank(m, MODEL_ORDER))
    var_order = sorted({str(r["variant"]) for r in sub_all}, key=lambda v: order_rank(v, VARIANT_ORDER))

    # Build one panel per base_model (macro-averaged over available splits in this RunDir).
    panel_data: list[tuple[str, dict[str, float]]] = []
    added_sal_only = False
    for mod in base_models:
        mod_recs = [r for r in sub_all if r.get("base_model") == mod]
        mod_ds_sps = {(str(r.get("dataset", "")), str(r.get("split", ""))) for r in mod_recs}
        vals_by_var: dict[str, float] = {}
        for var in var_order:
            vs = [
                v
                for r in mod_recs
                if r.get("variant") == var
                if (v := finite_float(r, metric)) is not None
            ]
            if vs:
                vals_by_var[label_variant(var)] = float(np.mean(vs))
        ss_vals = [
            v
            for r in s2_test.records
            if r.get("variant") == "static_plus_sal"
            and r.get("sal_source", sal_src) == sal_src
            and (str(r.get("dataset", "")), str(r.get("split", ""))) in mod_ds_sps
            if (v := finite_float(r, metric)) is not None
        ]
        if ss_vals:
            vals_by_var[label_variant("static_plus_sal")] = float(np.mean(ss_vals))
        if s1_cf_test is not None:
            so_vals = [
                v
                for r in s1_cf_test.records
                if r.get("model") == "sal_only_peak1"
                and r.get("condition") == "factual"
                and r.get("sal_source", sal_src) == sal_src
                and (str(r.get("dataset", "")), str(r.get("split", ""))) in mod_ds_sps
                if (v := finite_float(r, metric)) is not None
            ]
            if so_vals:
                vals_by_var[label_method("sal_only_peak1")] = float(np.mean(so_vals))
                added_sal_only = True
        if len(vals_by_var) >= 2:
            panel_data.append((label_method(mod), vals_by_var))

    if not panel_data:
        print("[notice] Skipping fig_s2_ablations_cf: insufficient variants to compare.")
        return []

    ncols = min(len(panel_data), 2)
    nrows = int(math.ceil(len(panel_data) / ncols))
    w, h = pu.figsize("lncs", frac=1.0, aspect=0.52 if ncols == 1 else 0.48)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h * nrows), squeeze=False)
    short_metric = {
        "ortho_rad_5s": "5s ortho (rad)",
        "ortho_rad_mean_all": "Mean ortho (rad)",
        "ortho_rad_1s": "1s ortho (rad)",
    }.get(metric, metric)
    for idx, (ptitle, vals_by_var) in enumerate(panel_data):
        ax = axes[idx // ncols][idx % ncols]
        pu.bar_best(
            ax,
            vals_by_var,
            ours=label_variant("main"),
            better="lower",
            sort=True,
            horizontal=True,
            annotate="all",
            fmt="{:.3f}",
            xlabel=short_metric,
            emphasis_gray=True,
        )
        xmax = max(vals_by_var.values())
        ax.set_xlim(0.0, xmax * 1.24 if xmax > 0 else 1.0)
        ax.set_title(ptitle)

    for j in range(len(panel_data), nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    src_str = f"exp2_fusion/{s2_test.path.name}" + (
        f" + exp1_content_cf/{s1_cf_test.path.name}" if added_sal_only and s1_cf_test is not None else ""
    )
    pu.corner_note(fig, f"Source: {src_str} ({sal_src})")
    return _save_and_close(fig, outdir / "fig_s2_ablations_cf.pdf")


def plot_s2_latency(s2_test: RunBundle, outdir: Path) -> list[Path]:
    """End-to-end online bs=1 latency breakdown against the 200 ms (5 Hz) budget."""
    cand = [
        r
        for r in s2_test.records
        if r.get("variant") in ("main", "pooled", "per_dataset")
        and r.get("base_model") != "static"
        and finite_float(r, "fusion_bs1_ms_p50") is not None
    ]
    if not cand:
        print("[notice] Skipping fig_s2_latency: no bs=1 latency probe metrics found.")
        return []

    # Group by (dataset, split, base_model), preferring primary test splits.
    rows = sorted(
        cand,
        key=lambda r: (
            order_rank(str(r.get("dataset", "")), DATASET_ORDER),
            order_rank(str(r.get("split", "")), SPLIT_ORDER),
            order_rank(str(r.get("base_model", "")), MODEL_ORDER),
        ),
    )

    labels: list[str] = []
    s1_p50: list[float] = []
    fus_p50: list[float] = []
    e2e_p95: list[float | None] = []
    budget: float | None = None

    for r in rows:
        f_p50 = finite_float(r, "fusion_bs1_ms_p50")
        if f_p50 is None:
            continue
        s1_v = finite_float(r, "s1_online_bs1_ms_p50") or 0.0
        labels.append(
            f"{label_dataset(str(r['dataset']))} / {label_split(str(r['split']))}\n{label_method(str(r['base_model']))}"
        )
        s1_p50.append(s1_v)
        fus_p50.append(f_p50)
        e2e_p95.append(finite_float(r, "e2e_online_bs1_ms_p95") or finite_float(r, "fusion_bs1_ms_p95"))
        if budget is None:
            budget = finite_float(r, "realtime_budget_ms")

    if not labels:
        print("[notice] Skipping fig_s2_latency: no plottable latency rows.")
        return []

    y = np.arange(len(labels))
    s1_arr = np.asarray(s1_p50, dtype=np.float64)
    fus_arr = np.asarray(fus_p50, dtype=np.float64)
    tot_arr = s1_arr + fus_arr

    has_s1 = bool(np.any(s1_arr > 0.0))
    fig, ax = plt.subplots(figsize=pu.figsize("lncs", aspect=max(0.38, 0.14 * len(labels) + 0.16)))
    if has_s1:
        ax.barh(y, s1_arr, height=0.62, color=pu.CYCLE[0], label="S1 Zero-Shot (p50)", zorder=3)
        ax.barh(y, fus_arr, left=s1_arr, height=0.62, color=pu.OURS, label="S2 Fusion CPU (p50)", zorder=3)
    else:
        ax.barh(y, fus_arr, height=0.62, color=pu.OURS, label="S2 Fusion CPU (p50)", zorder=3)

    for i, (tot, p95) in enumerate(zip(tot_arr, e2e_p95)):
        txt = f"{tot:.2f} ms" if p95 is None else f"{tot:.2f} (p95: {p95:.2f}) ms"
        ax.annotate(txt, (tot, y[i]), xytext=(3, 0), textcoords="offset points", va="center", ha="left", fontsize=6.5, color=pu.INK)

    max_x = float(np.max(tot_arr))
    budget_note = ""
    if budget is not None:
        if has_s1 and budget <= max_x * 3.0:
            ax.axvline(budget, color=pu.MUTED, ls="--", lw=0.8, zorder=2)
            ax.annotate(
                f"5 Hz budget ({budget:.0f} ms)",
                (budget, 0.98),
                xycoords=("data", "axes fraction"),
                xytext=(-3, -2),
                textcoords="offset points",
                ha="right",
                va="top",
                fontsize=6.5,
                color=pu.MUTED,
            )
            max_x = max(max_x, budget)
        else:
            budget_note = f" | 5 Hz budget: {budget:.0f} ms"

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.0, max_x * 1.32 if max_x > 0 else 1.0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Online bs=1 latency (ms) (lower is better)")
    handles, leg_labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, leg_labels, loc="outside upper center", ncol=min(len(handles), 2))
    pu.corner_note(fig, f"Source: exp2_fusion/{s2_test.path.name}{budget_note}")
    return _save_and_close(fig, outdir / "fig_s2_latency.pdf")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Stage S3 draft figures from on-disk result files.")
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
        help="Output directory for PDF/PNG draft figures (default: <results-dir>/reports/figures).",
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
    outdir = (args.outdir or (results_dir / "reports" / "figures")).expanduser()

    pu.use_style()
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
        written.extend(plot_s0_baselines(runs["s0"], outdir))
    if runs["s1_val"] is not None:
        written.extend(plot_s1_val_grid(runs["s1_val"], runs["s0"], outdir))
    if runs["s1_test"] is not None:
        written.extend(plot_s1_test_frozen(runs["s1_test"], runs["s0"], outdir))
    if runs["s1_cf_val"] is not None:
        written.extend(_plot_content_cf(runs["s1_cf_val"], outdir, "fig_s1_content_cf_val"))
    if runs["s1_cf_test"] is not None:
        written.extend(_plot_content_cf(runs["s1_cf_test"], outdir, "fig_s1_content_cf"))
    if runs["s2_val"] is not None:
        written.extend(plot_s2_val_calibration(runs["s2_val"], runs["s1_val"], runs["s0"], outdir, s1_cf_val=runs["s1_cf_val"]))
    if runs["s2_test"] is not None:
        written.extend(plot_s2_fusion_comparison(runs["s2_test"], runs["s1_test"], runs["s0"], outdir, s1_cf_test=runs["s1_cf_test"]))
        written.extend(plot_s2_ablations_cf(runs["s2_test"], outdir, s1_cf_test=runs["s1_cf_test"]))
        written.extend(plot_s2_latency(runs["s2_test"], outdir))

    print(f"[done] Generated {len(written)} figure files under {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
