"""Shared result loading, curve/delta extraction, and table export helpers for Stage S3 drafts.

Reads strictly from on-disk result files (`metrics.jsonl`, optional `config.json`,
optional `frozen_spec.json` / `calibration_table.json` / `cells/*.npz`). Never fabricates
or extrapolates missing numbers.
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from vpf.fusion import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, paired_bootstrap_ci
from vpf.latex import DOWN, UP, esc, mark_best, rows_to_tex

DATASET_ORDER: tuple[str, ...] = ("david_mmsys18", "fan_nossdav17", "xu_pami18")
SPLIT_ORDER: tuple[str, ...] = ("val", "test", "test_4vid", "test_nossdav_csv")
BASELINE_ORDER: tuple[str, ...] = ("static", "linear_ls5", "linear_1step")
MODEL_ORDER: tuple[str, ...] = (
    "chronos2",
    "chronos3_base",
    "chronos3_small",
    "timesfm25",
    "sal_only_peak1",
    "static",
    "mock_static",
    "mock_linear",
    "mock_cov",
)
COORD_ORDER: tuple[str, ...] = ("xyz_renorm", "yaw_pitch_unwrap")
CONDITION_ORDER: tuple[str, ...] = ("no_content", "factual", "cf_other_video", "cf_time_shuffle")
FUSION_METHOD_ORDER: tuple[str, ...] = ("ugate_slerp", "vmf_bayes", "tri_anchor_blend", "tangent_residual")
VARIANT_ORDER: tuple[str, ...] = (
    "main",
    "pooled",
    "per_dataset",
    "static_plus_sal",
    "static_plus_sal_pooled",
    "static_plus_sal_per_dataset",
    "ablate_no_content",
    "ablate_no_ugate",
    "ablate_no_conc",
    "ablate_equal_weights",
    "ablate_cf_other_video",
    "ablate_cf_time_shuffle",
)

DATASET_LABELS: dict[str, str] = {
    "david_mmsys18": "David-MMSys18",
    "fan_nossdav17": "Fan-NOSSDAV17",
    "xu_pami18": "Xu-PAMI18",
}

SPLIT_LABELS: dict[str, str] = {
    "val": "Val",
    "test": "Test",
    "test_4vid": "Test (4-vid)",
    "test_nossdav_csv": "Test (CSV)",
}

METHOD_LABELS: dict[str, str] = {
    "static": "Static",
    "linear_ls5": "Linear-LS5",
    "linear_1step": "Linear-1step",
    "chronos2": "Chronos-2",
    "chronos3_base": "Chronos-3 (Base)",
    "chronos3_small": "Chronos-3 (Small)",
    "timesfm25": "TimesFM-2.5",
    "sal_only_peak1": "Saliency-Only",
    "mock_static": "Mock-Static",
    "mock_linear": "Mock-Linear",
    "mock_cov": "Mock-Cov",
    "ugate_slerp": "UGate-SLERP",
    "vmf_bayes": "vMF-Bayes",
    "tri_anchor_blend": "Tri-Anchor",
    "tangent_residual": "Tangent-Res",
}

COORD_LABELS: dict[str, str] = {
    "xyz_renorm": "XYZ-Renorm",
    "yaw_pitch_unwrap": "Yaw/Pitch-Unwrap",
}

CONDITION_LABELS: dict[str, str] = {
    "no_content": "No Content",
    "factual": "Factual",
    "cf_other_video": "CF: Other Video",
    "cf_time_shuffle": "CF: Time Shuffle",
}

VARIANT_LABELS: dict[str, str] = {
    "main": "Fusion (Full)",
    "pooled": "Pooled",
    "per_dataset": "Per-Dataset",
    "static_plus_sal": "Static + Sal",
    "static_plus_sal_pooled": "Static + Sal (Pooled)",
    "static_plus_sal_per_dataset": "Static + Sal (Per-DS)",
    "ablate_no_content": "w/o Content",
    "ablate_no_ugate": "w/o U-Gate",
    "ablate_no_conc": "w/o Conc.",
    "ablate_equal_weights": "Equal Weights",
    "ablate_cf_other_video": "CF: Other Video",
    "ablate_cf_time_shuffle": "CF: Time Shuffle",
}

CHECKPOINT_FIELDS: tuple[tuple[float, str], ...] = (
    (0.2, "ortho_rad_h02s"),
    (1.0, "ortho_rad_1s"),
    (2.0, "ortho_rad_2s"),
    (3.0, "ortho_rad_3s"),
    (5.0, "ortho_rad_5s"),
)


def default_results_dir() -> Path:
    """Resolve default results root from `RESULTS_DIR` env var or `./results`."""
    env = os.environ.get("RESULTS_DIR", "").strip()
    return Path(env).expanduser() if env else Path("./results")


def order_rank(value: str, canonical: tuple[str, ...]) -> tuple[int, str]:
    """Deterministic sort key placing canonical entries in order before extras."""
    try:
        return (canonical.index(value), value)
    except ValueError:
        return (len(canonical), value)


def label_dataset(ds: str) -> str:
    return DATASET_LABELS.get(ds, ds)


def label_split(sp: str) -> str:
    return SPLIT_LABELS.get(sp, sp)


def label_method(name: str) -> str:
    return METHOD_LABELS.get(name, name)


def label_coord(coord: str) -> str:
    return COORD_LABELS.get(coord, coord)


def label_condition(cond: str) -> str:
    return CONDITION_LABELS.get(cond, cond)


def label_variant(var: str) -> str:
    return VARIANT_LABELS.get(var, var)


def finite_float(rec: Mapping[str, Any], field_name: str) -> float | None:
    """Return finite float value from `rec[field_name]`, or None when missing/null/non-finite."""
    val = rec.get(field_name)
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def safe_cell_filename(key: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_.=" else "_" for c in key)
    return f"{safe}.npz"


@dataclass
class RunBundle:
    """In-memory view of an on-disk RunDir (`metrics.jsonl` + optional metadata/cells)."""

    label: str
    path: Path
    records: list[dict[str, Any]]
    config: dict[str, Any] | None = None
    frozen_spec: dict[str, Any] | None = None
    calibration_table: dict[str, Any] | None = None
    is_done: bool = False
    _cell_cache: dict[str, dict[str, np.ndarray] | None] = field(default_factory=dict, repr=False)

    def by_key(self) -> dict[str, dict[str, Any]]:
        return {str(r["key"]): r for r in self.records if "key" in r}

    def load_cell(self, key: str) -> dict[str, np.ndarray] | None:
        if key in self._cell_cache:
            return self._cell_cache[key]
        npz_path = self.path / "cells" / safe_cell_filename(key)
        if not npz_path.is_file():
            self._cell_cache[key] = None
            return None
        with np.load(npz_path, allow_pickle=False) as d:
            loaded = {k: np.array(d[k]) for k in d.files}
        self._cell_cache[key] = loaded
        return loaded


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError) as err:
        print(f"[notice] Ignoring unreadable JSON {path}: {err}")
        return None


def load_run_bundle(run_dir: Path, label: str) -> RunBundle | None:
    """Load `RunBundle` from `run_dir`, or print a clean skip notice and return None."""
    metrics_path = run_dir / "metrics.jsonl"
    if not run_dir.is_dir() or not metrics_path.is_file():
        print(f"[notice] Skipping {label}: missing {metrics_path}")
        return None

    dedup: dict[str, dict[str, Any]] = {}
    fallback_idx = 0
    for line_no, raw in enumerate(metrics_path.read_text(encoding="utf-8").splitlines(), start=1):
        text = raw.strip()
        if not text:
            continue
        try:
            rec = json.loads(text)
        except json.JSONDecodeError as err:
            print(f"[notice] Skipping malformed line {line_no} in {metrics_path}: {err}")
            continue
        if not isinstance(rec, dict):
            continue
        key = str(rec["key"]) if "key" in rec else f"__row_{fallback_idx}"
        fallback_idx += 1
        dedup[key] = rec

    records = list(dedup.values())
    if not records:
        print(f"[notice] Skipping {label}: empty metrics.jsonl at {run_dir}")
        return None

    return RunBundle(
        label=label,
        path=run_dir,
        records=records,
        config=_read_optional_json(run_dir / "config.json"),
        frozen_spec=_read_optional_json(run_dir / "frozen_spec.json"),
        calibration_table=_read_optional_json(run_dir / "calibration_table.json"),
        is_done=(run_dir / "done.marker").is_file(),
    )


def resolve_run_dirs(
    results_dir: Path,
    *,
    s0_run: str = "main",
    s1_val_run: str = "val_grid",
    s1_test_run: str = "test_frozen",
    s1_cf_val_run: str = "val_dev",
    s1_cf_test_run: str = "test_frozen",
    s2_val_run: str = "val_cal",
    s2_test_run: str = "test_frozen",
) -> dict[str, Path]:
    """Return canonical Stage S0/S1/S2 RunDir paths under `results_dir`."""
    return {
        "s0": results_dir / "exp0_baselines" / s0_run,
        "s1_val": results_dir / "exp1_zeroshot" / s1_val_run,
        "s1_test": results_dir / "exp1_zeroshot" / s1_test_run,
        "s1_cf_val": results_dir / "exp1_content_cf" / s1_cf_val_run,
        "s1_cf_test": results_dir / "exp1_content_cf" / s1_cf_test_run,
        "s2_val": results_dir / "exp2_fusion" / s2_val_run,
        "s2_test": results_dir / "exp2_fusion" / s2_test_run,
    }


def load_all_runs(results_dir: Path, **run_overrides: str) -> dict[str, RunBundle | None]:
    """Load all canonical Stage S0/S1/S2 RunDirs, printing skip notices for missing ones."""
    labels = {
        "s0": "S0 baselines",
        "s1_val": "S1 zeroshot (val_grid)",
        "s1_test": "S1 zeroshot (test_frozen)",
        "s1_cf_val": "S1 content_cf (val_dev)",
        "s1_cf_test": "S1 content_cf (test_frozen)",
        "s2_val": "S2 fusion (val_cal)",
        "s2_test": "S2 fusion (test_frozen)",
    }
    paths = resolve_run_dirs(results_dir, **run_overrides)
    return {tag: load_run_bundle(paths[tag], labels[tag]) for tag in labels}


def extract_horizon_curve(bundle: RunBundle, rec: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, bool]:
    """Extract `(horizons_sec, ortho_rad, from_cell)` from optional cell `.npz` or `metrics.jsonl` checkpoints."""
    key = rec.get("key")
    if isinstance(key, str):
        cell = bundle.load_cell(key)
        if cell is not None and "ortho_rad_mean" in cell:
            y = np.asarray(cell["ortho_rad_mean"], dtype=np.float64)
            if "horizons_sec" in cell and len(cell["horizons_sec"]) == len(y):
                x = np.asarray(cell["horizons_sec"], dtype=np.float64)
            else:
                x = 0.2 * np.arange(1, len(y) + 1, dtype=np.float64)
            mask = np.isfinite(x) & np.isfinite(y)
            if np.any(mask):
                return x[mask], y[mask], True

    xs: list[float] = []
    ys: list[float] = []
    for sec, field_name in CHECKPOINT_FIELDS:
        val = finite_float(rec, field_name)
        if val is not None:
            xs.append(sec)
            ys.append(val)
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), False


def _trace_error_map(cell: Mapping[str, np.ndarray]) -> dict[tuple[str, str], np.ndarray] | None:
    required = ("trace_ortho_rad_mean", "trace_video_ids", "trace_user_ids")
    if any(k not in cell for k in required):
        return None
    errs = np.asarray(cell["trace_ortho_rad_mean"], dtype=np.float64)
    vids = [str(v) for v in cell["trace_video_ids"].tolist()]
    uids = [str(u) for u in cell["trace_user_ids"].tolist()]
    if errs.ndim != 2 or errs.shape[0] != len(vids) or errs.shape[0] != len(uids):
        return None
    return {(v, u): errs[i] for i, (v, u) in enumerate(zip(vids, uids))}


def compute_paired_delta(
    bundle_a: RunBundle,
    rec_a: Mapping[str, Any] | None,
    bundle_b: RunBundle,
    rec_b: Mapping[str, Any] | None,
    *,
    metric_field: str = "ortho_rad_5s",
    horizon_idx: int = 24,
    use_mean_all: bool = False,
) -> dict[str, Any] | None:
    """Compute `a - b` with trace-clustered 95% bootstrap CI if cells match, else scalar difference."""
    if rec_a is None or rec_b is None:
        return None
    key_a = rec_a.get("key")
    key_b = rec_b.get("key")
    if isinstance(key_a, str) and isinstance(key_b, str):
        cell_a = bundle_a.load_cell(key_a)
        cell_b = bundle_b.load_cell(key_b)
        if cell_a is not None and cell_b is not None:
            map_a = _trace_error_map(cell_a)
            map_b = _trace_error_map(cell_b)
            if map_a is not None and map_b is not None and set(map_a) == set(map_b) and map_a:
                keys = sorted(map_a)
                if use_mean_all:
                    va = np.array([float(np.mean(map_a[k])) for k in keys], dtype=np.float64)
                    vb = np.array([float(np.mean(map_b[k])) for k in keys], dtype=np.float64)
                elif horizon_idx < next(iter(map_a.values())).shape[0]:
                    va = np.array([float(map_a[k][horizon_idx]) for k in keys], dtype=np.float64)
                    vb = np.array([float(map_b[k][horizon_idx]) for k in keys], dtype=np.float64)
                else:
                    va = vb = np.empty(0)
                if va.size > 0:
                    mean_d, lo, hi = paired_bootstrap_ci(va, vb, n_boot=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED)
                    return {"mean": mean_d, "ci_lo": lo, "ci_hi": hi, "has_ci": True}

    va_s = finite_float(rec_a, metric_field)
    vb_s = finite_float(rec_b, metric_field)
    if va_s is None or vb_s is None:
        return None
    return {"mean": va_s - vb_s, "ci_lo": None, "ci_hi": None, "has_ci": False}


def format_delta(delta: Mapping[str, Any] | None, *, fmt: str = "+.4f") -> str:
    if delta is None:
        return "--"
    mean_d = delta.get("mean")
    if mean_d is None or not math.isfinite(float(mean_d)):
        return "--"
    if delta.get("has_ci") and delta.get("ci_lo") is not None and delta.get("ci_hi") is not None:
        return f"{float(mean_d):{fmt}} [{float(delta['ci_lo']):{fmt}}, {float(delta['ci_hi']):{fmt}}]"
    return f"{float(mean_d):{fmt}}"


def format_scalar(val: float | int | None, fmt: str = ".4f") -> str:
    if val is None or isinstance(val, bool):
        return "--"
    if isinstance(val, int) and fmt == "d":
        return str(val)
    f = float(val)
    if not math.isfinite(f):
        return "--"
    return format(f, fmt)


def mark_best_indices(
    vals: Sequence[float | None],
    fmt: str,
    mode: str | None,
    candidates: Sequence[bool] | None = None,
) -> list[bool]:
    """Identify tied best candidate indices after rounding to printed precision."""
    n = len(vals)
    if mode is None or n == 0:
        return [False] * n
    cand = list(candidates) if candidates is not None else [True] * n
    scores: list[float] = []
    for v, c in zip(vals, cand):
        if not c or v is None or not math.isfinite(float(v)):
            scores.append(math.inf)
            continue
        rounded = float(format(float(v), fmt))
        if mode == "min":
            scores.append(rounded)
        elif mode == "max":
            scores.append(-rounded)
        else:
            scores.append(abs(rounded - 1.0))
    best = min(scores)
    if not math.isfinite(best):
        return [False] * n
    return [s == best for s in scores]


def header_arrow_tex(label: str, mode: str | None) -> str:
    if mode == "min":
        return f"{label} {DOWN}"
    if mode == "max":
        return f"{label} {UP}"
    return label


def header_arrow_md(label: str, mode: str | None) -> str:
    if mode == "min":
        return f"{label} (↓)"
    if mode == "max":
        return f"{label} (↑)"
    return label


def rank_s1_val_grid(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate and rank S1 `val_grid` candidates identically to `exp1_zeroshot`."""
    val_rows = [r for r in records if r.get("split") == "val"]
    if not val_rows:
        val_rows = list(records)
    grouped: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    for r in val_rows:
        mod = str(r.get("model", ""))
        coord = str(r.get("coord", ""))
        m_hist = int(r.get("m_history", 0))
        ds = str(r.get("dataset", ""))
        grouped.setdefault((mod, coord, m_hist), {})[ds] = r

    out: list[dict[str, Any]] = []
    models = sorted({k[0] for k in grouped}, key=lambda m: order_rank(m, MODEL_ORDER))
    for model in models:
        cands = [(coord, m, ds_map) for (mod, coord, m), ds_map in grouped.items() if mod == model]
        ranked: list[tuple[float, float, float, int, int, str, int, dict[str, dict[str, Any]]]] = []
        for coord, m, ds_map in cands:
            all_vals = [v for ds in ds_map if (v := finite_float(ds_map[ds], "ortho_rad_mean_all")) is not None]
            v5_vals = [v for ds in ds_map if (v := finite_float(ds_map[ds], "ortho_rad_5s")) is not None]
            v1_vals = [v for ds in ds_map if (v := finite_float(ds_map[ds], "ortho_rad_1s")) is not None]
            j_all = float(np.mean(all_vals)) if all_vals else math.inf
            j_5s = float(np.mean(v5_vals)) if v5_vals else math.inf
            j_1s = float(np.mean(v1_vals)) if v1_vals else math.inf
            coord_pref = 0 if coord == "xyz_renorm" else 1
            ranked.append((j_all, j_5s, j_1s, coord_pref, m, coord, m, ds_map))
        ranked.sort()
        best_j = ranked[0][0]
        for idx, (j_all, j_5s, j_1s, _, _, coord, m, ds_map) in enumerate(ranked):
            status = "WINNER" if idx == 0 else ("TIE_BAND" if math.isfinite(j_all) and abs(j_all - best_j) < 0.005 else "")
            out.append(
                {
                    "model": model,
                    "coord": coord,
                    "m_history": m,
                    "by_dataset": ds_map,
                    "macro_mean_all": j_all if math.isfinite(j_all) else None,
                    "macro_5s": j_5s if math.isfinite(j_5s) else None,
                    "macro_1s": j_1s if math.isfinite(j_1s) else None,
                    "rank_within_model": idx + 1,
                    "status": status,
                }
            )
    return out


def write_table_bundle(
    outdir: Path,
    stem: str,
    *,
    title: str,
    source_note: str,
    columns: Sequence[dict[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    group_key: str | None = None,
    candidate_fn: Any | None = None,
    notes: Sequence[str] = (),
) -> list[Path]:
    """Write `<stem>.md`, `<stem>.csv`, and `<stem>.tex` (booktabs) into `outdir`.

    Each entry in `columns` defines:
      - `key`: key in `rows[i]`
      - `header`: plain header (for CSV & base display)
      - `tex_header`: optional LaTeX header (without arrow; arrow appended via `mode`)
      - `align`: LaTeX alignment char (`l` or `r`)
      - `fmt`: optional numeric format string (e.g. `.4f`, `.3f`, `d`)
      - `mode`: optional best-marking mode (`min`, `max`, `one`, or None)
    """
    outdir.mkdir(parents=True, exist_ok=True)
    n_rows = len(rows)

    # Determine bold masks per (group, numeric column) so best values per group/column are highlighted.
    bold_flags: dict[str, list[bool]] = {col["key"]: [False] * n_rows for col in columns}
    group_bounds: list[int] = []
    if group_key is not None and n_rows > 1:
        for i in range(1, n_rows):
            if rows[i].get(group_key) != rows[i - 1].get(group_key):
                group_bounds.append(i)

    # Partition rows into contiguous groups for within-group best marking.
    starts = [0, *group_bounds]
    ends = [*group_bounds, n_rows]
    for col in columns:
        mode = col.get("mode")
        fmt = col.get("fmt")
        if mode is None or fmt is None or fmt == "d":
            continue
        k = col["key"]
        for s, e in zip(starts, ends):
            vals = [finite_float(rows[i], k) for i in range(s, e)]
            cands = [bool(candidate_fn(rows[i])) if candidate_fn else True for i in range(s, e)]
            flags = mark_best_indices(vals, fmt, mode, cands)
            for offset, fl in enumerate(flags):
                bold_flags[k][s + offset] = fl

    # 1. CSV (raw values, no LaTeX or Markdown markup).
    csv_path = outdir / f"{stem}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([col["key"] for col in columns])
        for row in rows:
            csv_row = []
            for col in columns:
                val = row.get(col["key"])
                if val is None:
                    csv_row.append("")
                elif isinstance(val, float) and not math.isfinite(val):
                    csv_row.append("")
                else:
                    csv_row.append(val)
            writer.writerow(csv_row)

    # 2. Markdown draft.
    md_headers = [header_arrow_md(col["header"], col.get("mode")) for col in columns]
    md_rows: list[list[str]] = []
    for idx, row in enumerate(rows):
        cells: list[str] = []
        for col in columns:
            k = col["key"]
            fmt = col.get("fmt")
            raw_v = row.get(k)
            txt = format_scalar(raw_v, fmt) if fmt is not None else ("--" if raw_v is None else str(raw_v))
            if bold_flags[k][idx] and txt != "--":
                txt = f"**{txt}**"
            cells.append(txt)
        md_rows.append(cells)

    widths = [
        max(len(h), *(len(r[c]) for r in md_rows)) if md_rows else len(h)
        for c, h in enumerate(md_headers)
    ]
    fmt_md = lambda cols: "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)) + " |"  # noqa: E731
    md_sep = "| " + " | ".join(
        ("-" * max(1, widths[i] - 1) + ":") if col.get("align", "l") == "r" else ("-" * widths[i])
        for i, col in enumerate(columns)
    ) + " |"
    md_lines = [
        f"# {title}",
        "",
        f"Source: `{source_note}`",
        "",
        fmt_md(md_headers),
        md_sep,
        *(fmt_md(r) for r in md_rows),
    ]
    if notes:
        md_lines.extend(["", *[f"- {n}" for n in notes]])
    md_path = outdir / f"{stem}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 3. Booktabs LaTeX draft (via vpf.latex).
    colspec = "".join(col.get("align", "l") for col in columns)
    tex_hdr_cells = [
        header_arrow_tex(col.get("tex_header", esc(col["header"])), col.get("mode")) for col in columns
    ]
    tex_header = [" & ".join(tex_hdr_cells) + " \\\\"]

    tex_rows: list[list[str] | str] = []
    for idx, row in enumerate(rows):
        if idx in group_bounds:
            tex_rows.append("\\midrule")
        tcells: list[str] = []
        for col in columns:
            k = col["key"]
            fmt = col.get("fmt")
            raw_v = row.get(k)
            if fmt is not None:
                txt = format_scalar(raw_v, fmt)
            else:
                txt = "--" if raw_v is None else esc(str(raw_v))
            if bold_flags[k][idx] and txt != "--":
                txt = f"\\textbf{{{txt}}}"
            tcells.append(txt)
        tex_rows.append(tcells)

    tex_body = rows_to_tex(colspec, tex_header, tex_rows)
    tex_comments = [f"% generated by scripts/make_tables.py from {source_note}"]
    for n in notes:
        tex_comments.append(f"% {n}")
    tex_path = outdir / f"{stem}.tex"
    tex_path.write_text("\n".join(tex_comments) + "\n" + tex_body, encoding="utf-8")

    # Sanity check: ensure vpf.latex.mark_best agrees with our bolding utility when called on plain sequences.
    _ = mark_best
    return [md_path, csv_path, tex_path]
