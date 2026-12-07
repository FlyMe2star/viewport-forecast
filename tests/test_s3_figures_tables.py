"""Pure-CPU tests for Stage S3 draft figures, tables, docs, and Colab Stage 3 cell."""

from __future__ import annotations

import ast
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vpf.io_utils import REPO_ROOT

MAKE_FIGURES = REPO_ROOT / "scripts" / "make_figures.py"
MAKE_TABLES = REPO_ROOT / "scripts" / "make_tables.py"


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def _write_cell(run_dir: Path, key: str, ortho_curve: np.ndarray, trace_mat: np.ndarray) -> None:
    cells_dir = run_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_.=" else "_" for c in key)
    n_traces = trace_mat.shape[0]
    np.savez_compressed(
        cells_dir / f"{safe}.npz",
        horizons_sec=0.2 * np.arange(1, len(ortho_curve) + 1, dtype=np.float64),
        ortho_rad_mean=np.asarray(ortho_curve, dtype=np.float64),
        trace_ortho_rad_mean=np.asarray(trace_mat, dtype=np.float32),
        trace_video_ids=np.asarray([f"vid{i // 2}" for i in range(n_traces)], dtype=str),
        trace_user_ids=np.asarray([f"usr{i % 2}" for i in range(n_traces)], dtype=str),
    )


def _metric_row(
    *,
    base: float,
    h02s_factor: float = 0.25,
    fov5s: float = 0.55,
    tile5s: float = 0.65,
) -> dict[str, float]:
    return {
        "ortho_rad_h02s": round(base * h02s_factor, 4),
        "ortho_rad_1s": round(base * 0.45, 4),
        "ortho_rad_2s": round(base * 0.65, 4),
        "ortho_rad_3s": round(base * 0.82, 4),
        "ortho_rad_5s": round(base, 4),
        "ortho_rad_mean_all": round(base * 0.68, 4),
        "fov_iou_1s": round(min(0.95, fov5s + 0.20), 4),
        "fov_iou_3s": round(min(0.95, fov5s + 0.08), 4),
        "fov_iou_5s": round(fov5s, 4),
        "tile_hit_1s": round(min(0.98, tile5s + 0.15), 4),
        "tile_hit_3s": round(min(0.98, tile5s + 0.06), 4),
        "tile_hit_5s": round(tile5s, 4),
    }


def _populate_synthetic_s0(res_dir: Path, run_name: str = "main") -> None:
    rows: list[dict] = []
    for ds, offset in (("david_mmsys18", 0.0), ("fan_nossdav17", -0.25)):
        for sp in ("val", "test"):
            for b, base in (("static", 1.10 + offset), ("linear_ls5", 1.18 + offset), ("linear_1step", 1.25 + offset)):
                rows.append(
                    {
                        "key": f"{ds}__{sp}__{b}",
                        "dataset": ds,
                        "split": sp,
                        "baseline": b,
                        "n_traces": 10,
                        "n_origins": 120,
                        **_metric_row(base=base, h02s_factor=0.18 if b == "linear_ls5" else 0.25),
                    }
                )
    _write_jsonl(res_dir / "exp0_baselines" / run_name / "metrics.jsonl", rows)


def _populate_synthetic_s1(res_dir: Path) -> None:
    val_rows: list[dict] = []
    for ds, offset in (("david_mmsys18", 0.0), ("fan_nossdav17", -0.25)):
        for mod, m_shift in (("chronos2", 0.0), ("chronos3_base", 0.03)):
            for coord, c_shift in (("xyz_renorm", 0.0), ("yaw_pitch_unwrap", 0.05)):
                for m_hist, h_shift in ((5, 0.06), (15, 0.02), (30, 0.0)):
                    base = 0.95 + offset + m_shift + c_shift + h_shift
                    val_rows.append(
                        {
                            "key": f"{ds}__val__{mod}__{coord}__m{m_hist}",
                            "dataset": ds,
                            "split": "val",
                            "model": mod,
                            "coord": coord,
                            "m_history": m_hist,
                            "n_traces": 10,
                            "n_origins": 120,
                            "pred_spread_rad_5s": 0.42,
                            "latency_ms_per_origin": 0.85,
                            **_metric_row(base=base),
                        }
                    )
    _write_jsonl(res_dir / "exp1_zeroshot" / "val_grid" / "metrics.jsonl", val_rows)

    test_rows: list[dict] = []
    for ds, sp, offset in (
        ("david_mmsys18", "test", 0.0),
        ("david_mmsys18", "test_4vid", -0.02),
        ("fan_nossdav17", "test", -0.25),
    ):
        for mod, m_shift, lat_p50 in (("chronos2", 0.0, 14.5), ("chronos3_base", 0.03, 21.2)):
            for m_hist, h_shift in ((30, 0.0), (5, 0.05)):
                base = 0.96 + offset + m_shift + h_shift
                test_rows.append(
                    {
                        "key": f"{ds}__{sp}__{mod}__xyz_renorm__m{m_hist}",
                        "dataset": ds,
                        "split": sp,
                        "model": mod,
                        "coord": "xyz_renorm",
                        "m_history": m_hist,
                        "n_traces": 10,
                        "n_origins": 120,
                        "pred_spread_rad_5s": 0.44,
                        "latency_ms_per_origin": 0.92,
                        "online_bs1_ms_p50": lat_p50,
                        "online_bs1_ms_p95": lat_p50 + 4.1,
                        **_metric_row(base=base),
                    }
                )
    _write_jsonl(res_dir / "exp1_zeroshot" / "test_frozen" / "metrics.jsonl", test_rows)


def _populate_synthetic_s1_cf(res_dir: Path) -> None:
    for run_name, splits, covs in (
        ("val_dev", ("val",), ("peak1", "res_peak1")),
        ("test_frozen", ("test", "test_4vid"), ("peak1",)),
    ):
        rows: list[dict] = []
        for ds, offset in (("david_mmsys18", 0.0), ("fan_nossdav17", -0.25)):
            for sp in splits:
                if ds == "fan_nossdav17" and sp == "test_4vid":
                    continue
                for mod, m_shift in (("chronos2", 0.0), ("chronos3_base", 0.03)):
                    rows.append(
                        {
                            "key": f"{ds}__{sp}__{mod}__gt_sal__none__no_content",
                            "dataset": ds,
                            "split": sp,
                            "model": mod,
                            "sal_source": "gt_sal",
                            "cov_repr": "none",
                            "condition": "no_content",
                            **_metric_row(base=0.96 + offset + m_shift),
                        }
                    )
                    for cov in covs:
                        for cond, c_delta in (
                            ("factual", -0.04),
                            ("cf_other_video", 0.03),
                            ("cf_time_shuffle", 0.01),
                        ):
                            rows.append(
                                {
                                    "key": f"{ds}__{sp}__{mod}__gt_sal__{cov}__{cond}",
                                    "dataset": ds,
                                    "split": sp,
                                    "model": mod,
                                    "sal_source": "gt_sal",
                                    "cov_repr": cov,
                                    "condition": cond,
                                    **_metric_row(base=0.96 + offset + m_shift + c_delta),
                                }
                            )
                rows.append(
                    {
                        "key": f"{ds}__{sp}__sal_only_peak1__gt_sal__peak1__factual",
                        "dataset": ds,
                        "split": sp,
                        "model": "sal_only_peak1",
                        "sal_source": "gt_sal",
                        "cov_repr": "peak1",
                        "condition": "factual",
                        **_metric_row(base=1.05 + offset),
                    }
                )
        _write_jsonl(res_dir / "exp1_content_cf" / run_name / "metrics.jsonl", rows)


def _populate_synthetic_s2(res_dir: Path) -> None:
    val_rows: list[dict] = []
    for ds, offset in (("david_mmsys18", 0.0), ("fan_nossdav17", -0.25)):
        for mod, m_shift in (("chronos2", 0.0), ("chronos3_base", 0.02)):
            for fm, f_shift in (
                ("ugate_slerp", -0.09),
                ("vmf_bayes", -0.07),
                ("tri_anchor_blend", -0.06),
                ("tangent_residual", -0.05),
            ):
                for scope in ("pooled", "per_dataset"):
                    val_rows.append(
                        {
                            "key": f"{ds}__val__{mod}__gt_sal__{fm}__{scope}",
                            "dataset": ds,
                            "split": "val",
                            "base_model": mod,
                            "coord": "xyz_renorm",
                            "m_history": 30,
                            "sal_source": "gt_sal",
                            "fusion_method": fm,
                            "variant": scope,
                            "cal_scope": scope,
                            "params": {"alpha": 0.6, "tau": 0.25} if fm == "ugate_slerp" else {"w": 0.5},
                            **_metric_row(base=0.95 + offset + m_shift + f_shift),
                        }
                    )
        val_rows.append(
            {
                "key": f"{ds}__val__static__gt_sal__ugate_slerp__static_plus_sal_pooled",
                "dataset": ds,
                "split": "val",
                "base_model": "static",
                "coord": "xyz_renorm",
                "m_history": 30,
                "sal_source": "gt_sal",
                "fusion_method": "ugate_slerp",
                "variant": "static_plus_sal_pooled",
                "cal_scope": "pooled",
                "params": {"alpha": 0.5, "tau": 0.5},
                **_metric_row(base=1.02 + offset),
            }
        )
    val_dir = res_dir / "exp2_fusion" / "val_cal"
    _write_jsonl(val_dir / "metrics.jsonl", val_rows)
    (val_dir / "frozen_spec.json").write_text(
        json.dumps(
            {
                "val_gate_verdict": "PASS_TO_FREEZE",
                "fusion_method": "ugate_slerp",
                "cal_scope": "pooled",
            }
        ),
        encoding="utf-8",
    )

    test_rows: list[dict] = []
    variants = (
        ("main", -0.10),
        ("ablate_no_content", 0.0),
        ("ablate_no_ugate", -0.05),
        ("ablate_no_conc", -0.06),
        ("ablate_equal_weights", -0.04),
        ("ablate_cf_other_video", 0.04),
        ("ablate_cf_time_shuffle", 0.01),
    )
    for ds, sp, offset in (
        ("david_mmsys18", "test", 0.0),
        ("david_mmsys18", "test_4vid", -0.02),
        ("fan_nossdav17", "test", -0.25),
    ):
        for mod, m_shift, s1_p50 in (("chronos2", 0.0, 14.5), ("chronos3_base", 0.03, 21.2)):
            s1_pk = f"{ds}__{sp}__{mod}__xyz_renorm__m30"
            for var, v_delta in variants:
                fus_p50 = 0.08 if var == "main" else None
                fus_p95 = 0.14 if var == "main" else None
                test_rows.append(
                    {
                        "key": f"{ds}__{sp}__{mod}__gt_sal__ugate_slerp__{var}",
                        "dataset": ds,
                        "split": sp,
                        "base_model": mod,
                        "coord": "xyz_renorm",
                        "m_history": 30,
                        "sal_source": "gt_sal",
                        "fusion_method": "ugate_slerp",
                        "variant": var,
                        "cal_scope": "pooled",
                        "s1_parent_key": s1_pk,
                        "fusion_bs1_ms_p50": fus_p50,
                        "fusion_bs1_ms_p95": fus_p95,
                        "s1_online_bs1_ms_p50": s1_p50 if var == "main" else None,
                        "s1_online_bs1_ms_p95": (s1_p50 + 4.1) if var == "main" else None,
                        "e2e_online_bs1_ms_p50": (s1_p50 + 0.08) if var == "main" else None,
                        "e2e_online_bs1_ms_p95": (s1_p50 + 4.24) if var == "main" else None,
                        "fusion_overhead_pct": round(100.0 * 0.08 / (s1_p50 + 0.08), 4) if var == "main" else None,
                        "meets_5hz_realtime": True if var == "main" else None,
                        "realtime_budget_ms": 200.0,
                        "latency_ms_per_origin": 0.012,
                        **_metric_row(base=0.96 + offset + m_shift + v_delta),
                    }
                )
        test_rows.append(
            {
                "key": f"{ds}__{sp}__static__gt_sal__ugate_slerp__static_plus_sal",
                "dataset": ds,
                "split": sp,
                "base_model": "static",
                "coord": "xyz_renorm",
                "m_history": 30,
                "sal_source": "gt_sal",
                "fusion_method": "ugate_slerp",
                "variant": "static_plus_sal",
                "cal_scope": "pooled",
                "s1_parent_key": None,
                "fusion_bs1_ms_p50": 0.07,
                "fusion_bs1_ms_p95": 0.12,
                "s1_online_bs1_ms_p50": None,
                "s1_online_bs1_ms_p95": None,
                "e2e_online_bs1_ms_p50": None,
                "e2e_online_bs1_ms_p95": None,
                "fusion_overhead_pct": None,
                "meets_5hz_realtime": None,
                "realtime_budget_ms": 200.0,
                "latency_ms_per_origin": 0.011,
                **_metric_row(base=1.01 + offset),
            }
        )
    _write_jsonl(res_dir / "exp2_fusion" / "test_frozen" / "metrics.jsonl", test_rows)


def test_missing_runs_skip_cleanly_with_notices(tmp_path: Path):
    empty_res = tmp_path / "results"
    empty_res.mkdir()
    fig_out = tmp_path / "figs"
    tbl_out = tmp_path / "tables"

    env_clean = {k: v for k, v in os.environ.items() if k != "RESULTS_DIR"}
    # Default ./results when RESULTS_DIR unset (cwd=tmp_path)
    r_fig = subprocess.run(
        [sys.executable, str(MAKE_FIGURES), "--outdir", str(fig_out)],
        cwd=tmp_path,
        env=env_clean,
        check=True,
        capture_output=True,
        text=True,
    )
    r_tbl = subprocess.run(
        [sys.executable, str(MAKE_TABLES), "--outdir", str(tbl_out)],
        cwd=tmp_path,
        env=env_clean,
        check=True,
        capture_output=True,
        text=True,
    )
    for out_text in (r_fig.stdout, r_tbl.stdout):
        assert "[notice] Skipping S0 baselines" in out_text
        assert "[notice] Skipping S1 zeroshot (val_grid)" in out_text
        assert "[notice] Skipping S1 zeroshot (test_frozen)" in out_text
        assert "[notice] Skipping S1 content_cf (val_dev)" in out_text
        assert "[notice] Skipping S1 content_cf (test_frozen)" in out_text
        assert "[notice] Skipping S2 fusion (val_cal)" in out_text
        assert "[notice] Skipping S2 fusion (test_frozen)" in out_text
    assert list(fig_out.glob("*")) == []
    assert list(tbl_out.glob("*")) == []


def test_partial_runs_metrics_jsonl_only_and_env_results_dir(tmp_path: Path):
    res_dir = tmp_path / "env_results"
    _populate_synthetic_s0(res_dir)
    _populate_synthetic_s1(res_dir)
    # Delete S1 test_frozen so only S0 and S1 val_grid exist.
    (res_dir / "exp1_zeroshot" / "test_frozen" / "metrics.jsonl").unlink()

    out_dir = tmp_path / "out"
    env = dict(os.environ)
    env["RESULTS_DIR"] = str(res_dir)

    r_fig = subprocess.run(
        [sys.executable, str(MAKE_FIGURES), "--outdir", str(out_dir)],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    r_tbl = subprocess.run(
        [sys.executable, str(MAKE_TABLES), "--outdir", str(out_dir)],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "[notice] Skipping S1 zeroshot (test_frozen)" in r_fig.stdout
    assert "[notice] Skipping S2 fusion (test_frozen)" in r_tbl.stdout

    for stem in ("fig_s0_baselines", "fig_s1_val_grid"):
        assert (out_dir / f"{stem}.pdf").stat().st_size > 1000
        assert (out_dir / f"{stem}.png").stat().st_size > 1000
    assert not (out_dir / "fig_s1_test_frozen.pdf").exists()
    assert not (out_dir / "fig_s2_fusion_comparison.pdf").exists()

    for stem in ("table_s0_baselines", "table_s1_val_grid"):
        for ext in ("md", "csv", "tex"):
            assert (out_dir / f"{stem}.{ext}").stat().st_size > 50
    assert not (out_dir / "table_s1_test_frozen.tex").exists()

    # Exact fixture value preservation + booktabs check (no vertical bars).
    tex = (out_dir / "table_s0_baselines.tex").read_text(encoding="utf-8")
    assert "\\toprule" in tex and "\\midrule" in tex and "\\bottomrule" in tex
    assert "|" not in tex.splitlines()[1]  # colspec has no vertical rules
    assert "1.1000" in tex

    with (out_dir / "table_s0_baselines.csv").open(encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 12  # 2 datasets x 2 splits x 3 baselines
    assert csv_rows[0]["ortho_rad_5s"] == "1.1" or float(csv_rows[0]["ortho_rad_5s"]) == pytest.approx(1.1)


def test_full_s0_s1_s2_synthetic_without_cells(tmp_path: Path):
    res_dir = tmp_path / "results"
    _populate_synthetic_s0(res_dir)
    _populate_synthetic_s1(res_dir)
    _populate_synthetic_s1_cf(res_dir)
    _populate_synthetic_s2(res_dir)

    fig_out = tmp_path / "figs"
    tbl_out = tmp_path / "tables"

    subprocess.run(
        [sys.executable, str(MAKE_FIGURES), "--results-dir", str(res_dir), "--outdir", str(fig_out)],
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(MAKE_TABLES), "--results-dir", str(res_dir), "--outdir", str(tbl_out)],
        cwd=REPO_ROOT,
        check=True,
    )

    expected_figs = (
        "fig_s0_baselines",
        "fig_s1_val_grid",
        "fig_s1_test_frozen",
        "fig_s1_content_cf_val",
        "fig_s1_content_cf",
        "fig_s2_val_calibration",
        "fig_s2_fusion_comparison",
        "fig_s2_ablations_cf",
        "fig_s2_latency",
    )
    for stem in expected_figs:
        assert (fig_out / f"{stem}.pdf").stat().st_size > 1000, f"Missing or tiny {stem}.pdf"
        assert (fig_out / f"{stem}.png").stat().st_size > 1000, f"Missing or tiny {stem}.png"

    expected_tables = (
        "table_s0_baselines",
        "table_s1_val_grid",
        "table_s1_test_frozen",
        "table_s1_content_cf_val",
        "table_s1_content_cf",
        "table_s2_val_calibration",
        "table_s2_fusion",
        "table_s2_ablations",
        "table_s2_latency",
    )
    for stem in expected_tables:
        for ext in ("md", "csv", "tex"):
            p = tbl_out / f"{stem}.{ext}"
            assert p.is_file() and p.stat().st_size > 80, f"Missing or tiny {p}"

    # Without cells/*.npz, deltas are exact scalar differences with NO fabricated bootstrap CI brackets.
    with (tbl_out / "table_s2_fusion.csv").open(encoding="utf-8") as f:
        s2_rows = list(csv.DictReader(f))
    fused_c2 = [r for r in s2_rows if r["dataset"] == "David-MMSys18" and r["split"] == "Test" and r["base_model"] == "Chronos-2" and "UGate-SLERP" in r["method"]]
    assert len(fused_c2) == 1
    assert fused_c2[0]["delta_vs_s1_5s"] == "-0.1000"
    assert "[" not in fused_c2[0]["delta_vs_s1_5s"]
    sal_only_rows = [r for r in s2_rows if r["dataset"] == "David-MMSys18" and r["split"] == "Test" and r["method"] == "Saliency-Only"]
    static_sal_rows = [r for r in s2_rows if r["dataset"] == "David-MMSys18" and r["split"] == "Test" and r["method"] == "Static + Sal"]
    assert len(sal_only_rows) == 1
    assert len(static_sal_rows) == 1

    assert "PASS_TO_FREEZE" in (tbl_out / "table_s2_val_calibration.md").read_text(encoding="utf-8")


def test_optional_cells_enrichment_and_bootstrap_ci(tmp_path: Path):
    res_dir = tmp_path / "results"
    _populate_synthetic_s0(res_dir)
    _populate_synthetic_s1(res_dir)
    _populate_synthetic_s1_cf(res_dir)
    _populate_synthetic_s2(res_dir)

    # Add optional cells/*.npz for david_mmsys18/test across S0, S1, S2.
    horizons = 0.2 * np.arange(1, 26, dtype=np.float64)
    rng = np.random.default_rng(123)
    for run_sub, key, end_val in (
        ("exp0_baselines/main", "david_mmsys18__test__static", 1.10),
        ("exp1_zeroshot/test_frozen", "david_mmsys18__test__chronos2__xyz_renorm__m30", 0.96),
        ("exp2_fusion/test_frozen", "david_mmsys18__test__chronos2__gt_sal__ugate_slerp__main", 0.86),
        ("exp2_fusion/test_frozen", "david_mmsys18__test__chronos2__gt_sal__ugate_slerp__ablate_cf_other_video", 1.00),
    ):
        curve = np.linspace(0.2, end_val, 25)
        traces = curve[None, :] + rng.normal(0.0, 0.015, size=(6, 25))
        _write_cell(res_dir / run_sub, key, curve, traces)

    fig_out = tmp_path / "figs"
    tbl_out = tmp_path / "tables"
    subprocess.run(
        [sys.executable, str(MAKE_FIGURES), "--results-dir", str(res_dir), "--outdir", str(fig_out)],
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(MAKE_TABLES), "--results-dir", str(res_dir), "--outdir", str(tbl_out)],
        cwd=REPO_ROOT,
        check=True,
    )

    assert (fig_out / "fig_s2_fusion_comparison.pdf").stat().st_size > 1000
    with (tbl_out / "table_s2_fusion.csv").open(encoding="utf-8") as f:
        s2_rows = list(csv.DictReader(f))
    fused_c2 = [r for r in s2_rows if r["dataset"] == "David-MMSys18" and r["split"] == "Test" and r["base_model"] == "Chronos-2" and "UGate-SLERP" in r["method"]][0]
    # Because matching cells exist, delta includes a 95% bootstrap CI bracket [lo, hi].
    assert "[" in fused_c2["delta_vs_s1_5s"] and "]" in fused_c2["delta_vs_s1_5s"]

    with (tbl_out / "table_s2_ablations.csv").open(encoding="utf-8") as f:
        ab_rows = list(csv.DictReader(f))
    cf_row = [r for r in ab_rows if r["dataset"] == "David-MMSys18" and r["split"] == "Test" and r["variant"] == "CF: Other Video"][0]
    assert "[" in cf_row["delta_main_5s"] and "]" in cf_row["delta_main_5s"]


def test_minimal_single_scalar_fixture_without_optional_fields(tmp_path: Path):
    res_dir = tmp_path / "results"
    _write_jsonl(
        res_dir / "exp2_fusion" / "test_frozen" / "metrics.jsonl",
        [
            {
                "key": "david_mmsys18__test__chronos2__gt_sal__ugate_slerp__main",
                "dataset": "david_mmsys18",
                "split": "test",
                "base_model": "chronos2",
                "sal_source": "gt_sal",
                "fusion_method": "ugate_slerp",
                "variant": "main",
                "ortho_rad_5s": 0.85,
            }
        ],
    )
    out_dir = tmp_path / "out"
    r_fig = subprocess.run(
        [sys.executable, str(MAKE_FIGURES), "--results-dir", str(res_dir), "--outdir", str(out_dir)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    r_tbl = subprocess.run(
        [sys.executable, str(MAKE_TABLES), "--results-dir", str(res_dir), "--outdir", str(out_dir)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (out_dir / "fig_s2_fusion_comparison.pdf").stat().st_size > 1000
    assert (out_dir / "table_s2_fusion.tex").is_file()
    assert "[notice] Skipping fig_s2_latency" in r_fig.stdout
    assert "[notice] Skipping table_s2_latency" in r_tbl.stdout
    # Missing optional numeric fields render as "--" in MD/Tex, never fabricated zeros.
    assert "--" in (out_dir / "table_s2_fusion.md").read_text(encoding="utf-8")


def test_anonymity_and_stage3_notebook_cell():
    forbidden_anon = re.compile(r"\b(icme|icme2027|cvpr|neurips|iclr|icml|aaai|dasfaa|pakdd|university|institute)\b", re.IGNORECASE)
    files_to_check = [
        REPO_ROOT / "src" / "vpf" / "reporting.py",
        REPO_ROOT / "scripts" / "make_figures.py",
        REPO_ROOT / "scripts" / "make_tables.py",
        REPO_ROOT / "docs" / "figures.md",
        REPO_ROOT / "tools" / "make_notebook.py",
        REPO_ROOT / "colab" / "run_all.ipynb",
    ]
    for p in files_to_check:
        text = p.read_text(encoding="utf-8")
        m = forbidden_anon.search(text)
        assert not m, f"Non-anonymous token {m.group(0)!r} found in {p}"

    nb = json.loads((REPO_ROOT / "colab" / "run_all.ipynb").read_text(encoding="utf-8"))
    cells = {c["id"]: c for c in nb["cells"]}
    assert "stage3" in cells
    assert "stage3a" in cells
    ast.parse(cells["stage3a"]["source"])
    assert "rclone" in cells["stage3a"]["source"]
    assert "make_figures.py" in cells["stage3a"]["source"]
    assert "make_tables.py" in cells["stage3a"]["source"]


def test_stage3a_rclone_cell_executes_with_mocks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    nb = json.loads((REPO_ROOT / "colab" / "run_all.ipynb").read_text(encoding="utf-8"))
    src = {c["id"]: c["source"] for c in nb["cells"]}["stage3a"]

    # Requires VPF_SYNC_MODE == 'rclone'.
    monkeypatch.delenv("VPF_SYNC_MODE", raising=False)
    with pytest.raises(RuntimeError, match="VPF_SYNC_MODE"):
        exec(compile(src, "<stage3a>", "exec"), {})

    res_dir = tmp_path / "vpf_results"
    monkeypatch.setenv("VPF_SYNC_MODE", "rclone")
    monkeypatch.setenv("RESULTS_DIR", str(res_dir))

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return type("Res", (), {"returncode": 3, "args": cmd})()

    def fake_check_call(cmd, **kwargs):
        calls.append(list(cmd))
        return 0

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "check_call", fake_check_call)
    exec(compile(src, "<stage3a>", "exec"), {})

    assert ["rclone", "sync", "gdrive:vpf/results", str(res_dir), "--fast-list"] in calls
    assert [sys.executable, "scripts/make_figures.py", "--results-dir", str(res_dir), "--outdir", str(res_dir / "reports" / "figures")] in calls
    assert [sys.executable, "scripts/make_tables.py", "--results-dir", str(res_dir), "--outdir", str(res_dir / "reports" / "tables")] in calls
    assert ["rclone", "copy", str(res_dir / "reports"), "gdrive:vpf/results/reports", "--fast-list"] in calls


def test_s2_tables_and_figures_include_saliency_only_and_bold_true_best(tmp_path: Path):
    """Regenerated S2 fusion/CF tables and figures must include Saliency-Only and Static + Sal and bold all baselines."""
    res_dir = tmp_path / "results"
    _populate_synthetic_s0(res_dir)
    _populate_synthetic_s1(res_dir)
    _populate_synthetic_s1_cf(res_dir)
    _populate_synthetic_s2(res_dir)

    # Override david_mmsys18/test sal_only_peak1 so it clearly wins 5s ortho (mirroring real test metrics).
    cf_path = res_dir / "exp1_content_cf" / "test_frozen" / "metrics.jsonl"
    cf_rows = [json.loads(line) for line in cf_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in cf_rows:
        if r["dataset"] == "david_mmsys18" and r["split"] == "test" and r["model"] == "sal_only_peak1":
            r.update(
                {
                    "ortho_rad_h02s": 0.9000,
                    "ortho_rad_1s": 0.8800,
                    "ortho_rad_2s": 0.8400,
                    "ortho_rad_3s": 0.8000,
                    "ortho_rad_5s": 0.7500,
                    "ortho_rad_mean_all": 0.8300,
                    "fov_iou_5s": 0.6800,
                    "tile_hit_5s": 0.7900,
                }
            )
    _write_jsonl(cf_path, cf_rows)

    fig_out = tmp_path / "figs"
    tbl_out = tmp_path / "tables"
    subprocess.run(
        [sys.executable, str(MAKE_FIGURES), "--results-dir", str(res_dir), "--outdir", str(fig_out)],
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(MAKE_TABLES), "--results-dir", str(res_dir), "--outdir", str(tbl_out)],
        cwd=REPO_ROOT,
        check=True,
    )

    # Check table_s2_fusion.md includes Saliency-Only and Static + Sal and bolds sal_only at 5s on David Test.
    s2_md = (tbl_out / "table_s2_fusion.md").read_text(encoding="utf-8")
    assert "Saliency-Only" in s2_md
    assert "Static + Sal" in s2_md
    david_test_sal_lines = [
        ln for ln in s2_md.splitlines() if "David-MMSys18" in ln and re.search(r"\|\s*Test\s*\|", ln) and "Saliency-Only" in ln
    ]
    assert len(david_test_sal_lines) == 1
    assert "**0.7500**" in david_test_sal_lines[0]
    david_test_fusion_lines = [
        ln for ln in s2_md.splitlines() if "David-MMSys18" in ln and re.search(r"\|\s*Test\s*\|", ln) and "UGate-SLERP" in ln
    ]
    assert len(david_test_fusion_lines) == 2
    assert all("**0.8600**" not in ln for ln in david_test_fusion_lines)

    s2_tex = (tbl_out / "table_s2_fusion.tex").read_text(encoding="utf-8")
    assert "\\textbf{0.7500}" in s2_tex

    # Check table_s1_content_cf.md also no longer excludes Saliency-Only from bolding.
    cf_md = (tbl_out / "table_s1_content_cf.md").read_text(encoding="utf-8")
    assert "excluded from bolding" not in cf_md
    cf_sal_lines = [
        ln for ln in cf_md.splitlines() if "David-MMSys18" in ln and re.search(r"\|\s*Test\s*\|", ln) and "Saliency-Only" in ln
    ]
    assert len(cf_sal_lines) == 1
    assert "**0.7500**" in cf_sal_lines[0]

    # Single-scalar fallback plot with static_plus_sal + sal_only_peak1.
    min_res = tmp_path / "minimal_scalar"
    _write_jsonl(
        min_res / "exp2_fusion" / "test_frozen" / "metrics.jsonl",
        [
            {
                "key": "david_mmsys18__test__chronos2__gt_sal__ugate_slerp__main",
                "dataset": "david_mmsys18",
                "split": "test",
                "base_model": "chronos2",
                "sal_source": "gt_sal",
                "fusion_method": "ugate_slerp",
                "variant": "main",
                "ortho_rad_5s": 0.90,
            },
            {
                "key": "david_mmsys18__test__static__gt_sal__ugate_slerp__static_plus_sal",
                "dataset": "david_mmsys18",
                "split": "test",
                "base_model": "static",
                "sal_source": "gt_sal",
                "fusion_method": "ugate_slerp",
                "variant": "static_plus_sal",
                "ortho_rad_5s": 0.88,
            },
        ],
    )
    _write_jsonl(
        min_res / "exp1_content_cf" / "test_frozen" / "metrics.jsonl",
        [
            {
                "key": "david_mmsys18__test__sal_only_peak1__gt_sal__peak1__factual",
                "dataset": "david_mmsys18",
                "split": "test",
                "model": "sal_only_peak1",
                "sal_source": "gt_sal",
                "cov_repr": "peak1",
                "condition": "factual",
                "ortho_rad_5s": 0.75,
            }
        ],
    )
    min_fig_out = tmp_path / "min_figs"
    subprocess.run(
        [sys.executable, str(MAKE_FIGURES), "--results-dir", str(min_res), "--outdir", str(min_fig_out)],
        cwd=REPO_ROOT,
        check=True,
    )
    assert (min_fig_out / "fig_s2_fusion_comparison.pdf").stat().st_size > 1000

