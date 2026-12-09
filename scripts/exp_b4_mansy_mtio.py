#!/usr/bin/env python3
"""Batch 4 CLI for MANSY MTIO-Transformer (`mansy_mtio`) under RunDir contract.

Implements the pre-registered 8-configuration finite grid `M01`..`M08` over
`m_history in {5, 15}`, `d_model in {128, 256}`, and `lr in {1e-4, 3e-4}` with
pure trajectory input (`sal_source="none"`), selected strictly per-dataset on `val`.

Supports:
- `--mode val_cal`: trains `M01`..`M08` per dataset, logs trials to `grid_results.jsonl`,
  freezes per-dataset winner into `frozen_mansy_mtio.json`, saves winning val cells
  (`pred_xyz_q50`), and checks val sanity gates.
- `--mode test_frozen`: loads `frozen_mansy_mtio.json`, verifies checkpoint SHA-256,
  evaluates once on `test` (plus derived `david_mmsys18/test_4vid`), and runs the
  video-clustered paired bootstrap stop check (`stop_check_xu_test.json`) against the
  stored frozen main cell on `xu_pami18/test`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import exp_b2_baselines as b2  # noqa: E402
import exp_b4_track_fair as b4_tf  # noqa: E402
from vpf.data import (  # noqa: E402
    DATASETS,
    DAVID_V_TEST_4VID,
    SplitEntry,
    data_root,
    dataset_dir,
    load_split,
    load_split_windows_with_indices,
    select_quick_subset,
)
from vpf.io_utils import RunDir, git_commit, results_root, setup_logging  # noqa: E402
from vpf.mansy_mtio import (  # noqa: E402
    MANSY_BATCH_SIZE,
    MANSY_DROPOUT,
    MANSY_ETA_MIN,
    MANSY_GRAD_CLIP,
    MANSY_MAX_EPOCHS,
    MANSY_METHOD_KEY,
    MANSY_NHEAD,
    MANSY_NUM_DECODER_LAYERS,
    MANSY_NUM_ENCODER_LAYERS,
    MANSY_NUM_HEAD,
    MANSY_PATIENCE,
    MANSY_PE_DROPOUT,
    MANSY_REPEAT_PROB,
    MANSY_WEIGHT_DECAY,
)
from vpf.metrics import aggregate_horizon_metrics  # noqa: E402
from vpf.neural_baselines import compute_file_sha256  # noqa: E402
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, normalize_xyz  # noqa: E402

log = logging.getLogger("vpf.exp_b4_mansy_mtio")

METHOD_KEY: str = MANSY_METHOD_KEY
BASELINE_FAMILY: str = "learned_2023plus"
SAL_SOURCE: str = "none"

DEFAULT_DATASETS: tuple[str, ...] = ("xu_pami18", "david_mmsys18", "fan_nossdav17")
DEFAULT_MAIN_CELL_REL: Path = b4_tf.DEFAULT_MAIN_CELL_REL

OPTIMIZER_NAME: str = "adamw"
SCHEDULER_NAME: str = "CosineAnnealingLR"
TIE_TOL_RAD: float = 1e-6

STOP_BOOTSTRAP_SAMPLES: int = b4_tf.STOP_BOOTSTRAP_SAMPLES
STOP_BOOTSTRAP_SEED: int = b4_tf.STOP_BOOTSTRAP_SEED

MANSY_GRID: tuple[dict[str, Any], ...] = (
    {"config_id": "M01", "m_history": 5, "d_model": 128, "lr": 1e-4},
    {"config_id": "M02", "m_history": 5, "d_model": 128, "lr": 3e-4},
    {"config_id": "M03", "m_history": 5, "d_model": 256, "lr": 1e-4},
    {"config_id": "M04", "m_history": 5, "d_model": 256, "lr": 3e-4},
    {"config_id": "M05", "m_history": 15, "d_model": 128, "lr": 1e-4},
    {"config_id": "M06", "m_history": 15, "d_model": 128, "lr": 3e-4},
    {"config_id": "M07", "m_history": 15, "d_model": 256, "lr": 1e-4},
    {"config_id": "M08", "m_history": 15, "d_model": 256, "lr": 3e-4},
)
QUICK_CONFIG_IDS: tuple[str, ...] = ("M01", "M05")


def _mansy_rank_key(row: Mapping[str, Any]) -> tuple[float, int, int, float, int, str]:
    cid = str(row["config_id"])
    cnum = int(cid[1:]) if cid.startswith("M") and cid[1:].isdigit() else 9999
    return (
        float(row["val_ortho_rad_5s"]),
        int(row["d_model"]),
        int(row["m_history"]),
        float(row["lr"]),
        cnum,
        cid,
    )


def select_best_mansy_config(
    rows: Sequence[Mapping[str, Any]],
    *,
    tie_tol_rad: float = TIE_TOL_RAD,
) -> dict[str, Any]:
    """Select per-dataset winner on `val` `ortho_rad_mean_all` with locked tie-breakers."""
    if not rows:
        raise ValueError("Cannot select best config from empty trial rows")
    best_all = min(float(r["val_ortho_rad_mean_all"]) for r in rows)
    tie_band = [r for r in rows if float(r["val_ortho_rad_mean_all"]) <= best_all + float(tie_tol_rad)]
    winner = min(tie_band, key=_mansy_rank_key)
    return dict(winner)


def _save_and_record_mansy_subtask(
    *,
    run: RunDir,
    key: str,
    ds: str,
    sp: str,
    selected_config_id: str,
    m_history: int,
    params: Mapping[str, Any],
    test_provenance: str,
    derived_from_key: str | None,
    entries: Sequence[SplitEntry],
    pred_xyz_64: np.ndarray,
    gt_xyz: np.ndarray,
    vid_ids: Sequence[str],
    usr_ids: Sequence[str],
    orig_idx: np.ndarray,
    elapsed_sec: float,
    infer_sec: float,
    train_sec: float | None,
    best_epoch: int,
    n_params: int,
    checkpoint_sha256: str,
    checkpoint_relpath: str,
    online_p50: float | None,
    online_p95: float | None,
    gpu_name: str | None,
    n_norm_fallbacks: int,
    save_preds: bool,
    extra_fields: Mapping[str, Any] | None,
    cfg: ProtocolConfig,
) -> tuple[dict[str, Any], float]:
    if not np.all(np.isfinite(pred_xyz_64)):
        raise ValueError(f"Non-finite predictions in {key}")
    max_norm_err = float(np.max(np.abs(np.linalg.norm(pred_xyz_64, axis=-1) - 1.0)))
    if max_norm_err >= 1e-6:
        raise ValueError(f"Predictions not unit-normalized in {key}: max_norm_err={max_norm_err:.3e}")

    agg = aggregate_horizon_metrics(pred_xyz_64, gt_xyz, video_ids=vid_ids, user_ids=usr_ids, cfg=cfg)
    arrays = dict(agg["arrays"])
    if save_preds:
        arrays.update(
            {
                "pred_xyz_q50": pred_xyz_64.astype(np.float16),
                "origin_video_ids": np.asarray([str(v) for v in vid_ids], dtype=str),
                "origin_user_ids": np.asarray([str(u) for u in usr_ids], dtype=str),
                "origin_indices": np.asarray(orig_idx, dtype=np.int64),
            }
        )

    n_origins = int(pred_xyz_64.shape[0])
    e2e_p50 = online_p50
    e2e_p95 = online_p95
    meets_rt = None if e2e_p95 is None else bool(float(e2e_p95) < b2.REALTIME_BUDGET_MS)
    cell_path = run.save_arrays(key, **arrays)
    cell_relpath = str(cell_path.relative_to(run.path))

    tr_mat = np.asarray(agg["arrays"]["trace_ortho_rad_mean"], dtype=np.float64)
    tr_vids = [str(v) for v in agg["arrays"]["trace_video_ids"].tolist()]
    tr_uids = [str(u) for u in agg["arrays"]["trace_user_ids"].tolist()]
    trace_ortho_mean_all_list = [
        {
            "video_id": v,
            "user_id": u,
            "ortho_rad_mean_all": float(np.mean(tr_mat[idx])),
        }
        for idx, (v, u) in enumerate(zip(tr_vids, tr_uids))
    ]
    for item in trace_ortho_mean_all_list:
        if not math.isfinite(item["ortho_rad_mean_all"]):
            raise ValueError(f"Non-finite trace ortho_rad_mean_all in {key} for {item}")

    record: dict[str, Any] = {
        "key": key,
        "dataset": ds,
        "split": sp,
        "method": METHOD_KEY,
        "baseline_family": BASELINE_FAMILY,
        "base_model": "none",
        "sal_source": SAL_SOURCE,
        "m_history": int(m_history),
        "selected_config_id": str(selected_config_id),
        "params": dict(params),
        "test_provenance": str(test_provenance),
        "derived_from_key": derived_from_key,
        "cell_relpath": cell_relpath,
        "has_pred_xyz_q50": bool(save_preds),
        "n_videos": len({e.video_id for e in entries}),
        "n_users": len({e.user_id for e in entries}),
        "n_traces": len(entries),
        "n_origins": n_origins,
        "elapsed_sec": round(float(elapsed_sec), 4),
        "train_sec": None if train_sec is None else round(float(train_sec), 4),
        "best_epoch": int(best_epoch),
        "n_params": int(n_params),
        "checkpoint_sha256": str(checkpoint_sha256),
        "checkpoint_relpath": str(checkpoint_relpath),
        "latency_ms_per_origin": round((float(infer_sec) * 1000.0) / float(max(1, n_origins)), 6),
        "online_bs1_ms_p50": online_p50,
        "online_bs1_ms_p95": online_p95,
        "e2e_online_bs1_ms_p50": e2e_p50,
        "e2e_online_bs1_ms_p95": e2e_p95,
        "meets_5hz_realtime": meets_rt,
        "gpu_name": gpu_name,
        "n_norm_fallbacks": int(n_norm_fallbacks),
        "max_norm_err": max_norm_err,
        **agg["summary"],
        "trace_ortho_rad_mean_all": trace_ortho_mean_all_list,
        **dict(extra_fields or {}),
    }
    b2._check_finite_record(record)
    run.append_metrics(record)
    return record, max_norm_err


def _format_mansy_summary(records: Sequence[Mapping[str, Any]]) -> str:
    headers = [
        "key",
        "cfg",
        "M",
        "d_model",
        "prov",
        "n_origins",
        "ortho_1s",
        "ortho_3s",
        "ortho_5s",
        "mean_all",
        "fov_iou_5s",
        "best_ep",
        "bs1_p50",
    ]
    rows: list[list[str]] = []
    for r in records:
        p50 = r.get("online_bs1_ms_p50")
        dm = r.get("params", {}).get("d_model", "-")
        rows.append(
            [
                str(r["key"]),
                str(r.get("selected_config_id", "-")),
                str(r.get("m_history", "-")),
                str(dm),
                str(r.get("test_provenance", "-")),
                str(r["n_origins"]),
                f"{r['ortho_rad_1s']:.4f}",
                f"{r['ortho_rad_3s']:.4f}",
                f"{r['ortho_rad_5s']:.4f}",
                f"{r['ortho_rad_mean_all']:.4f}",
                f"{r['fov_iou_5s']:.4f}",
                str(r.get("best_epoch", "-")),
                "-" if p50 is None else f"{float(p50):.3f}",
            ]
        )
    return b2._format_table(headers, rows)


def _evaluate_val_sanity_gates(
    *,
    records: Sequence[Mapping[str, Any]],
    grid_rows: Sequence[Mapping[str, Any]],
    norm_err_by_key: Mapping[str, float],
) -> dict[str, Any]:
    g1_details: dict[str, Any] = {}
    g1_ok = True
    for r in records:
        k = str(r["key"])
        b2._check_finite_record(r)
        n_err = norm_err_by_key.get(k, r.get("max_norm_err"))
        ok_k = True if n_err is None else (float(n_err) < 1e-6)
        if not ok_k:
            g1_ok = False
        g1_details[k] = {"finite": True, "max_norm_err": n_err, "passed": ok_k}

    g4_details: dict[str, Any] = {}
    g4_ok = True
    grid_by_ds: dict[str, list[Mapping[str, Any]]] = {}
    for row in grid_rows:
        grid_by_ds.setdefault(str(row["dataset"]), []).append(row)

    for r in records:
        if r.get("split") != "val":
            continue
        ds = str(r["dataset"])
        key = str(r["key"])
        mean_all = float(r["ortho_rad_mean_all"])
        below_random = mean_all < (0.5 * math.pi)
        ds_trials = grid_by_ds.get(ds, [])
        all_losses_finite = True
        for tr in ds_trials:
            for ep_row in tr.get("history", ()):
                if not (
                    math.isfinite(float(ep_row["train_loss"]))
                    and math.isfinite(float(ep_row["val_loss"]))
                ):
                    all_losses_finite = False
                    break
        passed = bool(below_random and all_losses_finite)
        if not passed:
            g4_ok = False
        g4_details[key] = {
            "val_ortho_mean_all": mean_all,
            "below_random_pi_over_2": below_random,
            "all_grid_losses_finite": all_losses_finite,
            "n_grid_trials": len(ds_trials),
            "passed": passed,
        }

    return {
        "G1_finite_unit_norm": {"passed": g1_ok, "details": g1_details},
        "G4_mansy_training_sanity": {"passed": g4_ok, "details": g4_details},
        "all_passed": bool(g1_ok and g4_ok),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Batch 4 MANSY MTIO-Transformer experiments.")
    parser.add_argument("--mode", choices=["val_cal", "test_frozen"], default="val_cal")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Datasets (default: xu_pami18,david_mmsys18,fan_nossdav17).",
    )
    parser.add_argument("--splits", nargs="+", default=None, help="Splits (validated against --mode).")
    parser.add_argument("--frozen-spec", type=Path, default=None, help="Path to val_cal/frozen_mansy_mtio.json.")
    parser.add_argument(
        "--main-cell",
        type=Path,
        default=None,
        help="Path to frozen main xu_pami18/test cell .npz for post-test stop check.",
    )
    parser.add_argument(
        "--main-test-dir",
        type=Path,
        default=None,
        help="Optional RunDir for frozen main test_frozen (used if --main-cell omitted).",
    )
    parser.add_argument("--batch-size", type=int, default=MANSY_BATCH_SIZE, help="Batch size (default: 512).")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override max epochs (default: 50, or 2 with --quick).")
    parser.add_argument("--patience", type=int, default=MANSY_PATIENCE, help="Early-stopping patience (default: 10).")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="Save epoch-level resume state every N epochs during val_cal (default: 1).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_PROTOCOL.RANDOM_SEED)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default: 2 on CUDA, 0 on CPU).")
    parser.add_argument("--amp", dest="use_amp", action="store_true", default=None)
    parser.add_argument("--no-amp", dest="use_amp", action="store_false")
    parser.add_argument("--latency-probe", dest="latency_probe", action="store_true", default=True)
    parser.add_argument("--no-latency-probe", dest="latency_probe", action="store_false")
    parser.add_argument("--save-preds", dest="save_preds", action="store_true", default=True)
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

    if args.summary_only:
        run_name = args.run_name or ("colab_quick" if args.quick else args.mode)
        run = RunDir("exp_b4_mansy_mtio", run_name, root=res_root)
        records = run.read_metrics()
        if not records:
            raise FileNotFoundError(f"No metrics found in {run.metrics_file}")
        for r in records:
            b2._check_finite_record(r)
        print(_format_mansy_summary(records))
        spec_path = args.frozen_spec or (run.path / "frozen_mansy_mtio.json")
        if spec_path.is_file():
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            print(f"\nFrozen spec ({spec_path}):")
            for ds, info in spec.get("per_dataset", {}).items():
                print(
                    f"  - {ds}: {info['selected_config_id']} M={info['m_history']} d={info['d_model']} "
                    f"lr={info['lr']} ep={info['best_epoch']} mean_all={info['val_ortho_rad_mean_all']:.4f} "
                    f"5s={info['val_ortho_rad_5s']:.4f} sha256={info['checkpoint_sha256'][:12]}..."
                )
        stop_path = run.path / "stop_check_xu_test.json"
        if stop_path.is_file():
            sc = json.loads(stop_path.read_text(encoding="utf-8"))
            print(
                f"\nStop Check (xu_pami18/test): stop_triggered={sc['stop_triggered']} | "
                f"delta_main_minus_new={sc['delta_main_minus_new']:+.4f} {sc['ci95_main_minus_new']} | "
                f"delta_new_minus_main={sc['delta_new_minus_main']:+.4f} {sc['ci95_new_minus_main']} | "
                f"wins_main={sc['wins_videos_main_vs_new']}/{sc['n_videos']}"
            )
        return 0

    explicit_splits = b2._parse_tokens(args.splits, ()) if args.splits else None
    if args.mode == "val_cal":
        if args.frozen_spec is not None:
            raise ValueError("--frozen-spec is forbidden in --mode val_cal")
        if explicit_splits is not None and any(sp != "val" for sp in explicit_splits):
            raise ValueError(f"--mode val_cal hard-locks splits=('val',); got {explicit_splits}")
        active_splits = ("val",)
        run_name = args.run_name or ("colab_quick" if args.quick else "val_cal")
        frozen_path: Path | None = None
        frozen_spec: dict[str, Any] = {}
    else:
        if args.quick:
            raise ValueError("--quick is forbidden in --mode test_frozen")
        if explicit_splits is not None and any(sp not in ("test", "test_4vid") for sp in explicit_splits):
            raise ValueError(f"--mode test_frozen allows only test/test_4vid; got {explicit_splits}")
        frozen_path = (
            args.frozen_spec.expanduser()
            if args.frozen_spec is not None
            else (res_root / "exp_b4_mansy_mtio" / "val_cal" / "frozen_mansy_mtio.json")
        )
        if not frozen_path.is_file():
            raise FileNotFoundError(f"Missing --frozen-spec file: {frozen_path}")
        frozen_spec = json.loads(frozen_path.read_text(encoding="utf-8"))
        active_splits = ("test",) if explicit_splits is None else explicit_splits
        run_name = args.run_name or "test_frozen"

    datasets = b2._parse_tokens(args.datasets, DEFAULT_DATASETS)
    for ds in datasets:
        if ds not in DATASETS:
            raise ValueError(f"Unknown dataset {ds!r}; choose from {sorted(DATASETS)}")

    vpf_data_dir = (args.data_dir or data_root()).expanduser()
    run = RunDir("exp_b4_mansy_mtio", run_name, root=res_root)
    setup_logging(run.path / "log.txt")

    active_grid = tuple(c for c in MANSY_GRID if c["config_id"] in QUICK_CONFIG_IDS) if args.quick else MANSY_GRID
    max_epochs = int(args.max_epochs) if args.max_epochs is not None else (2 if args.quick else MANSY_MAX_EPOCHS)
    patience = int(args.patience)
    batch_size = int(args.batch_size)
    save_preds = bool(args.save_preds)

    config_payload = {
        "protocol": dataclasses.asdict(cfg),
        "mode": args.mode,
        "method": METHOD_KEY,
        "baseline_family": BASELINE_FAMILY,
        "sal_source": SAL_SOURCE,
        "quick": bool(args.quick),
        "grid_ids": [c["config_id"] for c in active_grid],
        "architecture": {
            "num_head": MANSY_NUM_HEAD,
            "num_encoder_layers": MANSY_NUM_ENCODER_LAYERS,
            "num_decoder_layers": MANSY_NUM_DECODER_LAYERS,
            "nhead": MANSY_NHEAD,
            "dropout": MANSY_DROPOUT,
            "pe_dropout": MANSY_PE_DROPOUT,
            "repeat_prob": MANSY_REPEAT_PROB,
        },
        "optimizer_name": OPTIMIZER_NAME,
        "scheduler_name": SCHEDULER_NAME,
        "weight_decay": MANSY_WEIGHT_DECAY,
        "eta_min": MANSY_ETA_MIN,
        "grad_clip": MANSY_GRAD_CLIP,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "seed": int(args.seed),
        "datasets": list(datasets),
        "splits": list(active_splits),
        "save_preds": save_preds,
        "latency_probe": bool(args.latency_probe),
    }
    run.write_config(
        config_payload,
        resume=args.resume,
        ignore_keys=(
            "datasets",
            "splits",
            "save_preds",
            "latency_probe",
            "device",
            "num_workers",
            "amp",
            "batch_size",
        ),
    )

    import vpf.mansy_mtio as mm

    eff_num_workers = b4_tf._resolve_num_workers(args.num_workers, args.device)
    done = run.done_keys() if args.resume else set()
    rec_by_key = b2._read_jsonl_by_key(run.metrics_file)

    window_cache: dict[
        tuple[str, str, int],
        tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray],
    ] = {}

    def _get_windows(
        ds: str, sp: str, m_hist: int
    ) -> tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]:
        ck = (ds, sp, int(m_hist))
        if ck not in window_cache:
            entries = load_split(ds, sp, root=vpf_data_dir)
            if args.quick:
                entries = select_quick_subset(entries, max_videos=2, max_users=5)
            hist, gt, vid_ids, usr_ids, orig_idx = load_split_windows_with_indices(
                ds, entries, m_history=int(m_hist), horizon=cfg.HORIZON_STEPS, root=vpf_data_dir, cfg=cfg
            )
            if hist.shape[0] == 0:
                raise RuntimeError(f"Split {ds}/{sp} (M={m_hist}) yielded zero valid origins")
            window_cache[ck] = (entries, hist, gt, vid_ids, usr_ids, orig_idx)
        return window_cache[ck]

    # =====================================================================
    # MODE 1: VAL_CAL
    # =====================================================================
    if args.mode == "val_cal":
        sp = "val"
        grid_file = run.path / "grid_results.jsonl"
        frozen_out_path = run.path / "frozen_mansy_mtio.json"
        grid_by_key = b4_tf._read_grid_results(grid_file) if args.resume else {}
        frozen_out = b2._read_optional_json(frozen_out_path) if args.resume else {}

        frozen_out.update(
            {
                "schema_version": "b4.mansy_mtio.frozen.v1",
                "mode": "val_cal",
                "method": METHOD_KEY,
                "baseline_family": BASELINE_FAMILY,
                "sal_source": SAL_SOURCE,
                "quick": bool(args.quick),
                "grid_ids": [c["config_id"] for c in active_grid],
                "schedule": {
                    "optimizer_name": OPTIMIZER_NAME,
                    "scheduler_name": SCHEDULER_NAME,
                    "weight_decay": MANSY_WEIGHT_DECAY,
                    "eta_min": MANSY_ETA_MIN,
                    "grad_clip": MANSY_GRAD_CLIP,
                    "batch_size": batch_size,
                    "max_epochs": max_epochs,
                    "patience": patience,
                    "seed": int(args.seed),
                },
                "datasets": sorted(set(frozen_out.get("datasets", [])) | set(datasets)),
                "val_run_dir": str(run.path),
                "git_commit": git_commit(),
                "updated_at": time.ctime(),
            }
        )
        frozen_out.setdefault("per_dataset", {})

        planned_keys: list[str] = []
        norm_err_by_key: dict[str, float] = {}

        for ds in datasets:
            key = b2._subtask_key(ds, sp, METHOD_KEY, SAL_SOURCE)
            planned_keys.append(key)
            canon_ckpt = run.path / "checkpoints" / f"{ds}__{METHOD_KEY}__{SAL_SOURCE}.pt"
            existing_fzn = frozen_out["per_dataset"].get(ds)
            if (
                key in done
                and key in rec_by_key
                and existing_fzn is not None
                and canon_ckpt.is_file()
                and run.cell_path(key).is_file()
                and compute_file_sha256(canon_ckpt) == existing_fzn.get("checkpoint_sha256")
            ):
                log.info("Skipping completed val_cal dataset %s (%s)", ds, key)
                continue

            t_ds0 = time.perf_counter()
            ds_cache_by_m: dict[int, tuple[Any, Any, list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]] = {}

            def _get_mansy_ds(m_hist: int):
                if m_hist not in ds_cache_by_m:
                    _, hist_tr, gt_tr, _, _, _ = _get_windows(ds, "train", m_hist)
                    entries_va, hist_va, gt_va, vid_va, usr_va, orig_va = _get_windows(ds, "val", m_hist)
                    tr_ds = mm.MansyDataset(hist_tr, gt_tr)
                    va_ds = mm.MansyDataset(hist_va, gt_va)
                    ds_cache_by_m[m_hist] = (tr_ds, va_ds, entries_va, hist_va, gt_va, vid_va, usr_va, orig_va)
                return ds_cache_by_m[m_hist]

            ds_trials: list[dict[str, Any]] = []
            for cfg_spec in active_grid:
                cid = str(cfg_spec["config_id"])
                m_hist = int(cfg_spec["m_history"])
                d_model = int(cfg_spec["d_model"])
                lr = float(cfg_spec["lr"])
                trial_ckpt = run.path / "checkpoints" / "grid" / f"{ds}__{cid}__{METHOD_KEY}__{SAL_SOURCE}.pt"
                trial_resume = mm.mansy_resume_state_path(trial_ckpt)
                trial_ckpt_rel = str(trial_ckpt.relative_to(run.path))
                existing_trial = grid_by_key.get((ds, cid))

                if (
                    existing_trial is not None
                    and trial_ckpt.is_file()
                    and compute_file_sha256(trial_ckpt) == existing_trial.get("checkpoint_sha256")
                ):
                    if (
                        int(existing_trial["m_history"]) != m_hist
                        or int(existing_trial["d_model"]) != d_model
                        or abs(float(existing_trial["lr"]) - lr) > 1e-12
                        or int(existing_trial["max_epochs"]) != max_epochs
                        or int(existing_trial["patience"]) != patience
                        or int(existing_trial["seed"]) != int(args.seed)
                    ):
                        raise RuntimeError(f"Resumed grid_results.jsonl mismatch for {ds}/{cid}: {existing_trial}")
                    log.info(
                        "Skipping completed grid trial %s/%s | ep=%s val_mean_all=%.4f",
                        ds,
                        cid,
                        existing_trial["best_epoch"],
                        existing_trial["val_ortho_rad_mean_all"],
                    )
                    ds_trials.append(existing_trial)
                    continue

                tr_ds, va_ds, _, hist_va, gt_va, _, _, _ = _get_mansy_ds(m_hist)
                log.info(
                    "Training %s/%s (M=%d, d_model=%d, lr=%g, bs=%d, ep=%d, pat=%d, nw=%d, resume_state=%s)",
                    ds,
                    cid,
                    m_hist,
                    d_model,
                    lr,
                    batch_size,
                    max_epochs,
                    patience,
                    eff_num_workers,
                    trial_resume.relative_to(run.path),
                )
                res_t = mm.train_and_evaluate_mansy(
                    dataset_name=ds,
                    m_history=m_hist,
                    d_model=d_model,
                    lr=lr,
                    train_ds=tr_ds,
                    val_ds=va_ds,
                    val_hist_xyz=hist_va,
                    val_gt_xyz=gt_va,
                    checkpoint_path=trial_ckpt,
                    max_epochs=max_epochs,
                    patience=patience,
                    batch_size=batch_size,
                    weight_decay=MANSY_WEIGHT_DECAY,
                    eta_min=MANSY_ETA_MIN,
                    grad_clip=MANSY_GRAD_CLIP,
                    repeat_prob=MANSY_REPEAT_PROB,
                    seed=int(args.seed),
                    device=args.device,
                    use_amp=args.use_amp,
                    latency_probe=False,
                    horizon=cfg.HORIZON_STEPS,
                    num_workers=eff_num_workers,
                    resume_state_path=trial_resume,
                    resume=bool(args.resume),
                    save_every_epochs=int(args.checkpoint_every),
                )

                trial_row = {
                    "trial_key": f"{ds}__{cid}",
                    "dataset": ds,
                    "split": sp,
                    "method": METHOD_KEY,
                    "sal_source": SAL_SOURCE,
                    "config_id": cid,
                    "optimizer_name": OPTIMIZER_NAME,
                    "scheduler_name": SCHEDULER_NAME,
                    "m_history": m_hist,
                    "d_model": d_model,
                    "lr": lr,
                    "weight_decay": MANSY_WEIGHT_DECAY,
                    "batch_size": batch_size,
                    "grad_clip": MANSY_GRAD_CLIP,
                    "max_epochs": max_epochs,
                    "patience": patience,
                    "seed": int(args.seed),
                    "amp": bool(res_t["amp"]),
                    "gpu_name": res_t["gpu_name"],
                    "n_params": int(res_t["n_params"]),
                    "best_epoch": int(res_t["best_epoch"]),
                    "train_sec": float(res_t["train_sec"]),
                    "infer_sec": float(res_t["infer_sec"]),
                    "best_val_loss": float(res_t["best_val_loss"]),
                    "val_loss_eval": float(res_t["val_loss_eval"]),
                    "val_ortho_rad_mean_all": float(res_t["val_ortho_rad_mean_all"]),
                    "val_ortho_rad_5s": float(res_t["val_ortho_rad_5s"]),
                    "val_ortho_rad_1s": float(res_t["val_ortho_rad_1s"]),
                    "n_norm_fallbacks": int(res_t["n_norm_fallbacks"]),
                    "checkpoint_relpath": trial_ckpt_rel,
                    "checkpoint_sha256": str(res_t["checkpoint_sha256"]),
                    "history": res_t["history"],
                }
                b4_tf._append_jsonl_row(grid_file, trial_row)
                if trial_resume.is_file():
                    trial_resume.unlink()
                grid_by_key[(ds, cid)] = trial_row
                ds_trials.append(trial_row)
                log.info(
                    "Finished trial %s/%s | best_ep=%d mean_all=%.4f 5s=%.4f train_sec=%.1fs",
                    ds,
                    cid,
                    trial_row["best_epoch"],
                    trial_row["val_ortho_rad_mean_all"],
                    trial_row["val_ortho_rad_5s"],
                    trial_row["train_sec"],
                )

            winner = select_best_mansy_config(ds_trials)
            best_epoch_dist = [
                {
                    "config_id": str(t["config_id"]),
                    "m_history": int(t["m_history"]),
                    "d_model": int(t["d_model"]),
                    "lr": float(t["lr"]),
                    "best_epoch": int(t["best_epoch"]),
                    "val_ortho_rad_mean_all": float(t["val_ortho_rad_mean_all"]),
                    "val_ortho_rad_5s": float(t["val_ortho_rad_5s"]),
                }
                for t in ds_trials
            ]
            log.info(
                "Selected %s winner=%s (M=%d, d=%d, lr=%g, ep=%d, mean_all=%.4f, 5s=%.4f)",
                ds,
                winner["config_id"],
                winner["m_history"],
                winner["d_model"],
                winner["lr"],
                winner["best_epoch"],
                winner["val_ortho_rad_mean_all"],
                winner["val_ortho_rad_5s"],
            )

            win_src_ckpt = run.path / str(winner["checkpoint_relpath"])
            canon_ckpt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(win_src_ckpt, canon_ckpt)
            canon_sha = compute_file_sha256(canon_ckpt)
            if canon_sha != str(winner["checkpoint_sha256"]):
                raise AssertionError(f"Copied canonical checkpoint SHA-256 mismatch for {ds}")
            canon_rel = str(canon_ckpt.relative_to(run.path))

            win_m = int(winner["m_history"])
            _, va_ds, entries_va, hist_va, gt_va, vid_va, usr_va, orig_va = _get_mansy_ds(win_m)
            eval_win = mm.evaluate_mansy_checkpoint(
                checkpoint_path=canon_ckpt,
                expected_sha256=canon_sha,
                eval_ds=va_ds,
                eval_hist_xyz=hist_va,
                batch_size=int(winner["batch_size"]),
                device=args.device,
                latency_probe=bool(args.latency_probe),
                num_workers=eff_num_workers,
            )

            total_grid_train_sec = sum(float(t["train_sec"]) for t in ds_trials)
            params_out = {
                "config_id": str(winner["config_id"]),
                "optimizer_name": OPTIMIZER_NAME,
                "scheduler_name": SCHEDULER_NAME,
                "m_history": win_m,
                "d_model": int(winner["d_model"]),
                "lr": float(winner["lr"]),
                "weight_decay": MANSY_WEIGHT_DECAY,
                "eta_min": MANSY_ETA_MIN,
                "grad_clip": MANSY_GRAD_CLIP,
                "batch_size": int(winner["batch_size"]),
                "max_epochs": max_epochs,
                "patience": patience,
                "seed": int(args.seed),
                "amp": bool(winner["amp"]),
                "checkpoint_relpath": canon_rel,
            }
            if key not in done:
                rec, n_err = _save_and_record_mansy_subtask(
                    run=run,
                    key=key,
                    ds=ds,
                    sp=sp,
                    selected_config_id=str(winner["config_id"]),
                    m_history=win_m,
                    params=params_out,
                    test_provenance=b4_tf._test_provenance_for(ds, sp),
                    derived_from_key=None,
                    entries=entries_va,
                    pred_xyz_64=eval_win["pred_xyz_64"],
                    gt_xyz=gt_va,
                    vid_ids=vid_va,
                    usr_ids=usr_va,
                    orig_idx=orig_va,
                    elapsed_sec=time.perf_counter() - t_ds0,
                    infer_sec=float(eval_win["infer_sec"]),
                    train_sec=float(winner["train_sec"]),
                    best_epoch=int(eval_win["best_epoch"]),
                    n_params=int(eval_win["n_params"]),
                    checkpoint_sha256=canon_sha,
                    checkpoint_relpath=canon_rel,
                    online_p50=eval_win["online_bs1_ms_p50"],
                    online_p95=eval_win["online_bs1_ms_p95"],
                    gpu_name=eval_win["gpu_name"],
                    n_norm_fallbacks=int(eval_win["n_norm_fallbacks"]),
                    save_preds=save_preds,
                    extra_fields={"grid_train_sec_total": round(total_grid_train_sec, 4)},
                    cfg=cfg,
                )
                rec_by_key[key] = rec
                norm_err_by_key[key] = n_err
            else:
                rec = rec_by_key[key]

            frozen_out["per_dataset"][ds] = {
                "dataset": ds,
                "method": METHOD_KEY,
                "baseline_family": BASELINE_FAMILY,
                "sal_source": SAL_SOURCE,
                "selected_config_id": str(winner["config_id"]),
                "m_history": win_m,
                "d_model": int(winner["d_model"]),
                "lr": float(winner["lr"]),
                "params": params_out,
                "best_epoch": int(winner["best_epoch"]),
                "n_params": int(winner["n_params"]),
                "train_sec_winner": float(winner["train_sec"]),
                "train_sec_grid_total": round(total_grid_train_sec, 4),
                "checkpoint_relpath": canon_rel,
                "checkpoint_sha256": canon_sha,
                "val_ortho_rad_mean_all": float(rec["ortho_rad_mean_all"]),
                "val_ortho_rad_5s": float(rec["ortho_rad_5s"]),
                "val_ortho_rad_1s": float(rec["ortho_rad_1s"]),
                "best_epoch_distribution": best_epoch_dist,
            }
            frozen_out["updated_at"] = time.ctime()
            b2._atomic_write_json(frozen_out_path, frozen_out)

        final_done = run.done_keys()
        missing = [k for k in planned_keys if k not in final_done]
        if missing:
            raise RuntimeError(f"Missing subtasks after val_cal: {missing}")

        all_records = run.read_metrics()
        all_grid_rows = list(b4_tf._read_grid_results(grid_file).values())
        gates = _evaluate_val_sanity_gates(
            records=all_records,
            grid_rows=all_grid_rows,
            norm_err_by_key=norm_err_by_key,
        )
        frozen_out["sanity_gates"] = gates
        frozen_out["updated_at"] = time.ctime()
        b2._atomic_write_json(frozen_out_path, frozen_out)
        run.mark_done({"n_subtasks": len(all_records), "sanity_all_passed": gates["all_passed"]})

        print(_format_mansy_summary(all_records))
        print(f"\nSanity Gates (all_passed={gates['all_passed']}):")
        for gname, gval in gates.items():
            if isinstance(gval, Mapping):
                print(f"  - {gname}: passed={gval.get('passed')}")
        if not gates["G1_finite_unit_norm"]["passed"]:
            raise RuntimeError("Sanity Gate G1 (finite & unit-norm) FAILED")
        if not gates["G4_mansy_training_sanity"]["passed"] and not args.quick:
            raise RuntimeError("Sanity Gate G4_mansy (finite losses & val < pi/2) FAILED")
        return 0

    # =====================================================================
    # MODE 2: TEST_FROZEN
    # =====================================================================
    assert frozen_path is not None
    frozen_dir = frozen_path.parent
    per_ds_fzn = frozen_spec.get("per_dataset", {})
    for ds in datasets:
        if ds not in per_ds_fzn:
            raise KeyError(f"{frozen_path} missing per_dataset[{ds!r}]")

    planned_test: list[tuple[str, str, str | None]] = []
    for ds in datasets:
        ds_splits = list(active_splits)
        if (
            explicit_splits is None
            and ds == "david_mmsys18"
            and (dataset_dir(ds, root=vpf_data_dir) / "splits" / "test_4vid.csv").is_file()
        ):
            ds_splits.append("test_4vid")
        for sp in ds_splits:
            parent_key = (
                b2._subtask_key(ds, "test", METHOD_KEY, SAL_SOURCE)
                if (ds == "david_mmsys18" and sp == "test_4vid" and "test" in ds_splits)
                else None
            )
            planned_test.append((ds, sp, parent_key))

    xu_test_planned = any(ds == "xu_pami18" and sp == "test" for ds, sp, _ in planned_test)
    main_cell_path = b4_tf._resolve_main_cell_path(args, res_root)
    if xu_test_planned and not main_cell_path.is_file():
        raise FileNotFoundError(
            f"Missing stored frozen main cell required for xu_pami18/test stop check: {main_cell_path}"
        )

    parent_pred_cache: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}

    for ds, sp, parent_key in planned_test:
        key = b2._subtask_key(ds, sp, METHOD_KEY, SAL_SOURCE)
        if key in done:
            log.info("Skipping completed test_frozen subtask %s", key)
            continue

        t0 = time.perf_counter()
        prov = b4_tf._test_provenance_for(ds, sp)
        fzn = per_ds_fzn[ds]
        m_hist = int(fzn["m_history"])

        if parent_key is not None:
            entries_t, _, gt_t, vid_ids_t, usr_ids_t, orig_idx_t = _get_windows(ds, "test", m_hist)
            entries_4 = [e for e in entries_t if e.video_id in set(DAVID_V_TEST_4VID)]
            mask = np.isin(np.asarray(vid_ids_t), list(DAVID_V_TEST_4VID))
            if not np.any(mask):
                raise RuntimeError(f"Cannot derive {key}: empty DAVID_V_TEST_4VID mask")

            if parent_key in parent_pred_cache:
                p_xyz_all, p_rec = parent_pred_cache[parent_key]
            else:
                p_npz = run.cell_path(parent_key)
                if not p_npz.is_file() or parent_key not in rec_by_key:
                    raise RuntimeError(f"Cannot derive {key} on resume: missing parent cell/record {parent_key}")
                with np.load(p_npz) as pd:
                    if "pred_xyz_q50" not in pd:
                        raise RuntimeError(f"Cannot derive {key} on resume: {p_npz} lacks pred_xyz_q50")
                    p_xyz_all = normalize_xyz(np.asarray(pd["pred_xyz_q50"], dtype=np.float64))
                p_rec = rec_by_key[parent_key]

            sub_vids = [v for v, m in zip(vid_ids_t, mask) if bool(m)]
            sub_usrs = [u for u, m in zip(usr_ids_t, mask) if bool(m)]
            sub_orig = orig_idx_t[mask]
            sub_pred = p_xyz_all[mask]
            sub_gt = gt_t[mask]
            prop_infer = (float(p_rec["latency_ms_per_origin"]) * float(sub_pred.shape[0])) / 1000.0

            rec, _ = _save_and_record_mansy_subtask(
                run=run,
                key=key,
                ds=ds,
                sp=sp,
                selected_config_id=str(p_rec["selected_config_id"]),
                m_history=int(p_rec["m_history"]),
                params=p_rec["params"],
                test_provenance=prov,
                derived_from_key=parent_key,
                entries=entries_4,
                pred_xyz_64=sub_pred,
                gt_xyz=sub_gt,
                vid_ids=sub_vids,
                usr_ids=sub_usrs,
                orig_idx=sub_orig,
                elapsed_sec=time.perf_counter() - t0,
                infer_sec=prop_infer,
                train_sec=p_rec.get("train_sec"),
                best_epoch=int(p_rec["best_epoch"]),
                n_params=int(p_rec["n_params"]),
                checkpoint_sha256=str(p_rec["checkpoint_sha256"]),
                checkpoint_relpath=str(p_rec["checkpoint_relpath"]),
                online_p50=p_rec.get("online_bs1_ms_p50"),
                online_p95=p_rec.get("online_bs1_ms_p95"),
                gpu_name=p_rec.get("gpu_name"),
                n_norm_fallbacks=0,
                save_preds=save_preds,
                extra_fields=None,
                cfg=cfg,
            )
            rec_by_key[key] = rec
            log.info(
                "Derived %s from %s | ortho@5s=%.4f mean_all=%.4f",
                key,
                parent_key,
                rec["ortho_rad_5s"],
                rec["ortho_rad_mean_all"],
            )
            continue

        ckpt_rel = str(fzn["checkpoint_relpath"])
        ckpt_path = (frozen_dir / ckpt_rel).resolve()
        ckpt_sha = str(fzn["checkpoint_sha256"])
        selected_cid = str(fzn["selected_config_id"])
        params_fzn = dict(fzn.get("params", {}))
        eval_bs = int(params_fzn.get("batch_size", batch_size))

        entries, hist_m, gt_m, vid_ids, usr_ids, orig_idx = _get_windows(ds, sp, m_hist)
        eval_ds = mm.MansyDataset(hist_m, gt_m)
        eval_res = mm.evaluate_mansy_checkpoint(
            checkpoint_path=ckpt_path,
            expected_sha256=ckpt_sha,
            eval_ds=eval_ds,
            eval_hist_xyz=hist_m,
            batch_size=eval_bs,
            device=args.device,
            latency_probe=bool(args.latency_probe),
            num_workers=eff_num_workers,
        )
        pred_out = eval_res["pred_xyz_64"]

        rec, _ = _save_and_record_mansy_subtask(
            run=run,
            key=key,
            ds=ds,
            sp=sp,
            selected_config_id=selected_cid,
            m_history=m_hist,
            params=params_fzn,
            test_provenance=prov,
            derived_from_key=None,
            entries=entries,
            pred_xyz_64=pred_out,
            gt_xyz=gt_m,
            vid_ids=vid_ids,
            usr_ids=usr_ids,
            orig_idx=orig_idx,
            elapsed_sec=time.perf_counter() - t0,
            infer_sec=float(eval_res["infer_sec"]),
            train_sec=fzn.get("train_sec_winner"),
            best_epoch=int(eval_res["best_epoch"]),
            n_params=int(eval_res["n_params"]),
            checkpoint_sha256=str(eval_res["checkpoint_sha256"]),
            checkpoint_relpath=ckpt_rel,
            online_p50=eval_res["online_bs1_ms_p50"],
            online_p95=eval_res["online_bs1_ms_p95"],
            gpu_name=eval_res["gpu_name"],
            n_norm_fallbacks=int(eval_res["n_norm_fallbacks"]),
            save_preds=save_preds,
            extra_fields={"frozen_spec_path": str(frozen_path)},
            cfg=cfg,
        )
        rec_by_key[key] = rec
        if ds == "david_mmsys18" and sp == "test":
            parent_pred_cache[key] = (pred_out, rec)
        log.info(
            "Evaluated %s (%s, M=%d) | ortho@1s=%.4f 5s=%.4f mean_all=%.4f bs1_p50=%s ms",
            key,
            selected_cid,
            m_hist,
            rec["ortho_rad_1s"],
            rec["ortho_rad_5s"],
            rec["ortho_rad_mean_all"],
            rec["online_bs1_ms_p50"],
        )

    final_done = run.done_keys()
    missing = [
        b2._subtask_key(ds, sp, METHOD_KEY, SAL_SOURCE)
        for ds, sp, _ in planned_test
        if b2._subtask_key(ds, sp, METHOD_KEY, SAL_SOURCE) not in final_done
    ]
    if missing:
        raise RuntimeError(f"Missing subtasks after test_frozen: {missing}")

    stop_check_summary: dict[str, Any] | None = None
    if xu_test_planned:
        xu_test_key = b2._subtask_key("xu_pami18", "test", METHOD_KEY, SAL_SOURCE)
        stop_check_summary = b4_tf.compute_video_clustered_stop_check(
            new_cell_path=run.cell_path(xu_test_key),
            main_cell_path=main_cell_path,
            n_boot=STOP_BOOTSTRAP_SAMPLES,
            seed=STOP_BOOTSTRAP_SEED,
            new_method=METHOD_KEY,
        )
        stop_check_summary["schema_version"] = "b4.mansy_mtio.stop_check.v1"
        b2._atomic_write_json(run.path / "stop_check_xu_test.json", stop_check_summary)
        log.info(
            "Stop check (xu_pami18/test vs main): stop_triggered=%s | delta_main_minus_new=%+.4f %s | "
            "delta_new_minus_main=%+.4f %s | wins_main=%d/%d",
            stop_check_summary["stop_triggered"],
            stop_check_summary["delta_main_minus_new"],
            stop_check_summary["ci95_main_minus_new"],
            stop_check_summary["delta_new_minus_main"],
            stop_check_summary["ci95_new_minus_main"],
            stop_check_summary["wins_videos_main_vs_new"],
            stop_check_summary["n_videos"],
        )

    all_records = run.read_metrics()
    run.mark_done(
        {
            "n_subtasks": len(all_records),
            "frozen_spec": str(frozen_path),
            "stop_triggered": None if stop_check_summary is None else stop_check_summary["stop_triggered"],
        }
    )
    print(_format_mansy_summary(all_records))
    if stop_check_summary is not None:
        print(
            f"\nStop Check (xu_pami18/test): stop_triggered={stop_check_summary['stop_triggered']} | "
            f"delta_main_minus_new={stop_check_summary['delta_main_minus_new']:+.4f} "
            f"{stop_check_summary['ci95_main_minus_new']} | "
            f"delta_new_minus_main={stop_check_summary['delta_new_minus_main']:+.4f} "
            f"{stop_check_summary['ci95_new_minus_main']} | "
            f"wins_main={stop_check_summary['wins_videos_main_vs_new']}/{stop_check_summary['n_videos']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
