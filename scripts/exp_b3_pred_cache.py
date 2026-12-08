#!/usr/bin/env python3
"""Materialize val prediction arrays (`pred_xyz_q50`) for frozen Batch 2 baselines.

Reads frozen `cub360_style` configs (no 672-grid re-search) and optionally frozen
neural checkpoints (SHA-256 verified, zero re-training) on `val` splits only, saving
standard cell `.npz` files with `pred_xyz_q50`, `origin_video_ids`, `origin_user_ids`,
and `origin_indices` into `exp_b3_pred_cache/<run_name>/`.

Strictly refuses `test` splits and any input path containing `"test"`.
"""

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

from vpf.baselines_ext import (
    CUB360_M_LR,
    build_cub360_reference_pool,
    format_tau_knn,
    parse_tau_knn,
    predict_cub360_style,
    probe_cub360_latency_bs1,
)
from vpf.data import (
    DATASETS,
    SplitEntry,
    data_root,
    load_split,
    load_split_windows_with_indices,
    select_quick_subset,
)
from vpf.io_utils import RunDir, _jsonable, results_root, setup_logging
from vpf.metrics import aggregate_horizon_metrics, fibonacci_sphere, orthodromic_distance_rad
from vpf.neighbor_blend import B3_ALL_DATASETS, FROZEN_CUB360_CONFIGS
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, normalize_xyz
from vpf.saliency import get_u_train_users, validate_sal_source

log = logging.getLogger("vpf.exp_b3_pred_cache")

SUPPORTED_METHODS: tuple[str, ...] = ("cub360_style", "pos_transformer", "pos_lstm", "track_pytorch")
NEURAL_METHODS: tuple[str, ...] = ("pos_transformer", "pos_lstm", "track_pytorch")


def _parse_tokens(values: Sequence[str] | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if not values:
        return default
    out: list[str] = []
    for item in values:
        for tok in item.split(","):
            tok = tok.strip()
            if tok and tok not in out:
                out.append(tok)
    return tuple(out)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _parse_dir_specs(
    raw_items: Sequence[str] | None,
    default_paths: Sequence[Path],
    *,
    flag_name: str,
) -> tuple[list[Path], dict[str, list[Path]]]:
    tokens = _parse_tokens(raw_items, ()) if raw_items else tuple(str(p) for p in default_paths)
    global_dirs: list[Path] = []
    per_ds: dict[str, list[Path]] = {}
    for tok in tokens:
        if "=" in tok and tok.split("=", 1)[0] in DATASETS:
            ds_name, raw_p = tok.split("=", 1)
            p = Path(raw_p).expanduser()
            if "test" in p.name.lower():
                raise ValueError(f"Refusing test path {p} in {flag_name} (pred_cache is val-only)")
            per_ds.setdefault(ds_name, []).append(p)
        else:
            p = Path(tok).expanduser()
            if "test" in p.name.lower():
                raise ValueError(f"Refusing test path {p} in {flag_name} (pred_cache is val-only)")
            global_dirs.append(p)
    return global_dirs, per_ds


def _candidate_dirs(ds: str, global_dirs: Sequence[Path], per_ds: Mapping[str, Sequence[Path]]) -> list[Path]:
    return [*per_ds.get(ds, ()), *global_dirs]


def _load_frozen_specs(
    ds: str,
    explicit_specs: Sequence[Path],
    dir_specs: tuple[list[Path], dict[str, list[Path]]],
) -> list[tuple[Path, dict[str, Any]]]:
    out: list[tuple[Path, dict[str, Any]]] = []
    seen: set[Path] = set()
    for p in explicit_specs:
        rp = p.expanduser().resolve()
        if "test" in rp.parent.name.lower() or "test" in rp.name.lower():
            raise ValueError(f"Refusing test frozen spec {rp} in pred_cache")
        if rp.is_file() and rp not in seen:
            seen.add(rp)
            out.append((rp.parent, json.loads(rp.read_text(encoding="utf-8"))))
    for rdir in _candidate_dirs(ds, *dir_specs):
        fp = (rdir / "frozen_baselines.json").resolve()
        if fp.is_file() and fp not in seen:
            seen.add(fp)
            out.append((rdir, json.loads(fp.read_text(encoding="utf-8"))))
    return out


def _resolve_cub360_frozen_config(
    ds: str,
    specs: Sequence[tuple[Path, Mapping[str, Any]]],
    *,
    allow_custom_frozen: bool,
) -> dict[str, Any]:
    spec_cfg: dict[str, Any] | None = None
    for _, sp in specs:
        c = sp.get("cub360_style", {}).get(ds)
        if c:
            spec_cfg = dict(c)
            break

    locked_cfg = FROZEN_CUB360_CONFIGS.get(ds)
    if spec_cfg is not None:
        normalized = {
            "knn_mode": str(spec_cfg["knn_mode"]),
            "K": int(spec_cfg["K"]),
            "tau_knn": format_tau_knn(parse_tau_knn(spec_cfg["tau_knn"])),
            "rho": float(spec_cfg["rho"]),
            "tau_mix": float(spec_cfg["tau_mix"]),
        }
        if locked_cfg is not None and not allow_custom_frozen:
            expected = {
                "knn_mode": str(locked_cfg["knn_mode"]),
                "K": int(locked_cfg["K"]),
                "tau_knn": format_tau_knn(parse_tau_knn(locked_cfg["tau_knn"])),
                "rho": float(locked_cfg["rho"]),
                "tau_mix": float(locked_cfg["tau_mix"]),
            }
            if normalized != expected:
                raise AssertionError(
                    f"frozen_baselines.json cub360_style[{ds}]={normalized} != locked {expected}"
                )
        return normalized

    if locked_cfg is None:
        raise KeyError(f"No frozen cub360_style config available for dataset {ds!r}")
    return dict(locked_cfg)


def _crosscheck_existing_b2_cell(
    *,
    ds: str,
    key: str,
    dir_specs: tuple[list[Path], dict[str, list[Path]]],
    entries: Sequence[SplitEntry],
    new_trace_errs: np.ndarray,
    new_trace_vids: np.ndarray,
    new_trace_usrs: np.ndarray,
    new_mean_all: float,
    quick: bool,
) -> dict[str, Any] | None:
    if quick:
        return None
    for rdir in _candidate_dirs(ds, *dir_specs):
        cpath = rdir / "cells" / f"{key}.npz"
        if not cpath.is_file():
            continue
        with np.load(cpath) as d:
            old_tr = np.asarray(d["trace_ortho_rad_mean"], dtype=np.float64)
            old_vids = [str(v) for v in d["trace_video_ids"].tolist()]
            old_usrs = [str(u) for u in d["trace_user_ids"].tolist()]
        old_map = {(v, u): old_tr[i] for i, (v, u) in enumerate(zip(old_vids, old_usrs))}
        new_arr = np.asarray(new_trace_errs, dtype=np.float64)
        new_map = {
            (str(v), str(u)): new_arr[i]
            for i, (v, u) in enumerate(zip(new_trace_vids.tolist(), new_trace_usrs.tolist()))
        }
        exp_keys = [(str(e.video_id), str(e.user_id)) for e in entries]
        if set(old_map) != set(exp_keys) or set(new_map) != set(exp_keys):
            raise AssertionError(f"Trace mismatch vs existing B2 cell {cpath}")
        old_aligned = np.stack([old_map[k] for k in exp_keys], axis=0)
        new_aligned = np.stack([new_map[k] for k in exp_keys], axis=0)
        max_tr_diff = float(np.max(np.abs(new_aligned - old_aligned)))
        old_mean = float(np.mean(np.asarray(old_aligned, dtype=np.float64)))
        if max_tr_diff >= 1e-4:
            raise AssertionError(
                f"Materialized {key} diverges from {cpath} by max_trace_diff={max_tr_diff:.4e} >= 1e-4 rad"
            )
        return {
            "ref_cell_path": str(cpath),
            "ref_mean_all": old_mean,
            "new_mean_all": float(new_mean_all),
            "abs_mean_diff": abs(float(new_mean_all) - old_mean),
            "max_trace_diff_rad": max_tr_diff,
        }
    return None


def _save_pred_cell(
    *,
    run: RunDir,
    key: str,
    ds: str,
    method: str,
    sal_source: str,
    m_history: int,
    params: Mapping[str, Any],
    entries: Sequence[SplitEntry],
    pred_xyz_64: np.ndarray,
    gt_xyz: np.ndarray,
    vid_ids: Sequence[str],
    usr_ids: Sequence[str],
    orig_idx: np.ndarray,
    pred_dtype: str,
    elapsed_sec: float,
    infer_sec: float,
    online_p50: float | None,
    online_p95: float | None,
    checkpoint_sha256: str | None,
    cfg: ProtocolConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not np.all(np.isfinite(pred_xyz_64)):
        raise ValueError(f"Non-finite predictions in {key}")
    max_norm_err = float(np.max(np.abs(np.linalg.norm(pred_xyz_64, axis=-1) - 1.0)))
    if max_norm_err >= 1e-6:
        raise ValueError(f"Predictions not unit-normalized in {key}: max_norm_err={max_norm_err:.3e}")

    np_dtype = np.float32 if pred_dtype == "float32" else np.float16
    pred_stored = pred_xyz_64.astype(np_dtype)
    pred_roundtrip = normalize_xyz(pred_stored.astype(np.float64))
    max_quant_shift = float(np.max(orthodromic_distance_rad(pred_roundtrip, pred_xyz_64)))
    rt_mean_all = float(np.mean(orthodromic_distance_rad(pred_roundtrip, gt_xyz)))

    agg = aggregate_horizon_metrics(pred_xyz_64, gt_xyz, video_ids=vid_ids, user_ids=usr_ids, cfg=cfg)
    arrays = dict(agg["arrays"])
    arrays.update(
        {
            "pred_xyz_q50": pred_stored,
            "origin_video_ids": np.asarray([str(v) for v in vid_ids], dtype=str),
            "origin_user_ids": np.asarray([str(u) for u in usr_ids], dtype=str),
            "origin_indices": np.asarray(orig_idx, dtype=np.int64),
        }
    )
    run.save_arrays(key, **arrays)

    rec: dict[str, Any] = {
        "key": key,
        "dataset": ds,
        "split": "val",
        "method": method,
        "sal_source": sal_source,
        "m_history": int(m_history),
        "params": dict(params),
        "pred_dtype": pred_dtype,
        "checkpoint_sha256": checkpoint_sha256,
        "n_videos": len({e.video_id for e in entries}),
        "n_users": len({e.user_id for e in entries}),
        "n_traces": len(entries),
        "n_origins": int(pred_xyz_64.shape[0]),
        "elapsed_sec": round(float(elapsed_sec), 4),
        "infer_sec": round(float(infer_sec), 6),
        "online_bs1_ms_p50": online_p50,
        "online_bs1_ms_p95": online_p95,
        "max_norm_err": max_norm_err,
        "max_quant_shift_rad": max_quant_shift,
        "roundtrip_ortho_rad_mean_all": rt_mean_all,
        **agg["summary"],
    }
    run.append_metrics(rec)
    return rec, {
        "trace_ortho_rad_mean": agg["arrays"]["trace_ortho_rad_mean"],
        "trace_video_ids": agg["arrays"]["trace_video_ids"],
        "trace_user_ids": agg["arrays"]["trace_user_ids"],
        "rec": rec,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize val pred_xyz_q50 arrays for Batch 3 fusion.")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets (default: all 3).")
    parser.add_argument("--splits", nargs="+", default=None, help="Hard-locked to val only.")
    parser.add_argument("--methods", nargs="+", default=None, help="Methods (default: cub360_style).")
    parser.add_argument("--include-neural", action="store_true", help="Also materialize frozen neural val preds.")
    parser.add_argument("--sal-source", type=str, default="gt_sal")
    parser.add_argument("--b2-baselines-dirs", nargs="+", default=None)
    parser.add_argument("--b2-frozen-specs", nargs="+", default=None)
    parser.add_argument("--allow-custom-frozen", action="store_true")
    parser.add_argument("--pred-dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--latency-probe", action="store_true", default=False)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="auto")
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
    sal_source = validate_sal_source(args.sal_source)

    if args.splits is not None:
        sp_toks = _parse_tokens(args.splits, ("val",))
        if any(sp != "val" for sp in sp_toks):
            raise ValueError(f"exp_b3_pred_cache only supports val split; got {sp_toks}")

    run_name = args.run_name or ("quick" if args.quick else "val_preds")
    run = RunDir("exp_b3_pred_cache", run_name, root=res_root)

    if args.summary_only:
        recs = run.read_metrics()
        if not recs:
            raise FileNotFoundError(f"No metrics found in {run.metrics_file}")
        for r in recs:
            print(
                f"{r['key']:48s} | dtype={r.get('pred_dtype')} | "
                f"1s={r['ortho_rad_1s']:.4f} 5s={r['ortho_rad_5s']:.4f} mean_all={r['ortho_rad_mean_all']:.4f}"
            )
        return 0

    datasets = _parse_tokens(args.datasets, B3_ALL_DATASETS)
    for ds in datasets:
        if ds not in DATASETS:
            raise ValueError(f"Unknown dataset {ds!r}; choose from {sorted(DATASETS)}")

    req_methods = _parse_tokens(args.methods, ("cub360_style",))
    if req_methods == ("all",):
        methods = SUPPORTED_METHODS
    else:
        methods_list = list(req_methods)
        if args.include_neural:
            for nm in NEURAL_METHODS:
                if nm not in methods_list:
                    methods_list.append(nm)
        methods = tuple(methods_list)
    for m in methods:
        if m not in SUPPORTED_METHODS:
            raise ValueError(f"Unknown method {m!r}; supported: {SUPPORTED_METHODS}")

    default_b2 = [res_root / "exp_b2_baselines" / "val_cal", res_root / "exp_b2_baselines" / "val_cal_xu"]
    b2_dirs = _parse_dir_specs(args.b2_baselines_dirs, default_b2, flag_name="--b2-baselines-dirs")
    explicit_specs = [Path(p) for p in (args.b2_frozen_specs or ())]
    vpf_data_dir = (args.data_dir or data_root()).expanduser()

    setup_logging(run.path / "log.txt")
    config_payload = {
        "protocol": dataclasses.asdict(cfg),
        "split": "val",
        "quick": bool(args.quick),
        "datasets": list(datasets),
        "methods": list(methods),
        "sal_source": sal_source,
        "pred_dtype": args.pred_dtype,
        "allow_custom_frozen": bool(args.allow_custom_frozen),
    }
    run.write_config(
        config_payload,
        resume=args.resume,
        ignore_keys=("datasets", "methods", "latency_probe", "batch_size", "device"),
    )

    done = run.done_keys() if args.resume else set()
    rec_by_key = {str(r["key"]): r for r in run.read_metrics()}
    verification: dict[str, Any] = {}
    planned_keys: list[str] = []

    needs_neural = any(m in NEURAL_METHODS for m in methods)
    nb: Any = None
    if needs_neural:
        import vpf.neural_baselines as nb_mod

        nb = nb_mod
    q_arr = fibonacci_sphere(cfg.FOV_QUADRATURE_POINTS) if "track_pytorch" in methods else None

    window_cache: dict[tuple[str, int], tuple[list[SplitEntry], np.ndarray, np.ndarray, list[str], list[str], np.ndarray]] = {}

    def _get_val_windows(ds: str, m_hist: int):
        ck = (ds, int(m_hist))
        if ck not in window_cache:
            entries = load_split(ds, "val", root=vpf_data_dir)
            if args.quick:
                entries = select_quick_subset(entries, max_videos=2, max_users=5)
            hist, gt, vids, usrs, orig_idx = load_split_windows_with_indices(
                ds, entries, m_history=int(m_hist), horizon=cfg.HORIZON_STEPS, root=vpf_data_dir, cfg=cfg
            )
            window_cache[ck] = (entries, hist, gt, vids, usrs, orig_idx)
        return window_cache[ck]

    for ds in datasets:
        specs = _load_frozen_specs(ds, explicit_specs, b2_dirs)

        if "cub360_style" in methods:
            key = f"{ds}__val__cub360_style__{sal_source}"
            planned_keys.append(key)
            if key in done and key in rec_by_key and run.cell_path(key).is_file():
                log.info("Skipping completed pred_cache subtask %s", key)
            else:
                if sal_source != "gt_sal":
                    raise ValueError("cub360_style is only defined for sal_source='gt_sal'")
                t0 = time.perf_counter()
                fzn_cub = _resolve_cub360_frozen_config(
                    ds, specs, allow_custom_frozen=bool(args.allow_custom_frozen)
                )
                entries, hist_5, gt_5, vids, usrs, orig_idx = _get_val_windows(ds, CUB360_M_LR)
                u_train = get_u_train_users(ds, root=vpf_data_dir)
                eval_users = {str(e.user_id) for e in entries}
                if not eval_users.issubset(set(u_train)):
                    raise AssertionError(
                        f"CUB360 val leakage guard: {sorted(eval_users - set(u_train))} not in U_train"
                    )
                ref_pool = build_cub360_reference_pool(
                    ds, split="val", entries=entries, u_train_users=u_train, u_test_users=None,
                    root=vpf_data_dir, cfg=cfg,
                )
                for vid in sorted({e.video_id for e in entries}):
                    for uid in eval_users:
                        if uid not in ref_pool[vid]["user_index"]:
                            raise AssertionError(f"Missing {uid} in ref_pool[{vid}] for LOO check")

                t_inf0 = time.perf_counter()
                pred_cub = predict_cub360_style(
                    hist_xyz=hist_5,
                    video_ids=vids,
                    user_ids=usrs,
                    origin_indices=orig_idx,
                    ref_pool=ref_pool,
                    knn_mode=str(fzn_cub["knn_mode"]),
                    K=int(fzn_cub["K"]),
                    tau_knn=fzn_cub["tau_knn"],
                    rho=float(fzn_cub["rho"]),
                    tau_mix=float(fzn_cub["tau_mix"]),
                    horizon=cfg.HORIZON_STEPS,
                    dt=cfg.SAMPLING_RATE_SEC,
                )
                infer_sec = time.perf_counter() - t_inf0

                p50, p95 = (None, None)
                if args.latency_probe:
                    p50, p95 = probe_cub360_latency_bs1(
                        hist_xyz=hist_5, video_ids=vids, user_ids=usrs, origin_indices=orig_idx,
                        ref_pool=ref_pool, params=fzn_cub, horizon=cfg.HORIZON_STEPS, dt=cfg.SAMPLING_RATE_SEC,
                    )

                rec, saved_meta = _save_pred_cell(
                    run=run, key=key, ds=ds, method="cub360_style", sal_source=sal_source,
                    m_history=CUB360_M_LR, params=fzn_cub, entries=entries, pred_xyz_64=pred_cub,
                    gt_xyz=gt_5, vid_ids=vids, usr_ids=usrs, orig_idx=orig_idx,
                    pred_dtype=args.pred_dtype, elapsed_sec=time.perf_counter() - t0, infer_sec=infer_sec,
                    online_p50=p50, online_p95=p95, checkpoint_sha256=None, cfg=cfg,
                )
                rec_by_key[key] = rec
                xcheck = _crosscheck_existing_b2_cell(
                    ds=ds, key=key, dir_specs=b2_dirs, entries=entries,
                    new_trace_errs=saved_meta["trace_ortho_rad_mean"],
                    new_trace_vids=saved_meta["trace_video_ids"],
                    new_trace_usrs=saved_meta["trace_user_ids"],
                    new_mean_all=rec["ortho_rad_mean_all"], quick=bool(args.quick),
                )
                verification[key] = {
                    "frozen_config": fzn_cub,
                    "max_quant_shift_rad": rec["max_quant_shift_rad"],
                    "b2_crosscheck": xcheck,
                }
                log.info(
                    "Materialized %s | mean_all=%.6f 1s=%.4f 5s=%.4f | xcheck=%s",
                    key, rec["ortho_rad_mean_all"], rec["ortho_rad_1s"], rec["ortho_rad_5s"],
                    None if xcheck is None else f"diff={xcheck['abs_mean_diff']:.2e}",
                )

        for nm in [m for m in methods if m in NEURAL_METHODS]:
            assert nb is not None
            sal_for_m = "none" if nm in ("pos_lstm", "pos_transformer") else sal_source
            key = f"{ds}__val__{nm}__{sal_for_m}"
            planned_keys.append(key)
            if key in done and key in rec_by_key and run.cell_path(key).is_file():
                log.info("Skipping completed pred_cache subtask %s", key)
                continue

            fzn_key = f"{ds}__{nm}__{sal_for_m}"
            found_spec: tuple[Path, Mapping[str, Any]] | None = None
            for rdir, sp_dict in specs:
                if fzn_key in sp_dict.get("neural", {}):
                    found_spec = (rdir, sp_dict["neural"][fzn_key])
                    break
            if found_spec is None:
                raise KeyError(f"Missing frozen neural spec {fzn_key!r} in --b2-baselines-dirs / --b2-frozen-specs")

            rdir_sp, fzn_n = found_spec
            m_hist = int(fzn_n["m_history"])
            ckpt_path = (rdir_sp / str(fzn_n["checkpoint_relpath"])).resolve()
            ckpt_sha = str(fzn_n["checkpoint_sha256"])

            t0 = time.perf_counter()
            entries, hist_m, gt_m, vids, usrs, orig_idx = _get_val_windows(ds, m_hist)
            if nm in ("pos_lstm", "pos_transformer"):
                eval_ds = nb.PosOnlyDataset(hist_m, gt_m)
            else:
                eval_ds = nb.TrackDataset(
                    dataset=ds, split="val", entries=entries, sal_source=sal_for_m,
                    data_dir=vpf_data_dir, m_history=m_hist, horizon=cfg.HORIZON_STEPS, cfg=cfg, q_arr=q_arr,
                )
            eval_res = nb.evaluate_neural_checkpoint(
                checkpoint_path=ckpt_path,
                expected_sha256=ckpt_sha,
                eval_ds=eval_ds,
                eval_hist_xyz=hist_m,
                batch_size=int(args.batch_size),
                device=args.device,
                latency_probe=bool(args.latency_probe),
            )
            rec, saved_meta = _save_pred_cell(
                run=run, key=key, ds=ds, method=nm, sal_source=sal_for_m,
                m_history=m_hist, params={"m_history": m_hist, "checkpoint_relpath": str(fzn_n["checkpoint_relpath"])},
                entries=entries, pred_xyz_64=eval_res["pred_xyz_64"],
                gt_xyz=gt_m, vid_ids=vids, usr_ids=usrs, orig_idx=orig_idx,
                pred_dtype=args.pred_dtype, elapsed_sec=time.perf_counter() - t0,
                infer_sec=float(eval_res["infer_sec"]),
                online_p50=eval_res["online_bs1_ms_p50"],
                online_p95=eval_res["online_bs1_ms_p95"],
                checkpoint_sha256=str(eval_res["checkpoint_sha256"]),
                cfg=cfg,
            )
            rec_by_key[key] = rec
            xcheck = _crosscheck_existing_b2_cell(
                ds=ds, key=key, dir_specs=b2_dirs, entries=entries,
                new_trace_errs=saved_meta["trace_ortho_rad_mean"],
                new_trace_vids=saved_meta["trace_video_ids"],
                new_trace_usrs=saved_meta["trace_user_ids"],
                new_mean_all=rec["ortho_rad_mean_all"], quick=bool(args.quick),
            )
            verification[key] = {
                "checkpoint_sha256": ckpt_sha,
                "max_quant_shift_rad": rec["max_quant_shift_rad"],
                "b2_crosscheck": xcheck,
            }
            log.info(
                "Materialized %s | mean_all=%.6f | xcheck=%s",
                key, rec["ortho_rad_mean_all"],
                None if xcheck is None else f"diff={xcheck['abs_mean_diff']:.2e}",
            )

    missing = [k for k in planned_keys if k not in run.done_keys()]
    if missing:
        raise RuntimeError(f"Missing pred_cache subtasks: {missing}")

    _atomic_write_json(run.path / "verification_report.json", verification)
    run.mark_done({"n_subtasks": len(planned_keys), "pred_dtype": args.pred_dtype})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
