#!/usr/bin/env python3
"""Prepare and cache leak-free 5 Hz spherical saliency maps (`gt_sal` and `cb_sal`)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vpf.cb_sal import (
    CB_SAL_DEFAULT_METHOD,
    CB_SAL_METHODS,
    CB_SAL_WORK_HEIGHT,
    CB_SAL_WORK_WIDTH,
    build_and_cache_cb_sal,
)
from vpf.data import DATASETS, PRIMARY_DATASETS, data_root, dataset_dir
from vpf.protocol import DEFAULT_PROTOCOL
from vpf.saliency import (
    build_and_cache_gt_sal,
    probe_cb_sal_sources,
    saliency_dir,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build/cache 5 Hz spherical saliency maps (gt_sal / cb_sal).")
    parser.add_argument(
        "--dataset",
        choices=[*sorted(DATASETS), "all"],
        default="all",
        help="Dataset to prepare ('all' prepares david_mmsys18 and fan_nossdav17).",
    )
    parser.add_argument(
        "--signal",
        choices=["gt_sal", "cb_sal", "all"],
        default="gt_sal",
        help="Saliency signal to prepare/probe (default: gt_sal).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Target data root directory (default: $VPF_DATA_DIR or ./data).",
    )
    parser.add_argument(
        "--stimuli",
        type=Path,
        default=None,
        help=(
            "Path to equirectangular stimuli directory, .zip, or .tar/.tar.gz archive for --signal cb_sal. "
            "When --dataset all, may point to a directory containing <dataset> subdirs/archives."
        ),
    )
    parser.add_argument(
        "--cb-method",
        choices=list(CB_SAL_METHODS),
        default=CB_SAL_DEFAULT_METHOD,
        help=f"Content-based saliency algorithm for cb_sal (default: {CB_SAL_DEFAULT_METHOD}).",
    )
    parser.add_argument(
        "--work-width",
        type=int,
        default=CB_SAL_WORK_WIDTH,
        help=f"Equirectangular working width for cb_sal extraction (default: {CB_SAL_WORK_WIDTH}).",
    )
    parser.add_argument(
        "--work-height",
        type=int,
        default=CB_SAL_WORK_HEIGHT,
        help=f"Equirectangular working height for cb_sal extraction (default: {CB_SAL_WORK_HEIGHT}).",
    )
    parser.add_argument(
        "--videos",
        nargs="+",
        default=None,
        help="Optional subset of video IDs to process.",
    )
    parser.add_argument("--quick", action="store_true", help="Prepare only quick-subset videos (2 val + 2 test).")
    parser.add_argument("--force", action="store_true", help="Recompute existing cached saliency files.")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Allow partial cb_sal extraction when some stimuli videos are absent.",
    )
    parser.add_argument(
        "--probe-cb-sal",
        action="store_true",
        help="Run non-interactive HTTP check for optional CB_Sal candidate sources.",
    )
    return parser.parse_args(argv)


def _load_existing_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _resolve_stimuli_for_dataset(ds: str, stimuli_arg: Path | None, target_root: Path, multi_ds: bool) -> Path | None:
    if stimuli_arg is not None:
        p = stimuli_arg.expanduser()
        if multi_ds and p.is_dir():
            sub = p / ds
            if sub.exists():
                return sub
        return p
    auto_dir = dataset_dir(ds, root=target_root) / "raw" / "stimuli"
    if auto_dir.is_dir():
        return auto_dir
    return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target_root = (args.data_dir or data_root()).expanduser()
    datasets = list(PRIMARY_DATASETS) if args.dataset == "all" else [args.dataset]
    signals = ["gt_sal", "cb_sal"] if args.signal == "all" else [args.signal]

    for ds in datasets:
        meta_dir = dataset_dir(ds, root=target_root) / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = meta_dir / "saliency_manifest.json"
        manifest = _load_existing_manifest(manifest_path)
        manifest.setdefault("dataset", ds)
        manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        signals_block = manifest.setdefault("signals", {})

        if "gt_sal" in signals:
            gt_info = build_and_cache_gt_sal(
                ds,
                root=target_root,
                videos=args.videos,
                quick=args.quick,
                force=args.force,
                cfg=DEFAULT_PROTOCOL,
            )
            signals_block["gt_sal"] = gt_info
            print(
                f"[saliency] {ds} gt_sal: {gt_info['n_videos']} videos "
                f"(built={gt_info['n_built']}, skipped={gt_info['n_skipped']}, U_train={gt_info['u_train_count']})"
            )

        if "cb_sal" in signals:
            cb_dir = saliency_dir(ds, signal="cb_sal", root=target_root)
            stim_path = _resolve_stimuli_for_dataset(ds, args.stimuli, target_root, multi_ds=len(datasets) > 1)
            if stim_path is not None:
                cb_info = build_and_cache_cb_sal(
                    ds,
                    stim_path,
                    root=target_root,
                    videos=args.videos,
                    method=args.cb_method,
                    quick=args.quick,
                    force=args.force,
                    cfg=DEFAULT_PROTOCOL,
                    width=args.work_width,
                    height=args.work_height,
                    allow_missing=args.allow_missing,
                )
                print(
                    f"[saliency] {ds} cb_sal ({cb_info['method']}): {cb_info['n_videos']} videos "
                    f"(built={cb_info['n_built']}, skipped={cb_info['n_skipped']}, status={cb_info['status']})"
                )
            else:
                existing_cb = sorted(cb_dir.glob("*.npz")) if cb_dir.is_dir() else []
                if existing_cb:
                    cb_info = {
                        "dataset": ds,
                        "signal": "cb_sal",
                        "status": "active",
                        "saliency_dir": str(cb_dir),
                        "n_videos": len(existing_cb),
                        "videos": [p.stem for p in existing_cb],
                    }
                elif args.probe_cb_sal:
                    cb_info = probe_cb_sal_sources(ds)
                    cb_info["saliency_dir"] = str(cb_dir)
                else:
                    cb_info = {
                        "dataset": ds,
                        "signal": "cb_sal",
                        "status": "missing_stimuli",
                        "saliency_dir": str(cb_dir),
                        "note": (
                            "No stimuli path provided and no pre-extracted cb_sal .npz files present; "
                            "pass --stimuli <dir|zip|tar.gz> to extract or --probe-cb-sal to check upstream URLs."
                        ),
                    }
                print(f"[saliency] {ds} cb_sal: status={cb_info['status']}")
            signals_block["cb_sal"] = cb_info

        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
