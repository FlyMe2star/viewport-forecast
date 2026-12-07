#!/usr/bin/env python3
"""Prepare 5 Hz unit-sphere datasets, leak-free splits, and provenance manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from vpf.data import (
    DATASETS,
    PRIMARY_DATASETS,
    build_dataset_splits,
    data_root,
    dataset_dir,
    discover_sampled_traces,
    load_trace,
    write_split_csv,
)
from vpf.protocol import DEFAULT_PROTOCOL

TRACK_GITLAB_URL = "https://gitlab.com/miguelfromeror/head-motion-prediction.git"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _sampled_tree_sha256(sampled_dir: Path) -> str:
    h = hashlib.sha256()
    files = sorted(
        p for p in sampled_dir.rglob("*") if p.is_file() and not p.name.startswith(".")
    )
    for p in files:
        rel = p.relative_to(sampled_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b":")
        h.update(_file_sha256(p).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _copy_or_link(src: Path, dst: Path, mode: str, force: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if not force:
            return
        dst.unlink()
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def _count_nonempty_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for ln in f if ln.strip())


def _write_trimmed_trace(src: Path, dst: Path, max_rows: int, force: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if not force:
            return
        dst.unlink()
    lines = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tmp = dst.with_suffix(".tmp")
    tmp.write_text("\n".join(lines[:max_rows]) + "\n", encoding="utf-8")
    tmp.replace(dst)


def _unlink_dir_entries(path: Path) -> None:
    """Remove a directory tree safely without following symlinks outside it."""
    if not path.exists():
        return
    for item in path.iterdir():
        if item.is_symlink() or item.is_file():
            item.unlink()
        elif item.is_dir():
            _unlink_dir_entries(item)
    path.rmdir()


def _sanitize_xu_sampled_dir(
    sampled_dir: Path,
    min_steps_req: int,
) -> tuple[list[dict[str, object]], int, list[dict[str, object]]]:
    """Filter <56-step videos and trim per-video traces longer than `T_common(v)` in place."""
    excluded_videos: list[dict[str, object]] = []
    trimmed_videos: list[dict[str, object]] = []
    n_trimmed_total = 0

    for vid_dir in sorted(p for p in sampled_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        trace_files = sorted(p for p in vid_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        if not trace_files:
            continue
        row_counts: dict[Path, int] = {}
        for tf in trace_files:
            if tf.suffix == ".npz":
                import numpy as np

                with np.load(tf) as d:
                    row_counts[tf] = int(d["timestamps"].shape[0])
            else:
                row_counts[tf] = _count_nonempty_lines(tf)
        min_steps_v = min(row_counts.values())
        max_steps_v = max(row_counts.values())
        if min_steps_v < min_steps_req:
            excluded_videos.append(
                {
                    "video_id": vid_dir.name,
                    "min_steps": int(min_steps_v),
                    "reason": f"n_steps < {min_steps_req} (0 valid origins)",
                }
            )
            _unlink_dir_entries(vid_dir)
            continue

        if max_steps_v > min_steps_v:
            n_trimmed_vid = 0
            for tf in trace_files:
                if row_counts[tf] > min_steps_v:
                    if tf.suffix == ".npz":
                        import numpy as np

                        with np.load(tf) as d:
                            t_arr = d["timestamps"][:min_steps_v]
                            xyz_arr = d["xyz"][:min_steps_v]
                        tmp = tf.with_suffix(".tmp.npz")
                        np.savez_compressed(tmp, timestamps=t_arr, xyz=xyz_arr)
                        tmp.replace(tf)
                    else:
                        lines = [ln for ln in tf.read_text(encoding="utf-8").splitlines() if ln.strip()]
                        tmp = tf.with_suffix(".tmp")
                        tmp.write_text("\n".join(lines[:min_steps_v]) + "\n", encoding="utf-8")
                        tmp.replace(tf)
                    n_trimmed_vid += 1
                    n_trimmed_total += 1
            trimmed_videos.append(
                {
                    "video_id": vid_dir.name,
                    "n_trimmed_traces": int(n_trimmed_vid),
                    "common_steps": int(min_steps_v),
                    "max_original_steps": int(max_steps_v),
                }
            )
    return excluded_videos, n_trimmed_total, trimmed_videos


def _import_from_track_subdir(
    track_ds_dir: Path,
    dst_ds_dir: Path,
    link_mode: str,
    force: bool,
    dataset: str = "",
    min_steps_req: int = 0,
) -> tuple[int, list[dict[str, object]], int, list[dict[str, object]]]:
    src_sampled = track_ds_dir / "sampled_dataset"
    if not src_sampled.is_dir():
        raise FileNotFoundError(f"Expected sampled_dataset directory under {track_ds_dir}")

    dst_sampled = dst_ds_dir / "sampled"
    dst_sampled.mkdir(parents=True, exist_ok=True)
    n_files = 0
    excluded_videos: list[dict[str, object]] = []
    trimmed_videos: list[dict[str, object]] = []
    n_trimmed_total = 0

    for vid_dir in sorted(p for p in src_sampled.iterdir() if p.is_dir() and not p.name.startswith(".")):
        trace_files = sorted(p for p in vid_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        if not trace_files:
            continue

        if dataset == "xu_pami18":
            row_counts = {tf: _count_nonempty_lines(tf) for tf in trace_files}
            min_steps_v = min(row_counts.values())
            max_steps_v = max(row_counts.values())
            if min_steps_req > 0 and min_steps_v < min_steps_req:
                excluded_videos.append(
                    {
                        "video_id": vid_dir.name,
                        "min_steps": int(min_steps_v),
                        "reason": f"n_steps < {min_steps_req} (0 valid origins)",
                    }
                )
                if force:
                    _unlink_dir_entries(dst_sampled / vid_dir.name)
                continue

            n_trimmed_vid = 0
            for tf in trace_files:
                dst_path = dst_sampled / vid_dir.name / tf.name
                if row_counts[tf] > min_steps_v:
                    _write_trimmed_trace(tf, dst_path, min_steps_v, force=force)
                    n_trimmed_vid += 1
                    n_trimmed_total += 1
                else:
                    _copy_or_link(tf, dst_path, link_mode, force)
                n_files += 1
            if n_trimmed_vid > 0:
                trimmed_videos.append(
                    {
                        "video_id": vid_dir.name,
                        "n_trimmed_traces": int(n_trimmed_vid),
                        "common_steps": int(min_steps_v),
                        "max_original_steps": int(max_steps_v),
                    }
                )
        else:
            for trace_file in trace_files:
                _copy_or_link(trace_file, dst_sampled / vid_dir.name / trace_file.name, link_mode, force)
                n_files += 1

    raw_dir = dst_ds_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname, dst_name in (("train_set", "track_train_set.csv"), ("test_set", "track_test_set.csv")):
        src_csv = track_ds_dir / fname
        if src_csv.is_file():
            _copy_or_link(src_csv, raw_dir / dst_name, mode="copy", force=force)
    return n_files, excluded_videos, n_trimmed_total, trimmed_videos


def _clone_track_sparse(datasets: list[str], tmp_dir: Path) -> Path:
    """Fetch only `sampled_dataset`, `train_set`, and `test_set` from TRACK GitLab."""
    repo_dir = tmp_dir / "track_repo"
    sparse_paths: list[str] = []
    for ds in datasets:
        sub = DATASETS[ds].track_subdir
        sparse_paths.extend([f"{sub}/sampled_dataset", f"{sub}/train_set", f"{sub}/test_set"])

    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", TRACK_GITLAB_URL, str(repo_dir)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo_dir), "sparse-checkout", "set", "--no-cone", *sparse_paths],
            check=True,
        )
    except subprocess.CalledProcessError:
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        subprocess.run(["git", "clone", "--depth", "1", TRACK_GITLAB_URL, str(repo_dir)], check=True)
    return repo_dir


def prepare_one_dataset(
    dataset: str,
    data_dir: Path,
    source: str,
    track_root: Path | None,
    link_mode: str,
    force: bool,
    gitlab_repo: Path | None = None,
) -> dict:
    spec = DATASETS[dataset]
    ds_dir = dataset_dir(dataset, root=data_dir)
    sampled_dir = ds_dir / "sampled"
    has_sampled = sampled_dir.is_dir() and any(
        p.is_file() and not p.name.startswith(".") for p in sampled_dir.rglob("*")
    )

    if source == "raw":
        raise RuntimeError(
            f"--source raw is not automated offline for {dataset}: "
            "use --source track_gitlab (or --track-root) for homogenized 5 Hz traces; "
            "see docs/data_licenses.md for upstream archive retrieval details."
        )

    min_steps_req = DEFAULT_PROTOCOL.INIT_WINDOW + DEFAULT_PROTOCOL.END_WINDOW + 1
    excluded_videos: list[dict[str, object]] = []
    n_trimmed_traces = 0
    trimmed_videos: list[dict[str, object]] = []

    if track_root is not None:
        track_ds_dir = track_root / spec.track_subdir
        _, excluded_videos, n_trimmed_traces, trimmed_videos = _import_from_track_subdir(
            track_ds_dir,
            ds_dir,
            link_mode=link_mode,
            force=force,
            dataset=dataset,
            min_steps_req=min_steps_req,
        )
        provenance_source = f"local_track_root ({spec.source_url})"
    elif has_sampled and source in ("auto", "local"):
        if dataset == "xu_pami18":
            excluded_videos, n_trimmed_traces, trimmed_videos = _sanitize_xu_sampled_dir(
                sampled_dir,
                min_steps_req=min_steps_req,
            )
        provenance_source = f"existing_sampled ({spec.source_url})"
    elif source in ("auto", "track_gitlab"):
        if gitlab_repo is None:
            raise RuntimeError("Missing cloned TRACK GitLab repository")
        track_ds_dir = gitlab_repo / spec.track_subdir
        _, excluded_videos, n_trimmed_traces, trimmed_videos = _import_from_track_subdir(
            track_ds_dir,
            ds_dir,
            link_mode="copy",
            force=force,
            dataset=dataset,
            min_steps_req=min_steps_req,
        )
        provenance_source = f"track_gitlab ({TRACK_GITLAB_URL})"
    else:
        raise FileNotFoundError(f"No populated sampled/ directory under {ds_dir} for --source {source}")

    # Validate every trace in sampled/.
    tree = discover_sampled_traces(dataset, root=data_dir)
    all_users: set[str] = set()
    n_traces = 0
    min_steps: int | None = None
    max_steps: int | None = None
    max_norm_err = 0.0
    max_interior_dt_err = 0.0
    max_last_dt_err = 0.0

    for video_id, users in tree.items():
        for user_id in users:
            t, xyz = load_trace(dataset, video_id, user_id, root=data_dir, cfg=DEFAULT_PROTOCOL, validate=False)
            from vpf.data import validate_trace

            diag = validate_trace(t, xyz, cfg=DEFAULT_PROTOCOL)
            n_steps = len(t)
            min_steps = n_steps if min_steps is None else min(min_steps, n_steps)
            max_steps = n_steps if max_steps is None else max(max_steps, n_steps)
            max_norm_err = max(max_norm_err, diag["norm_err"])
            max_interior_dt_err = max(max_interior_dt_err, diag["interior_dt_err"])
            max_last_dt_err = max(max_last_dt_err, diag["last_dt_err"])
            all_users.add(user_id)
            n_traces += 1

    # Build deterministic leak-free splits and verify Criterion A invariants.
    splits = build_dataset_splits(dataset, root=data_dir, cfg=DEFAULT_PROTOCOL)
    if dataset == "david_mmsys18" and len(tree) == 19 and len(all_users) == 57:
        expected = {"train": 280, "val": 112, "test": 145, "test_4vid": 116}
        for sp, count in expected.items():
            actual = len(splits[sp])
            if actual != count:
                raise AssertionError(f"david_mmsys18 split {sp!r} count {actual} != expected {count}")
    if dataset == "fan_nossdav17" and len(tree) == 10 and len(all_users) == 30:
        expected = {"train": 90, "val": 30, "test": 30}
        for sp, count in expected.items():
            actual = len(splits[sp])
            if actual != count:
                raise AssertionError(f"fan_nossdav17 split {sp!r} count {actual} != expected {count}")
        if "test_nossdav_csv" in splits and len(splits["test_nossdav_csv"]) != 24:
            raise AssertionError(f"fan_nossdav17 test_nossdav_csv count {len(splits['test_nossdav_csv'])} != 24")
    if dataset == "xu_pami18" and len(tree) == 75 and len(all_users) == 58:
        expected = {"train": 1450, "val": 290, "test": 435}
        expected_origins = {"train": 108025, "val": 27695, "test": 26100}
        for sp, count in expected.items():
            actual = len(splits[sp])
            if actual != count:
                raise AssertionError(f"xu_pami18 split {sp!r} count {actual} != expected {count}")
            actual_origins = sum(e.n_origins for e in splits[sp])
            if actual_origins != expected_origins[sp]:
                raise AssertionError(
                    f"xu_pami18 split {sp!r} origins {actual_origins} != expected {expected_origins[sp]}"
                )

    splits_dir = ds_dir / "splits"
    split_meta: dict[str, dict[str, object]] = {}
    for split_name, entries in splits.items():
        split_path = splits_dir / f"{split_name}.csv"
        write_split_csv(split_path, entries)
        split_meta[split_name] = {
            "n_traces": len(entries),
            "n_origins": sum(e.n_origins for e in entries),
            "sha256": _file_sha256(split_path),
        }

    meta_dir = ds_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": dataset,
        "source": provenance_source,
        "citation": spec.citation_note,
        "license_ref": "docs/data_licenses.md",
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_videos": len(tree),
        "n_users": len(all_users),
        "n_traces": n_traces,
        "excluded_videos": excluded_videos,
        "trimmed_traces": n_trimmed_traces,
        "trimmed_videos": trimmed_videos,
        "sampled_sha256": _sampled_tree_sha256(sampled_dir),
        "splits": split_meta,
        "validation": {
            "all_finite": True,
            "all_unit_norm": max_norm_err < 1e-6,
            "max_norm_err": max_norm_err,
            "max_interior_dt_err": max_interior_dt_err,
            "max_last_dt_err": max_last_dt_err,
            "min_steps": min_steps,
            "max_steps": max_steps,
        },
    }
    (meta_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare 360-degree viewport datasets for Stage S0+.")
    parser.add_argument(
        "--dataset",
        choices=[*sorted(DATASETS), "all"],
        default="all",
        help="Dataset to prepare ('all' prepares primary datasets: david_mmsys18, fan_nossdav17).",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "local", "track_gitlab", "raw"],
        default="auto",
        help="Data acquisition mode (default: auto).",
    )
    parser.add_argument(
        "--track-root",
        type=Path,
        default=None,
        help="Optional path to a local TRACK repository clone containing <Dataset>/sampled_dataset.",
    )
    parser.add_argument(
        "--link-mode",
        choices=["copy", "symlink"],
        default="copy",
        help="How to import trace files when --track-root is set (default: copy).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Target data root directory (default: $VPF_DATA_DIR or ./data).",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing imported trace files.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target_root = (args.data_dir or data_root()).expanduser()
    target_root.mkdir(parents=True, exist_ok=True)
    datasets = list(PRIMARY_DATASETS) if args.dataset == "all" else [args.dataset]

    # Determine whether any requested dataset needs a GitLab clone.
    need_gitlab = []
    if args.track_root is None and args.source in ("auto", "track_gitlab"):
        for ds in datasets:
            sampled_dir = dataset_dir(ds, root=target_root) / "sampled"
            has_sampled = sampled_dir.is_dir() and any(
                p.is_file() and not p.name.startswith(".") for p in sampled_dir.rglob("*")
            )
            if args.source == "track_gitlab" or not has_sampled:
                need_gitlab.append(ds)

    if need_gitlab:
        with tempfile.TemporaryDirectory(prefix="vpf_track_") as tmp:
            gitlab_repo = _clone_track_sparse(need_gitlab, Path(tmp))
            for ds in datasets:
                m = prepare_one_dataset(
                    ds,
                    target_root,
                    source=args.source,
                    track_root=args.track_root,
                    link_mode=args.link_mode,
                    force=args.force,
                    gitlab_repo=gitlab_repo,
                )
                print(
                    f"[prepared] {ds}: {m['n_videos']} videos x {m['n_users']} users "
                    f"({m['n_traces']} traces), splits={list(m['splits'])}"
                )
    else:
        for ds in datasets:
            m = prepare_one_dataset(
                ds,
                target_root,
                source=args.source,
                track_root=args.track_root,
                link_mode=args.link_mode,
                force=args.force,
                gitlab_repo=None,
            )
            print(
                f"[prepared] {ds}: {m['n_videos']} videos x {m['n_users']} users "
                f"({m['n_traces']} traces), splits={list(m['splits'])}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
