"""Dataset registry, 5 Hz unit-sphere trace loaders, and leak-free split builders."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from vpf.io_utils import REPO_ROOT
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, valid_origins

# Locked David_MMSys_18 split subsets matching the prior TPAMI TRACK protocol.
DAVID_U_TRAIN: tuple[str, ...] = tuple(
    str(u)
    for u in (
        1, 2, 9, 10, 12, 13, 15, 17, 18, 20, 22, 29, 30, 31,
        32, 33, 34, 35, 36, 37, 40, 41, 43, 44, 45, 48, 49, 53,
    )
)
DAVID_U_TEST: tuple[str, ...] = tuple(
    str(u)
    for u in (
        0, 3, 4, 5, 6, 7, 8, 11, 14, 16, 19, 21, 23, 24, 25,
        26, 27, 28, 38, 39, 42, 46, 47, 50, 51, 52, 54, 55, 56,
    )
)
DAVID_V_TRAIN: tuple[str, ...] = (
    "2_Diner",
    "4_Ocean",
    "6_DroneFlight",
    "8_Sofa",
    "9_MattSwift",
    "10_Cows",
    "12_TeatroRegioTorino",
    "15_Cockpit",
    "17_UnderwaterPark",
    "19_Touvet",
)
DAVID_V_VAL: tuple[str, ...] = (
    "7_GazaFishermen",
    "11_Abbottsford",
    "13_Fountain",
    "18_Bar",
)
DAVID_V_TEST: tuple[str, ...] = (
    "1_PortoRiverside",
    "3_PlanEnergyBioLab",
    "5_Waterpark",
    "14_Warship",
    "16_Turtle",
)
DAVID_V_TEST_4VID: tuple[str, ...] = (
    "1_PortoRiverside",
    "3_PlanEnergyBioLab",
    "5_Waterpark",
    "14_Warship",
)

# Locked Fan_NOSSDAV_17 valid users (user21..user50) and 10 videos.
FAN_VALID_USERS: tuple[str, ...] = tuple(f"user{i}" for i in range(21, 51))
FAN_VIDEOS: tuple[str, ...] = (
    "coaster",
    "coaster2",
    "diving",
    "drive",
    "game",
    "landscape",
    "pacman",
    "panel",
    "ride",
    "sport",
)
FAN_V_TRAIN: tuple[str, ...] = ("drive", "coaster", "coaster2", "panel", "diving", "ride")
FAN_V_VAL: tuple[str, ...] = ("pacman", "landscape")
FAN_V_TEST: tuple[str, ...] = ("sport", "game")
FAN_U_TRAIN: tuple[str, ...] = (
    "user21", "user22", "user28", "user30", "user35",
    "user36", "user37", "user40", "user42", "user43",
    "user44", "user46", "user47", "user48", "user49",
)
FAN_U_TEST: tuple[str, ...] = (
    "user23", "user24", "user25", "user26", "user27",
    "user29", "user31", "user32", "user33", "user34",
    "user38", "user39", "user41", "user45", "user50",
)

# Canonical 24 (user, video) pairs from the prior TRACK NOSSDAV17 test_set CSV.
FAN_TRACK_TEST_CSV_PAIRS: tuple[tuple[str, str], ...] = (
    ("user28", "drive"),
    ("user22", "panel"),
    ("user49", "coaster"),
    ("user48", "pacman"),
    ("user36", "drive"),
    ("user49", "pacman"),
    ("user46", "drive"),
    ("user28", "pacman"),
    ("user28", "ride"),
    ("user48", "sport"),
    ("user37", "coaster2"),
    ("user47", "game"),
    ("user44", "sport"),
    ("user35", "landscape"),
    ("user21", "landscape"),
    ("user35", "diving"),
    ("user48", "diving"),
    ("user36", "coaster2"),
    ("user44", "coaster2"),
    ("user36", "sport"),
    ("user44", "ride"),
    ("user46", "panel"),
    ("user49", "landscape"),
    ("user35", "coaster"),
)

# Xu_PAMI_18 test videos from the published PAMI18 / TRACK protocol.
XU_PAMI_V_TEST: tuple[str, ...] = (
    "KingKong",
    "SpaceWar2",
    "StarryPolar",
    "Dancing",
    "Guitar",
    "BTSRun",
    "InsideCar",
    "RioOlympics",
    "SpaceWar",
    "CMLauncher2",
    "Waterfall",
    "Sunset",
    "BlueWorld",
    "Symphony",
    "WaitingForLove",
)

# Canonical filename alias between TRACK trace dirs and raw PVS-HM MP4 stimuli.
XU_PAMI_MP4_ALIASES: dict[str, str] = {
    "NotBeAloneTonight": "Let'sNotBeAloneTonight.mp4",
}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    track_subdir: str
    default_splits: tuple[str, ...]
    expected_steps: int | None
    citation_note: str
    source_url: str


DATASETS: dict[str, DatasetSpec] = {
    "david_mmsys18": DatasetSpec(
        name="david_mmsys18",
        track_subdir="David_MMSys_18",
        default_splits=("val", "test", "test_4vid"),
        expected_steps=100,
        citation_note="Salient360! MMSys 2018 360-degree head-movement dataset",
        source_url="https://gitlab.com/miguelfromeror/head-motion-prediction (mirror of Zenodo 10650505)",
    ),
    "fan_nossdav17": DatasetSpec(
        name="fan_nossdav17",
        track_subdir="Fan_NOSSDAV_17",
        default_splits=("val", "test", "test_nossdav_csv"),
        expected_steps=301,
        citation_note="NOSSDAV 2017 360-degree video viewing dataset (DOI: 10.1145/3083187.3083219)",
        source_url="https://gitlab.com/miguelfromeror/head-motion-prediction (filtered users 21..50)",
    ),
    "xu_pami18": DatasetSpec(
        name="xu_pami18",
        track_subdir="Xu_PAMI_18",
        default_splits=("val", "test"),
        expected_steps=None,
        citation_note="PAMI 2018 PVS-HM 360-degree head-movement dataset",
        source_url="https://gitlab.com/miguelfromeror/head-motion-prediction",
    ),
}

PRIMARY_DATASETS: tuple[str, ...] = ("david_mmsys18", "fan_nossdav17")


@dataclass(frozen=True)
class SplitEntry:
    video_id: str
    user_id: str
    n_steps: int
    origin_start: int
    origin_end_exclusive: int

    @property
    def n_origins(self) -> int:
        return max(0, self.origin_end_exclusive - self.origin_start)


def data_root() -> Path:
    """VPF_DATA_DIR env var (Drive on Colab) or <repo>/data."""
    return Path(os.environ.get("VPF_DATA_DIR", REPO_ROOT / "data")).expanduser()


def dataset_dir(dataset: str, root: Path | None = None) -> Path:
    if dataset not in DATASETS:
        raise KeyError(f"Unknown dataset {dataset!r}; valid: {sorted(DATASETS)}")
    return (root or data_root()) / dataset


def validate_trace(
    timestamps: np.ndarray,
    xyz: np.ndarray,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
) -> dict[str, float]:
    """Validate finite, unit-sphere, monotonic 5 Hz trace properties and return diagnostics."""
    t = np.asarray(timestamps, dtype=np.float64)
    pos = np.asarray(xyz, dtype=np.float64)
    if t.ndim != 1 or pos.ndim != 2 or pos.shape != (t.shape[0], 3):
        raise ValueError(f"Invalid trace shapes timestamps={t.shape}, xyz={pos.shape}")
    if t.shape[0] < cfg.INIT_WINDOW + cfg.END_WINDOW + 1:
        raise ValueError(f"Trace too short ({t.shape[0]} rows) for protocol windows")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(pos))):
        raise ValueError("Trace contains non-finite values")

    norm_err = float(np.max(np.abs(np.linalg.norm(pos, axis=1) - 1.0)))
    if norm_err >= 1e-6:
        raise ValueError(f"Trace vectors are not unit-normalized (max |norm - 1| = {norm_err:.3e})")

    dts = np.diff(t)
    if not np.all(dts > 0.0):
        raise ValueError("Trace timestamps must be strictly increasing")
    if t[0] < -1e-6 or t[0] > cfg.SAMPLING_RATE_SEC + 1e-3:
        raise ValueError(f"Unexpected start timestamp t[0]={t[0]}")

    # Some prior resampled traces (e.g., Fan_NOSSDAV_17 starting at ~0.033s) clamp only the final
    # timestamp to duration T_end while maintaining exact 0.2s spacing across all interior steps.
    interior_dt_err = float(np.max(np.abs(dts[:-1] - cfg.SAMPLING_RATE_SEC))) if len(dts) > 1 else 0.0
    if interior_dt_err >= 1e-3:
        raise ValueError(f"Interior timestamp spacing deviates from {cfg.SAMPLING_RATE_SEC}s by {interior_dt_err:.3e}")
    last_dt = float(dts[-1])
    if last_dt <= 0.05 or last_dt > cfg.SAMPLING_RATE_SEC + 1e-3:
        raise ValueError(f"Final timestamp step dt[-1]={last_dt:.6f}s out of valid 5 Hz range")

    return {
        "norm_err": norm_err,
        "interior_dt_err": interior_dt_err,
        "last_dt_err": abs(last_dt - cfg.SAMPLING_RATE_SEC),
    }


def load_trace(
    dataset: str,
    video_id: str,
    user_id: str,
    root: Path | None = None,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
    validate: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Load `(timestamps, xyz)` float64 arrays for one `(video_id, user_id)` trace."""
    trace_path = dataset_dir(dataset, root=root) / "sampled" / str(video_id) / str(user_id)
    if not trace_path.exists():
        npz_path = trace_path.with_suffix(".npz")
        if npz_path.exists():
            with np.load(npz_path) as data:
                t = np.asarray(data["timestamps"], dtype=np.float64)
                xyz = np.asarray(data["xyz"], dtype=np.float64)
        else:
            raise FileNotFoundError(f"Trace file not found: {trace_path}")
    else:
        raw = np.loadtxt(trace_path, delimiter=",", dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] != 4:
            raise ValueError(f"Expected 4 columns (t,x,y,z) in {trace_path}, got {raw.shape}")
        t = raw[:, 0]
        xyz = raw[:, 1:4]

    if validate:
        validate_trace(t, xyz, cfg=cfg)
    return t, xyz


def discover_sampled_traces(dataset: str, root: Path | None = None) -> dict[str, list[str]]:
    """Return sorted `{video_id: [user_id, ...]}` present under `<data_dir>/<dataset>/sampled/`."""
    sampled_dir = dataset_dir(dataset, root=root) / "sampled"
    if not sampled_dir.is_dir():
        raise FileNotFoundError(f"Sampled directory missing: {sampled_dir}")
    tree: dict[str, list[str]] = {}
    for vid_dir in sorted(p for p in sampled_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        users = sorted(
            p.stem if p.suffix == ".npz" else p.name
            for p in vid_dir.iterdir()
            if p.is_file() and not p.name.startswith(".")
        )
        if users:
            tree[vid_dir.name] = users
    return tree


def _split_list_track(items: Sequence[str], fraction: float, seed: int = DEFAULT_PROTOCOL.TRACK_SPLIT_SEED) -> tuple[list[str], list[str]]:
    """Reproduce prior TRACK `SampledDataset.split_list_by_percentage` without touching global RNG."""
    arr = list(items)
    rng = np.random.RandomState(seed)
    rng.shuffle(arr)
    cut = int(len(arr) * fraction)
    return arr[:cut], arr[cut:]


def _build_entries_from_pairs(
    dataset: str,
    pairs: Iterable[tuple[str, str]],
    root: Path | None,
    cfg: ProtocolConfig,
) -> list[SplitEntry]:
    entries: list[SplitEntry] = []
    for video_id, user_id in pairs:
        t, _ = load_trace(dataset, video_id, user_id, root=root, cfg=cfg, validate=True)
        origins = valid_origins(len(t), cfg=cfg)
        entries.append(
            SplitEntry(
                video_id=str(video_id),
                user_id=str(user_id),
                n_steps=int(len(t)),
                origin_start=origins.start,
                origin_end_exclusive=origins.stop,
            )
        )
    return entries


def check_val_test_disjoint(val_entries: Sequence[SplitEntry], test_entries: Sequence[SplitEntry]) -> None:
    """Enforce zero user overlap and zero video overlap between `val` and `test`."""
    val_videos = {e.video_id for e in val_entries}
    test_videos = {e.video_id for e in test_entries}
    val_users = {e.user_id for e in val_entries}
    test_users = {e.user_id for e in test_entries}
    v_overlap = sorted(val_videos & test_videos)
    u_overlap = sorted(val_users & test_users)
    if v_overlap or u_overlap:
        raise AssertionError(f"Val/test leakage detected: video_overlap={v_overlap}, user_overlap={u_overlap}")


def _read_track_pair_csv(csv_path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pairs.append((str(row["video"]).strip(), str(row["user"]).strip()))
    return pairs


def build_dataset_splits(
    dataset: str,
    root: Path | None = None,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
) -> dict[str, list[SplitEntry]]:
    """Build deterministic leak-free splits for a dataset from populated `sampled/` traces."""
    tree = discover_sampled_traces(dataset, root=root)
    ds_dir = dataset_dir(dataset, root=root)

    if dataset == "david_mmsys18":
        avail_videos = set(tree)
        # Support partial/synthetic datasets cleanly while strictly enforcing exact full counts when all 19 exist.
        u_train = [u for u in DAVID_U_TRAIN if all(u in tree[v] for v in tree if v in avail_videos)]
        u_test = [u for u in DAVID_U_TEST if all(u in tree[v] for v in tree if v in avail_videos)]
        if not u_train or not u_test:
            # Fallback for custom/synthetic small test datasets: deterministic 50/50 split of available users.
            all_users = sorted({u for users in tree.values() for u in users})
            u_train, u_test = _split_list_track(all_users, 0.5, seed=cfg.TRACK_SPLIT_SEED)
        v_train = [v for v in DAVID_V_TRAIN if v in avail_videos] or sorted(avail_videos)[: max(1, len(avail_videos) // 2)]
        v_val = [v for v in DAVID_V_VAL if v in avail_videos]
        v_test = [v for v in DAVID_V_TEST if v in avail_videos]
        if not v_val or not v_test:
            rem = [v for v in sorted(avail_videos) if v not in set(v_train)]
            if len(rem) >= 2:
                mid = max(1, len(rem) // 2)
                v_val = v_val or rem[:mid]
                v_test = v_test or rem[mid:]
        v_test_4vid = [v for v in DAVID_V_TEST_4VID if v in set(v_test)] or v_test

        splits = {
            "train": _build_entries_from_pairs(dataset, ((v, u) for v in v_train for u in u_train), root, cfg),
            "val": _build_entries_from_pairs(dataset, ((v, u) for v in v_val for u in u_train), root, cfg),
            "test": _build_entries_from_pairs(dataset, ((v, u) for v in v_test for u in u_test), root, cfg),
            "test_4vid": _build_entries_from_pairs(dataset, ((v, u) for v in v_test_4vid for u in u_test), root, cfg),
        }
        check_val_test_disjoint(splits["val"], splits["test"])

        # Cross-check against raw/track_{train,test}_set.csv if present on full dataset.
        raw_train_csv = ds_dir / "raw" / "track_train_set.csv"
        raw_test_csv = ds_dir / "raw" / "track_test_set.csv"
        if len(avail_videos) == 19 and raw_train_csv.exists() and raw_test_csv.exists():
            expected_train = {(e.video_id, e.user_id) for e in splits["train"]}
            expected_test = {(e.video_id, e.user_id) for e in splits["test"]}
            if set(_read_track_pair_csv(raw_train_csv)) != expected_train:
                raise AssertionError("david_mmsys18 train split diverges from raw/track_train_set.csv")
            if set(_read_track_pair_csv(raw_test_csv)) != expected_test:
                raise AssertionError("david_mmsys18 test split diverges from raw/track_test_set.csv")
        return splits

    if dataset == "fan_nossdav17":
        avail_videos = sorted(tree)
        avail_users = sorted({u for users in tree.values() for u in users})
        v_train_all, v_test = _split_list_track(avail_videos, 0.8, seed=cfg.TRACK_SPLIT_SEED)
        u_train, u_test = _split_list_track(avail_users, 0.5, seed=cfg.TRACK_SPLIT_SEED)

        if len(avail_videos) == 10 and len(avail_users) == 30:
            v_train = v_train_all[:6]
            v_val = v_train_all[6:]
            assert tuple(v_train) == FAN_V_TRAIN, f"Unexpected Fan V_train: {v_train}"
            assert tuple(v_val) == FAN_V_VAL, f"Unexpected Fan V_val: {v_val}"
            assert tuple(v_test) == FAN_V_TEST, f"Unexpected Fan V_test: {v_test}"
            assert set(u_train) == set(FAN_U_TRAIN)
            assert set(u_test) == set(FAN_U_TEST)
        else:
            cut_v = max(1, len(v_train_all) - max(1, len(v_train_all) // 4))
            v_train = v_train_all[:cut_v]
            v_val = v_train_all[cut_v:]

        splits = {
            "train": _build_entries_from_pairs(dataset, ((v, u) for v in v_train for u in u_train), root, cfg),
            "val": _build_entries_from_pairs(dataset, ((v, u) for v in v_val for u in u_train), root, cfg),
            "test": _build_entries_from_pairs(dataset, ((v, u) for v in v_test for u in u_test), root, cfg),
        }
        check_val_test_disjoint(splits["val"], splits["test"])

        raw_test_csv = ds_dir / "raw" / "track_test_set.csv"
        if raw_test_csv.exists():
            csv_pairs = _read_track_pair_csv(raw_test_csv)
            csv_pairs = [(v, u) for v, u in csv_pairs if v in tree and u in tree[v]]
            if csv_pairs:
                splits["test_nossdav_csv"] = _build_entries_from_pairs(dataset, csv_pairs, root, cfg)
        elif len(avail_videos) == 10 and len(avail_users) == 30:
            splits["test_nossdav_csv"] = _build_entries_from_pairs(dataset, FAN_TRACK_TEST_CSV_PAIRS, root, cfg)
        return splits

    if dataset == "xu_pami18":
        min_steps_req = cfg.INIT_WINDOW + cfg.END_WINDOW + 1
        valid_videos: list[str] = []
        for v in sorted(tree):
            min_v_steps = min(
                len(load_trace(dataset, v, u, root=root, cfg=cfg, validate=False)[0])
                for u in tree[v]
            )
            if min_v_steps >= min_steps_req:
                valid_videos.append(v)

        if not valid_videos:
            raise ValueError(f"No valid xu_pami18 videos with >= {min_steps_req} steps under {ds_dir / 'sampled'}")

        all_users = sorted({u for v in valid_videos for u in tree[v]})
        if len(all_users) < 2:
            raise ValueError(f"Need >= 2 users for disjoint xu_pami18 split, got {len(all_users)}")
        if len(valid_videos) == 75 and len(all_users) == 58:
            missing_pairs = [v for v in valid_videos if set(tree[v]) != set(all_users)]
            if missing_pairs:
                raise AssertionError(f"xu_pami18 full dataset has incomplete users on videos: {missing_pairs}")

        # Split discovered user IDs dynamically (never hardcode subject names).
        u_train_raw, u_test_raw = _split_list_track(all_users, 0.5, seed=cfg.TRACK_SPLIT_SEED)
        u_train = sorted(u_train_raw)
        u_test = sorted(u_test_raw)
        if not u_train or not u_test or (set(u_train) & set(u_test)):
            raise AssertionError("xu_pami18 user split failed disjointness check")

        v_test = [v for v in XU_PAMI_V_TEST if v in set(valid_videos)]
        non_test = [v for v in valid_videos if v not in set(v_test)]
        rng = np.random.RandomState(cfg.RANDOM_SEED)
        shuffled = list(non_test)
        rng.shuffle(shuffled)
        n_val = min(10, max(1, len(shuffled) // 6)) if len(shuffled) >= 2 else 0
        v_val = sorted(shuffled[:n_val])
        v_train = sorted(shuffled[n_val:])

        train_pairs = ((v, u) for v in v_train for u in u_train if u in tree[v])
        val_pairs = ((v, u) for v in v_val for u in u_train if u in tree[v])
        test_pairs = ((v, u) for v in v_test for u in u_test if u in tree[v])

        splits = {
            "train": _build_entries_from_pairs(dataset, train_pairs, root, cfg),
            "val": _build_entries_from_pairs(dataset, val_pairs, root, cfg),
            "test": _build_entries_from_pairs(dataset, test_pairs, root, cfg),
        }
        check_val_test_disjoint(splits["val"], splits["test"])
        check_val_test_disjoint(splits["train"], splits["test"])
        if set(v_train) & set(v_val):
            raise AssertionError("xu_pami18 train/val video overlap detected")
        return splits

    raise KeyError(f"Unsupported dataset {dataset!r}")


SPLIT_CSV_FIELDS = ("video_id", "user_id", "n_steps", "origin_start", "origin_end_exclusive")


def write_split_csv(path: Path, entries: Sequence[SplitEntry]) -> None:
    """Persist split entries deterministically without runtime RNG dependence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_CSV_FIELDS)
        writer.writeheader()
        for e in entries:
            writer.writerow(
                {
                    "video_id": e.video_id,
                    "user_id": e.user_id,
                    "n_steps": e.n_steps,
                    "origin_start": e.origin_start,
                    "origin_end_exclusive": e.origin_end_exclusive,
                }
            )


def read_split_csv(path: Path) -> list[SplitEntry]:
    """Read a split manifest CSV preserving string IDs such as `'0'`."""
    if not path.exists():
        raise FileNotFoundError(f"Split CSV not found: {path}")
    entries: list[SplitEntry] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append(
                SplitEntry(
                    video_id=str(row["video_id"]),
                    user_id=str(row["user_id"]),
                    n_steps=int(row["n_steps"]),
                    origin_start=int(row["origin_start"]),
                    origin_end_exclusive=int(row["origin_end_exclusive"]),
                )
            )
    return entries


def load_split(dataset: str, split: str, root: Path | None = None) -> list[SplitEntry]:
    """Load `<data_dir>/<dataset>/splits/<split>.csv`."""
    split_path = dataset_dir(dataset, root=root) / "splits" / f"{split}.csv"
    return read_split_csv(split_path)


def select_quick_subset(
    entries: Sequence[SplitEntry],
    max_videos: int = 2,
    max_users: int = 5,
) -> list[SplitEntry]:
    """Deterministic `--quick` subset keeping at most `max_videos` videos x `max_users` users."""
    chosen_videos = sorted({e.video_id for e in entries})[:max_videos]
    video_set = set(chosen_videos)
    in_videos = [e for e in entries if e.video_id in video_set]
    chosen_users = sorted({e.user_id for e in in_videos})[:max_users]
    user_set = set(chosen_users)
    return [e for e in in_videos if e.user_id in user_set]


def load_split_windows(
    dataset: str,
    entries: Sequence[SplitEntry],
    m_history: int = DEFAULT_PROTOCOL.M_HISTORY_DEFAULT,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    root: Path | None = None,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Load contiguous history & future unit-sphere windows for all origins in `entries`.

    Returns `(hist, future, video_ids, user_ids)` where:
    - `hist`: `(n_origins, m_history + 1, 3)` float64
    - `future`: `(n_origins, horizon, 3)` float64
    - `video_ids`, `user_ids`: length-`n_origins` metadata lists
    """
    hist_chunks: list[np.ndarray] = []
    fut_chunks: list[np.ndarray] = []
    video_ids: list[str] = []
    user_ids: list[str] = []

    for entry in entries:
        _, xyz = load_trace(dataset, entry.video_id, entry.user_id, root=root, cfg=cfg, validate=True)
        if entry.origin_start < m_history:
            raise ValueError(
                f"origin_start={entry.origin_start} < m_history={m_history} for {(entry.video_id, entry.user_id)}"
            )
        if entry.origin_end_exclusive + horizon > xyz.shape[0]:
            raise ValueError(
                f"Trace length {xyz.shape[0]} insufficient for origin_end={entry.origin_end_exclusive} + H={horizon}"
            )
        origins = range(entry.origin_start, entry.origin_end_exclusive)
        if not origins:
            continue
        hist_i = np.stack([xyz[i - m_history : i + 1] for i in origins], axis=0)
        fut_i = np.stack([xyz[i + 1 : i + 1 + horizon] for i in origins], axis=0)
        hist_chunks.append(hist_i)
        fut_chunks.append(fut_i)
        video_ids.extend([entry.video_id] * len(origins))
        user_ids.extend([entry.user_id] * len(origins))

    if not hist_chunks:
        return (
            np.empty((0, m_history + 1, 3), dtype=np.float64),
            np.empty((0, horizon, 3), dtype=np.float64),
            [],
            [],
        )
    return np.concatenate(hist_chunks, axis=0), np.concatenate(fut_chunks, axis=0), video_ids, user_ids


def split_origin_indices(entries: Sequence[SplitEntry]) -> np.ndarray:
    """Return exact 0-based origin index `i` aligned with `load_split_windows(entries)`."""
    chunks = [np.arange(e.origin_start, e.origin_end_exclusive, dtype=np.int64) for e in entries if e.n_origins > 0]
    if not chunks:
        return np.empty((0,), dtype=np.int64)
    return np.concatenate(chunks, axis=0)


def load_split_windows_with_indices(
    dataset: str,
    entries: Sequence[SplitEntry],
    m_history: int = DEFAULT_PROTOCOL.M_HISTORY_DEFAULT,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    root: Path | None = None,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], np.ndarray]:
    """Load split windows plus exact 0-based `origin_indices` per forecast origin."""
    hist, future, video_ids, user_ids = load_split_windows(
        dataset, entries, m_history=m_history, horizon=horizon, root=root, cfg=cfg
    )
    origin_indices = split_origin_indices(entries)
    if len(origin_indices) != hist.shape[0]:
        raise RuntimeError(f"Origin index count {len(origin_indices)} != windows {hist.shape[0]}")
    return hist, future, video_ids, user_ids, origin_indices
