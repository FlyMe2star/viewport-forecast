"""Regression tests ensuring Colab notebook Drive I/O is strictly rclone-only."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PATTERNS = (
    re.compile(r"drive\.mount", re.IGNORECASE),
    re.compile(r"drivemount", re.IGNORECASE),
    re.compile(r"google\.colab", re.IGNORECASE),
    re.compile(r"drive_mount"),
    re.compile(r"MyDrive"),
)


def _load_notebook_cells() -> dict[str, dict]:
    nb = json.loads((REPO_ROOT / "colab" / "run_all.ipynb").read_text(encoding="utf-8"))
    return {cell["id"]: cell for cell in nb["cells"]}


def _exec_cell_with_mocks(
    source: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    has_conf: bool,
    sync_rc: int,
    has_rclone: bool = True,
):
    content_dir = tmp_path / "content"
    root_cfg_dir = tmp_path / "root_rclone"
    content_dir.mkdir(exist_ok=True)
    conf_src = content_dir / "rclone.conf"
    conf_dst = root_cfg_dir / "rclone.conf"
    if has_conf:
        conf_src.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")

    path_map = {
        "/content/rclone.conf": conf_src,
        "/root/.config/rclone/rclone.conf": conf_dst,
        "/root/.config/rclone": root_cfg_dir,
        "/content/vpf_data": tmp_path / "vpf_data",
        "/content/vpf_results": tmp_path / "vpf_results",
        "/content/hf_cache": tmp_path / "hf_cache",
    }

    def map_path(p: str | os.PathLike[str]) -> Path:
        s = os.fspath(p)
        return path_map.get(s, Path(s))

    orig_isfile = os.path.isfile
    orig_exists = os.path.exists
    orig_makedirs = os.makedirs
    orig_chmod = os.chmod
    orig_copy = shutil.copy

    monkeypatch.setattr(os.path, "isfile", lambda p: orig_isfile(map_path(p)))
    monkeypatch.setattr(os.path, "exists", lambda p: orig_exists(map_path(p)))
    monkeypatch.setattr(os, "makedirs", lambda p, exist_ok=False: orig_makedirs(map_path(p), exist_ok=exist_ok))
    monkeypatch.setattr(os, "chmod", lambda p, mode: orig_chmod(map_path(p), mode))
    monkeypatch.setattr(shutil, "copy", lambda src, dst: orig_copy(map_path(src), map_path(dst)))
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/usr/bin/rclone" if (name == "rclone" and has_rclone) else None,
    )

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=sync_rc, args=cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "check_call", lambda cmd, **kwargs: calls.append(list(cmd)) or 0)
    for var in ("VPF_DATA_DIR", "RESULTS_DIR", "VPF_SYNC_MODE", "HF_HOME", "HF_HUB_DISABLE_SYMLINKS_WARNING"):
        monkeypatch.delenv(var, raising=False)

    exec(compile(source, "<colab-cell>", "exec"), {})
    return calls, path_map


def test_no_drive_mount_or_fallback_in_public_repo():
    targets = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "tools" / "make_notebook.py",
        REPO_ROOT / "colab" / "run_all.ipynb",
        *sorted((REPO_ROOT / "docs").glob("*.md")),
        *sorted((REPO_ROOT / "scripts").glob("*.py")),
        *sorted((REPO_ROOT / "src" / "vpf").glob("*.py")),
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for pat in FORBIDDEN_PATTERNS:
            assert not pat.search(text), f"Forbidden pattern {pat.pattern!r} found in {path}"


def test_notebook_matches_generator_and_setup_cells_parse():
    cells = _load_notebook_cells()
    for cid in ("setup-2", "setup-6", "stage2a", "stage2b", "stage2c", "stage2d"):
        assert cid in cells, f"Missing expected notebook cell {cid!r}"
        ast.parse(cells[cid]["source"])
    assert "stage2" in cells
    assert "s1_val_selection.json" in cells["stage2-4"]["source"]
    for placeholder in ("COORD_STAR", "M_STAR", "COV_REPR_STAR"):
        assert placeholder in cells["stage2-4"]["source"]
        assert placeholder in cells["stage2c"]["source"]
        assert placeholder in cells["stage2d"]["source"]


def test_cell1_raises_without_rclone_conf(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    source = _load_notebook_cells()["setup-2"]["source"]
    with pytest.raises(FileNotFoundError, match=r"/content/rclone\.conf"):
        _exec_cell_with_mocks(source, monkeypatch, tmp_path, has_conf=False, sync_rc=0)


def test_cell1_installs_rclone_if_missing_and_cell5_requires_cell1(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cells = _load_notebook_cells()
    with pytest.raises(FileNotFoundError, match=r"Cell 1"):
        _exec_cell_with_mocks(cells["setup-6"]["source"], monkeypatch, tmp_path, has_conf=True, sync_rc=0)

    calls, _ = _exec_cell_with_mocks(
        cells["setup-2"]["source"], monkeypatch, tmp_path, has_conf=True, sync_rc=0, has_rclone=False
    )
    assert ["bash", "-lc", "curl -fsSL https://rclone.org/install.sh | bash"] in calls


def test_cell1_and_cell5_configure_rclone_and_sync(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cells = _load_notebook_cells()
    calls, path_map = _exec_cell_with_mocks(cells["setup-2"]["source"], monkeypatch, tmp_path, has_conf=True, sync_rc=0)

    assert path_map["/root/.config/rclone/rclone.conf"].is_file()
    assert (path_map["/root/.config/rclone/rclone.conf"].stat().st_mode & 0o777) == 0o600
    assert os.environ["VPF_DATA_DIR"] == "/content/vpf_data"
    assert os.environ["RESULTS_DIR"] == "/content/vpf_results"
    assert os.environ["VPF_SYNC_MODE"] == "rclone"
    assert path_map["/content/vpf_data"].is_dir()
    assert path_map["/content/vpf_results"].is_dir()
    assert ["rclone", "sync", "gdrive:vpf/data", "/content/vpf_data", "--fast-list"] in calls

    # Cell 5 preserves rclone-only env and copies existing baseline results if present
    calls5, path_map5 = _exec_cell_with_mocks(cells["setup-6"]["source"], monkeypatch, tmp_path, has_conf=True, sync_rc=0)
    assert os.environ["VPF_SYNC_MODE"] == "rclone"
    assert path_map5["/content/hf_cache"].is_dir()
    assert ["rclone", "copy", "gdrive:vpf/results/exp0_baselines", "/content/vpf_results/exp0_baselines", "--fast-list"] in calls5


def test_cell1_handles_missing_remote_data_dir_rc3_and_fails_on_auth_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    source = _load_notebook_cells()["setup-2"]["source"]
    _exec_cell_with_mocks(source, monkeypatch, tmp_path, has_conf=True, sync_rc=3)
    with pytest.raises(subprocess.CalledProcessError):
        _exec_cell_with_mocks(source, monkeypatch, tmp_path, has_conf=True, sync_rc=1)
