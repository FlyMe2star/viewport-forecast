"""Light checks for the run-directory contract (no model weights, runs in seconds)."""

import json

import numpy as np
import pytest

from vpf.io_utils import RunDir


def test_rundir_roundtrip(tmp_path):
    run = RunDir("exp0", "unit", root=tmp_path)
    run.write_config({"horizon_s": 5.0, "seed": 0}, resume=False)
    run.save_arrays("video0_user0", pred=np.zeros((3, 2)))
    run.append_metrics({"key": "video0_user0", "err": 0.5})
    assert run.done_keys() == {"video0_user0"}
    assert run.cell_path("video0_user0").exists()
    run.mark_done()
    assert run.is_done
    cfg = json.loads((run.path / "config.json").read_text(encoding="utf-8"))
    assert cfg["config"] == {"horizon_s": 5.0, "seed": 0}


def test_resume_rejects_changed_config(tmp_path):
    RunDir("exp0", "unit", root=tmp_path).write_config({"horizon_s": 5.0}, resume=False)
    with pytest.raises(RuntimeError):
        RunDir("exp0", "unit", root=tmp_path).write_config({"horizon_s": 2.0}, resume=True)


def test_plot_style_is_packaged():
    from vpf import plot_utils

    plot_utils.use_style()
