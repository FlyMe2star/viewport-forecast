"""Unit tests for Stage S1 model wrappers (lazy imports, mock/stub API contracts, zero weight loads)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from vpf.coords import QUANTILE_LEVELS
from vpf.io_utils import REPO_ROOT
from vpf.models import (
    Chronos2Forecaster,
    Chronos3Forecaster,
    MockForecaster,
    TimesFMForecaster,
    build_chronos_dataframes,
    build_forecaster,
)


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float32)

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeChronosPipeline:
    """In-memory pipeline stub supporting both `predict_quantiles` and `predict_df` without weights."""

    def __init__(self, fail_first_oom_bs_gt: int | None = None) -> None:
        self.calls: list[dict] = []
        self.fail_first_oom_bs_gt = fail_first_oom_bs_gt

    def predict_quantiles(
        self,
        inputs,
        prediction_length: int,
        quantile_levels: list[float],
        **kwargs,
    ):
        self.calls.append({"method": "predict_quantiles", "kwargs": dict(kwargs), "n": len(inputs)})
        bs = int(kwargs.get("batch_size", 256))
        if self.fail_first_oom_bs_gt is not None and bs > self.fail_first_oom_bs_gt:
            self.fail_first_oom_bs_gt = None
            raise RuntimeError("CUDA out of memory")

        out_q = []
        out_m = []
        q_offsets = np.asarray(quantile_levels, dtype=np.float32) - 0.5
        for item in inputs:
            tgt = np.asarray(item["target"] if isinstance(item, dict) else item, dtype=np.float32)
            n_ch = tgt.shape[0]
            last = tgt[:, -1:]  # (C, 1)
            base = np.repeat(last, prediction_length, axis=1)  # (C, H)
            if isinstance(item, dict) and "future_covariates" in item:
                cov0 = np.asarray(next(iter(item["future_covariates"].values())), dtype=np.float32)
                base = base + 0.05 * cov0[None, :]
            q_tensor = base[:, :, None] + q_offsets[None, None, :] * 0.1
            out_q.append(_FakeTensor(q_tensor))
            out_m.append(_FakeTensor(base))
        return out_q, out_m

    def predict_df(
        self,
        df: pd.DataFrame,
        future_df: pd.DataFrame | None = None,
        id_column: str = "item_id",
        timestamp_column: str = "timestamp",
        target: str | list[str] = "target",
        prediction_length: int = 25,
        quantile_levels: list[float] = list(QUANTILE_LEVELS),
        **kwargs,
    ) -> pd.DataFrame:
        self.calls.append({"method": "predict_df", "kwargs": dict(kwargs), "has_future": future_df is not None})
        targets = [target] if isinstance(target, str) else list(target)
        cov_cols = [c for c in df.columns if c not in {id_column, timestamp_column, *targets}]
        items = sorted(df[id_column].unique().tolist())

        rows = []
        for item_id in items:
            sub_ctx = df[df[id_column] == item_id].sort_values(timestamp_column)
            last_ts = pd.to_datetime(sub_ctx[timestamp_column].iloc[-1])
            fut_ts = pd.date_range(last_ts + pd.Timedelta("200ms"), periods=prediction_length, freq="200ms")
            cov_shift = np.zeros(prediction_length, dtype=np.float64)
            if future_df is not None and cov_cols:
                sub_fut = future_df[future_df[id_column] == item_id].sort_values(timestamp_column)
                cov_shift = 0.05 * sub_fut[cov_cols[0]].to_numpy(dtype=np.float64)
            for t_name in targets:
                last_val = float(sub_ctx[t_name].iloc[-1])
                for h_idx in range(prediction_length):
                    val = last_val + cov_shift[h_idx]
                    rec = {
                        id_column: item_id,
                        timestamp_column: fut_ts[h_idx],
                        "target_name": t_name,
                        "predictions": val,
                    }
                    for q in quantile_levels:
                        rec[str(q)] = val + (q - 0.5) * 0.1
                    rows.append(rec)
        return pd.DataFrame(rows)


class _FakeTimesFM:
    def forecast(self, horizon: int, inputs):
        b = len(inputs)
        pts = np.stack([np.full(horizon, float(x[-1]), dtype=np.float32) for x in inputs], axis=0)
        # (B, H, 10) where index 0 = mean, 1..9 = deciles 0.1..0.9
        quants = np.empty((b, horizon, 10), dtype=np.float32)
        quants[:, :, 0] = pts
        for qi, q_val in enumerate(np.linspace(0.1, 0.9, 9), start=1):
            quants[:, :, qi] = pts + (q_val - 0.5) * 0.2
        return pts, quants


def test_import_vpf_models_is_lazy_no_torch_or_chronos():
    code = (
        "import sys; import vpf; import vpf.models; "
        "loaded = [m for m in ('torch', 'chronos', 'timesfm', 'pandas') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True)


def test_chronos_wrappers_quantiles_and_df_api_with_stubs():
    rng = np.random.default_rng(3)
    tgt = rng.normal(size=(4, 6, 3)).astype(np.float64)
    p_cov = rng.normal(size=(4, 6, 4)).astype(np.float64)
    f_cov = rng.normal(size=(4, 25, 4)).astype(np.float64)

    for cls, key, expect_c3_flags in (
        (Chronos2Forecaster, "chronos2", False),
        (Chronos3Forecaster, "chronos3_base", True),
    ):
        stub_q = _FakeChronosPipeline()
        fc_q = cls(model_key=key, batch_size=64, api_mode="quantiles", pipeline=stub_q)
        out_nc_q = fc_q.predict_quantiles(tgt, horizon=25)
        out_cov_q = fc_q.predict_quantiles(tgt, horizon=25, past_cov=p_cov, future_cov=f_cov)
        assert out_nc_q.shape == (4, 25, 3, 5)
        assert out_cov_q.shape == (4, 25, 3, 5)

        stub_df = _FakeChronosPipeline()
        fc_df = cls(model_key=key, batch_size=64, api_mode="df", pipeline=stub_df)
        out_nc_df = fc_df.predict_quantiles(tgt, horizon=25)
        out_cov_df = fc_df.predict_quantiles(tgt, horizon=25, past_cov=p_cov, future_cov=f_cov)

        assert np.allclose(out_nc_q, out_nc_df, atol=1e-6)
        assert np.allclose(out_cov_q, out_cov_df, atol=1e-6)
        assert not np.allclose(out_nc_q, out_cov_q)

        # Verify no text steering and batch independence flags.
        for call in stub_q.calls + stub_df.calls:
            kw = call["kwargs"]
            assert "text" not in kw
            assert kw.get("cross_learning") is False
            if expect_c3_flags:
                assert kw.get("clip_nonnegative") is False
                assert kw.get("snap_integers") is False


def test_chronos_oom_backoff_and_dataframe_builder():
    tgt = np.ones((3, 6, 3), dtype=np.float64)
    stub = _FakeChronosPipeline(fail_first_oom_bs_gt=64)
    fc = Chronos3Forecaster(model_key="chronos3_base", batch_size=128, pipeline=stub)
    out = fc.predict_quantiles(tgt, horizon=10)
    assert out.shape == (3, 10, 3, 5)
    assert fc.batch_size == 64
    assert len(fc.oom_events) == 1

    ctx_df, fut_df, targets = build_chronos_dataframes(tgt, horizon=10, past_cov=np.zeros((3, 6, 2)), future_cov=np.zeros((3, 10, 2)))
    assert len(ctx_df) == 3 * 6
    assert len(fut_df) == 3 * 10
    assert targets == ["y_0", "y_1", "y_2"]


def test_timesfm_stub_and_mock_forecasters():
    tfm = TimesFMForecaster(model=_FakeTimesFM(), batch_size=4)
    tgt = np.random.default_rng(1).normal(size=(3, 6, 2))
    out = tfm.predict_quantiles(tgt, horizon=12)
    assert out.shape == (3, 12, 2, 5)
    with pytest.raises(NotImplementedError):
        tfm.predict_quantiles(tgt, horizon=12, past_cov=np.zeros((3, 6, 4)), future_cov=np.zeros((3, 12, 4)))

    for mk in ("mock_static", "mock_linear", "mock_cov"):
        fc = build_forecaster(mk)
        assert isinstance(fc, MockForecaster)
        res = fc.predict_quantiles(tgt, horizon=10)
        assert res.shape == (3, 10, 2, 5)
    p50, p95 = build_forecaster("mock_static").probe_online_latency_bs1(tgt, horizon=10, n_probe=3, n_warmup=1)
    assert p95 >= p50 >= 0.0


@pytest.mark.model
def test_model_marker_placeholder():
    """Marked `model` so default `pytest -q` skips pretrained weight tests."""
    import chronos  # noqa: F401
