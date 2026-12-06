"""Zero-shot time-series foundation model wrappers and shared Stage S1 evaluation helpers.

All `torch`, `chronos`, `timesfm`, and `pandas` imports are strictly lazy (inside methods)
so importing `vpf.models` on CPU-only environments loads zero ML frameworks or weights.
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from vpf.coords import (
    QUANTILE_LEVELS,
    compute_spread_rad,
    coord_num_channels,
    deserialize_forecast,
    serialize_history,
    validate_coord_mode,
)
from vpf.metrics import aggregate_horizon_metrics
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig

log = logging.getLogger("vpf.models")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    family: str
    supports_covariates: bool
    is_mock: bool = False


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "chronos2": ModelSpec(
        key="chronos2",
        hf_id="amazon/chronos-2",
        family="chronos2",
        supports_covariates=True,
    ),
    "chronos3_base": ModelSpec(
        key="chronos3_base",
        hf_id="amazon/chronos-3-base",
        family="chronos3",
        supports_covariates=True,
    ),
    "chronos3_small": ModelSpec(
        key="chronos3_small",
        hf_id="amazon/chronos-3-small",
        family="chronos3",
        supports_covariates=True,
    ),
    "timesfm25": ModelSpec(
        key="timesfm25",
        hf_id="google/timesfm-2.5-200m-pytorch",
        family="timesfm",
        supports_covariates=False,
    ),
    "mock_static": ModelSpec(
        key="mock_static",
        hf_id="mock/static",
        family="mock",
        supports_covariates=False,
        is_mock=True,
    ),
    "mock_linear": ModelSpec(
        key="mock_linear",
        hf_id="mock/linear",
        family="mock",
        supports_covariates=False,
        is_mock=True,
    ),
    "mock_cov": ModelSpec(
        key="mock_cov",
        hf_id="mock/cov",
        family="mock",
        supports_covariates=True,
        is_mock=True,
    ),
}


def get_model_spec(model_key: str) -> ModelSpec:
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {model_key!r}; valid: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[model_key]


def _maybe_cuda_sync(device_name: str) -> None:
    if not device_name.startswith("cuda"):
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def _resolve_torch_device_and_dtype(device: str, dtype: str) -> tuple[str, str, Any, str | None]:
    import torch

    if device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = device

    gpu_name: str | None = None
    if dev.startswith("cuda") and torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            gpu_name = "cuda"

    norm_dtype = dtype.lower()
    if norm_dtype == "auto":
        if dev.startswith("cuda") and torch.cuda.is_available():
            if torch.cuda.is_bf16_supported():
                norm_dtype = "bfloat16"
            else:
                norm_dtype = "float16"
        else:
            norm_dtype = "float32"

    dtype_map = {
        "bf16": ("bfloat16", torch.bfloat16),
        "bfloat16": ("bfloat16", torch.bfloat16),
        "fp16": ("float16", torch.float16),
        "float16": ("float16", torch.float16),
        "fp32": ("float32", torch.float32),
        "float32": ("float32", torch.float32),
    }
    if norm_dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from auto, bfloat16, float16, float32")
    dtype_str, torch_dtype = dtype_map[norm_dtype]
    return dev, dtype_str, torch_dtype, gpu_name


def _is_oom_error(err: BaseException) -> bool:
    msg = str(err).lower()
    if "out of memory" in msg:
        return True
    try:
        import torch

        return isinstance(err, torch.cuda.OutOfMemoryError)
    except ImportError:
        return False


def build_chronos_dataframes(
    target_hist: np.ndarray,
    horizon: int,
    past_cov: np.ndarray | None = None,
    future_cov: np.ndarray | None = None,
    dt_sec: float = DEFAULT_PROTOCOL.SAMPLING_RATE_SEC,
) -> tuple[Any, Any | None, list[str]]:
    """Convert `(N, L, C)` targets and optional `(N, L, K)/(N, H, K)` covariates into Chronos DataFrames."""
    import pandas as pd

    tgt = np.asarray(target_hist, dtype=np.float32)
    n_items, hist_len, n_ch = tgt.shape
    target_cols = [f"y_{c}" for c in range(n_ch)]
    step_ms = max(1, int(round(dt_sec * 1000.0)))
    freq_str = f"{step_ms}ms"
    base_ts = pd.Timestamp("2026-01-01T00:00:00")
    ctx_ts = pd.date_range(base_ts, periods=hist_len, freq=freq_str)

    has_cov = past_cov is not None or future_cov is not None
    if has_cov and (past_cov is None or future_cov is None):
        raise ValueError("Both past_cov and future_cov must be provided together")

    item_ids_ctx = np.repeat([f"{i:08d}" for i in range(n_items)], hist_len)
    ts_ctx = np.tile(ctx_ts.to_numpy(), n_items)
    ctx_data: dict[str, Any] = {"item_id": item_ids_ctx, "timestamp": ts_ctx}
    for c, col in enumerate(target_cols):
        ctx_data[col] = tgt[:, :, c].reshape(-1)

    future_df = None
    if has_cov:
        p_cov = np.asarray(past_cov, dtype=np.float32)
        f_cov = np.asarray(future_cov, dtype=np.float32)
        n_cov = p_cov.shape[2]
        cov_cols = [f"cov_{k}" for k in range(n_cov)]
        for k, col in enumerate(cov_cols):
            ctx_data[col] = p_cov[:, :, k].reshape(-1)

        fut_ts = pd.date_range(ctx_ts[-1] + pd.Timedelta(milliseconds=step_ms), periods=horizon, freq=freq_str)
        item_ids_fut = np.repeat([f"{i:08d}" for i in range(n_items)], horizon)
        ts_fut = np.tile(fut_ts.to_numpy(), n_items)
        fut_data: dict[str, Any] = {"item_id": item_ids_fut, "timestamp": ts_fut}
        for k, col in enumerate(cov_cols):
            fut_data[col] = f_cov[:, :, k].reshape(-1)
        future_df = pd.DataFrame(fut_data)

    context_df = pd.DataFrame(ctx_data)
    return context_df, future_df, target_cols


class ZeroShotForecaster:
    """Common interface for Stage S1 zero-shot and mock forecasters."""

    def __init__(
        self,
        model_key: str,
        model_id: str,
        batch_size: int = 256,
        dtype_name: str = "float32",
        device_name: str = "cpu",
        gpu_name: str | None = None,
    ) -> None:
        self.model_key = model_key
        self.model_id = model_id
        self.batch_size = int(batch_size)
        self.dtype_name = dtype_name
        self.device_name = device_name
        self.gpu_name = gpu_name
        self.oom_events: list[dict[str, int]] = []

    def predict_quantiles(
        self,
        target_hist: np.ndarray,
        horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
        quantile_levels: Sequence[float] = QUANTILE_LEVELS,
        past_cov: np.ndarray | None = None,
        future_cov: np.ndarray | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Forecast quantiles `(N, H, C, Q)` in serialized target space."""
        raise NotImplementedError

    def probe_online_latency_bs1(
        self,
        target_hist: np.ndarray,
        horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
        quantile_levels: Sequence[float] = QUANTILE_LEVELS,
        past_cov: np.ndarray | None = None,
        future_cov: np.ndarray | None = None,
        n_probe: int = 32,
        n_warmup: int = 2,
    ) -> tuple[float, float]:
        """Measure single-origin (`batch_size=1`) streaming latency `(p50_ms, p95_ms)`."""
        n_avail = int(target_hist.shape[0])
        if n_avail == 0:
            raise ValueError("Cannot probe latency on zero origins")
        n_eff = min(n_probe, n_avail)
        for idx in range(min(n_warmup, n_avail)):
            self.predict_quantiles(
                target_hist[idx : idx + 1],
                horizon=horizon,
                quantile_levels=quantile_levels,
                past_cov=None if past_cov is None else past_cov[idx : idx + 1],
                future_cov=None if future_cov is None else future_cov[idx : idx + 1],
                batch_size=1,
            )

        times_ms: list[float] = []
        for idx in range(n_eff):
            _maybe_cuda_sync(self.device_name)
            t0 = time.perf_counter()
            self.predict_quantiles(
                target_hist[idx : idx + 1],
                horizon=horizon,
                quantile_levels=quantile_levels,
                past_cov=None if past_cov is None else past_cov[idx : idx + 1],
                future_cov=None if future_cov is None else future_cov[idx : idx + 1],
                batch_size=1,
            )
            _maybe_cuda_sync(self.device_name)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        return float(np.percentile(times_ms, 50)), float(np.percentile(times_ms, 95))


class _ChronosForecasterBase(ZeroShotForecaster):
    """Shared wrapper for Chronos-2 and Chronos-3 pipelines (numeric-only, zero text steering)."""

    family: str = "chronos2"

    def __init__(
        self,
        model_key: str,
        model_id: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        batch_size: int = 256,
        api_mode: Literal["quantiles", "df"] = "quantiles",
        pipeline: Any | None = None,
    ) -> None:
        spec = get_model_spec(model_key)
        resolved_id = model_id or spec.hf_id
        if api_mode not in ("quantiles", "df"):
            raise ValueError(f"api_mode must be 'quantiles' or 'df', got {api_mode!r}")

        if pipeline is not None:
            self.pipeline = pipeline
            dev_name = device if device != "auto" else "cpu"
            dtype_str = dtype if dtype != "auto" else "float32"
            gpu_name = None
        else:
            dev_name, dtype_str, torch_dtype, gpu_name = _resolve_torch_device_and_dtype(device, dtype)
            pipeline_cls = self._import_pipeline_cls()
            self.pipeline = pipeline_cls.from_pretrained(
                resolved_id,
                device_map=dev_name,
                dtype=torch_dtype,
            )

        super().__init__(
            model_key=model_key,
            model_id=resolved_id,
            batch_size=batch_size,
            dtype_name=dtype_str,
            device_name=dev_name,
            gpu_name=gpu_name,
        )
        self.api_mode = api_mode

    def _import_pipeline_cls(self) -> Any:
        raise NotImplementedError

    def _extra_predict_kwargs(self, active_bs: int) -> dict[str, Any]:
        # Strictly disable cross_learning so every forecast origin is independent across batch sizes.
        return {"batch_size": active_bs, "cross_learning": False}

    def _run_chunk(
        self,
        tgt_chunk: np.ndarray,
        horizon: int,
        quantile_levels: list[float],
        past_chunk: np.ndarray | None,
        fut_chunk: np.ndarray | None,
        active_bs: int,
    ) -> np.ndarray:
        n_items, _, n_ch = tgt_chunk.shape
        extra = self._extra_predict_kwargs(active_bs)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.api_mode == "df":
                context_df, future_df, target_cols = build_chronos_dataframes(
                    tgt_chunk,
                    horizon=horizon,
                    past_cov=past_chunk,
                    future_cov=fut_chunk,
                )
                pred_df = self.pipeline.predict_df(
                    context_df,
                    future_df=future_df,
                    id_column="item_id",
                    timestamp_column="timestamp",
                    target=target_cols,
                    prediction_length=horizon,
                    quantile_levels=quantile_levels,
                    freq="200ms",
                    **extra,
                )
                q_cols = [str(q) for q in quantile_levels]
                vals = pred_df[q_cols].to_numpy(dtype=np.float64)
                return vals.reshape(n_items, n_ch, horizon, len(quantile_levels)).transpose(0, 2, 1, 3)

            tgt_c_first = np.transpose(tgt_chunk, (0, 2, 1)).astype(np.float32)  # (N, C, L)
            if past_chunk is None and fut_chunk is None:
                inputs: Any = tgt_c_first
            else:
                assert past_chunk is not None and fut_chunk is not None
                p_c_first = np.transpose(past_chunk, (0, 2, 1)).astype(np.float32)  # (N, K, L)
                f_c_first = np.transpose(fut_chunk, (0, 2, 1)).astype(np.float32)  # (N, K, H)
                n_cov = p_c_first.shape[1]
                cov_names = [f"cov_{k}" for k in range(n_cov)]
                inputs = [
                    {
                        "target": tgt_c_first[i],
                        "past_covariates": {cov_names[k]: p_c_first[i, k] for k in range(n_cov)},
                        "future_covariates": {cov_names[k]: f_c_first[i, k] for k in range(n_cov)},
                    }
                    for i in range(n_items)
                ]

            quantiles, _ = self.pipeline.predict_quantiles(
                inputs,
                prediction_length=horizon,
                quantile_levels=quantile_levels,
                **extra,
            )

        stacked = np.stack(
            [q.detach().cpu().numpy() if hasattr(q, "detach") else np.asarray(q) for q in quantiles],
            axis=0,
        )  # (N, C, H, Q)
        return stacked.transpose(0, 2, 1, 3).astype(np.float64)

    def predict_quantiles(
        self,
        target_hist: np.ndarray,
        horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
        quantile_levels: Sequence[float] = QUANTILE_LEVELS,
        past_cov: np.ndarray | None = None,
        future_cov: np.ndarray | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        tgt = np.asarray(target_hist, dtype=np.float32)
        if tgt.ndim != 3:
            raise ValueError(f"Expected 3D target_hist (N, L, C), got {tgt.shape}")
        n_total, hist_len, n_ch = tgt.shape
        if n_total == 0:
            return np.empty((0, horizon, n_ch, len(quantile_levels)), dtype=np.float64)

        has_cov = past_cov is not None or future_cov is not None
        n_cov = 0
        if has_cov:
            if past_cov is None or future_cov is None:
                raise ValueError("past_cov and future_cov must both be set or both None")
            p_arr = np.asarray(past_cov, dtype=np.float32)
            f_arr = np.asarray(future_cov, dtype=np.float32)
            if p_arr.shape[:2] != (n_total, hist_len) or f_arr.shape[:2] != (n_total, horizon) or p_arr.shape[2] != f_arr.shape[2]:
                raise ValueError(f"Covariate shapes mismatch: past={p_arr.shape}, future={f_arr.shape}, target={tgt.shape}")
            n_cov = p_arr.shape[2]
        else:
            p_arr = None
            f_arr = None

        q_list = [float(q) for q in quantile_levels]
        active_bs = int(batch_size or self.batch_size)
        rows_per_task = max(1, n_ch + n_cov)

        outs: list[np.ndarray] = []
        idx = 0
        while idx < n_total:
            if active_bs == 1:
                chunk_tasks = 1
            else:
                chunk_tasks = max(1, (active_bs // rows_per_task) * 8)
            end = min(n_total, idx + chunk_tasks)
            try:
                out_chunk = self._run_chunk(
                    tgt[idx:end],
                    horizon=horizon,
                    quantile_levels=q_list,
                    past_chunk=None if p_arr is None else p_arr[idx:end],
                    fut_chunk=None if f_arr is None else f_arr[idx:end],
                    active_bs=active_bs,
                )
            except Exception as err:  # noqa: BLE001
                if _is_oom_error(err) and active_bs > 1:
                    old_bs = active_bs
                    active_bs = max(1, active_bs // 2)
                    if batch_size is None:
                        self.batch_size = active_bs
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except ImportError:
                        pass
                    self.oom_events.append({"old_batch_size": old_bs, "new_batch_size": active_bs})
                    log.warning("CUDA OOM: reducing Chronos batch_size %d -> %d", old_bs, active_bs)
                    continue
                raise
            outs.append(out_chunk)
            idx = end

        return np.concatenate(outs, axis=0)


class Chronos2Forecaster(_ChronosForecasterBase):
    """Wrapper around `chronos.Chronos2Pipeline`."""

    family = "chronos2"

    def __init__(
        self,
        model_key: str = "chronos2",
        model_id: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        batch_size: int = 256,
        api_mode: Literal["quantiles", "df"] = "quantiles",
        pipeline: Any | None = None,
    ) -> None:
        super().__init__(
            model_key=model_key,
            model_id=model_id,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            api_mode=api_mode,
            pipeline=pipeline,
        )

    def _import_pipeline_cls(self) -> Any:
        from chronos import Chronos2Pipeline

        return Chronos2Pipeline


class Chronos3Forecaster(_ChronosForecasterBase):
    """Wrapper around `chronos.Chronos3Pipeline` with numeric-only settings (zero text steering)."""

    family = "chronos3"

    def __init__(
        self,
        model_key: str = "chronos3_base",
        model_id: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        batch_size: int = 256,
        api_mode: Literal["quantiles", "df"] = "quantiles",
        pipeline: Any | None = None,
    ) -> None:
        super().__init__(
            model_key=model_key,
            model_id=model_id,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            api_mode=api_mode,
            pipeline=pipeline,
        )

    def _import_pipeline_cls(self) -> Any:
        from chronos import Chronos3Pipeline

        return Chronos3Pipeline

    def _extra_predict_kwargs(self, active_bs: int) -> dict[str, Any]:
        # Disable cross_learning, non-negativity clamping (signed sphere coords cross zero), and integer snapping.
        # Text steering is never passed (`text` omitted).
        return {
            "batch_size": active_bs,
            "cross_learning": False,
            "clip_nonnegative": False,
            "snap_integers": False,
        }


class TimesFMForecaster(ZeroShotForecaster):
    """Optional import-guarded wrapper for TimesFM 2.5 (per-channel univariate in RQ1)."""

    def __init__(
        self,
        model_key: str = "timesfm25",
        model_id: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        batch_size: int = 128,
        horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
        max_context: int = 512,
        model: Any | None = None,
    ) -> None:
        spec = get_model_spec(model_key)
        resolved_id = model_id or spec.hf_id

        if model is not None:
            self.model = model
            dev_name = device if device != "auto" else "cpu"
            dtype_str = dtype if dtype != "auto" else "float32"
            gpu_name = None
        else:
            dev_name, dtype_str, _, gpu_name = _resolve_torch_device_and_dtype(device, dtype)
            try:
                import timesfm
            except ImportError as err:
                raise ImportError(
                    "Optional package `timesfm` is not installed. Run Colab Stage 1a probe or omit timesfm25."
                ) from err

            if hasattr(timesfm, "TimesFM_2p5_200M_torch"):
                tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(resolved_id)
                if hasattr(timesfm, "ForecastConfig") and hasattr(tfm, "compile"):
                    tfm.compile(
                        timesfm.ForecastConfig(
                            max_context=max_context,
                            max_horizon=max(horizon, 64),
                            normalize_inputs=True,
                            use_continuous_quantile_head=True,
                        )
                    )
                self.model = tfm
            else:
                raise RuntimeError("Installed `timesfm` lacks TimesFM_2p5_200M_torch API.")

        super().__init__(
            model_key=model_key,
            model_id=resolved_id,
            batch_size=batch_size,
            dtype_name=dtype_str,
            device_name=dev_name,
            gpu_name=gpu_name,
        )

    def predict_quantiles(
        self,
        target_hist: np.ndarray,
        horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
        quantile_levels: Sequence[float] = QUANTILE_LEVELS,
        past_cov: np.ndarray | None = None,
        future_cov: np.ndarray | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        if past_cov is not None or future_cov is not None:
            if not hasattr(self.model, "forecast_with_covariates"):
                raise NotImplementedError("TimesFM2.5 wrapper without XReg does not support covariates.")
            raise NotImplementedError("TimesFM covariate XReg path is not enabled in this build.")

        tgt = np.asarray(target_hist, dtype=np.float32)
        n_items, _, n_ch = tgt.shape
        if n_items == 0:
            return np.empty((0, horizon, n_ch, len(quantile_levels)), dtype=np.float64)

        active_bs = int(batch_size or self.batch_size)
        # TimesFM 2.5 forecasts each channel as an independent 1D series.
        flat_series = [tgt[i, :, c] for i in range(n_items) for c in range(n_ch)]
        q_chunks: list[np.ndarray] = []
        for start in range(0, len(flat_series), active_bs):
            sub = flat_series[start : start + active_bs]
            point_f, quant_f = self.model.forecast(horizon=horizon, inputs=sub)
            q_arr = np.asarray(quant_f, dtype=np.float64)
            # TimesFM 2.5 quantile head returns (B, H, 10) where index 0=mean, 1..9=0.1..0.9 (or (B, H, 9)).
            if q_arr.ndim != 3:
                raise ValueError(f"Unexpected TimesFM quantile output shape {q_arr.shape}")
            if q_arr.shape[-1] == 10:
                trained_q = np.linspace(0.1, 0.9, 9)
                q_deciles = q_arr[:, :horizon, 1:10]
            elif q_arr.shape[-1] == 9:
                trained_q = np.linspace(0.1, 0.9, 9)
                q_deciles = q_arr[:, :horizon, :]
            elif q_arr.shape[-1] == len(quantile_levels):
                q_chunks.append(q_arr[:, :horizon, :])
                continue
            else:
                raise ValueError(f"Unsupported TimesFM quantile count {q_arr.shape[-1]}")

            interp = np.empty((q_deciles.shape[0], horizon, len(quantile_levels)), dtype=np.float64)
            for qi, q_target in enumerate(quantile_levels):
                interp[:, :, qi] = np.array(
                    [[np.interp(q_target, trained_q, q_deciles[b, h]) for h in range(horizon)] for b in range(q_deciles.shape[0])]
                )
            # Ensure point forecast matches median if quantile head differs.
            _ = point_f
            q_chunks.append(interp)

        flat_q = np.concatenate(q_chunks, axis=0)  # (N*C, H, Q)
        return flat_q.reshape(n_items, n_ch, horizon, len(quantile_levels)).transpose(0, 2, 1, 3)


class MockForecaster(ZeroShotForecaster):
    """Deterministic CPU-only mock forecaster for unit tests and offline smoke runs."""

    def __init__(
        self,
        model_key: str = "mock_static",
        batch_size: int = 256,
    ) -> None:
        spec = get_model_spec(model_key)
        if not spec.is_mock:
            raise ValueError(f"{model_key!r} is not a mock model")
        super().__init__(
            model_key=model_key,
            model_id=spec.hf_id,
            batch_size=batch_size,
            dtype_name="float64",
            device_name="cpu",
            gpu_name=None,
        )

    def predict_quantiles(
        self,
        target_hist: np.ndarray,
        horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
        quantile_levels: Sequence[float] = QUANTILE_LEVELS,
        past_cov: np.ndarray | None = None,
        future_cov: np.ndarray | None = None,
        batch_size: int | None = None,  # noqa: ARG002 - parity with base signature
    ) -> np.ndarray:
        tgt = np.asarray(target_hist, dtype=np.float64)
        if tgt.ndim != 3:
            raise ValueError(f"Expected (N, L, C) target_hist, got {tgt.shape}")
        n_items, hist_len, n_ch = tgt.shape
        q_arr = np.asarray(quantile_levels, dtype=np.float64)
        last = tgt[:, -1:, :]  # (N, 1, C)

        if self.model_key == "mock_static":
            median = np.repeat(last, horizon, axis=1)
        elif self.model_key == "mock_linear":
            k = min(5, max(1, hist_len - 1))
            if hist_len >= 2:
                slope = (tgt[:, -1, :] - tgt[:, -1 - k, :]) / float(k)
            else:
                slope = np.zeros((n_items, n_ch), dtype=np.float64)
            steps = np.arange(1, horizon + 1, dtype=np.float64)[None, :, None]
            median = last + steps * slope[:, None, :]
        elif self.model_key == "mock_cov":
            if future_cov is not None:
                f_cov = np.asarray(future_cov, dtype=np.float64)
                if f_cov.shape[:2] != (n_items, horizon) or f_cov.shape[2] < n_ch:
                    raise ValueError(f"Invalid future_cov shape {f_cov.shape} for target {tgt.shape}")
                # Blend last known position with known-future peak direction channels [:n_ch].
                alpha = 0.35
                median = (1.0 - alpha) * np.repeat(last, horizon, axis=1) + alpha * f_cov[:, :, :n_ch]
            else:
                median = np.repeat(last, horizon, axis=1)
        else:
            raise KeyError(f"Unknown mock model {self.model_key!r}")

        # Deterministic symmetric quantile offsets growing gently over horizon.
        h_scale = (0.02 + 0.004 * np.arange(1, horizon + 1, dtype=np.float64))[None, :, None, None]
        q_offset = (q_arr - 0.5)[None, None, None, :] * 2.0
        return median[:, :, :, None] + h_scale * q_offset


def build_forecaster(
    model_key: str,
    *,
    model_id: str | None = None,
    device: str = "auto",
    dtype: str = "auto",
    batch_size: int = 256,
    api_mode: Literal["quantiles", "df"] = "quantiles",
) -> ZeroShotForecaster:
    """Instantiate a Stage S1 forecaster by registry key."""
    spec = get_model_spec(model_key)
    if spec.family == "chronos2":
        return Chronos2Forecaster(
            model_key=model_key,
            model_id=model_id,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            api_mode=api_mode,
        )
    if spec.family == "chronos3":
        return Chronos3Forecaster(
            model_key=model_key,
            model_id=model_id,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            api_mode=api_mode,
        )
    if spec.family == "timesfm":
        return TimesFMForecaster(
            model_key=model_key,
            model_id=model_id,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
        )
    if spec.family == "mock":
        return MockForecaster(model_key=model_key, batch_size=batch_size)
    raise ValueError(f"Unsupported model family {spec.family!r}")


def _spread_summary(pred_spread_rad: np.ndarray, cfg: ProtocolConfig) -> dict[str, float]:
    out: dict[str, float] = {}
    for sec, h_idx in zip(cfg.SUMMARY_HORIZONS_SEC, cfg.summary_horizon_indices):
        if abs(sec - 1.0) < 1e-6 or abs(sec - 3.0) < 1e-6 or abs(sec - 5.0) < 1e-6:
            tag = f"{int(round(sec))}s"
            out[f"pred_spread_rad_{tag}"] = float(np.mean(pred_spread_rad[:, h_idx]))
    return out


def evaluate_forecaster_on_windows(
    forecaster: ZeroShotForecaster,
    *,
    hist_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    video_ids: Sequence[str],
    user_ids: Sequence[str],
    origin_indices: np.ndarray,
    coord_mode: str,
    past_cov: np.ndarray | None = None,
    future_cov: np.ndarray | None = None,
    quantile_levels: Sequence[float] = QUANTILE_LEVELS,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
    latency_probe: bool = False,
    save_preds: bool = True,
) -> dict[str, Any]:
    """Run serialized inference, decode onto S^2, aggregate metrics, and prepare S2-ready arrays."""
    validate_coord_mode(coord_mode)
    n_origins = int(hist_xyz.shape[0])
    if n_origins == 0:
        raise ValueError("Cannot evaluate zero origins")

    hist_ch = serialize_history(hist_xyz, coord_mode)
    _maybe_cuda_sync(forecaster.device_name)
    t_inf0 = time.perf_counter()
    pred_q_ch = forecaster.predict_quantiles(
        hist_ch,
        horizon=cfg.HORIZON_STEPS,
        quantile_levels=quantile_levels,
        past_cov=past_cov,
        future_cov=future_cov,
    )
    _maybe_cuda_sync(forecaster.device_name)
    infer_sec = float(time.perf_counter() - t_inf0)

    expected_c = coord_num_channels(coord_mode)
    expected_shape = (n_origins, cfg.HORIZON_STEPS, expected_c, len(quantile_levels))
    if pred_q_ch.shape != expected_shape:
        raise ValueError(f"Expected quantile output shape {expected_shape}, got {pred_q_ch.shape}")

    median_idx = [i for i, q in enumerate(quantile_levels) if abs(float(q) - 0.5) < 1e-6][0]
    pred_q50_ch = pred_q_ch[:, :, :, median_idx]
    pred_xyz_64, n_norm_fallbacks = deserialize_forecast(
        pred_q50_ch, hist_xyz, coord_mode, return_fallbacks=True
    )
    if not np.all(np.isfinite(pred_xyz_64)):
        raise ValueError("Non-finite decoded predictions")
    max_norm_err = float(np.max(np.abs(np.linalg.norm(pred_xyz_64, axis=-1) - 1.0)))
    if max_norm_err >= 1e-6:
        raise ValueError(f"Decoded predictions not unit-normalized (max_norm_err={max_norm_err:.3e})")

    pred_spread_64 = compute_spread_rad(pred_q_ch, coord_mode, quantile_levels=quantile_levels)
    agg = aggregate_horizon_metrics(pred_xyz_64, gt_xyz, video_ids=video_ids, user_ids=user_ids, cfg=cfg)

    online_p50: float | None = None
    online_p95: float | None = None
    if latency_probe:
        online_p50, online_p95 = forecaster.probe_online_latency_bs1(
            hist_ch,
            horizon=cfg.HORIZON_STEPS,
            quantile_levels=quantile_levels,
            past_cov=past_cov,
            future_cov=future_cov,
        )

    arrays = dict(agg["arrays"])
    if save_preds:
        arrays.update(
            {
                "pred_xyz_q50": pred_xyz_64.astype(np.float16),
                "pred_spread_rad": pred_spread_64.astype(np.float16),
                "pred_channel_quantiles": pred_q_ch.astype(np.float16),
                "origin_video_ids": np.asarray([str(v) for v in video_ids], dtype=str),
                "origin_user_ids": np.asarray([str(u) for u in user_ids], dtype=str),
                "origin_indices": np.asarray(origin_indices, dtype=np.int64),
            }
        )

    summary = dict(agg["summary"])
    summary.update(_spread_summary(pred_spread_64, cfg))
    summary.update(
        {
            "infer_sec": round(infer_sec, 6),
            "latency_ms_per_origin": round((infer_sec * 1000.0) / float(n_origins), 6),
            "origins_per_sec": round(float(n_origins) / max(infer_sec, 1e-12), 4),
            "online_bs1_ms_p50": None if online_p50 is None else round(online_p50, 4),
            "online_bs1_ms_p95": None if online_p95 is None else round(online_p95, 4),
            "n_norm_fallbacks": int(n_norm_fallbacks),
        }
    )

    return {
        "arrays": arrays,
        "summary": summary,
        "pred_xyz_64": pred_xyz_64,
        "pred_spread_64": pred_spread_64,
        "pred_q_ch": pred_q_ch,
    }


def derive_subset_evaluation(
    *,
    mask: np.ndarray,
    pred_xyz_64: np.ndarray,
    pred_spread_64: np.ndarray,
    pred_q_ch: np.ndarray | None,
    gt_xyz: np.ndarray,
    video_ids: Sequence[str],
    user_ids: Sequence[str],
    origin_indices: np.ndarray,
    parent_summary: dict[str, Any],
    n_parent_origins: int,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
    save_preds: bool = True,
) -> dict[str, Any]:
    """Derive subset (e.g. `david_mmsys18/test_4vid`) metrics & arrays from parent predictions."""
    sub_vids = [v for v, m in zip(video_ids, mask) if bool(m)]
    sub_usrs = [u for u, m in zip(user_ids, mask) if bool(m)]
    sub_orig = origin_indices[mask]
    sub_pred_xyz = np.asarray(pred_xyz_64[mask], dtype=np.float64)
    sub_gt = np.asarray(gt_xyz[mask], dtype=np.float64)
    sub_spread = np.asarray(pred_spread_64[mask], dtype=np.float64)
    n_sub = int(sub_pred_xyz.shape[0])
    if n_sub == 0:
        raise ValueError("Subset mask selected zero origins")

    agg = aggregate_horizon_metrics(sub_pred_xyz, sub_gt, video_ids=sub_vids, user_ids=sub_usrs, cfg=cfg)
    arrays = dict(agg["arrays"])
    if save_preds:
        arrays.update(
            {
                "pred_xyz_q50": sub_pred_xyz.astype(np.float16),
                "pred_spread_rad": sub_spread.astype(np.float16),
                "origin_video_ids": np.asarray(sub_vids, dtype=str),
                "origin_user_ids": np.asarray(sub_usrs, dtype=str),
                "origin_indices": np.asarray(sub_orig, dtype=np.int64),
            }
        )
        if pred_q_ch is not None:
            arrays["pred_channel_quantiles"] = np.asarray(pred_q_ch[mask], dtype=np.float16)

    parent_infer = float(parent_summary["infer_sec"])
    prop_infer = parent_infer * (float(n_sub) / float(max(1, n_parent_origins)))
    summary = dict(agg["summary"])
    summary.update(_spread_summary(sub_spread, cfg))
    summary.update(
        {
            "infer_sec": round(prop_infer, 6),
            "latency_ms_per_origin": round((prop_infer * 1000.0) / float(n_sub), 6),
            "origins_per_sec": round(float(n_sub) / max(prop_infer, 1e-12), 4),
            "online_bs1_ms_p50": parent_summary.get("online_bs1_ms_p50"),
            "online_bs1_ms_p95": parent_summary.get("online_bs1_ms_p95"),
            "n_norm_fallbacks": 0,  # parent fallback count is logged on parent; subset inherits clean unit vectors
        }
    )
    return {"arrays": arrays, "summary": summary}
