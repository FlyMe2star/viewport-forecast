"""Clean-room PyTorch reimplementation of MANSY MTIO-Transformer with spherical hygiene.

`torch` is strictly lazy-imported so importing `vpf.mansy_mtio` on CPU-only
environments without touching neural classes loads zero ML frameworks.

Architecture and training match the published MTIO encoder-decoder Transformer:
- Multi-Trajectory Input-Output (MTIO) implicit ensemble (`num_head=3`, `repeat_prob=0.5`)
- Informer-style `DistillLayer` (circular Conv1d + BatchNorm1d + ELU + MaxPool1d)
- Free-running causal autoregressive rollout over `H=25` steps (no teacher forcing)

Principled spherical hygiene additions over naive equirectangular arithmetic:
1. Non-periodic colatitude `v` error (no north/south pole wrap aliasing) paired with
   periodic azimuth `u` wrap distance in the training loss.
2. Seam-safe extrinsic spherical mean across ensemble heads on S^2 at inference
   (eliminates +/-180 deg seam discontinuity when heads straddle u=0/1).
3. Single-pass encoder memory caching across autoregressive decoding steps at
   inference (mathematically identical to step-wise re-encoding in eval mode).
"""

from __future__ import annotations

import logging
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from vpf.coords import unit_renorm
from vpf.metrics import orthodromic_distance_rad
from vpf.neural_baselines import (
    _resolve_device,
    _seed_everything,
    _sync_if_cuda,
    compute_file_sha256,
    count_parameters,
)
from vpf.protocol import (
    DEFAULT_PROTOCOL,
    ProtocolConfig,
    cartesian_to_eulerian,
    eulerian_to_cartesian,
    normalize_xyz,
)

log = logging.getLogger("vpf.mansy_mtio")

MANSY_METHOD_KEY: str = "mansy_mtio"
MANSY_NUM_HEAD: int = 3
MANSY_NUM_ENCODER_LAYERS: int = 2
MANSY_NUM_DECODER_LAYERS: int = 2
MANSY_NHEAD: int = 8
MANSY_DROPOUT: float = 0.1
MANSY_PE_DROPOUT: float = 0.2
MANSY_REPEAT_PROB: float = 0.5
MANSY_WEIGHT_DECAY: float = 1e-4
MANSY_ETA_MIN: float = 1e-5
MANSY_GRAD_CLIP: float = 1.0
MANSY_BATCH_SIZE: int = 512
MANSY_MAX_EPOCHS: int = 50
MANSY_PATIENCE: int = 10
MANSY_SEED: int = DEFAULT_PROTOCOL.RANDOM_SEED
MANSY_RESUME_SCHEMA_VERSION: str = "b4.mansy_mtio.resume.v1"

_LAZY_CLASS_NAMES: tuple[str, ...] = (
    "SinusoidalPositionalEncoding",
    "ViewportEmbedding",
    "DistillLayer",
    "MansyMTIONet",
    "MansyDataset",
)
_TORCH_CLASSES: dict[str, Any] | None = None


def xyz_to_uv(xyz: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert `(..., 3)` unit-sphere vectors to normalized equirectangular `(u, v)` in `[0, 1]^2`.

    `u = theta / (2*pi) in [0, 1)` is periodic azimuth; `v = phi / pi in [0, 1]` is colatitude.
    """
    theta, phi = cartesian_to_eulerian(xyz, eps=eps)
    u = np.mod(theta / (2.0 * np.pi), 1.0)
    v = np.clip(phi / np.pi, 0.0, 1.0)
    return np.stack((u, v), axis=-1)


def uv_to_xyz(uv: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert normalized equirectangular `(..., 2)` `(u, v)` coordinates to unit vectors on S^2."""
    arr = np.asarray(uv, dtype=np.float64)
    if arr.shape[-1] != 2:
        raise ValueError(f"Expected last dimension 2 for uv, got shape {arr.shape}")
    u = np.mod(arr[..., 0], 1.0)
    v = np.clip(arr[..., 1], 0.0, 1.0)
    theta = 2.0 * np.pi * u
    phi = np.pi * v
    return normalize_xyz(eulerian_to_cartesian(theta, phi), eps=eps)


def ensemble_uv_to_xyz(
    uv_heads: np.ndarray,
    fallback_xyz: np.ndarray | None = None,
    eps: float = 1e-8,
) -> tuple[np.ndarray, int]:
    """Seam-safe extrinsic spherical mean across ensemble heads `(..., num_head, 2)` -> `(..., 3)`.

    Falls back to head 0 when the mean vector norm is `< eps` (or non-finite), then
    `fallback_xyz` (or `[1, 0, 0]`) if head 0 itself is non-finite.
    """
    arr = np.asarray(uv_heads, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] != 2 or arr.shape[-2] < 1:
        raise ValueError(f"Expected shape (..., num_head, 2) with num_head >= 1, got {arr.shape}")

    finite_heads = np.all(np.isfinite(arr), axis=-1)
    safe_uv = np.where(finite_heads[..., None], arr, 0.0)
    p_heads = uv_to_xyz(safe_uv)

    if not np.all(finite_heads):
        head_sum = np.sum(np.where(finite_heads[..., None], p_heads, 0.0), axis=-2)
        n_valid = np.sum(finite_heads, axis=-1, keepdims=True)
        mean_p = np.where(n_valid > 0, head_sum / np.maximum(n_valid, 1), np.nan)
    else:
        mean_p = np.mean(p_heads, axis=-2)

    norms = np.linalg.norm(np.where(np.isfinite(mean_p), mean_p, 0.0), axis=-1)
    degenerate = (~np.all(np.isfinite(mean_p), axis=-1)) | (norms < eps)
    n_fallbacks = int(np.sum(degenerate))

    if n_fallbacks == 0:
        return normalize_xyz(mean_p, eps=1e-12), 0

    head0_valid = finite_heads[..., 0]
    head0 = p_heads[..., 0, :]
    if fallback_xyz is None:
        ext_fb = np.zeros(mean_p.shape, dtype=np.float64)
        ext_fb[..., 0] = 1.0
    else:
        ext_fb = np.broadcast_to(normalize_xyz(np.asarray(fallback_xyz, dtype=np.float64)), mean_p.shape)
    fallback_sel = np.where(head0_valid[..., None], head0, ext_fb)
    combined = np.where(degenerate[..., None], fallback_sel, mean_p)
    return normalize_xyz(combined, eps=1e-12), n_fallbacks


def _get_torch_classes() -> dict[str, Any]:
    global _TORCH_CLASSES
    if _TORCH_CLASSES is not None:
        return _TORCH_CLASSES

    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset

    class SinusoidalPositionalEncoding(nn.Module):
        """Fixed sinusoidal positional encoding with input dropout."""

        def __init__(self, d_model: int, dropout: float = MANSY_PE_DROPOUT, max_len: int = 5000) -> None:
            super().__init__()
            self.dropout = nn.Dropout(p=float(dropout))
            pe = torch.zeros(int(max_len), int(d_model), dtype=torch.float32)
            position = torch.arange(0, int(max_len), dtype=torch.float32).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, int(d_model), 2, dtype=torch.float32) * -(math.log(10000.0) / float(d_model))
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.pe[:, : x.size(1)].to(dtype=x.dtype)
            return self.dropout(x)

    class ViewportEmbedding(nn.Module):
        """Vectorized linear projection of concatenated MTIO coordinates into `d_model`."""

        def __init__(self, in_channels: int, embedding_dim: int) -> None:
            super().__init__()
            self.in_channels = int(in_channels)
            self.embedding_dim = int(embedding_dim)
            self.linear = nn.Linear(self.in_channels, self.embedding_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x)

    class DistillLayer(nn.Module):
        """Informer-style temporal distillation block compressing encoder memory by ~2x."""

        def __init__(self, d_model: int) -> None:
            super().__init__()
            c = int(d_model)
            self.down_conv = nn.Conv1d(
                in_channels=c,
                out_channels=c,
                kernel_size=3,
                padding=1,
                padding_mode="circular",
            )
            self.norm = nn.BatchNorm1d(c)
            self.activation = nn.ELU()
            self.max_pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.down_conv(x.transpose(1, 2))
            y = self.norm(y)
            y = self.activation(y)
            y = self.max_pool(y)
            return y.transpose(1, 2)

    class MansyMTIONet(nn.Module):
        """Clean-room MTIO encoder-decoder Transformer for 360-degree viewport forecasting."""

        def __init__(
            self,
            m_history: int = 5,
            horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
            d_model: int = 128,
            nhead: int = MANSY_NHEAD,
            num_encoder_layers: int = MANSY_NUM_ENCODER_LAYERS,
            num_decoder_layers: int = MANSY_NUM_DECODER_LAYERS,
            dim_feedforward: int | None = None,
            dropout: float = MANSY_DROPOUT,
            pe_dropout: float = MANSY_PE_DROPOUT,
            num_head: int = MANSY_NUM_HEAD,
            in_channel: int = 2,
            repeat_prob: float = MANSY_REPEAT_PROB,
            seed: int = MANSY_SEED,
        ) -> None:
            super().__init__()
            self.m_history = int(m_history)
            self.horizon = int(horizon)
            self.d_model = int(d_model)
            self.nhead = int(nhead)
            self.num_encoder_layers = int(num_encoder_layers)
            self.num_decoder_layers = int(num_decoder_layers)
            self.dim_feedforward = int(self.d_model if dim_feedforward is None else dim_feedforward)
            self.dropout = float(dropout)
            self.pe_dropout = float(pe_dropout)
            self.num_head = int(num_head)
            self.in_channel = int(in_channel)
            self.repeat_prob = float(repeat_prob)
            self.seed = int(seed)

            if self.d_model % self.nhead != 0:
                raise ValueError(f"d_model={self.d_model} must be divisible by nhead={self.nhead}")
            if not (0.0 <= self.repeat_prob <= 1.0):
                raise ValueError(f"repeat_prob must be in [0, 1], got {self.repeat_prob}")

            mtio_dim = self.in_channel * self.num_head
            self.embedding = ViewportEmbedding(in_channels=mtio_dim, embedding_dim=self.d_model)
            self.pos_encoding = SinusoidalPositionalEncoding(d_model=self.d_model, dropout=self.pe_dropout)

            enc_layer = nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=self.nhead,
                dim_feedforward=self.dim_feedforward,
                dropout=self.dropout,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                enc_layer,
                num_layers=self.num_encoder_layers,
                norm=nn.LayerNorm(self.d_model),
            )
            self.distill = DistillLayer(self.d_model)

            dec_layer = nn.TransformerDecoderLayer(
                d_model=self.d_model,
                nhead=self.nhead,
                dim_feedforward=self.dim_feedforward,
                dropout=self.dropout,
                batch_first=True,
            )
            self.decoder = nn.TransformerDecoder(
                dec_layer,
                num_layers=self.num_decoder_layers,
                norm=nn.LayerNorm(self.d_model),
            )
            self.predictor = nn.Sequential(nn.Linear(self.d_model, mtio_dim), nn.Sigmoid())

            self._rng = torch.Generator(device="cpu")
            self._rng.manual_seed(self.seed)

        def encode_memory(self, src: torch.Tensor) -> torch.Tensor:
            """Encode concatenated `(B, M, 2*num_head)` history into distilled encoder memory."""
            src_emb = self.pos_encoding(self.embedding(src))
            enc_out = self.encoder(src_emb)
            return self.distill(enc_out)

        def _decode_step(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
            tgt_emb = self.pos_encoding(self.embedding(tgt))
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                tgt_emb.size(1),
                device=tgt_emb.device,
                dtype=tgt_emb.dtype,
            )
            dec_out = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
            return self.predictor(dec_out[:, -1, :])

        def decode_autoregressive(
            self,
            memory: torch.Tensor,
            current: torch.Tensor,
            horizon: int | None = None,
        ) -> torch.Tensor:
            """Free-running causal rollout from `(B, 1, 2*num_head)` current token using cached memory."""
            h_steps = self.horizon if horizon is None else int(horizon)
            tgt = current
            for _ in range(h_steps):
                step_pred = self._decode_step(tgt, memory).unsqueeze(1)
                tgt = torch.cat((tgt, step_pred), dim=1)
            return tgt[:, 1:, :]

        def _decode_autoregressive_uncached(
            self,
            src: torch.Tensor,
            current: torch.Tensor,
            horizon: int | None = None,
        ) -> torch.Tensor:
            """Reference uncached decoder loop re-encoding `src` at each rollout step."""
            h_steps = self.horizon if horizon is None else int(horizon)
            tgt = current
            for _ in range(h_steps):
                memory = self.encode_memory(src)
                step_pred = self._decode_step(tgt, memory).unsqueeze(1)
                tgt = torch.cat((tgt, step_pred), dim=1)
            return tgt[:, 1:, :]

        def forward_train(
            self,
            history_uv: torch.Tensor,
            current_uv: torch.Tensor,
            future_uv: torch.Tensor,
            *,
            generator: torch.Generator | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Run one MTIO training forward pass with `repeat_prob` batch-shuffle mixing."""
            if history_uv.ndim != 3 or history_uv.shape[-1] != self.in_channel:
                raise ValueError(f"Expected history_uv (B, M, {self.in_channel}), got {history_uv.shape}")
            if current_uv.ndim != 3 or current_uv.shape[1:] != (1, self.in_channel):
                raise ValueError(f"Expected current_uv (B, 1, {self.in_channel}), got {current_uv.shape}")
            if future_uv.ndim != 3 or future_uv.shape[-1] != self.in_channel:
                raise ValueError(f"Expected future_uv (B, H, {self.in_channel}), got {future_uv.shape}")

            bsz = int(history_uv.shape[0])
            gen = self._rng if generator is None else generator
            draw = float(torch.rand((), generator=gen).item())

            if draw < self.repeat_prob:
                multi_hist = [history_uv for _ in range(self.num_head)]
                multi_cur = [current_uv for _ in range(self.num_head)]
                multi_fut = [future_uv for _ in range(self.num_head)]
            else:
                multi_hist = [history_uv]
                multi_cur = [current_uv]
                multi_fut = [future_uv]
                for _ in range(self.num_head - 1):
                    perm = torch.randperm(bsz, generator=gen).to(device=history_uv.device)
                    multi_hist.append(history_uv[perm])
                    multi_cur.append(current_uv[perm])
                    multi_fut.append(future_uv[perm])

            src = torch.cat(multi_hist, dim=-1)
            cur = torch.cat(multi_cur, dim=-1)
            gt_multi = torch.cat(multi_fut, dim=-1)
            memory = self.encode_memory(src)
            pred_multi = self.decode_autoregressive(memory, cur, horizon=int(future_uv.shape[1]))
            return pred_multi, gt_multi

        def predict_uv_heads(
            self,
            history_uv: torch.Tensor,
            current_uv: torch.Tensor,
            horizon: int | None = None,
            *,
            use_cache: bool = True,
        ) -> torch.Tensor:
            """Predict `(B, H, num_head, 2)` normalized `(u, v)` coordinates across all MTIO heads."""
            if history_uv.ndim != 3 or history_uv.shape[-1] != self.in_channel:
                raise ValueError(f"Expected history_uv (B, M, {self.in_channel}), got {history_uv.shape}")
            if current_uv.ndim != 3 or current_uv.shape[1:] != (1, self.in_channel):
                raise ValueError(f"Expected current_uv (B, 1, {self.in_channel}), got {current_uv.shape}")

            h_steps = self.horizon if horizon is None else int(horizon)
            src = history_uv.repeat(1, 1, self.num_head)
            cur = current_uv.repeat(1, 1, self.num_head)
            if use_cache:
                memory = self.encode_memory(src)
                pred_multi = self.decode_autoregressive(memory, cur, horizon=h_steps)
            else:
                pred_multi = self._decode_autoregressive_uncached(src, cur, horizon=h_steps)
            return pred_multi.view(int(history_uv.shape[0]), h_steps, self.num_head, self.in_channel)

        @staticmethod
        def uv_heads_to_xyz(uv_heads: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
            """Seam-safe extrinsic spherical mean on S^2 from `(B, H, num_head, 2)` predictions."""
            u = torch.remainder(uv_heads[..., 0], 1.0)
            v = torch.clamp(uv_heads[..., 1], 0.0, 1.0)
            theta = 2.0 * math.pi * u
            phi = math.pi * v
            sin_phi = torch.sin(phi)
            p_heads = torch.stack(
                (torch.cos(theta) * sin_phi, torch.sin(theta) * sin_phi, torch.cos(phi)),
                dim=-1,
            )
            mean_p = p_heads.mean(dim=-2)
            norms = torch.linalg.norm(mean_p, dim=-1, keepdim=True)
            p0 = p_heads[..., 0, :]
            deg = (~torch.all(torch.isfinite(mean_p), dim=-1, keepdim=True)) | (norms < eps)
            raw = torch.where(deg, p0, mean_p)
            raw_norm = torch.clamp(torch.linalg.norm(raw, dim=-1, keepdim=True), min=1e-12)
            return raw / raw_norm

        def predict_xyz(
            self,
            hist_xyz: torch.Tensor,
            horizon: int | None = None,
            *,
            use_cache: bool = True,
        ) -> torch.Tensor:
            """Predict `(B, H, 3)` unit-sphere trajectories from `(B, M+1, 3)` Cartesian history."""
            if hist_xyz.ndim != 3 or hist_xyz.shape[1] < 2 or hist_xyz.shape[-1] != 3:
                raise ValueError(f"Expected hist_xyz (B, >=2, 3), got {hist_xyz.shape}")
            r = torch.clamp(torch.linalg.norm(hist_xyz, dim=-1), min=1e-12)
            theta = torch.remainder(torch.atan2(hist_xyz[..., 1], hist_xyz[..., 0]), 2.0 * math.pi)
            phi = torch.acos(torch.clamp(hist_xyz[..., 2] / r, -1.0, 1.0))
            hist_uv = torch.stack(
                (
                    torch.remainder(theta / (2.0 * math.pi), 1.0),
                    torch.clamp(phi / math.pi, 0.0, 1.0),
                ),
                dim=-1,
            )
            uv_heads = self.predict_uv_heads(
                hist_uv[:, :-1, :],
                hist_uv[:, -1:, :],
                horizon=horizon,
                use_cache=use_cache,
            )
            return self.uv_heads_to_xyz(uv_heads)

        def forward(self, hist_xyz: torch.Tensor, horizon: int | None = None) -> torch.Tensor:
            """Default inference forward mapping `(B, M+1, 3)` Cartesian history to `(B, H, 3)`."""
            return self.predict_xyz(hist_xyz, horizon=horizon, use_cache=True)

    class MansyDataset(Dataset):
        """In-memory `(history_uv, current_uv, future_uv)` trajectory dataset."""

        def __init__(self, hist_xyz: np.ndarray, gt_xyz: np.ndarray) -> None:
            hist_arr = np.asarray(hist_xyz, dtype=np.float64)
            gt_arr = np.asarray(gt_xyz, dtype=np.float64)
            if hist_arr.ndim != 3 or hist_arr.shape[1] < 2 or hist_arr.shape[2] != 3:
                raise ValueError(f"Expected hist_xyz (N, M+1, 3), got {hist_arr.shape}")
            if gt_arr.ndim != 3 or gt_arr.shape[0] != hist_arr.shape[0] or gt_arr.shape[2] != 3:
                raise ValueError(f"Expected gt_xyz ({hist_arr.shape[0]}, H, 3), got {gt_arr.shape}")

            hist_uv = xyz_to_uv(hist_arr).astype(np.float32)
            gt_uv = xyz_to_uv(gt_arr).astype(np.float32)
            self.history_uv = torch.from_numpy(hist_uv[:, :-1, :].copy())
            self.current_uv = torch.from_numpy(hist_uv[:, -1:, :].copy())
            self.future_uv = torch.from_numpy(gt_uv.copy())

        def __len__(self) -> int:
            return int(self.history_uv.shape[0])

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return self.history_uv[idx], self.current_uv[idx], self.future_uv[idx]

    for cls_obj in (
        SinusoidalPositionalEncoding,
        ViewportEmbedding,
        DistillLayer,
        MansyMTIONet,
        MansyDataset,
    ):
        cls_obj.__module__ = __name__

    _TORCH_CLASSES = {
        "SinusoidalPositionalEncoding": SinusoidalPositionalEncoding,
        "ViewportEmbedding": ViewportEmbedding,
        "DistillLayer": DistillLayer,
        "MansyMTIONet": MansyMTIONet,
        "MansyDataset": MansyDataset,
    }
    return _TORCH_CLASSES


def __getattr__(name: str) -> Any:
    if name in _LAZY_CLASS_NAMES:
        return _get_torch_classes()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_mansy_model(
    *,
    m_history: int = 5,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    d_model: int = 128,
    nhead: int = MANSY_NHEAD,
    num_encoder_layers: int = MANSY_NUM_ENCODER_LAYERS,
    num_decoder_layers: int = MANSY_NUM_DECODER_LAYERS,
    dim_feedforward: int | None = None,
    dropout: float = MANSY_DROPOUT,
    pe_dropout: float = MANSY_PE_DROPOUT,
    num_head: int = MANSY_NUM_HEAD,
    repeat_prob: float = MANSY_REPEAT_PROB,
    seed: int = MANSY_SEED,
) -> Any:
    """Instantiate `MansyMTIONet` with exact architecture hyperparameters."""
    classes = _get_torch_classes()
    return classes["MansyMTIONet"](
        m_history=m_history,
        horizon=horizon,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        dim_feedforward=d_model if dim_feedforward is None else dim_feedforward,
        dropout=dropout,
        pe_dropout=pe_dropout,
        num_head=num_head,
        repeat_prob=repeat_prob,
        seed=seed,
    )


def mansy_uv_loss(
    pred_multi: Any,
    gt_multi: Any,
    *,
    num_head: int = MANSY_NUM_HEAD,
    in_channel: int = 2,
) -> Any:
    """Sum over heads of mean squared viewport error (periodic azimuth `u`, direct colatitude `v`)."""
    import torch

    pred_f = pred_multi.float().view(*pred_multi.shape[:-1], int(num_head), int(in_channel))
    gt_f = gt_multi.float().view(*gt_multi.shape[:-1], int(num_head), int(in_channel))

    u_pred = pred_f[..., 0]
    u_gt = gt_f[..., 0]
    diff_u = torch.abs(u_pred - u_gt)
    d_u = torch.minimum(
        diff_u,
        torch.minimum(torch.abs(u_pred + 1.0 - u_gt), torch.abs(u_pred - 1.0 - u_gt)),
    )
    d_v = torch.abs(pred_f[..., 1] - gt_f[..., 1])
    sq_err = 0.5 * (d_u * d_u + d_v * d_v)
    reduce_dims = tuple(range(pred_f.ndim - 2))
    per_head_mse = torch.mean(sq_err, dim=reduce_dims)
    return torch.sum(per_head_mse)


@np.errstate(all="ignore")
def _predict_mansy_arrays(
    model: Any,
    loader: Any,
    device: Any,
    fallback_p_t: np.ndarray,
    *,
    use_amp: bool = False,
) -> tuple[np.ndarray, float, int]:
    """Run deterministic cached inference over `loader`, returning `(pred_xyz_64, avg_loss, n_fallbacks)`."""
    import torch

    model.eval()
    preds_uv_heads: list[np.ndarray] = []
    loss_sum = 0.0
    n_items = 0

    amp_enabled = bool(use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    num_head = int(model.num_head)
    horizon = int(model.horizon)

    with torch.inference_mode():
        for hist_uv, cur_uv, fut_uv in loader:
            hist_uv = hist_uv.to(device, non_blocking=True)
            cur_uv = cur_uv.to(device, non_blocking=True)
            fut_uv = fut_uv.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                uv_heads = model.predict_uv_heads(hist_uv, cur_uv, horizon=horizon, use_cache=True)
                pred_flat = uv_heads.reshape(int(hist_uv.shape[0]), horizon, num_head * 2)
                gt_flat = fut_uv.repeat(1, 1, num_head)
                loss_b = mansy_uv_loss(pred_flat, gt_flat, num_head=num_head, in_channel=2)
            bs = int(hist_uv.shape[0])
            loss_sum += float(loss_b.item()) * bs
            n_items += bs
            preds_uv_heads.append(uv_heads.float().cpu().numpy())

    uv_np = np.concatenate(preds_uv_heads, axis=0).astype(np.float64)
    fb_bcast = np.broadcast_to(normalize_xyz(fallback_p_t)[:, None, :], (*uv_np.shape[:2], 3))
    pred_sph, n_deg_fb = ensemble_uv_to_xyz(uv_np, fallback_xyz=fb_bcast, eps=1e-8)
    pred_unit, n_renorm_fb = unit_renorm(pred_sph, fallback_xyz=fb_bcast, eps=1e-8)
    avg_loss = loss_sum / float(max(1, n_items))
    return pred_unit, float(avg_loss), int(n_deg_fb + n_renorm_fb)


def mansy_resume_state_path(checkpoint_path: Path) -> Path:
    """Return the conventional epoch-level resume state path for a trial checkpoint."""
    return checkpoint_path.parent / "resume" / f"{checkpoint_path.stem}.resume.pt"


def _move_tensors_to_cpu(obj: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _move_tensors_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_tensors_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_tensors_to_cpu(v) for v in obj)
    return obj


def _serialize_numpy_rng_state(state: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "bit_generator": str(state[0]),
        "keys": [int(v) for v in np.asarray(state[1], dtype=np.uint32).tolist()],
        "pos": int(state[2]),
        "has_gauss": int(state[3]),
        "cached_gaussian": float(state[4]),
    }


def _restore_numpy_rng_state(payload: Mapping[str, Any]) -> None:
    np.random.set_state(
        (
            str(payload["bit_generator"]),
            np.asarray(payload["keys"], dtype=np.uint32),
            int(payload["pos"]),
            int(payload["has_gauss"]),
            float(payload["cached_gaussian"]),
        )
    )


def _serialize_python_rng_state(state: tuple[Any, ...]) -> list[Any]:
    return [int(state[0]), [int(v) for v in state[1]], state[2]]


def _restore_python_rng_state(payload: Sequence[Any]) -> None:
    random.setstate((int(payload[0]), tuple(int(v) for v in payload[1]), payload[2]))


def save_mansy_resume_state(
    path: Path,
    *,
    epoch: int,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    dl_gen: Any,
    best_epoch: int,
    best_val_mean_all: float,
    best_val_5s: float,
    best_val_1s: float,
    best_val_loss: float,
    best_state: Mapping[str, Any] | None,
    no_improve: int,
    history: Sequence[Mapping[str, Any]],
    train_sec_accum: float,
    meta: Mapping[str, Any],
) -> None:
    """Atomically save epoch-level MANSY training state for post-disconnect resume."""
    import torch

    cuda_rng: list[Any] | None = None
    if torch.cuda.is_available():
        try:
            cuda_rng = [s.detach().cpu().clone() for s in torch.cuda.get_rng_state_all()]
        except RuntimeError:
            cuda_rng = None

    payload: dict[str, Any] = {
        "schema_version": MANSY_RESUME_SCHEMA_VERSION,
        "epoch": int(epoch),
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state_dict": _move_tensors_to_cpu(optimizer.state_dict()),
        "scheduler_state_dict": _move_tensors_to_cpu(scheduler.state_dict()),
        "scaler_state_dict": _move_tensors_to_cpu(scaler.state_dict()) if scaler is not None else {},
        "best_epoch": int(best_epoch),
        "best_val_mean_all": float(best_val_mean_all),
        "best_val_5s": float(best_val_5s),
        "best_val_1s": float(best_val_1s),
        "best_val_loss": float(best_val_loss),
        "best_state_dict": (
            None
            if best_state is None
            else {k: v.detach().cpu().clone() for k, v in best_state.items()}
        ),
        "no_improve": int(no_improve),
        "history": [dict(row) for row in history],
        "train_sec_accum": float(train_sec_accum),
        "rng_python": _serialize_python_rng_state(random.getstate()),
        "rng_numpy": _serialize_numpy_rng_state(np.random.get_state()),
        "rng_torch_cpu": torch.get_rng_state().detach().cpu().clone(),
        "rng_torch_cuda": cuda_rng,
        "rng_dl_gen": dl_gen.get_state().detach().cpu().clone(),
        "rng_model": model._rng.get_state().detach().cpu().clone(),
        "meta": dict(meta),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pt")
    try:
        with tmp.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def load_mansy_resume_state(path: Path) -> dict[str, Any]:
    """Load epoch-level MANSY training resume state safely with `weights_only=True`."""
    import torch

    if not path.is_file():
        raise FileNotFoundError(f"Missing MANSY resume state: {path}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as err:
        raise RuntimeError(f"Failed to load MANSY resume state {path}: {err}") from err
    if not isinstance(state, dict) or state.get("schema_version") != MANSY_RESUME_SCHEMA_VERSION:
        got = state.get("schema_version") if isinstance(state, dict) else type(state).__name__
        raise RuntimeError(
            f"Unsupported MANSY resume state schema in {path}: "
            f"expected {MANSY_RESUME_SCHEMA_VERSION!r}, got {got!r}"
        )
    return state


def _validate_mansy_resume_meta(
    saved_meta: Mapping[str, Any],
    expected_meta: Mapping[str, Any],
    *,
    path: Path,
) -> None:
    exact_keys = (
        "model_name",
        "dataset",
        "m_history",
        "horizon",
        "d_model",
        "nhead",
        "num_encoder_layers",
        "num_decoder_layers",
        "dim_feedforward",
        "num_head",
        "max_epochs",
        "patience",
        "seed",
    )
    float_keys = (
        "dropout",
        "pe_dropout",
        "repeat_prob",
        "lr",
        "weight_decay",
        "eta_min",
        "grad_clip",
    )
    for key in exact_keys:
        if saved_meta.get(key) != expected_meta[key]:
            raise RuntimeError(
                f"Resume state metadata mismatch in {path} for {key!r}: "
                f"saved={saved_meta.get(key)!r} != expected={expected_meta[key]!r}"
            )
    for key in float_keys:
        saved_val = saved_meta.get(key)
        if saved_val is None or abs(float(saved_val) - float(expected_meta[key])) > 1e-12:
            raise RuntimeError(
                f"Resume state metadata mismatch in {path} for {key!r}: "
                f"saved={saved_val!r} != expected={expected_meta[key]!r}"
            )
    saved_bs = saved_meta.get("batch_size")
    if saved_bs is not None and int(saved_bs) != int(expected_meta["batch_size"]):
        log.warning(
            "Resuming %s/%s from %s with different batch_size (%s -> %d)",
            expected_meta["dataset"],
            MANSY_METHOD_KEY,
            path,
            saved_bs,
            int(expected_meta["batch_size"]),
        )


def save_mansy_checkpoint(
    path: Path,
    *,
    model: Any,
    dataset: str,
    m_history: int,
    horizon: int,
    best_epoch: int,
    best_val_ortho_mean_all: float,
    best_val_ortho_5s: float,
    seed: int,
    extra_config: Mapping[str, Any] | None = None,
) -> str:
    """Atomically save a MANSY checkpoint with primitive metadata and return SHA-256."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pt")
    payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_name": MANSY_METHOD_KEY,
        "dataset": str(dataset),
        "sal_source": "none",
        "m_history": int(m_history),
        "horizon": int(horizon),
        "d_model": int(model.d_model),
        "nhead": int(model.nhead),
        "num_encoder_layers": int(model.num_encoder_layers),
        "num_decoder_layers": int(model.num_decoder_layers),
        "dim_feedforward": int(model.dim_feedforward),
        "dropout": float(model.dropout),
        "pe_dropout": float(model.pe_dropout),
        "num_head": int(model.num_head),
        "repeat_prob": float(model.repeat_prob),
        "n_params": count_parameters(model),
        "best_epoch": int(best_epoch),
        "best_val_ortho_mean_all": float(best_val_ortho_mean_all),
        "best_val_ortho_5s": float(best_val_ortho_5s),
        "seed": int(seed),
        "config": dict(extra_config or {}),
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return compute_file_sha256(path)


def load_mansy_checkpoint(
    path: Path,
    *,
    expected_sha256: str | None = None,
    device: str = "auto",
) -> tuple[Any, dict[str, Any], Any, str | None]:
    """Verify SHA-256 (if provided), load MANSY checkpoint, and return `(model, meta, device, gpu_name)`."""
    import torch

    if not path.is_file():
        raise FileNotFoundError(f"Missing MANSY checkpoint: {path}")
    actual_sha = compute_file_sha256(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual_sha}")

    dev, gpu_name = _resolve_device(device)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_mansy_model(
        m_history=int(ckpt["m_history"]),
        horizon=int(ckpt["horizon"]),
        d_model=int(ckpt["d_model"]),
        nhead=int(ckpt["nhead"]),
        num_encoder_layers=int(ckpt["num_encoder_layers"]),
        num_decoder_layers=int(ckpt["num_decoder_layers"]),
        dim_feedforward=int(ckpt["dim_feedforward"]),
        dropout=float(ckpt["dropout"]),
        pe_dropout=float(ckpt["pe_dropout"]),
        num_head=int(ckpt["num_head"]),
        repeat_prob=float(ckpt["repeat_prob"]),
        seed=int(ckpt["seed"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev)
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    meta["actual_sha256"] = actual_sha
    return model, meta, dev, gpu_name


def probe_mansy_latency_bs1(
    *,
    model: Any,
    dataset_obj: Any,
    device: Any,
    n_warmup: int = 10,
    n_probe: int = 200,
) -> tuple[float, float]:
    """Measure single-origin (`bs=1`) streaming latency `(p50_ms, p95_ms)` with CUDA sync."""
    import torch

    n_avail = len(dataset_obj)
    if n_avail == 0:
        raise ValueError("Cannot probe MANSY latency on zero origins")
    model.eval()
    warmup_idx = np.arange(min(n_warmup, n_avail), dtype=np.int64)
    probe_idx = np.linspace(0, n_avail - 1, num=min(n_probe, n_avail), dtype=np.int64)

    def _run_one(idx: int) -> None:
        hist_uv, cur_uv, _ = dataset_obj[int(idx)]
        uv_heads = model.predict_uv_heads(
            hist_uv.unsqueeze(0).to(device),
            cur_uv.unsqueeze(0).to(device),
            use_cache=True,
        )
        out = model.uv_heads_to_xyz(uv_heads)
        _ = out.cpu()

    with torch.inference_mode():
        for idx in warmup_idx.tolist():
            _run_one(idx)
        _sync_if_cuda(device)

        times_ms: list[float] = []
        for idx in probe_idx.tolist():
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            _run_one(idx)
            _sync_if_cuda(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    return round(float(np.percentile(times_ms, 50)), 6), round(float(np.percentile(times_ms, 95)), 6)


def train_and_evaluate_mansy(
    *,
    dataset_name: str,
    m_history: int,
    d_model: int,
    lr: float,
    train_ds: Any,
    val_ds: Any,
    val_hist_xyz: np.ndarray,
    val_gt_xyz: np.ndarray,
    checkpoint_path: Path,
    max_epochs: int = MANSY_MAX_EPOCHS,
    patience: int = MANSY_PATIENCE,
    batch_size: int = MANSY_BATCH_SIZE,
    weight_decay: float = MANSY_WEIGHT_DECAY,
    eta_min: float = MANSY_ETA_MIN,
    grad_clip: float = MANSY_GRAD_CLIP,
    repeat_prob: float = MANSY_REPEAT_PROB,
    seed: int = MANSY_SEED,
    device: str = "auto",
    use_amp: bool | None = None,
    latency_probe: bool = True,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    num_workers: int = 0,
    resume_state_path: Path | None = None,
    resume: bool = False,
    save_every_epochs: int = 1,
) -> dict[str, Any]:
    """Train `MansyMTIONet` with AdamW + CosineAnnealingLR and val-only early stopping.

    When `resume_state_path` is provided, atomically saves epoch-level training state
    every `save_every_epochs` epochs (plus on early stop / final epoch). When `resume=True`
    and `resume_state_path` exists, restores model, optimizer, scheduler, GradScaler,
    early-stopping/best-checkpoint state, and RNG states, continuing from `epoch + 1`.
    """
    import torch
    from torch.utils.data import DataLoader

    _seed_everything(seed)
    dev, gpu_name = _resolve_device(device)

    model = build_mansy_model(
        m_history=m_history,
        horizon=horizon,
        d_model=d_model,
        nhead=MANSY_NHEAD,
        num_encoder_layers=MANSY_NUM_ENCODER_LAYERS,
        num_decoder_layers=MANSY_NUM_DECODER_LAYERS,
        dim_feedforward=d_model,
        dropout=MANSY_DROPOUT,
        pe_dropout=MANSY_PE_DROPOUT,
        num_head=MANSY_NUM_HEAD,
        repeat_prob=repeat_prob,
        seed=seed,
    ).to(dev)
    n_params = count_parameters(model)

    epochs_max = int(max_epochs)
    if epochs_max < 1:
        raise ValueError(f"max_epochs must be >= 1, got {epochs_max}")
    nw = int(num_workers)
    if nw < 0:
        raise ValueError(f"num_workers must be >= 0, got {nw}")
    eff_grad_clip = float(grad_clip)
    if eff_grad_clip <= 0.0:
        raise ValueError(f"grad_clip must be > 0, got {eff_grad_clip}")
    save_every = int(save_every_epochs)
    if save_every < 1:
        raise ValueError(f"save_every_epochs must be >= 1, got {save_every}")

    amp_active = bool(dev.type == "cuda") if use_amp is None else bool(use_amp and dev.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_active and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_active and amp_dtype == torch.float16))

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs_max, eta_min=float(eta_min)
    )

    bs_int = int(batch_size)
    # DistillLayer uses BatchNorm1d; avoid a trailing 1-sample batch during training.
    drop_last_train = bool(len(train_ds) > bs_int and (len(train_ds) % bs_int == 1))
    use_persistent = bool(nw > 0 and dev.type == "cuda")

    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=bs_int,
        shuffle=True,
        drop_last=drop_last_train,
        num_workers=nw,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=use_persistent,
        generator=dl_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=bs_int,
        shuffle=False,
        drop_last=False,
        num_workers=nw,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=use_persistent,
    )

    val_p_t = normalize_xyz(val_hist_xyz[:, -1, :])
    val_gt_u = normalize_xyz(np.asarray(val_gt_xyz, dtype=np.float64))

    resume_meta: dict[str, Any] = {
        "model_name": MANSY_METHOD_KEY,
        "dataset": str(dataset_name),
        "m_history": int(m_history),
        "horizon": int(horizon),
        "d_model": int(d_model),
        "nhead": int(model.nhead),
        "num_encoder_layers": int(model.num_encoder_layers),
        "num_decoder_layers": int(model.num_decoder_layers),
        "dim_feedforward": int(model.dim_feedforward),
        "dropout": float(model.dropout),
        "pe_dropout": float(model.pe_dropout),
        "num_head": int(model.num_head),
        "repeat_prob": float(repeat_prob),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "eta_min": float(eta_min),
        "grad_clip": float(eff_grad_clip),
        "batch_size": bs_int,
        "max_epochs": epochs_max,
        "patience": int(patience),
        "seed": int(seed),
    }

    best_val_mean_all = float("inf")
    best_val_5s = float("inf")
    best_val_1s = float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    no_improve = 0
    history: list[dict[str, float | int]] = []
    start_epoch = 1
    train_sec_accum = 0.0

    if resume_state_path is not None:
        if resume and resume_state_path.is_file():
            state = load_mansy_resume_state(resume_state_path)
            _validate_mansy_resume_meta(state.get("meta", {}), resume_meta, path=resume_state_path)
            completed_epoch = int(state["epoch"])
            if completed_epoch < 1 or completed_epoch > epochs_max:
                raise RuntimeError(
                    f"Invalid resume epoch {completed_epoch} in {resume_state_path} (expected 1..{epochs_max})"
                )
            saved_history = [dict(row) for row in state["history"]]
            if len(saved_history) != completed_epoch:
                raise RuntimeError(
                    f"Resume history length {len(saved_history)} != epoch {completed_epoch} in {resume_state_path}"
                )
            if state.get("best_state_dict") is None:
                raise RuntimeError(f"Resume state missing best_state_dict in {resume_state_path}")

            model.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scheduler.load_state_dict(state["scheduler_state_dict"])
            if scaler.is_enabled() and state.get("scaler_state_dict"):
                scaler.load_state_dict(state["scaler_state_dict"])

            best_val_mean_all = float(state["best_val_mean_all"])
            best_val_5s = float(state["best_val_5s"])
            best_val_1s = float(state["best_val_1s"])
            best_val_loss = float(state["best_val_loss"])
            best_epoch = int(state["best_epoch"])
            best_state = {k: v.detach().cpu().clone() for k, v in state["best_state_dict"].items()}
            no_improve = int(state["no_improve"])
            history = saved_history
            train_sec_accum = float(state.get("train_sec_accum", 0.0))
            start_epoch = completed_epoch + 1

            _restore_python_rng_state(state["rng_python"])
            _restore_numpy_rng_state(state["rng_numpy"])
            torch.set_rng_state(state["rng_torch_cpu"].to(device="cpu", dtype=torch.uint8))
            saved_cuda_rng = state.get("rng_torch_cuda")
            if dev.type == "cuda" and torch.cuda.is_available() and saved_cuda_rng:
                if len(saved_cuda_rng) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all(
                        [s.to(device="cpu", dtype=torch.uint8) for s in saved_cuda_rng]
                    )
                else:
                    dev_idx = 0 if dev.index is None else int(dev.index)
                    if dev_idx < len(saved_cuda_rng):
                        torch.cuda.set_rng_state(
                            saved_cuda_rng[dev_idx].to(device="cpu", dtype=torch.uint8),
                            device=dev,
                        )
            dl_gen.set_state(state["rng_dl_gen"].to(device="cpu", dtype=torch.uint8))
            model._rng.set_state(state["rng_model"].to(device="cpu", dtype=torch.uint8))

            log.info(
                "Resuming %s/%s (m=%d d=%d lr=%g) from %s after epoch %d/%d "
                "(best_ep=%d, best_val_mean_all=%.4f, no_improve=%d/%d)",
                dataset_name,
                MANSY_METHOD_KEY,
                m_history,
                d_model,
                lr,
                resume_state_path,
                completed_epoch,
                epochs_max,
                best_epoch,
                best_val_mean_all,
                no_improve,
                int(patience),
            )
        elif not resume and resume_state_path.is_file():
            resume_state_path.unlink()

    t_train0 = time.perf_counter()
    if no_improve < int(patience):
        for epoch in range(start_epoch, epochs_max + 1):
            model.train()
            train_loss_sum = 0.0
            n_train_items = 0

            for hist_uv, cur_uv, fut_uv in train_loader:
                hist_uv = hist_uv.to(dev, non_blocking=True)
                cur_uv = cur_uv.to(dev, non_blocking=True)
                fut_uv = fut_uv.to(dev, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_active):
                    pred_multi, gt_multi = model.forward_train(hist_uv, cur_uv, fut_uv)
                    loss = mansy_uv_loss(pred_multi, gt_multi, num_head=model.num_head, in_channel=2)

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite training loss at epoch {epoch} for {dataset_name}/{MANSY_METHOD_KEY}"
                    )

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), eff_grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), eff_grad_clip)
                    optimizer.step()

                bs = int(hist_uv.shape[0])
                train_loss_sum += float(loss.item()) * bs
                n_train_items += bs

            train_loss = train_loss_sum / float(max(1, n_train_items))
            val_pred_u, val_loss, _ = _predict_mansy_arrays(
                model, val_loader, dev, val_p_t, use_amp=amp_active
            )
            val_errs = orthodromic_distance_rad(val_pred_u, val_gt_u)
            val_mean_all = float(np.mean(val_errs))
            val_5s = float(np.mean(val_errs[:, 24]))
            val_1s = float(np.mean(val_errs[:, 4]))
            cur_lr = float(optimizer.param_groups[0]["lr"])

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": float(train_loss),
                    "val_loss": float(val_loss),
                    "val_ortho_mean_all": val_mean_all,
                    "val_ortho_5s": val_5s,
                    "val_ortho_1s": val_1s,
                    "lr": cur_lr,
                }
            )

            if val_mean_all < best_val_mean_all - 1e-12:
                best_val_mean_all = val_mean_all
                best_val_5s = val_5s
                best_val_1s = val_1s
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            scheduler.step()

            should_stop = no_improve >= int(patience)
            if resume_state_path is not None and (
                epoch % save_every == 0 or epoch == epochs_max or should_stop
            ):
                _sync_if_cuda(dev)
                save_mansy_resume_state(
                    resume_state_path,
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    dl_gen=dl_gen,
                    best_epoch=best_epoch,
                    best_val_mean_all=best_val_mean_all,
                    best_val_5s=best_val_5s,
                    best_val_1s=best_val_1s,
                    best_val_loss=best_val_loss,
                    best_state=best_state,
                    no_improve=no_improve,
                    history=history,
                    train_sec_accum=train_sec_accum + float(time.perf_counter() - t_train0),
                    meta=resume_meta,
                )

            if epoch == start_epoch or epoch == best_epoch or epoch % 10 == 0:
                log.info(
                    "[%s/%s m=%d d=%d lr=%g ep %d/%d] train_loss=%.5f val_loss=%.5f val_mean_all=%.4f val_5s=%.4f best_ep=%d",
                    dataset_name,
                    MANSY_METHOD_KEY,
                    m_history,
                    d_model,
                    lr,
                    epoch,
                    epochs_max,
                    train_loss,
                    val_loss,
                    val_mean_all,
                    val_5s,
                    best_epoch,
                )

            if should_stop:
                log.info(
                    "Early stopping %s/%s at epoch %d (patience=%d, best_epoch=%d, best_val_mean_all=%.4f)",
                    dataset_name,
                    MANSY_METHOD_KEY,
                    epoch,
                    patience,
                    best_epoch,
                    best_val_mean_all,
                )
                break

    _sync_if_cuda(dev)
    train_sec = train_sec_accum + float(time.perf_counter() - t_train0)

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(dev)
    model.eval()

    ckpt_sha = save_mansy_checkpoint(
        checkpoint_path,
        model=model,
        dataset=dataset_name,
        m_history=m_history,
        horizon=horizon,
        best_epoch=best_epoch,
        best_val_ortho_mean_all=best_val_mean_all,
        best_val_ortho_5s=best_val_5s,
        seed=seed,
        extra_config={
            "optimizer_name": "adamw",
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "eta_min": float(eta_min),
            "grad_clip": eff_grad_clip,
            "num_workers": nw,
            "batch_size": bs_int,
            "max_epochs": epochs_max,
            "patience": int(patience),
            "amp": amp_active,
        },
    )

    t_eval0 = time.perf_counter()
    val_pred_best, val_loss_best, n_fb = _predict_mansy_arrays(
        model, val_loader, dev, val_p_t, use_amp=False
    )
    _sync_if_cuda(dev)
    infer_sec = float(time.perf_counter() - t_eval0)

    p50_ms: float | None = None
    p95_ms: float | None = None
    if latency_probe:
        p50_ms, p95_ms = probe_mansy_latency_bs1(
            model=model,
            dataset_obj=val_ds,
            device=dev,
        )

    return {
        "model_name": MANSY_METHOD_KEY,
        "dataset": dataset_name,
        "sal_source": "none",
        "m_history": int(m_history),
        "d_model": int(d_model),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "n_params": n_params,
        "train_sec": round(train_sec, 4),
        "infer_sec": round(infer_sec, 6),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "val_loss_eval": float(val_loss_best),
        "val_ortho_rad_mean_all": best_val_mean_all,
        "val_ortho_rad_5s": best_val_5s,
        "val_ortho_rad_1s": best_val_1s,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": ckpt_sha,
        "n_norm_fallbacks": int(n_fb),
        "online_bs1_ms_p50": p50_ms,
        "online_bs1_ms_p95": p95_ms,
        "gpu_name": gpu_name,
        "device": str(dev),
        "amp": amp_active,
        "history": history,
        "val_pred_xyz_64": val_pred_best,
    }


def evaluate_mansy_checkpoint(
    *,
    checkpoint_path: Path,
    expected_sha256: str | None,
    eval_ds: Any,
    eval_hist_xyz: np.ndarray,
    batch_size: int = MANSY_BATCH_SIZE,
    device: str = "auto",
    latency_probe: bool = True,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Evaluate a frozen MANSY checkpoint once in float32 on a target dataset split."""
    from torch.utils.data import DataLoader

    nw = int(num_workers)
    if nw < 0:
        raise ValueError(f"num_workers must be >= 0, got {nw}")

    model, meta, dev, gpu_name = load_mansy_checkpoint(
        checkpoint_path, expected_sha256=expected_sha256, device=device
    )
    loader = DataLoader(
        eval_ds,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=nw,
        pin_memory=(dev.type == "cuda"),
    )
    p_t = normalize_xyz(eval_hist_xyz[:, -1, :])

    _sync_if_cuda(dev)
    t0 = time.perf_counter()
    pred_xyz_64, eval_loss, n_fb = _predict_mansy_arrays(
        model, loader, dev, p_t, use_amp=False
    )
    _sync_if_cuda(dev)
    infer_sec = float(time.perf_counter() - t0)

    p50_ms: float | None = None
    p95_ms: float | None = None
    if latency_probe:
        p50_ms, p95_ms = probe_mansy_latency_bs1(
            model=model,
            dataset_obj=eval_ds,
            device=dev,
        )

    return {
        "pred_xyz_64": pred_xyz_64,
        "eval_loss": float(eval_loss),
        "n_norm_fallbacks": int(n_fb),
        "infer_sec": round(infer_sec, 6),
        "online_bs1_ms_p50": p50_ms,
        "online_bs1_ms_p95": p95_ms,
        "gpu_name": gpu_name,
        "n_params": int(meta["n_params"]),
        "best_epoch": int(meta["best_epoch"]),
        "m_history": int(meta["m_history"]),
        "d_model": int(meta["d_model"]),
        "checkpoint_sha256": str(meta["actual_sha256"]),
    }
