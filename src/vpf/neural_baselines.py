"""PyTorch neural baselines for Step 2: trained position-only models and TRACK port.

`torch` is strictly lazy-imported so importing `vpf.neural_baselines` on CPU-only
environments without touching neural classes loads zero ML frameworks.

Implements:
- `PosOnlyLSTM`: compact seq2seq spherical residual LSTM (`M in {5, 15}` on val).
- `PosOnlyTransformer`: compact direct multi-horizon spherical Transformer (`M in {5, 15}` on val).
- `TrackNet`: faithful PyTorch port of the prior dual-stream LSTM baseline (`M = 5`,
  2048-pt equal-area Fibonacci spherical saliency maps).
- Leak-free `TrackDataset` enforcing leave-one-user-out `U_train \\ {u}` for `gt_sal`
  on both `train` and `val`, and strictly `U_train` on `test`.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from vpf.coords import unit_renorm
from vpf.data import SplitEntry, dataset_dir, load_trace
from vpf.metrics import fibonacci_sphere, orthodromic_distance_rad
from vpf.protocol import DEFAULT_PROTOCOL, ProtocolConfig, normalize_xyz
from vpf.saliency import (
    GT_SAL_SIGMA_RAD,
    compute_gaussian_saliency_kernel,
    get_u_train_users,
    load_saliency_map,
    saliency_dir,
    validate_sal_source,
)

log = logging.getLogger("vpf.neural_baselines")

NEURAL_MODELS: tuple[str, ...] = ("pos_lstm", "pos_transformer", "track_pytorch")
POS_ONLY_MODELS: tuple[str, ...] = ("pos_lstm", "pos_transformer")
POS_ONLY_M_GRID: tuple[int, ...] = (5, 15)
TRACK_M_HISTORY: int = 5

POS_ONLY_LR: float = 1e-3
POS_ONLY_WEIGHT_DECAY: float = 1e-4
POS_ONLY_MAX_EPOCHS: int = 80
POS_ONLY_ETA_MIN: float = 1e-5

TRACK_LR: float = 5e-4
TRACK_WEIGHT_DECAY: float = 1e-5
TRACK_MAX_EPOCHS: int = 100
TRACK_LR_FACTOR: float = 0.5
TRACK_LR_PATIENCE: int = 5
TRACK_LR_MIN: float = 1e-5

NEURAL_BATCH_SIZE: int = 128
NEURAL_PATIENCE: int = 15
NEURAL_GRAD_CLIP: float = 1.0
NEURAL_SEED: int = DEFAULT_PROTOCOL.RANDOM_SEED

_LAZY_CLASS_NAMES = (
    "PosOnlyLSTM",
    "PosOnlyTransformer",
    "TrackNet",
    "PosOnlyDataset",
    "TrackDataset",
)
_TORCH_CLASSES: dict[str, Any] | None = None


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device: str = "auto") -> tuple[Any, str | None]:
    import torch

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    gpu_name: str | None = None
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(dev.index or 0)
        except Exception:  # noqa: BLE001
            gpu_name = "cuda"
    return dev, gpu_name


def _sync_if_cuda(device: Any) -> None:
    import torch

    if getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak_normalize_sal_frames(sal_raw: np.ndarray) -> np.ndarray:
    """Frame-wise `[0, 1]` peak normalization for `(T, N_q)` saliency maps."""
    arr = np.maximum(np.asarray(sal_raw, dtype=np.float64), 0.0)
    peak = np.max(arr, axis=-1, keepdims=True)
    out = np.where(peak > 1e-12, arr / np.maximum(peak, 1e-12), 0.0)
    return np.clip(out, 0.0, 1.0)


def build_split_trace_saliency_sequences(
    *,
    dataset: str,
    split: str,
    entries: Sequence[SplitEntry],
    sal_source: str,
    data_dir: Path | None,
    cfg: ProtocolConfig = DEFAULT_PROTOCOL,
    q_arr: np.ndarray | None = None,
    max_float32_bytes: int = 800_000_000,
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[int, int]], np.ndarray]:
    """Load traces and leak-free peak-normalized saliency sequences for `entries`.

    Enforces leave-one-user-out `U_train \\ {u}` for `gt_sal` whenever `u in U_train`
    (covering both `train` and `val`), and `U_train` only on `test`.
    """
    validate_sal_source(sal_source)
    q_u = fibonacci_sphere(cfg.FOV_QUADRATURE_POINTS) if q_arr is None else normalize_xyz(q_arr)

    u_train_set: set[str] = set()
    if sal_source == "gt_sal":
        u_train_set = set(get_u_train_users(dataset, root=data_dir))
        if split in ("test", "test_4vid", "test_nossdav_csv"):
            leak = sorted({str(e.user_id) for e in entries} & u_train_set)
            if leak:
                raise AssertionError(f"GT_Sal leakage guard: split {dataset}/{split} includes U_train users {leak}")

    sal_root = saliency_dir(dataset, signal=sal_source, root=data_dir)
    if not sal_root.is_dir():
        legacy = dataset_dir(dataset, root=data_dir) / sal_source
        if legacy.is_dir():
            sal_root = legacy

    total_steps = sum(int(e.n_steps) for e in entries)
    est_bytes = total_steps * int(q_u.shape[0]) * 4
    sal_dtype = np.float32 if est_bytes <= max_float32_bytes else np.float16

    sum_cache: dict[str, tuple[np.ndarray, list[str], float]] = {}
    shared_sal_cache: dict[str, np.ndarray] = {}
    xyz_traces: list[np.ndarray] = []
    sal_maps: list[np.ndarray] = []
    trace_slices: list[tuple[int, int]] = []

    for tr_idx, entry in enumerate(entries):
        vid = str(entry.video_id)
        uid = str(entry.user_id)
        _, xyz = load_trace(dataset, vid, uid, root=data_dir, cfg=cfg, validate=True)
        xyz_f32 = normalize_xyz(xyz).astype(np.float32)
        xyz_traces.append(xyz_f32)

        if sal_source == "cb_sal":
            if vid not in shared_sal_cache:
                raw = load_saliency_map(dataset, vid, user_id=None, signal="cb_sal", root=data_dir, cfg=cfg, q=q_u)
                shared_sal_cache[vid] = _peak_normalize_sal_frames(raw).astype(sal_dtype)
            sal_maps.append(shared_sal_cache[vid])
        else:
            explicit_path = sal_root / f"{vid}__{uid}.npz"
            if explicit_path.is_file():
                raw = load_saliency_map(dataset, vid, user_id=uid, signal=sal_source, root=data_dir, cfg=cfg, q=q_u)
                sal_maps.append(_peak_normalize_sal_frames(raw).astype(sal_dtype))
            elif uid in u_train_set:
                if vid not in sum_cache:
                    sum_path = sal_root / f"{vid}__u_train_sum.npz"
                    if not sum_path.is_file():
                        raise FileNotFoundError(
                            f"GT_Sal cache missing: {sum_path}. Run scripts/prepare_saliency.py first."
                        )
                    with np.load(sum_path) as d:
                        s_map = np.asarray(d["sum_map"], dtype=np.float64)
                        u_ids = [str(u) for u in d["u_train_ids"].tolist()]
                        sig = float(d["sigma_rad"]) if "sigma_rad" in d else GT_SAL_SIGMA_RAD
                    sum_cache[vid] = (s_map, u_ids, sig)

                s_map, u_ids, sig = sum_cache[vid]
                if uid in set(u_ids):
                    if len(u_ids) <= 1:
                        raise ValueError(f"Need >= 2 U_train users for LOO GT_Sal on {dataset}/{vid}")
                    u_kern = compute_gaussian_saliency_kernel(xyz, q=q_u, sigma_rad=sig)
                    loo_raw = np.maximum((s_map - u_kern) / float(len(u_ids) - 1), 0.0)
                else:
                    loo_raw = np.maximum(s_map / float(len(u_ids)), 0.0)
                sal_maps.append(_peak_normalize_sal_frames(loo_raw).astype(sal_dtype))
            else:
                if vid not in shared_sal_cache:
                    raw = load_saliency_map(dataset, vid, user_id=None, signal="gt_sal", root=data_dir, cfg=cfg, q=q_u)
                    shared_sal_cache[vid] = _peak_normalize_sal_frames(raw).astype(sal_dtype)
                sal_maps.append(shared_sal_cache[vid])

        for oi in range(entry.origin_start, entry.origin_end_exclusive):
            trace_slices.append((tr_idx, oi))

    return xyz_traces, sal_maps, trace_slices, q_u


def _get_torch_classes() -> dict[str, Any]:
    global _TORCH_CLASSES
    if _TORCH_CLASSES is not None:
        return _TORCH_CLASSES

    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset

    class PosOnlyLSTM(nn.Module):
        """Compact seq2seq spherical residual LSTM baseline (zero content)."""

        def __init__(self, hidden_dim: int = 256, embed_dim: int = 128, horizon: int = 25) -> None:
            super().__init__()
            self.hidden_dim = int(hidden_dim)
            self.embed_dim = int(embed_dim)
            self.horizon = int(horizon)
            self.enc_embed = nn.Sequential(nn.Linear(3, self.embed_dim), nn.ReLU())
            self.encoder = nn.LSTM(self.embed_dim, self.hidden_dim, num_layers=1, batch_first=True)
            self.dec_embed = nn.Sequential(nn.Linear(3, self.embed_dim), nn.ReLU())
            self.dec_cell = nn.LSTMCell(self.embed_dim, self.hidden_dim)
            self.head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.embed_dim),
                nn.ReLU(),
                nn.Linear(self.embed_dim, 3),
            )

        def forward(
            self,
            enc_pos: torch.Tensor,
            dec_seed: torch.Tensor | None = None,
            horizon: int | None = None,
        ) -> torch.Tensor:
            if dec_seed is None:
                if enc_pos.shape[1] < 2:
                    raise ValueError(f"Expected sequence len >= 2 when dec_seed is omitted, got {enc_pos.shape}")
                dec_seed = enc_pos[:, -1:, :]
                enc_pos = enc_pos[:, :-1, :]

            h_steps = self.horizon if horizon is None else int(horizon)
            enc_feat = self.enc_embed(enc_pos)
            _, (h_n, c_n) = self.encoder(enc_feat)
            h_d = h_n.squeeze(0)
            c_d = c_n.squeeze(0)

            cur_pos = dec_seed[:, 0, :] if dec_seed.ndim == 3 else dec_seed
            preds: list[torch.Tensor] = []
            for _ in range(h_steps):
                dec_in = self.dec_embed(cur_pos)
                h_d, c_d = self.dec_cell(dec_in, (h_d, c_d))
                delta = self.head(h_d)
                nxt = cur_pos + delta
                cur_pos = nxt / torch.clamp(torch.linalg.norm(nxt, dim=-1, keepdim=True), min=1e-8)
                preds.append(cur_pos)
            return torch.stack(preds, dim=1)

    class PosOnlyTransformer(nn.Module):
        """Compact direct multi-horizon spherical Transformer baseline (zero content)."""

        def __init__(
            self,
            m_history: int = 15,
            d_model: int = 128,
            nhead: int = 4,
            dim_feedforward: int = 256,
            num_layers: int = 2,
            dropout: float = 0.1,
            horizon: int = 25,
        ) -> None:
            super().__init__()
            self.m_history = int(m_history)
            self.d_model = int(d_model)
            self.horizon = int(horizon)
            self.in_proj = nn.Linear(6, self.d_model)
            self.pos_emb = nn.Parameter(torch.zeros(1, self.m_history + 1, self.d_model))
            nn.init.normal_(self.pos_emb, std=0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=int(nhead),
                dim_feedforward=int(dim_feedforward),
                dropout=float(dropout),
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                enc_layer,
                num_layers=int(num_layers),
                enable_nested_tensor=False,
            )
            self.head = nn.Sequential(
                nn.Linear(self.d_model * 2, 256),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(256, self.horizon * 3),
            )

        def forward(self, hist_xyz: torch.Tensor) -> torch.Tensor:
            if hist_xyz.ndim != 3 or hist_xyz.shape[-1] != 3:
                raise ValueError(f"Expected (B, L, 3) hist_xyz, got {hist_xyz.shape}")
            bsz, seq_len, _ = hist_xyz.shape
            if seq_len > self.pos_emb.shape[1]:
                raise ValueError(f"Sequence len {seq_len} exceeds pos_emb len {self.pos_emb.shape[1]}")
            vel = torch.zeros_like(hist_xyz)
            if seq_len > 1:
                vel[:, 1:, :] = hist_xyz[:, 1:, :] - hist_xyz[:, :-1, :]
            x = torch.cat([hist_xyz, vel], dim=-1)
            h = self.in_proj(x) + self.pos_emb[:, :seq_len, :]
            h = self.encoder(h)
            summary = torch.cat([h[:, -1, :], h.mean(dim=1)], dim=-1)
            delta = self.head(summary).view(bsz, self.horizon, 3)
            p_t = hist_xyz[:, -1:, :]
            raw = p_t + delta
            return raw / torch.clamp(torch.linalg.norm(raw, dim=-1, keepdim=True), min=1e-8)

    class TrackNet(nn.Module):
        """Faithful PyTorch port of the prior dual-stream LSTM baseline (TRACK) on 2048-pt sphere maps."""

        def __init__(self, n_sal_points: int = 2048, hidden_dim: int = 256, horizon: int = 25) -> None:
            super().__init__()
            self.n_sal_points = int(n_sal_points)
            self.hidden_dim = int(hidden_dim)
            self.horizon = int(horizon)

            self.sense_pos_enc = nn.LSTM(input_size=3, hidden_size=self.hidden_dim, num_layers=1, batch_first=True)
            self.sense_sal_enc = nn.LSTM(
                input_size=self.n_sal_points, hidden_size=self.hidden_dim, num_layers=1, batch_first=True
            )
            self.fuse_1_enc = nn.LSTM(
                input_size=self.hidden_dim * 2, hidden_size=self.hidden_dim, num_layers=1, batch_first=True
            )

            self.sense_pos_dec = nn.LSTMCell(input_size=3, hidden_size=self.hidden_dim)
            self.sense_sal_dec = nn.LSTMCell(input_size=self.n_sal_points, hidden_size=self.hidden_dim)
            self.fuse_1_dec = nn.LSTMCell(input_size=self.hidden_dim * 2, hidden_size=self.hidden_dim)

            self.fuse_2 = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.fc_out = nn.Linear(self.hidden_dim, 3)

        def forward(
            self,
            enc_pos: torch.Tensor,
            enc_sal: torch.Tensor,
            dec_pos_0: torch.Tensor,
            dec_sal: torch.Tensor,
        ) -> torch.Tensor:
            out_pos, (h_pos, c_pos) = self.sense_pos_enc(enc_pos)
            out_sal, (h_sal, c_sal) = self.sense_sal_enc(enc_sal)
            _, (h_fuse, c_fuse) = self.fuse_1_enc(torch.cat([out_sal, out_pos], dim=-1))

            st_pos = (h_pos.squeeze(0), c_pos.squeeze(0))
            st_sal = (h_sal.squeeze(0), c_sal.squeeze(0))
            st_fuse = (h_fuse.squeeze(0), c_fuse.squeeze(0))

            cur_pos = dec_pos_0[:, 0, :] if dec_pos_0.ndim == 3 else dec_pos_0
            h_steps = dec_sal.shape[1]
            preds: list[torch.Tensor] = []
            for h_idx in range(h_steps):
                hp, cp = self.sense_pos_dec(cur_pos, st_pos)
                st_pos = (hp, cp)
                hs, cs = self.sense_sal_dec(dec_sal[:, h_idx, :], st_sal)
                st_sal = (hs, cs)
                hf, cf = self.fuse_1_dec(torch.cat([hs, hp], dim=-1), st_fuse)
                st_fuse = (hf, cf)
                delta = self.fc_out(self.fuse_2(hf))
                cur_pos = cur_pos + delta
                preds.append(cur_pos)
            return torch.stack(preds, dim=1)

    class PosOnlyDataset(Dataset):
        """In-memory `(hist_xyz, gt_xyz)` dataset for pure position models."""

        def __init__(self, hist_xyz: np.ndarray, gt_xyz: np.ndarray) -> None:
            self.hist = torch.from_numpy(np.asarray(hist_xyz, dtype=np.float32))
            self.gt = torch.from_numpy(np.asarray(gt_xyz, dtype=np.float32))

        def __len__(self) -> int:
            return int(self.hist.shape[0])

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            return self.hist[idx], self.gt[idx]

    class TrackDataset(Dataset):
        """On-the-fly indexed dataset for `TrackNet` with strict LOO `gt_sal` on train/val."""

        def __init__(
            self,
            *,
            dataset: str,
            split: str,
            entries: Sequence[SplitEntry],
            sal_source: str,
            data_dir: Path | None,
            m_history: int = TRACK_M_HISTORY,
            horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
            cfg: ProtocolConfig = DEFAULT_PROTOCOL,
            q_arr: np.ndarray | None = None,
        ) -> None:
            self.m_history = int(m_history)
            self.horizon = int(horizon)
            xyz_traces, sal_maps, trace_slices, _ = build_split_trace_saliency_sequences(
                dataset=dataset,
                split=split,
                entries=entries,
                sal_source=sal_source,
                data_dir=data_dir,
                cfg=cfg,
                q_arr=q_arr,
            )
            self.xyz_traces = xyz_traces
            self.sal_maps = sal_maps
            self.trace_slices = trace_slices

        def __len__(self) -> int:
            return len(self.trace_slices)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
            tr_idx, oi = self.trace_slices[idx]
            xyz = self.xyz_traces[tr_idx]
            sal = self.sal_maps[tr_idx]

            enc_pos = torch.from_numpy(xyz[oi - self.m_history : oi].copy())
            dec_pos_0 = torch.from_numpy(xyz[oi : oi + 1].copy())
            enc_sal = torch.from_numpy(np.asarray(sal[oi - self.m_history + 1 : oi + 1], dtype=np.float32))
            dec_sal = torch.from_numpy(np.asarray(sal[oi + 1 : oi + 1 + self.horizon], dtype=np.float32))
            gt_xyz = torch.from_numpy(xyz[oi + 1 : oi + 1 + self.horizon].copy())
            return enc_pos, enc_sal, dec_pos_0, dec_sal, gt_xyz

    for cls_obj in (PosOnlyLSTM, PosOnlyTransformer, TrackNet, PosOnlyDataset, TrackDataset):
        cls_obj.__module__ = __name__

    _TORCH_CLASSES = {
        "PosOnlyLSTM": PosOnlyLSTM,
        "PosOnlyTransformer": PosOnlyTransformer,
        "TrackNet": TrackNet,
        "PosOnlyDataset": PosOnlyDataset,
        "TrackDataset": TrackDataset,
    }
    return _TORCH_CLASSES


def __getattr__(name: str) -> Any:
    if name in _LAZY_CLASS_NAMES:
        return _get_torch_classes()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_neural_model(
    model_name: str,
    *,
    m_history: int,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    n_sal_points: int = DEFAULT_PROTOCOL.FOV_QUADRATURE_POINTS,
) -> Any:
    """Instantiate `PosOnlyLSTM`, `PosOnlyTransformer`, or `TrackNet`."""
    classes = _get_torch_classes()
    if model_name == "pos_lstm":
        return classes["PosOnlyLSTM"](hidden_dim=256, embed_dim=128, horizon=horizon)
    if model_name == "pos_transformer":
        return classes["PosOnlyTransformer"](m_history=m_history, horizon=horizon)
    if model_name == "track_pytorch":
        return classes["TrackNet"](n_sal_points=n_sal_points, hidden_dim=256, horizon=horizon)
    raise ValueError(f"Unknown neural model {model_name!r}; expected one of {NEURAL_MODELS}")


def count_parameters(model: Any) -> int:
    """Return total trainable+buffer parameter count of a PyTorch model."""
    return int(sum(p.numel() for p in model.parameters()))


def _forward_batch(model: Any, model_name: str, batch: tuple[Any, ...], device: Any) -> tuple[Any, Any]:
    if model_name in POS_ONLY_MODELS:
        hist_b, gt_b = batch
        hist_b = hist_b.to(device, non_blocking=True)
        gt_b = gt_b.to(device, non_blocking=True)
        if model_name == "pos_lstm":
            pred = model(hist_b[:, :-1, :], hist_b[:, -1:, :])
        else:
            pred = model(hist_b)
        return pred, gt_b

    enc_pos, enc_sal, dec_pos_0, dec_sal, gt_b = batch
    enc_pos = enc_pos.to(device, non_blocking=True)
    enc_sal = enc_sal.to(device, non_blocking=True)
    dec_pos_0 = dec_pos_0.to(device, non_blocking=True)
    dec_sal = dec_sal.to(device, non_blocking=True)
    gt_b = gt_b.to(device, non_blocking=True)
    pred = model(enc_pos, enc_sal, dec_pos_0, dec_sal)
    return pred, gt_b


def _compute_loss(pred: Any, gt: Any, model_name: str) -> Any:
    import torch
    import torch.nn.functional as F

    pred_f = pred.float()
    gt_f = gt.float()
    if model_name == "track_pytorch":
        return F.mse_loss(pred_f, gt_f)
    return torch.mean(1.0 - torch.sum(pred_f * gt_f, dim=-1))


@np.errstate(all="ignore")
def _predict_dataset_arrays(
    model: Any,
    model_name: str,
    loader: Any,
    device: Any,
    fallback_p_t: np.ndarray,
    use_amp: bool = False,
) -> tuple[np.ndarray, float, int]:
    """Run deterministic inference over `loader`, returning `(pred_xyz_64, avg_loss, n_fallbacks)`."""
    import torch

    model.eval()
    preds_raw: list[np.ndarray] = []
    loss_sum = 0.0
    n_items = 0

    amp_enabled = bool(use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.inference_mode():
        for batch in loader:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                pred_b, gt_b = _forward_batch(model, model_name, batch, device)
                loss_b = _compute_loss(pred_b, gt_b, model_name)
            bs = int(gt_b.shape[0])
            loss_sum += float(loss_b.item()) * bs
            n_items += bs
            preds_raw.append(pred_b.float().cpu().numpy())

    raw_np = np.concatenate(preds_raw, axis=0).astype(np.float64)
    fb_bcast = np.broadcast_to(normalize_xyz(fallback_p_t)[:, None, :], raw_np.shape)
    pred_unit, n_fb = unit_renorm(raw_np, fallback_xyz=fb_bcast, eps=1e-8)
    avg_loss = loss_sum / float(max(1, n_items))
    return pred_unit, float(avg_loss), int(n_fb)


def save_neural_checkpoint(
    path: Path,
    *,
    model: Any,
    model_name: str,
    dataset: str,
    sal_source: str,
    m_history: int,
    horizon: int,
    best_epoch: int,
    best_val_ortho_mean_all: float,
    best_val_ortho_5s: float,
    seed: int,
    extra_config: Mapping[str, Any] | None = None,
) -> str:
    """Atomically save checkpoint with pure primitive metadata and return SHA-256."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pt")
    payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_name": str(model_name),
        "dataset": str(dataset),
        "sal_source": str(sal_source),
        "m_history": int(m_history),
        "horizon": int(horizon),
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


def load_neural_checkpoint(
    path: Path,
    *,
    expected_sha256: str | None = None,
    device: str = "auto",
) -> tuple[Any, dict[str, Any], Any, str | None]:
    """Verify SHA-256 (if provided), load checkpoint, and return `(model, meta, torch_device, gpu_name)`."""
    import torch

    if not path.is_file():
        raise FileNotFoundError(f"Missing neural checkpoint: {path}")
    actual_sha = compute_file_sha256(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual_sha}")

    dev, gpu_name = _resolve_device(device)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model_name = str(ckpt["model_name"])
    m_hist = int(ckpt["m_history"])
    horizon = int(ckpt["horizon"])
    model = build_neural_model(model_name, m_history=m_hist, horizon=horizon)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev)
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    meta["actual_sha256"] = actual_sha
    return model, meta, dev, gpu_name


def probe_neural_latency_bs1(
    *,
    model: Any,
    model_name: str,
    dataset_obj: Any,
    device: Any,
    n_warmup: int = 10,
    n_probe: int = 200,
) -> tuple[float, float]:
    """Measure single-origin (`bs=1`) streaming latency `(p50_ms, p95_ms)` with CUDA sync."""
    import torch

    n_avail = len(dataset_obj)
    if n_avail == 0:
        raise ValueError("Cannot probe neural latency on zero origins")
    model.eval()
    warmup_idx = np.arange(min(n_warmup, n_avail), dtype=np.int64)
    probe_idx = np.linspace(0, n_avail - 1, num=min(n_probe, n_avail), dtype=np.int64)

    def _run_one(idx: int) -> None:
        item = dataset_obj[int(idx)]
        if model_name in POS_ONLY_MODELS:
            hist_t = item[0].unsqueeze(0).to(device)
            if model_name == "pos_lstm":
                out = model(hist_t[:, :-1, :], hist_t[:, -1:, :])
            else:
                out = model(hist_t)
        else:
            enc_pos, enc_sal, dec_pos_0, dec_sal, _ = item
            out = model(
                enc_pos.unsqueeze(0).to(device),
                enc_sal.unsqueeze(0).to(device),
                dec_pos_0.unsqueeze(0).to(device),
                dec_sal.unsqueeze(0).to(device),
            )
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


def train_and_evaluate_neural_baseline(
    *,
    model_name: str,
    dataset_name: str,
    sal_source: str,
    m_history: int,
    train_ds: Any,
    val_ds: Any,
    val_hist_xyz: np.ndarray,
    val_gt_xyz: np.ndarray,
    checkpoint_path: Path,
    max_epochs: int | None = None,
    patience: int = NEURAL_PATIENCE,
    batch_size: int = NEURAL_BATCH_SIZE,
    seed: int = NEURAL_SEED,
    device: str = "auto",
    use_amp: bool | None = None,
    latency_probe: bool = True,
    horizon: int = DEFAULT_PROTOCOL.HORIZON_STEPS,
    lr: float | None = None,
    weight_decay: float | None = None,
    grad_clip: float | None = None,
    optimizer_name: str | None = None,
    scheduler_patience: int | None = None,
    scheduler_factor: float | None = None,
    scheduler_min_lr: float | None = None,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Train `pos_lstm`, `pos_transformer`, or `track_pytorch` with val-only early stopping."""
    import torch
    from torch.utils.data import DataLoader

    _seed_everything(seed)
    dev, gpu_name = _resolve_device(device)
    classes = _get_torch_classes()
    _ = classes

    model = build_neural_model(model_name, m_history=m_history, horizon=horizon).to(dev)
    n_params = count_parameters(model)

    epochs_max = int(
        max_epochs
        if max_epochs is not None
        else (TRACK_MAX_EPOCHS if model_name == "track_pytorch" else POS_ONLY_MAX_EPOCHS)
    )
    if epochs_max < 1:
        raise ValueError(f"max_epochs must be >= 1, got {epochs_max}")

    nw = int(num_workers)
    if nw < 0:
        raise ValueError(f"num_workers must be >= 0, got {nw}")

    if use_amp is None:
        amp_active = bool(model_name == "track_pytorch" and dev.type == "cuda")
    else:
        amp_active = bool(use_amp and dev.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_active and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_active and amp_dtype == torch.float16))

    is_track = model_name == "track_pytorch"
    eff_lr = float((TRACK_LR if is_track else POS_ONLY_LR) if lr is None else lr)
    eff_wd = float((TRACK_WEIGHT_DECAY if is_track else POS_ONLY_WEIGHT_DECAY) if weight_decay is None else weight_decay)
    eff_grad_clip = float(NEURAL_GRAD_CLIP if grad_clip is None else grad_clip)
    if eff_grad_clip <= 0.0:
        raise ValueError(f"grad_clip must be > 0, got {eff_grad_clip}")

    eff_opt = ("adam" if is_track else "adamw") if optimizer_name is None else str(optimizer_name).strip().lower()
    if eff_opt == "adam":
        optimizer: Any = torch.optim.Adam(model.parameters(), lr=eff_lr, weight_decay=eff_wd)
    elif eff_opt == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=eff_wd)
    else:
        raise ValueError(f"Unknown optimizer_name {optimizer_name!r}; expected 'adam' or 'adamw'")

    if is_track:
        eff_sched_factor = float(TRACK_LR_FACTOR if scheduler_factor is None else scheduler_factor)
        eff_sched_patience = int(TRACK_LR_PATIENCE if scheduler_patience is None else scheduler_patience)
        eff_sched_min_lr = float(TRACK_LR_MIN if scheduler_min_lr is None else scheduler_min_lr)
        scheduler: Any = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=eff_sched_factor, patience=eff_sched_patience, min_lr=eff_sched_min_lr
        )
    else:
        eff_sched_factor = None
        eff_sched_patience = None
        eff_sched_min_lr = float(POS_ONLY_ETA_MIN if scheduler_min_lr is None else scheduler_min_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs_max, eta_min=eff_sched_min_lr
        )

    use_persistent = bool(nw > 0 and dev.type == "cuda")
    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(batch_size),
        shuffle=True,
        drop_last=False,
        num_workers=nw,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=use_persistent,
        generator=dl_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=nw,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=use_persistent,
    )

    val_p_t = normalize_xyz(val_hist_xyz[:, -1, :])
    val_gt_u = normalize_xyz(np.asarray(val_gt_xyz, dtype=np.float64))

    best_val_mean_all = float("inf")
    best_val_5s = float("inf")
    best_val_1s = float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    no_improve = 0
    history: list[dict[str, float | int]] = []

    t_train0 = time.perf_counter()
    for epoch in range(1, epochs_max + 1):
        model.train()
        train_loss_sum = 0.0
        n_train_items = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_active):
                pred_b, gt_b = _forward_batch(model, model_name, batch, dev)
                loss = _compute_loss(pred_b, gt_b, model_name)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch} for {dataset_name}/{model_name}")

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

            bs = int(gt_b.shape[0])
            train_loss_sum += float(loss.item()) * bs
            n_train_items += bs

        train_loss = train_loss_sum / float(max(1, n_train_items))
        val_pred_u, val_loss, _ = _predict_dataset_arrays(
            model, model_name, val_loader, dev, val_p_t, use_amp=amp_active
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

        if model_name == "track_pytorch":
            scheduler.step(val_mean_all)
        else:
            scheduler.step()

        if epoch == 1 or epoch == best_epoch or epoch % 10 == 0:
            log.info(
                "[%s/%s m=%d ep %d/%d] train_loss=%.5f val_loss=%.5f val_mean_all=%.4f val_5s=%.4f best_ep=%d",
                dataset_name,
                model_name,
                m_history,
                epoch,
                epochs_max,
                train_loss,
                val_loss,
                val_mean_all,
                val_5s,
                best_epoch,
            )

        if no_improve >= patience:
            log.info(
                "Early stopping %s/%s at epoch %d (patience=%d, best_epoch=%d, best_val_mean_all=%.4f)",
                dataset_name,
                model_name,
                epoch,
                patience,
                best_epoch,
                best_val_mean_all,
            )
            break

    _sync_if_cuda(dev)
    train_sec = float(time.perf_counter() - t_train0)

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(dev)
    model.eval()

    ckpt_sha = save_neural_checkpoint(
        checkpoint_path,
        model=model,
        model_name=model_name,
        dataset=dataset_name,
        sal_source=sal_source,
        m_history=m_history,
        horizon=horizon,
        best_epoch=best_epoch,
        best_val_ortho_mean_all=best_val_mean_all,
        best_val_ortho_5s=best_val_5s,
        seed=seed,
        extra_config={
            "optimizer_name": eff_opt,
            "lr": eff_lr,
            "weight_decay": eff_wd,
            "grad_clip": eff_grad_clip,
            "scheduler_factor": eff_sched_factor,
            "scheduler_patience": eff_sched_patience,
            "scheduler_min_lr": eff_sched_min_lr,
            "num_workers": nw,
            "batch_size": int(batch_size),
            "max_epochs": epochs_max,
            "patience": int(patience),
            "amp": amp_active,
        },
    )

    t_eval0 = time.perf_counter()
    val_pred_best, val_loss_best, n_fb = _predict_dataset_arrays(
        model, model_name, val_loader, dev, val_p_t, use_amp=False
    )
    _sync_if_cuda(dev)
    infer_sec = float(time.perf_counter() - t_eval0)

    p50_ms: float | None = None
    p95_ms: float | None = None
    if latency_probe:
        p50_ms, p95_ms = probe_neural_latency_bs1(
            model=model,
            model_name=model_name,
            dataset_obj=val_ds,
            device=dev,
        )

    return {
        "model_name": model_name,
        "dataset": dataset_name,
        "sal_source": sal_source,
        "m_history": int(m_history),
        "n_params": n_params,
        "optimizer_name": eff_opt,
        "lr": eff_lr,
        "weight_decay": eff_wd,
        "grad_clip": eff_grad_clip,
        "scheduler_factor": eff_sched_factor,
        "scheduler_patience": eff_sched_patience,
        "scheduler_min_lr": eff_sched_min_lr,
        "num_workers": nw,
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
        "n_norm_fallbacks": n_fb,
        "online_bs1_ms_p50": p50_ms,
        "online_bs1_ms_p95": p95_ms,
        "gpu_name": gpu_name,
        "device": str(dev),
        "amp": amp_active,
        "history": history,
        "val_pred_xyz_64": val_pred_best,
    }


def evaluate_neural_checkpoint(
    *,
    checkpoint_path: Path,
    expected_sha256: str | None,
    eval_ds: Any,
    eval_hist_xyz: np.ndarray,
    batch_size: int = NEURAL_BATCH_SIZE,
    device: str = "auto",
    latency_probe: bool = True,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Evaluate a frozen neural checkpoint once on a target dataset split."""
    from torch.utils.data import DataLoader

    nw = int(num_workers)
    if nw < 0:
        raise ValueError(f"num_workers must be >= 0, got {nw}")

    model, meta, dev, gpu_name = load_neural_checkpoint(
        checkpoint_path, expected_sha256=expected_sha256, device=device
    )
    model_name = str(meta["model_name"])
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
    pred_xyz_64, eval_loss, n_fb = _predict_dataset_arrays(
        model, model_name, loader, dev, p_t, use_amp=False
    )
    _sync_if_cuda(dev)
    infer_sec = float(time.perf_counter() - t0)

    p50_ms: float | None = None
    p95_ms: float | None = None
    if latency_probe:
        p50_ms, p95_ms = probe_neural_latency_bs1(
            model=model,
            model_name=model_name,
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
        "checkpoint_sha256": str(meta["actual_sha256"]),
    }
