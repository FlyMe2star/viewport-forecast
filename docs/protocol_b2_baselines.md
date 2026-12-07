# Extended Baseline Suite Protocol (`exp_b2_baselines`)

This document specifies the extended baseline protocol implemented in [`src/vpf/baselines_ext.py`](../src/vpf/baselines_ext.py), [`src/vpf/neural_baselines.py`](../src/vpf/neural_baselines.py), and [`scripts/exp_b2_baselines.py`](../scripts/exp_b2_baselines.py). All Stage S0 constants (`0.2 s` 5 Hz unit-sphere traces, `25` forecast horizons up to `5.0 s`, `2048`-point equal-area Fibonacci sphere, `110 deg H x 90 deg V` spherical FoV IoU, `4 x 8` tile hit rate, and strictly disjoint `val` / `test` splits) are inherited unchanged.

## 1. Baseline Families

1. **Horizon-Wise Selector (`horizon_select`, CPU):**
   - Variants: `hselect_chronos3_base`, `hselect_chronos2`, `hselect_static`.
   - For each horizon `h = 0..24`, selects hard binary choice `b*_{d,h} = I[e_sal(d, h) < e_mot(d, h)]` (ties break to motion `0`) strictly on `val`, and applies the frozen mask once on `test` / `test_4vid`.
2. **CUB360-Style Cross-User Neighbor Baseline (`cub360_style`, CPU):**
   - Combines damped geodesic own-motion extrapolation (`M_lr = 5`, `rho in {0.0, 0.5, 0.85, 1.0}`) with spherical `K`-nearest-neighbor cross-user trajectories (`hist_knn` and `future_knn`, `K in {3, 5, 10, all}`, `tau_knn in {0.25, 0.50, inf}`) via horizon-decaying geodesic SLERP (`tau_mix in {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0}`).
   - Strictly leak-free same-video reference pool: leave-one-user-out `U_train \ {u}` on `val` and `U_train` only on `test`. Applicable exclusively to existing-viewer `gt_sal` VOD settings (`N/A` in new-video `cb_sal` settings).
3. **Prior Dual-Stream LSTM Baseline (`track_pytorch`, GPU):**
   - Faithful PyTorch port (`TrackNet`) of the three-stream LSTM + residual position topology operating on `2048`-point equal-area Fibonacci spherical saliency maps (`M = 5`), trained from scratch with 3D MSE loss, Adam (`lr = 5e-4`), `ReduceLROnPlateau`, and val-only early stopping (`patience = 15`, `max_epochs = 100`).
   - Enforces leave-one-user-out `U_train \ {u}` `gt_sal` on both `train` and `val`, and `U_train` only on `test`.
4. **Trained Pure-Position Baselines (`pos_lstm`, `pos_transformer`, GPU):**
   - Compact zero-content neural models (`PosOnlyLSTM` seq2seq spherical residual LSTM and `PosOnlyTransformer` direct multi-horizon spherical Transformer) trained with spherical cosine loss, AdamW (`lr = 1e-3`), cosine annealing, and val-only selection over `M in {5, 15}`.

## 2. Val-Freeze & RunDir Contract

- `val_cal` runs strictly on `val` splits and writes `calibration_table.json`, `frozen_baselines.json`, `checkpoints/*.pt` (with SHA-256 verification), `cells/*.npz`, `metrics.jsonl`, and `done.marker`.
- `test_frozen` loads `frozen_baselines.json`, verifies checkpoint SHA-256 digests, and evaluates once on `test` (plus derived `david_mmsys18/test_4vid`) with online `bs = 1` serving latency probes.
- Drive transfers use `rclone` only (`gdrive:vpf/results/exp_b2_baselines/`).
