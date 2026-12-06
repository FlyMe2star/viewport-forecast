# Stage S1 Evaluation Protocol (`vpf`)

This document defines the Stage S1 protocol extending [docs/protocol_s0.md](protocol_s0.md) to:
- **RQ1:** Zero-shot time-series foundation models (pure numerical history, zero text steering), and
- **RQ2:** Known-future video-content covariate utilization and input-level counterfactual diagnostics.

All Stage S0 constants (`SAMPLING_RATE_SEC = 0.2 s`, `HORIZON_STEPS = 25`, `INIT_WINDOW = 30`, `END_WINDOW = 25`, unit sphere $\mathbb{S}^2$, `110° H x 90° V` spherical FoV IoU on `2048`-pt Fibonacci lattice, `4 x 8` tile hit rate, and strictly disjoint `val` / `test` splits) are inherited unchanged.

## 1. RQ1: Zero-Shot Time-Series Foundation Models

### 1.1 Models (Zero-Shot, No Text Steering)
- `chronos2` (`amazon/chronos-2`, Apache-2.0)
- `chronos3_base` (`amazon/chronos-3-base`, Apache-2.0; optional matched-scale secondary `amazon/chronos-3-small`)
- `timesfm25` (`google/timesfm-2.5-200m-pytorch`, Apache-2.0; optional per-channel check gated by environment compatibility)

Every forecast requests `QUANTILE_LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)`, using `q = 0.5` as the point forecast. Chronos-3 runs strictly in numeric mode (`text=None`, `cross_learning=False`, `clip_nonnegative=False`).

### 1.2 Coordinate Serializations (`src/vpf/coords.py`)
1. **`xyz_renorm` (3 channels):** History `(x, y, z)` on $\mathbb{S}^2$. Median predictions $\hat{\mathbf{y}}_{t+h}$ with $\|\hat{\mathbf{y}}_{t+h}\|_2 < 10^{-8}$ (or non-finite) fall back to $\mathbf{p}_t$ and increment `n_norm_fallbacks`; otherwise $\hat{\mathbf{p}}_{t+h} = \hat{\mathbf{y}}_{t+h} / \|\hat{\mathbf{y}}_{t+h}\|_2$. Angular spread:
   $$s_{t+h} = 2\arcsin\!\left(\operatorname{clip}\!\left(\frac{\|\hat{\mathbf{y}}^{(0.9)}_{t+h} - \hat{\mathbf{y}}^{(0.1)}_{t+h}\|_2}{2\max(\|\hat{\mathbf{y}}^{(0.5)}_{t+h}\|_2, 10^{-6})}, 0, 1\right)\right).$$
2. **`yaw_pitch_unwrap` (2 channels):** Unwrapped longitude $\tilde{\theta}_{t-M:t+1} = \operatorname{unwrap}(\theta)$ and latitude $\lambda = \pi/2 - \phi$. Decoded by wrapping longitude mod $2\pi$, clamping $\lambda \in [-\pi/2, \pi/2]$, and mapping onto $\mathbb{S}^2$. Angular spread:
   $$s_{t+h} = \operatorname{clip}\!\left(\sqrt{((\hat{\theta}^{(0.9)} - \hat{\theta}^{(0.1)})\cos\hat{\lambda})^2 + (\hat{\lambda}^{(0.9)} - \hat{\lambda}^{(0.1)})^2},\; 0,\; \pi\right).$$

### 1.3 Validation-Only Selection & `test_4vid` Derivation
- Context lengths `M in {5, 15, 30}` (`1.0 s`, `3.0 s`, `6.0 s`) and coordinate modes `{xyz_renorm, yaw_pitch_unwrap}` are selected strictly on `val` via two-dataset macro-average `ortho_rad_mean_all` (`J = 0.5 * (david/val + fan/val)`).
- If the frozen `M* != 5`, `M = 5` (TRACK context parity) may also be pre-registered as a companion frozen test evaluation.
- Because `david_mmsys18/test_4vid` is an exact subset of `david_mmsys18/test` (excluding `16_Turtle`), `exp1_zeroshot.py` and `exp1_content_cf.py` run inference on `test` once and derive `test_4vid` deterministically without redundant GPU passes.

## 2. RQ2: Known-Future Saliency & Content Counterfactuals

### 2.1 Leak-Free `GT_Sal` Construction (`src/vpf/saliency.py`)
Computed directly from 5 Hz unit-sphere `sampled/` traces using the spherical Gaussian RBF kernel ($\sigma = 0.1\text{ rad}$) on the locked `2048`-point Fibonacci sphere lattice:
- **`test` / `test_4vid`:** Aggregated strictly over `U_train` (`U_train` $\cap$ `U_test` $= \emptyset$; `U_test` traces are never read).
- **`val` (target user $u \in U_{\text{train}}$):** Leave-one-user-out over `U_train \ {u}` (`U_test` never touched).

Cached under `$VPF_DATA_DIR/<dataset>/saliency/gt_sal/` by `scripts/prepare_saliency.py`, with provenance in `meta/saliency_manifest.json`. Optional deployable `CB_Sal` maps live under `$VPF_DATA_DIR/<dataset>/saliency/cb_sal/` when available.

### 2.2 Compact Spherical Covariate Encodings
- **`peak1` (`4` ch for `xyz_renorm`, `3` ch for `yaw_pitch_unwrap`):** Top-1 spherical peak direction $\mathbf{s}^{(1)}_t = \mathbf{q}_{j^*}$ (encoded in the active coordinate space, unwrapped across `[i - M*, i + 25]` for `yaw_pitch_unwrap`) plus normalized concentration $c_t = 1 - H(\tilde{S}_t) / \log N_q \in [0, 1]$.
- **`res_peak1` (`7` ch for `xyz_renorm`, `6` ch for `yaw_pitch_unwrap`):** `peak1` channels plus the 3D spherical weighted resultant vector $\bar{\mathbf{s}}_t = \sum_j \tilde{S}_t(\mathbf{q}_j)\mathbf{q}_j \in \mathbb{R}^3$.
- **`sal_only_peak1`:** CPU diagnostic reference predicting $\hat{\mathbf{p}}_{t+h} = \mathbf{s}^{(1)}_{t+h}$ directly.

### 2.3 Four-Way Input Counterfactual Protocol
All counterfactuals keep past covariates `[i - M*, ..., i]` strictly factual and intervene only on `[i + 1, ..., i + 25]`:
1. `no_content`: No covariates (`cov_repr = "none"`), matching RQ1 motion-only inference.
2. `factual`: True video $v$ future saliency.
3. `cf_other_video`: Future saliency from $v' = \pi(v) \neq v$ via deterministic cyclic derangement over sorted split video IDs.
4. `cf_time_shuffle`: Temporally permuted future saliency from the same video $v$, using contiguous `5`-step (`1.0 s`) `block_video` non-adjacent derangements seeded deterministically per `(seed, dataset, video_id, user_id, origin_idx)` (plus optional `frame_future` sensitivity mode).

Trace-clustered paired bootstrap 95% CIs (`B = 2000`, `seed = 42`) are reported on `ortho_rad_5s` and `ortho_rad_mean_all` for $\Delta_{\text{gain}} = \text{factual} - \text{no\_content}$, $\Delta_{\text{vid}} = \text{factual} - \text{cf\_other\_video}$, and $\Delta_{\text{time}} = \text{factual} - \text{cf\_time\_shuffle}$.

## 3. Subtask Keys & Artefact Schemas
- **RQ1 (`exp1_zeroshot`):** `<dataset>__<split>__<model>__<coord>__m<M>`
- **RQ2 (`exp1_content_cf`):** `<dataset>__<split>__<model>__<sal_source>__<cov_repr>__<condition>`
- **`cells/<key>.npz`:** Retains all Stage S0 arrays plus `pred_xyz_q50` `(n_origins, 25, 3)` `float16`, `pred_spread_rad` `(n_origins, 25)` `float16`, `pred_channel_quantiles` `(n_origins, 25, C, 5)` `float16`, `origin_video_ids`, `origin_user_ids`, and `origin_indices`.
