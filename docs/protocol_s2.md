# Stage S2 Evaluation Protocol (`vpf`)

This document specifies the Stage S2 protocol extending [docs/protocol_s0.md](protocol_s0.md) and [docs/protocol_s1.md](protocol_s1.md) to **RQ3**: training-free post-hoc spherical fusion of zero-shot foundation model forecasts with known-future 360-degree video content cues, systematic ablations, and end-to-end online `batch_size = 1` serving latency.

All Stage S0 constants (`SAMPLING_RATE_SEC = 0.2 s`, `HORIZON_STEPS = 25`, `INIT_WINDOW = 30`, `END_WINDOW = 25`, unit sphere $\mathbb{S}^2$, `110 deg H x 90 deg V` spherical FoV IoU on the `2048`-point Fibonacci lattice $\mathcal{Q}$, `4 x 8` tile hit rate, and strictly disjoint `val` / `test` splits) are inherited unchanged.

## 1. Pure-CPU Post-Hoc Input Alignment Contract

Stage S2 consumes **strictly saved Stage S1 artefacts, Stage S0 trace windows, and cached leak-free saliency maps** on CPU without re-running GPU foundation models:

- **Motion forecast inputs:** Loaded from `exp1_zeroshot/<run>/cells/<dataset>__<split>__<base_model>__<COORD_STAR>__m<M_STAR>.npz`:
  - `pred_xyz_q50` `(N, 25, 3)` (`float16`, upcast to `float64` and unit-normalized as $\hat{\mathbf{m}}_{i,h}$),
  - `pred_spread_rad` `(N, 25)` (`float16`, upcast to `float64` and clipped to $[0, \pi]$ as $s_{i,h}$),
  - `origin_video_ids`, `origin_user_ids`, `origin_indices` (hard-asserted to match `load_split_windows_with_indices(...)` element-for-element in length, order, and `(video_id, user_id, origin_idx)`).
- **Locked S1 placeholders:** Resolved dynamically from `s1_val_selection.json` (`<COORD_STAR>`, `<M_STAR>`, `<COV_REPR_STAR>`; for example `COORD_STAR=xyz_renorm`, `M_STAR=15`, `COV_REPR_STAR=res_peak1`).
- **Static fixation anchor:** $\mathbf{p}_{i,0} = \text{hist\_xyz}[i, -1, :] \in \mathbb{S}^2$.
- **Known-future saliency cues:** Loaded via `vpf.saliency.load_saliency_map(...)` (strictly `U_train` on `test`, leave-one-user-out `U_train \ {u}` on `val`, zero `U_test` trace access) and sliced at `[oi + 1 : oi + 26]`:
  - Full spherical map $S_{i,h}(\mathbf{q}_j)$ normalized to $\tilde{S}_{i,h}(\mathbf{q}_j) = S_{i,h}(\mathbf{q}_j) / \max(\sum_k S_{i,h}(\mathbf{q}_k), 10^{-12})$ (uniform $1/2048$ if all zero),
  - Top-1 peak direction $\mathbf{s}^{(1)}_{i,h} \in \mathbb{S}^2$ and normalized concentration $c_{i,h} = 1 - H(\tilde{S}_{i,h}) / \log 2048 \in [0, 1]$.

## 2. Candidate Training-Free Spherical Fusion Rules (`src/vpf/fusion.py`)

Each candidate uses at most two scalar parameters calibrated strictly on `val` (`0` neural training):

1. **F1 — `ugate_slerp` (Uncertainty- & Concentration-Gated Geodesic SLERP):**
   $$w_{i,h} = \operatorname{clip}\!\left(\alpha \cdot \frac{s_{i,h}}{s_{i,h} + \tau} \cdot c_{i,h},\; 0,\; 1\right), \qquad \hat{\mathbf{p}}_{i,h} = \operatorname{SLERP}\!\left(\hat{\mathbf{m}}_{i,h},\; \mathbf{s}^{(1)}_{i,h};\; w_{i,h}\right).$$
   Grid (`55` points): $\alpha \in \{0.0, 0.1, \dots, 1.0\}$, $\tau \in \{0.10, 0.25, 0.50, 1.00, 2.00\}\text{ rad}$.

2. **F2 — `vmf_bayes` (Probabilistic vMF Motion $\times$ Full-Sphere Saliency Bayes Pooling):**
   $$\kappa_{i,h} = \frac{\kappa_0}{\max(s_{i,h}, 0.05)^2}, \qquad \ell_{i,h,j} = \kappa_{i,h}(\hat{\mathbf{m}}_{i,h}\cdot \mathbf{q}_j) + \beta \log\!\left(\tilde{S}_{i,h}(\mathbf{q}_j) + 10^{-8}\right),$$
   $$P_{i,h,j} = \frac{\exp(\ell_{i,h,j} - \max_k \ell_{i,h,k})}{\sum_m \exp(\ell_{i,h,m} - \max_k \ell_{i,h,k})}, \qquad \mathbf{r}^{\text{post}}_{i,h} = \sum_{j=1}^{2048} P_{i,h,j}\,\mathbf{q}_j,$$
   normalized to $\hat{\mathbf{p}}_{i,h}$ (falling back to $\mathbf{q}_{\arg\max_j P_{i,h,j}}$ if $\|\mathbf{r}^{\text{post}}_{i,h}\|_2 < 10^{-6}$).
   Grid (`42` points): $\kappa_0 \in \{0.10, 0.25, 0.50, 1.00, 2.00, 4.00\}$, $\beta \in \{0.0, 0.25, 0.50, 1.00, 1.50, 2.00, 3.00\}$.

3. **F3 — `tri_anchor_blend` (Uncertainty-Gated 3-Way Spherical Blend):**
   With $\tilde{u}_{i,h} = \operatorname{clip}(s_{i,h} / (\pi / 2), 0, 1)$ and simplex constraint $\lambda_s, \lambda_c \ge 0,\; \lambda_s + \lambda_c \le 1$:
   $$w^{\text{st}}_{i,h} = \lambda_s \tilde{u}_{i,h}, \qquad w^{\text{sal}}_{i,h} = \lambda_c \tilde{u}_{i,h} c_{i,h}, \qquad w^{\text{mot}}_{i,h} = 1 - w^{\text{st}}_{i,h} - w^{\text{sal}}_{i,h},$$
   $$\hat{\mathbf{p}}_{i,h} = \operatorname{renorm}\!\left(w^{\text{mot}}_{i,h}\hat{\mathbf{m}}_{i,h} + w^{\text{st}}_{i,h}\mathbf{p}_{i,0} + w^{\text{sal}}_{i,h}\mathbf{s}^{(1)}_{i,h}\right).$$
   Grid (`66` simplex points): $(\lambda_s, \lambda_c) \in \{0.0, 0.1, \dots, 1.0\}^2,\; \lambda_s + \lambda_c \le 1$.

4. **F4 — `tangent_residual` (Closed-Form Val-Calibrated Tangent-Plane Residual Correction):**
   With $\mathbf{f}^{(c)}_{i,h} = \tilde{u}_{i,h} c_{i,h} \log_{\hat{\mathbf{m}}_{i,h}}(\mathbf{s}^{(1)}_{i,h})$, $\mathbf{f}^{(s)}_{i,h} = \tilde{u}_{i,h} \log_{\hat{\mathbf{m}}_{i,h}}(\mathbf{p}_{i,0})$, and $\mathbf{y}_{i,h} = \log_{\hat{\mathbf{m}}_{i,h}}(\mathbf{p}^{\text{gt}}_{i,h})$, solve the ridge-stabilized ($\eta = 10^{-6}$) $2\times 2$ OLS system on `val` (equally weighted across datasets under `pooled` scope), clip $(\hat{\gamma}_c, \hat{\gamma}_s) \in [0, 1]^2$, and predict $\hat{\mathbf{p}}_{i,h} = \exp_{\hat{\mathbf{m}}_{i,h}}(\hat{\gamma}_c \mathbf{f}^{(c)}_{i,h} + \hat{\gamma}_s \mathbf{f}^{(s)}_{i,h})$.

All degenerate-norm cases (`< 1e-8` in F1/F3/F4) fall back safely to $\hat{\mathbf{m}}_{i,h}$ and increment `n_norm_fallbacks`.

## 3. Val-Only Calibration, Scope/Method Selection & Val-Gate

1. **Calibration objective (on `val` only):**
   Minimize $J_{\text{cal}}(\theta) = 0.5\,\text{ortho\_rad\_5s}(\theta) + 0.5\,\text{ortho\_rad\_mean\_all}(\theta)$ subject to the short-horizon non-regression guard $\text{ortho\_rad\_1s}(\theta) \le \text{S1\_ZS\_VAL\_1S} + 0.020\text{ rad}$ across calibrated `val` datasets (falling back to unconstrained minimum if infeasible and recording `guard_violated = true`).
2. **Scope selection (`cal_scope*`):** Lock `pooled` unless `per_dataset` reduces two-dataset macro `val` `ortho_rad_5s` by at least `0.015 rad`.
3. **Method selection (`method*`):** Under locked `cal_scope*`, pick the method minimizing two-dataset macro `val` `ortho_rad_5s` (across mandatory backbones `chronos2` and `chronos3_base`), breaking ties within `0.005 rad` by lower macro `ortho_rad_mean_all`, higher macro `fov_iou_5s`, then lower CPU latency (`vmf_bayes` ranked after F1/F3/F4 on exact ties).
4. **Pre-Registered Val-Gate (`PASS_TO_FREEZE` vs `STOP_FOR_RESEARCHER`):**
   - *Dataset-Level Gate* on `(dataset, model)` with `gt_sal`: (i) `ortho_rad_5s(F*) - S1_ZS_VAL_5S <= -0.020 rad` with trace-clustered paired bootstrap 95% CI upper bound (`B = 2000`, `seed = 42`) `< 0.0`, (ii) `ortho_rad_5s(F*) <= S0_STATIC_VAL_5S - 0.020 rad`, (iii) `ortho_rad_1s(F*) - S1_ZS_VAL_1S <= +0.020 rad`, and (iv) `ortho_rad_5s(factual) < ortho_rad_5s(cf_other_video)`.
   - *Macro Val Gate:* On at least one mandatory backbone, two-dataset macro `ortho_rad_5s(F*) <= min(macro_S1_ZS_VAL_5S, macro_S0_STATIC_VAL_5S) - 0.020 rad`, at least one `val` dataset passes the Dataset-Level Gate, and the other `val` dataset does not regress by `> 0.010 rad` vs either S1 or S0 `static`.
   - `exp2_fusion.py --mode test_frozen` refuses to execute unless `--frozen-spec` points to a valid `frozen_spec.json` with `val_gate_verdict == "PASS_TO_FREEZE"` and performs zero parameter search.

## 4. Mandatory Ablation Suite

Evaluated on `val_cal` and (after Val-Freeze) on `test_frozen` (`david_mmsys18/test`, derived `david_mmsys18/test_4vid`, and `fan_nossdav17/test`):

- `main`: Locked `(method*, cal_scope*, params*)`.
- `ablate_no_content`: Zero content weight ($\alpha = 0$, $\beta = 0$, $\lambda_c = 0$, or $\gamma_c = 0$).
- `ablate_no_ugate`: Replace `pred_spread_rad` with constant $\bar{s}_{\text{val}}$ (F1/F2) or $\tilde{u} \equiv 1$ (F3/F4), recalibrated on `val`.
- `ablate_no_conc`: Drop concentration weighting ($c \equiv 1$ in F1/F3/F4) or replace full-sphere map with single-peak `sigma = 0.1 rad` Gaussian at $\mathbf{s}^{(1)}_{i,h}$ (F2), recalibrated on `val`.
- `ablate_equal_weights`: Parameter-free equal weights (`SLERP w=0.5`, `(kappa_0=1, beta=1)`, `1/3` simplex weights, or `(gamma_c=0.5, gamma_s=0)`).
- `ablate_cf_other_video`: Frozen `params*` with cyclic derangement `vpf.saliency.build_cf_other_video_map`.
- `ablate_cf_time_shuffle`: Frozen `params*` with 1.0 s `block_video` derangement `vpf.saliency.build_cf_time_shuffle` (`cf_seed = 42`).
- `static_plus_sal` (`base_model = static`): Replace TSFM forecast with S0 `static` and horizon-ramp proxy $s^{\text{st}}_h = (h / H) \cdot (\pi / 2)$, calibrated on `val`.

## 5. Online `bs=1` Latency & Artefact Schemas

- **Latency decomposition:** `probe_fusion_latency_bs1` times single-origin (`N = 1`) `[oi+1:oi+26]` indexing + fusion math + renormalization (`n_warmup = 10`, `n_probe = 200` evenly spaced origins) to obtain `fusion_bs1_ms_p50` and `fusion_bs1_ms_p95`. End-to-end latency combines S1 `online_bs1_ms_*` from `exp1_zeroshot/test_frozen/metrics.jsonl` via `e2e_online_bs1_ms_p50 = s1_online_bs1_ms_p50 + fusion_bs1_ms_p50` and conservative `e2e_online_bs1_ms_p95 = s1_online_bs1_ms_p95 + fusion_bs1_ms_p95`, checking `e2e_online_bs1_ms_p95 < 200.0 ms` (5 Hz frame budget).
- **Subtask keys:** `<dataset>__<split>__<base_model>__<sal_source>__<fusion_method>__<variant>`.
- **Storage & Drive sync:** `RunDir("exp2_fusion", run_name)` writes `config.json`, `metrics.jsonl`, `cells/*.npz`, `log.txt`, `done.marker`, plus `calibration_table.json` and `frozen_spec.json` in `val_cal`. All Drive transfers use `rclone` (`gdrive:vpf/...`); interactive Drive mounts are never used.
