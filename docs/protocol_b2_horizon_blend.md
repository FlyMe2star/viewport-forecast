# Horizon-Adaptive Training-Free Spherical Fusion Protocol

This note defines the Batch 2 Step 4 horizon-adaptive training-free fusion protocol implemented in `src/vpf/horizon_blend.py` and executed by `scripts/exp_b2_horizon_blend.py`.

## Method Ladder (`H0` to `H4`)

All candidates operate on unit vectors in $S^2$ with zero neural weights or test-split leakage, calibrating only on the validation split across `david_mmsys18`, `fan_nossdav17`, and `xu_pami18`:

- **`H0`**: Monotone piecewise horizon-wise spherical SLERP between the motion forecast `M` and saliency peak-1 `S_peak1`.
- **`H1b`**: Time-decaying vMF motion-prior concentration fused on a 2048-point Fibonacci sphere with saliency, using discrete dynamic programming to select a monotone non-increasing concentration curve `kappa_h` under leave-one-video-out cross-validation (LOVO-CV).
- **`H2a` / `H2b` / `H2c`**: Exact spherical Bayesian posterior anchor `p(q | M, S) \propto exp(kappa * <m, q>) * p_sal(q)^beta`, spanned across two-way (`M`, anchor) and three-way (`M`, anchor, static anchor) geodesic blending, with per-dataset vs. pooled scope selection via LOVO-CV and leave-one-dataset-out (LODO) checks.
- **`H3`**: Linear-simplex geodesic barycenter over `(M, S_peak1, anchor_static)` with discrete DP monotone motion curve and linear early static cap.
- **`H4`**: Two-way spherical SLERP modulated by causal uncertainty (`sigma_pred`) and saliency concentration (`c_sal`).

## Validation Gate and Test-Freeze Separation

- **`--mode val_cal`**: Calibrates candidate ladder parameters on `val`, runs the Every-Dataset Val Gate (`V1`–`V5`) against static, saliency, horizon-selection, and reference Step 3 baselines (`CUB360-style`, `TRACK`), plus zero-shot counterfactual controls (`ablate_cf_other_video`, `ablate_cf_time_shuffle`), and writes `frozen_weights_curves.json`, `val_gate_report.json`, and `selection_trace.json`.
- **`--mode test_frozen`**: Refuses execution unless `--frozen-spec` is provided with `val_gate_verdict == "PASS_TO_FREEZE"` (and `--quick` is forbidden). Evaluates frozen curves unchanged on `test` (plus `david_mmsys18` `test_4vid`), computes paired video-cluster bootstrap confidence intervals, and records `bs=1` fusion overhead alongside parent motion cost.
- Supports separated primary and `xu_pami18` upstream RunDirs via repeated `<dataset>=<path>` overrides on `--s0-run-dirs`, `--s1-zeroshot-dirs`, `--s1-content-cf-dirs`, and `--b2-baselines-dirs`, with configurable `--sal-source` (`gt_sal` or `cb_sal`).
