# Stage S0 Evaluation Protocol (`vpf`)

This document specifies the locked Stage S0 evaluation protocol for 360-degree viewport forecasting. Constants live in [`src/vpf/protocol.py`](../src/vpf/protocol.py) (`ProtocolConfig`) and are recorded verbatim into every run's `config.json`.

## 1. Coordinate & Sampling Conventions

Aligned with the prior TPAMI TRACK protocol:

- **Sampling rate:** `5.0 Hz` (`SAMPLING_RATE_SEC = 0.2 s`). Note: homogenized `fan_nossdav17` traces start near `t = 0.0333 s` and step by `0.2 s` across all interior intervals before clamping the final timestamp to `60.0 s`; loaders preserve exact file timestamps without inventing values while treating traces as `5 Hz` sequences.
- **Coordinate space:** Unit sphere $\mathbb{S}^2 \subset \mathbb{R}^3$, Cartesian `(x, y, z)` with $\|\mathbf{p}\|_2 = 1$ in `float64`.
- **Eulerian convention:** Longitude $\theta \in [0, 2\pi)$, colatitude $\phi \in [0, \pi]$ (north pole $\phi = 0 \to (0, 0, 1)$):
  $$x = \cos\theta\sin\phi, \qquad y = \sin\theta\sin\phi, \qquad z = \cos\phi.$$
- **Horizons:** `HORIZON_STEPS = 25` (`h = 1..25`, covering `0.2 s .. 5.0 s`). Summary checkpoints at `(1.0, 2.0, 3.0, 5.0)` s (`h = 5, 10, 15, 25`) plus `h = 1` (`0.2 s`) and `mean_all`.
- **Windowing:** `INIT_WINDOW = 30` (`T_START_SEC = 6.0 s`), `END_WINDOW = 25`. Valid forecast origins are `i in range(30, n_steps - 25)`.
- **History windows:**
  - `M_HISTORY_DEFAULT = 5` intervals (`1.0 s`, 6 samples `trace[i-5 : i+1]`, used by S0 baselines and TRACK parity).
  - `M_HISTORY_LONG_S1 = 30` intervals (`6.0 s`, 31 samples `trace[i-30 : i+1]`, guaranteed available without padding at every valid origin).

## 2. Datasets & Leak-Free Splits

All splits are stored deterministically as CSVs (`video_id,user_id,n_steps,origin_start,origin_end_exclusive`) under `$VPF_DATA_DIR/<dataset>/splits/`.

### `david_mmsys18` (19 videos x 57 users, 100 steps / 20 s, 45 origins/trace)
- `train`: `U_train` (28 users) x `V_train` (10 videos) = `280` traces (`12,600` origins). Matches prior TRACK `train_set`.
- `val`: `U_train` (28 users) x `V_val` (`7_GazaFishermen`, `11_Abbottsford`, `13_Fountain`, `18_Bar`) = `112` traces (`5,040` origins). Strictly disjoint from `test` in both users and videos.
- `test`: `U_test` (29 users) x `V_test` (`1_PortoRiverside`, `3_PlanEnergyBioLab`, `5_Waterpark`, `14_Warship`, `16_Turtle`) = `145` traces (`6,525` origins). Matches prior TRACK `test_set`.
- `test_4vid`: `test` excluding `16_Turtle` = `116` traces (`5,220` origins).

### `fan_nossdav17` (10 videos x 30 valid users `user21..user50`, 301 steps / 60 s, 246 origins/trace)
Users `user01..user20` are excluded due to inverted pitch sign and anomalous `(user17, sport)` trace per the prior TRACK filtering rule. Using TRACK's deterministic `split_list_by_percentage` (`seed = 19680801`, `0.8` videos / `0.5` users):
- `train`: `U_train` (15 users) x `V_train` (6 videos: `drive`, `coaster`, `coaster2`, `panel`, `diving`, `ride`) = `90` traces.
- `val`: `U_train` (15 users) x `V_val` (2 videos: `pacman`, `landscape`) = `30` traces. Strictly disjoint from `test` in both users and videos.
- `test`: `U_test` (15 users) x `V_test` (2 videos: `sport`, `game`) = `30` traces.
- `test_nossdav_csv`: 24 exact `(user, video)` pairs from the prior TRACK `test_set` CSV (auxiliary cross-check only; overlaps `train_set` users/videos).

## 3. Metrics (`src/vpf/metrics.py`)

1. **Orthodromic distance (primary):**
   $$d_{\text{ortho}}(\hat{\mathbf{p}}, \mathbf{p}) = \arccos\!\left(\operatorname{clip}(\tilde{\mathbf{p}} \cdot \mathbf{p}_u, -1, 1)\right) \in [0, \pi]\;\text{rad},$$
   also reported in degrees (`ortho_deg_*`).
2. **Spherical Rectilinear FoV IoU (`110° H x 90° V`):**
   Evaluated on a deterministic equal-area `2048`-point Fibonacci sphere lattice using an orthonormal camera basis `(r, e, p)` with zero head roll and pole fallback (`|p_z| >= 1 - 1e-6`).
3. **`4 x 8` Equirectangular Tile Hit Rate:**
   Maps the `2048` lattice points to `32` tiles (`45° x 45°`), forms active tile sets $T(\hat{\mathbf{p}}), T(\mathbf{p})$, and computes recall $|T(\hat{\mathbf{p}})\cap T(\mathbf{p})| / |T(\mathbf{p})|$ (plus optional Tile F1).
4. **Aggregation:** Primary horizon curves are sample-level averages over all `(video, user, origin)` instances; secondary curves report video-macro averages and per-trace `(n_traces, 25)` arrays in `cells/*.npz`.

## 4. Stage S0 Baselines (`src/vpf/baselines.py`)

Given `hist = trace[i - 5 : i + 1]` (`M = 5`, `1.0 s`):
- `static`: $\hat{\mathbf{p}}_{t+h} = \mathbf{p}_t$ for $h = 1,\dots,25$.
- `linear_ls5`: Zero-intercept ordinary least squares in the tangent plane $T_{\mathbf{p}_t}\mathbb{S}^2$ via $\log_{\mathbf{p}_t}$ over the last `k = 5` intervals (`1.0 s`), extrapolated along the great circle via $\exp_{\mathbf{p}_t}$ and renormalized.
- `linear_1step`: Diagnostic `k = 1` special case of `linear_ls`.

## 5. Storage & RunDir Layout

- Data root (`$VPF_DATA_DIR`, default `./data`): `<data_dir>/<dataset>/{raw,sampled,splits,meta}/`.
- Results root (`$RESULTS_DIR`, default `./results`): `<results_root>/exp0_baselines/<run_name>/{config.json,metrics.jsonl,cells/<key>.npz,log.txt,done.marker}`.
- Subtask keys follow `<dataset>__<split>__<baseline>`.
