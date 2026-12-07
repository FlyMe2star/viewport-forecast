# Dataset Provenance and License Ledger

Zero dataset files or trace snippets are committed to this repository. All datasets are retrieved locally or to user storage by [`scripts/prepare_datasets.py`](../scripts/prepare_datasets.py) into `$VPF_DATA_DIR` (git-ignored), accompanied by per-dataset machine-readable manifests under `meta/manifest.json`.

## Active Primary Datasets

| Dataset ID | Scale & Content | Official Upstream URL / DOI | Mirror Used for 5 Hz Traces | License / Terms of Use | Redistribution Status | Date Verified |
|---|---|---|---|---|---|---|
| `david_mmsys18` | 19 videos x 57 users, 20 s (100 samples @ 5 Hz) | Zenodo `10650505` (`https://zenodo.org/records/10650505`); Salient360! MMSys 2018 benchmark | `https://gitlab.com/miguelfromeror/head-motion-prediction` (`David_MMSys_18/sampled_dataset`) | Publicly released for academic research under the Salient360! benchmark terms. **Pending check:** `zenodo.org` returned HTTP 403 from an automated server IP on `2026-12-06`; verbatim Zenodo SPDX/license string will be recorded from Colab/browser retrieval before Stage S2. | Not redistributed; fetched via script | `2026-12-06` |
| `fan_nossdav17` | 10 videos x 30 valid users (`user21..user50`), 60 s (~301 samples @ 5 Hz) | Google Drive `1s_EEUjUTa_N5u94Nuwir9gl3pwDEY_7_`; DOI `10.1145/3083187.3083219` (NOSSDAV 2017) | `https://gitlab.com/miguelfromeror/head-motion-prediction` (`Fan_NOSSDAV_17/sampled_dataset`) | Academic/research release requiring publication citation (DOI `10.1145/3083187.3083219`). No standalone SPDX tag on public landing pages; archive README/terms will be inspected verbatim upon raw download on Colab. | Not redistributed; fetched via script | `2026-12-06` |
| `xu_pami18` | 75 valid videos x 58 users, 13.2–80.2 s (66–401 samples @ 5 Hz; 1 video < 56 steps excluded; 4 traces on `Waterfall` trimmed 102->101) | `https://github.com/YuhangSong/DHP` (`PVS-HM.tar.gz` Dropbox link in README) | `https://gitlab.com/miguelfromeror/head-motion-prediction` (`Xu_PAMI_18/sampled_dataset`) | Upstream `DHP` `LICENSE` is `GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007` (**code only**; zero upstream `DHP` code is copied into `viewport-forecast`). Dataset README (`PVS-HMEM` / `PVS-HM`, 58 subjects x 76 panoramic videos, `PVS-HM.tar.gz` with 76 `.mp4` files and `FULLdata_per_video_frame.mat`, no embedded `LICENSE`/`README` inside tarball) releases data for academic research with mandatory citation of `xu2018predicting` (IEEE TPAMI 2018). TRACK mirror (`Xu_PAMI_18/sampled_dataset`, root `LICENSE` HTTP 404) reproduces the 5 Hz unit-sphere traces under IEEE TPAMI 2021/2022 benchmark citation. | Not redistributed; traces/saliency staged via script; `.mp4` stimuli kept local for saliency extraction | `2026-12-06` |

## Documented Fallback / Expansion Candidates

| Dataset ID | Scale & Content | Official Upstream URL / DOI | License / Notes | Redistribution Status | Date Verified |
|---|---|---|---|---|---|
| `wu_mmsys17` | 18 videos x 48 users (~160–650 s, 966 CSVs, zero `.mp4` videos) | Project page `https://wuchlei-thu.github.io` | Academic and educational research release with ACM MMSys 2017 citation; inspected `vr-dataset.zip` contains no embedded `LICENSE` or `README` and no raw video files. Deferred as backup. | Not redistributed | `2026-12-06` |
| `corbillon_mmsys17` | 5 videos x 59 users, ~70 s | `https://github.com/xmar/360Degree_Head_Movement_Dataset` | Repository code explicitly MIT-licensed; dataset released for academic research with citation. | Not redistributed | `2026-12-06` |
| `nguyen_mm_18` | 9–11 segments, 48+ users | `https://gitlab.com/miguelfromeror/head-motion-prediction` (`Nguyen_MM_18`) | Derived subset of `wu_mmsys17` and `corbillon_mmsys17`; avoid pairing simultaneously with source datasets to prevent video overlap. | Not redistributed | `2026-12-06` |
| `xu_cvpr_18` | 208 videos x 30+ users, gaze + head | `https://github.com/xuyanyu-shh/VR-EyeTracking` | Academic non-commercial use with citation; upstream archive hosting requires manual/external mirror access in some environments. | Not redistributed | `2026-12-06` |

## Stage S1 Saliency & Pretrained Model Assets

| Asset | Source / Checkpoint | License / Terms | Notes | Date Verified |
|---|---|---|---|---|
| Leak-free `GT_Sal` | Computed from local 5 Hz `sampled/` traces via [`scripts/prepare_saliency.py`](../scripts/prepare_saliency.py) | Derived strictly from `U_train` traces of active datasets above | Stored locally under `$VPF_DATA_DIR/<dataset>/saliency/gt_sal/`; never redistributed or committed. `U_train` only for `test`, LOO `U_train \ {u}` for `val`. | `2026-12-06` |
| Candidate `CB_Sal` | TRACK GitLab / `Fan_NOSSDAV_17` Drive archive / Zenodo `10650505` stimuli / `PVS-HM.tar.gz` MP4s (`xu_pami18`) | Inherits upstream dataset research terms | `david`/`fan` probed in S1; `xu_pami18` raw `.mp4` stimuli (75/75 active videos via `XU_PAMI_MP4_ALIASES`) staged locally for subsequent predicted visual saliency extraction. | `2026-12-06` |
| `chronos2` | `amazon/chronos-2` (`chronos-forecasting==3.0.0`) | Apache-2.0 | Open-weight time-series foundation model; zero-shot inference only, no text inputs. | `2026-12-06` |
| `chronos3_base`, `chronos3_small` | `amazon/chronos-3-base`, `amazon/chronos-3-small` (`chronos-forecasting==3.0.0`) | Apache-2.0 | Open-weight models; used strictly in numeric mode (`text=None`). | `2026-12-06` |
| `timesfm25` *(optional)* | `google/timesfm-2.5-200m-pytorch` (`timesfm`) | Apache-2.0 (2.5 weights) | Optional univariate check gated by Colab package compatibility. Note: TimesFM 3.0 weights use a separate non-commercial license and are not used. | `2026-12-06` |
