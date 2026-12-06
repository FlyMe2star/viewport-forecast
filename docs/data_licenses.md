# Dataset Provenance and License Ledger

Zero dataset files or trace snippets are committed to this repository. All datasets are retrieved locally or to user storage by [`scripts/prepare_datasets.py`](../scripts/prepare_datasets.py) into `$VPF_DATA_DIR` (git-ignored), accompanied by per-dataset machine-readable manifests under `meta/manifest.json`.

## Active Primary Datasets

| Dataset ID | Scale & Content | Official Upstream URL / DOI | Mirror Used for 5 Hz Traces | License / Terms of Use | Redistribution Status | Date Verified |
|---|---|---|---|---|---|---|
| `david_mmsys18` | 19 videos x 57 users, 20 s (100 samples @ 5 Hz) | Zenodo `10650505` (`https://zenodo.org/records/10650505`); Salient360! MMSys 2018 benchmark | `https://gitlab.com/miguelfromeror/head-motion-prediction` (`David_MMSys_18/sampled_dataset`) | Publicly released for academic research under the Salient360! benchmark terms. **Pending check:** `zenodo.org` returned HTTP 403 from an automated server IP on `2026-12-06`; verbatim Zenodo SPDX/license string will be recorded from Colab/browser retrieval before Stage S2. | Not redistributed; fetched via script | `2026-12-06` |
| `fan_nossdav17` | 10 videos x 30 valid users (`user21..user50`), 60 s (~301 samples @ 5 Hz) | Google Drive `1s_EEUjUTa_N5u94Nuwir9gl3pwDEY_7_`; DOI `10.1145/3083187.3083219` (NOSSDAV 2017) | `https://gitlab.com/miguelfromeror/head-motion-prediction` (`Fan_NOSSDAV_17/sampled_dataset`) | Academic/research release requiring publication citation (DOI `10.1145/3083187.3083219`). No standalone SPDX tag on public landing pages; archive README/terms will be inspected verbatim upon raw download on Colab. | Not redistributed; fetched via script | `2026-12-06` |

## Documented Fallback / Expansion Candidates

| Dataset ID | Scale & Content | Official Upstream URL / DOI | License / Notes | Redistribution Status | Date Verified |
|---|---|---|---|---|---|
| `xu_pami18` | 76 videos x 58 subjects, 10–80 s | `https://github.com/YuhangSong/dhp` and `https://gitlab.com/miguelfromeror/head-motion-prediction` (`Xu_PAMI_18`) | Non-commercial academic research and educational use with citation. Verify repository `LICENSE` / README verbatim if activated. | Not redistributed; fetched via script if activated | `2026-12-06` |
| `wu_mmsys17` | 18 videos x 48 users | Project page `https://wuchlei-thu.github.io` | Academic research release with citation; no standard SPDX file on project page. Verify archive README if activated. | Not redistributed | `2026-12-06` |
| `corbillon_mmsys17` | 5 videos x 59 users, ~70 s | `https://github.com/xmar/360Degree_Head_Movement_Dataset` | Repository code explicitly MIT-licensed; dataset released for academic research with citation. | Not redistributed | `2026-12-06` |
| `nguyen_mm_18` | 9–11 segments, 48+ users | `https://gitlab.com/miguelfromeror/head-motion-prediction` (`Nguyen_MM_18`) | Derived subset of `wu_mmsys17` and `corbillon_mmsys17`; avoid pairing simultaneously with source datasets to prevent video overlap. | Not redistributed | `2026-12-06` |
| `xu_cvpr_18` | 208 videos x 30+ users, gaze + head | `https://github.com/xuyanyu-shh/VR-EyeTracking` | Academic non-commercial use with citation; upstream archive hosting requires manual/external mirror access in some environments. | Not redistributed | `2026-12-06` |
