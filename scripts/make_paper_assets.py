#!/usr/bin/env python3
"""Paper figures and tables for the frozen test evaluation, built only from result files.

Reads stored per-trace errors (`cells/*.npz`), frozen calibration specs, tile-simulation
summaries and training traces. Produces no new predictions.

Statistics follow one convention everywhere: errors are averaged over the 25 horizons
per trace, then within each video, then across videos (video macro). Confidence
intervals resample videos (video-clustered bootstrap, B=4000, seed=42).

Usage:
    RESULTS_DIR=results python scripts/make_paper_assets.py [--out results/reports]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASETS = ("xu_pami18", "david_mmsys18", "fan_nossdav17")
HELDOUT = "xu_pami18"
B_BOOT = 4000
SEED = 42
H_IDX = {"1s": 4, "3s": 14, "5s": 24}
DT = 0.2  # 5 Hz


@dataclass(frozen=True)
class Source:
    label: str
    pattern: str  # relative to RESULTS_DIR; {ds} is replaced; may list alternatives with '|'


B3 = "exp_b3_neighbor_blend/test_frozen_gt/cells/{ds}__test__"
MAIN = "ours_c3"

METHODS: dict[str, Source] = {
    "static": Source("Static", "exp0_baselines/main/cells/{ds}__test__static.npz|exp0_baselines/xu_pami18/cells/{ds}__test__static.npz"),
    "zs_c3": Source("Zero-shot TSFM", "exp1_zeroshot/test_frozen/cells/{ds}__test__chronos3_base__xyz_renorm__m15.npz|exp1_zeroshot/xu_test/cells/{ds}__test__chronos3_base__xyz_renorm__m15.npz"),
    "crowd": Source("Crowd forecast", "exp_b2_baselines/test_frozen/cells/{ds}__test__cub360_style__gt_sal.npz|exp_b2_baselines/test_frozen_xu/cells/{ds}__test__cub360_style__gt_sal.npz"),
    "lstm": Source("Position LSTM", "exp_b2_baselines/test_frozen/cells/{ds}__test__pos_lstm__none.npz|exp_b2_baselines/test_frozen_xu/cells/{ds}__test__pos_lstm__none.npz"),
    "transformer": Source("Position Transformer", "exp_b2_baselines/test_frozen/cells/{ds}__test__pos_transformer__none.npz|exp_b2_baselines/test_frozen_xu/cells/{ds}__test__pos_transformer__none.npz"),
    "track": Source("TRACK", "exp_b2_baselines/test_frozen/cells/{ds}__test__track_pytorch__gt_sal.npz|exp_b2_baselines/test_frozen_xu/cells/{ds}__test__track_pytorch__gt_sal.npz"),
    "track_fair": Source("TRACK (re-tuned)", "exp_b4_track_fair/test_frozen/cells/{ds}__test__track_pytorch_fair__gt_sal.npz"),
    "mansy": Source("MANSY", "exp_b4_mansy_mtio/test_frozen/cells/{ds}__test__mansy_mtio__none.npz"),
    "ours_c2": Source("Ours (Chronos-2)", B3 + "chronos2__gt_sal__nblend_ugate__main.npz"),
    MAIN: Source("Ours (Chronos-3)", B3 + "chronos3_base__gt_sal__nblend_ugate__main.npz"),
    # ablations of the main method (Chronos-3 backbone unless stated)
    "abl_no_gate": Source("w/o gate", B3 + "chronos3_base__gt_sal__nblend_simple__ablate_simple_h0.npz"),
    "abl_equal": Source("fixed weight 0.5", B3 + "chronos3_base__gt_sal__nblend_ugate__ablate_equal_weights.npz"),
    "abl_pooled": Source("pooled calibration", B3 + "chronos3_base__gt_sal__nblend_ugate__ablate_pooled_scope.npz"),
    "abl_tsfm_only": Source("TSFM only (no crowd)", B3 + "chronos3_base__gt_sal__nblend_ugate__ablate_no_neighbor.npz"),
    "abl_crowd_only": Source("crowd only (no TSFM)", B3 + "chronos3_base__gt_sal__nblend_ugate__ablate_pure_neighbor.npz"),
    "abl_static_motion": Source("static motion", B3 + "static__gt_sal__nblend_ugate__main.npz"),
    "abl_hard_switch": Source("hard switch", "exp_b2_baselines/test_frozen/cells/{ds}__test__hselect_chronos3_base__gt_sal.npz|exp_b2_baselines/test_frozen_xu/cells/{ds}__test__hselect_chronos3_base__gt_sal.npz"),
}

MAIN_TABLE = ["static", "zs_c3", "crowd", "lstm", "transformer", "track", "track_fair", "mansy", "ours_c2", MAIN]
ABLATIONS = ["abl_no_gate", "abl_hard_switch", "abl_equal", "abl_pooled", "abl_static_motion"]
# TSFM-only and crowd-only variants equal the zero-shot and crowd baselines of the main table.
DS_LABEL = {"xu_pami18": "PVS-HM", "david_mmsys18": "David", "fan_nossdav17": "Fan"}


def results_dir() -> Path:
    return Path(os.environ.get("RESULTS_DIR", REPO / "results")).expanduser()


@dataclass
class Cell:
    path: Path
    keys: list[tuple[str, str]]       # (video, user) per trace
    err: np.ndarray                   # (n_traces, 25) orthodromic error, rad
    horizons: np.ndarray


def load_cell(method: str, ds: str, root: Path) -> Cell | None:
    for alt in METHODS[method].pattern.split("|"):
        p = root / alt.format(ds=ds)
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                err = np.asarray(z["trace_ortho_rad_mean"], dtype=np.float64)
                keys = list(zip(z["trace_video_ids"].tolist(), z["trace_user_ids"].tolist()))
                return Cell(p, keys, err, np.asarray(z["horizons_sec"], dtype=np.float64))
    return None


def align(cells: dict[str, Cell]) -> tuple[list[tuple[str, str]], dict[str, np.ndarray]]:
    """Restrict all methods to the common traces, in one fixed order."""
    common = set.intersection(*(set(c.keys) for c in cells.values()))
    order = sorted(common)
    out = {}
    for m, c in cells.items():
        idx = {k: i for i, k in enumerate(c.keys)}
        out[m] = c.err[[idx[k] for k in order]]
    return order, out


def per_video(keys, err: np.ndarray) -> tuple[list[str], np.ndarray]:
    """(n_videos, 25) video means of per-trace errors."""
    vids = sorted({v for v, _ in keys})
    vid_arr = np.array([v for v, _ in keys])
    return vids, np.stack([err[vid_arr == v].mean(axis=0) for v in vids])


def boot_ci(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile CI of the mean of per-video values `x` (videos resampled)."""
    n = len(x)
    idx = rng.integers(0, n, size=(B_BOOT, n))
    m = x[idx].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def compute_error_stats(root: Path) -> dict:
    stats: dict = {"convention": "video macro of per-trace mean over horizons; video-clustered bootstrap B=4000 seed=42",
                   "datasets": {}}
    for ds in DATASETS:
        cells = {m: c for m in METHODS if (c := load_cell(m, ds, root)) is not None}
        missing = [m for m in METHODS if m not in cells]
        keys, err = align(cells)
        vids, _ = per_video(keys, err[MAIN])
        dstat = {"n_traces": len(keys), "n_videos": len(vids), "missing": missing,
                 "sources": {m: str(c.path.relative_to(root)) for m, c in cells.items()},
                 "horizons_sec": cells[MAIN].horizons.tolist(), "methods": {}}
        vmain = per_video(keys, err[MAIN])[1]
        for m in cells:
            v = per_video(keys, err[m])[1]                # (n_vid, 25)
            curve = v.mean(axis=0)                        # video macro per horizon
            rec = {"label": METHODS[m].label, "mean_all": float(curve.mean()),
                   "curve": curve.tolist(),
                   **{k: float(curve[i]) for k, i in H_IDX.items()}}
            rng = np.random.default_rng(SEED)
            rec["ci_mean_all"] = boot_ci(v.mean(axis=1), rng)
            if m != MAIN:
                d = v.mean(axis=1) - vmain.mean(axis=1)   # method - ours, per video
                rng = np.random.default_rng(SEED)
                rec["delta_vs_main"] = float(d.mean())
                rec["delta_ci"] = boot_ci(d, rng)
                rec["main_wins_videos"] = int((d > 0).sum())
                # per-horizon delta CI (for the figure)
                dh = v - vmain
                rng = np.random.default_rng(SEED)
                idx = rng.integers(0, len(vids), size=(B_BOOT, len(vids)))
                bm = dh[idx].mean(axis=1)                 # (B, 25)
                rec["delta_curve"] = dh.mean(axis=0).tolist()
                rec["delta_curve_lo"] = np.quantile(bm, 0.025, axis=0).tolist()
                rec["delta_curve_hi"] = np.quantile(bm, 0.975, axis=0).tolist()
            dstat["methods"][m] = rec
        stats["datasets"][ds] = dstat
    return stats


def first_persistent_cross(a: np.ndarray, b: np.ndarray, horizons: np.ndarray) -> float | None:
    """Earliest horizon after which `b` stays below `a` (linear interpolation of a-b).

    Returns None when b is not below a at the last horizon.
    """
    d = a - b                                    # > 0 where b is better
    if d[-1] <= 0:
        return None
    k = len(d) - 1
    while k > 0 and d[k - 1] > 0:
        k -= 1
    if k == 0:
        return float(horizons[0])
    h0, h1, d0, d1 = horizons[k - 1], horizons[k], d[k - 1], d[k]
    return float(h0 + (0.0 - d0) * (h1 - h0) / (d1 - d0))


def crossover_stats(root: Path) -> dict:
    """Test-set horizon at which the crowd overtakes zero-shot Chronos-3 (video macro)."""
    out = {}
    for ds in DATASETS:
        cells = {m: load_cell(m, ds, root) for m in ("zs_c3", "crowd")}
        keys, err = align(cells)
        hz = cells["zs_c3"].horizons
        vids, vz = per_video(keys, err["zs_c3"])
        _, vc = per_video(keys, err["crowd"])
        per_vid = {v: first_persistent_cross(vz[i], vc[i], hz) for i, v in enumerate(vids)}
        crossed = np.array([x for x in per_vid.values() if x is not None])
        out[ds] = {"pooled": first_persistent_cross(vz.mean(0), vc.mean(0), hz),
                   "per_video": per_vid,
                   "n_never": int(sum(x is None for x in per_vid.values())),
                   "median_crossed": float(np.median(crossed)) if len(crossed) else None,
                   "iqr_crossed": [float(np.quantile(crossed, 0.25)), float(np.quantile(crossed, 0.75))] if len(crossed) else None}
    return out


def load_train_traces(ds: str, data_root: Path) -> list[np.ndarray]:
    trs = []
    with open(data_root / ds / "splits" / "train.csv") as f:
        for row in csv.DictReader(f):
            p = data_root / ds / "sampled" / row["video_id"] / row["user_id"]
            raw = np.loadtxt(p, delimiter=",", dtype=np.float64)
            trs.append(raw[:, 1:4])
    return trs


def velocity_acf(trs: list[np.ndarray], max_lag: int = 25) -> np.ndarray:
    """Pooled autocorrelation of 5 Hz chordal displacement vectors, lags 0..max_lag."""
    num = np.zeros(max_lag + 1)
    cnt = np.zeros(max_lag + 1)
    for x in trs:
        v = np.diff(x, axis=0)
        # no per-trace demeaning: head velocity has ~zero mean over a trace
        for k in range(max_lag + 1):
            if len(v) > k:
                num[k] += np.einsum("ij,ij->", v[: len(v) - k], v[k:])
                cnt[k] += len(v) - k
    c = num / cnt
    return c / c[0]


def first_below(y: np.ndarray, x: np.ndarray, thr: float) -> float | None:
    i = int(np.argmax(y < thr))
    if y[i] >= thr:
        return None
    return float(x[i - 1] + (thr - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]))


def timescale_stats(root: Path, data_root: Path) -> dict:
    spec = json.loads((root / "exp_b3_neighbor_blend/val_cal_gt/frozen_spec.json").read_text())
    out = {}
    for ds in DATASETS:
        acf = velocity_acf(load_train_traces(ds, data_root))
        lags = np.arange(len(acf)) * DT
        w = np.asarray(spec["params_by_model"]["chronos3_base"][ds]["w_motion"], dtype=float)
        hz = DT * np.arange(1, len(w) + 1)
        below = np.nonzero(w < 0.5)[0]
        out[ds] = {"acf": acf.tolist(), "acf_lag_sec": lags.tolist(),
                   "acf_1e_sec": first_below(acf, lags, 1 / np.e),
                   "acf_0p1_sec": first_below(acf, lags, 0.1),
                   "w_motion": w.tolist(), "w_horizons_sec": hz.tolist(),
                   "w_first_below_half_sec": float(hz[below[0]]) if len(below) else None,
                   "gamma_u": spec["params_by_model"]["chronos3_base"][ds]["gamma_u"],
                   "gamma_d": spec["params_by_model"]["chronos3_base"][ds]["gamma_d"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=None, help="default: $RESULTS_DIR/reports")
    args = ap.parse_args()
    root = results_dir()
    out = args.out or root / "reports"
    (out / "figs").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    stats = compute_error_stats(root)
    (out / "paper_error_stats.json").write_text(json.dumps(stats, indent=1))
    for ds, d in stats["datasets"].items():
        print(f"== {ds}: {d['n_videos']} videos, {d['n_traces']} traces, missing={d['missing']}")
        for m, r in sorted(d["methods"].items(), key=lambda kv: kv[1]["mean_all"]):
            extra = ""
            if "delta_vs_main" in r:
                lo, hi = r["delta_ci"]
                extra = f"  d={r['delta_vs_main']:+.4f} [{lo:+.4f},{hi:+.4f}] wins={r['main_wins_videos']}/{d['n_videos']}"
            print(f"  {r['label']:34s} {r['mean_all']:.4f} 1s={r['1s']:.4f} 3s={r['3s']:.4f} 5s={r['5s']:.4f}{extra}")

    xo = crossover_stats(root)
    data_root = Path(os.environ.get("VPF_DATA_DIR", REPO / "data")).expanduser()
    ts = timescale_stats(root, data_root)
    (out / "paper_timescales.json").write_text(json.dumps({"crossover": xo, "timescales": ts}, indent=1))
    for ds in DATASETS:
        print(f"{ds}: acf 1/e={ts[ds]['acf_1e_sec']:.2f}s 0.1={ts[ds]['acf_0p1_sec']:.2f}s "
              f"w<0.5 at {ts[ds]['w_first_below_half_sec']}s; test crossover pooled={xo[ds]['pooled']}, "
              f"median={xo[ds]['median_crossed']}, iqr={xo[ds]['iqr_crossed']}, never={xo[ds]['n_never']}/{len(xo[ds]['per_video'])}")

    tile = tile_stats(root)
    (out / "paper_tile_stats.json").write_text(json.dumps(tile, indent=1))
    write_main_table(stats, tile, out / "tables" / "tab_main.tex")
    write_ablation_table(stats, out / "tables" / "tab_ablation.tex")
    fig_gap_vs_horizon(stats, xo, out / "figs" / "fig_gap_horizon.pdf")
    fig_motivation(stats, ts, xo, out / "figs" / "fig_motivation.pdf")
    write_pipeline_coords(ts, out / "tables" / "pipeline_wh.tex")
    content = content_stats(root)
    (out / "paper_content_stats.json").write_text(json.dumps(content, indent=1))
    latency = latency_stats(root)
    write_numbers(stats, xo, ts, tile, content, latency, out / "tables" / "numbers.tex")
    print("content:", json.dumps(content)[:600])
    print("latency:", latency)
    print("wrote", sorted(p.name for p in (out / "tables").glob("*.tex")),
          sorted(p.name for p in (out / "figs").glob("fig_*.pdf")))


# ---------------------------------------------------------------------------
# Saliency as a TSFM covariate (PVS-HM test, frozen configs, evaluation only)
# ---------------------------------------------------------------------------
CF_DIR = "exp1_content_cf/xu_test_b4/cells/xu_pami18__test__{model}__gt_sal__{cond}.npz"
CF_CONDS = {"none": "none__no_content", "factual": "res_peak1__factual",
            "other_video": "res_peak1__cf_other_video", "time_shuffle": "res_peak1__cf_time_shuffle"}


def content_stats(root: Path) -> dict:
    """Gaps between covariate conditions: factual - none, and wrong content - factual."""
    out = {}
    for model in ("chronos3_base", "chronos2"):
        cells = {}
        for c, stem in CF_CONDS.items():
            with np.load(root / CF_DIR.format(model=model, cond=stem)) as z:
                cells[c] = Cell(Path(), list(zip(z["trace_video_ids"].tolist(), z["trace_user_ids"].tolist())),
                                np.asarray(z["trace_ortho_rad_mean"], dtype=np.float64), z["horizons_sec"])
        keys, err = align(cells)
        v = {c: per_video(keys, e)[1].mean(axis=1) for c, e in err.items()}
        rec = {"mean": {c: float(x.mean()) for c, x in v.items()}}
        for name, a, b in (("factual_minus_none", "factual", "none"),
                           ("other_video_minus_factual", "other_video", "factual"),
                           ("time_shuffle_minus_factual", "time_shuffle", "factual")):
            d = v[a] - v[b]
            rec[name] = {"gap": float(d.mean()), "ci": boot_ci(d, np.random.default_rng(SEED)),
                         "n_pos": int((d > 0).sum()), "n_videos": len(d)}
        out[model] = rec
    return out


def latency_stats(root: Path) -> dict:
    """Single-origin latency of the frozen configs (PVS-HM test run records)."""
    out = {}
    for line in (root / "exp_b3_neighbor_blend/test_frozen_gt/metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["dataset"] == HELDOUT and r["key"].endswith("__nblend_ugate__main") and r.get("s1_gpu_name"):
            out[r["base_model"]] = {k: r[k] for k in ("fusion_bs1_ms_p50", "fusion_bs1_ms_p95", "e2e_online_bs1_ms_p50",
                                                      "e2e_online_bs1_ms_p95", "meets_5hz_realtime", "s1_gpu_name")}
    # The e2e figures above are TSFM call + blend/gate; the crowd forecast (CPU) is timed in its own run.
    for line in (root / "exp_b2_baselines/test_frozen_xu/metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["key"] == f"{HELDOUT}__test__cub360_style__gt_sal":
            out["crowd"] = {k: r[k] for k in ("online_bs1_ms_p50", "online_bs1_ms_p95")}
    return out


# ---------------------------------------------------------------------------
# Numbers quoted in the text, as LaTeX macros (so every number traces to a file)
# ---------------------------------------------------------------------------
def write_numbers(stats, xo, ts, tile, content, latency, path: Path) -> None:
    X, D, F = (stats["datasets"][d]["methods"] for d in DATASETS)
    tX = tile["datasets"][HELDOUT]
    nv = stats["datasets"][HELDOUT]["n_videos"]
    m: dict[str, str] = {}

    def gap(name, r):
        m[name + "Gap"] = f"{r['delta_vs_main']:.3f}"
        m[name + "GapLo"] = f"{r['delta_ci'][0]:.3f}".replace("-", "$-$")
        m[name + "GapHi"] = f"{r['delta_ci'][1]:.3f}".replace("-", "$-$")
        m[name + "Wins"] = f"{r['main_wins_videos']}"
        m[name + "Err"] = f"{r['mean_all']:.3f}"

    m["NVideos"] = str(nv)
    m["NTraces"] = str(stats["datasets"][HELDOUT]["n_traces"])
    m["NBaselines"] = str(len([k for k in MAIN_TABLE if not k.startswith("ours")]))
    m["ErrOurs"] = f"{X[MAIN]['mean_all']:.3f}"
    m["ErrOursOne"] = f"{X[MAIN]['1s']:.3f}"
    m["ErrOursDavid"] = f"{D[MAIN]['mean_all']:.3f}"
    m["ErrOursFan"] = f"{F[MAIN]['mean_all']:.3f}"
    for name, key in (("Tf", "transformer"), ("Lstm", "lstm"), ("Mansy", "mansy"), ("TrackFair", "track_fair"),
                      ("Track", "track"), ("Crowd", "crowd"), ("Zs", "zs_c3"), ("Static", "static"),
                      ("Ctwo", "ours_c2"), ("NoGate", "abl_no_gate"), ("Equal", "abl_equal"),
                      ("Pooled", "abl_pooled"), ("Switch", "abl_hard_switch"), ("StaticMotion", "abl_static_motion")):
        gap(name, X[key])
    m["ZsErrOne"] = f"{X['zs_c3']['1s']:.3f}"
    for name, key in (("Mansy", "mansy"), ("TrackFair", "track_fair"), ("Tf", "transformer"), ("Crowd", "crowd"), ("Zs", "zs_c3")):
        m[name + "PctXu"] = f"{100 * X[key]['delta_vs_main'] / X[key]['mean_all']:.0f}"
    m["ZsErrThree"] = f"{X['zs_c3']['3s']:.3f}"
    m["StaticErrThree"] = f"{X['static']['3s']:.3f}"
    m["CrowdErrOne"] = f"{X['crowd']['1s']:.3f}"
    for name, key in (("Tf", "transformer"), ("Equal", "abl_equal"), ("Crowd", "crowd"), ("NoGate", "abl_no_gate")):
        m[name + "ErrDavid"] = f"{D[key]['mean_all']:.3f}"
        m[name + "ErrFan"] = f"{F[key]['mean_all']:.3f}"
        m[name + "PctDavid"] = f"{100 * (D[key]['mean_all'] / D[MAIN]['mean_all'] - 1):.0f}"
        m[name + "PctFan"] = f"{100 * (F[key]['mean_all'] / F[MAIN]['mean_all'] - 1):.0f}"
    # every baseline above ours at every horizon on the held-out set?
    base = [k for k in MAIN_TABLE if not k.startswith("ours")]
    n_all = sum(all(x > 0 for x in X[k]["delta_curve"]) for k in base)
    m["NBaselinesAllHorizons"] = str(n_all)
    # time scales
    acf = [ts[d]["acf_1e_sec"] for d in DATASETS]
    m["AcfLo"], m["AcfHi"] = f"{min(acf):.2f}", f"{max(acf):.2f}"
    m["AcfXu"] = f"{ts[HELDOUT]['acf_1e_sec']:.2f}"
    wh = [ts[d]["w_first_below_half_sec"] for d in DATASETS]
    m["WhalfLo"], m["WhalfHi"] = f"{min(wh):.1f}", f"{max(wh):.1f}"
    m["XoDavid"], m["XoFan"], m["XoXu"] = (f"{xo[d]['pooled']:.1f}" for d in ("david_mmsys18", "fan_nossdav17", HELDOUT))
    m["XoXuMedian"] = f"{xo[HELDOUT]['median_crossed']:.1f}"
    m["XoXuQlo"], m["XoXuQhi"] = (f"{q:.1f}" for q in xo[HELDOUT]["iqr_crossed"])
    crossed = [v for v in xo[HELDOUT]["per_video"].values() if v is not None]
    m["XoXuMin"], m["XoXuMax"] = f"{min(crossed):.1f}", f"{max(crossed):.1f}"
    m["XoXuNever"] = str(xo[HELDOUT]["n_never"])
    m["WfinalXu"] = f"{ts[HELDOUT]['w_motion'][-1]:.2f}"
    # streaming
    m["QoeOurs"] = f"{tX[MAIN]['qoe_score']:.2f}"
    m["QoeOracle"] = f"{tX['oracle']['qoe_score']:.2f}"
    m["QoeUniform"] = f"{tX['uniform']['qoe_score']:.2f}"
    # viewport bitrate (visibility-weighted quality of the tiles actually watched) and stalls
    preds = [k for k in MAIN_TABLE if k in tX]
    assert max(preds, key=lambda k: tX[k]["vp_bitrate_mbps"]) == MAIN, "ours no longer has the highest viewport bitrate"
    assert all(tX[k]["stall_ratio"] == 0.0 for k in [*preds, "oracle", "uniform"]), "stalls appeared; revise the text"
    m["VpbrOurs"] = f"{tX[MAIN]['vp_bitrate_mbps']:.2f}"
    m["VpbrMansy"] = f"{tX['mansy']['vp_bitrate_mbps']:.2f}"
    m["VpbrOracle"] = f"{tX['oracle']['vp_bitrate_mbps']:.2f}"
    for name, key in (("Tf", "transformer"), ("Mansy", "mansy"), ("Crowd", "crowd"), ("Zs", "zs_c3"), ("TrackFair", "track_fair")):
        b = tX[key]["boot"]
        m["Qoe" + name + "Gap"] = f"{b['gap']:.2f}"
        m["Qoe" + name + "GapLo"] = f"{b['gap_ci'][0]:.2f}".replace("-", "$-$")
        m["Qoe" + name + "GapHi"] = f"{b['gap_ci'][1]:.2f}".replace("-", "$-$")
        m["Qoe" + name + "Wins"] = str(b["ours_wins"])
    # covariates
    for name, model in (("Cthree", "chronos3_base"), ("Ctwo", "chronos2")):
        c = content[model]
        for k, tag in (("factual_minus_none", "Fact"), ("other_video_minus_factual", "Other"),
                       ("time_shuffle_minus_factual", "Shuf")):
            m[f"Cov{name}{tag}"] = f"{c[k]['gap']:.3f}".replace("-", "$-$")
            m[f"Cov{name}{tag}Lo"] = f"{c[k]['ci'][0]:.3f}".replace("-", "$-$")
            m[f"Cov{name}{tag}Hi"] = f"{c[k]['ci'][1]:.3f}".replace("-", "$-$")
        m[f"Cov{name}ErrNone"] = f"{c['mean']['none']:.3f}"      # zero-shot TSFM, no covariate
        m[f"Cov{name}ErrFact"] = f"{c['mean']['factual']:.3f}"   # with the video's saliency covariate
        m[f"Cov{name}FactWins"] = str(c["factual_minus_none"]["n_videos"] - c["factual_minus_none"]["n_pos"])
    # latency
    m["LatFusion"] = f"{latency['chronos3_base']['fusion_bs1_ms_p50']:.2f}"
    m["LatCrowd"] = f"{latency['crowd']['online_bs1_ms_p50']:.2f}"
    m["LatCthree"] = f"{latency['chronos3_base']['e2e_online_bs1_ms_p50']:.0f}"
    m["LatCthreePnf"] = f"{latency['chronos3_base']['e2e_online_bs1_ms_p95']:.0f}"
    m["LatCtwo"] = f"{latency['chronos2']['e2e_online_bs1_ms_p50']:.0f}"
    m["LatCtwoPnf"] = f"{latency['chronos2']['e2e_online_bs1_ms_p95']:.0f}"
    m["LatGpu"] = latency["chronos3_base"]["s1_gpu_name"]
    lines = ["% Generated by scripts/make_paper_assets.py; do not edit. One macro per number quoted in the text."]
    for k, v in m.items():
        if not k.isalpha():
            raise ValueError(f"macro name must be letters only: {k}")
        lines.append(f"\\newcommand{{\\N{k}}}{{{v}}}")
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Tile-based streaming simulation (stored predictions only; see EXPERIMENTS.md)
# ---------------------------------------------------------------------------
TILE_NAME = {"static": "static", "zs_c3": "chronos3_zeroshot", "crowd": "cub360_style",
             "lstm": "pos_lstm", "transformer": "pos_transformer", "track": "track_pytorch",
             "track_fair": "track_pytorch_fair", "mansy": "mansy_mtio",
             "ours_c2": "nblend_ugate_chronos2", MAIN: "nblend_ugate_chronos3",
             "oracle": "oracle_gt", "uniform": "uniform_all_tiles"}
TILE_RUNS = ("exp_b4_tile_sim/test_frozen", "exp_b4_tile_sim/test_frozen_mansy_b4")
REGIME = "macro_3lte"


def tile_stats(root: Path) -> dict:
    """QoE and viewport bitrate (mean over 3 LTE regimes) and video-clustered bootstrap vs ours."""
    inv = {v: k for k, v in TILE_NAME.items()}
    rows: dict = {}
    boots: dict = {}
    for run in TILE_RUNS:
        d = root / run
        for line in (d / "metrics.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["bw_regime"] != REGIME or r["method"] not in inv:
                continue
            key = (r["dataset"], inv[r["method"]])
            if key in rows and rows[key]["qoe_score"] != r["qoe_score"]:
                raise ValueError(f"conflicting tile rows for {key}")
            rows[key] = {k: r[k] for k in ("qoe_score", "vp_bitrate_mbps", "bw_waste_upgrade", "stall_ratio", "n_traces")}
            rows[key]["source"] = f"{run}/metrics.jsonl"
        b = json.loads((d / "bootstrap_vs_main_xu.json").read_text())
        assert b["bootstrap"] == {"n_boot": 4000, "seed": 42, "clustering": "video"}, b["bootstrap"]
        assert b["main_method"] == TILE_NAME[MAIN]
        for meth, mets in b["comparisons"][REGIME].items():
            if meth in inv:
                q = mets["qoe_score"]
                boots[inv[meth]] = {"gap": -q["delta_method_minus_main"],          # ours - method
                                    "gap_ci": [-q["ci95_method_minus_main"][1], -q["ci95_method_minus_main"][0]],
                                    "ours_wins": q["wins_videos_method_lt_main"], "n_videos": q["n_videos"],
                                    "source": f"{run}/bootstrap_vs_main_xu.json"}
    out = {"regime": REGIME, "datasets": {}}
    for (ds, m), r in rows.items():
        out["datasets"].setdefault(ds, {})[m] = {**r, **({"boot": boots[m]} if ds == HELDOUT and m in boots else {})}
    return out


# ---------------------------------------------------------------------------
# Tables (tabular bodies only; captions live in the paper)
# ---------------------------------------------------------------------------
def _f(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def _gap(x: float, ci, nd: int = 3, compact: bool = False) -> str:
    def s(v: float) -> str:
        t = f"{v:+.{nd}f}"
        if compact:
            t = t.replace("+0.", "+.").replace("-0.", "-.")
        return t.replace("-", "$-$")
    sep = "," if compact else ", "
    return f"{s(x)} [{s(ci[0])}{sep}{s(ci[1])}]"


def _bold_best(vals: dict[str, float], lower: bool, nd: int = 3) -> set[str]:
    """Rows whose displayed (rounded) value is the best; ties are all bold."""
    shown = {k: round(v, nd) for k, v in vals.items()}
    best = min(shown.values()) if lower else max(shown.values())
    return {k for k, v in shown.items() if v == best}


TRAINED = {"static": "no", "zs_c3": "no", "crowd": "no", "lstm": "yes", "transformer": "yes",
           "track": "yes", "track_fair": "yes", "mansy": "yes", "ours_c2": "no", MAIN: "no"}


def write_main_table(stats: dict, tile: dict, path: Path) -> None:
    X, D, F = (stats["datasets"][d]["methods"] for d in DATASETS)
    tX, tD, tF = (tile["datasets"][d] for d in DATASETS)
    rows = MAIN_TABLE
    cols = {
        "x_all": ({m: X[m]["mean_all"] for m in rows}, True),
        "x_1s": ({m: X[m]["1s"] for m in rows}, True),
        "x_5s": ({m: X[m]["5s"] for m in rows}, True),
        "x_qoe": ({m: tX[m]["qoe_score"] for m in rows}, False),
        "d_all": ({m: D[m]["mean_all"] for m in rows}, True),
        "d_qoe": ({m: tD[m]["qoe_score"] for m in rows if m in tD}, False),
        "f_all": ({m: F[m]["mean_all"] for m in rows}, True),
        "f_qoe": ({m: tF[m]["qoe_score"] for m in rows if m in tF}, False),
    }
    best = {c: _bold_best(v, lower, 2 if c.endswith("qoe") else 3) for c, (v, lower) in cols.items()}

    def cell(c: str, m: str, nd: int) -> str:
        v = cols[c][0].get(m)
        if v is None:
            return "--"
        s = _f(v, nd)
        return f"\\textbf{{{s}}}" if m in best[c] else s

    nX = stats["datasets"][HELDOUT]["n_videos"]
    lines = [
        "% Generated by scripts/make_paper_assets.py from stored test predictions; do not edit.",
        "% Errors: orthodromic distance (rad), mean over 25 horizons (0.2-5 s), averaged per video then across videos.",
        "% Gaps: video-clustered bootstrap (B=4000, seed 42) on PVS-HM; positive = ours better.",
        "% QoE: tile streaming simulation, mean over three LTE bandwidth regimes.",
        "\\begin{tabular}{@{}llccccccccccc@{}}",
        "\\toprule",
        " & & \\multicolumn{7}{c}{PVS-HM (held out)} & \\multicolumn{2}{c}{David} & \\multicolumn{2}{c}{Fan} \\\\",
        "\\cmidrule(lr){3-9}\\cmidrule(lr){10-11}\\cmidrule(lr){12-13}",
        "Method & Train & Err$\\downarrow$ & 1\\,s & 5\\,s & Err gap [95\\% CI] & Wins & QoE$\\uparrow$ & QoE gap [95\\% CI]"
        " & Err$\\downarrow$ & QoE$\\uparrow$ & Err$\\downarrow$ & QoE$\\uparrow$ \\\\",
        "\\midrule",
    ]
    for m in rows:
        if m == "ours_c2":
            lines.append("\\midrule")
        if m == MAIN:
            gap_e, wins, gap_q = "--", "--", "--"
        else:
            gap_e = _gap(X[m]["delta_vs_main"], X[m]["delta_ci"])
            wins = f"{X[m]['main_wins_videos']}/{nX}"
            b = tX[m].get("boot")
            gap_q = _gap(b["gap"], b["gap_ci"], 2) if b else "--"
        lines.append(" & ".join([
            METHODS[m].label, TRAINED[m], cell("x_all", m, 3), cell("x_1s", m, 3), cell("x_5s", m, 3),
            gap_e, wins, cell("x_qoe", m, 2), gap_q,
            cell("d_all", m, 3), cell("d_qoe", m, 2), cell("f_all", m, 3), cell("f_qoe", m, 2)]) + " \\\\")
    lines.append("\\midrule")
    for m, label in (("uniform", "All tiles, one quality"), ("oracle", "Oracle viewport")):
        lines.append(" & ".join([label, "--", "--", "--", "--", "--", "--", _f(tX[m]["qoe_score"], 2), "--",
                                 "--", _f(tD[m]["qoe_score"], 2), "--", _f(tF[m]["qoe_score"], 2)]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path.write_text("\n".join(lines))


def write_ablation_table(stats: dict, path: Path) -> None:
    X, D, F = (stats["datasets"][d]["methods"] for d in DATASETS)
    nX = stats["datasets"][HELDOUT]["n_videos"]
    rows = [MAIN, *ABLATIONS]
    best = {k: _bold_best({m: T[m]["mean_all"] for m in rows}, True) for k, T in (("x", X), ("d", D), ("f", F))}

    def e(k: str, T: dict, m: str) -> str:
        s = _f(T[m]["mean_all"])
        return f"\\textbf{{{s}}}" if m in best[k] else s

    lines = [
        "% Generated by scripts/make_paper_assets.py from stored test predictions; do not edit.",
        "% Err: orthodromic distance (rad), mean over 25 horizons, video macro. Gap: video-clustered bootstrap",
        "% (B=4000, seed 42) on PVS-HM, positive = full method better. Bold: lowest displayed error per column.",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        " & \\multicolumn{3}{c}{PVS-HM (held out)} & David & Fan \\\\",
        "\\cmidrule(lr){2-4}",
        "Variant & Err$\\downarrow$ & Gap [95\\% CI] & Wins & Err$\\downarrow$ & Err$\\downarrow$ \\\\",
        "\\midrule",
        f"Full method & {e('x', X, MAIN)} & -- & -- & {e('d', D, MAIN)} & {e('f', F, MAIN)} \\\\",
        "\\midrule",
    ]
    for m in ABLATIONS:
        lines.append(f"{METHODS[m].label} & {e('x', X, m)} & {_gap(X[m]['delta_vs_main'], X[m]['delta_ci'], compact=True)}"
                     f" & {X[m]['main_wins_videos']}/{nX} & {e('d', D, m)} & {e('f', F, m)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from vpf import plot_utils as pu
    pu.use_style()
    return plt, pu


def _ds_style(pu, ds: str) -> tuple[str, str]:
    """Dataset colours stay clear of the method colours (blue TSFM, orange crowd, red ours)."""
    return {"xu_pami18": (pu.INK, "o"), "david_mmsys18": (pu.CYCLE[2], "s"),
            "fan_nossdav17": (pu.CYCLE[3], "^")}[ds]


def fig_gap_vs_horizon(stats: dict, xo: dict, path: Path) -> None:
    """Gap to ours per horizon on PVS-HM: every baseline stays above zero."""
    plt, pu = _plt()
    X = stats["datasets"][HELDOUT]["methods"]
    hz = np.asarray(stats["datasets"][HELDOUT]["horizons_sec"])
    fig, ax = plt.subplots(figsize=pu.figsize("ieee", aspect=0.47))
    spec = [("zs_c3", pu.CYCLE[0], "-", "o", True), ("crowd", pu.CYCLE[1], "-", "s", True),
            ("transformer", pu.CYCLE[2], "--", None, False), ("mansy", pu.CYCLE[3], "-.", None, False),
            ("track_fair", pu.GRAYS[0], ":", None, False)]
    for m, col, ls, mk, band in spec:
        r = X[m]
        y = np.asarray(r["delta_curve"])
        if band:
            ax.fill_between(hz, r["delta_curve_lo"], r["delta_curve_hi"], color=col, alpha=0.18, lw=0)
        ax.plot(hz, y, color=col, ls=ls, marker=mk, ms=2.5, markevery=2, lw=1.2, label=METHODS[m].label)
    ax.axhline(0, color=pu.OURS, lw=1.4, label="Ours (Chronos-3)")
    ax.set_xlim(0, 5.05)
    ax.set_xlabel("Prediction horizon (s)")
    ax.set_ylabel("Error minus ours (rad)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handlelength=2.2,
              columnspacing=1.0, fontsize=6.5)
    pu.savefig(fig, path)
    plt.close(fig)


def fig_motivation(stats: dict, ts: dict, xo: dict, path: Path) -> None:
    """(a) motion-only, crowd-only and fused error on PVS-HM; (b) per-video crossover;
    (c) head-velocity memory; (d) calibrated base weight of the TSFM."""
    plt, pu = _plt()
    fig, axes = plt.subplots(1, 4, figsize=pu.figsize("ieee-full", aspect=0.22),
                             gridspec_kw={"width_ratios": [1.12, 1.0, 0.92, 0.92]})
    a, b, c, d = axes
    # (a) PVS-HM test error by horizon
    X = stats["datasets"][HELDOUT]["methods"]
    hz = np.asarray(stats["datasets"][HELDOUT]["horizons_sec"])
    for m, col, lw, lab in (("zs_c3", pu.CYCLE[0], 1.1, "Motion only"),
                            ("crowd", pu.CYCLE[1], 1.1, "Crowd only"),
                            (MAIN, pu.OURS, 1.6, "Fused (ours)")):
        a.plot(hz, X[m]["curve"], color=col, lw=lw, label=lab, zorder=3 if m == MAIN else 2)
    xc = xo[HELDOUT]["pooled"]
    a.axvline(xc, color=pu.MUTED, lw=0.7, ls=(0, (2, 2)))
    a.text(xc + 0.1, 0.05, f"motion and crowd\ncross at {xc:.1f} s", fontsize=6.2, color=pu.MUTED, va="bottom")
    a.set_xlim(0, 5.05)
    a.set_ylim(0, None)
    a.set_xlabel("Prediction horizon (s)")
    a.set_ylabel("Error (rad)")
    a.set_title("(a) Error on PVS-HM", loc="left")
    a.legend(frameon=False, loc="upper left", fontsize=6.2, handlelength=1.6)
    # (b) per-video crossover on the test videos of each dataset
    never_x = 6.2
    rng = np.random.default_rng(0)
    for row, ds in enumerate(DATASETS):
        col, mk = _ds_style(pu, ds)
        vals = list(xo[ds]["per_video"].values())
        xs = np.array([never_x if v is None else v for v in vals])
        ys = row + rng.uniform(-0.18, 0.18, size=len(xs))
        never = np.array([v is None for v in vals])
        b.scatter(xs[~never], ys[~never], s=9, color=col, marker=mk, lw=0, zorder=3)
        b.scatter(xs[never], ys[never], s=9, facecolors="none", edgecolors=col, marker=mk, lw=0.7, zorder=3)
        b.plot([xo[ds]["pooled"]] * 2, [row - 0.32, row + 0.32], color=pu.OURS, lw=1.2, zorder=4)
    b.set_yticks(range(len(DATASETS)), [DS_LABEL[ds] for ds in DATASETS])
    b.set_ylim(len(DATASETS) - 0.5, -0.5)
    b.set_xticks([0, 1, 2, 3, 4, 5, never_x], ["0", "1", "2", "3", "4", "5", "none"])
    b.set_xlim(0, never_x + 0.5)
    b.grid(axis="x")
    b.grid(axis="y", visible=False)
    b.set_xlabel("Horizon where crowd wins (s)")
    b.set_title("(b) Crossover per video", loc="left")
    # (c) head-velocity autocorrelation and (d) base weight
    for ds in DATASETS:
        col, mk = _ds_style(pu, ds)
        t = ts[ds]
        lag = np.asarray(t["acf_lag_sec"])
        keep = lag <= 2.0
        c.plot(lag[keep], np.asarray(t["acf"])[keep], color=col, marker=mk, ms=2.3, lw=1.0, label=DS_LABEL[ds])
        d.plot(t["w_horizons_sec"], t["w_motion"], color=col, marker=mk, ms=2.3, lw=1.0, label=DS_LABEL[ds])
    c.axhline(1 / np.e, color=pu.MUTED, lw=0.7, ls=(0, (2, 2)))
    c.text(2.0, 1 / np.e + 0.03, "1/e", fontsize=6.2, color=pu.MUTED, ha="right")
    c.set_xlabel("Lag (s)")
    c.set_ylabel("Velocity autocorrelation")
    c.set_title("(c) Motion memory", loc="left")
    c.legend(frameon=False, loc="upper right", fontsize=6.2, handlelength=1.4)
    d.axhline(0.5, color=pu.MUTED, lw=0.7, ls=(0, (2, 2)))
    d.set_xlabel("Prediction horizon (s)")
    d.set_ylabel("TSFM base weight $w_h$")
    d.set_title("(d) Calibrated weight", loc="left")
    d.set_ylim(-0.03, 1.03)
    pu.savefig(fig, path)
    plt.close(fig)


def write_pipeline_coords(ts: dict, path: Path) -> None:
    """Base-weight curve of the held-out dataset, drawn inside the TikZ pipeline figure."""
    w = ts[HELDOUT]["w_motion"]
    hz = ts[HELDOUT]["w_horizons_sec"]
    pts = " ".join(f"({h:.1f},{v:.2f})" for h, v in zip(hz, w))
    path.write_text("% Generated by scripts/make_paper_assets.py from exp_b3_neighbor_blend/val_cal_gt/frozen_spec.json\n"
                    "% (Chronos-3, PVS-HM): calibrated base weight w_h of the TSFM per horizon (s).\n"
                    f"\\newcommand{{\\WhCoords}}{{{pts}}}\n")


if __name__ == "__main__":
    main()
