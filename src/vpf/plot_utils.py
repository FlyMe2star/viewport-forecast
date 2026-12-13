"""plot_utils.py -- shared plotting helpers for paper figures.

Drawing only: every function takes arrays/dicts that the project's
``scripts/make_figures.py`` has already read from result files. Nothing here
loads data, computes results, or contains numbers.

Conventions (see figure_guide.md):
  * sizes come from ``figsize(template, frac, aspect)``; save at final size,
    include in LaTeX at the same width (no rescaling), so font sizes are real;
  * slot 1 red is reserved for "ours" (the proposed fix / the audited quantity);
  * baselines use the fixed categorical order, or neutral grays in emphasis mode;
  * "before vs after" a fix: same color, dashed + hollow marker for "before";
  * one y-scale per axes (no twin axes); legend always present for >= 2 series;
  * ``savefig`` writes a vector PDF and refuses any text below 6 pt.

Quick start::

    import plot_utils as pu
    pu.use_style()
    fig, axes = pu.compare_panels(panels, ours="Fix", template="lncs", aspect=0.35,
                                  xlabel="Layer", ylabel="Effect ratio")
    pu.savefig(fig, out_dir / "fig3_restoration.pdf")
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

STYLE_PATH = Path(__file__).resolve().with_name("paper.mplstyle")

# ---------------------------------------------------------------------------
# Sizes (inches). LNCS: 12.2 cm text width. AISTATS 2027 (aistats2027.sty):
# \textwidth 6.75in, \columnsep 0.25in, two columns -> \columnwidth 3.25in.
# ---------------------------------------------------------------------------
TEMPLATES = {
    "lncs": 4.8,            # LNCS \textwidth (single column)
    "aistats": 3.25,        # AISTATS \columnwidth
    "aistats-col": 3.25,    # alias
    "aistats-full": 6.75,   # AISTATS \textwidth (figure*)
    "ieee": 3.49,           # IEEE SPS ieeeconf.cls v1.1 \columnwidth (ICME 2027)
    "ieee-full": 7.14,      # IEEE SPS ieeeconf.cls v1.1 \textwidth (figure*)
}
MIN_FONT_PT = 6.0

# ---------------------------------------------------------------------------
# Colors. Categorical order validated with the dataviz palette checker
# (all pairs: CVD dE >= 8, normal-vision dE >= 15). Orange is < 3:1 against
# white, so it is always paired with a marker / direct label.
# ---------------------------------------------------------------------------
OURS = "#C8362E"                       # red: ours / fixed model / key quantity
CYCLE = ["#1F63B5", "#E59A1E", "#2BA383", "#B576CC"]   # baselines, fixed order
GRAYS = ["#7A7A7A", "#A6A6A6", "#5C5C5C", "#C4C4C4"]   # emphasis mode baselines
INK = "#222222"
MUTED = "#6B6B6B"
TRUTH = "#1F63B5"                      # ground truth / observed (blue)
PRED = OURS                            # forecast (red)
REGION = "#F7E3E1"                     # light red highlight band
REGION_ALT = "#DCE6F2"                 # light blue highlight band
_LABEL_BOX = dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85)
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
LINESTYLES = ["-", "--", "-.", ":"]
# single-hue sequential maps, so a concept's colormap can match its line color
SEQ_CMAPS = {"blue": "Blues", "red": "Reds", "green": "Greens",
             "purple": "Purples", "orange": "Oranges", "gray": "Greys"}
DIV_CMAP = "RdBu_r"                    # diverging, neutral (white) midpoint


def use_style() -> None:
    """Activate paper.mplstyle."""
    plt.style.use(str(STYLE_PATH))


def figsize(template: str = "lncs", frac: float = 1.0, aspect: float = 0.6) -> tuple[float, float]:
    """(width, height) in inches.

    template: "lncs" (4.8in), "aistats" (column, 3.25in), "aistats-full" (6.75in),
              "ieee" (column, 3.49in), "ieee-full" (7.14in); ieeeconf.cls v1.1.
    frac:     fraction of that width (e.g. 0.48 for two side-by-side figures).
    aspect:   height / width.
    """
    if template not in TEMPLATES:
        raise ValueError(f"unknown template {template!r}; choose from {sorted(TEMPLATES)}")
    w = TEMPLATES[template] * frac
    return (w, w * aspect)


# ---------------------------------------------------------------------------
# Styles per method
# ---------------------------------------------------------------------------
def method_styles(methods: Sequence[str], ours: str | Iterable[str] | None = None,
                  emphasis: bool = False,
                  pairs: Mapping[str, str] | None = None) -> dict[str, dict]:
    """Map method name -> matplotlib kwargs.

    methods:  all method names, in a FIXED order (reuse the same order in every
              figure so a method keeps its color -- color follows the entity).
    ours:     name(s) drawn in red, thicker, on top.
    emphasis: True -> every non-ours method is gray (highlight-one style).
    pairs:    {after_name: before_name}; "before" reuses the color of "after",
              dashed with hollow markers (iTransformer Fig 6 convention).
    """
    ours_set = {ours} if isinstance(ours, str) else set(ours or [])
    pairs = dict(pairs or {})
    befores = set(pairs.values())
    styles: dict[str, dict] = {}
    k = 0
    for m in methods:
        if m in befores:
            continue
        if m in ours_set:
            styles[m] = dict(color=OURS, lw=1.8, marker="o", ls="-", zorder=4)
        else:
            if emphasis or k >= len(CYCLE):
                color = GRAYS[k % len(GRAYS)]
            else:
                color = CYCLE[k]
            styles[m] = dict(color=color, lw=1.1, marker=MARKERS[(k + 1) % len(MARKERS)],
                             ls=LINESTYLES[k // len(CYCLE)] if not emphasis else "-", zorder=3)
            k += 1
    for after, before in pairs.items():
        base = styles.get(after, dict(color=GRAYS[0], lw=1.1, marker="o", zorder=3))
        styles[before] = dict(color=base["color"], lw=max(base["lw"] - 0.3, 0.9), marker=base["marker"],
                              ls="--", mfc="white", zorder=base["zorder"] - 1)
    return styles


def _plot_series(ax, x, y, err, st, label):
    kw = dict(st)
    mfc = kw.pop("mfc", None)
    line, = ax.plot(x, y, label=label, markerfacecolor=mfc or kw["color"],
                    markeredgecolor=kw["color"], **kw)
    if err is not None:
        err = np.asarray(err)
        lo, hi = (y - err, y + err) if err.ndim == 1 else (err[0], err[1])
        ax.fill_between(x, lo, hi, color=kw["color"], alpha=0.15, lw=0, zorder=kw.get("zorder", 3) - 1)
    return line


# ---------------------------------------------------------------------------
# 1. Multi-panel comparison (small multiples)
# ---------------------------------------------------------------------------
def compare_panels(panels: Mapping[str, Mapping[str, tuple]], *,
                   methods: Sequence[str] | None = None, ours=None, emphasis: bool = False,
                   pairs: Mapping[str, str] | None = None,
                   xlabel: str = "", ylabel: str = "", template: str = "lncs",
                   frac: float = 1.0, aspect: float = 0.32, ncols: int | None = None,
                   sharey: bool = False, logx: bool = False, logy: bool = False,
                   vlines: Mapping[str, Sequence[tuple[float, str]]] | None = None,
                   better: str | None = None, legend_ncol: int | None = None):
    """Small multiples, one panel per dataset/model, shared legend on top.

    panels: {panel_title: {method: (x, y) | (x, y, err)}}; err is +-1 array or
            a (2, n) array of [lower, upper] bounds (drawn as a light band).
    vlines: {panel_title: [(x, "label"), ...]} -- thresholds drawn as thin gray
            lines with the label written on the line (StreamingLLM Fig 3).
    better: "lower" / "higher" -> appended to the y label as "(lower is better)".
    """
    titles = list(panels)
    n = len(titles)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    w, h = figsize(template, frac, aspect)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h * nrows), sharey=sharey, squeeze=False)
    if methods is None:
        methods = list(dict.fromkeys(m for p in panels.values() for m in p))
    styles = method_styles(methods, ours=ours, emphasis=emphasis, pairs=pairs)
    handles = {}
    for i, title in enumerate(titles):
        ax = axes[i // ncols][i % ncols]
        for m in methods:
            if m not in panels[title]:
                continue
            tup = panels[title][m]
            x, y = np.asarray(tup[0]), np.asarray(tup[1])
            err = tup[2] if len(tup) > 2 else None
            handles[m] = _plot_series(ax, x, y, err, styles[m], m)
        for xv, lab in (vlines or {}).get(title, []):
            ax.axvline(xv, color=MUTED, lw=0.7, zorder=1)
            ax.annotate(lab, (xv, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -2),
                        textcoords="offset points", rotation=90, va="top", ha="left",
                        fontsize=6.5, color=MUTED, bbox=_LABEL_BOX)
        ax.set_title(title)
        if logx:
            ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        if i // ncols == nrows - 1:
            ax.set_xlabel(xlabel)
        if i % ncols == 0:
            ax.set_ylabel(_ylabel(ylabel, better))
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)
    order = [m for m in methods if m in handles]
    fig.legend([handles[m] for m in order], order, loc="outside upper center",
               ncol=legend_ncol or min(len(order), 6))
    return fig, axes


def _ylabel(label: str, better: str | None) -> str:
    if better in ("lower", "higher"):
        return f"{label} ({better} is better)" if label else f"{better} is better"
    return label


# ---------------------------------------------------------------------------
# 2. Heatmaps
# ---------------------------------------------------------------------------
def heatmap(ax, M, *, row_labels: Sequence[str] | None = None,
            col_labels: Sequence[str] | None = None, kind: str = "seq",
            hue: str = "blue", vmin=None, vmax=None, center: float = 0.0,
            cbar: bool = True, cbar_label: str = "",
            boxes: Sequence[tuple] = (), values: bool = False, fmt: str = "{:.2f}",
            xlabel: str = "", ylabel: str = ""):
    """Heatmap in the ROME causal-trace style.

    kind="seq": single-hue light->dark map (hue: blue/red/green/purple/orange/gray);
                use for non-negative magnitudes; pick the hue of the concept.
    kind="div": RdBu_r centered at `center` with a white midpoint; signed values.
    boxes: [(row0, row1, col0, col1, "label"), ...] inclusive cell ranges,
           outlined in dark ink with the label written beside the box.
    values: write each cell value (only for small matrices, <= ~30 cells).
    Returns the image (for a shared colorbar use ``shared_colorbar``).
    """
    M = np.asarray(M, dtype=float)
    if kind == "div":
        lim = np.nanmax(np.abs(M - center)) if vmin is None or vmax is None else None
        norm = TwoSlopeNorm(vcenter=center,
                            vmin=vmin if vmin is not None else center - lim,
                            vmax=vmax if vmax is not None else center + lim)
        im = ax.imshow(M, cmap=DIV_CMAP, norm=norm, aspect="auto")
    else:
        im = ax.imshow(M, cmap=SEQ_CMAPS.get(hue, hue), vmin=vmin, vmax=vmax, aspect="auto")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if row_labels is not None:
        ax.set_yticks(range(len(row_labels)), row_labels)
    if col_labels is not None:
        ax.set_xticks(range(len(col_labels)), col_labels)
    ax.tick_params(length=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for r0, r1, c0, c1, lab in boxes:
        ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0 + 1, r1 - r0 + 1,
                               fill=False, ec=INK, lw=1.0, zorder=5))
        if lab:
            ax.annotate(lab, (c1 + 0.5, (r0 + r1) / 2), xytext=(3, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=7, color=INK, fontweight="bold",
                        annotation_clip=False)
    if values:
        lo, hi = im.get_clim()
        for (r, c), v in np.ndenumerate(M):
            dark = (im.norm(v) > 0.6) if kind == "seq" else abs(im.norm(v) - 0.5) > 0.3
            ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=6,
                    color="white" if dark else INK)
    if cbar:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
        _style_cbar(cb, cbar_label)
    return im


def shared_colorbar(fig, im, axes, label: str = ""):
    """One colorbar for several heatmaps that share vmin/vmax (Time-MoE Fig 4)."""
    cb = fig.colorbar(im, ax=axes, fraction=0.04, pad=0.02)
    _style_cbar(cb, label)
    return cb


def _style_cbar(cb, label):
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, width=0.5)
    if label:
        cb.set_label(label)


# ---------------------------------------------------------------------------
# 3. Line chart with highlighted regions / forecast panel
# ---------------------------------------------------------------------------
def line_with_regions(ax, x, series: Mapping[str, Sequence[float]], *,
                      methods: Sequence[str] | None = None, ours=None, emphasis: bool = False,
                      regions: Sequence[tuple[float, float, str]] = (),
                      region_color: str = REGION,
                      vlines: Sequence[tuple[float, str]] = (),
                      direct_labels: bool = True, markers: bool = False,
                      xlabel: str = "", ylabel: str = "", better: str | None = None,
                      legend: bool = True):
    """Lines with shaded x-ranges labelled in place (e.g. "attenuation zone").

    regions: [(x0, x1, "label"), ...] shaded bands, label written at the top.
    vlines:  [(x, "label"), ...] thin lines with on-line labels.
    direct_labels: write each series name at its right end (<= 4 series).
    """
    methods = list(methods or series)
    styles = method_styles(methods, ours=ours, emphasis=emphasis)
    for x0, x1, lab in regions:
        ax.axvspan(x0, x1, color=region_color, lw=0, zorder=0)
        if lab:
            ax.annotate(lab, ((x0 + x1) / 2, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, -2), textcoords="offset points", ha="center", va="top",
                        fontsize=7, color=INK)
    for xv, lab in vlines:
        ax.axvline(xv, color=MUTED, lw=0.7, zorder=1)
        ax.annotate(lab, (xv, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -2),
                    textcoords="offset points", rotation=90, va="top", ha="left",
                    fontsize=6.5, color=MUTED, bbox=_LABEL_BOX)
    x = np.asarray(x)
    for m in methods:
        st = dict(styles[m])
        if not markers:
            st["marker"] = None
        _plot_series(ax, x, np.asarray(series[m]), None, st, m)
        if direct_labels and len(methods) <= 4:
            y_end = np.asarray(series[m])[-1]
            ax.annotate(m, (x[-1], y_end), xytext=(3, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=7, color=INK, annotation_clip=False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(_ylabel(ylabel, better))
    if legend and len(methods) >= 2:
        ax.legend(loc="best")
    return ax


def forecast(ax, t_context, y_context, t_future, y_true, median=None, lower=None, upper=None, *,
             label_pred: str = "Forecast (median)", interval_label: str = "80% interval",
             xlabel: str = "", ylabel: str = "", legend: bool = True):
    """Chronos-style forecast panel: truth blue, forecast red, interval light red,
    thin vertical line at the forecast origin."""
    ax.plot(t_context, y_context, color=TRUTH, lw=1.0, label="Ground truth")
    ax.plot(t_future, y_true, color=TRUTH, lw=1.0)
    if lower is not None and upper is not None:
        ax.fill_between(t_future, lower, upper, color=PRED, alpha=0.2, lw=0, label=interval_label)
    if median is not None:
        ax.plot(t_future, median, color=PRED, lw=1.3, label=label_pred)
    ax.axvline(np.asarray(t_future)[0], color=MUTED, lw=0.6, zorder=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if legend:
        ax.legend(loc="upper left", ncol=3)
    return ax


# ---------------------------------------------------------------------------
# 4. Bars with the best one marked automatically
# ---------------------------------------------------------------------------
def bar_best(ax, values: Mapping[str, float | tuple[float, float]], *, ours=None,
             better: str = "lower", sort: bool = True, horizontal: bool = True,
             annotate: str = "all", fmt: str = "{:.3f}", xlabel: str = "", ylabel: str = "",
             emphasis_gray: bool = True):
    """Ranked bars (Chronos / Sundial / Moirai style).

    values:   {name: value} or {name: (value, err)}.
    ours:     name(s) drawn in red; everything else gray (emphasis_gray) or blue.
    better:   "lower" or "higher"; the best bar gets a bold value label and a
              dark outline, regardless of whether it is ours.
    annotate: "all" (ranking charts that stand in for a table), "best", "none".
    """
    ours_set = {ours} if isinstance(ours, str) else set(ours or [])
    names = list(values)
    vals = np.array([v[0] if isinstance(v, tuple) else v for v in values.values()], float)
    errs = np.array([v[1] if isinstance(v, tuple) else np.nan for v in values.values()], float)
    order = np.argsort(vals if better == "lower" else -vals) if sort else np.arange(len(vals))
    names = [names[i] for i in order]
    vals, errs = vals[order], errs[order]
    best = int(np.nanargmin(vals) if better == "lower" else np.nanargmax(vals))
    base = GRAYS[1] if emphasis_gray else CYCLE[0]
    colors = [OURS if n in ours_set else base for n in names]
    pos = np.arange(len(names))
    kw = dict(color=colors, zorder=3)
    if horizontal:
        bars = ax.barh(pos, vals, height=0.68, xerr=None if np.all(np.isnan(errs)) else errs,
                       error_kw=dict(lw=0.6, capsize=1.5, ecolor=INK), **kw)
        ax.set_yticks(pos, names)
        ax.invert_yaxis()                      # best on top
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_xlabel(_ylabel(xlabel, better))
    else:
        bars = ax.bar(pos, vals, width=0.68, yerr=None if np.all(np.isnan(errs)) else errs,
                      error_kw=dict(lw=0.6, capsize=1.5, ecolor=INK), **kw)
        ax.set_xticks(pos, names, rotation=30, ha="right")
        ax.set_ylabel(_ylabel(ylabel, better))
    bars[best].set_edgecolor(INK)
    bars[best].set_linewidth(0.9)
    for i, (b, v) in enumerate(zip(bars, vals)):
        if annotate == "none" or (annotate == "best" and i != best and names[i] not in ours_set):
            continue
        weight = "bold" if i == best else "normal"
        e = 0.0 if np.isnan(errs[i]) else errs[i]      # start the label past the error bar
        if horizontal:
            ax.annotate(fmt.format(v), (b.get_width() + e, b.get_y() + b.get_height() / 2),
                        xytext=(2, 0), textcoords="offset points", va="center", ha="left",
                        fontsize=6.5, fontweight=weight, color=INK)
        else:
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height() + e),
                        xytext=(0, 1.5), textcoords="offset points", va="bottom", ha="center",
                        fontsize=6.5, fontweight=weight, color=INK)
    for lab in (ax.get_yticklabels() if horizontal else ax.get_xticklabels()):
        if lab.get_text() in ours_set:
            lab.set_fontweight("bold")
    return bars


def grouped_bars(ax, groups: Mapping[str, Mapping[str, float]], *, methods: Sequence[str] | None = None,
                 ours=None, pairs: Mapping[str, str] | None = None, better: str = "lower",
                 annotate_best: bool = True, fmt: str = "{:.2f}", ylabel: str = "",
                 legend: bool = True):
    """Grouped vertical bars (one group per dataset); the best bar in each
    group gets a bold value label. With pairs={after: before}, "before" is
    drawn as a hatched light bar of the same color (StreamingLLM Fig 10 idea)."""
    gnames = list(groups)
    if methods is None:
        methods = list(dict.fromkeys(m for g in groups.values() for m in g))
    styles = method_styles(methods, ours=ours, pairs=pairs)
    befores = set((pairs or {}).values())
    width = 0.8 / len(methods)
    for k, m in enumerate(methods):
        xs = np.arange(len(gnames)) - 0.4 + width * (k + 0.5)
        ys = [groups[g].get(m, np.nan) for g in gnames]
        st = styles[m]
        if m in befores:
            ax.bar(xs, ys, width * 0.92, color="white", edgecolor=st["color"], hatch="////",
                   lw=0.6, label=m, zorder=3)
        else:
            ax.bar(xs, ys, width * 0.92, color=st["color"], label=m, zorder=3)
    if annotate_best:
        for gi, g in enumerate(gnames):
            vals = {m: groups[g][m] for m in methods if m in groups[g]}
            bm = min(vals, key=vals.get) if better == "lower" else max(vals, key=vals.get)
            k = methods.index(bm)
            x = gi - 0.4 + width * (k + 0.5)
            ax.annotate(fmt.format(vals[bm]), (x, vals[bm]), xytext=(0, 1.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=INK)
    ax.set_xticks(range(len(gnames)), gnames)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(_ylabel(ylabel, better))
    if legend:
        ax.legend(loc="upper left", ncol=min(len(methods), 4))
    return ax


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------
def panel_labels(axes, start: str = "a", loc=(-0.02, 1.02), fmt: str = "({})"):
    """Write (a), (b), ... in bold at the top-left of each visible axes."""
    axs = [a for a in np.ravel(axes) if a.get_visible()]
    for i, ax in enumerate(axs):
        ax.text(*loc, fmt.format(chr(ord(start) + i)), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, fontweight="bold", color=INK)


def callout(ax, text: str, xy, xytext, **kw):
    """Arrow + text written on the plot (Autoformer Fig 6 'Daily Period')."""
    return ax.annotate(text, xy=xy, xytext=xytext, textcoords=kw.pop("textcoords", "data"),
                       fontsize=kw.pop("fontsize", 7), color=kw.pop("color", INK),
                       arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, shrinkA=1, shrinkB=1),
                       **kw)


def corner_note(fig, text: str, fontsize: float = 6.5):
    """Small gray italic note at the bottom-right of the figure. Implemented as a
    right-aligned supxlabel so constrained layout reserves its own row (it never
    overlaps tick labels or a top legend). Do not combine with fig.supxlabel."""
    return fig.supxlabel(text, x=0.995, ha="right", fontsize=fontsize, color=MUTED,
                         style="italic")


# ---------------------------------------------------------------------------
# Saving with checks
# ---------------------------------------------------------------------------
def check_fonts(fig, min_pt: float = MIN_FONT_PT) -> list[tuple[str, float]]:
    """Return [(text, size)] for visible text smaller than min_pt."""
    fig.canvas.draw()
    bad = []
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < min_pt - 1e-6:
            bad.append((t.get_text()[:40], round(t.get_fontsize(), 2)))
    return bad


def check_twin_axes(fig) -> bool:
    """True if some axes has its y label/ticks on the right (a dual-axis chart)."""
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>":
            continue
        if ax.yaxis.get_ticks_position() == "right" and ax.get_ylabel():
            return True
    return False


def savefig(fig, path, *, png: bool = True, png_dpi: int = 200, min_pt: float = MIN_FONT_PT,
            strict: bool = True) -> list[Path]:
    """Save a vector PDF (+ optional PNG preview next to it).

    Refuses (strict=True) or warns if any text is below ``min_pt`` points or if
    the figure contains a dual-axis chart. Do not pass bbox_inches='tight':
    figures are saved at their exact template width.
    """
    path = Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    problems = []
    bad = check_fonts(fig, min_pt)
    if bad:
        problems.append(f"text below {min_pt} pt: {bad[:5]}")
    if check_twin_axes(fig):
        problems.append("dual y-axis detected: use two panels or a common index instead")
    if problems:
        msg = "; ".join(problems)
        if strict:
            raise ValueError(msg)
        print("WARNING:", msg)
    fig.savefig(path)
    out = [path]
    if png:
        p = path.with_suffix(".png")
        fig.savefig(p, dpi=png_dpi)
        out.append(p)
    return out
