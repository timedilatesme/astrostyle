"""Aspect-locked figure builders and shared layout helpers for astrophysics plots.

Every `fig_*` builder inherits the project style set by `apply_style()`. Pass
`frame_weight`, `text_scale`, `context`, `usetex` or `palette` to override it
for one figure; any other keyword arguments go to `plt.subplots`/`plt.figure`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from importlib.util import find_spec

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
from matplotlib.patches import Ellipse
from matplotlib.ticker import FuncFormatter, MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

from .core import DOUBLE_COL, PALETTES, SINGLE_COL, figure_style
from .polish import style_wcs_coords


def _attach_colorbar_axes(fig, ax, pad: float, width: float) -> mpl.axes.Axes:
    """Sibling colorbar axes; polish() re-syncs it to ax's post-aspect box (inset_axes clips under tight bbox)."""
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + pad * pos.width, pos.y0, width * pos.width, pos.height])
    cax._is_astro_colorbar = True
    cax._astro_parent_ax = ax
    cax._astro_cbar_pad = pad
    cax._astro_cbar_width = width
    return cax


def _axes_point(ax, frac: tuple[float, float]) -> tuple[float, float]:
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return x0 + frac[0] * (x1 - x0), y0 + frac[1] * (y1 - y0)


def pad_ylim(ax: mpl.axes.Axes, *, top: float = 0.0, bottom: float = 0.0) -> None:
    """Expand visual top/bottom y-limits by fractional span (handles normal and inverted y-axes)."""
    y0, y1 = ax.get_ylim()
    span = y1 - y0
    ax.set_ylim(y0 - bottom * span, y1 + top * span)


def shade_regions(
    ax: mpl.axes.Axes,
    x: np.ndarray,
    mask: np.ndarray,
    *,
    color: str = "#888888",
    alpha: float = 0.15,
    zorder: float = 0,
) -> None:
    """Shade contiguous x-intervals where `mask` is True (e.g., seasonal gaps or masked bands)."""
    flagged = np.asarray(mask, dtype=bool)
    if not np.any(flagged):
        return
    edges = np.diff(np.concatenate([[0], flagged.astype(int), [0]]))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    for s_i, e_i in zip(starts, ends):
        ax.axvspan(x[s_i], x[e_i], color=color, alpha=alpha, lw=0, zorder=zorder)


def clean_stacked_yticks(
    ax: mpl.axes.Axes,
    *,
    nbins: int = 3,
    edge_margin: float = 0.10,
    clip_top: bool = False,
    clip_bottom: bool = False,
    uniform_decimals: bool = True,
) -> None:
    """Place clean y-ticks on zero-gap stacked panels without border-edge collisions."""
    ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins, prune="both"))
    y0, y1 = ax.get_ylim()
    lo, hi = (min(y0, y1), max(y0, y1))
    span = hi - lo
    if span <= 0:
        return
    ticks = [t for t in ax.get_yticks() if lo <= t <= hi]
    inv = y0 > y1
    kept = []
    for t in ticks:
        frac_from_bottom = (hi - t) / span if inv else (t - lo) / span
        frac_from_top = 1.0 - frac_from_bottom
        if clip_bottom and frac_from_bottom < edge_margin:
            continue
        if clip_top and frac_from_top < edge_margin:
            continue
        kept.append(t)
    if len(kept) >= 2:
        ax.set_yticks(kept)
    if uniform_decimals and len(kept) >= 2:
        step = min(abs(b - a) for a, b in zip(kept, kept[1:]))
        if step >= 1.0 and all(abs(t - round(t)) < 1e-6 for t in kept):
            dec = 0
        elif step >= 0.099:
            dec = 1
        elif step >= 0.0099:
            dec = 2
        else:
            dec = None
        if dec is not None:
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda v, _, d=dec: f"{0.0 if abs(v) < 1e-12 else v:.{d}f}".replace("-", "\u2212"))
            )


def legend_box(ax: mpl.axes.Axes, **kwargs):
    """Place a clean legend with subtle translucent white backing so underlying points/lines stay legible."""
    kwargs.setdefault("frameon", True)
    kwargs.setdefault("facecolor", "white")
    kwargs.setdefault("framealpha", 0.88)
    kwargs.setdefault("edgecolor", "none")
    kwargs.setdefault("borderpad", 0.30)
    kwargs.setdefault("handlelength", 1.5)
    kwargs.setdefault("handletextpad", 0.45)
    leg = ax.legend(**kwargs)
    leg.set_zorder(25)
    return leg


def fig_xy(width: float = SINGLE_COL, aspect: float = 0.78, **kwargs):
    """Single panel for curves, SEDs, light curves, scaling relations, scatter/errorbars. Returns (fig, ax)."""
    figure_style(width, kwargs)
    return plt.subplots(figsize=(width, width * aspect), **kwargs)


def fig_residuals(
    width: float = SINGLE_COL,
    aspect: float = 1.05,
    height_ratios: tuple[float, float] = (3.0, 1.05),
    *,
    zero_line: bool = True,
    **kwargs,
):
    """Zero-gap data/model panel over a residual panel. Returns (fig, ax_main, ax_res)."""
    figure_style(width, kwargs)
    fig, (ax_main, ax_res) = plt.subplots(
        2, 1,
        figsize=(width, width * aspect),
        sharex=True,
        gridspec_kw={"height_ratios": height_ratios, "hspace": 0.0},
        layout="none",
        **kwargs,
    )
    ax_main.tick_params(axis="x", labelbottom=False)
    ax_main.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="lower"))
    ax_res.yaxis.set_major_locator(MaxNLocator(nbins=3, prune="upper"))
    if zero_line:
        ax_res.axhline(0.0, color="#444444", lw=mpl.rcParams["axes.linewidth"] * 0.75, ls="--", zorder=0)
    return fig, ax_main, ax_res


def fig_image(
    width: float = SINGLE_COL,
    aspect: float = 1.0,
    *,
    colorbar: bool = True,
    cbar_width: float = 0.055,
    cbar_pad: float = 0.035,
    dark_ticks: bool = False,
    **kwargs,
):
    """
    Square 2D map (image, FITS cutout, density) with a height-matched colorbar.

    Returns (fig, ax, cax), or (fig, ax) when colorbar=False. Ticks turn white
    over dark colormaps unless dark_ticks=True.
    """
    figure_style(width, kwargs)
    fig, ax = plt.subplots(figsize=(width, width * aspect), layout="none", **kwargs)
    ax.set_aspect("equal", adjustable="box")
    ax._auto_tick_contrast = not dark_ticks
    if not colorbar:
        return fig, ax
    return fig, ax, _attach_colorbar_axes(fig, ax, cbar_pad, cbar_width)


def fig_wcs(wcs, width: float = SINGLE_COL, aspect: float = 1.0, *, colorbar: bool = True, cbar_pad: float = 0.03, **kwargs):
    """Astropy WCS sky map with inward RA/Dec ticks. Returns (fig, ax, cax), or (fig, ax) when colorbar=False."""
    try:
        import astropy.visualization.wcsaxes  # noqa: F401
    except ImportError as exc:
        raise ImportError("fig_wcs() requires astropy: pip install 'astrostyle[wcs]'") from exc

    figure_style(width, kwargs)
    fig = plt.figure(figsize=(width * (1.20 if colorbar else 1.0), width * aspect), layout="none", **kwargs)
    ax = fig.add_subplot(111, projection=wcs)
    ax.set_aspect("equal", adjustable="box")
    style_wcs_coords(ax)
    if not colorbar:
        return fig, ax
    return fig, ax, _attach_colorbar_axes(fig, ax, cbar_pad, 0.055)


def fig_grid(
    nrows: int,
    ncols: int,
    width: float | None = None,
    aspect: float | None = None,
    *,
    tight_panels: bool = False,
    **kwargs,
):
    """Multi-panel grid; `tight_panels=True` gives shared zero-gap axes, `False` enforces clear gutters."""
    width = width or (SINGLE_COL if ncols == 1 else DOUBLE_COL)
    aspect = aspect or (0.78 * nrows / ncols)
    is_dense = (nrows >= 3 and ncols >= 2) or ncols >= 3
    figure_style(width, kwargs, text_mult=0.92 if ncols >= 3 else 1.0, dense=is_dense)

    if tight_panels:
        kwargs.setdefault("sharex", True)
        kwargs.setdefault("sharey", True)
        gkw = dict(kwargs.pop("gridspec_kw", {}) or {})
        gkw.setdefault("hspace", 0.0)
        gkw.setdefault("wspace", 0.0)
        kwargs["gridspec_kw"] = gkw
        kwargs["layout"] = "none"

    fig, axes = plt.subplots(nrows, ncols, figsize=(width, width * aspect), **kwargs)
    if tight_panels:
        for ax in np.atleast_1d(axes).flat:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
    return fig, axes


def label_panels(
    axes,
    labels: Sequence[str] | None = None,
    *,
    loc: str = "upper left",
    fmt: str = "({letter})",
    color: str = "#111111",
    fontsize: float | None = None,
    halo: bool = True,
) -> None:
    """Add bold (a), (b), ... labels inside a tick-safe corner with optional translucent white halo."""
    x, y, ha, va = {
        "upper left": (0.045, 0.935, "left", "top"),
        "upper right": (0.955, 0.935, "right", "top"),
        "lower left": (0.045, 0.065, "left", "bottom"),
        "lower right": (0.955, 0.065, "right", "bottom"),
    }[loc]
    flat = list(axes.flat) if hasattr(axes, "flat") else (list(axes) if isinstance(axes, (list, tuple)) else [axes])
    labels = labels or [fmt.format(letter=chr(97 + i)) for i in range(len(flat))]
    fs = fontsize or mpl.rcParams["axes.labelsize"] * 0.94
    bbox = dict(facecolor="white", edgecolor="none", alpha=0.84, pad=1.4) if halo else None
    for ax, lab in zip(flat, labels):
        if ax.get_visible():
            ax.text(
                x, y, lab, transform=ax.transAxes,
                fontsize=fs, fontweight="bold", color=color, ha=ha, va=va,
                bbox=bbox, zorder=20,
            )


def add_summary_box(
    fig: mpl.figure.Figure,
    axes: np.ndarray,
    *,
    title: str,
    lines: Sequence[str],
    fontsize: float | None = None,
    title_sep: float = 8.5,
    line_sep: float = 3.5,
) -> AnchoredOffsetbox:
    """Add an unclipped, left-aligned summary card with a bold title in the upper-right corner triangle."""
    fs = fontsize or mpl.rcParams["legend.fontsize"]
    title_area = TextArea(
        title,
        textprops=dict(fontsize=fs * 1.12, fontweight="bold", color="#111111", family="serif"),
    )
    spec_areas = [
        TextArea(
            line,
            textprops=dict(fontsize=fs, fontweight="normal", color="#222222", family="serif"),
        )
        for line in lines
    ]
    specs_packer = VPacker(children=spec_areas, align="left", pad=0, sep=line_sep)
    packer = VPacker(children=[title_area, specs_packer], align="left", pad=0, sep=title_sep)

    n_dim = axes.shape[0]
    ref_ax = axes[1, -1] if n_dim >= 5 else axes[0, -1]
    pos = ref_ax.get_position()

    overlay = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    overlay.set_axis_off()
    overlay._is_astro_overlay = True

    anchor_y = pos.y1 - (0.015 if n_dim >= 5 else 0.13)
    anchor_x = pos.x1 - 0.005
    box = AnchoredOffsetbox(
        loc="upper right",
        child=packer,
        pad=0.55,
        borderpad=0.0,
        frameon=True,
        bbox_to_anchor=(anchor_x, anchor_y),
        bbox_transform=overlay.transAxes,
    )
    box.patch.set_facecolor("#FAFAFA")
    box.patch.set_edgecolor("#444444")
    box.patch.set_linewidth(max(1.0, mpl.rcParams["axes.linewidth"] * 0.80))
    box.patch.set_boxstyle("round,pad=0.55,rounding_size=0.08")
    overlay.add_artist(box)
    return box


def add_beam(
    ax: mpl.axes.Axes,
    bmaj: float,
    bmin: float,
    bpa: float = 0.0,
    *,
    loc: tuple[float, float] = (0.12, 0.12),
    edgecolor: str = "white",
    facecolor: str = "none",
    hatch: str | None = "////",
    linewidth: float | None = None,
) -> Ellipse:
    """Draw a beam/PSF ellipse (data units) centred at fractional axes position `loc`."""
    ell = Ellipse(
        _axes_point(ax, loc),
        width=bmin,
        height=bmaj,
        angle=-bpa,
        edgecolor=edgecolor,
        facecolor=facecolor,
        hatch=hatch,
        linewidth=linewidth or mpl.rcParams["axes.linewidth"] * 0.85,
        zorder=10,
    )
    ax.add_patch(ell)
    return ell


def add_scalebar(
    ax: mpl.axes.Axes,
    length: float,
    label: str,
    *,
    loc: tuple[float, float] = (0.66, 0.10),
    color: str = "white",
    linewidth: float | None = None,
) -> None:
    """Draw a labelled scale bar of `length` data units starting at fractional axes position `loc`."""
    x0, y0 = _axes_point(ax, loc)
    lw = linewidth or mpl.rcParams["axes.linewidth"] * 1.2
    ax.plot([x0, x0 + length], [y0, y0], color=color, lw=lw, solid_capstyle="butt", zorder=10)
    dy = 0.035 * np.ptp(ax.get_ylim())
    ax.text(
        x0 + 0.5 * length, y0 + dy, label,
        color=color, ha="center", va="bottom",
        fontsize=mpl.rcParams["xtick.labelsize"], fontweight="bold", zorder=10,
    )


def add_inset(
    ax: mpl.axes.Axes,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    *,
    width: str = "38%",
    height: str = "38%",
    loc: str = "upper right",
    connect: bool = True,
    loc1: int = 2,
    loc2: int = 4,
) -> mpl.axes.Axes:
    """Add a zoomed inset showing `xlim` x `ylim`, optionally connected to the zoom region."""
    axins = inset_axes(ax, width=width, height=height, loc=loc, borderpad=0.9)
    axins.set_xlim(*xlim)
    axins.set_ylim(*ylim)
    axins.xaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
    axins.yaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
    axins.tick_params(which="both", direction="in", top=True, right=True, labelsize=mpl.rcParams["xtick.labelsize"] * 0.85)
    if connect:
        mark_inset(ax, axins, loc1=loc1, loc2=loc2, fc="none", ec="#333333", lw=mpl.rcParams["axes.linewidth"] * 0.65)
    return axins


def _smooth(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return arr
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(arr.astype(float), sigma, mode="nearest")
    except ImportError:
        for axis in range(arr.ndim):
            arr = np.apply_along_axis(np.convolve, axis, arr, [0.2, 0.6, 0.2], mode="same")
        return arr


def _credible_levels(hist2d: np.ndarray) -> tuple[float, float]:
    """Density thresholds enclosing 95% and 68% of the mass."""
    flat = np.sort(hist2d.ravel())[::-1]
    if flat.sum() <= 0:
        return 0.0, 0.0
    cdf = np.cumsum(flat) / flat.sum()
    lev95, lev68 = (float(flat[min(np.searchsorted(cdf, p), len(flat) - 1)]) for p in (0.95, 0.68))
    return lev95, lev68


def _choose_corner_ticks(lo: float, hi: float, max_n_ticks: int = 3, *, n_dim: int = 3) -> np.ndarray:
    """Pick 2..max_n_ticks clean interior ticks spaced well apart so adjacent cells never collide."""
    span = hi - lo
    if span <= 0:
        return np.array([lo])
    min_sep = (0.36 if max_n_ticks <= 2 else 0.28) * span
    for extra, margin in ((0, 0.12), (1, 0.09), (2, 0.06)):
        ticks = MaxNLocator(nbins=max(2, max_n_ticks) + extra, prune="both").tick_values(lo, hi)
        kept = [t for t in ticks if lo + margin * span <= t <= hi - margin * span]
        if len(kept) >= 2:
            if len(kept) > max_n_ticks:
                idx = np.round(np.linspace(0, len(kept) - 1, max_n_ticks)).astype(int)
                kept = [kept[i] for i in idx]
            # Drop middle tick on 4+D corners when formatted labels are wide (e.g. '417.5', '-1.6')
            max_chars = max(len(f"{t:g}") for t in kept)
            if len(kept) > 2 and (
                min(b - a for a, b in zip(kept, kept[1:])) < min_sep
                or (n_dim >= 4 and max_chars >= 5)
                or (n_dim >= 5 and max_chars >= 4)
            ):
                kept = [kept[0], kept[-1]]
            if kept[-1] - kept[0] >= min_sep:
                return np.asarray(kept, dtype=float)
    return np.asarray([lo + 0.25 * span, lo + 0.75 * span], dtype=float)


def _wrap_corner_unit_label(lbl: str) -> str:
    """Wrap '$symbol\\ [unit]$' onto two crisp lines '$symbol$\n$[unit]$' for dense corner plots."""
    if "\n" in lbl:
        return lbl
    m = re.match(r"^\$(.+?)(?:\\[,;\s]+|\s+)(\[[^\]]+\])\$$", lbl.strip())
    if m:
        return f"${m.group(1).strip()}$\n${m.group(2).strip()}$"
    m2 = re.match(r"^(.+?)\s+(\[[^\]]+\])$", lbl.strip())
    if m2:
        return f"{m2.group(1).strip()}\n{m2.group(2).strip()}"
    return lbl


def _plot_smooth_corner(
    fig,
    chains: list[np.ndarray],
    labels: Sequence[str],
    ranges: list[tuple[float, float]],
    colors: Sequence[str],
    truths: Sequence[float] | None,
    smooth: float,
    n_bins_1d: int = 48,
    n_bins_2d: int = 44,
) -> np.ndarray:
    """Unified smooth 1D + 68%/95% 2D corner plot with high-contrast multi-chain distinction.

    Chain 0 uses filled 68%/95% contours and a filled solid 1D curve; Chain 1+ uses crisp
    unfilled dashed/dotted contours with subtle white casing so heavily overlapping chains
    remain cleanly distinguishable without mixing into grey.
    """
    n_dim = len(labels)
    axes = np.atleast_2d(fig.subplots(n_dim, n_dim))
    fw = mpl.rcParams["axes.linewidth"]
    lw_1d = max(1.55, fw * 1.32)
    lw_68 = max(1.45, fw * 1.25)
    lw_95 = max(1.05, fw * 0.90)
    linestyles = ["-", "--", ":", "-."]

    for r in range(n_dim):
        for c in range(r + 1):
            ax = axes[r, c]
            if r == c:
                ymax = 0.0
                for i, samples in enumerate(chains):
                    col = colors[i % len(colors)]
                    ls = linestyles[i % len(linestyles)]
                    nb1 = min(n_bins_1d, max(24, int(np.sqrt(len(samples)) * 1.4)))
                    counts, edges = np.histogram(samples[:, c], bins=nb1, range=ranges[c], density=True)
                    centers = 0.5 * (edges[:-1] + edges[1:])
                    pdf = _smooth(counts, smooth * 1.1)
                    if pdf.max() > 0:
                        pdf = pdf / pdf.max()
                    ymax = max(ymax, float(pdf.max()))
                    if i == 0:
                        ax.fill_between(centers, 0.0, pdf, color=col, alpha=0.22, lw=0, zorder=2)
                    pe_list = [pe.Stroke(linewidth=lw_1d + 1.1, foreground="white", alpha=0.80), pe.Normal()] if i > 0 else None
                    ax.plot(centers, pdf, color=col, lw=lw_1d, ls=ls, path_effects=pe_list, zorder=4 + i)
                if truths is not None:
                    ax.axvline(truths[c], color="#333333", ls=":", lw=1.0, zorder=10)
                ax.set_xlim(*ranges[c])
                ax.set_ylim(0.0, max(ymax * 1.12, 1.0))
            else:
                for i, samples in enumerate(chains):
                    col = colors[i % len(colors)]
                    ls = linestyles[i % len(linestyles)]
                    nb2 = min(60 if len(samples) >= 4000 else n_bins_2d, max(20, int(np.sqrt(len(samples)) * 1.15)))
                    sm2 = smooth * (1.15 if len(samples) < 600 else 1.0)
                    H, xe, ye = np.histogram2d(samples[:, c], samples[:, r], bins=nb2, range=[ranges[c], ranges[r]])
                    Hs = _smooth(H.T, sm2)
                    xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
                    lev95, lev68 = _credible_levels(Hs)
                    hmax = float(Hs.max()) * 1.01
                    if lev95 < lev68 < hmax:
                        if i == 0:
                            ax.contourf(xc, yc, Hs, levels=[lev95, lev68, hmax], colors=[col, col], alpha=0.16, zorder=2)
                            ax.contourf(xc, yc, Hs, levels=[lev68, hmax], colors=[col], alpha=0.34, zorder=2.5)
                            ax.contour(
                                xc, yc, Hs, levels=[lev95, lev68],
                                colors=[col, col], linewidths=[lw_95, lw_68],
                                linestyles=["-", "-"], zorder=4,
                            )
                        else:
                            cs = ax.contour(
                                xc, yc, Hs, levels=[lev95, lev68],
                                colors=[col, col], linewidths=[lw_95 * 1.05, lw_68 * 1.08],
                                linestyles=[ls, ls], zorder=5 + i,
                            )
                            for coll in (cs.collections if hasattr(cs, "collections") else [cs]):
                                coll.set_path_effects([
                                    pe.Stroke(linewidth=lw_68 + 1.1, foreground="white", alpha=0.78),
                                    pe.Normal(),
                                ])
                if truths is not None:
                    ax.axvline(truths[c], color="#333333", ls=":", lw=0.95, zorder=10)
                    ax.axhline(truths[r], color="#333333", ls=":", lw=0.95, zorder=10)
                ax.set_xlim(*ranges[c])
                ax.set_ylim(*ranges[r])

            if r == n_dim - 1:
                ax.set_xlabel(labels[c], labelpad=5.5)
            else:
                ax.tick_params(axis="x", labelbottom=False)
            if c == 0 and r > 0:
                ax.set_ylabel(labels[r], labelpad=5.5)
            elif r != c:
                ax.tick_params(axis="y", labelleft=False)
    return axes


def _plot_corner_pkg(fig, chains, labels, ranges, colors, truths, smooth, max_n_ticks) -> np.ndarray:
    import corner

    lw = mpl.rcParams["lines.linewidth"]
    for i, samples in enumerate(chains):
        color = colors[i % len(colors)]
        rgb = mpl.colors.to_rgb(color)
        corner.corner(
            samples,
            fig=fig,
            labels=list(labels),
            range=ranges,
            color=color,
            truths=truths if i == 0 else None,
            truth_color="#333333",
            levels=(0.68, 0.95),
            smooth=smooth,
            plot_datapoints=False,
            plot_density=False,
            fill_contours=(i == 0),
            contourf_kwargs={"colors": [(*rgb, 0.0), (*rgb, 0.16), (*rgb, 0.34)]},
            contour_kwargs={"linewidths": lw * 0.85, "linestyles": "-" if i == 0 else "--"},
            hist_kwargs={"density": True, "linewidth": lw * 0.9, "linestyle": "-" if i == 0 else "--"},
            label_kwargs={"fontsize": mpl.rcParams["axes.labelsize"]},
            max_n_ticks=max_n_ticks,
            use_math_text=True,
        )
    n_dim = len(labels)
    return np.array(fig.axes).reshape((n_dim, n_dim))


def fig_corner(
    chains: np.ndarray | Sequence[np.ndarray],
    labels: Sequence[str],
    *,
    names: Sequence[str] | None = None,
    truths: Sequence[float] | None = None,
    ranges: Sequence[tuple[float, float]] | None = None,
    width: float | None = None,
    max_n_ticks: int = 3,
    smooth: float = 1.45,
    use_corner_pkg: bool = False,
    wrap_units: bool | None = None,
    summary_title: str | None = None,
    summary_lines: Sequence[str] | None = None,
    **kwargs,
):
    """
    Multi-chain smooth posterior corner plot with strictly 1:1 square panels. Returns (fig, axes).

    Uses the unified smooth renderer by default across all environments (filled 68%/95%
    contours for Chain 0; crisp unfilled dashed contours with subtle white casing for
    Chain 1+ so overlapping distributions never mix into muddy grey). Set
    `use_corner_pkg=True` to opt into stepped `corner.py` histograms when installed.
    """
    chains = [np.asarray(chains)] if isinstance(chains, np.ndarray) else [np.asarray(c) for c in chains]
    n_dim = chains[0].shape[1]
    if len(labels) != n_dim:
        raise ValueError(f"Expected {n_dim} labels matching chain columns, got {len(labels)}.")

    if wrap_units is None:
        wrap_units = n_dim >= 5
    fmt_labels = [_wrap_corner_unit_label(str(l)) for l in labels] if wrap_units else list(labels)

    if width is None:
        if n_dim <= 2:
            width = 4.6
        elif n_dim == 3:
            width = 5.4
        elif n_dim <= 5:
            width = DOUBLE_COL
        else:
            width = 8.8

    eff_max_ticks = min(max_n_ticks, 2) if n_dim >= 6 else max_n_ticks
    style = figure_style(width, kwargs, text_mult=0.92 if n_dim >= 6 else 1.0, dense=(n_dim >= 4))
    colors = PALETTES.get(str(style["palette"]), PALETTES["okabe_ito"])

    if ranges is None:
        ranges = []
        for i in range(n_dim):
            bounds = np.array([np.percentile(c[:, i], [0.4, 99.6]) for c in chains])
            lo, hi = bounds[:, 0].min(), bounds[:, 1].max()
            pad = 0.08 * (hi - lo)
            ranges.append((float(lo - pad), float(hi + pad)))
    ranges = list(ranges)

    fig = plt.figure(figsize=(width, width), layout="none", **kwargs)
    args = (fig, chains, fmt_labels, ranges, colors, truths, smooth)
    if use_corner_pkg and find_spec("corner") is not None:
        axes = _plot_corner_pkg(*args, max_n_ticks)
    else:
        axes = _plot_smooth_corner(*args)

    fig.subplots_adjust(wspace=0.075, hspace=0.075, left=0.12, right=0.97, bottom=0.12, top=0.97)
    tick_sets = [_choose_corner_ticks(lo, hi, max_n_ticks=eff_max_ticks, n_dim=n_dim) for lo, hi in ranges]

    for r in range(n_dim):
        for c in range(n_dim):
            ax = axes[r, c]
            if c > r:
                ax.set_visible(False)
                continue
            ax.set_box_aspect(1.0)
            ax.set_xticks(tick_sets[c])
            ax.tick_params(axis="both", labelrotation=0)
            if r == c:
                ax._is_astro_marginal = True
            else:
                ax.set_yticks(tick_sets[r])

    fig.align_ylabels(axes[:, 0])
    fig.align_xlabels(axes[-1, :])

    if names:
        top_right = axes[0, -1].get_position()
        lw_leg = max(1.8, mpl.rcParams["axes.linewidth"] * 1.6)
        linestyles = ["-", "--", ":", "-."]
        handles = [
            Line2D([0], [0], color=colors[i % len(colors)], lw=lw_leg, ls=linestyles[i % len(linestyles)], label=n)
            for i, n in enumerate(names)
        ]
        fig.legend(
            handles=handles,
            loc="upper right",
            bbox_to_anchor=(top_right.x1 - 0.005, top_right.y1),
            frameon=False,
            fontsize=mpl.rcParams["axes.labelsize"] * 0.96,
            handlelength=2.2,
            labelspacing=0.45,
        )

    if summary_title and summary_lines:
        add_summary_box(fig, axes, title=summary_title, lines=summary_lines, fontsize=mpl.rcParams["legend.fontsize"] * 1.02)

    return fig, axes
