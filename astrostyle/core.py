"""Print-consistent, dual paper+presentation rcParams engine with project-wide defaults."""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import Literal

import matplotlib as mpl

from .latex import detect_tex_support

# Column widths (inches) that fit ApJ/AJ, MNRAS, A&A and Nature Astronomy within ~4%.
SINGLE_COL: float = 3.50
DOUBLE_COL: float = 7.10

DEFAULT_FRAME_WEIGHT: float = 1.50
DEFAULT_TEXT_SCALE: float = 1.0

# Colorblind-safe discrete palettes.
PALETTES: dict[str, list[str]] = {
    "okabe_ito": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#111111"],
    "tol_bright": ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#333333"],
    "astro_high_contrast": ["#0B5FFF", "#C23B75", "#00876C", "#D95F02", "#7570B3", "#1A1A1A"],
}

# Colorblind-safe blue-to-red chromatic ordering for 6-band Rubin/LSST ugrizy plots.
LSST_BAND_COLORS: dict[str, str] = {
    "u": "#332288",
    "g": "#0072B2",
    "r": "#009E73",
    "i": "#E69F00",
    "z": "#D55E00",
    "y": "#882255",
}

DARK_CMAP_NAMES: set[str] = {
    "inferno", "magma", "plasma", "viridis", "cividis",
    "gray", "grey", "gist_heat", "afmhot", "cubehelix", "twilight_shifted",
}

ContextName = Literal["paper", "talk", "poster"]
UseTexMode = Literal["auto", True, False]

STYLE_KEYS = ("frame_weight", "text_scale", "context", "usetex", "palette")

_project_style: dict[str, object] = {
    "frame_weight": DEFAULT_FRAME_WEIGHT,
    "text_scale": DEFAULT_TEXT_SCALE,
    "context": "paper",
    "usetex": "auto",
    "palette": "okabe_ito",
}


def compute_style_metrics(
    width: float = SINGLE_COL,
    frame_weight: float = DEFAULT_FRAME_WEIGHT,
    text_scale: float = DEFAULT_TEXT_SCALE,
    context: ContextName = "paper",
    *,
    dense: bool = False,
) -> dict[str, float]:
    """
    Compute publication-calibrated font sizes, pads, frame, tick and line weights.

    At `SINGLE_COL` (3.50 in) and `DOUBLE_COL` (7.10 in), typography stays at a
    unified dual paper+presentation print scale (`15.0 pt` labels, `12.5 pt` ticks,
    `11.5 pt` legends at `DOUBLE_COL`, gently trimmed ~12% at `SINGLE_COL` so
    narrow panels stay uncluttered) instead of ballooning on wide canvases.
    For oversized figures (> `DOUBLE_COL`, e.g., 7x7 corners scaled down in LaTeX),
    text scales smoothly as `(width / DOUBLE_COL)**0.72`. Dense multi-panel grids
    and corner plots use slightly lighter spines/ticks (`dense=True`) so small
    cells stay crisp and balanced.
    """
    ctx = {"paper": 1.0, "talk": 1.15, "poster": 1.35}.get(context, 1.0)
    canvas_scale = (width / DOUBLE_COL) ** 0.72 if width > DOUBLE_COL else 1.0
    narrow_fac = 0.88 if width <= SINGLE_COL + 0.4 else 1.0
    ts = canvas_scale * narrow_fac * text_scale * ctx

    width_fw_fac = 0.92 if width <= SINGLE_COL + 0.4 else 1.0
    dense_fw_fac = 0.80 if dense else 1.0
    fw = frame_weight * width_fw_fac * dense_fw_fac * (canvas_scale ** 0.45) * ctx

    return {
        "font_size": round(12.5 * ts, 2),
        "title_size": round(15.0 * ts, 2),
        "label_size": round(15.0 * ts, 2),
        "tick_label_size": round(12.5 * ts, 2),
        "legend_size": round(11.5 * ts, 2),
        "panel_label_size": round(14.0 * ts, 2),
        # Tight Gestalt proximity: labels hug their own axis while grid gutters stay wide.
        "label_pad": round(4.8 * ts, 2),
        "tick_pad": round(4.4 * ts, 2),
        "axes_linewidth": round(fw, 2),
        "major_tick_size": round((2.9 if dense else 3.2) * fw, 2),
        "minor_tick_size": round((1.55 if dense else 1.7) * fw, 2),
        "major_tick_width": round(0.88 * fw, 2),
        "minor_tick_width": round(0.62 * fw, 2),
        "line_width": round(max(1.85, 1.28 * fw), 2),
        "marker_size": round(3.5 * (fw ** 0.50), 2),
    }


def _resolve_tex(usetex: UseTexMode) -> tuple[bool, str]:
    if usetex == "auto":
        return detect_tex_support()
    if not usetex:
        return False, ""
    available, preamble = detect_tex_support()
    if not available:
        warnings.warn(
            "usetex=True requested but the latex/dvipng probe failed; saving may raise.",
            RuntimeWarning,
            stacklevel=3,
        )
    return True, preamble or r"\usepackage{amsmath,amssymb,bm}"


def _set_rcparams(
    width,
    frame_weight,
    text_scale,
    context,
    usetex,
    palette,
    *,
    dense: bool = False,
) -> dict[str, float]:
    m = compute_style_metrics(width, frame_weight, text_scale, context, dense=dense)
    tex_enabled, preamble = _resolve_tex(usetex)
    ink = "#111111"

    mpl.rcParams.update({
        "figure.figsize": (width, round(width * 0.78, 3)),
        "figure.dpi": 150,
        "figure.constrained_layout.use": True,
        # Generous inter-panel gutters so labels unmistakably belong to their own panel.
        "figure.constrained_layout.w_pad": 0.09,
        "figure.constrained_layout.h_pad": 0.09,
        "figure.constrained_layout.wspace": 0.08,
        "figure.constrained_layout.hspace": 0.08,

        "text.usetex": tex_enabled,
        "text.latex.preamble": preamble if tex_enabled else "",
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
        "mathtext.fontset": "stix",
        "mathtext.bf": "serif:bold",
        "mathtext.rm": "serif",
        "mathtext.it": "serif:italic",
        "axes.unicode_minus": True,
        "axes.formatter.use_mathtext": True,

        "font.size": m["font_size"],
        "axes.titlesize": m["title_size"],
        "axes.titleweight": "bold",
        "axes.labelsize": m["label_size"],
        "axes.labelweight": "normal",
        "axes.labelpad": m["label_pad"],
        "xtick.labelsize": m["tick_label_size"],
        "ytick.labelsize": m["tick_label_size"],
        "legend.fontsize": m["legend_size"],

        "axes.linewidth": m["axes_linewidth"],
        "axes.edgecolor": ink,
        "axes.labelcolor": ink,
        "axes.grid": False,
        "xtick.top": True,
        "xtick.bottom": True,
        "ytick.left": True,
        "ytick.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.size": m["major_tick_size"],
        "ytick.major.size": m["major_tick_size"],
        "xtick.minor.size": m["minor_tick_size"],
        "ytick.minor.size": m["minor_tick_size"],
        "xtick.major.width": m["major_tick_width"],
        "ytick.major.width": m["major_tick_width"],
        "xtick.minor.width": m["minor_tick_width"],
        "ytick.minor.width": m["minor_tick_width"],
        "xtick.major.pad": m["tick_pad"],
        "ytick.major.pad": m["tick_pad"],
        "xtick.color": ink,
        "ytick.color": ink,

        "lines.linewidth": m["line_width"],
        "lines.markersize": m["marker_size"],
        "errorbar.capsize": 0,
        "patch.linewidth": m["axes_linewidth"] * 0.85,
        "axes.prop_cycle": mpl.cycler(color=PALETTES.get(palette, PALETTES["okabe_ito"])),
        "image.cmap": "inferno",
        "image.origin": "lower",

        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.45,
        "legend.labelspacing": 0.34,
        "legend.borderaxespad": 0.55,
        "legend.borderpad": 0.30,

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "savefig.facecolor": "white",
    })
    return m


def apply_style(
    width: float = SINGLE_COL,
    frame_weight: float = DEFAULT_FRAME_WEIGHT,
    text_scale: float = DEFAULT_TEXT_SCALE,
    context: ContextName = "paper",
    usetex: UseTexMode = "auto",
    palette: str = "okabe_ito",
    *,
    dense: bool = False,
) -> None:
    """
    Set the project-wide style and apply it to Matplotlib's rcParams.

    Every `fig_*` builder afterwards inherits these settings (only `width` is
    per-figure). Call this once at the top of a project or before hand-built
    layouts (GridSpec, seaborn).
    """
    _project_style.update(
        frame_weight=frame_weight, text_scale=text_scale, context=context, usetex=usetex, palette=palette
    )
    _set_rcparams(width, **_project_style, dense=dense)


def figure_style(
    width: float,
    kwargs: dict,
    text_mult: float = 1.0,
    *,
    dense: bool = False,
) -> dict[str, object]:
    """Apply the project style for one figure, popping per-figure overrides out of `kwargs`."""
    style = {**_project_style, **{k: kwargs.pop(k) for k in STYLE_KEYS if k in kwargs}}
    dense_override = kwargs.pop("dense", dense)
    style["text_scale"] = float(style["text_scale"]) * text_mult
    _set_rcparams(width, **style, dense=bool(dense_override))
    return style


@contextmanager
def style_context(**kwargs):
    """Apply astrostyle inside a `with` block, restoring rcParams and project style afterwards."""
    prev_rc = mpl.rcParams.copy()
    prev_style = dict(_project_style)
    try:
        apply_style(**kwargs)
        yield
    finally:
        mpl.rcParams.update(prev_rc)
        _project_style.clear()
        _project_style.update(prev_style)
