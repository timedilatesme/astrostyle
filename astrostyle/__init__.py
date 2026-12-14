"""Journal-agnostic publication figures for astrophysics."""

from .archetypes import (
    add_beam,
    add_inset,
    add_scalebar,
    add_summary_box,
    clean_stacked_yticks,
    fig_corner,
    fig_grid,
    fig_image,
    fig_residuals,
    fig_wcs,
    fig_xy,
    label_panels,
    legend_box,
    pad_ylim,
    shade_regions,
)
from .core import (
    DEFAULT_FRAME_WEIGHT,
    DEFAULT_TEXT_SCALE,
    DOUBLE_COL,
    LSST_BAND_COLORS,
    PALETTES,
    SINGLE_COL,
    apply_style,
    compute_style_metrics,
    style_context,
)
from .latex import (
    ASTRO_LABELS,
    escape_tex_outside_math,
    is_tex_available,
    unit_label,
)
from .polish import lint_fig, mark_categorical, polish, save

__all__ = [
    "SINGLE_COL",
    "DOUBLE_COL",
    "DEFAULT_FRAME_WEIGHT",
    "DEFAULT_TEXT_SCALE",
    "PALETTES",
    "LSST_BAND_COLORS",
    "ASTRO_LABELS",
    "apply_style",
    "compute_style_metrics",
    "style_context",
    "is_tex_available",
    "unit_label",
    "escape_tex_outside_math",
    "fig_xy",
    "fig_residuals",
    "fig_image",
    "fig_wcs",
    "fig_grid",
    "fig_corner",
    "label_panels",
    "legend_box",
    "pad_ylim",
    "shade_regions",
    "clean_stacked_yticks",
    "mark_categorical",
    "add_summary_box",
    "add_inset",
    "add_beam",
    "add_scalebar",
    "polish",
    "lint_fig",
    "save",
]

__version__ = "0.2.0"
