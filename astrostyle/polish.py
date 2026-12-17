"""Post-processing, collision linting and PDF + PNG export for any Matplotlib figure."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.layout_engine import PlaceHolderLayoutEngine
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullLocator, ScalarFormatter

from .core import DARK_CMAP_NAMES, DOUBLE_COL
from .latex import escape_tex_outside_math, lint_latex_text

RASTERIZE_POINT_THRESHOLD = 3000


def _is_colorbar_axis(ax: mpl.axes.Axes) -> bool:
    return ax.get_label() == "<colorbar>" or getattr(ax, "_is_astro_colorbar", False)


def _is_wcs_axis(ax: mpl.axes.Axes) -> bool:
    return hasattr(ax, "coords") and ax.__class__.__name__.startswith("WCSAxes")


def _is_overlay_axis(ax: mpl.axes.Axes) -> bool:
    return bool(getattr(ax, "_is_astro_overlay", False))


def _is_diagram_axis(ax: mpl.axes.Axes) -> bool:
    return bool(getattr(ax, "_is_astro_diagram", False))


def _is_diagram_slot_axis(ax: mpl.axes.Axes) -> bool:
    return bool(getattr(ax, "_is_astro_diagram_slot", False))


def _has_dark_image(ax: mpl.axes.Axes) -> bool:
    mappables = list(ax.images) + [c for c in ax.collections if isinstance(c, QuadMesh)]
    if not mappables:
        return False
    cmap_name = mappables[0].get_cmap().name.lower()
    if cmap_name.endswith("_r"):
        return False
    return any(name in cmap_name for name in DARK_CMAP_NAMES)


def _rasterize_dense_collections(ax: mpl.axes.Axes, threshold: int) -> None:
    """Rasterize big scatter/mesh layers so PDFs stay small; text and axes stay vector."""
    for coll in ax.collections:
        if isinstance(coll, PathCollection):
            n = len(coll.get_offsets())
        elif isinstance(coll, QuadMesh) and coll.get_array() is not None:
            n = coll.get_array().size
        else:
            continue
        if n >= threshold:
            coll.set_rasterized(True)


def mark_categorical(ax: mpl.axes.Axes, axis: str = "x") -> None:
    """Flag an axis as categorical so `polish()` suppresses minor ticks on it."""
    if axis in ("x", "both"):
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax._astro_cat_x = True
    if axis in ("y", "both"):
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="y", which="minor", left=False, right=False)
        ax._astro_cat_y = True


def style_wcs_coords(ax) -> None:
    """Inward major + minor ticks on all four sides of a WCSAxes, labels bottom/left."""
    for coord in ax.coords:
        coord.set_ticks_position("all")
        coord.set_ticklabel_position("bl")
        coord.display_minor_ticks(True)
        coord.set_ticks(
            direction="in",
            size=mpl.rcParams["xtick.major.size"],
            width=mpl.rcParams["xtick.major.width"],
        )


def _apply_optical_text_weight(ax: mpl.axes.Axes, lw: float) -> None:
    """Harmonize STIX math/plain-text axis & tick label weights with the frame weight.

    Skipped under full LaTeX (`text.usetex=True`) where native TeX fonts render directly.
    """
    if mpl.rcParams.get("text.usetex", False) or _is_wcs_axis(ax):
        return

    label_stroke = max(0.10, round(0.10 * lw, 2))
    tick_stroke = max(0.06, round(0.06 * lw, 2))

    for lbl in (ax.xaxis.label, ax.yaxis.label):
        if lbl.get_text():
            lbl.set_fontweight("normal")
            lbl.set_path_effects([
                pe.Stroke(linewidth=label_stroke, foreground=lbl.get_color()),
                pe.Normal(),
            ])

    for tlbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        tlbl.set_path_effects([
            pe.Stroke(linewidth=tick_stroke, foreground=tlbl.get_color()),
            pe.Normal(),
        ])


def _enforce_minor_and_inward_ticks(ax: mpl.axes.Axes) -> None:
    """Frame weight plus inward major and minor ticks on all four sides."""
    lw = mpl.rcParams["axes.linewidth"]
    for spine in ax.spines.values():
        spine.set_linewidth(lw)

    if _is_wcs_axis(ax):
        style_wcs_coords(ax)
        return

    if _is_colorbar_axis(ax):
        ax.tick_params(
            which="both",
            direction="in",
            size=mpl.rcParams["ytick.major.size"] * 0.72,
            width=mpl.rcParams["ytick.major.width"] * 0.90,
            labelsize=mpl.rcParams["ytick.labelsize"],
        )
        if not isinstance(ax.yaxis.get_minor_locator(), NullLocator):
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.tick_params(
            which="minor",
            direction="in",
            size=mpl.rcParams["ytick.minor.size"] * 0.72,
            width=mpl.rcParams["ytick.minor.width"] * 0.90,
        )
        _apply_optical_text_weight(ax, lw)
        return

    is_marginal = getattr(ax, "_is_astro_marginal", False)

    axis_pairs = (("x", ax.xaxis),) if is_marginal else (("x", ax.xaxis), ("y", ax.yaxis))
    for ax_name, axis in axis_pairs:
        if getattr(ax, f"_astro_cat_{ax_name}", False) or isinstance(axis.get_minor_locator(), NullLocator):
            axis.set_minor_locator(NullLocator())
            continue
        scale = axis.get_scale()
        if scale == "log":
            axis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
        elif scale == "linear":
            axis.set_minor_locator(AutoMinorLocator())
            fmt = axis.get_major_formatter()
            if isinstance(fmt, ScalarFormatter):
                fmt.set_useMathText(True)

    if is_marginal:
        ax.tick_params(axis="x", which="both", direction="in", top=False, bottom=True)
        ax.tick_params(axis="y", which="both", left=False, right=False, labelleft=False, labelright=False)
    else:
        ax.tick_params(axis="both", which="both", direction="in", top=True, bottom=True, left=True, right=True)
        if getattr(ax, "_astro_cat_x", False) or isinstance(ax.xaxis.get_minor_locator(), NullLocator):
            ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        if getattr(ax, "_astro_cat_y", False) or isinstance(ax.yaxis.get_minor_locator(), NullLocator):
            ax.tick_params(axis="y", which="minor", left=False, right=False)

    if getattr(ax, "_auto_tick_contrast", True) and _has_dark_image(ax):
        ax.tick_params(which="both", colors="white", labelcolor="#111111")

    _apply_optical_text_weight(ax, lw)


def _sanitize_usetex_text(fig: mpl.figure.Figure) -> None:
    """Under usetex, escape stray %, & and # outside math so LaTeX doesn't fail."""
    if not mpl.rcParams.get("text.usetex", False):
        return
    for ax in fig.axes:
        if not ax.get_visible() or _is_overlay_axis(ax):
            continue
        if _is_diagram_axis(ax):
            for txt in ax.texts:
                txt.set_text(escape_tex_outside_math(txt.get_text()))
            continue
        ax.set_xlabel(escape_tex_outside_math(ax.get_xlabel()))
        ax.set_ylabel(escape_tex_outside_math(ax.get_ylabel()))
        if ax.get_title():
            ax.set_title(escape_tex_outside_math(ax.get_title()))
        leg = ax.get_legend()
        if leg is not None:
            for txt in leg.get_texts():
                txt.set_text(escape_tex_outside_math(txt.get_text()))
    for leg in fig.legends:
        for txt in leg.get_texts():
            txt.set_text(escape_tex_outside_math(txt.get_text()))


def lint_fig(fig: mpl.figure.Figure, verbose: bool = True) -> list[str]:
    """Return (and optionally print) warnings for tick/label collisions, diagram overflows, and malformed LaTeX."""
    issues: list[str] = []
    usetex_on = bool(mpl.rcParams.get("text.usetex", False))

    for idx, ax in enumerate(fig.axes):
        if not ax.get_visible() or _is_overlay_axis(ax) or _is_diagram_axis(ax):
            continue
        for kind, text in (("xlabel", ax.get_xlabel()), ("ylabel", ax.get_ylabel()), ("title", ax.get_title())):
            for w in lint_latex_text(text, usetex_enabled=usetex_on):
                issues.append(f"[axis {idx} {kind}] {w}")

    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        issues += _tick_overlap_issues(fig, renderer)
        issues += _cross_axis_collision_issues(fig, renderer)
        issues += _diagram_lint_issues(fig, renderer, usetex_on=usetex_on)
    except Exception as exc:
        issues.append(f"[render] Failed to draw canvas for layout inspection: {exc}")

    if verbose:
        for msg in issues:
            print(f"[astrostyle WARNING] {msg}")
    return issues


def _visible_in_bounds_ticks(ax: mpl.axes.Axes, axis_name: str) -> list:
    """Return tick Text objects that are visible, non-empty, and inside the axis data limits."""
    if axis_name == "x":
        lo, hi = sorted(ax.get_xlim())
        ticks = ax.get_xticks()
        labels = ax.get_xticklabels()
    else:
        lo, hi = sorted(ax.get_ylim())
        ticks = ax.get_yticks()
        labels = ax.get_yticklabels()
    tol = 1e-6 * max(abs(hi - lo), 1.0)
    out = []
    for pos, t in zip(ticks, labels):
        if (lo - tol <= pos <= hi + tol) and t.get_visible() and t.get_text().strip():
            out.append(t)
    return out


def _tick_overlap_issues(fig: mpl.figure.Figure, renderer) -> list[str]:
    issues: list[str] = []
    for idx, ax in enumerate(fig.axes):
        if (
            not ax.get_visible()
            or _is_colorbar_axis(ax)
            or _is_wcs_axis(ax)
            or _is_overlay_axis(ax)
            or _is_diagram_axis(ax)
            or (_is_diagram_slot_axis(ax) and not getattr(ax, "_astro_polish_slot", False))
        ):
            continue
        for axis_name in ("x", "y"):
            boxes = []
            for t in _visible_in_bounds_ticks(ax, axis_name):
                bbox = t.get_window_extent(renderer)
                if bbox.width > 0 and bbox.height > 0:
                    boxes.append((t.get_text(), bbox))
            for (t1, b1), (t2, b2) in zip(boxes, boxes[1:]):
                if b1.padded(-1.0).overlaps(b2.padded(-1.0)):
                    issues.append(
                        f"[axis {idx}] Overlapping {axis_name}-tick labels ({t1!r} & {t2!r}). "
                        "Use MaxNLocator(nbins=3, prune='both') or increase figure width."
                    )
                    break
    return issues


def _cross_axis_collision_issues(fig: mpl.figure.Figure, renderer) -> list[str]:
    """Detect tick-label or axis-label overlaps across distinct visible subplots."""
    issues: list[str] = []
    x_ticks: list[tuple[int, str, mpl.transforms.Bbox]] = []
    y_ticks: list[tuple[int, str, mpl.transforms.Bbox]] = []
    x_labels: list[tuple[int, str, mpl.transforms.Bbox]] = []
    y_labels: list[tuple[int, str, mpl.transforms.Bbox]] = []

    for idx, ax in enumerate(fig.axes):
        if (
            not ax.get_visible()
            or _is_colorbar_axis(ax)
            or _is_wcs_axis(ax)
            or _is_overlay_axis(ax)
            or _is_diagram_axis(ax)
            or (_is_diagram_slot_axis(ax) and not getattr(ax, "_astro_polish_slot", False))
        ):
            continue
        for t in _visible_in_bounds_ticks(ax, "x"):
            b = t.get_window_extent(renderer)
            if b.width > 0 and b.height > 0:
                x_ticks.append((idx, t.get_text(), b))
        for t in _visible_in_bounds_ticks(ax, "y"):
            b = t.get_window_extent(renderer)
            if b.width > 0 and b.height > 0:
                y_ticks.append((idx, t.get_text(), b))
        if ax.xaxis.label.get_visible() and ax.get_xlabel().strip():
            b = ax.xaxis.label.get_window_extent(renderer)
            if b.width > 0 and b.height > 0:
                x_labels.append((idx, ax.get_xlabel(), b))
        if ax.yaxis.label.get_visible() and ax.get_ylabel().strip():
            b = ax.yaxis.label.get_window_extent(renderer)
            if b.width > 0 and b.height > 0:
                y_labels.append((idx, ax.get_ylabel(), b))

    def _check_pairs(items, kind: str) -> None:
        reported: set[tuple[int, int]] = set()
        for i, (a1, txt1, b1) in enumerate(items):
            for a2, txt2, b2 in items[i + 1:]:
                if a1 == a2 or (a1, a2) in reported:
                    continue
                if b1.padded(-1.5).overlaps(b2.padded(-1.5)):
                    reported.add((a1, a2))
                    issues.append(
                        f"[axes {a1} & {a2}] Cross-panel {kind} overlap ({txt1!r} & {txt2!r}). "
                        "Prune edge ticks, wrap units onto two lines, or widen spacing."
                    )

    _check_pairs(x_ticks, "x-tick")
    _check_pairs(y_ticks, "y-tick")
    _check_pairs(x_labels, "xlabel")
    _check_pairs(y_labels, "ylabel")
    return issues


def _diagram_lint_issues(fig: mpl.figure.Figure, renderer, *, usetex_on: bool = False) -> list[str]:
    """Check flowchart diagrams for text overflow, node overlaps, tag collisions, and print legibility."""
    issues: list[str] = []
    for ax in fig.axes:
        if not _is_diagram_axis(ax):
            continue
        meta = getattr(ax, "_astro_diagram_meta", None)
        if not meta:
            continue

        width_in = float(meta.get("width", fig.get_figwidth()))
        node_boxes: dict[str, tuple[float, float, float, float]] = meta.get("node_boxes", {})
        node_texts: list[tuple[str, mpl.text.Text]] = meta.get("node_texts", [])
        tags: list[tuple[str, mpl.text.Text]] = meta.get("tags", [])
        edge_labels: list[tuple[str, mpl.text.Text]] = meta.get("edge_labels", [])

        # 1. Node-node overlap check
        items = list(node_boxes.items())
        for i, (n1, (x1, y1, w1, h1)) in enumerate(items):
            for n2, (x2, y2, w2, h2) in items[i + 1:]:
                if (x1 + 1e-3 < x2 + w2) and (x2 + 1e-3 < x1 + w1) and (y1 + 1e-3 < y2 + h2) and (y2 + 1e-3 < y1 + h1):
                    issues.append(f"[diagram] Nodes {n1!r} and {n2!r} overlap. Check (row, col) and span values.")

        # 2. Text overflow & print legibility check per node
        overflow_reported: set[str] = set()
        small_font_reported = False
        print_scale = min(1.0, DOUBLE_COL / max(width_in, 1e-3))

        for nid, txt in node_texts:
            raw = txt.get_text()
            for w in lint_latex_text(raw, usetex_enabled=usetex_on):
                issues.append(f"[diagram {nid!r}] {w}")

            if not small_font_reported and raw.strip():
                eff_fs = txt.get_fontsize() * print_scale
                if eff_fs < 6.0:
                    small_font_reported = True
                    issues.append(
                        f"[diagram {nid!r}] Effective print font size is {eff_fs:.1f} pt at DOUBLE_COL "
                        f"(raw {txt.get_fontsize():.1f} pt on {width_in:.1f} in canvas). "
                        "Shorten text, increase text_scale, or use fewer columns."
                    )

            if nid in node_boxes and nid not in overflow_reported:
                nx, ny, nw, nh = node_boxes[nid]
                (px0, py0), (px1, py1) = ax.transData.transform([(nx, ny), (nx + nw, ny + nh)])
                tb = txt.get_window_extent(renderer=renderer)
                tol_px = 3.5
                if (tb.x0 < px0 - tol_px) or (tb.x1 > px1 + tol_px) or (tb.y0 < py0 - tol_px) or (tb.y1 > py1 + tol_px):
                    overflow_reported.add(nid)
                    issues.append(
                        f"[diagram {nid!r}] Text {raw[:36]!r} overflows its card boundary. "
                        "Wrap lines, widen the column, or increase width."
                    )

        # 3. Tag-tag and edge-label collision checks
        def _check_label_boxes(labeled_texts: list[tuple[str, mpl.text.Text]], kind: str) -> None:
            boxes = []
            for key, t in labeled_texts:
                b = t.get_window_extent(renderer=renderer)
                if b.width > 0 and b.height > 0:
                    boxes.append((key, b))
            for i, (k1, b1) in enumerate(boxes):
                for k2, b2 in boxes[i + 1:]:
                    if b1.padded(-1.5).overlaps(b2.padded(-1.5)):
                        issues.append(
                            f"[diagram] Overlapping {kind} ({k1!r} & {k2!r}). "
                            "Adjust label_offset or widen the canvas."
                        )

        _check_label_boxes(tags, "equation tags")
        _check_label_boxes(edge_labels, "edge labels")

    return issues


def _sync_attached_colorbars(fig: mpl.figure.Figure) -> None:
    """Move builder-created colorbar axes next to their parent's final (post-aspect) box."""
    attached = [ax for ax in fig.axes if getattr(ax, "_astro_parent_ax", None) is not None]
    if not attached:
        return
    try:
        fig.canvas.draw()
    except Exception:
        return
    for cax in attached:
        parent = cax._astro_parent_ax
        parent.apply_aspect()
        pos = parent.get_position(original=False)
        pad = getattr(cax, "_astro_cbar_pad", 0.04) * pos.width
        w = getattr(cax, "_astro_cbar_width", 0.055) * pos.width
        cax.set_aspect("auto")
        cax.set_position([pos.x1 + pad, pos.y0, w, pos.height])


def polish(
    fig: mpl.figure.Figure,
    align_labels: bool = True,
    rasterize_threshold: int = RASTERIZE_POINT_THRESHOLD,
    lint: bool = True,
    verbose: bool = True,
) -> list[str]:
    """
    Enforce the house style on any figure, builder-made or not: frame weight,
    inward minor ticks (preserving categorical NullLocators), harmonized optical
    text weight, white ticks over dark images, rasterized dense layers, TeX
    escaping, label alignment, and collision linting.
    """
    _sync_attached_colorbars(fig)

    has_diagram = any(_is_diagram_axis(ax) for ax in fig.axes)
    for ax in fig.axes:
        if not ax.get_visible() or _is_overlay_axis(ax):
            continue
        if _is_diagram_axis(ax):
            continue
        if _is_diagram_slot_axis(ax):
            if rasterize_threshold > 0:
                _rasterize_dense_collections(ax, rasterize_threshold)
            if getattr(ax, "_astro_polish_slot", False):
                _enforce_minor_and_inward_ticks(ax)
            continue
        _enforce_minor_and_inward_ticks(ax)
        if rasterize_threshold > 0:
            _rasterize_dense_collections(ax, rasterize_threshold)

    _sanitize_usetex_text(fig)

    if align_labels and not has_diagram:
        try:
            fig.align_labels()
        except Exception:
            pass

    if lint:
        return lint_fig(fig, verbose=verbose)
    return []


def save(
    fig: mpl.figure.Figure,
    path_no_ext: str | Path,
    formats: Iterable[str] = ("pdf", "png"),
    do_polish: bool = True,
    lint: bool = True,
    close: bool = False,
) -> list[Path]:
    """Polish, lint and write `path_no_ext` in each format (vector PDF + 300 dpi PNG by default)."""
    if do_polish:
        polish(fig, lint=lint, verbose=True)

    out = Path(path_no_ext)
    if out.suffix.lower() in {".pdf", ".png", ".svg", ".eps"}:
        out = out.with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)

    # bbox_inches="tight" restores a None engine via rcParams, re-enabling constrained layout on later saves
    if fig.get_layout_engine() is None:
        fig.set_layout_engine(PlaceHolderLayoutEngine(adjust_compatible=True, colorbar_gridspec=True))

    written = [out.with_suffix("." + ext.lstrip(".")) for ext in formats]
    for target in written:
        fig.savefig(target)

    if close:
        plt.close(fig)
    return written
