"""Modular, auto-sized publication and presentation flowcharts for astrophysics.

Uses pure Matplotlib in physical-inch coordinates with unified STIX serif
typography and paper-style STIX equations (matching every other `astrostyle`
figure, with `usetex="auto"` and optional `font="sans"`), automatic bold math
(`\\boldsymbol`) inside bold headings, harmonized optical weight across text
and equations, seamless clipped headers, and adaptable themes (`cards`,
`editorial`, `nature`, `minimal`).
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    Ellipse as MplEllipse,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath

from .core import DOUBLE_COL, PALETTES, SINGLE_COL, figure_style

_INK = "#111827"
_PAPER_INK = "#111111"
_MUTED = "#475569"
_NEUTRAL_ACCENT = "#475569"
_DIVIDER = "#CBD5E1"
_ARROW_DEFAULT = "#1E293B"

_SEMANTIC_ACCENTS: dict[str, int | str] = {
    "blue": 0,
    "orange": 1,
    "vermilion": 1,
    "teal": 2,
    "green": 2,
    "purple": 3,
    "magenta": 3,
    "amber": 4,
    "yellow": 4,
    "sky": 5,
    "cyan": 5,
    "ink": _PAPER_INK,
    "slate": _NEUTRAL_ACCENT,
    "neutral": _NEUTRAL_ACCENT,
    "gray": _NEUTRAL_ACCENT,
    "grey": _NEUTRAL_ACCENT,
}

NodeShape = Literal["card", "box", "pill", "diamond", "ellipse"]
PortName = Literal["auto", "left", "right", "top", "bottom"]
RouteName = Literal["auto", "straight", "hv", "vh", "hvh", "vhv", "curve"]
ThemeName = Literal["cards", "editorial", "nature", "minimal"]
FontStyle = Literal["sans", "serif"]
GroupStyle = Literal["box", "band", "bracket"]


# ---------------------------------------------------------------------------
# Color & optical weight utilities
# ---------------------------------------------------------------------------


def _blend_with_white(color: str, strength: float) -> str:
    """Blend `color` with pure white (`strength=1.0` -> `color`, `0.0` -> white)."""
    r, g, b = mcolors.to_rgb(color)
    return mcolors.to_hex((1.0 - strength + strength * r, 1.0 - strength + strength * g, 1.0 - strength + strength * b))


def _resolve_accent(accent: int | str | None, palette_colors: list[str]) -> str:
    if accent is None:
        return _NEUTRAL_ACCENT
    if isinstance(accent, int):
        return palette_colors[accent % len(palette_colors)]
    key = accent.strip().lower()
    if key in _SEMANTIC_ACCENTS:
        mapped = _SEMANTIC_ACCENTS[key]
        if isinstance(mapped, int):
            return palette_colors[mapped % len(palette_colors)]
        return mapped
    return accent


def _theme_for_accent(accent: int | str | None, palette_colors: list[str]) -> dict[str, str]:
    base = _resolve_accent(accent, palette_colors)
    is_neutral = base.lower() == _NEUTRAL_ACCENT.lower()
    return {
        "accent": base,
        "fill": "#F8FAFC" if is_neutral else _blend_with_white(base, 0.06),
        "nature_fill": "#F1F5F9" if is_neutral else _blend_with_white(base, 0.11),
        "header_tint": "#EEF2F6" if is_neutral else _blend_with_white(base, 0.10),
        "tag_fill": "#EEF2F6" if is_neutral else _blend_with_white(base, 0.10),
        "pill_edge": "#94A3B8" if is_neutral else _blend_with_white(base, 0.45),
        "group_fill": "#F1F5F9" if is_neutral else _blend_with_white(base, 0.045),
        "border": "#94A3B8" if is_neutral else base,
        "nature_border": "#94A3B8" if is_neutral else _blend_with_white(base, 0.55),
    }


def _relative_luminance(hex_color: str) -> float:
    r, g, b = mcolors.to_rgb(hex_color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


_MATH_SPAN_RE = re.compile(r"\$([^$]+)\$")


def _boldify_math(text: str) -> str:
    """Wrap inline `$...$` math in `\\boldsymbol{...}` so math blends into bold headings."""
    if "$" not in text:
        return text

    def _repl(match: re.Match[str]) -> str:
        inner = match.group(1)
        stripped = inner.lstrip()
        if stripped.startswith((r"\boldsymbol", r"\mathbf", r"\bm")):
            return match.group(0)
        return r"$\boldsymbol{" + inner + r"}$"

    return _MATH_SPAN_RE.sub(_repl, text)


def _math_pe(color: str, stroke: float = 0.22) -> list | None:
    """Harmonized optical stroke weight matching astrostyle's plot labels & ticks."""
    if mpl.rcParams.get("text.usetex", False) or stroke <= 0:
        return None
    return [pe.Stroke(linewidth=stroke, foreground=color), pe.Normal()]


# ---------------------------------------------------------------------------
# Composable content blocks
# ---------------------------------------------------------------------------


@dataclass
class Text:
    """Plain or LaTeX text block inside a node."""

    text: str
    align: Literal["left", "center", "right"] = "left"
    bold: bool = False
    muted: bool = False
    fontsize_scale: float = 1.0
    linespacing: float = 1.34


@dataclass
class Bullets:
    """Bulleted list block with clean hanging indent and spacing."""

    items: Sequence[str]
    bullet: str = "\u2022"
    fontsize_scale: float = 1.0
    linespacing: float = 1.38
    item_gap: float = 0.055


@dataclass
class Equation:
    """Centered paper-style LaTeX equation callout inside a node."""

    latex: str
    accent: int | str | None = None
    fontsize_scale: float = 1.0
    linespacing: float = 1.38
    fill: str = "white"
    framed: bool = True


@dataclass
class AnnotatedEquation:
    """Equation with pixel-aligned colored brackets and straight-priority term tags.

    Each element of `segments` is either:
    - `(latex,)` or `(latex, None, None)` for unannotated operators (`=`, `+`), or
    - `(latex, tag_label, accent)` for an annotated physical term.
    """

    segments: Sequence[tuple[str] | tuple[str, str | None, int | str | None]]
    fontsize_scale: float = 1.0
    tag_fontsize_scale: float = 1.0


@dataclass
class Columns:
    """Horizontal multi-column summary strip with optional vertical dividers.

    Each item is `(header, body, accent)` or `(header, body, accent, weight)`.
    """

    items: Sequence[tuple]
    dividers: bool = True
    fontsize_scale: float = 1.0


@dataclass
class PlotSlot:
    """Embedded mini Matplotlib axes inside a flowchart node."""

    height: float = 0.95
    name: str | None = None
    plot_fn: Callable[[mpl.axes.Axes], None] | None = None
    pad_x: float = 0.12
    pad_top: float = 0.03
    pad_bottom: float = 0.10
    title: str | None = None
    polish_plot: bool = False


Block = Text | Bullets | Equation | AnnotatedEquation | Columns | PlotSlot


# ---------------------------------------------------------------------------
# Internal graph entities
# ---------------------------------------------------------------------------


@dataclass
class _NodeSpec:
    node_id: str
    title: str
    subtitle: str
    body: list[Block]
    row: int | None
    col: int | None
    rowspan: int
    colspan: int
    badge: str | None
    accent: int | str | None
    shape: NodeShape
    linestyle: str
    min_height: float | None
    region: Literal["grid", "banner", "footer"] = "grid"


@dataclass
class _EdgeSpec:
    src: str
    dst: str
    label: str
    src_port: PortName
    dst_port: PortName
    src_offset: float
    dst_offset: float
    route: RouteName
    rad: float
    accent: int | str | None
    linestyle: str
    label_pos: float
    label_offset: tuple[float, float]
    bidirectional: bool
    loop_drop: float | None = None


@dataclass
class _GroupSpec:
    label: str
    nodes: list[str]
    accent: int | str | None
    linestyle: str
    pad: float | None
    label_loc: Literal["top-left", "top-center", "bottom-left"]
    style: GroupStyle = "box"


# ---------------------------------------------------------------------------
# Typography & geometry helpers
# ---------------------------------------------------------------------------


def _apply_diagram_fonts(font: FontStyle, usetex_enabled: bool) -> None:
    """Configure crisp sans-serif UI/prose + paper-style STIX serif equations."""
    if usetex_enabled:
        return
    if font == "sans":
        mpl.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Helvetica", "Arial"],
            "mathtext.fontset": "stix",
            "mathtext.rm": "serif",
            "mathtext.it": "serif:italic",
            "mathtext.bf": "serif:bold",
        })
    else:
        mpl.rcParams.update({
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "mathtext.rm": "serif",
            "mathtext.it": "serif:italic",
            "mathtext.bf": "serif:bold",
        })


def _flowchart_metrics(width: float, text_scale: float, context: str, font: FontStyle = "serif") -> dict[str, float]:
    """Unified paper+presentation flowchart typography scaled smoothly with width."""
    ctx = {"paper": 1.0, "talk": 1.12, "poster": 1.28}.get(context, 1.0)
    if width <= SINGLE_COL + 0.4:
        scale = 0.90 * text_scale * ctx
    elif width > DOUBLE_COL:
        scale = ((width / DOUBLE_COL) ** 0.58) * text_scale * ctx
    else:
        scale = ((width / DOUBLE_COL) ** 0.45) * text_scale * ctx

    # STIX serif has a more compact x-height than DejaVu Sans, so bump pt size ~16% for equal visual presence
    fam_boost = 1.16 if font == "serif" else 1.0
    pt_to_in = 1.0 / 72.0
    title_fs = round(9.6 * fam_boost * scale, 2)
    body_fs = round(8.5 * fam_boost * scale, 2)
    eq_fs = round(9.7 * (1.06 if font == "serif" else 1.0) * scale, 2)
    banner_eq_fs = round(11.8 * (1.06 if font == "serif" else 1.0) * scale, 2)
    tag_fs = round(8.1 * fam_boost * scale, 2)
    badge_fs = round(8.4 * fam_boost * scale, 2)
    group_fs = round(8.6 * fam_boost * scale, 2)

    return {
        "scale": scale,
        "title_fs": title_fs,
        "body_fs": body_fs,
        "eq_fs": eq_fs,
        "banner_eq_fs": banner_eq_fs,
        "tag_fs": tag_fs,
        "badge_fs": badge_fs,
        "group_fs": group_fs,
        "text_stroke": 0.18 if font == "serif" else 0.0,
        "eq_stroke": 0.24 if font == "serif" else 0.26,
        "muted_stroke": 0.13 if font == "serif" else 0.0,
        "lw": round(max(1.25, 1.35 * (scale ** 0.35)), 2),
        "arrow_lw": round(max(1.45, 1.55 * (scale ** 0.35)), 2),
        "header_h": round(max(0.34, title_fs * pt_to_in * 2.35), 3),
        "pad_x": round(max(0.10, 0.11 * scale), 3),
        "pad_y": round(max(0.08, 0.095 * scale), 3),
        "block_gap": round(max(0.075, 0.085 * scale), 3),
        "radius": round(max(0.06, 0.07 * scale), 3),
        "pill_radius": round(max(0.045, 0.052 * scale), 3),
        "col_gap": round(max(0.30, 0.35 * scale), 3),
        "row_gap": round(max(0.32, 0.36 * scale), 3),
        "margin": round(max(0.14, 0.17 * scale), 3),
        "group_pad": round(max(0.11, 0.125 * scale), 3),
        "group_header_h": round(max(0.22, group_fs * pt_to_in * 2.05), 3),
        "loop_drop": round(max(0.38, 0.44 * scale), 3),
    }


def _normalize_body(body: Sequence[Block | str] | Block | str | None) -> list[Block]:
    if body is None:
        return []
    if isinstance(body, (str, Text, Bullets, Equation, AnnotatedEquation, Columns, PlotSlot)):
        items: Sequence[Block | str] = [body]
    else:
        items = body
    return [Text(item) if isinstance(item, str) else item for item in items]


def _measure_text(
    fig: mpl.figure.Figure,
    ax: mpl.axes.Axes,
    text: str,
    *,
    fontsize: float,
    fontweight: str = "normal",
    linespacing: float = 1.34,
) -> tuple[float, float]:
    """Measure `(width_in, height_in)` of a Matplotlib text string in inch data coords."""
    t = ax.text(
        0.0,
        0.0,
        text,
        fontsize=fontsize,
        fontweight=fontweight,
        linespacing=linespacing,
        ha="left",
        va="bottom",
        alpha=0.0,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bb = t.get_window_extent(renderer=renderer)
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    t.remove()
    return max(0.0, float(x1 - x0)), max(0.0, float(y1 - y0))


def _format_bullets(block: Bullets) -> list[str]:
    formatted: list[str] = []
    for raw in block.items:
        lines = raw.split("\n")
        head = f"{block.bullet} {lines[0]}"
        if len(lines) > 1:
            rest = "\n".join(f"   {ln}" for ln in lines[1:])
            formatted.append(f"{head}\n{rest}")
        else:
            formatted.append(head)
    return formatted


def _resolve_tag_layout(
    spans: list[tuple[float, float, str, str, float]],
    x_min: float,
    x_max: float,
    min_gap: float,
) -> tuple[list[tuple[float, int]], int]:
    """Keep wide-bracket tags dead-center (`x == target`), shifting only colliding neighbors.

    Falls back cleanly to two tiers if tags cannot fit in one row inside `[x_min, x_max]`.
    """
    n = len(spans)
    if n == 0:
        return [], 0

    widths = [s[4] for s in spans]
    targets = [0.5 * (s[0] + s[1]) for s in spans]

    def _pack_1d(idxs: list[int]) -> tuple[dict[int, float], bool]:
        if not idxs:
            return {}, True
        total_req = sum(widths[i] for i in idxs) + min_gap * max(0, len(idxs) - 1)
        if total_req > (x_max - x_min) + 1e-6:
            return {}, False
        xs = [max(x_min + 0.5 * widths[i], min(x_max - 0.5 * widths[i], targets[i])) for i in idxs]
        # Forward sweep pushes only colliding right-hand neighbors, keeping left wide brackets straight
        for k in range(1, len(idxs)):
            req = xs[k - 1] + 0.5 * widths[idxs[k - 1]] + min_gap + 0.5 * widths[idxs[k]]
            if xs[k] < req:
                xs[k] = req
        # Pull back minimally from the right boundary only if needed
        if xs[-1] + 0.5 * widths[idxs[-1]] > x_max:
            xs[-1] = x_max - 0.5 * widths[idxs[-1]]
            for k in range(len(idxs) - 2, -1, -1):
                lim = xs[k + 1] - 0.5 * widths[idxs[k + 1]] - min_gap - 0.5 * widths[idxs[k]]
                if xs[k] > lim:
                    xs[k] = lim
        return {i: x for i, x in zip(idxs, xs)}, True

    pos_single, ok = _pack_1d(list(range(n)))
    if ok:
        return [(pos_single[i], 0) for i in range(n)], 1

    even_idxs = [i for i in range(n) if i % 2 == 0]
    odd_idxs = [i for i in range(n) if i % 2 == 1]
    p_even, ok_e = _pack_1d(even_idxs)
    p_odd, ok_o = _pack_1d(odd_idxs)
    if ok_e and ok_o:
        return [(p_even[i], 0) if i in p_even else (p_odd[i], 1) for i in range(n)], 2

    out = []
    for tier, grp in enumerate((even_idxs, odd_idxs)):
        if not grp:
            continue
        step = (x_max - x_min) / max(len(grp), 1)
        for k, i in enumerate(grp):
            out.append((i, x_min + (k + 0.5) * step, tier))
    out.sort(key=lambda t: t[0])
    return [(x, tier) for _, x, tier in out], 2


# ---------------------------------------------------------------------------
# Automatic DAG topological layering
# ---------------------------------------------------------------------------


def _auto_assign_grid(
    nodes: list[_NodeSpec],
    edges: list[_EdgeSpec],
    orientation: Literal["horizontal", "vertical"],
) -> None:
    """Assign `(row, col)` to grid nodes missing explicit coordinates via DAG layering."""
    grid_nodes = [n for n in nodes if n.region == "grid"]
    if not grid_nodes or not any(n.row is None or n.col is None for n in grid_nodes):
        return

    node_ids = [n.node_id for n in grid_nodes]
    id_set = set(node_ids)
    order_idx = {nid: i for i, nid in enumerate(node_ids)}

    adj_all: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        if e.src in id_set and e.dst in id_set and e.src != e.dst:
            adj_all[e.src].append(e.dst)

    visited: set[str] = set()
    in_stack: set[str] = set()
    back_edges: set[tuple[str, str]] = set()

    def _dfs(u: str) -> None:
        visited.add(u)
        in_stack.add(u)
        for v in adj_all[u]:
            if v in in_stack:
                back_edges.add((u, v))
            elif v not in visited:
                _dfs(v)
        in_stack.remove(u)

    for nid in node_ids:
        if nid not in visited:
            _dfs(nid)

    adj: dict[str, list[str]] = defaultdict(list)
    indeg: dict[str, int] = {nid: 0 for nid in node_ids}
    for e in edges:
        if e.src in id_set and e.dst in id_set and e.src != e.dst and (e.src, e.dst) not in back_edges:
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1

    depth: dict[str, int] = {nid: 0 for nid in node_ids}
    q = deque(sorted((nid for nid, d in indeg.items() if d == 0), key=lambda k: order_idx[k]))
    while q:
        u = q.popleft()
        for v in adj[u]:
            depth[v] = max(depth[v], depth[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    by_layer: dict[int, list[_NodeSpec]] = defaultdict(list)
    for n in grid_nodes:
        by_layer[depth[n.node_id]].append(n)

    for layer, layer_nodes in sorted(by_layer.items()):
        layer_nodes.sort(key=lambda n: order_idx[n.node_id])
        for lane, n in enumerate(layer_nodes):
            if orientation == "horizontal":
                if n.col is None:
                    n.col = layer
                if n.row is None:
                    n.row = lane
            else:
                if n.row is None:
                    n.row = layer
                if n.col is None:
                    n.col = lane


# ---------------------------------------------------------------------------
# Connector routing
# ---------------------------------------------------------------------------


def _port_point(box: tuple[float, float, float, float], port: str, offset: float = 0.0) -> tuple[float, float]:
    x, y, w, h = box
    off = max(-0.42, min(0.42, offset))
    if port == "left":
        return x, y + (0.5 + off) * h
    if port == "right":
        return x + w, y + (0.5 + off) * h
    if port == "top":
        return x + (0.5 + off) * w, y + h
    if port == "bottom":
        return x + (0.5 + off) * w, y
    return x + 0.5 * w, y + 0.5 * h


def _choose_ports_and_route(
    src_box: tuple[float, float, float, float],
    dst_box: tuple[float, float, float, float],
    edge: _EdgeSpec,
) -> tuple[tuple[float, float], tuple[float, float], str, str, str]:
    sx, sy, sw, sh = src_box
    dx, dy, dw, dh = dst_box
    scx, scy = sx + 0.5 * sw, sy + 0.5 * sh
    dcx, dcy = dx + 0.5 * dw, dy + 0.5 * dh

    x_overlap = min(sx + sw, dx + dw) - max(sx, dx)
    y_overlap = min(sy + sh, dy + dh) - max(sy, dy)

    sp = edge.src_port
    dp = edge.dst_port
    route = edge.route

    if sp == "auto" and dp == "auto":
        if y_overlap > 0.25 * min(sh, dh) and abs(dcx - scx) > 0.5 * (sw + dw) - 0.05:
            sp, dp = ("right", "left") if dcx > scx else ("left", "right")
            if route == "auto":
                route = "straight"
        elif x_overlap > 0.25 * min(sw, dw) and abs(dcy - scy) > 0.5 * (sh + dh) - 0.05:
            sp, dp = ("top", "bottom") if dcy > scy else ("bottom", "top")
            if route == "auto":
                route = "straight"
        else:
            if abs(dcx - scx) >= abs(dcy - scy):
                sp = "right" if dcx >= scx else "left"
                dp = "top" if dcy < scy else "bottom"
                if route == "auto":
                    route = "hv"
            else:
                sp = "bottom" if dcy < scy else "top"
                dp = "left" if dcx >= scx else "right"
                if route == "auto":
                    route = "vh"
    else:
        if sp == "auto":
            sp = ("right" if dcx >= scx else "left") if abs(dcx - scx) >= abs(dcy - scy) else ("top" if dcy >= scy else "bottom")
        if dp == "auto":
            dp = ("left" if dcx >= scx else "right") if abs(dcx - scx) >= abs(dcy - scy) else ("bottom" if dcy >= scy else "top")
        if route == "auto":
            if (sp == "bottom" and dp == "bottom") or (sp == "top" and dp == "top"):
                route = "vhv"
            elif (sp == "left" and dp == "left") or (sp == "right" and dp == "right"):
                route = "hvh"
            elif (sp in ("left", "right") and dp in ("left", "right")) and abs(scy - dcy) < 0.18:
                route = "straight"
            elif (sp in ("top", "bottom") and dp in ("top", "bottom")) and abs(scx - dcx) < 0.18:
                route = "straight"
            elif sp in ("left", "right") and dp in ("top", "bottom"):
                route = "hv"
            elif sp in ("top", "bottom") and dp in ("left", "right"):
                route = "vh"
            elif sp in ("left", "right") and dp in ("left", "right"):
                route = "hvh"
            else:
                route = "vhv"

    p1 = _port_point(src_box, sp, edge.src_offset)
    p2 = _port_point(dst_box, dp, edge.dst_offset)
    if sp in ("top", "bottom") and dp in ("top", "bottom") and sp != dp and edge.src_offset == 0.0 and edge.dst_offset == 0.0:
        if x_overlap > 0.25 * min(sw, dw):
            shared_x = 0.5 * (max(sx, dx) + min(sx + sw, dx + dw))
            p1 = (shared_x, p1[1])
            p2 = (shared_x, p2[1])
    elif sp in ("left", "right") and dp in ("left", "right") and sp != dp and edge.src_offset == 0.0 and edge.dst_offset == 0.0:
        if y_overlap > 0.25 * min(sh, dh):
            shared_y = 0.5 * (max(sy, dy) + min(sy + sh, dy + dh))
            p1 = (p1[0], shared_y)
            p2 = (p2[0], shared_y)

    return p1, p2, route, sp, dp


def _rounded_polyline_path(points: list[tuple[float, float]], corner_r: float = 0.08) -> MplPath:
    """Build a smooth rounded-corner Matplotlib Path through orthogonal waypoints."""
    if len(points) <= 2:
        return MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))

    verts: list[tuple[float, float]] = [points[0]]
    codes: list[int] = [MplPath.MOVETO]
    for i in range(1, len(points) - 1):
        p_prev = np.asarray(points[i - 1], dtype=float)
        p_cur = np.asarray(points[i], dtype=float)
        p_next = np.asarray(points[i + 1], dtype=float)
        v1 = p_cur - p_prev
        v2 = p_next - p_cur
        l1 = float(np.hypot(v1[0], v1[1]))
        l2 = float(np.hypot(v2[0], v2[1]))
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        r = min(corner_r, 0.38 * l1, 0.38 * l2)
        a = p_cur - (v1 / l1) * r
        b = p_cur + (v2 / l2) * r
        verts.extend([(float(a[0]), float(a[1])), (float(p_cur[0]), float(p_cur[1])), (float(b[0]), float(b[1]))])
        codes.extend([MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3])
    verts.append(points[-1])
    codes.append(MplPath.LINETO)
    return MplPath(verts, codes)


def _point_along_polyline(points: list[tuple[float, float]], frac: float) -> tuple[float, float]:
    pts = [np.asarray(p, dtype=float) for p in points]
    segs = [float(np.hypot(*(pts[i + 1] - pts[i]))) for i in range(len(pts) - 1)]
    total = sum(segs)
    if total <= 1e-9:
        return float(pts[0][0]), float(pts[0][1])
    target = max(0.0, min(1.0, frac)) * total
    acc = 0.0
    for i, seg_len in enumerate(segs):
        if acc + seg_len >= target or i == len(segs) - 1:
            t = 0.0 if seg_len <= 1e-9 else (target - acc) / seg_len
            p = pts[i] + t * (pts[i + 1] - pts[i])
            return float(p[0]), float(p[1])
        acc += seg_len
    return float(pts[-1][0]), float(pts[-1][1])


# ---------------------------------------------------------------------------
# Main Flowchart builder
# ---------------------------------------------------------------------------


class Flowchart:
    """Declarative, auto-measured flowchart builder for papers and presentations.

    Pairs crisp sans-serif UI/prose (`DejaVu Sans`) with authentic paper-style
    STIX serif equations (`usetex="auto"` supported), seamless clipped card
    headers, straight-priority equation brackets, and four adaptable themes:
    `"cards"` (default), `"editorial"`, `"nature"`, and `"minimal"`.
    """

    def __init__(
        self,
        width: float | None = None,
        *,
        height: float | None = None,
        theme: ThemeName = "cards",
        font: FontStyle = "serif",
        orientation: Literal["horizontal", "vertical"] = "horizontal",
        col_widths: Sequence[float] | None = None,
        col_gap: float | None = None,
        row_gap: float | None = None,
        margin: float | None = None,
        **style_kwargs,
    ) -> None:
        self._explicit_width = width
        self._explicit_height = height
        self.theme: ThemeName = theme
        self.font: FontStyle = font
        self.orientation = orientation
        self.col_widths = list(col_widths) if col_widths is not None else None
        self._col_gap_override = col_gap
        self._row_gap_override = row_gap
        self._margin_override = margin
        self._style_kwargs = dict(style_kwargs)

        self._nodes: list[_NodeSpec] = []
        self._node_map: dict[str, _NodeSpec] = {}
        self._edges: list[_EdgeSpec] = []
        self._groups: list[_GroupSpec] = []

        self.fig: mpl.figure.Figure | None = None
        self.ax: mpl.axes.Axes | None = None
        self.node_boxes: dict[str, tuple[float, float, float, float]] = {}
        self.plot_axes: dict[str, mpl.axes.Axes] = {}

    def node(
        self,
        node_id: str,
        *,
        title: str = "",
        subtitle: str = "",
        body: Sequence[Block | str] | Block | str | None = None,
        row: int | None = None,
        col: int | None = None,
        rowspan: int = 1,
        colspan: int = 1,
        badge: str | None = None,
        accent: int | str | None = 0,
        shape: NodeShape = "card",
        linestyle: str = "-",
        min_height: float | None = None,
    ) -> Flowchart:
        """Add a node/card to the flowchart grid (or auto-layered DAG if `row`/`col` omitted)."""
        if node_id in self._node_map:
            raise ValueError(f"Duplicate flowchart node id: {node_id!r}")
        spec = _NodeSpec(
            node_id=node_id,
            title=title,
            subtitle=subtitle,
            body=_normalize_body(body),
            row=row,
            col=col,
            rowspan=max(1, int(rowspan)),
            colspan=max(1, int(colspan)),
            badge=badge,
            accent=accent,
            shape=shape,
            linestyle=linestyle,
            min_height=min_height,
            region="grid",
        )
        self._nodes.append(spec)
        self._node_map[node_id] = spec
        return self

    def banner(
        self,
        node_id: str = "banner",
        *,
        title: str = "",
        subtitle: str = "",
        content: Sequence[Block | str] | Block | str | None = None,
        accent: int | str | None = "neutral",
        linestyle: str = "-",
        min_height: float | None = None,
    ) -> Flowchart:
        """Add a full-width top banner (e.g., physical generative model equation)."""
        if node_id in self._node_map:
            raise ValueError(f"Duplicate flowchart node id: {node_id!r}")
        spec = _NodeSpec(
            node_id=node_id,
            title=title,
            subtitle=subtitle,
            body=_normalize_body(content),
            row=None,
            col=None,
            rowspan=1,
            colspan=1,
            badge=None,
            accent=accent,
            shape="box",
            linestyle=linestyle,
            min_height=min_height,
            region="banner",
        )
        self._nodes.append(spec)
        self._node_map[node_id] = spec
        return self

    def footer(
        self,
        node_id: str = "footer",
        *,
        title: str = "",
        subtitle: str = "",
        content: Sequence[Block | str] | Block | str | None = None,
        accent: int | str | None = "neutral",
        linestyle: str = "-",
        min_height: float | None = None,
    ) -> Flowchart:
        """Add a full-width bottom strip (e.g., sampled parameters, priors, or outputs)."""
        if node_id in self._node_map:
            raise ValueError(f"Duplicate flowchart node id: {node_id!r}")
        spec = _NodeSpec(
            node_id=node_id,
            title=title,
            subtitle=subtitle,
            body=_normalize_body(content),
            row=None,
            col=None,
            rowspan=1,
            colspan=1,
            badge=None,
            accent=accent,
            shape="box",
            linestyle=linestyle,
            min_height=min_height,
            region="footer",
        )
        self._nodes.append(spec)
        self._node_map[node_id] = spec
        return self

    def group(
        self,
        label: str,
        nodes: Sequence[str],
        *,
        accent: int | str | None = "neutral",
        linestyle: str = "--",
        pad: float | None = None,
        label_loc: Literal["top-left", "top-center", "bottom-left"] = "top-left",
        style: GroupStyle | None = None,
    ) -> Flowchart:
        """Draw a labeled container wrapping a subset of nodes (box, borderless band, or bracket)."""
        default_style: GroupStyle = "bracket" if self.theme == "minimal" else ("band" if self.theme == "editorial" else "box")
        self._groups.append(
            _GroupSpec(
                label=label,
                nodes=list(nodes),
                accent=accent,
                linestyle=linestyle,
                pad=pad,
                label_loc=label_loc,
                style=style or default_style,
            )
        )
        return self

    def connect(
        self,
        src: str,
        dst: str,
        *,
        label: str = "",
        src_port: PortName = "auto",
        dst_port: PortName = "auto",
        src_offset: float = 0.0,
        dst_offset: float = 0.0,
        route: RouteName = "auto",
        rad: float = 0.18,
        accent: int | str | None = "neutral",
        linestyle: str = "-",
        label_pos: float = 0.5,
        label_offset: tuple[float, float] = (0.0, 0.0),
        bidirectional: bool = False,
        loop_drop: float | None = None,
    ) -> Flowchart:
        """Connect two nodes by id with smart anchor selection and haloed edge labels."""
        self._edges.append(
            _EdgeSpec(
                src=src,
                dst=dst,
                label=label,
                src_port=src_port,
                dst_port=dst_port,
                src_offset=src_offset,
                dst_offset=dst_offset,
                route=route,
                rad=rad,
                accent=accent,
                linestyle=linestyle,
                label_pos=label_pos,
                label_offset=label_offset,
                bidirectional=bidirectional,
                loop_drop=loop_drop,
            )
        )
        return self

    # ------------------------------------------------------------------
    # Measurement & rendering internals
    # ------------------------------------------------------------------

    def _measure_block(
        self,
        fig: mpl.figure.Figure,
        ax: mpl.axes.Axes,
        block: Block,
        inner_w: float,
        m: dict[str, float],
        palette_colors: list[str],
        *,
        eq_fs_override: float | None = None,
    ) -> dict:
        if isinstance(block, Text):
            is_pure_math = block.text.strip().startswith("$") and block.text.strip().endswith("$")
            base_fs = m["eq_fs"] * 0.94 if is_pure_math else m["body_fs"]
            fs = base_fs * block.fontsize_scale
            fw = "bold" if block.bold else "normal"
            tw, th = _measure_text(fig, ax, block.text, fontsize=fs, fontweight=fw, linespacing=block.linespacing)
            if tw > inner_w and inner_w > 0.2:
                fs *= max(0.74, (inner_w / tw) * 0.96)
                tw, th = _measure_text(fig, ax, block.text, fontsize=fs, fontweight=fw, linespacing=block.linespacing)
            return {"height": th + 0.02, "fs": fs, "tw": tw, "th": th, "is_pure_math": is_pure_math}

        if isinstance(block, Bullets):
            fs = m["body_fs"] * block.fontsize_scale
            lines = _format_bullets(block)
            item_heights: list[float] = []
            max_w = 0.0
            for item_txt in lines:
                tw, th = _measure_text(fig, ax, item_txt, fontsize=fs, linespacing=block.linespacing)
                max_w = max(max_w, tw)
                item_heights.append(th)
            if max_w > inner_w and inner_w > 0.2:
                fs *= max(0.74, (inner_w / max_w) * 0.96)
                item_heights = [
                    _measure_text(fig, ax, item_txt, fontsize=fs, linespacing=block.linespacing)[1]
                    for item_txt in lines
                ]
            gap = block.item_gap * m["scale"]
            total_h = sum(item_heights) + gap * max(0, len(item_heights) - 1) + 0.02
            return {"height": total_h, "fs": fs, "lines": lines, "item_heights": item_heights, "gap": gap}

        if isinstance(block, Equation):
            has_math = "$" in block.latex
            base_fs = m["eq_fs"] if has_math else m["body_fs"] * 0.97
            fs = (eq_fs_override if eq_fs_override is not None else base_fs) * block.fontsize_scale
            pad_x = 0.09 * m["scale"]
            pad_y = 0.075 * m["scale"]
            avail_w = max(0.3, inner_w - 2.0 * pad_x)
            tw, th = _measure_text(fig, ax, block.latex, fontsize=fs, linespacing=block.linespacing)
            if tw > avail_w:
                fs *= max(0.72, (avail_w / tw) * 0.96)
                tw, th = _measure_text(fig, ax, block.latex, fontsize=fs, linespacing=block.linespacing)
            return {"height": th + 2.0 * pad_y, "fs": fs, "pad_y": pad_y, "tw": tw, "th": th, "has_math": has_math}

        if isinstance(block, AnnotatedEquation):
            eq_fs = m["banner_eq_fs"] * block.fontsize_scale
            tag_fs = m["tag_fs"] * block.tag_fontsize_scale
            norm_segs: list[tuple[str, str | None, int | str | None]] = [
                (seg[0], None, None) if len(seg) == 1 else (seg[0], seg[1], seg[2])
                for seg in block.segments
            ]

            seg_dims = [_measure_text(fig, ax, s[0], fontsize=eq_fs) for s in norm_segs]
            total_w = sum(w for w, _ in seg_dims)
            if total_w > inner_w * 0.95 and total_w > 0:
                eq_fs *= max(0.72, (inner_w * 0.95) / total_w)
                seg_dims = [_measure_text(fig, ax, s[0], fontsize=eq_fs) for s in norm_segs]
                total_w = sum(w for w, _ in seg_dims)

            eq_h = max((h for _, h in seg_dims), default=0.22)
            tag_pad_x = 0.16 * m["scale"]
            tag_pad_y = 0.085 * m["scale"]
            tag_dims: list[tuple[float, float]] = []
            for _, lbl, _ in norm_segs:
                if lbl:
                    lw, lh = _measure_text(fig, ax, lbl, fontsize=tag_fs, fontweight="bold")
                    tag_dims.append((lw + tag_pad_x, lh + tag_pad_y))
                else:
                    tag_dims.append((0.0, 0.0))

            cur_x = -0.5 * total_w
            preview_spans: list[tuple[float, float, str, str, float]] = []
            for (_, lbl, acc), (sw, _), (tw, _) in zip(norm_segs, seg_dims, tag_dims):
                if lbl:
                    preview_spans.append((cur_x, cur_x + sw, lbl, _resolve_accent(acc, palette_colors), tw))
                cur_x += sw
            min_gap = 0.10 * m["scale"]
            tag_layout, n_tiers = _resolve_tag_layout(
                preview_spans, -0.5 * inner_w, 0.5 * inner_w, min_gap=min_gap
            )
            tag_h = max((h for _, h in tag_dims), default=0.19)
            bracket_drop = 0.11 * m["scale"]
            leader_h = 0.12 * m["scale"]
            tier_step = tag_h + 0.07 * m["scale"]
            total_h = (
                eq_h
                + bracket_drop
                + leader_h
                + (tag_h if n_tiers >= 1 else 0.0)
                + (tier_step if n_tiers >= 2 else 0.0)
                + 0.04
            )
            return {
                "height": total_h,
                "eq_fs": eq_fs,
                "tag_fs": tag_fs,
                "norm_segs": norm_segs,
                "seg_dims": seg_dims,
                "total_w": total_w,
                "eq_h": eq_h,
                "tag_dims": tag_dims,
                "tag_h": tag_h,
                "bracket_drop": bracket_drop,
                "leader_h": leader_h,
                "tier_step": tier_step,
                "tag_layout": tag_layout,
                "n_tiers": n_tiers,
            }

        if isinstance(block, Columns):
            hdr_fs = m["body_fs"] * 0.96 * block.fontsize_scale
            body_fs = m["eq_fs"] * 0.98 * block.fontsize_scale
            col_entries = []
            weights: list[float] = []
            for item in block.items:
                if len(item) == 4:
                    hdr, btxt, acc, wt = item
                else:
                    hdr, btxt, acc = item
                    wt = 1.0
                col_entries.append((hdr, btxt, acc))
                weights.append(float(wt))
            w_sum = sum(weights) or 1.0
            col_ws = [inner_w * (wt / w_sum) for wt in weights]
            max_h = 0.0
            col_fs: list[tuple[float, float]] = []
            for (hdr, btxt, _), cw in zip(col_entries, col_ws):
                avail = max(0.25, cw - 0.12 * m["scale"])
                hfs, bfs = hdr_fs, body_fs
                hw, hh = _measure_text(fig, ax, hdr, fontsize=hfs, fontweight="bold")
                if hw > avail:
                    hfs *= max(0.72, (avail / hw) * 0.95)
                    hw, hh = _measure_text(fig, ax, hdr, fontsize=hfs, fontweight="bold")
                bw, bh = _measure_text(fig, ax, btxt, fontsize=bfs)
                if bw > avail:
                    bfs *= max(0.72, (avail / bw) * 0.95)
                    bw, bh = _measure_text(fig, ax, btxt, fontsize=bfs)
                col_fs.append((hfs, bfs))
                max_h = max(max_h, hh + bh + 0.08 * m["scale"])
            return {"height": max_h + 0.04, "entries": col_entries, "col_ws": col_ws, "col_fs": col_fs}

        if isinstance(block, PlotSlot):
            title_h = 0.0
            title_fs = m["tag_fs"]
            if block.title:
                _, title_h = _measure_text(fig, ax, block.title, fontsize=title_fs, fontweight="bold")
                title_h += 0.07 * m["scale"]
            total_h = block.height + block.pad_top + block.pad_bottom + title_h
            return {"height": total_h, "title_h": title_h, "title_fs": title_fs}

        return {"height": 0.2}

    def _measure_node(
        self,
        fig: mpl.figure.Figure,
        ax: mpl.axes.Axes,
        spec: _NodeSpec,
        box_w: float,
        m: dict[str, float],
        palette_colors: list[str],
    ) -> dict:
        pad_x = m["pad_x"]
        pad_y = m["pad_y"]
        gap = m["block_gap"]

        is_card = spec.shape == "card" and bool(spec.title)
        has_header_bar = is_card and self.theme in ("cards", "minimal")
        has_stripe_header = is_card and self.theme == "editorial"
        has_inline_header = (not has_header_bar) and bool(spec.title or spec.subtitle)
        header_h = m["header_h"] if has_header_bar else (0.085 * m["scale"] if has_stripe_header else 0.0)

        # Auto-fit card header title so it never overflows the right edge
        fitted_title_fs = m["title_fs"]
        if has_header_bar and spec.title:
            left_offset = pad_x + (0.38 * m["scale"] if spec.badge else 0.0)
            avail_title_w = max(0.4, box_w - left_offset - pad_x)
            tw, _ = _measure_text(fig, ax, spec.title, fontsize=fitted_title_fs, fontweight="bold")
            if tw > avail_title_w:
                fitted_title_fs *= max(0.75, (avail_title_w / tw) * 0.96)

        inline_h = 0.0
        inline_title_fs = m["title_fs"] * (1.02 if self.theme in ("editorial", "nature") and is_card else 0.96)
        inline_sub_fs = m["tag_fs"]
        if has_inline_header:
            if spec.title:
                avail_it = max(0.4, box_w - 2.0 * pad_x)
                title_meas = _boldify_math(spec.title)
                tw_it, th = _measure_text(fig, ax, title_meas, fontsize=inline_title_fs, fontweight="bold")
                if tw_it > avail_it:
                    inline_title_fs *= max(0.75, (avail_it / tw_it) * 0.96)
                    _, th = _measure_text(fig, ax, title_meas, fontsize=inline_title_fs, fontweight="bold")
            else:
                th = 0.0
            sh = _measure_text(fig, ax, spec.subtitle, fontsize=inline_sub_fs)[1] if spec.subtitle else 0.0
            inline_h = max(th, sh) + 0.07 * m["scale"]

        if spec.shape == "diamond":
            inner_w = max(0.4, box_w * 0.54)
        elif spec.shape == "ellipse":
            inner_w = max(0.4, box_w * 0.72)
        else:
            inner_w = max(0.4, box_w - 2.0 * pad_x)

        block_infos = [self._measure_block(fig, ax, blk, inner_w, m, palette_colors) for blk in spec.body]

        # Harmonize font size across multiple math Equation blocks inside the same node
        math_eq_idxs = [
            i for i, (blk, bi) in enumerate(zip(spec.body, block_infos))
            if isinstance(blk, Equation) and bi.get("has_math", False) and blk.fontsize_scale == 1.0
        ]
        if len(math_eq_idxs) >= 2:
            shared_fs = min(block_infos[i]["fs"] for i in math_eq_idxs)
            for i in math_eq_idxs:
                if abs(block_infos[i]["fs"] - shared_fs) > 0.15:
                    block_infos[i] = self._measure_block(
                        fig, ax, spec.body[i], inner_w, m, palette_colors, eq_fs_override=shared_fs
                    )

        body_h = sum(b["height"] for b in block_infos) + gap * max(0, len(block_infos) - 1)

        if spec.shape == "diamond":
            content_h = inline_h + body_h + (gap if inline_h and body_h else 0.0)
            req_h = max(content_h * 1.95 + 0.16, 0.72 * m["scale"])
        elif spec.shape == "ellipse":
            content_h = inline_h + body_h + (gap if inline_h and body_h else 0.0)
            req_h = max(content_h * 1.48 + 0.14, 0.56 * m["scale"])
        elif spec.shape == "pill":
            content_h = inline_h + body_h + (gap if inline_h and body_h else 0.0)
            req_h = max(content_h + 2.0 * pad_y, 0.44 * m["scale"])
        else:
            req_h = header_h + inline_h + body_h + 2.0 * pad_y + (0.04 * m["scale"] if has_inline_header and body_h else 0.0)

        if spec.min_height is not None:
            req_h = max(req_h, float(spec.min_height))

        return {
            "req_h": req_h,
            "header_h": header_h,
            "has_header_bar": has_header_bar,
            "has_stripe_header": has_stripe_header,
            "has_inline_header": has_inline_header,
            "fitted_title_fs": fitted_title_fs,
            "inline_h": inline_h,
            "inline_title_fs": inline_title_fs,
            "inline_sub_fs": inline_sub_fs,
            "inner_w": inner_w,
            "blocks": block_infos,
            "body_h": body_h,
        }

    def _draw_node(
        self,
        fig: mpl.figure.Figure,
        ax: mpl.axes.Axes,
        spec: _NodeSpec,
        box: tuple[float, float, float, float],
        info: dict,
        m: dict[str, float],
        palette_colors: list[str],
        canvas_w: float,
        canvas_h: float,
        meta_texts: list[tuple[str, mpl.text.Text]],
        meta_tags: list[tuple[str, mpl.text.Text]],
    ) -> None:
        x, y, w, h = box
        theme = _theme_for_accent(spec.accent, palette_colors)
        rad = 0.0 if self.theme == "minimal" else (0.035 * m["scale"] if self.theme == "editorial" else m["radius"])
        lw = m["lw"]

        # Choose fill/border according to active theme
        if spec.region in ("banner", "footer"):
            card_fc = theme["fill"]
            card_ec = theme["border"]
        elif self.theme == "editorial":
            card_fc = "white"
            card_ec = _PAPER_INK
        elif self.theme == "nature":
            card_fc = theme["nature_fill"]
            card_ec = theme["nature_border"]
        elif self.theme == "minimal":
            card_fc = "white"
            card_ec = _PAPER_INK
        else:
            card_fc = theme["fill"]
            card_ec = theme["border"]

        # 1. Node outer shape + seamless clipped header
        if spec.shape in ("card", "box"):
            if rad > 0:
                fill_patch = FancyBboxPatch(
                    (x, y),
                    w,
                    h,
                    boxstyle=f"round,pad=0.0,rounding_size={rad}",
                    facecolor=card_fc,
                    edgecolor="none",
                    zorder=2.0,
                )
                border_patch = FancyBboxPatch(
                    (x, y),
                    w,
                    h,
                    boxstyle=f"round,pad=0.0,rounding_size={rad}",
                    facecolor="none",
                    edgecolor=card_ec,
                    linewidth=lw,
                    linestyle=spec.linestyle,
                    zorder=2.8,
                )
            else:
                fill_patch = Rectangle((x, y), w, h, facecolor=card_fc, edgecolor="none", zorder=2.0)
                border_patch = Rectangle((x, y), w, h, facecolor="none", edgecolor=card_ec, linewidth=lw, linestyle=spec.linestyle, zorder=2.8)

            ax.add_patch(fill_patch)

            if info["has_header_bar"]:
                hh = info["header_h"]
                if self.theme == "cards":
                    hdr_fc = theme["accent"]
                    title_col = "white" if _relative_luminance(hdr_fc) < 0.68 else _INK
                else:  # minimal
                    hdr_fc = theme["header_tint"]
                    title_col = _PAPER_INK

                hdr_rect = Rectangle(
                    (x - 0.02, y + h - hh),
                    w + 0.04,
                    hh + 0.02,
                    facecolor=hdr_fc,
                    edgecolor="none",
                    zorder=2.4,
                )
                ax.add_patch(hdr_rect)
                hdr_rect.set_clip_path(fill_patch)

                if self.theme == "minimal":
                    ax.plot([x, x + w], [y + h - hh, y + h - hh], color=theme["accent"], lw=lw * 1.1, zorder=2.9)

                hdr_cy = y + h - 0.5 * hh
                title_x = x + m["pad_x"]
                if spec.badge:
                    if self.theme == "cards":
                        bx = x + m["pad_x"] + 0.095 * m["scale"]
                        t_badge = ax.text(
                            bx,
                            hdr_cy,
                            spec.badge,
                            color=theme["accent"],
                            fontsize=m["badge_fs"],
                            fontweight="bold",
                            ha="center",
                            va="center",
                            bbox=dict(boxstyle="circle,pad=0.22", facecolor="white", edgecolor="none"),
                            zorder=3.5,
                        )
                        meta_texts.append((spec.node_id, t_badge))
                        title_x = bx + 0.20 * m["scale"]
                    else:
                        badge_txt = spec.badge.zfill(2) if spec.badge.isdigit() else spec.badge
                        t_badge = ax.text(
                            title_x,
                            hdr_cy,
                            badge_txt,
                            color=theme["accent"],
                            fontsize=m["badge_fs"] * 1.02,
                            fontweight="bold",
                            ha="left",
                            va="center",
                            zorder=3.5,
                        )
                        meta_texts.append((spec.node_id, t_badge))
                        title_x += 0.24 * m["scale"]

                t_hdr = ax.text(
                    title_x,
                    hdr_cy,
                    _boldify_math(spec.title),
                    color=title_col,
                    fontsize=info["fitted_title_fs"],
                    fontweight="bold",
                    ha="left",
                    va="center",
                    zorder=3.5,
                )
                meta_texts.append((spec.node_id, t_hdr))

            elif info["has_stripe_header"]:
                sh = info["header_h"]
                stripe = Rectangle((x - 0.02, y + h - sh), w + 0.04, sh + 0.02, facecolor=theme["accent"], edgecolor="none", zorder=2.4)
                ax.add_patch(stripe)
                stripe.set_clip_path(fill_patch)

            ax.add_patch(border_patch)

        elif spec.shape == "pill":
            pill_r = min(0.49 * h, 0.35 * w)
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    w,
                    h,
                    boxstyle=f"round,pad=0.0,rounding_size={pill_r}",
                    facecolor=card_fc,
                    edgecolor=card_ec,
                    linewidth=lw,
                    linestyle=spec.linestyle,
                    zorder=2,
                )
            )
        elif spec.shape == "diamond":
            cx, cy = x + 0.5 * w, y + 0.5 * h
            ax.add_patch(
                Polygon(
                    [(cx, y + h), (x + w, cy), (cx, y), (x, cy)],
                    closed=True,
                    facecolor=card_fc,
                    edgecolor=card_ec,
                    linewidth=lw,
                    linestyle=spec.linestyle,
                    zorder=2,
                )
            )
        elif spec.shape == "ellipse":
            ax.add_patch(
                MplEllipse(
                    (x + 0.5 * w, y + 0.5 * h),
                    width=w,
                    height=h,
                    facecolor=card_fc,
                    edgecolor=card_ec,
                    linewidth=lw,
                    linestyle=spec.linestyle,
                    zorder=2,
                )
            )

        # 2. Inline header for non-card shapes / editorial / nature / banners / footers
        pad_x = m["pad_x"]
        pad_y = m["pad_y"]
        gap = m["block_gap"]

        if spec.shape in ("diamond", "ellipse", "pill"):
            total_inner_h = info["inline_h"] + info["body_h"] + (gap if info["inline_h"] and info["body_h"] else 0.0)
            cursor_y = y + 0.5 * h + 0.5 * total_inner_h
        else:
            cursor_y = y + h - info["header_h"] - pad_y

        if info["has_inline_header"]:
            hdr_y = cursor_y - 0.5 * info["inline_h"]
            if spec.title:
                title_str = f"{spec.badge}. {spec.title}" if (spec.badge and self.theme == "editorial") else spec.title
                centered_hdr = (spec.shape in ("diamond", "ellipse", "pill") or (self.theme == "nature" and spec.region == "grid")) and not spec.subtitle
                hdr_col = theme["accent"] if (self.theme == "nature" and spec.region == "grid") else _INK
                t_it = ax.text(
                    x + 0.5 * w if centered_hdr else x + pad_x,
                    hdr_y,
                    _boldify_math(title_str),
                    color=hdr_col,
                    fontsize=info["inline_title_fs"],
                    fontweight="bold",
                    ha="center" if centered_hdr else "left",
                    va="center",
                    zorder=3.5,
                )
                meta_texts.append((spec.node_id, t_it))
            if spec.subtitle:
                t_sub = ax.text(
                    x + w - pad_x,
                    hdr_y,
                    spec.subtitle,
                    color=_MUTED,
                    fontsize=info["inline_sub_fs"],
                    ha="right",
                    va="center",
                    path_effects=_math_pe(_MUTED, m["muted_stroke"]),
                    zorder=3.5,
                )
                meta_texts.append((spec.node_id, t_sub))
            cursor_y -= info["inline_h"] + (0.04 * m["scale"] if info["blocks"] else 0.0)

        # Evenly distribute modest spare vertical space across blocks inside equal-height row cards
        avail_body_h = max(0.0, cursor_y - (y + pad_y))
        n_blocks = len(spec.body)
        if spec.shape in ("card", "box") and n_blocks > 0 and avail_body_h > info["body_h"] + 0.03:
            extra = avail_body_h - info["body_h"]
            if n_blocks == 1:
                cursor_y -= 0.48 * extra
            else:
                step_bonus = min(0.16 * m["scale"], extra / (n_blocks + 0.6))
                cursor_y -= 0.30 * step_bonus
                gap = gap + step_bonus

        # 3. Render content blocks top-to-bottom
        inner_x = x + 0.5 * (w - info["inner_w"])
        inner_w = info["inner_w"]

        for blk, binfo in zip(spec.body, info["blocks"]):
            bh = binfo["height"]
            b_top = cursor_y
            b_bot = cursor_y - bh
            b_cy = 0.5 * (b_top + b_bot)

            if isinstance(blk, Text):
                align = "center" if (spec.shape in ("diamond", "ellipse", "pill") or (self.theme == "nature" and spec.region == "grid")) else blk.align
                tx = inner_x if align == "left" else (x + 0.5 * w if align == "center" else inner_x + inner_w)
                tcol = _MUTED if blk.muted else _INK
                txt_render = _boldify_math(blk.text) if blk.bold else blk.text
                if blk.bold:
                    pe_eff = None
                elif blk.muted:
                    pe_eff = _math_pe(tcol, m["muted_stroke"])
                elif binfo.get("is_pure_math", False):
                    pe_eff = _math_pe(tcol, m["eq_stroke"])
                else:
                    pe_eff = _math_pe(tcol, m["text_stroke"])
                t_obj = ax.text(
                    tx,
                    b_cy,
                    txt_render,
                    color=tcol,
                    fontsize=binfo["fs"],
                    fontweight="bold" if blk.bold else "normal",
                    ha=align,
                    va="center",
                    linespacing=blk.linespacing,
                    path_effects=pe_eff,
                    zorder=3.5,
                )
                meta_texts.append((spec.node_id, t_obj))

            elif isinstance(blk, Bullets):
                by_cur = b_top - 0.01
                for item_txt, ih in zip(binfo["lines"], binfo["item_heights"]):
                    t_b = ax.text(
                        inner_x,
                        by_cur,
                        item_txt,
                        color=_INK,
                        fontsize=binfo["fs"],
                        ha="left",
                        va="top",
                        linespacing=blk.linespacing,
                        path_effects=_math_pe(_INK, m["text_stroke"]),
                        zorder=3.5,
                    )
                    meta_texts.append((spec.node_id, t_b))
                    by_cur -= ih + binfo["gap"]

            elif isinstance(blk, Equation):
                eq_theme = _theme_for_accent(blk.accent if blk.accent is not None else spec.accent, palette_colors)
                if blk.framed:
                    ax.add_patch(
                        FancyBboxPatch(
                            (inner_x, b_bot),
                            inner_w,
                            bh,
                            boxstyle=f"round,pad=0.0,rounding_size={m['pill_radius']}",
                            facecolor=blk.fill,
                            edgecolor=eq_theme["pill_edge"],
                            linewidth=max(0.85, lw * 0.65),
                            zorder=3.0,
                        )
                    )
                t_eq = ax.text(
                    inner_x + 0.5 * inner_w,
                    b_cy,
                    blk.latex,
                    color=_INK,
                    fontsize=binfo["fs"],
                    ha="center",
                    va="center",
                    linespacing=blk.linespacing,
                    path_effects=_math_pe(_INK, m["eq_stroke"] if binfo.get("has_math", False) else m["text_stroke"]),
                    zorder=3.5,
                )
                meta_texts.append((spec.node_id, t_eq))

            elif isinstance(blk, AnnotatedEquation):
                eq_cy = b_top - 0.5 * binfo["eq_h"] - 0.01
                cur_x = inner_x + 0.5 * inner_w - 0.5 * binfo["total_w"]
                annotated_spans: list[tuple[float, float, str, dict[str, str], float]] = []
                for (latex_s, lbl, acc), (sw, _), (tw, _) in zip(binfo["norm_segs"], binfo["seg_dims"], binfo["tag_dims"]):
                    t_seg = ax.text(
                        cur_x,
                        eq_cy,
                        latex_s,
                        color=_INK,
                        fontsize=binfo["eq_fs"],
                        ha="left",
                        va="center",
                        path_effects=_math_pe(_INK, m["eq_stroke"] + 0.02),
                        zorder=3.5,
                    )
                    meta_texts.append((spec.node_id, t_seg))
                    if lbl:
                        annotated_spans.append((cur_x, cur_x + sw, lbl, _theme_for_accent(acc, palette_colors), tw))
                    cur_x += sw

                y_br = eq_cy - 0.5 * binfo["eq_h"] - binfo["bracket_drop"]
                tick_h = 0.045 * m["scale"]
                tag_base_y = y_br - binfo["leader_h"] - 0.5 * binfo["tag_h"]
                for (sx0, sx1, lbl, ttheme, _), (rel_cx, tier) in zip(annotated_spans, binfo["tag_layout"]):
                    tx = inner_x + 0.5 * inner_w + rel_cx
                    ty = tag_base_y - tier * binfo["tier_step"]
                    xm = 0.5 * (sx0 + sx1)
                    ax.plot(
                        [sx0 + 0.015, sx0 + 0.015, sx1 - 0.015, sx1 - 0.015],
                        [y_br + tick_h, y_br, y_br, y_br + tick_h],
                        color=ttheme["accent"],
                        lw=max(1.05, lw * 0.85),
                        zorder=3.1,
                    )
                    ax.plot(
                        [xm, tx],
                        [y_br, ty + 0.42 * binfo["tag_h"]],
                        color=ttheme["accent"],
                        lw=max(0.95, lw * 0.72),
                        zorder=3.1,
                    )
                    t_tag = ax.text(
                        tx,
                        ty,
                        lbl,
                        color=ttheme["accent"],
                        fontsize=binfo["tag_fs"],
                        fontweight="bold",
                        ha="center",
                        va="center",
                        bbox=dict(
                            boxstyle="round,pad=0.22",
                            facecolor=ttheme["tag_fill"],
                            edgecolor=ttheme["accent"],
                            lw=max(0.85, lw * 0.65),
                        ),
                        zorder=3.8,
                    )
                    meta_texts.append((spec.node_id, t_tag))
                    meta_tags.append((f"{spec.node_id}:{lbl}", t_tag))

            elif isinstance(blk, Columns):
                cx_cur = inner_x
                n_cols = len(binfo["entries"])
                for idx_c, ((hdr, btxt, acc), cw, (hfs, bfs)) in enumerate(
                    zip(binfo["entries"], binfo["col_ws"], binfo["col_fs"])
                ):
                    ctheme = _theme_for_accent(acc, palette_colors)
                    mid_x = cx_cur + 0.5 * cw
                    t_ch = ax.text(
                        mid_x,
                        b_top - 0.27 * bh,
                        _boldify_math(hdr),
                        color=ctheme["accent"],
                        fontsize=hfs,
                        fontweight="bold",
                        ha="center",
                        va="center",
                        zorder=3.5,
                    )
                    t_cb = ax.text(
                        mid_x,
                        b_bot + 0.27 * bh,
                        btxt,
                        color=_INK,
                        fontsize=bfs,
                        ha="center",
                        va="center",
                        path_effects=_math_pe(_INK, m["eq_stroke"] if "$" in btxt else m["text_stroke"]),
                        zorder=3.5,
                    )
                    meta_texts.extend([(spec.node_id, t_ch), (spec.node_id, t_cb)])
                    if blk.dividers and idx_c < n_cols - 1:
                        vx = cx_cur + cw
                        ax.plot([vx, vx], [b_bot + 0.04, b_top - 0.04], color=_DIVIDER, lw=0.95, zorder=2.8)
                    cx_cur += cw

            elif isinstance(blk, PlotSlot):
                slot_top = b_top - blk.pad_top
                if blk.title:
                    t_pt = ax.text(
                        inner_x + 0.5 * inner_w,
                        slot_top - 0.5 * binfo["title_h"],
                        blk.title,
                        color=_MUTED,
                        fontsize=binfo["title_fs"],
                        fontweight="bold",
                        ha="center",
                        va="center",
                        zorder=3.5,
                    )
                    meta_texts.append((spec.node_id, t_pt))
                    slot_top -= binfo["title_h"]
                slot_x = inner_x + blk.pad_x
                slot_w = max(0.3, inner_w - 2.0 * blk.pad_x)
                slot_y = b_bot + blk.pad_bottom
                slot_h = max(0.25, slot_top - slot_y)
                child_ax = fig.add_axes([
                    slot_x / canvas_w,
                    slot_y / canvas_h,
                    slot_w / canvas_w,
                    slot_h / canvas_h,
                ])
                child_ax.set_facecolor("white")
                child_ax._is_astro_diagram_slot = True
                child_ax._astro_polish_slot = bool(blk.polish_plot)
                for sp in child_ax.spines.values():
                    sp.set_linewidth(max(0.8, lw * 0.6))
                    sp.set_edgecolor("#475569")
                child_ax.tick_params(
                    which="both",
                    direction="in",
                    top=True,
                    right=True,
                    labelsize=max(6.5, m["tag_fs"] * 0.85),
                    length=2.8,
                    width=0.7,
                    pad=2.2,
                )
                slot_key = blk.name or f"{spec.node_id}_plot_{len(self.plot_axes)}"
                self.plot_axes[slot_key] = child_ax
                if blk.plot_fn is not None:
                    blk.plot_fn(child_ax)

            cursor_y -= bh + gap

    def _draw_edge(
        self,
        ax: mpl.axes.Axes,
        edge: _EdgeSpec,
        m: dict[str, float],
        palette_colors: list[str],
        meta_edge_labels: list[tuple[str, mpl.text.Text]],
    ) -> None:
        if edge.src not in self.node_boxes or edge.dst not in self.node_boxes:
            raise KeyError(f"Flowchart edge references unknown node: {edge.src!r} -> {edge.dst!r}")

        src_box = self.node_boxes[edge.src]
        dst_box = self.node_boxes[edge.dst]
        p1, p2, route, sp, dp = _choose_ports_and_route(src_box, dst_box, edge)

        clearance = 0.03 * m["scale"]
        dx_tot, dy_tot = p2[0] - p1[0], p2[1] - p1[1]
        if float(np.hypot(dx_tot, dy_tot)) < 1e-6:
            return

        color = _resolve_accent(edge.accent, palette_colors)
        if color.lower() == _NEUTRAL_ACCENT.lower():
            color = _PAPER_INK if self.theme in ("editorial", "minimal") else _ARROW_DEFAULT
        lw = m["arrow_lw"]
        head_l = round(6.2 * (m["scale"] ** 0.30), 2)
        head_w = round(3.8 * (m["scale"] ** 0.30), 2)
        arrow_style = f"<|-|>,head_length={head_l},head_width={head_w}" if edge.bidirectional else f"-|>,head_length={head_l},head_width={head_w}"

        def _shift_end(pt: tuple[float, float], toward: tuple[float, float], amt: float) -> tuple[float, float]:
            vx, vy = toward[0] - pt[0], toward[1] - pt[1]
            ln = float(np.hypot(vx, vy))
            if ln <= 1e-6:
                return pt
            return pt[0] + (vx / ln) * amt, pt[1] + (vy / ln) * amt

        if route == "straight":
            q1 = _shift_end(p1, p2, clearance)
            q2 = _shift_end(p2, p1, clearance)
            ax.add_patch(
                FancyArrowPatch(
                    q1,
                    q2,
                    arrowstyle=arrow_style,
                    color=color,
                    linewidth=lw,
                    linestyle=edge.linestyle,
                    zorder=5,
                )
            )
            lbl_xy = (
                q1[0] + edge.label_pos * (q2[0] - q1[0]),
                q1[1] + edge.label_pos * (q2[1] - q1[1]),
            )

        elif route == "curve":
            q1 = _shift_end(p1, p2, clearance)
            q2 = _shift_end(p2, p1, clearance)
            ax.add_patch(
                FancyArrowPatch(
                    q1,
                    q2,
                    connectionstyle=f"arc3,rad={edge.rad}",
                    arrowstyle=arrow_style,
                    color=color,
                    linewidth=lw,
                    linestyle=edge.linestyle,
                    zorder=5,
                )
            )
            mx = q1[0] + edge.label_pos * (q2[0] - q1[0])
            my = q1[1] + edge.label_pos * (q2[1] - q1[1])
            nx, ny = -(q2[1] - q1[1]), (q2[0] - q1[0])
            lbl_xy = (mx - 0.5 * edge.rad * nx, my - 0.5 * edge.rad * ny)

        else:
            drop = float(edge.loop_drop) if edge.loop_drop is not None else m["loop_drop"]
            if route == "hv":
                pts = [p1, (p2[0], p1[1]), p2]
            elif route == "vh":
                pts = [p1, (p1[0], p2[1]), p2]
            elif route == "hvh":
                if sp == "right" and dp == "right":
                    xm = max(p1[0], p2[0]) + drop
                elif sp == "left" and dp == "left":
                    xm = min(p1[0], p2[0]) - drop
                else:
                    xm = 0.5 * (p1[0] + p2[0])
                pts = [p1, (xm, p1[1]), (xm, p2[1]), p2]
            else:  # vhv (including bottom-to-bottom and top-to-top feedback U-loops!)
                if sp == "bottom" and dp == "bottom":
                    ym = min(p1[1], p2[1]) - drop
                elif sp == "top" and dp == "top":
                    ym = max(p1[1], p2[1]) + drop
                else:
                    ym = 0.5 * (p1[1] + p2[1])
                pts = [p1, (p1[0], ym), (p2[0], ym), p2]

            pts[0] = _shift_end(pts[0], pts[1], clearance)
            pts[-1] = _shift_end(pts[-1], pts[-2], clearance)
            last_seg_len = float(np.hypot(pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]))
            head_stub = _shift_end(pts[-1], pts[-2], min(0.14 * m["scale"], 0.45 * last_seg_len))
            shaft_pts = list(pts[:-1]) + [head_stub]
            path = _rounded_polyline_path(shaft_pts, corner_r=0.075 * m["scale"])
            ax.add_patch(
                PathPatch(
                    path,
                    facecolor="none",
                    edgecolor=color,
                    linewidth=lw,
                    linestyle=edge.linestyle,
                    capstyle="round",
                    zorder=5,
                )
            )
            ax.add_patch(
                FancyArrowPatch(
                    head_stub,
                    pts[-1],
                    arrowstyle=f"-|>,head_length={head_l},head_width={head_w}",
                    color=color,
                    linewidth=lw,
                    zorder=5.1,
                )
            )
            if edge.bidirectional:
                first_seg_len = float(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]))
                start_stub = _shift_end(pts[0], pts[1], min(0.14 * m["scale"], 0.45 * first_seg_len))
                ax.add_patch(
                    FancyArrowPatch(
                        start_stub,
                        pts[0],
                        arrowstyle=f"-|>,head_length={head_l},head_width={head_w}",
                        color=color,
                        linewidth=lw,
                        zorder=5.1,
                    )
                )
            lbl_xy = _point_along_polyline(pts, edge.label_pos)

        if edge.label:
            lx = lbl_xy[0] + edge.label_offset[0]
            ly = lbl_xy[1] + edge.label_offset[1]
            ha = "center"
            if route == "straight" and abs(dx_tot) < 0.15 and edge.label_offset == (0.0, 0.0):
                lx += 0.10 * m["scale"]
                ha = "left"
            elif route == "straight" and abs(dy_tot) < 0.15 and edge.label_offset == (0.0, 0.0):
                ly += 0.11 * m["scale"]
            t_lbl = ax.text(
                lx,
                ly,
                _boldify_math(edge.label),
                color=color,
                fontsize=m["tag_fs"] * 1.04,
                fontweight="bold",
                ha=ha,
                va="center",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.94),
                zorder=6,
            )
            meta_edge_labels.append((f"{edge.src}->{edge.dst}", t_lbl))

    def render(self) -> mpl.figure.Figure:
        """Measure all blocks, solve exact layout heights, and return the Matplotlib Figure."""
        if not self._nodes:
            raise ValueError("Flowchart has no nodes to render.")

        _auto_assign_grid(self._nodes, self._edges, self.orientation)

        grid_nodes = [n for n in self._nodes if n.region == "grid"]
        banners = [n for n in self._nodes if n.region == "banner"]
        footers = [n for n in self._nodes if n.region == "footer"]

        n_cols = max((int(n.col or 0) + n.colspan for n in grid_nodes), default=1)
        n_rows = max((int(n.row or 0) + n.rowspan for n in grid_nodes), default=1)

        if self._explicit_width is not None:
            width = float(self._explicit_width)
        elif n_cols <= 2:
            width = DOUBLE_COL
        elif n_cols == 3:
            width = 9.4
        else:
            width = 11.4

        style = figure_style(width, dict(self._style_kwargs))
        _apply_diagram_fonts(self.font, bool(mpl.rcParams.get("text.usetex", False)))
        palette_colors = PALETTES.get(str(style["palette"]), PALETTES["okabe_ito"])
        m = _flowchart_metrics(width, float(style["text_scale"]), str(style["context"]), self.font)

        col_gap = float(self._col_gap_override) if self._col_gap_override is not None else m["col_gap"]
        row_gap = float(self._row_gap_override) if self._row_gap_override is not None else m["row_gap"]
        margin = float(self._margin_override) if self._margin_override is not None else m["margin"]

        has_boxed_groups = any(g.style in ("box", "band") for g in self._groups)
        group_pad = m["group_pad"] if has_boxed_groups else 0.0
        # Ensure col_gap cleanly clears group box borders with balanced arrow lengths
        if has_boxed_groups and self._col_gap_override is None:
            col_gap = max(col_gap, 2.0 * group_pad + 0.16 * m["scale"])

        outer_x = margin + group_pad
        usable_w = width - 2.0 * outer_x

        if self.col_widths is not None:
            if len(self.col_widths) != n_cols:
                raise ValueError(f"col_widths has length {len(self.col_widths)}, expected {n_cols}.")
            w_tot = sum(self.col_widths)
            col_ws = [(usable_w - col_gap * max(0, n_cols - 1)) * (cw / w_tot) for cw in self.col_widths]
        else:
            each_w = (usable_w - col_gap * max(0, n_cols - 1)) / max(n_cols, 1)
            col_ws = [each_w] * n_cols

        col_xs: list[float] = []
        cx = outer_x
        for cw in col_ws:
            col_xs.append(cx)
            cx += cw + col_gap

        # Pass 1: temporary inch-calibrated canvas for exact glyph measurement
        init_h = 8.0
        fig = plt.figure(figsize=(width, init_h), facecolor="white", layout="none")
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, width)
        ax.set_ylim(0.0, init_h)
        ax.set_axis_off()

        node_infos: dict[str, dict] = {}
        node_widths: dict[str, float] = {}

        for b in banners:
            node_widths[b.node_id] = usable_w
            node_infos[b.node_id] = self._measure_node(fig, ax, b, usable_w, m, palette_colors)
        for f in footers:
            node_widths[f.node_id] = usable_w
            node_infos[f.node_id] = self._measure_node(fig, ax, f, usable_w, m, palette_colors)
        for n in grid_nodes:
            c0 = int(n.col or 0)
            nw = sum(col_ws[c0 : c0 + n.colspan]) + col_gap * (n.colspan - 1)
            node_widths[n.node_id] = nw
            node_infos[n.node_id] = self._measure_node(fig, ax, n, nw, m, palette_colors)

        # Solve row heights
        row_hs = [0.0] * n_rows
        for n in grid_nodes:
            if n.rowspan == 1:
                r0 = int(n.row or 0)
                row_hs[r0] = max(row_hs[r0], node_infos[n.node_id]["req_h"])
        for n in grid_nodes:
            if n.rowspan > 1:
                r0 = int(n.row or 0)
                span_h = sum(row_hs[r0 : r0 + n.rowspan]) + row_gap * (n.rowspan - 1)
                req = node_infos[n.node_id]["req_h"]
                if req > span_h:
                    add_each = (req - span_h) / n.rowspan
                    for r in range(r0, r0 + n.rowspan):
                        row_hs[r] += add_each

        # Reserve extra headroom for group containers AND top/bottom U-loop edges
        row_top_extra = [0.0] * n_rows
        row_bot_extra = [0.0] * n_rows
        for grp in self._groups:
            g_rows = [int(self._node_map[nid].row or 0) for nid in grp.nodes if nid in self._node_map and self._node_map[nid].region == "grid"]
            g_end_rows = [int(self._node_map[nid].row or 0) + self._node_map[nid].rowspan - 1 for nid in grp.nodes if nid in self._node_map and self._node_map[nid].region == "grid"]
            if g_rows:
                gpad = grp.pad if grp.pad is not None else m["group_pad"]
                top_r, bot_r = min(g_rows), max(g_end_rows)
                if grp.style == "bracket":
                    row_top_extra[top_r] = max(row_top_extra[top_r], m["group_header_h"] + 0.14 * m["scale"])
                else:
                    row_top_extra[top_r] = max(row_top_extra[top_r], gpad + (m["group_header_h"] if grp.label_loc != "bottom-left" else 0.0))
                    row_bot_extra[bot_r] = max(row_bot_extra[bot_r], gpad + (m["group_header_h"] if grp.label_loc == "bottom-left" else 0.0))

        for e in self._edges:
            if e.src in self._node_map and e.dst in self._node_map:
                ns, nd = self._node_map[e.src], self._node_map[e.dst]
                if ns.region == "grid" and nd.region == "grid":
                    drop = float(e.loop_drop) if e.loop_drop is not None else m["loop_drop"]
                    if e.src_port == "bottom" and e.dst_port == "bottom":
                        br = max(int(ns.row or 0) + ns.rowspan - 1, int(nd.row or 0) + nd.rowspan - 1)
                        row_bot_extra[br] = max(row_bot_extra[br], drop + 0.16 * m["scale"])
                    elif e.src_port == "top" and e.dst_port == "top":
                        tr = min(int(ns.row or 0), int(nd.row or 0))
                        row_top_extra[tr] = max(row_top_extra[tr], drop + 0.16 * m["scale"])

        banner_hs = [node_infos[b.node_id]["req_h"] for b in banners]
        footer_hs = [node_infos[f.node_id]["req_h"] for f in footers]

        banner_gap = row_gap * 0.90 if banners and grid_nodes else 0.0
        footer_gap = row_gap * 1.15 if footers and grid_nodes else 0.0

        grid_total_h = sum(row_hs) + sum(row_top_extra) + sum(row_bot_extra) + row_gap * max(0, n_rows - 1)
        banners_total_h = sum(banner_hs) + row_gap * max(0, len(banners) - 1)
        footers_total_h = sum(footer_hs) + row_gap * max(0, len(footers) - 1)

        total_h = margin + banners_total_h + banner_gap + grid_total_h + footer_gap + footers_total_h + margin
        if self._explicit_height is not None and float(self._explicit_height) > total_h:
            total_h = float(self._explicit_height)

        fig.set_size_inches(width, total_h, forward=True)
        ax.set_xlim(0.0, width)
        ax.set_ylim(0.0, total_h)

        self.node_boxes.clear()
        self.plot_axes.clear()

        y_cursor = total_h - margin
        for b, bh in zip(banners, banner_hs):
            y_cursor -= bh
            self.node_boxes[b.node_id] = (outer_x, y_cursor, usable_w, bh)
            y_cursor -= row_gap
        if banners:
            y_cursor += row_gap - banner_gap

        row_y_bots: list[float] = []
        row_y_tops: list[float] = []
        for r in range(n_rows):
            y_cursor -= row_top_extra[r]
            row_y_tops.append(y_cursor)
            y_cursor -= row_hs[r]
            row_y_bots.append(y_cursor)
            y_cursor -= row_bot_extra[r]
            if r < n_rows - 1:
                y_cursor -= row_gap

        for n in grid_nodes:
            r0 = int(n.row or 0)
            c0 = int(n.col or 0)
            ny_top = row_y_tops[r0]
            ny_bot = row_y_bots[r0 + n.rowspan - 1]
            self.node_boxes[n.node_id] = (col_xs[c0], ny_bot, node_widths[n.node_id], ny_top - ny_bot)

        if footers:
            y_cursor -= footer_gap
            for f, fh in zip(footers, footer_hs):
                y_cursor -= fh
                self.node_boxes[f.node_id] = (outer_x, y_cursor, usable_w, fh)
                y_cursor -= row_gap

        # Pass 2: Draw groups, nodes, embedded plots, and connectors
        meta_texts: list[tuple[str, mpl.text.Text]] = []
        meta_tags: list[tuple[str, mpl.text.Text]] = []
        meta_edge_labels: list[tuple[str, mpl.text.Text]] = []

        for grp in self._groups:
            boxes = [self.node_boxes[nid] for nid in grp.nodes if nid in self.node_boxes]
            if not boxes:
                continue
            gpad = grp.pad if grp.pad is not None else m["group_pad"]
            gtheme = _theme_for_accent(grp.accent, palette_colors)
            gx0 = min(b[0] for b in boxes)
            gx1 = max(b[0] + b[2] for b in boxes)
            gy0 = min(b[1] for b in boxes)
            gy1 = max(b[1] + b[3] for b in boxes)

            if grp.style == "bracket":
                by = gy1 + 0.14 * m["scale"]
                tick = 0.07 * m["scale"]
                bcol = _PAPER_INK if gtheme["accent"].lower() == _NEUTRAL_ACCENT.lower() else gtheme["accent"]
                ax.plot([gx0, gx0, gx1, gx1], [by - tick, by, by, by - tick], color=bcol, lw=max(1.0, m["lw"] * 0.85), zorder=1)
                if grp.label:
                    ax.text(0.5 * (gx0 + gx1), by + 0.11 * m["scale"], grp.label, color=bcol, fontsize=m["group_fs"], fontweight="bold", ha="center", va="center", zorder=1.5)
            else:
                bx0, bx1 = gx0 - gpad, gx1 + gpad
                by0 = gy0 - gpad - (m["group_header_h"] if grp.label_loc == "bottom-left" else 0.0)
                by1 = gy1 + gpad + (m["group_header_h"] if grp.label_loc != "bottom-left" else 0.0)
                ec = "none" if grp.style == "band" else ("#CBD5E1" if gtheme["accent"].lower() == _NEUTRAL_ACCENT.lower() else gtheme["border"])
                ax.add_patch(
                    FancyBboxPatch(
                        (bx0, by0),
                        bx1 - bx0,
                        by1 - by0,
                        boxstyle=f"round,pad=0.0,rounding_size={m['radius'] * 1.15}",
                        facecolor=gtheme["group_fill"],
                        edgecolor=ec,
                        linewidth=max(0.95, m["lw"] * 0.72),
                        linestyle=grp.linestyle,
                        zorder=1,
                    )
                )
                if grp.label:
                    if grp.label_loc == "top-center":
                        lx, ly, ha = 0.5 * (bx0 + bx1), by1 - 0.52 * m["group_header_h"], "center"
                    elif grp.label_loc == "bottom-left":
                        lx, ly, ha = bx0 + 0.13 * m["scale"], by0 + 0.52 * m["group_header_h"], "left"
                    else:
                        lx, ly, ha = bx0 + 0.13 * m["scale"], by1 - 0.52 * m["group_header_h"], "left"
                    ax.text(lx, ly, grp.label, color=gtheme["accent"], fontsize=m["group_fs"], fontweight="bold", ha=ha, va="center", zorder=1.5)

        for spec in self._nodes:
            self._draw_node(
                fig,
                ax,
                spec,
                self.node_boxes[spec.node_id],
                node_infos[spec.node_id],
                m,
                palette_colors,
                width,
                total_h,
                meta_texts,
                meta_tags,
            )

        for edge in self._edges:
            self._draw_edge(ax, edge, m, palette_colors, meta_edge_labels)

        ax._is_astro_diagram = True
        ax._astro_diagram_meta = {
            "width": width,
            "height": total_h,
            "node_boxes": dict(self.node_boxes),
            "node_texts": meta_texts,
            "tags": meta_tags,
            "edge_labels": meta_edge_labels,
        }

        self.fig = fig
        self.ax = ax
        return fig


def fig_flowchart(
    width: float | None = None,
    **kwargs,
) -> Flowchart:
    """Convenience constructor matching `astrostyle`'s `fig_*` naming convention."""
    return Flowchart(width=width, **kwargs)
