# astrostyle — AI Agent Plotting Contract

All figures in this repository MUST be generated using the installed `astrostyle` package so they are publication-ready and journal-agnostic across ApJ/AJ/ApJS, MNRAS, A&A, and Nature Astronomy — and directly legible on presentation slides without needing a separate talk mode.

## 1. Mandatory Archetype Builders (Never use raw `plt.figure()` with default styling)

Import directly from `astrostyle`:

```python
import astrostyle as astro
```

Project-wide options (`context`, `palette`, `usetex`, `text_scale`, `frame_weight`) are set once with `astro.apply_style(...)`; every builder inherits them. Pass the same keywords to a single builder to override them for that figure only. Do not hard-code small font overrides (`fontsize=6.5`) or arbitrary colors.

Choose the matching builder / helper for the figure type:

- **1D curves, SEDs, light curves, scaling relations, scatter/errorbars**
  `fig, ax = astro.fig_xy(width=astro.SINGLE_COL)`
- **Data + model + stacked residuals (spectra, transit/radial fits)**
  `fig, ax_main, ax_res = astro.fig_residuals(width=astro.SINGLE_COL)`
- **2D maps, FITS cutouts, surface brightness, density maps (square 1:1 + matched colorbar)**
  `fig, ax, cax = astro.fig_image(width=astro.SINGLE_COL)` -> always pass `cax=cax` to `fig.colorbar(im, cax=cax)`
- **Astropy WCS sky projections (RA/Dec inward ticks)**
  `fig, ax, cax = astro.fig_wcs(wcs, width=astro.SINGLE_COL)` -> optional `astro.add_beam(...)`, `astro.add_scalebar(...)`
- **Multi-panel grids**
  `fig, axes = astro.fig_grid(nrows, ncols, width=astro.DOUBLE_COL, tight_panels=...)` + `astro.label_panels(axes)` (includes tick-safe translucent white halo by default)
- **MCMC / catalog corner plots (strictly square 1:1 smooth panels)**
  `fig, axes = astro.fig_corner([chain1, chain2], labels=[...], names=[...], summary_title=..., summary_lines=[...])`
  - Uses the unified smooth renderer (filled 68%/95% primary + crisp unfilled dashed secondary with white casing), guaranteed 2–3 non-colliding interior ticks per axis, and automatic two-line unit wrapping (`$symbol$\n$[unit]$`) when `n_dim >= 5`.
- **Pipeline & methodology flowcharts (unified paper + presentation diagrams)**
  `fc = astro.Flowchart(width=..., theme="cards")` (or `astro.fig_flowchart(...)`) → `fig = fc.render()` → `astro.save(fig, ...)`
  - Unified **STIX serif prose + paper-style STIX equations** (`font="serif"` default matching all other `astrostyle` figures, with `font="sans"` and `usetex="auto"` supported), automatic bold math (`\boldsymbol`) inside bold headings/edge labels, harmonized optical weight across text and equations, and seamless clipped card headers.
  - Adaptable themes: `theme="cards"` (colored header cards, default), `"editorial"` (ink-first `#111111` frames + colored top stripe), `"nature"` (soft pastel surfaces), and `"minimal"` (sharp frames + colored header rule + top brackets).
  - Composable node blocks: `astro.Text`, `astro.Bullets`, `astro.Equation`, `astro.AnnotatedEquation` (straight-priority colored brackets + non-colliding term tags), `astro.Columns`, and `astro.PlotSlot` (embedded mini Matplotlib axes inside a node).
  - Supports explicit `(row, col, rowspan, colspan)` grids, automatic topological DAG layering (when `row`/`col` are omitted), full-width `fc.banner(...)` / `fc.footer(...)` strips, `fc.group(..., style="box"|"band"|"bracket")`, node shapes (`"card"`, `"box"`, `"pill"`, `"diamond"`, `"ellipse"`), and smart anchor routing via `fc.connect(...)` (including clean same-row bottom/top feedback U-loops via `src_port="bottom", dst_port="bottom"`).
  - `astro.lint_fig()` automatically checks flowcharts for card text overflow, node overlaps, tag/edge-label collisions, and print legibility.
- **Shared astrophysics utilities**
  - `astro.LSST_BAND_COLORS` — canonical blue-to-red chromatic `ugrizy` dict
  - `astro.mark_categorical(ax, axis="x"|"y"|"both")` — suppresses minor ticks on categorical bar/method axes (preserved by `polish()`)
  - `astro.pad_ylim(ax, top=..., bottom=...)` — fractional padding for normal and inverted magnitude axes
  - `astro.clean_stacked_yticks(ax, ...)` — edge-pruned ticks with uniform decimal precision on zero-gap stacked panels
  - `astro.shade_regions(ax, x, mask)` — shaded seasonal gaps or masked intervals
  - `astro.legend_box(ax, ...)` — clean translucent white-backed legend over dense data
  - `astro.add_summary_box(fig, axes, title=..., lines=[...])` — unclipped left-aligned corner summary card
  - `astro.add_inset(ax, xlim=(...), ylim=(...))` — zoomed inset panel
- **Custom layouts / GridSpec / Seaborn**
  Call `astro.apply_style(width=astro.DOUBLE_COL)` BEFORE creating axes, and ALWAYS finalize with `astro.save(fig, "figures/<name>")` so `astro.polish(fig)` enforces frames, inward ticks, harmonized label weights, and collision linting.

## 2. Print Dimensions, Typography & Label Proximity

- Use `astro.SINGLE_COL` (`3.50 in`) for single panels or 2 vertically stacked panels.
- Use `astro.DOUBLE_COL` (`7.10 in`) for side-by-side grids, wide figures, or 3–5 parameter corner plots (`~8.8 in` for 6–7+ parameter corners).
- **Unified paper + presentation typography:** Default `1.50 pt` frames (`~1.20 pt` on dense grids/corners), `15.0 pt` axis labels, `12.5 pt` ticks, `11.5 pt` legends, and `1.9 pt` data lines. `polish()` harmonizes STIX math and plain-text axis/tick weights (`0.10 * fw` / `0.06 * fw`) automatically.
- **Gestalt proximity:** Labels hug their own axis (`labelpad ~ 4.8 pt`, `tick_pad ~ 4.4 pt`) while `fig_grid` maintains wide inter-panel gutters (`wspace/hspace = 0.08`) so every label unmistakably belongs to its intended axis.
- **Never stretch square plots**: corner plots and 2D maps are aspect-locked (`1:1`). Do not override `set_box_aspect(1.0)` or `set_aspect("equal")`.
- Do NOT hardcode tiny font sizes (`fontsize=6.5`) to work around crowded layouts — fix the layout (e.g., move legends above panels, wrap labels, or add headroom).

## 3. Strict LaTeX & Physical Unit Formatting

- **Always format mathematical symbols and units with raw LaTeX strings (`r"..."`)**:
  - GOOD: `r"$\Omega_{\mathrm{m}}$"`, `r"$\sigma_8$"`, `r"$H_0\ [\mathrm{km\ s^{-1}\ Mpc^{-1}}]$"`, `r"$\log_{10}(M_\star / M_\odot)$"`
  - BAD: `"Omega_m"`, `"sigma_8"`, `"H_0 (km/s/Mpc)"`, `"log(M_star)"`
- Standardize time units to `[\mathrm{d}]` (or `[\mathrm{yr}]`) across figures.
- Helper shortcuts are available in `astro.ASTRO_LABELS` and `astro.unit_label(symbol, unit)`.
- `astrostyle` runs with `usetex="auto"` (uses real LaTeX with `amsmath, amssymb, bm, newtx` when available, and falls back to STIX mathtext otherwise).
- **Never add top figure titles on single-panel paper figures** — titles belong in the LaTeX caption.

## 4. Color, Grids, Ticks & Heavy Data Discipline

- **No background grids** (`axes.grid` is `False`).
- **Both major and minor ticks point inward on all four sides** (automatically enforced by `astro.polish()`, while categorical axes flagged with `astro.mark_categorical()` suppress minor ticks).
- Use the project's colorblind-safe palette (`astro.PALETTES` / `astro.LSST_BAND_COLORS`); never invent `red`/`green` pairs or use `jet`/`rainbow`.
- Dense scatter/mesh layers (`> 3,000` points) are automatically rasterized by `astro.polish(fig)`.

## 5. Mandatory Export & Visual QA Loop

1. Always save via `astro.save(fig, "figures/<descriptive_name>")` (outputs both editable vector `.pdf` and `300 dpi` `.png`).
2. Read stdout carefully: `astro.lint_fig()` checks malformed LaTeX, intra-axis tick overlaps, **cross-panel tick collisions**, and **adjacent axis-label overlaps**. Fix the root cause until there are zero `[astrostyle WARNING]`s.
3. Open the saved `.png` and confirm:
   - Frames, inward ticks, and harmonized label weights look balanced across all panels and colorbars.
   - Zero overlaps between legends, vertical/horizontal reference lines, curves, ticks, and `(a)/(b)` panel labels.
   - Corner plots have square `1:1` panels, 2–3 clear interior ticks per axis, unclipped summary cards, and distinguishable overlapping contours.
