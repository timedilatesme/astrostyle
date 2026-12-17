"""Automated tests verifying print-consistent scaling, categorical axes, collision linting, smooth corners, and exports."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

import astrostyle as astro
from astrostyle.latex import escape_tex_outside_math, lint_latex_text


class TestAstroStyle(unittest.TestCase):
    def test_print_consistent_scaling(self):
        m_single = astro.compute_style_metrics(width=astro.SINGLE_COL)
        m_double = astro.compute_style_metrics(width=astro.DOUBLE_COL)
        m_dense = astro.compute_style_metrics(width=astro.DOUBLE_COL, dense=True)
        self.assertAlmostEqual(m_double["axes_linewidth"], astro.DEFAULT_FRAME_WEIGHT, delta=0.05)
        self.assertGreaterEqual(m_single["axes_linewidth"], 1.30)
        self.assertLess(m_dense["axes_linewidth"], m_double["axes_linewidth"])
        self.assertGreater(m_double["label_size"], m_double["tick_label_size"])
        self.assertGreater(m_double["tick_label_size"], m_double["legend_size"])
        self.assertGreater(m_double["line_width"], m_double["axes_linewidth"])

    def test_inward_major_and_minor_ticks_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fig, ax = astro.fig_xy(usetex=False)
            ax.plot([1, 10, 100], [1, 100, 10000])
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(r"$x\ [\mathrm{pc}]$")
            ax.set_ylabel(r"$y\ [\mathrm{erg\ s^{-1}}]$")
            issues = astro.polish(fig, verbose=False)
            self.assertEqual(issues, [])
            written = astro.save(fig, tmp_path / "log_test", close=True)
            self.assertEqual(len(written), 2)
            for p in written:
                self.assertTrue(p.exists() and p.stat().st_size > 1000)

    def test_categorical_axis_preserves_null_minor_locator(self):
        fig, ax = astro.fig_xy(usetex=False)
        ax.bar([0, 1, 2], [1.0, 2.0, 1.5])
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["A", "B", "C"])
        astro.mark_categorical(ax, "x")
        ax.set_ylabel(r"$\mathrm{Value}$")
        issues = astro.polish(fig, verbose=False)
        self.assertEqual(issues, [])
        self.assertIsInstance(ax.xaxis.get_minor_locator(), NullLocator)
        plt.close(fig)

    def test_latex_linter_and_escaper(self):
        self.assertEqual(lint_latex_text(r"$\Omega_{\mathrm{m}}$"), [])
        self.assertEqual(lint_latex_text(r"$H_0\ [\mathrm{km\ s^{-1}\ Mpc^{-1}}]$"), [])
        bad = lint_latex_text("Omega_m (km/s)")
        self.assertEqual(len(bad), 1)
        self.assertEqual(
            escape_tex_outside_math(r"68% & 95% contours ($\sigma_8$)"),
            r"68\% \& 95\% contours ($\sigma_8$)",
        )

    def test_corner_plot_smooth_square_geometry_and_summary_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rng = np.random.default_rng(0)
            c1 = rng.normal([0.3, 0.8, 67.5, 1.2, 2.1], [0.01, 0.01, 0.6, 0.2, 0.3], size=(2000, 5))
            c2 = rng.normal([0.29, 0.78, 69.0, 1.4, 1.9], [0.015, 0.015, 1.0, 0.25, 0.35], size=(500, 5))
            fig, axes = astro.fig_corner(
                [c1, c2],
                labels=[
                    astro.ASTRO_LABELS["omega_m"],
                    astro.ASTRO_LABELS["sigma_8"],
                    astro.ASTRO_LABELS["h0"],
                    r"$\Delta t_{\max}\ [\mathrm{d}]$",
                    r"$R_{\mathrm{eff}}\ ['']$",
                ],
                names=["Probe A", "Probe B"],
                summary_title="Mock Sample",
                summary_lines=["$N = 2,500$", r"$\mathrm{med.}\ z = 1.2$"],
                usetex=False,
            )
            self.assertFalse(axes[0, 1].get_visible())
            self.assertEqual(axes[1, 0].get_box_aspect(), 1.0)
            # Unit labels should auto-wrap onto two lines for 5D+ corners
            self.assertIn("\n", axes[-1, 2].get_xlabel())
            issues = astro.polish(fig, verbose=False)
            self.assertEqual(issues, [])
            written = astro.save(fig, tmp_path / "corner_test", close=True)
            for p in written:
                self.assertTrue(p.exists())

    def test_shared_astrophysics_helpers(self):
        fig, axes = astro.fig_grid(2, 1, width=astro.DOUBLE_COL, aspect=0.6, tight_panels=True, sharex=True, sharey=False, usetex=False)
        x = np.linspace(0, 100, 50)
        for i, ax in enumerate(axes):
            ax.plot(x, 18.0 + 0.4 * np.sin(x / 10.0) + i)
            ax.invert_yaxis()
            astro.pad_ylim(ax, top=0.12, bottom=0.10)
            astro.shade_regions(ax, x, (x > 30) & (x < 50))
            astro.clean_stacked_yticks(ax, nbins=3, clip_top=(i > 0), clip_bottom=(i == 0))
        astro.label_panels(axes, loc="upper left", halo=True)
        issues = astro.polish(fig, verbose=False)
        self.assertEqual(issues, [])
        self.assertIn("u", astro.LSST_BAND_COLORS)
        plt.close(fig)

    def test_auto_rasterize_heavy_scatter(self):
        rng = np.random.default_rng(1)
        fig, ax = astro.fig_xy(usetex=False)
        sc = ax.scatter(rng.normal(size=5000), rng.normal(size=5000), s=2)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        astro.polish(fig, verbose=False)
        self.assertTrue(sc.get_rasterized())
        plt.close(fig)

    def test_builders_inherit_project_style(self):
        with astro.style_context(palette="tol_bright", usetex=False):
            fig, _ = astro.fig_xy()
            self.assertEqual(plt.rcParams["axes.prop_cycle"].by_key()["color"][0], astro.PALETTES["tol_bright"][0])
            plt.close(fig)
            fig, _ = astro.fig_xy(palette="okabe_ito")
            self.assertEqual(plt.rcParams["axes.prop_cycle"].by_key()["color"][0], astro.PALETTES["okabe_ito"][0])
            plt.close(fig)
            fig, _ = astro.fig_xy()
            self.assertEqual(plt.rcParams["axes.prop_cycle"].by_key()["color"][0], astro.PALETTES["tol_bright"][0])
            plt.close(fig)

    def test_guide_text_available(self):
        from astrostyle.guide import get_guide_text
        txt = get_guide_text()
        self.assertIn("astrostyle", txt)
        self.assertIn("fig_corner", txt)
        self.assertIn("mark_categorical", txt)
        self.assertIn("Flowchart", txt)

    def test_flowchart_full_pipeline_and_plot_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fc = astro.Flowchart(width=10.5, usetex=False)
            fc.banner(
                "model",
                title="Forward Physical Model",
                subtitle=r"Epoch $t_n$, Band $b$",
                content=astro.AnnotatedEquation([
                    (r"$F_b(t) = $",),
                    (r"$F_{0,b}\,T(t;\theta_{\mathrm{orb}})$", "Transit shape", 0),
                    (r"$\;+\;$",),
                    (r"$g_b(t)$", "Stellar GP", 2),
                    (r"$\;+\;$",),
                    (r"$\epsilon_n$", "Noise", "neutral"),
                ]),
            )

            def _mini_lc(ax):
                t = np.linspace(-2.0, 2.0, 80)
                f = 1.0 - 0.015 * np.exp(-0.5 * (t / 0.35) ** 2)
                ax.plot(t, f, color=astro.PALETTES["okabe_ito"][0], lw=1.4)
                ax.set_xticks([])
                ax.set_yticks([])

            fc.node(
                "ingest",
                row=0,
                col=0,
                badge="1",
                title="Light Curves",
                accent=0,
                body=[
                    astro.Bullets(["Calibrated flux", "Mask flares & gaps"]),
                    astro.PlotSlot(height=0.75, name="lc", plot_fn=_mini_lc, title="Detrended transit"),
                ],
            )
            fc.node(
                "gp",
                row=0,
                col=1,
                badge="2",
                title="GP Likelihood",
                accent=2,
                body=[
                    astro.Text("Exact marginal log-likelihood:"),
                    astro.Equation(r"$\ln\mathcal{L} = -\frac{1}{2}(r^\top C^{-1} r + \ln|C|)$"),
                ],
            )
            fc.node(
                "infer",
                row=0,
                col=2,
                badge="3",
                title="Posterior",
                accent=1,
                body=[astro.Bullets(["NUTS / HMC sampling", "Check $\\hat{R} < 1.01$"])],
            )
            fc.group("Bayesian Engine", ["gp", "infer"], accent=2)
            fc.footer(
                "params",
                title=r"Sampled Parameters $\theta$",
                content=astro.Columns([
                    ("Orbit", r"$T_0,\; P,\; b$", 0),
                    ("Planet", r"$R_p / R_\star$", 1),
                    ("Stellar GP", r"$\sigma_{\mathrm{GP}},\; \rho$", 2),
                ]),
            )
            fc.connect("ingest", "gp")
            fc.connect("gp", "infer")
            fc.connect("params", "gp", label=r"propose $\theta$", accent=2)
            fc.connect("infer", "params", label=r"draws $\{\theta^{(k)}\}$", accent=1)

            fig = fc.render()
            self.assertIn("lc", fc.plot_axes)
            issues = astro.polish(fig, verbose=False)
            self.assertEqual(issues, [])
            written = astro.save(fig, tmp_path / "flowchart_test", close=True)
            self.assertEqual(len(written), 2)
            for p in written:
                self.assertTrue(p.exists() and p.stat().st_size > 1000)

    def test_flowchart_auto_dag_and_shapes(self):
        fc = astro.fig_flowchart(width=astro.DOUBLE_COL, usetex=False)
        fc.node("start", title="Raw Catalog", shape="pill", accent=0)
        fc.node("check", title=r"$\mathrm{SNR} > 10$?", shape="diamond", accent=1)
        fc.node("keep", title="Science Sample", shape="box", accent=2, body=[astro.Text("Keep & fit SED")])
        fc.node("drop", title="Flagged", shape="box", accent="neutral", body=[astro.Text("Archive mask")])
        fc.connect("start", "check")
        fc.connect("check", "keep", label="Yes", accent=2)
        fc.connect("check", "drop", label="No", accent="neutral")
        fig = fc.render()
        issues = astro.polish(fig, verbose=False)
        self.assertEqual(issues, [])
        plt.close(fig)

    def test_flowchart_lint_detects_node_overlap(self):
        fc = astro.Flowchart(width=astro.DOUBLE_COL, usetex=False)
        fc.node("a", row=0, col=0, title="Node A", body=["First"])
        fc.node("b", row=0, col=0, title="Node B", body=["Collides with A"])
        fig = fc.render()
        issues = astro.polish(fig, verbose=False)
        self.assertTrue(any("overlap" in msg.lower() for msg in issues))
        plt.close(fig)

    def test_flowchart_themes_and_feedback_loop(self):
        for theme in ("cards", "editorial", "nature", "minimal"):
            fc = astro.Flowchart(width=9.2, theme=theme, usetex=False)
            fc.node("a", row=0, col=0, badge="1", title="Input", accent=0, body=[astro.Equation(r"$\{t_n,\, F_n\}$")])
            fc.node("b", row=0, col=1, badge="2", title="Model", accent=2, body=[astro.Equation(r"$F(t;\theta)$")])
            fc.node("c", row=0, col=2, badge="3", title="Fit", accent=1, body=[astro.Equation(r"$\hat{R} < 1.01$")])
            fc.group("Inference", ["b", "c"])
            fc.connect("a", "b")
            fc.connect("b", "c")
            fc.connect("c", "b", src_port="bottom", dst_port="bottom", linestyle="--", accent=2, label=r"propose $\theta$")
            fig = fc.render()
            issues = astro.polish(fig, verbose=False)
            self.assertEqual(issues, [], msg=f"Unexpected lint issues for theme={theme}: {issues}")
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
