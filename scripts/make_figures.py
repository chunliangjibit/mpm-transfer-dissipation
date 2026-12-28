"""Build publication vector figures from simulation outputs and summary data.

Standalone figure script; reads generated trajectories under runs/ (with summary fallback to data/).
Single- and double-column widths: W1 = 76 mm (2.992 in), W2 = 160 mm (6.299 in).
"""
from pathlib import Path
import json
import math
import sys

import numpy as np
import sympy as sp
import matplotlib
import matplotlib.ticker
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch, Polygon
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from cycler import cycler

matplotlib.use("pdf")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
RUNS = PKG_ROOT / "runs"
DATA = PKG_ROOT / "data"
ARCH_Q4 = RUNS / "q4_ref_refined" / "r1"
OUT = PKG_ROOT / "figures"
BUILD = PKG_ROOT / "build"
OUT.mkdir(exist_ok=True)
BUILD.mkdir(exist_ok=True)

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import q4_ref_check as qrc  # noqa: E402
import td_cylinder as tc  # noqa: E402

# Okabe-Ito refined publication palette (colorblind-safe & print-distinguishable)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_GOLD = "#E69F00"
C_PURPLE = "#AA3377"
C_SKY = "#56B4E9"
C_DARK = "#1F2937"
C_GREY = "#6B7280"

W1 = 2.9921   # 76.0 mm single column (216.24 pt)
W2 = 6.3228   # 160.6 mm double column (455.24 pt)

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "mathtext.fontset": "stixsans",
    "font.size": 7.1,
    "axes.labelsize": 7.2,
    "axes.titlesize": 7.4,
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.72,
    "axes.edgecolor": "#4B5563",
    "axes.axisbelow": True,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.50,
    "grid.linestyle": "-",
    "lines.linewidth": 1.4,
    "lines.markersize": 4.0,
    "lines.markerfacecolor": "white",
    "lines.markeredgewidth": 1.0,
    "legend.frameon": False,
    "legend.handlelength": 1.65,
    "legend.borderpad": 0.20,
    "legend.labelspacing": 0.28,
    "hatch.linewidth": 0.55,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.prop_cycle": cycler(color=[C_BLUE, C_ORANGE, C_TEAL, C_PURPLE, C_GOLD, C_GREY]),
})


def jload(rel):
    p = RUNS / rel / "summary.json"
    if not p.is_file():
        p = DATA / rel / "summary.json"
    return json.loads(p.read_text())


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=720, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"wrote {path}")


def _symbols_1d(kh, basis, ppc=2, offset=0.381):
    """Exact 1D periodic Bloch symbols (S, Q, Gamma) for quadratic/cubic B-splines."""
    xq = (np.arange(ppc) + offset) / ppc
    D = 0.25 if basis == "quad" else (1.0 / 3.0)
    S = 0.0
    Q = 0.0
    Gam = 0.0
    for x0 in xq:
        W = 0j
        G = 0j
        R = 0j
        for n in range(-4, 5):
            d = x0 - n
            ad = abs(d)
            if basis == "quad":
                if ad < 0.5:
                    w, dw = 0.75 - ad * ad, -2.0 * d
                elif ad < 1.5:
                    w = 0.5 * (1.5 - ad) ** 2
                    dw = -math.copysign(1.5 - ad, d)
                else:
                    w, dw = 0.0, 0.0
            else:
                if ad < 1.0:
                    w = 0.5 * ad ** 3 - ad ** 2 + 2.0 / 3.0
                    dw = 1.5 * d * ad - 2.0 * d
                elif ad < 2.0:
                    w = ((2.0 - ad) ** 3) / 6.0
                    dw = -0.5 * math.copysign((2.0 - ad) ** 2, d)
                else:
                    w, dw = 0.0, 0.0
            ph = np.exp(-1j * kh * n)
            W += w * ph
            G += dw * ph
            R += w * (-d) * ph
        S += abs(W) ** 2 / ppc
        Q += abs(R) ** 2 / (ppc * D)
        Gam += abs(G) ** 2 / ppc
    return S, Q, Gam


def _quotient_loss_step(kh, cr, basis, alpha, ppc=2, offset=0.381):
    """Exact per-step acoustic dissipation 1 - |lambda_ac|^2 from the 3x3 quotient matrix."""
    S, Q, Gam = _symbols_1d(kh, basis, ppc=ppc, offset=offset)
    M = np.array([
        [alpha + (1.0 - alpha) * S, (1.0 - alpha) * S, cr * S],
        [Q, Q, cr * Q],
        [-cr * Gam, -cr * Gam, 1.0 - cr * cr * Gam],
    ], dtype=float)
    ev = np.linalg.eigvals(M)
    idx = int(np.argmax(np.abs(ev.imag)))
    return float(1.0 - abs(ev[idx]) ** 2)


def panel_tag(ax, txt, x=-0.16, y=1.09):
    ax.text(x, y, txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=7.6, fontweight="bold", color="#111827")


def add_slope_triangle(ax, x0, y0, x1, power, label, color="#374151", above=False, pad_x=1.08, pad_y=1.0):
    """Draw a clean log-log slope triangle between x0 and x1 with slope=power."""
    y1 = y0 * (x1 / x0) ** power
    if above:
        pts = [(x0, y0), (x0, y1), (x1, y1)]
        tx = x0 * (x1 / x0) ** 0.5
        ty = y1 * 1.18 * pad_y
        va = "bottom"
        ha = "center"
    else:
        pts = [(x0, y0), (x1, y0), (x1, y1)]
        tx = x1 * pad_x
        ty = (y0 * y1) ** 0.5 * pad_y
        va = "center"
        ha = "left"
    poly = Polygon(pts, closed=True, facecolor=color, edgecolor=color,
                   alpha=0.10, lw=0.0, zorder=2)
    ax.add_patch(poly)
    xs = [p[0] for p in pts] + [pts[0][0]]
    ys = [p[1] for p in pts] + [pts[0][1]]
    ax.plot(xs, ys, color=color, lw=0.75, ls="-", zorder=3)
    ax.text(tx, ty, label, fontsize=6.6, color=color, fontweight="bold",
            ha=ha, va=va, zorder=4)


# ------------------------------------------------------------------ Fig 01: Minimalist CM Vector Schematic
def fig01_transfer_cycle():
    """Explicit USL step energy budget, B-spline transfer stencils, and axis mirroring."""
    fig = plt.figure(figsize=(W2, 2.38), facecolor="white")
    gs = GridSpec(1, 3, figure=fig, left=0.008, right=0.992, bottom=0.02, top=0.97,
                  width_ratios=[1.12, 1.02, 1.06], wspace=0.06)

    def panel_ax(spec, title_tag, title_txt):
        ax = fig.add_subplot(spec)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")
        ax.text(0.020, 0.965, title_tag, fontsize=8.5, fontweight="bold",
                color="#111827", ha="left", va="top", zorder=5)
        ax.text(0.135, 0.962, title_txt, fontsize=8.0, fontweight="semibold",
                color="#374151", ha="left", va="top", zorder=5)
        return ax

    # ---- Panel (a): Explicit USL cycle & energy channels
    ax1 = panel_ax(gs[0], "(a)", "USL step & energy channels")
    boxes = [
        (0.04, 0.695, 0.78, 0.175, C_BLUE,
         "Particle state", r"$(\mathbf{v}_p,\,\mathbf{C}_p,\,\mathbf{F}_p)$"),
        (0.04, 0.390, 0.78, 0.175, C_TEAL,
         "Grid momentum step", r"$\mathbf{y}_i \to \mathbf{a}_i\ \ (\mathcal{D}_{\mathrm{axis}}^{(\alpha)})$"),
        (0.04, 0.085, 0.78, 0.175, C_ORANGE,
         "Particle update", r"$\mathbf{v}_p',\,\mathbf{C}_p'\ \ (\mathcal{D}_{\mathrm{inc}},\,\mathcal{D}_{\mathrm{aff}})$"),
    ]
    for x0, y0, bw, bh, accent, head, sub in boxes:
        patch = FancyBboxPatch((x0, y0), bw, bh,
                               boxstyle="round,pad=0.0,rounding_size=0.016",
                               facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.8, zorder=2)
        ax1.add_patch(patch)
        bar = FancyBboxPatch((x0 + 0.001, y0 + 0.008), 0.024, bh - 0.016,
                             boxstyle="round,pad=0.0,rounding_size=0.006",
                             facecolor=accent, edgecolor="none", zorder=3)
        ax1.add_patch(bar)
        ax1.text(x0 + 0.03 + (bw - 0.03) / 2, y0 + bh * 0.65, head, fontsize=7.8,
                 fontweight="bold", color="#111827", ha="center", va="center", zorder=4)
        ax1.text(x0 + 0.03 + (bw - 0.03) / 2, y0 + bh * 0.29, sub, fontsize=7.4,
                 color="#374151", ha="center", va="center", zorder=4)

    for y_top, y_bot, step_lbl, loss_lbl in [
        (0.684, 0.576, "P2G", r"$(1-\alpha)\mathcal{D}_{\mathrm{p2g}}$"),
        (0.379, 0.271, "G2P", r"$(1-\alpha)\mathcal{D}_{\mathrm{g2p}},\,\mathcal{D}_{\mathrm{blend}}$"),
    ]:
        arr = FancyArrowPatch((0.31, y_top), (0.31, y_bot),
                              arrowstyle="-|>,head_length=4.0,head_width=2.5",
                              color="#475569", linewidth=1.05, zorder=3)
        ax1.add_patch(arr)
        ym = 0.5 * (y_top + y_bot)
        ax1.text(0.275, ym, step_lbl, fontsize=7.2, fontweight="bold",
                 color="#475569", ha="right", va="center", zorder=4)
        ax1.text(0.345, ym, loss_lbl, fontsize=7.4,
                 color=C_ORANGE, ha="left", va="center", zorder=4)

    ax1.plot([0.822, 0.892, 0.892], [0.1725, 0.1725, 0.7825], color="#475569", lw=1.05, zorder=2)
    arr_ret = FancyArrowPatch((0.892, 0.7825), (0.826, 0.7825),
                              arrowstyle="-|>,head_length=4.0,head_width=2.5",
                              color="#475569", linewidth=1.05, zorder=3)
    ax1.add_patch(arr_ret)
    ax1.text(0.945, 0.4775, "advect", fontsize=7.3, color="#475569", rotation=90,
             ha="center", va="center", zorder=4)

    # ---- Panel (b): B-spline transfer stencils
    ax2 = panel_ax(gs[1], "(b)", "B-spline transfer stencils")
    ax2_in = ax2.inset_axes([0.21, 0.19, 0.75, 0.53])
    ax2_in.set_facecolor("none")
    us = np.linspace(-2.18, 2.18, 360)
    au = np.abs(us)
    b2 = np.where(au < 0.5, 0.75 - us ** 2, np.where(au < 1.5, 0.5 * (1.5 - au) ** 2, 0.0))
    b3 = np.where(au < 1.0, 2.0 / 3.0 - us ** 2 + 0.5 * au ** 3,
                  np.where(au < 2.0, ((2.0 - au) ** 3) / 6.0, 0.0))
    ax2_in.fill_between(us, 0, b2, color=C_BLUE, alpha=0.09, zorder=1)
    ax2_in.plot(us, b2, color=C_BLUE, lw=1.55, ls="-",
                label=r"Quad ($D=h^2/4,\,|\xi|\leq 1.5$)", zorder=3)
    ax2_in.plot(us, b3, color=C_ORANGE, lw=1.45, ls="--",
                label=r"Cubic ($D=h^2/3,\,|\xi|\leq 2$)", zorder=3)
    ax2_in.axvline(0.0, color="#9CA3AF", lw=0.7, ls=":", zorder=0)
    for xb in (-1.5, 1.5):
        ax2_in.plot([xb, xb], [0.0, 0.30], color=C_BLUE, alpha=0.55, lw=0.75, ls=":", zorder=0)
    for xb in (-2.0, 2.0):
        ax2_in.plot([xb, xb], [0.0, 0.30], color=C_ORANGE, alpha=0.55, lw=0.75, ls=":", zorder=0)
    ax2_in.annotate("3/4", xy=(0.08, 0.75), xytext=(0.72, 0.75),
                    fontsize=6.9, color=C_BLUE, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.65, shrinkA=2, shrinkB=2),
                    zorder=4)
    ax2_in.annotate("2/3", xy=(-0.05, 2.0 / 3.0), xytext=(-0.86, 2.0 / 3.0),
                    fontsize=6.9, color=C_ORANGE, ha="right", va="center",
                    arrowprops=dict(arrowstyle="-", color=C_ORANGE, lw=0.65, shrinkA=2, shrinkB=2),
                    zorder=4)
    ax2_in.set_xlim(-2.18, 2.18)
    ax2_in.set_ylim(0.0, 0.85)
    ax2_in.set_xticks([-2, -1, 0, 1, 2])
    ax2_in.set_xticklabels([r"$-2$", r"$-1$", r"$0$", r"$+1$", r"$+2$"], fontsize=7.2)
    ax2_in.set_yticks([0.0, 0.25, 0.50, 0.75])
    ax2_in.set_yticklabels(["0", "0.25", "0.50", "0.75"], fontsize=7.2)
    ax2_in.set_xlabel(r"$\xi = (x_p - x_i)/h$", fontsize=7.4, labelpad=2.5)
    ax2_in.set_ylabel(r"$N_i(x_p)$", fontsize=7.4, labelpad=1.5)
    ax2_in.tick_params(length=2.2, pad=1.8)
    ax2_in.grid(True, axis="y", alpha=0.55)
    ax2_in.legend(loc="upper center", bbox_to_anchor=(0.48, 1.32), ncol=1,
                  fontsize=7.2, handlelength=1.7, frameon=False, labelspacing=0.22)

    # ---- Panel (c): Axisymmetric r=0 odd mirroring
    ax3 = panel_ax(gs[2], "(c)", r"Axisymmetric $r=0$ mirroring")
    ax3.add_patch(FancyBboxPatch((0.05, 0.315), 0.34, 0.485, boxstyle="square,pad=0",
                                 fc="#F1F5F9", ec="none", zorder=1))
    ax3.add_patch(FancyBboxPatch((0.39, 0.315), 0.28, 0.485, boxstyle="square,pad=0",
                                 fc="#FEF9E7", ec="none", zorder=1))
    ax3.add_patch(FancyBboxPatch((0.67, 0.315), 0.28, 0.485, boxstyle="square,pad=0",
                                 fc="#EFF6FF", ec="none", zorder=1))
    # Break vertical lines cleanly around node index labels 0 and 2 (y in [0.392, 0.460])
    ax3.plot([0.39, 0.39], [0.29, 0.392], color="#111827", lw=1.5, zorder=3)
    ax3.plot([0.39, 0.39], [0.460, 0.83], color="#111827", lw=1.5, zorder=3)
    ax3.plot([0.67, 0.67], [0.29, 0.392], color="#B45309", lw=0.9, ls=":", zorder=2)
    ax3.plot([0.67, 0.67], [0.460, 0.80], color="#B45309", lw=0.9, ls=":", zorder=2)
    ax3.plot([0.07, 0.93], [0.51, 0.51], color="#64748B", lw=0.80, ls="--", zorder=2)

    node_xs = [0.11, 0.25, 0.39, 0.53, 0.67, 0.81]
    node_fc = ["#F1F5F9", "#FFFFFF", "#111827", C_TEAL, C_TEAL, C_BLUE]
    node_ec = ["#94A3B8", C_ORANGE, "#111827", "#065F46", "#065F46", "#074B74"]
    node_ls = ["--", "-", "-", "-", "-", "-"]
    node_lbls = [r"$-2$", r"$-1$", r"$0$", r"$1$", r"$2$", r"$3$"]
    for nx, fc, ec, nls, nlbl in zip(node_xs, node_fc, node_ec, node_ls, node_lbls):
        ax3.scatter([nx], [0.51], s=23, facecolor=fc, edgecolor=ec, linestyle=nls, linewidths=0.95, zorder=4)
        ax3.text(nx, 0.425, nlbl, fontsize=6.8, color="#334155", ha="center", va="center", zorder=5)
    ax3.text(0.11, 0.360, "(buf.)", fontsize=6.3, color="#64748B", ha="center", va="center")
    ax3.text(0.25, 0.360, "(act.)", fontsize=6.3, color="#9A3412", ha="center", va="center")

    # Grid spacing h arrow between j=2 and j=3 (aligned with particle pair rhythm)
    arr_h = FancyArrowPatch((0.67, 0.625), (0.81, 0.625),
                            arrowstyle="<->,head_length=2.8,head_width=2.0",
                            color="#374151", linewidth=0.85, zorder=4)
    ax3.add_patch(arr_h)
    ax3.text(0.74, 0.672, r"$h$", fontsize=7.2, color="#374151", ha="center", va="center")

    # Real particle r_p and mirrored ghost -r_p
    ax3.scatter([0.465], [0.625], s=22, facecolor=C_ORANGE, edgecolor="#7C2D12", linewidths=0.8, zorder=5)
    ax3.scatter([0.315], [0.625], s=22, facecolor="#FFFFFF", edgecolor=C_ORANGE, linewidths=1.0, zorder=5)
    arr_m = FancyArrowPatch((0.448, 0.625), (0.332, 0.625),
                            arrowstyle="-|>,head_length=3.5,head_width=2.2",
                            color=C_ORANGE, linewidth=1.05, zorder=5)
    ax3.add_patch(arr_m)
    ax3.text(0.465, 0.680, r"$r_p$", fontsize=7.0, color="#9A3412", ha="center", va="center")
    ax3.text(0.315, 0.680, r"$-r_p$", fontsize=7.0, color="#9A3412", ha="center", va="center")

    ax3.text(0.22, 0.762, r"Ghost ($j<0$)", fontsize=7.3, color="#475569", ha="center", va="center")
    ax3.text(0.53, 0.762, r"Axis $2h$", fontsize=7.3, fontweight="bold", color="#92400E", ha="center", va="center")
    ax3.text(0.81, 0.762, "Interior", fontsize=7.3, fontweight="bold", color=C_BLUE, ha="center", va="center")

    # Clean bottom strip (zero overlap with 2h line)
    ax3.text(0.39, 0.235, r"$r = 0$", fontsize=7.4, fontweight="bold", color="#111827", ha="center", va="center")
    ax3.text(0.67, 0.235, r"$2h$", fontsize=7.4, color="#92400E", ha="center", va="center")
    ax3.text(0.50, 0.090, r"$v_r(-r) = -v_r(r),\quad v_z(-r) = v_z(r),\quad a_r(0) = 0$",
             fontsize=7.0, color="#1F2937", ha="center", va="center", zorder=5)

    # Subtle vertical hairlines separating panels
    fig.canvas.draw()
    b1, b2, b3 = ax1.get_position(), ax2.get_position(), ax3.get_position()
    for xsep in (0.5 * (b1.x1 + b2.x0), 0.5 * (b2.x1 + b3.x0)):
        fig.add_artist(Line2D([xsep, xsep], [0.04, 0.95], transform=fig.transFigure,
                              color="#E5E7EB", linewidth=0.75, zorder=0))

    save(fig, "Fig1.pdf")


# ------------------------------------------------------------------ Fig 02: Continuous offsets & polar anisotropy rose
def fig02_offset_anisotropy():
    co = jload("constants_offset/r2")
    fig = plt.figure(figsize=(W2, 2.66))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.08, 1.0], wspace=0.34)

    # (a) 1D continuous offset c4(o)
    ax1 = fig.add_subplot(gs[0])
    o_sym = sp.Symbol("o", real=True)
    og = np.linspace(0.0, 1.0, 401)

    def eval_c4(basis, ppc):
        rec = next(r for r in co["one_d"] if r["basis"] == basis and r["ppc"] == ppc and r["scheme"] == "apic")
        y = np.empty_like(og)
        for piece in rec["pieces"]:
            lo = float(sp.Rational(piece["lo"]))
            hi = float(sp.Rational(piece["hi"]))
            expr = sp.sympify(piece["c"][2], locals={"o": o_sym})
            fn = sp.lambdify(o_sym, expr, "numpy")
            mask = (og >= lo - 1e-12) & (og <= hi + 1e-12)
            val = fn(og[mask])
            y[mask] = val if np.ndim(val) > 0 else np.full(mask.sum(), float(val))
        return y * 1e2

    yq1, yq2 = eval_c4("quad", 1), eval_c4("quad", 2)
    yc1, yc2 = eval_c4("cubic", 1), eval_c4("cubic", 2)

    ax1.fill_between(og, yq1, yq2, color=C_BLUE, alpha=0.10, zorder=1)
    ax1.fill_between(og, yc1, yc2, color=C_ORANGE, alpha=0.10, zorder=1)
    ax1.plot(og, yq1, color=C_BLUE, ls="-", lw=1.45, label=r"Quad $n_p=1$")
    ax1.plot(og, yq2, color=C_BLUE, ls="--", lw=1.35, label=r"Quad $n_p=2$")
    ax1.plot(og, yc1, color=C_ORANGE, ls="-", lw=1.45, label=r"Cubic $n_p=1$")
    ax1.plot(og, yc2, color=C_ORANGE, ls="--", lw=1.35, label=r"Cubic $n_p=2$")

    ax1.axhline(100.0 / 42.0, color=C_BLUE, ls=":", lw=0.95, alpha=0.85, label="Quad cont. (1/42)")
    ax1.axhline(100.0 * 17.0 / 360.0, color=C_ORANGE, ls=":", lw=0.95, alpha=0.85, label="Cubic cont. (17/360)")
    ax1.scatter([0.5], [0.0], s=32, color=C_BLUE, zorder=5, edgecolor="white", linewidth=0.7)
    ax1.annotate(r"$c_4(1/2)=0$", xy=(0.525, 0.02), xytext=(0.79, 0.35),
                 ha="center", va="center", fontsize=6.6, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8))

    ax1.set_xlabel(r"Fractional cell offset $o$")
    ax1.set_ylabel(r"Leading constant $10^2 c_4(o)$")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-0.25, 6.05)
    ax1.grid(True)
    ax1.legend(loc="upper center", ncol=2, fontsize=6.6, bbox_to_anchor=(0.48, -0.24), columnspacing=1.0)
    panel_tag(ax1, "(a)", x=-0.16)

    # (b) Polar quarter-quadrant anisotropy rose (theta in [0, 90] deg)
    ax2 = fig.add_subplot(gs[1], projection="polar")
    ax2.set_thetamin(0)
    ax2.set_thetamax(90)
    ax2.set_theta_zero_location("E")
    ax2.set_theta_direction(1)
    ax2.set_rlim(0.42, 1.28)
    ax2.set_rticks([0.6, 0.8, 1.0, 1.2])
    ax2.set_rlabel_position(0)
    ax2.tick_params(axis="y", labelsize=6.7, colors="#4B5563")
    ax2.tick_params(axis="x", labelsize=6.7, pad=3)
    ax2.set_xticks(np.deg2rad([0, 22.5, 45, 67.5, 90]))
    ax2.set_xticklabels([r"$0^\circ$", r"$22.5^\circ$", r"$45^\circ$", r"$67.5^\circ$", r"$90^\circ$"])

    th_ring = np.linspace(0.0, math.pi / 2, 120)
    ax2.fill_between(th_ring, 1.0, 1.28, color=C_BLUE, alpha=0.06, zorder=0)
    ax2.fill_between(th_ring, 0.42, 1.0, color=C_ORANGE, alpha=0.04, zorder=0)
    ax2.plot(th_ring, np.ones_like(th_ring), color="#6B7280", lw=1.0, ls=":", zorder=1)

    ang = co["angular_scan"]
    series = [
        ("apic", "quad", 2, 0.5, C_BLUE, "-", "o", r"Quad APIC ($n_p=2$)"),
        ("apic", "cubic", 2, 0.5, C_ORANGE, "-", "^", r"Cubic APIC ($n_p=2$)"),
        ("pic", "quad", 2, 0.5, C_TEAL, "-", "None", r"PIC ($n_p=2$, iso.)"),
        ("apic", "cubic", 1, 0.0, C_GOLD, "-.", "D", r"Cubic APIC ($n_p=1,o=0$)"),
        ("apic", "quad", 1, 0.0, C_SKY, "--", "s", r"Quad APIC ($n_p=1,o=0$)"),
        ("tensor", "quad", 2, 0.5, C_PURPLE, ":", "v", "Tensor affine"),
    ]
    for sch, bas, ppc, off, col, ls, mk, lab in series:
        sub = sorted([r for r in ang if r["scheme"] == sch and r["basis"] == bas
                      and r["ppc"] == ppc and abs(r["offset"] - off) < 1e-6],
                     key=lambda r: r["theta"])
        th = np.array([r["theta"] for r in sub])
        loss = np.array([r["loss"] for r in sub])
        ratio = loss / loss[0]
        if mk == "None":
            ax2.plot(th, ratio, color=col, ls=ls, lw=1.5, label=lab, zorder=3)
        else:
            ax2.plot(th, ratio, color=col, ls=ls, lw=1.35, marker=mk, markevery=3,
                     ms=3.5, label=lab, zorder=4)

    ax2.text(np.deg2rad(50), 1.225, r"$c_2^2 > 2c_4$", fontsize=6.6, fontweight="bold",
             color=C_BLUE, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82))
    ax2.text(np.deg2rad(45), 0.71, r"$c_2^2 < 2c_4$", fontsize=6.6, fontweight="bold",
             color=C_ORANGE, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82))
    ax2.set_xlabel(r"Directional ratio $L(\theta)/L(0)$ ($|\mathbf{k}|=0.2$)",
                   fontsize=7.0, labelpad=10, color="#1F2937")
    ax2.legend(loc="upper center", ncol=2, fontsize=6.6, bbox_to_anchor=(0.48, -0.22), columnspacing=0.9)
    ax2.text(-0.22, 1.13, "(b)", transform=ax2.transAxes, ha="left", va="top",
             fontsize=7.6, fontweight="bold", color="#111827")

    save(fig, "Fig2.pdf")


# ------------------------------------------------------------------ Fig 03: AFLIP spectral theory
def fig03_aflip_spectra():
    af = jload("aflip_scan/r2")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(W2, 2.40), gridspec_kw={"wspace": 0.48})

    # (a) Pure AFLIP (alpha=1) sixth-order vs blended (alpha=0.99) fourth-order floor at Cr=0.4
    cr_ref = 0.4
    o = 0.381
    c4_q = (3.0 + o**2 - 5.0 * o**4 + 6.0 * o**5 - 2.0 * o**6) / 128.0
    c4_c = (55.0 - 18.0 * (o**2) * ((1.0 - o) ** 2)) / 1152.0
    kh_line = np.logspace(math.log10(0.025), math.log10(0.22), 90)
    ax1.loglog(kh_line, 0.25 * kh_line ** 2, color=C_TEAL, ls=":", lw=1.4, label=r"PIC $\propto (\kappa h)^2$")
    ax1.loglog(kh_line, c4_q * kh_line ** 4, color=C_SKY, ls="-.", lw=1.4, label=r"Quad APIC $\propto (\kappa h)^4$")
    ax1.loglog(kh_line, 0.01 * c4_q * kh_line ** 4 + 0.99 * c4_q * (cr_ref ** 2) * kh_line ** 6,
               color=C_PURPLE, ls=(0, (4, 1.5, 1, 1.5)), lw=1.35, label=r"Quad AFLIP ($\alpha=0.99$)")
    ax1.loglog(kh_line, c4_q * (cr_ref ** 2) * kh_line ** 6, color=C_BLUE, ls="-", lw=1.45,
               label=r"Quad AFLIP ($\alpha=1$)")
    ax1.loglog(kh_line, c4_c * (cr_ref ** 2) * kh_line ** 6, color=C_ORANGE, ls="--", lw=1.4,
               label=r"Cubic AFLIP ($\alpha=1$)")
    n_pts = [32, 48, 64, 96, 128, 192]
    kh_pts = [2.0 * math.pi / n for n in n_pts]
    for bas, alp, col, mk in (
        ("quad", 0.99, C_PURPLE, "^"),
        ("quad", 1.0, C_BLUE, "o"),
        ("cubic", 1.0, C_ORANGE, "s"),
    ):
        ys_pt = [_quotient_loss_step(kh, cr_ref, bas, alp) for kh in kh_pts]
        ax1.loglog(kh_pts, ys_pt, color=col, ls="none", marker=mk, ms=3.8, zorder=5)

    add_slope_triangle(ax1, 0.045, 0.25 * 0.045 ** 2 * 1.9, 0.11, 2, "2", color=C_TEAL, above=True, pad_y=0.92)
    add_slope_triangle(ax1, 0.040, c4_q * 0.040 ** 4 * 1.85, 0.095, 4, "4", color=C_SKY, above=True, pad_y=0.90)
    add_slope_triangle(ax1, 0.068, c4_q * (cr_ref ** 2) * 0.068 ** 6 * 0.25, 0.13, 6, "6",
                       color=C_BLUE, above=False, pad_x=1.08)

    ax1.set_xticks([0.03, 0.1, 0.2])
    ax1.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlim(0.020, 0.24)
    ax1.set_ylim(2e-13, 6e-2)
    ax1.set_xlabel(r"Wavenumber $\kappa h$")
    ax1.set_ylabel("Per-step Bloch loss")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper center", ncol=1, fontsize=6.5, bbox_to_anchor=(0.48, -0.25))
    panel_tag(ax1, "(a)", x=-0.26)

    # (b) One-period modal loss curves at n = 64 (plot exact refined optima from modal_bloch_optima)
    sw = [r for r in af["modal_bloch_sweep"] if r["n"] == 64 and r["basis"] == "quad"]
    mbo64 = {round(r["alpha"], 4): r for r in af["modal_bloch_optima"] if r["n"] == 64 and r["basis"] == "quad"}
    for alp, col, ls in ((0.99, C_BLUE, "-"), (0.999, C_TEAL, "--")):
        sub = sorted([r for r in sw if abs(r["alpha"] - alp) < 1e-6], key=lambda r: r["cr"])
        crs = np.array([r["cr"] for r in sub])
        ml = np.array([r["modal_loss"] for r in sub])
        ax2.loglog(crs, ml, color=col, ls=ls, lw=1.45, label=rf"AFLIP $\alpha={alp:g}$")
        opt = mbo64[round(alp, 4)]
        ax2.scatter([opt["cr_star_modal"]], [opt["modal_loss_at_opt"]], color=col, marker="*", s=46,
                    zorder=6, edgecolor="white", lw=0.4)

    fl64 = sorted([r for r in af["scan_rows"]["quad_0.99_64_flip"] if not r["unstable"]],
                  key=lambda r: r["modal_cr"])
    ax2.loglog([r["modal_cr"] for r in fl64], [r["modal_loss"] for r in fl64],
               color=C_ORANGE, ls="-.", lw=1.4, label=r"FLIP $\alpha=0.99$")

    ax2.axvspan(1.6094, 3.2, color="#E5E7EB", alpha=0.75, zorder=0)
    ax2.axvline(1.6094, color=C_BLUE, ls=":", lw=1.05, zorder=2)
    ax2.axvline(1.3326, color=C_ORANGE, ls=":", lw=1.05, zorder=2)
    ax2.annotate(r"$\mathrm{Cr}_{\max}$", xy=(1.3326, 0.14), xytext=(0.08, 0.22),
                 fontsize=6.6, fontweight="bold", color=C_DARK,
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#D1D5DB", lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.8))
    ax2.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.set_xlim(6e-4, 2.6)
    ax2.set_ylim(5e-7, 1.2)
    ax2.set_xlabel("Courant number Cr")
    ax2.set_ylabel(r"Modal loss $\mathcal{L}_{\mathrm{mod}}$ ($n=64$)")
    ax2.grid(True, which="major")
    ax2.legend(loc="upper center", ncol=1, fontsize=6.6, bbox_to_anchor=(0.48, -0.25))
    panel_tag(ax2, "(b)", x=-0.26)

    # (c) Dual optima scaling: Cr*_modal (Eq. 22) vs Cr*_final (Eq. 24)
    ta = [r for r in af["table_aflip"] if r["basis"] == "quad"]
    mbo = [r for r in af["modal_bloch_optima"] if r["basis"] == "quad"]
    cE_q_an = 0.8398
    for alp, col, ls_m, mk_m, mk_f in (
        (0.99, C_BLUE, "-", "o", "^"),
        (0.999, C_TEAL, "--", "s", "v"),
    ):
        sub_m = sorted([r for r in mbo if abs(r["alpha"] - alp) < 1e-6], key=lambda r: r["kh"])
        khs_s = np.array([r["kh"] for r in sub_m])
        law_m = np.minimum(np.sqrt((1.0 - alp) / alp) / khs_s, np.array([r["cr_max"] for r in sub_m]))
        meas_m = np.array([r["cr_star_modal"] for r in sub_m])
        ax3.loglog(khs_s, law_m, color=col, ls=ls_m, lw=1.4, label=rf"$\mathrm{{Cr}}^*_{{\mathrm{{mod}}}},\ \alpha={alp:g}$")
        ax3.loglog(khs_s, meas_m, color=col, ls="none", marker=mk_m, ms=3.9, zorder=5)
        sub_f = sorted([r for r in ta if abs(r["alpha"] - alp) < 1e-6 and r["best_final"]],
                       key=lambda r: r["kh"])
        if sub_f:
            k_f = np.array([r["kh"] for r in sub_f])
            cr_fin_an = math.sqrt((1.0 - alp) * 2.0 * math.pi * c4_q / cE_q_an)
            law_f = np.full_like(k_f, cr_fin_an)
            meas_f = np.array([r["best_final"]["cr"] for r in sub_f])
            cf = C_ORANGE if alp == 0.99 else C_PURPLE
            ax3.loglog(k_f, law_f, color=cf, ls=":", lw=1.45,
                       label=rf"$\mathrm{{Cr}}^*_{{\mathrm{{final}}}},\ \alpha={alp:g}$")
            ax3.loglog(k_f, meas_f, color=cf, ls="none", marker=mk_f, ms=3.9, zorder=5)

    ax3.text(0.11, 1.08, r"$\propto (\kappa h)^{-1}$", fontsize=6.6, color=C_BLUE, fontweight="bold")
    ax3.text(0.16, 0.056, r"$\sim \mathrm{const.}$", fontsize=6.6, color=C_ORANGE, fontweight="bold")
    ax3.set_xticks([0.05, 0.1, 0.2, 0.4])
    ax3.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax3.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax3.set_xlabel(r"Wavenumber $\kappa h$")
    ax3.set_ylabel(r"Optimal $\mathrm{Cr}^*$")
    ax3.set_ylim(7e-3, 3.0)
    ax3.grid(True, which="major")
    ax3.legend(loc="upper center", ncol=1, fontsize=6.6, bbox_to_anchor=(0.48, -0.25))
    panel_tag(ax3, "(c)", x=-0.26)

    save(fig, "Fig3.pdf")


# ------------------------------------------------------------------ Fig 04: Three rod closures (Dumbbell + Amplif + Filled Band)
def fig04_rod_closures():
    rod = jload("rod_closure/r2")
    fig = plt.figure(figsize=(W2, 2.50))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.0, 1.0], wspace=0.45)
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    # (a) Horizontal Dumbbell / Range-Shift chart: Zero-dt -> Finite-Cr -> Bloch/Sim
    t2 = [r for r in rod["crstar"] if (r["basis"], r["alpha"], r["n"]) in {
        ("quad", 0.99, 32), ("quad", 0.99, 64), ("quad", 0.999, 64),
        ("cubic", 0.99, 32), ("cubic", 0.999, 64)
    }]
    t2 = sorted(t2, key=lambda r: r["final_simulation"])
    ys = np.arange(len(t2))
    ylabs = [f"{r['basis'].title()[:1]}-{str(r['alpha'])[1:]} (n={r['n']})" for r in t2]
    for i, r in enumerate(t2):
        z0 = r["final_zero_dt"]
        fc = r["final_finite_cr"]
        bl = r["final_bloch_exact"]
        sm = r["final_simulation"]
        ax1.hlines(i, min(z0, fc), max(z0, fc), color=C_SKY, lw=2.8, alpha=0.65, zorder=2)
        ax1.scatter([z0], [i], color=C_GREY, marker="o", s=24, zorder=3,
                    label=r"Zero-$\Delta t$ model" if i == 0 else None)
        ax1.scatter([fc], [i], edgecolor=C_BLUE, facecolor="none", marker="s", s=48, lw=1.15, zorder=4,
                    label=r"Finite-Cr model" if i == 0 else None)
        ax1.scatter([bl], [i], color=C_TEAL, marker="+", s=38, lw=1.15, zorder=5,
                    label="Bloch exact" if i == 0 else None)
        ax1.scatter([sm], [i], color=C_ORANGE, marker="D", s=15, edgecolor="white", lw=0.35, zorder=6,
                    label="1D simulation" if i == 0 else None)
        shift = fc - z0
        if abs(shift) > 0.015:
            ax1.text(0.5 * (z0 + fc), i + 0.28, f"+{shift:.3f}", fontsize=6.5,
                     fontweight="bold", color=C_BLUE, va="bottom", ha="center")

    ax1.set_yticks(ys)
    ax1.set_yticklabels(ylabs, fontsize=6.6)
    ax1.set_xlim(0.14, 0.90)
    ax1.set_ylim(-0.6, len(t2) - 0.15)
    ax1.set_xlabel(r"Final-energy $\mathrm{Cr}^*_{\mathrm{final}}$")
    ax1.grid(True, axis="x")
    ax1.legend(loc="upper center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.42, -0.25), columnspacing=0.8)
    panel_tag(ax1, "(a)", x=-0.34)

    # (b) APIC cumulative transfer-loss amplification factor vs Cr
    apic = rod["apic_transfer_identity"]
    ax2.axhspan(1.0, 1.92, color="#F9FAFB", zorder=0)
    ax2.axhline(1.0, color="#9CA3AF", lw=0.85, ls="-", zorder=1)
    for bas, m, col, ls, mk in (
        ("quad", 2, C_BLUE, "-", "o"),
        ("quad", 4, C_TEAL, "-", "^"),
        ("cubic", 2, C_ORANGE, "--", "s"),
        ("cubic", 4, C_PURPLE, "--", "D"),
    ):
        S, Q, Gam = _symbols_1d(2.0 * math.pi * m / 16.0, bas)
        cr_od = (1.0 - math.sqrt(S + Q)) / math.sqrt(Gam)
        sub = sorted([r for r in apic if r["basis"] == bas and r["m"] == m], key=lambda r: r["cr_actual"])
        crs = [r["cr_actual"] for r in sub]
        meas = [r["amplification_factor_meas"] for r in sub]
        pred = [r["amplification_factor_pred"] for r in sub]
        asym = sub[0]["amplification_factor_asymptotic"]
        ax2.semilogx(crs, pred, color=col, ls=ls, lw=1.4, label=rf"{bas.title()} $m={m}$")
        osc = [(c, v) for c, v in zip(crs, meas) if c >= cr_od]
        ovd = [(c, v) for c, v in zip(crs, meas) if c < cr_od]
        if osc:
            ax2.semilogx([c for c, _ in osc], [v for _, v in osc],
                         color=col, ls="none", marker=mk, ms=3.8, mfc=col, mec=col, zorder=5)
        if ovd:
            ax2.semilogx([c for c, _ in ovd], [v for _, v in ovd],
                         color=col, ls="none", marker=mk, ms=4.1, mfc="white", mec=col, mew=1.15, zorder=6)
        ax2.axhline(asym, color=col, ls=":", lw=0.75, alpha=0.65)
    ax2.set_xticks([0.01, 0.1, 1.0])
    ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.set_xlabel("Courant number Cr")
    ax2.set_ylabel(r"Amplif. $1 + \mathcal{R}_{\mathrm{tran}}/(1-g^N)$")
    ax2.set_ylim(0.95, 1.92)
    ax2.grid(True)
    h2, l2 = ax2.get_legend_handles_labels()
    h2.append(Line2D([0], [0], marker="o", ls="none", mfc="white", mec="#374151", mew=1.1, ms=3.8))
    l2.append("Overdamped (real)")
    ax2.legend(h2, l2, loc="upper center", ncol=2, fontsize=6.2, bbox_to_anchor=(0.48, -0.25), columnspacing=0.75)
    panel_tag(ax2, "(b)", x=-0.25)

    # (c) FLIP alpha=1 a_tot(kh) and a_m(kh) closure with exact quotient b0 = Gamma*(1-S)/k^4
    fl = rod["flip_coefficient"]
    kh_dense = np.linspace(0.045, 0.80, 120)
    for bas, col, mk1, mk2 in (("quad", C_BLUE, "o", "s"), ("cubic", C_ORANGE, "^", "D")):
        sub = sorted([r for r in fl if r["basis"] == bas], key=lambda r: r["kh"])
        am_m = []
        atot_m = []
        for k_val in kh_dense:
            S, _, Gam = _symbols_1d(float(k_val), bas)
            b0 = Gam * (1.0 - S) / (k_val ** 4)
            am = 2.0 * math.pi * b0
            ch0 = math.sqrt(Gam * S) / k_val
            d0 = 2.0 * math.pi * (1.0 - ch0)
            sinc2 = math.sin(2.0 * d0) / (2.0 * d0) if abs(d0) > 1e-14 else 1.0
            atot = am + (d0 / (k_val ** 2)) * sinc2
            am_m.append(am)
            atot_m.append(atot)
        am_m = np.array(am_m)
        atot_m = np.array(atot_m)
        ax3.fill_between(kh_dense, am_m, atot_m, color=col, alpha=0.13, zorder=1)
        ax3.plot(kh_dense, atot_m, color=col, ls="-", lw=1.45, label=rf"{bas.title()} $a_{{\mathrm{{tot}}}}$")
        ax3.plot([r["kh"] for r in sub], [r["a_tot"] for r in sub], color=col, ls="none", marker=mk1, ms=3.9, zorder=5)
        ax3.plot(kh_dense, am_m, color=col, ls="--", lw=1.35, label=rf"{bas.title()} $a_{{\mathrm{{m}}}}$")
        ax3.plot([r["kh"] for r in sub], [r["a_m"] for r in sub], color=col, ls="none", marker=mk2, ms=3.7, zorder=5)

    ax3.annotate(r"$\mathrm{sinc}(2\delta_0)$" + "\nendpoint", xy=(0.43, 3.05), xytext=(0.48, 3.65),
                 fontsize=6.5, color=C_ORANGE, ha="left",
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.75))
    ax3.set_xlabel(r"Wavenumber $\kappa h = 2\pi / n$")
    ax3.set_ylabel(r"Coefficients $a(\kappa h),\ a_{\mathrm{m}}(\kappa h)$")
    ax3.set_xlim(0.0, 0.84)
    ax3.set_ylim(1.0, 4.55)
    ax3.grid(True)
    ax3.legend(loc="upper center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.48, -0.25), columnspacing=0.9)
    panel_tag(ax3, "(c)", x=-0.25)

    save(fig, "Fig4.pdf")


# ------------------------------------------------------------------ Fig 05: Selection map (Undistorted contours + zero overlap)
def fig05_selection_map():
    z = np.load(RUNS / "selection_map/r1/map_data.npz")
    kh = z["kh"]
    cr = z["cr"]
    win = z["winner_idx"]
    loss = z["loss_mod"]
    stab = z["full_stab_mask"]

    cat_map = {-1: 0, 1: 1, 4: 2, 5: 3}
    cmap = ListedColormap(["#E5E7EB", "#E07A38", "#A8D5F0", "#CFEFE0"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W2, 2.74), sharey=True, gridspec_kw={"wspace": 0.14})
    K, C = np.meshgrid(kh, cr, indexing="ij")
    kh_edges = np.empty(len(kh) + 1)
    kh_edges[0] = kh[0]
    kh_edges[1:-1] = 0.5 * (kh[:-1] + kh[1:])
    kh_edges[-1] = kh[-1]

    for bi, (ax, btag, tag, subtitle) in enumerate([
        (ax1, "quad", "(a)", r"Quadratic B-spline ($n_p=2$)"),
        (ax2, "cubic", "(b)", r"Cubic B-spline ($n_p=2$)"),
    ]):
        cr_max_b = 1.6094 if btag == "quad" else 1.7616
        cr_max_ap = 1.6288 if btag == "quad" else 1.7892
        w_cat = np.vectorize(lambda v: cat_map.get(int(v), 0))(win[bi])
        stab_rows = np.where(np.all(w_cat > 0, axis=0) & (cr < cr_max_b))[0]
        n_stab = int(stab_rows[-1]) + 1
        cr_edges_stab = np.empty(n_stab + 1)
        cr_edges_stab[0] = 0.0
        cr_edges_stab[1:-1] = 0.5 * (cr[:n_stab - 1] + cr[1:n_stab])
        cr_edges_stab[-1] = cr_max_b

        ax.pcolormesh(kh_edges, cr_edges_stab, w_cat[:, :n_stab].T, cmap=cmap, norm=norm, shading="flat",
                      edgecolors="face", linewidth=0.25, zorder=1)
        ax.axhspan(cr_max_b, cr_max_ap, fc="#E07A38", ec="none", zorder=2)
        ax.axhspan(cr_max_ap, 1.88, fc="#E5E7EB", ec="none", zorder=2)
        ax.axhspan(cr_max_ap, 1.88, fc="none", ec="#9CA3AF", hatch="////", lw=0.0, zorder=3)

        best_l = np.where(win[bi] >= 0, np.min(np.where(stab[bi] & z["osc_mask"][bi], loss[bi], np.inf), axis=0), np.nan)
        levels = [1e-4, 1e-3, 1e-2]
        l_colors = [C_DARK, C_BLUE, "#4B5563"]
        l_texts = [r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$"]
        ax.contour(K, C, best_l, levels=levels, colors=l_colors,
                   linewidths=[1.05, 0.95, 0.85], linestyles=["-", "--", ":"], zorder=4)

        # Place clean white-pill contour labels directly at exact interpolated kh(cr_target)
        # (avoids matplotlib clabel inline=True path-splitting artifact completely)
        target_crs = [0.76, 1.00, 1.24]
        for lev, col, ltxt, cr_t in zip(levels, l_colors, l_texts, target_crs):
            ic = int(np.argmin(np.abs(cr - cr_t)))
            row = best_l[:, ic]
            valid = np.isfinite(row) & (row > 0)
            kh_v, lv = kh[valid], np.log10(row[valid])
            if len(kh_v) > 2:
                k_pos = float(np.interp(math.log10(lev), lv, kh_v))
                ax.text(k_pos, cr[ic], ltxt, fontsize=6.5, fontweight="bold", color=col,
                        ha="center", va="center", zorder=8,
                        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, lw=0.45, alpha=0.92))

        cr_cross = np.array([
            math.sqrt((1.0 - 0.99 * Q / (S + Q)) / Gam)
            for S, Q, Gam in (_symbols_1d(float(k), btag) for k in kh)
        ])
        mask_in = cr_cross <= cr_max_b
        mask_all = cr_cross <= 1.88
        ax.plot(kh[mask_all], cr_cross[mask_all], color="#6B7280", lw=0.85, ls="--", zorder=4)
        ax.plot(kh[mask_in], cr_cross[mask_in], color=C_DARK, lw=1.45, ls="-",
                label=r"$\mathrm{Cr}_{\mathrm{cross}}(\kappa h;0.99)$", zorder=5)

        cr_crit = 1.0 / kh
        mask_crit = cr_crit <= 1.88
        ax.plot(kh[mask_crit], cr_crit[mask_crit], color="#4B5563", lw=1.05, ls=":",
                label=r"$1/(\kappa h)$ (long-wave)", zorder=4)

        ax.plot(kh, np.minimum(math.sqrt(0.01 / 0.99) / kh, cr_max_b), color=C_BLUE, lw=1.15, ls="--",
                label=r"$\mathrm{Cr}^*_{\mathrm{mod}}$ (0.99, long-wave)", zorder=5)
        ax.plot(kh, np.minimum(math.sqrt(0.001 / 0.999) / kh, cr_max_b), color=C_TEAL, lw=1.15, ls="-.",
                label=r"$\mathrm{Cr}^*_{\mathrm{mod}}$ (0.999, long-wave)", zorder=5)
        ax.axhline(cr_max_b, color=C_BLUE, lw=0.90, ls=":",
                   label=r"AFLIP $\mathrm{Cr}_{\max}$", zorder=5)
        ax.axhline(cr_max_ap, color="#374151", lw=0.85, ls="--",
                   label=r"APIC $\mathrm{Cr}_{\max}$", zorder=5)

        # Clean label in open mint-green pocket away from all curves/contours
        ax.text(0.96, 0.44, "AFLIP-0.999\ndominant", fontsize=6.6, fontweight="bold",
                color="#065F46", ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.14", fc="#CFEFE0", ec="none", alpha=0.80))
        if btag == "quad":
            ax.text(0.28, 1.755, "No eligible\nscheme", fontsize=6.0, fontweight="bold", color="#374151",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.11", fc="#E5E7EB", ec="#9CA3AF", lw=0.4, alpha=0.94), zorder=7)
        else:
            ax.annotate("No eligible\nscheme", xy=(0.28, 1.835), xytext=(0.14, 1.56),
                        fontsize=6.0, fontweight="bold", color="#374151", va="center",
                        bbox=dict(boxstyle="round,pad=0.11", fc="#E5E7EB", ec="#9CA3AF", lw=0.4, alpha=0.94),
                        arrowprops=dict(arrowstyle="->", color="#4B5563", lw=0.75), zorder=7)
        ax.text(1.18, 1.24, "APIC\ncorner", fontsize=6.6, fontweight="bold", color="#FFFFFF", ha="center")
        ax.set_xlabel(r"Wavenumber $\kappa h$")
        ax.set_xlim(kh.min(), kh.max())
        ax.set_ylim(0.0, 1.88)
        ax.text(0.0, 1.045, tag, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=7.6, fontweight="bold", color="#111827")
        ax.text(0.095, 1.045, subtitle, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=7.1, color="#374151")

    ax1.set_ylabel("Courant number Cr")
    handles, _ = ax1.get_legend_handles_labels()
    patches = [
        Patch(fc="#CFEFE0", ec="#6B7280", lw=0.6, label="AFLIP-0.999 best"),
        Patch(fc="#A8D5F0", ec="#6B7280", lw=0.6, label="AFLIP-0.99 best"),
        Patch(fc="#E07A38", ec="#6B7280", lw=0.6, label="APIC best"),
        Patch(fc="#E5E7EB", ec="#6B7280", lw=0.6, hatch="////", label="No eligible scheme"),
    ]
    fig.legend(handles=patches + handles, loc="upper center", ncol=5, fontsize=6.1,
               columnspacing=0.65, bbox_to_anchor=(0.50, -0.02))
    save(fig, "Fig5.pdf")


# ------------------------------------------------------------------ Fig 06: Cylinder T0 spectrum
def fig06_cyl_operator_spectrum():
    op = jload("td_cylinder_spectrum_op/r1")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W2, 2.52), gridspec_kw={"wspace": 0.68})

    grids = op["four_grid_spectrum"]
    hs = np.array([g["h"] for g in grids])
    x = np.arange(len(hs))
    w_surf = np.array([g["diss_weighted_layer_share"][1] for g in grids])
    w_axis = np.array([g["diss_weighted_layer_share"][2] for g in grids])
    m_bl = np.array([g["region_mass_fraction"][1] + g["region_mass_fraction"][2] for g in grids])

    ax1.bar(x - 0.17, w_surf, width=0.31, color=C_ORANGE, edgecolor="#7C2D12", lw=0.55,
            alpha=0.88, label="Outer $2h$ modal share")
    ax1.bar(x - 0.17, w_axis, bottom=w_surf, width=0.31, color=C_GOLD, edgecolor="#78350F", lw=0.55,
            alpha=0.90, hatch="///", label="Axis $2h$ modal share")
    ax1.bar(x + 0.17, m_bl, width=0.31, color=C_SKY, edgecolor=C_BLUE, lw=0.65,
            alpha=0.82, label="BL mass fraction")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["left"].set_visible(False)
    ax1_r.spines["bottom"].set_visible(False)
    ax1_r.spines["right"].set_visible(True)
    ax1_r.spines["right"].set_edgecolor("#4B5563")
    ax1_r.spines["right"].set_linewidth(0.85)
    ax1_r.spines["right"].set_zorder(10)
    null_no = [g["t0_no_affine"]["L_null"] / g["t0_no_affine"]["E_tot"] for g in grids]
    null_af = [g["t0_affine"]["L_null"] / g["t0_affine"]["E_tot"] for g in grids]
    ax1_r.semilogy(x, null_no, "s--", color=C_PURPLE, lw=1.35, ms=4.0, label=r"Null frac. ($\mathbf{C}_p=0$)")
    ax1_r.semilogy(x, null_af, "o-", color=C_TEAL, lw=1.45, ms=4.0, label=r"Null frac. (analytic $\mathbf{C}_p$)")
    ax1_r.annotate(r"$\sim 10^4\times$", xy=(3, null_af[-1] * 1.4), xytext=(2.12, 2.5e-5),
                   fontsize=6.6, fontweight="bold", color=C_TEAL,
                   arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))
    ax1_r.set_ylabel(r"Null frac. $\mathcal{L}_{\mathrm{null}}/(K_0 + E_{\mathrm{aff},0})$", fontsize=7.0, color="#1F2937")
    ax1_r.set_ylim(2e-8, 0.35)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["25", "12.5", "6.25", "3.13"], fontsize=6.7)
    ax1.set_xlabel("Grid spacing $h$ (mm)")
    ax1.set_ylabel("Boundary-layer share")
    ax1.set_ylim(0.0, 1.15)
    ax1.grid(True, axis="y")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=6.5,
               columnspacing=0.9, bbox_to_anchor=(0.50, -0.24))
    panel_tag(ax1, "(a)", x=-0.20)

    cases = [
        ("h0.00625_dt5e-06", "t1.125ms", C_BLUE, "-", "o", r"6.25 mm, 5 $\mu$s (1.125 ms)"),
        ("h0.00625_dt6.25e-07", "t2.25ms", C_TEAL, "--", "s", r"6.25 mm, 0.625 $\mu$s (2.25 ms)"),
        ("h0.003125_dt5e-06", "t2.25ms", C_ORANGE, "-.", "^", r"3.13 mm, 5 $\mu$s (2.25 ms)"),
        ("h0.003125_dt6.25e-07", "t2.25ms", C_PURPLE, ":", "D", r"3.13 mm, 0.625 $\mu$s (2.25 ms)"),
    ]
    ks = np.arange(1, 401)
    for tag, tkey, col, ls, mk, lab in cases:
        rt = json.loads((RUNS / "td_cylinder_roundtrip/r1" / tag / "result.json").read_text())
        rat = np.array(rt["cases"][tkey]["ratio"])
        ax2.semilogy(ks, rat, color=col, ls=ls, lw=1.45, label=lab)
        ax2.semilogy(ks[::55], rat[::55], color=col, ls="none", marker=mk, ms=3.5, zorder=5)

    ax2.text(0.96, 0.93, r"$\mathcal{T}_0$ spectral fit" + "\n" + r"max rel. err. $\leq 7.5\times 10^{-12}$",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.6, color="#1F2937",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F9FAFB", ec="#D1D5DB", lw=0.7))
    ax2.set_xlabel(r"Zero-$\Delta t$ roundtrip step $m$")
    ax2.set_ylabel(r"Loss ratio $\mathcal{L}_m / K_m$")
    ax2.set_xlim(1, 400)
    ax2.set_ylim(2e-5, 1.6e-3)
    ax2.grid(True, which="major")
    ax2.legend(loc="upper center", ncol=1, fontsize=6.6, bbox_to_anchor=(0.48, -0.24))
    panel_tag(ax2, "(b)", x=-0.20)

    save(fig, "Fig6.pdf")


# ------------------------------------------------------------------ Fig 07: Split dt recovery & mechanism
def fig07_cyl_split_recovery():
    op = jload("td_cylinder_spectrum_op/r1")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W2, 2.52), gridspec_kw={"wspace": 0.48})

    SP = RUNS / "td_cylinder_split/r1"
    def smooth_lk(tag):
        z = np.load(SP / tag / "history.npz")
        t_ms = z["time_s"][1:] * 1e3
        lk = (z["L_s"][1:] + z["L_f"][1:]) / z["K"][1:]
        win = 15
        pad = win // 2
        lk_s = np.convolve(lk, np.ones(win) / win, mode="valid")
        t_s = t_ms[pad:pad + len(lk_s)]
        return t_s, lk_s

    t5, y5 = smooth_lk("h0.00625_dt5e-06")
    t06, y06 = smooth_lk("h0.00625_dt6.25e-07")
    t_grid = np.linspace(0.22, 2.22, 300)
    y5_i = np.interp(t_grid, t5, y5)
    y06_i = np.interp(t_grid, t06, y06)
    ax1.fill_between(t_grid, y06_i, y5_i, color="#9CA3AF", alpha=0.14, zorder=1,
                     label="Steady-state gap")

    styles = [
        ("h0.00625_dt5e-06", C_BLUE, "-", r"Steady $\Delta t=5\ \mu$s"),
        ("h0.00625_dt6.25e-07", C_TEAL, "-", r"Steady $\Delta t=0.625\ \mu$s"),
        ("h0.00625_dt5e-06_to6.25e-07", C_ORANGE, "--", r"$5 \to 0.625\ \mu$s (90.4% rec.)"),
        ("h0.00625_dt6.25e-07_to5e-06", C_PURPLE, "-.", r"$0.625 \to 5\ \mu$s (46.3% rec.)"),
    ]
    for tag, col, ls, lab in styles:
        t_s, lk_s = smooth_lk(tag)
        ax1.semilogy(t_s, lk_s, color=col, ls=ls, lw=1.45, label=lab, zorder=3)

    ax1.axvline(1.125, color="#374151", ls=":", lw=1.05, zorder=2)
    ax1.text(1.16, 2.3e-3, r"$t_{\mathrm{swap}}=1.125$ ms", fontsize=6.8, color="#1F2937",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#D1D5DB", lw=0.6))
    ax1.set_xlabel("Time $t$ (ms)", fontsize=7.4)
    ax1.set_ylabel(r"Step loss $(\mathcal{D}_{\mathrm{p2g}}+\mathcal{D}_{\mathrm{g2p}})/K$", fontsize=7.4)
    ax1.set_xlim(0.2, 2.25)
    ax1.set_ylim(5e-5, 4.2e-3)
    ax1.tick_params(labelsize=6.8)
    ax1.grid(True, which="major")
    ax1.legend(loc="upper center", ncol=2, fontsize=6.5, columnspacing=0.65, bbox_to_anchor=(0.48, -0.24))
    panel_tag(ax1, "(a)", x=-0.18)

    sr = {r["tag"]: r for r in op["split_restart_closure"]}
    tags = ["h0.00625_dt5e-06_to6.25e-07", "h0.00625_dt6.25e-07_to5e-06",
            "h0.003125_dt5e-06_to6.25e-07", "h0.003125_dt6.25e-07_to5e-06"]
    xlabs = ["6.25 mm\n" + r"$5\to0.625$", "6.25 mm\n" + r"$0.625\to5$",
             "3.13 mm\n" + r"$5\to0.625$", "3.13 mm\n" + r"$0.625\to5$"]
    inj = [sr[t]["snapshots"]["at_swap"]["force_injection_E_over_Etot"] for t in tags]
    hi_band_a1 = [sr[t]["snapshots"]["at_swap"]["force_a1_bands"]["gt_1e-2"] for t in tags]
    rec_frac = [op["split_recovery_summary"]["h0.00625"]["frac_closed_5_to_0625"],
                op["split_recovery_summary"]["h0.00625"]["frac_closed_0625_to_5"],
                op["split_recovery_summary"]["h0.003125"]["frac_closed_5_to_0625"],
                op["split_recovery_summary"]["h0.003125"]["frac_closed_0625_to_5"]]

    xx = np.arange(4)
    ax2.bar(xx - 0.18, rec_frac, width=0.33, color=C_TEAL, edgecolor="#065F46", lw=0.6,
            alpha=0.86, label="Steady-gap recovery frac.")
    ax2.bar(xx + 0.18, [h * 5.0 for h in hi_band_a1], width=0.33, color=C_SKY, edgecolor=C_BLUE, lw=0.6,
            alpha=0.85, hatch="///", label=r"$5\times \mathbf{a}_1$ strong-damp ($1-\mu>10^{-2}$)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(C_ORANGE)
    ax2_r.spines["right"].set_linewidth(0.72)
    ax2_r.semilogy(xx, inj, "D-", color=C_ORANGE, lw=1.45, ms=4.3, label=r"$\frac{1}{2}\|\mathbf{a}_1\|^2/(K+E_{\mathrm{aff}})$")
    ax2_r.text(1.50, 3.3e-4, r"$64\times$", fontsize=6.9, fontweight="bold", color=C_ORANGE,
               ha="center", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#F4A572", lw=0.5, alpha=0.92))
    ax2_r.set_ylabel(r"$\frac{1}{2}\|\mathbf{a}_1\|^2/(K+E_{\mathrm{aff}})$", fontsize=7.4, color=C_ORANGE)
    ax2_r.tick_params(axis="y", colors=C_ORANGE, labelsize=6.8)
    ax2_r.set_ylim(5e-6, 3.2e-3)

    ax2.set_xticks(xx)
    ax2.set_xticklabels(xlabs, fontsize=6.7)
    ax2.tick_params(axis="y", labelsize=6.8)
    ax2.set_ylabel("Fraction", fontsize=7.4)
    ax2.set_ylim(0.0, 1.08)
    ax2.grid(True, axis="y")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=1, fontsize=6.6, bbox_to_anchor=(0.48, -0.24))
    panel_tag(ax2, "(b)", x=-0.18)

    save(fig, "Fig7.pdf")


# ------------------------------------------------------------------ Fig 08: Q4 isolation & 4-scheme Grouped Bars + Convergence
def fig08_q4_and_schemes():
    q4s = jload("q4_ref_refined/r1")
    sch = jload("td_cylinder_schemes/r1")
    fig = plt.figure(figsize=(W2, 2.48))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.15, 1.0], wspace=0.45)
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    # (a) Q4 convergence with floor shading & error isolation
    ref_files = {
        16: ARCH_Q4 / "q4_n16_fields.npz",
        32: ARCH_Q4 / "q4_n32_fields.npz",
        64: RUNS / "q4_ref_refined/r1/q4_n64_fields.npz",
        128: RUNS / "q4_ref_refined/r1/q4_n128_fields.npz",
    }
    st0 = tc.initial_state(0.003125)
    x0, V0 = st0["x"], st0["V0"]
    q_pts = np.column_stack((x0[:, 0] - tc.X0, x0[:, 1]))
    refs = {nr: qrc.reference_from(p, q_pts) for nr, p in ref_files.items()}
    dv_pairs = [tc.werr(refs[a][2][-1], refs[b][2][-1], V0) for a, b in ((16, 32), (32, 64), (64, 128))]
    ax1.axhspan(2.5e-5, dv_pairs[-1], color=C_SKY, alpha=0.14, zorder=0)
    ax1.loglog([32, 64, 128], dv_pairs, "o-", color=C_BLUE, lw=1.45, label=r"Q4 $\Delta v_{\mathrm{rms}}$ ($n/2 \to n$)")
    mpm_re = q4s.get("mpm_r2_reevaluation") or json.loads((DATA / "q4_ref_refined/r1/summary.json").read_text())["mpm_r2_reevaluation"]
    mpm5 = mpm_re["h0.003125_dt5e-06"]
    mpm06 = mpm_re["h0.003125_dt6.25e-07"]
    ax1.axhline(mpm5["v_err_n128"], color=C_ORANGE, ls="--", lw=1.2, label=r"APIC 3.13 mm, 5 $\mu$s (vs n128)")
    ax1.axhline(mpm5["v_err_n32"], color=C_GREY, ls=":", lw=1.15, label=r"APIC 3.13 mm, 5 $\mu$s (vs n32)")
    ax1.loglog([128], [mpm06["v_err_n128"]], "D", color=C_TEAL, ms=4.8, ls="none", zorder=6,
               label=r"APIC 3.13 mm, 0.625 $\mu$s (vs n128)")
    ax1.text(35, 3.2e-5, r"$\Delta v_{64\to 128}$", fontsize=6.6, color=C_BLUE, fontweight="bold")
    ax1.set_xticks([32, 64, 128])
    ax1.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Q4 reference mesh $n$")
    ax1.set_ylabel(r"Velocity error ($\mathrm{m\ s^{-1}}$)")
    ax1.set_ylim(2.5e-5, 5.2e-4)
    ax1.grid(True, which="major")
    ax1.legend(loc="upper center", ncol=1, fontsize=6.5, bbox_to_anchor=(0.48, -0.25))
    panel_tag(ax1, "(a)", x=-0.26)

    # (b) Grouped Bar Chart of Energy Loss across dt for the 5 schemes (incl. AFLIP-0.999)
    a999 = jload("td_cylinder_schemes_supp_a999_20261218")["cases"]
    dts_us = [0.625, 1.25, 2.5, 5.0]
    dts_s = [6.25e-7, 1.25e-6, 2.5e-6, 5e-6]
    sc_styles = [
        ("pic", C_TEAL, ":", "v", "PIC", "..."),
        ("flip99", C_GOLD, "-.", "^", "FLIP-0.99", "///"),
        ("apic", C_ORANGE, "--", "s", "APIC", ""),
        ("aflip99", C_BLUE, "-", "o", "AFLIP-0.99", ""),
        ("aflip999", C_PURPLE, "-", "D", "AFLIP-0.999", ""),
    ]
    xg = np.arange(len(dts_us))
    bw = 0.16
    for idx, (sname, col, ls, mk, lab, ht) in enumerate(sc_styles):
        src = a999 if sname == "aflip999" else sch["cases"]
        vals = [abs(src[f"{sname}_h0.00625_dt{d:g}"]["E_rel_final"]) * 100.0 for d in dts_s]
        offset = (idx - 2.0) * bw
        ax2.bar(xg + offset, vals, width=bw * 0.90, color=col, edgecolor="#1F2937", lw=0.42,
                alpha=0.90, hatch=ht, label=lab, zorder=3)
    # Clean callout in open white space above 0.625 us AFLIP bars
    ax2.annotate(r"$11.5\times/31\times$" + "\nlower", xy=(0 + 1.5 * bw, 3.6), xytext=(0.48, 63.0),
                 fontsize=6.5, fontweight="bold", color=C_BLUE, ha="center", zorder=7,
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#93C5FD", lw=0.55, alpha=0.96),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85))
    ax2.set_xticks(xg)
    ax2.set_xticklabels(["0.625", "1.25", "2.5", "5"])
    ax2.set_xlabel(r"Time step $\Delta t$ ($\mu$s)")
    ax2.set_ylabel(r"Energy loss $|E_{\mathrm{rel,final}}|$ (%)")
    ax2.set_ylim(0.0, 108.0)
    ax2.grid(True, axis="y")
    panel_tag(ax2, "(b)", x=-0.22)

    # (c) Velocity error vs dt highlighting AFLIP-0.99 & AFLIP-0.999 monotone convergence
    for sname, col, ls, mk, lab, _ in sc_styles:
        src = a999 if sname == "aflip999" else sch["cases"]
        verrs = [src[f"{sname}_h0.00625_dt{d:g}"]["v_error_final"] * 1e3 for d in dts_s]
        lw_v = 1.65 if "aflip" in sname else 1.35
        ax3.semilogx(dts_us, verrs, color=col, ls=ls, lw=lw_v, marker=mk, ms=3.8, label=lab, zorder=4)
    ax3.axhspan(0.41, 0.54, color=C_BLUE, alpha=0.09, zorder=0)
    ax3.annotate("monotone", xy=(0.72, 0.455), xytext=(1.55, 0.365),
                 fontsize=6.5, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8))
    ax3.set_xticks(dts_us)
    ax3.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax3.set_xticklabels(["0.625", "1.25", "2.5", "5"])
    ax3.set_xlabel(r"Time step $\Delta t$ ($\mu$s)")
    ax3.set_ylabel(r"Velocity error (mm $\mathrm{s^{-1}}$)")
    ax3.set_ylim(0.32, 2.05)
    ax3.grid(True)
    panel_tag(ax3, "(c)", x=-0.24)

    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h2, l2, loc="upper center", ncol=5, fontsize=6.5,
               columnspacing=1.0, bbox_to_anchor=(0.66, -0.02))
    save(fig, "Fig10.pdf")


# ------------------------------------------------------------------ Fig 09: Stacked Area Budget & Boundary Layer Scaling
def fig09_cyl_budget_layers():
    CYL = RUNS / "td_cylinder/r2"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W2, 2.50), gridspec_kw={"wspace": 0.38})

    # (a) Stacked area energy budget + exact -E_rel(t) outer envelope
    s = json.loads((CYL / "h0.0125_dt2.5e-06/summary.json").read_text())
    h = np.load(CYL / "h0.0125_dt2.5e-06/history.npz")
    t_ms = h["time_s"] * 1e3
    E0 = s["E0"]
    c_p2g = np.cumsum(h["L_s"]) / E0
    c_g2p = np.cumsum(h["L_f"]) / E0
    c_ax = np.cumsum(h["L_axis"]) / E0

    ax1.stackplot(t_ms, c_p2g, c_g2p, c_ax,
                  colors=["#7CB9E8", "#F4A572", "#76C8A8"],
                  alpha=0.82,
                  labels=[r"$\sum \mathcal{D}_{\mathrm{p2g}}/E_0$ (50.9%)",
                          r"$\sum \mathcal{D}_{\mathrm{g2p}}/E_0$ (46.6%)",
                          r"$\sum \mathcal{D}_{\mathrm{axis}}^{(0)}/E_0$ (3.4%)"],
                  zorder=2)
    ax1.plot(t_ms, c_p2g, color=C_BLUE, lw=0.7, alpha=0.8, zorder=3)
    ax1.plot(t_ms, c_p2g + c_g2p, color=C_ORANGE, lw=0.7, alpha=0.8, zorder=3)
    ax1.plot(t_ms, -h["E_rel"], color=C_DARK, ls="-", lw=1.75, label=r"Total $-E_{\mathrm{rel}}(t)$", zorder=5)

    ax1.text(1.70, 0.11, r"$\mathcal{D}_{\mathrm{p2g}}$", fontsize=6.8, fontweight="bold", color="#084B73")
    ax1.text(1.70, 0.33, r"$\mathcal{D}_{\mathrm{g2p}}$", fontsize=6.8, fontweight="bold", color="#7C2D12")
    ax1.annotate(r"$\mathcal{D}_{\mathrm{axis}}^{(0)}$", xy=(2.05, 0.48), xytext=(1.55, 0.51),
                 fontsize=6.7, fontweight="bold", color="#065F46",
                 arrowprops=dict(arrowstyle="->", color="#065F46", lw=0.8))
    ax1.set_xlabel("Time $t$ (ms)")
    ax1.set_ylabel("Fraction of initial energy $E_0$")
    ax1.set_xlim(0.0, 2.25)
    ax1.set_ylim(0.0, 0.57)
    ax1.grid(True, alpha=0.65)
    ax1.legend(loc="upper center", ncol=2, fontsize=6.5, columnspacing=0.9, bbox_to_anchor=(0.48, -0.24))
    panel_tag(ax1, "(a)", x=-0.18)

    # (b) Specific loss across interior & 2h boundary layers with clean ~2x BL callout
    hs_list = [0.025, 0.0125, 0.00625, 0.003125]
    int_i, surf_i, axis_i, tot_i = [], [], [], []
    for hv in hs_list:
        case = json.loads((CYL / f"h{hv:g}_dt2.5e-06/summary.json").read_text())
        hz = np.load(CYL / f"h{hv:g}_dt2.5e-06/history.npz")
        e0v = case["E0"]
        mf = case["region_mass_fraction"]
        tr_reg = (hz["L_s_region"].sum(axis=0) + hz["L_f_region"].sum(axis=0)) / e0v
        tot_i.append(float(tr_reg.sum()))
        int_i.append(float(tr_reg[0] / mf[0]) if mf[0] > 0 else np.nan)
        surf_i.append(float(tr_reg[1] / mf[1]))
        axis_i.append(float(tr_reg[2] / mf[2]))

    hm = np.array(hs_list) * 1e3
    ax2.fill_between(hm[1:], int_i[1:], surf_i[1:], color=C_ORANGE, alpha=0.10, zorder=1)
    ax2.loglog(hm, surf_i, "o-", color=C_ORANGE, lw=1.45, label=r"Outer $2h$ BL / mass")
    ax2.loglog(hm, axis_i, "^--", color=C_TEAL, lw=1.4, label=r"Axis $2h$ BL / mass")
    ax2.loglog(hm[1:], int_i[1:], "s-.", color=C_BLUE, lw=1.4, label="Interior / mass")
    ax2.loglog(hm, tot_i, "D:", color=C_PURPLE, lw=1.35, label="Volume-avg. total")
    add_slope_triangle(ax2, 4.2, 0.018, 9.0, 2, r"$h^2$", color="#4B5563", above=False, pad_x=1.08)
    ax2.annotate(r"$\sim 2\times$ BL" + "\nintensity", xy=(3.4, 0.036), xytext=(3.15, 0.28),
                 fontsize=6.5, fontweight="bold", color=C_ORANGE, ha="left",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#F4A572", lw=0.5, alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8))

    ax2.set_xticks(hm)
    ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.set_xticklabels(["25", "12.5", "6.25", "3.13"])
    ax2.set_xlabel("Grid spacing $h$ (mm)")
    ax2.set_ylabel(r"Specific loss / $m_{\mathrm{frac}}$")
    ax2.grid(True, which="major")
    ax2.legend(loc="upper center", ncol=2, fontsize=6.5, columnspacing=0.9, bbox_to_anchor=(0.50, -0.24))
    panel_tag(ax2, "(b)", x=-0.18)

    save(fig, "Fig11.pdf")


# ------------------------------------------------------------------ Fig 10: Finite-amplitude cell crossing
def fig10_cell_crossing_dissipation():
    cc = jload("td_cylinder_cell_crossing/r1")["cases"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W2, 2.52), gridspec_kw={"wspace": 0.34})

    amps = [15, 25, 35]
    xg = np.arange(len(amps))
    bar_specs = [
        ("cubic", "apic", 1.25e-6, C_ORANGE, "", r"Cubic APIC (1.25 $\mu$s)"),
        ("cubic", "apic", 2.5e-6, "#F4A572", "///", r"Cubic APIC (2.5 $\mu$s)"),
        ("quad", "apic", 1.25e-6, C_GOLD, "", r"Quad APIC (1.25 $\mu$s)"),
        ("quad", "apic", 2.5e-6, "#F6D58E", "///", r"Quad APIC (2.5 $\mu$s)"),
        ("cubic", "aflip99", 1.25e-6, C_PURPLE, "", r"Cubic AFLIP-0.99 (1.25 $\mu$s)"),
        ("quad", "aflip99", 1.25e-6, C_BLUE, "", r"Quad AFLIP-0.99 (1.25 $\mu$s)"),
    ]
    bw = 0.13
    for idx, (bas, sch, dt, col, ht, lab) in enumerate(bar_specs):
        vals = [-cc[f"{bas}_{sch}_amp{a}_dt{dt:g}"]["E_rel_final"] * 100.0 for a in amps]
        offset = (idx - 2.5) * bw
        ax1.bar(xg + offset, vals, width=bw * 0.90, color=col, edgecolor="#1F2937", lw=0.45,
                hatch=ht, alpha=0.90, label=lab, zorder=3)

    ax1.set_xticks(xg)
    ax1.set_xticklabels(["15", "25", "35"])
    ax1.set_xlabel(r"Velocity amplitude $\Delta v$ ($\mathrm{m\ s^{-1}}$)")
    ax1.set_ylabel(r"Final energy loss $-E_{\mathrm{rel,final}}$ (%)")
    ax1.set_ylim(0.0, 34.5)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper center", ncol=2, fontsize=6.2, columnspacing=0.6, handlelength=1.2,
               bbox_to_anchor=(0.48, -0.24))
    panel_tag(ax1, "(a)", x=-0.16)

    series_v = [
        ("cubic", "apic", 1.25e-6, C_ORANGE, "-", "s", r"Cubic APIC (1.25 $\mu$s)"),
        ("cubic", "apic", 2.5e-6, C_ORANGE, "--", "s", r"Cubic APIC (2.5 $\mu$s)"),
        ("quad", "apic", 1.25e-6, C_GOLD, "-", "^", r"Quad APIC (1.25 $\mu$s)"),
        ("cubic", "aflip99", 1.25e-6, C_PURPLE, "-", "D", r"Cubic AFLIP-0.99 (1.25 $\mu$s)"),
        ("quad", "aflip99", 2.5e-6, C_SKY, "--", "v", r"Quad AFLIP-0.99 (2.5 $\mu$s)"),
        ("quad", "aflip99", 1.25e-6, C_BLUE, "-", "o", r"Quad AFLIP-0.99 (1.25 $\mu$s)"),
    ]
    for bas, sch, dt, col, ls, mk, lab in series_v:
        verr = [cc[f"{bas}_{sch}_amp{a}_dt{dt:g}"]["v_error_final"] for a in amps]
        ax2.plot(amps, verr, color=col, ls=ls, lw=1.45, marker=mk, ms=4.2, label=lab)
    ax2.plot([25], [cc["cubic_flip99_amp25_dt2.5e-06"]["v_error_final"]], "P", color=C_TEAL, ms=5.6,
             ls="none", zorder=6, label=r"Cubic FLIP-0.99 (2.5 $\mu$s)")
    ax2.annotate(r"$\Delta t/2$ worsens", xy=(34.2, 6.22), xytext=(19.8, 6.18),
                 fontsize=6.5, color=C_ORANGE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8))
    ax2.annotate(r"$\Delta t/2$ improves", xy=(34.5, 3.02), xytext=(22.5, 1.55),
                 fontsize=6.5, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8))
    ax2.set_xticks(amps)
    ax2.set_xlabel(r"Velocity amplitude $\Delta v$ ($\mathrm{m\ s^{-1}}$)")
    ax2.set_ylabel(r"Final velocity error $v_{\mathrm{err}}$ ($\mathrm{m\ s^{-1}}$)")
    ax2.set_xlim(12, 38)
    ax2.set_ylim(1.0, 6.9)
    ax2.grid(True)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.2, columnspacing=0.6, handlelength=1.4,
               bbox_to_anchor=(0.48, -0.24))
    panel_tag(ax2, "(b)", x=-0.16)
    save(fig, "Fig14.pdf")


# ------------------------------------------------------------------ Fig 11: Dual 2D Spatial Error Maps (Horizontal Cbar) + Radial Profile + Cell-Crossing Histories
def fig11_cyl_fields_compare():
    fig = plt.figure(figsize=(W2, 2.75))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.16, 0.96, 1.00], wspace=0.44)

    SCH = RUNS / "td_cylinder_schemes/r1"
    st0 = tc.initial_state(0.00625)
    x0 = st0["x"]
    z0 = x0[:, 0] - tc.X0
    r0 = x0[:, 1]
    query = np.column_stack((z0, r0))
    _, _, vr128 = qrc.reference_from(RUNS / "q4_ref_refined/r1/q4_n128_fields.npz", query)
    v_ref_end = vr128[-1]

    # ---- (a) Dual 2D axisymmetric (z_0, r_0) spatial error heatmaps (clean imshow + bottom horizontal colorbar)
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.0, 1.0], hspace=0.20)
    ax_top = fig.add_subplot(gs_a[0, 0])
    ax_bot = fig.add_subplot(gs_a[1, 0], sharex=ax_top)

    z_u = np.unique(np.round(z0, 8))
    r_u = np.unique(np.round(r0, 8))

    def err_grid(tag):
        fs = np.load(SCH / tag / "final_state.npz")
        dv = np.linalg.norm(fs["v"] - v_ref_end, axis=1) * 1e3
        G = np.full((len(r_u), len(z_u)), np.nan)
        iz = np.searchsorted(z_u, np.round(z0, 8))
        ir = np.searchsorted(r_u, np.round(r0, 8))
        G[ir, iz] = dv
        return G

    g_apic = err_grid("apic_h0.00625_dt6.25e-07")
    g_aflip = err_grid("aflip99_h0.00625_dt6.25e-07")
    vmax = 3.5
    cmap_err = plt.get_cmap("magma_r")

    im = ax_top.imshow(g_apic, origin="lower", extent=[0.0, 200.0, 0.0, 100.0],
                       aspect="auto", cmap=cmap_err, vmin=0.0, vmax=vmax, interpolation="nearest")
    ax_bot.imshow(g_aflip, origin="lower", extent=[0.0, 200.0, 0.0, 100.0],
                  aspect="auto", cmap=cmap_err, vmin=0.0, vmax=vmax, interpolation="nearest")

    for axm, lab in ((ax_top, "APIC"), (ax_bot, "AFLIP-0.99")):
        axm.axhline(12.5, color="white", ls=":", lw=0.80, alpha=0.88)
        axm.axhline(87.5, color="white", ls=":", lw=0.80, alpha=0.88)
        axm.text(0.03, 0.90, lab, transform=axm.transAxes, ha="left", va="top",
                 fontsize=6.6, fontweight="bold", color="#111827",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))
        axm.set_yticks([0, 50, 100])
        axm.spines["top"].set_visible(True)
        axm.spines["right"].set_visible(True)
        axm.spines["top"].set_linewidth(0.5)
        axm.spines["right"].set_linewidth(0.5)
    ax_top.text(196, 15.5, r"$2h$", fontsize=6.5, color="white", ha="right", va="bottom", fontweight="bold")
    plt.setp(ax_top.get_xticklabels(), visible=False)
    ax_bot.set_xticks([0, 100, 200])
    ax_bot.set_xlabel(r"$z_0$ (mm)", labelpad=2)
    ax_top.set_ylabel(r"$r_0$ (mm)", labelpad=2)
    ax_bot.set_ylabel(r"$r_0$ (mm)", labelpad=2)
    ax_top.text(-0.24, 1.24, "(a)", transform=ax_top.transAxes, ha="left", va="top",
                fontsize=7.6, fontweight="bold", color="#111827")

    # Horizontal colorbar cleanly tucked in the bottom legend band under Panel (a)
    cax = ax_bot.inset_axes([0.02, -0.62, 0.96, 0.11])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max")
    cb.set_label(r"$|\mathbf{v}-\mathbf{v}_{\mathrm{ref}}|$ (mm $\mathrm{s^{-1}}$)", fontsize=6.6, labelpad=1.5)
    cb.set_ticks([0, 1, 2, 3])
    cb.ax.tick_params(labelsize=6.5, length=2, pad=1.5)

    # ---- (b) Radial shell velocity error vs r/h with 2h boundary-layer shading
    ax2 = fig.add_subplot(gs[1])
    ax2.axvspan(0.0, 2.0, color="#FEF3C7", alpha=0.65, zorder=0)
    ax2.axvspan(14.0, 16.0, color="#EBF4FA", alpha=0.75, zorder=0)
    r_unique = np.unique(np.round(r0, 6))
    for tag, col, ls, mk, lab in (
        ("aflip99_h0.00625_dt6.25e-07", C_BLUE, "-", "o", "AFLIP-0.99"),
        ("apic_h0.00625_dt6.25e-07", C_ORANGE, "--", "s", "APIC"),
        ("flip99_h0.00625_dt6.25e-07", C_GOLD, "-.", "^", "FLIP-0.99"),
        ("pic_h0.00625_dt6.25e-07", C_TEAL, ":", "v", "PIC"),
    ):
        fs = np.load(SCH / tag / "final_state.npz")
        dv = np.linalg.norm(fs["v"] - v_ref_end, axis=1) * 1e3
        rms_r = [math.sqrt(float(np.mean(dv[np.abs(r0 - rv) < 1e-6] ** 2))) for rv in r_unique]
        ax2.plot(r_unique / 0.00625, rms_r, color=col, ls=ls, lw=1.4, marker=mk, markevery=4, ms=3.6, label=lab)
    ax2.text(1.0, 0.14, r"Axis $2h$", fontsize=6.4, color="#92400E", ha="center", va="bottom", rotation=90)
    ax2.text(15.0, 3.88, r"Outer $2h$", fontsize=6.4, color=C_BLUE, ha="center", va="top", rotation=90)
    ax2.set_xlabel("Radial coordinate $r/h$")
    ax2.set_ylabel(r"Shell error (mm $\mathrm{s^{-1}}$)")
    ax2.set_xlim(0.0, 16.3)
    ax2.set_xticks([0, 4, 8, 12, 16])
    ax2.set_ylim(0.0, 4.05)
    ax2.grid(True)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.4, columnspacing=0.8, bbox_to_anchor=(0.48, -0.22))
    panel_tag(ax2, "(b)", x=-0.26)

    # ---- (c) Finite-amplitude (Delta v = 25 m/s, dt = 2.5 us) E_rel(t) histories
    ax3 = fig.add_subplot(gs[2])
    CC = RUNS / "td_cylinder_cell_crossing/r1"
    ax3.axhspan(0.0, 4.2, color=C_BLUE, alpha=0.07, zorder=0)
    for tag, col, ls, lab in (
        ("cubic_apic_amp25_dt2.5e-06", C_ORANGE, "-", "Cubic APIC"),
        ("quad_apic_amp25_dt2.5e-06", C_GOLD, "-.", "Quad APIC"),
        ("cubic_flip99_amp25_dt2.5e-06", C_TEAL, ":", "Cubic FLIP-0.99"),
        ("cubic_aflip99_amp25_dt2.5e-06", C_PURPLE, "--", "Cubic AFLIP-0.99"),
        ("quad_aflip99_amp25_dt2.5e-06", C_BLUE, "-", "Quad AFLIP-0.99"),
    ):
        hz = np.load(CC / tag / "history.npz")
        ax3.plot(hz["time_s"] * 1e3, -hz["E_rel"] * 100.0, color=col, ls=ls, lw=1.45, label=lab)
    ax3.text(0.06, 22.8, r"$\Delta v = 25\ \mathrm{m\ s^{-1}}$" + "\n" + r"$\max|u| = 2.03h$",
             fontsize=6.5, color="#374151", va="top",
             bbox=dict(boxstyle="round,pad=0.14", fc="#F9FAFB", ec="#D1D5DB", lw=0.6))
    ax3.set_xlabel("Time $t$ (ms)")
    ax3.set_ylabel(r"Energy loss $-E_{\mathrm{rel}}(t)$ (%)")
    ax3.set_xlim(0.0, 2.25)
    ax3.set_ylim(-0.4, 24.8)
    ax3.grid(True)
    ax3.legend(loc="upper center", ncol=2, fontsize=6.4, columnspacing=0.6, bbox_to_anchor=(0.48, -0.22))
    panel_tag(ax3, "(c)", x=-0.26)

    save(fig, "Fig12.pdf")


# ------------------------------------------------------------------ Fig 12: 2D Plane-Wave Dynamic Anisotropy (Prop. 2)
def fig12_plane_wave_anisotropy():
    pw = jload("td_plane_wave_aniso_supp_20261218")["results"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W2, 2.48), gridspec_kw={"wspace": 0.30})

    order = ["quad_np1_o0", "cubic_np1_o0", "cubic_np2_o05", "quad_np2_o05"]
    xlabels = ["Quad\n$n_p{=}1,o{=}0$", "Cubic\n$n_p{=}1,o{=}0$", "Cubic\n$n_p{=}2,o{=}\\frac{1}{2}$", "Quad\n$n_p{=}2,o{=}\\frac{1}{2}$"]
    xs = np.arange(len(order))

    th45 = [pw[k]["theory_ratio_45"] for k in order]
    m45 = [pw[k]["runs"]["apic"]["ratio_45_tr"] for k in order]
    th37 = [pw[k]["theory_ratio_37"] for k in order]
    m37 = [pw[k]["runs"]["apic"]["ratio_37_tr"] for k in order]

    ax1.axhline(1.0, color="#6B7280", ls="--", lw=0.9, zorder=1)
    ax1.axhspan(0.75, 1.0, color=C_SKY, alpha=0.07, zorder=0)
    ax1.axhspan(1.0, 1.22, color=C_ORANGE, alpha=0.07, zorder=0)
    bw = 0.28
    ax1.bar(xs - bw / 2, m45, width=bw * 0.9, color=C_BLUE, edgecolor="#1F2937", lw=0.45, alpha=0.88,
            label=r"2D wave $\theta=45^\circ$ (meas.)", zorder=3)
    ax1.bar(xs + bw / 2, m37, width=bw * 0.9, color=C_TEAL, edgecolor="#1F2937", lw=0.45, alpha=0.82,
            hatch="///", label=r"2D wave $\theta=36.9^\circ$ (meas.)", zorder=3)
    ax1.scatter(xs - bw / 2, th45, color=C_ORANGE, marker="D", s=26, edgecolor="white", lw=0.5, zorder=6,
                label="Proposition 2 (theory)")
    ax1.scatter(xs + bw / 2, th37, color=C_ORANGE, marker="D", s=26, edgecolor="white", lw=0.5, zorder=6)
    ax1.text(-0.36, 0.955, r"$c_2^2 < 2c_4$", fontsize=6.5, fontweight="bold", color=C_BLUE,
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85))
    ax1.text(2.35, 1.185, r"$c_2^2 > 2c_4$", fontsize=6.5, fontweight="bold", color=C_ORANGE)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlabels, fontsize=6.4)
    ax1.set_ylabel(r"Directional loss ratio $L(\theta)/L(0)$")
    ax1.set_ylim(0.74, 1.23)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.48, -0.24))
    panel_tag(ax1, "(a)", x=-0.18)

    # (b) APIC vs AFLIP-0.99 energy loss (matched |\mathbf{k}| = 0.381: axial N=66 vs diagonal N=70)
    apic_ax = [abs(pw[k]["runs"]["apic"]["axial_66"]["E_rel"]) * 100.0 for k in order]
    aflip_ax = [abs(pw[k]["runs"]["aflip99"]["axial_66"]["E_rel"]) * 100.0 for k in order]
    apic_dg = [abs(pw[k]["runs"]["apic"]["diag_70"]["E_rel"]) * 100.0 for k in order]
    aflip_dg = [abs(pw[k]["runs"]["aflip99"]["diag_70"]["E_rel"]) * 100.0 for k in order]
    w2 = 0.19
    ax2.bar(xs - 1.5 * w2, apic_ax, width=w2 * 0.9, color=C_ORANGE, edgecolor="#1F2937", lw=0.42, label="APIC axial")
    ax2.bar(xs - 0.5 * w2, apic_dg, width=w2 * 0.9, color=C_GOLD, edgecolor="#1F2937", lw=0.42, hatch="///", label="APIC diag.")
    ax2.bar(xs + 0.5 * w2, aflip_ax, width=w2 * 0.9, color=C_BLUE, edgecolor="#1F2937", lw=0.42, label="AFLIP-0.99 axial")
    ax2.bar(xs + 1.5 * w2, aflip_dg, width=w2 * 0.9, color=C_PURPLE, edgecolor="#1F2937", lw=0.42, hatch="///", label="AFLIP-0.99 diag.")
    ax2.text(0.03, 0.93, r"$|\mathbf{k}| = 0.381$", transform=ax2.transAxes, fontsize=6.4, fontweight="bold",
             color="#374151", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#D1D5DB", lw=0.5, alpha=0.92))
    ax2.set_yscale("log")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(xlabels, fontsize=6.4)
    ax2.set_ylabel(r"2-period energy loss $|E_{\mathrm{rel}}|$ (%)")
    ax2.set_ylim(0.25, 65.0)
    ax2.grid(True, axis="y", which="major")
    ax2.legend(loc="upper center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.48, -0.24))
    panel_tag(ax2, "(b)", x=-0.18)

    save(fig, "Fig8.pdf")


# ------------------------------------------------------------------ Fig 13: 2D Non-Conforming Curved Disk & PPC Sensitivity
def fig13_curved_disk_nonconforming():
    dk_dir = RUNS / "td_curved_disk_supp_20261218"
    dk = json.loads((dk_dir / "summary.json").read_text())
    fig = plt.figure(figsize=(W2, 2.52))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.04, 1.0], wspace=0.44)

    # (a) 2D spatial heatmap of per-particle dissipation on fine h=3.125 mm curved disk (APIC)
    ax1 = fig.add_subplot(gs[0])
    f3 = np.load(dk_dir / "fields_apic_h0.003125_dt2.5e-06.npz")
    x0 = f3["x0"]
    rx = (x0[:, 0] - 0.16) * 1e3
    ry = (x0[:, 1] - 0.16) * 1e3
    # Specific dissipation intensity = (p_diss_norm / m_frac) / total_diss_norm
    tot_d = float(np.sum(f3["p_diss_norm"]))
    spec = (f3["p_diss_norm"] / f3["m_frac"]) / max(tot_d, 1e-30)
    sc = ax1.scatter(rx, ry, c=spec, s=1.4, cmap="inferno", vmin=0.0, vmax=3.5, rasterized=True)
    # Draw R = 100 mm outer circle and R - 2h = 93.75 mm boundary-layer ring
    th = np.linspace(0, 2 * math.pi, 200)
    ax1.plot(100.0 * np.cos(th), 100.0 * np.sin(th), color="#111827", lw=0.85)
    ax1.plot(93.75 * np.cos(th), 93.75 * np.sin(th), color="white", ls="--", lw=0.8)
    ax1.set_aspect("equal")
    ax1.set_xlim(-106, 106)
    ax1.set_ylim(-106, 106)
    ax1.set_xticks([-100, 0, 100])
    ax1.set_yticks([-100, 0, 100])
    ax1.set_xlabel("$x$ (mm)")
    ax1.set_ylabel("$y$ (mm)")
    cax = ax1.inset_axes([0.12, -0.34, 0.76, 0.065])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="max")
    cb.set_ticks([0, 1, 2, 3.5])
    cb.set_ticklabels(["0", "1", "2", r"$\geq 3.5$"])
    cb.set_label(r"Normalized specific loss ($\times$ avg.)", fontsize=6.5, labelpad=1.5)
    cb.ax.tick_params(labelsize=6.4, length=2.0)

    # (b) Energy loss vs dt on non-conforming curved disk (h=6.25 mm)
    ax2 = fig.add_subplot(gs[1])
    dts_us = [0.625, 1.25, 2.5, 5.0]
    dts_s = [6.25e-7, 1.25e-6, 2.5e-6, 5e-6]
    for sname, col, ls, mk, lab in (
        ("flip99", C_GOLD, "-.", "^", "FLIP-0.99"),
        ("apic", C_ORANGE, "--", "s", "APIC"),
        ("aflip99", C_BLUE, "-", "o", "AFLIP-0.99"),
        ("aflip999", C_PURPLE, "-", "D", "AFLIP-0.999"),
    ):
        vals = [abs(dk["cases"][f"{sname}_h0.00625_dt{d:g}"]["E_rel"]) * 100.0 for d in dts_s]
        ax2.semilogx(dts_us, vals, color=col, ls=ls, lw=1.5, marker=mk, ms=3.9, label=lab)
    ax2.annotate(r"$11.8\times$ / $19.6\times$", xy=(0.66, 1.3), xytext=(1.55, 12.2),
                 fontsize=6.5, fontweight="bold", color=C_BLUE,
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#93C5FD", lw=0.5, alpha=0.96),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8))
    ax2.set_xticks(dts_us)
    ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.set_xticklabels(["0.625", "1.25", "2.5", "5"])
    ax2.set_xlabel(r"Time step $\Delta t$ ($\mu$s)")
    ax2.set_ylabel(r"Disk energy loss $|E_{\mathrm{rel}}|$ (%)")
    ax2.set_ylim(-0.5, 22.0)
    ax2.grid(True)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.4, columnspacing=0.6, bbox_to_anchor=(0.48, -0.24))
    panel_tag(ax2, "(b)", x=-0.24)

    # (c) PPC (n_p in {1, 2, 4}) null-space sensitivity at h=6.25 mm, dt=1.25 us
    ax3 = fig.add_subplot(gs[2])
    ppc = dk["ppc_sensitivity"]
    nps = [1, 2, 4]
    xs = np.arange(len(nps))
    bw = 0.22
    v_apic0 = [abs(ppc[f"apic_np{n}_aff0"]["E_rel"]) * 100.0 for n in nps]
    v_apic1 = [abs(ppc[f"apic_np{n}_aff1"]["E_rel"]) * 100.0 for n in nps]
    v_af0 = [abs(ppc[f"aflip99_np{n}_aff0"]["E_rel"]) * 100.0 for n in nps]
    v_af1 = [abs(ppc[f"aflip99_np{n}_aff1"]["E_rel"]) * 100.0 for n in nps]
    ax3.bar(xs - 1.5 * bw, v_apic0, width=bw * 0.9, color=C_ORANGE, edgecolor="#1F2937", lw=0.42, label=r"APIC ($C_0=0$)")
    ax3.bar(xs - 0.5 * bw, v_apic1, width=bw * 0.9, color=C_GOLD, edgecolor="#1F2937", lw=0.42, hatch="///", label=r"APIC ($\nabla v_0$)")
    ax3.bar(xs + 0.5 * bw, v_af0, width=bw * 0.9, color=C_BLUE, edgecolor="#1F2937", lw=0.42, label=r"AFLIP ($C_0=0$)")
    ax3.bar(xs + 1.5 * bw, v_af1, width=bw * 0.9, color=C_TEAL, edgecolor="#1F2937", lw=0.42, hatch="///", label=r"AFLIP ($\nabla v_0$)")
    ax3.set_xticks(xs)
    ax3.set_xticklabels([r"$1\times 1$", r"$2\times 2$", r"$4\times 4$"])
    ax3.set_xlabel("Particles per cell ($n_p^2$)")
    ax3.set_ylabel(r"Energy loss $|E_{\mathrm{rel}}|$ (%)")
    ax3.set_ylim(0.0, 14.0)
    ax3.grid(True, axis="y")
    ax3.legend(loc="upper center", ncol=2, fontsize=6.4, columnspacing=0.5, bbox_to_anchor=(0.48, -0.24))
    panel_tag(ax3, "(c)", x=-0.24)

    # Align (a) tag horizontally with (b) and (c) despite ax1 equal-aspect height reduction
    fig.canvas.draw()
    b1 = ax1.get_position()
    b2 = ax2.get_position()
    y_tag_fig = b2.y0 + 1.09 * b2.height
    x_tag_fig = b1.x0 - 0.24 * b1.width
    fig.text(x_tag_fig, y_tag_fig, "(a)", ha="left", va="top",
             fontsize=7.6, fontweight="bold", color="#111827")

    save(fig, "Fig9.pdf")


# ------------------------------------------------------------------ Fig 14: 4-grid h-convergence + alpha-Pareto trade-off
def fig14_conv_and_alpha_pareto():
    d = jload("td_conv_alpha_pareto_supp_20261219")
    conv = d["conv_orders"]
    par = d["pareto_results"]
    hs_mm = np.array([25.0, 12.5, 6.25, 3.125])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(W2, 2.52), gridspec_kw={"wspace": 0.44})

    styles = [
        ("pic", C_TEAL, ":", "v", "PIC"),
        ("flip99", C_GOLD, "-.", "^", "FLIP-0.99"),
        ("apic", C_ORANGE, "--", "s", "APIC"),
        ("aflip99", C_BLUE, "-", "o", "AFLIP-0.99"),
        ("aflip999", C_PURPLE, "-", "D", "AFLIP-0.999"),
    ]
    # (a) Fixed-Cr spatial h-convergence
    for sc, col, ls, mk, lab in styles:
        vals = np.array(conv["fixed_cr"][sc]["v_err"]) * 1e3
        ax1.loglog(hs_mm, vals, color=col, ls=ls, lw=1.4, marker=mk, ms=3.8, label=lab)
    add_slope_triangle(ax1, 3.4, 0.085, 7.2, 2, r"$h^2$", color="#4B5563", above=False, pad_x=1.08)
    ax1.set_xticks(hs_mm)
    ax1.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax1.set_xticklabels(["25", "12.5", "6.25", "3.13"])
    ax1.set_xlabel("Grid spacing $h$ (mm)")
    ax1.set_ylabel(r"Velocity error (mm $\mathrm{s^{-1}}$)")
    ax1.set_ylim(0.075, 3.2)
    ax1.grid(True, which="major")
    panel_tag(ax1, "(a)", x=-0.24)

    # (b) Fixed small dt=0.625 us spatial h-convergence
    for sc, col, ls, mk, lab in styles[1:]:
        vals = np.array(conv["fixed_dt"][sc]["v_err"]) * 1e3
        ax2.loglog(hs_mm, vals, color=col, ls=ls, lw=1.4, marker=mk, ms=3.8, label=lab)
    add_slope_triangle(ax2, 3.4, 0.085, 7.2, 2, r"$h^2$", color="#4B5563", above=False, pad_x=1.08)
    ax2.annotate(r"$-0.45\%$ vs $-6.35\%$", xy=(3.13, 0.146), xytext=(5.5, 0.105),
                 fontsize=6.4, fontweight="bold", color=C_BLUE,
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#93C5FD", lw=0.5, alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75))
    ax2.set_xticks(hs_mm)
    ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.set_xticklabels(["25", "12.5", "6.25", "3.13"])
    ax2.set_xlabel("Grid spacing $h$ (mm)")
    ax2.set_ylabel(r"Fixed-$\Delta t$ error (mm $\mathrm{s^{-1}}$)")
    ax2.set_ylim(0.075, 3.2)
    ax2.grid(True, which="major")
    panel_tag(ax2, "(b)", x=-0.24)

    # (c) Nine-point alpha trade-off curve at A=25, 35 m/s (cell crossing, h=6.25 mm, dt=1.25 us)
    alphas = [0.0, 0.5, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0]
    ax3.axvspan(1.9, 5.6, color="#E5E7EB", alpha=0.45, zorder=0)
    for amp, col, mk, lab in ((25, C_TEAL, "o", r"$A=25\ \mathrm{m\ s^{-1}}$"),
                              (35, C_BLUE, "s", r"$A=35\ \mathrm{m\ s^{-1}}$")):
        eloss = [abs(par[f"amp{amp}_alpha{a:g}"]["E_rel"]) * 100.0 for a in alphas]
        verr = [par[f"amp{amp}_alpha{a:g}"]["v_err"] for a in alphas]
        ax3.plot(eloss, verr, color=col, lw=1.45, marker=mk, ms=3.5, label=lab, zorder=3)
        # Highlight alpha=0.95 (min v_err at A=35) and alpha=0.99
        i95 = alphas.index(0.95)
        i99 = alphas.index(0.99)
        ax3.scatter([eloss[i95]], [verr[i95]], s=42, marker="D", color=C_GOLD, edgecolor="#111827", lw=0.7, zorder=6)
        ax3.scatter([eloss[i99]], [verr[i99]], s=44, marker="o", color=C_ORANGE, edgecolor="#111827", lw=0.7, zorder=6)

    # Label key alphas on A=35 curve cleanly without overlap
    a35_e = [abs(par[f"amp35_alpha{a:g}"]["E_rel"]) * 100.0 for a in alphas]
    a35_v = [par[f"amp35_alpha{a:g}"]["v_err"] for a in alphas]
    lbl_cfg = [
        (0, r"$\alpha=0$", (-2.2, 0.12), "center"),
        (2, r"$0.9$", (0.9, 0.12), "left"),
        (3, r"$0.95$", (1.3, -0.32), "left"),
        (5, r"$0.99$", (1.9, 0.34), "left"),
        (8, r"$1.0$", (0.8, 0.44), "left"),
    ]
    for idx, txt, (dx, dy), ha in lbl_cfg:
        ax3.annotate(txt, xy=(a35_e[idx], a35_v[idx]), xytext=(a35_e[idx] + dx, a35_v[idx] + dy),
                     fontsize=6.4, fontweight="bold", color=C_DARK, ha=ha,
                     arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.6))
    ax3.text(3.8, 5.20, "0.95–0.99\ntrade-off", fontsize=6.4, fontweight="bold", color="#374151", ha="center",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#9CA3AF", lw=0.5, alpha=0.94))
    ax3.set_xlabel(r"Energy loss $|E_{\mathrm{rel}}|$ (%)")
    ax3.set_ylabel(r"Velocity error ($\mathrm{m\ s^{-1}}$)")
    ax3.set_xlim(-0.5, 25.0)
    ax3.set_ylim(1.9, 5.8)
    ax3.grid(True)
    ax3.legend(loc="lower right", fontsize=6.4)
    panel_tag(ax3, "(c)", x=-0.22)

    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", ncol=5, fontsize=6.6, columnspacing=1.0, bbox_to_anchor=(0.48, -0.02))
    save(fig, "Fig13.pdf")


# ------------------------------------------------------------------ Fig 15: 2D Elastic Colliding Disks & Oblique Rotation
def fig15_colliding_disks_2d():
    dk_dir = RUNS / "td_colliding_disks_supp_20261219"
    sm = json.loads((dk_dir / "summary.json").read_text())["cases"]
    fig = plt.figure(figsize=(W2, 2.55))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.04, 1.0, 1.06], wspace=0.45)
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    sc_styles = [
        ("pic", C_TEAL, ":", "v", "PIC"),
        ("flip99", C_GOLD, "-.", "^", "FLIP-0.99"),
        ("apic", C_ORANGE, "--", "s", "APIC"),
        ("aflip99", C_BLUE, "-", "o", "AFLIP-0.99"),
        ("aflip999", C_PURPLE, "-", "D", "AFLIP-0.999"),
    ]
    # (a) Head-on collision -E_rel(t) histories separating contact window vs rebound
    ax1.axvspan(0.46, 1.78, color="#9CA3AF", alpha=0.14, zorder=0)
    for sc, col, ls, _, lab in sc_styles:
        h = np.load(dk_dir / f"history_headon_{sc}_dt0.001.npz")
        ax1.plot(h["t"], -h["E_rel"] * 100.0, color=col, ls=ls, lw=1.4, label=lab, zorder=3)
    ax1.text(1.12, 74.0, "Contact\nwindow", fontsize=6.4, color="#374151", ha="center",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#D1D5DB", lw=0.5, alpha=0.9))
    ax1.set_xlabel("Time $t$ (s)")
    ax1.set_ylabel(r"Energy loss $-E_{\mathrm{rel}}(t)$ (%)")
    ax1.set_xlim(0.0, 2.5)
    ax1.set_ylim(-2.0, 90.0)
    ax1.grid(True)
    panel_tag(ax1, "(a)", x=-0.22)

    # (b) Head-on dt refinement: restitution e_rest vs dt (filled = separated, open = shared at t=2.5 s)
    dts_ms = [4.0, 2.0, 1.0, 0.5]
    dts_s = [4e-3, 2e-3, 1e-3, 5e-4]
    for sc, col, ls, mk, lab in sc_styles:
        er = [sm[f"headon_{sc}_dt{d:g}"]["e_restitution"] for d in dts_s]
        tends = [sm[f"headon_{sc}_dt{d:g}"]["contact_t_end"] for d in dts_s]
        ax2.semilogx(dts_ms, er, color=col, ls=ls, lw=1.4, marker="none", label=lab, zorder=3)
        for dm, val, te in zip(dts_ms, er, tends):
            if te >= 2.499:
                ax2.plot([dm], [val], color=col, ls="none", marker=mk, ms=4.2,
                         mfc="white", mec=col, mew=1.15, zorder=5)
            else:
                ax2.plot([dm], [val], color=col, ls="none", marker=mk, ms=4.2,
                         mfc=col, mec="white", mew=0.55, zorder=5)
    ax2.axhline(1.0, color="#6B7280", ls=":", lw=0.8)
    ax2.text(3.88, 0.165, "Filled: separated\nOpen: shared nodes\n  at $t = 2.5\\,\\mathrm{s}$",
             fontsize=6.1, color="#374151", ha="right", va="bottom", zorder=6,
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#D1D5DB", lw=0.5, alpha=0.95))
    ax2.set_xticks(dts_ms)
    ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.set_xticklabels(["4", "2", "1", "0.5"])
    ax2.set_xlabel(r"Time step $\Delta t$ (ms)")
    ax2.set_ylabel("Final speed ratio")
    ax2.set_ylim(0.14, 1.04)
    ax2.grid(True)
    panel_tag(ax2, "(b)", x=-0.22)

    # (c) Oblique collision large rotation snapshot (t = 4.5 s): AFLIP-0.99 vs APIC
    s_af = np.load(dk_dir / "snapshots_oblique_aflip99_dt0.001.npz")
    s_ap = np.load(dk_dir / "snapshots_oblique_apic_dt0.001.npz")
    k_end = "t4500_x"
    x_af = s_af[k_end]
    x_ap = s_ap[k_end]
    did = s_af["t4500_disk_id"]
    th = np.linspace(0, 2 * math.pi, 100)
    # Initial circles dashed
    for cx, cy in ((0.50, 0.70), (1.10, 0.90)):
        ax3.plot(cx + 0.2 * np.cos(th), cy + 0.2 * np.sin(th), color="#9CA3AF", ls=":", lw=0.85, zorder=1)
    # Rotated states at t=4.5 s (subsample slightly for crisp vector dots)
    ax3.scatter(x_ap[::2, 0], x_ap[::2, 1], s=1.2, color=C_ORANGE, alpha=0.45, rasterized=True, label="APIC ($+61.8^\\circ$)")
    ax3.scatter(x_af[::2, 0], x_af[::2, 1], s=1.2, color=C_BLUE, alpha=0.85, rasterized=True, label="AFLIP-0.99 ($+84.0^\\circ$)")
    ax3.text(1.20, 0.12, r"$\mathrm{max}_t|\Delta L_z|/L_{z,0}$:" + "\n" + r"APIC $2.9{\times}10^{-14}$" + "\n" + r"AFLIP $3.8{\times}10^{-3}$" + "\n" + r"FLIP $3.0{\times}10^{-1}$",
             fontsize=6.3, color="#1F2937", ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#D1D5DB", lw=0.5, alpha=0.94))
    ax3.set_aspect("equal")
    ax3.set_xlim(-0.02, 1.72)
    ax3.set_ylim(0.02, 1.80)
    ax3.set_xticks([0.4, 0.8, 1.2])
    ax3.set_yticks([0.4, 0.8, 1.2])
    ax3.set_xlabel("$x$ (m)")
    ax3.set_ylabel("$y$ (m)")
    ax3.legend(loc="upper left", fontsize=6.2, markerscale=2.5, handlelength=1.1, bbox_to_anchor=(0.01, 0.995))

    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", ncol=5, fontsize=6.6, columnspacing=1.0, bbox_to_anchor=(0.48, -0.02))
    fig.canvas.draw()
    b1 = ax1.get_position()
    b3 = ax3.get_position()
    y_tag_fig = b1.y0 + 1.09 * b1.height
    x_tag_fig = b3.x0 - 0.24 * b3.width
    fig.text(x_tag_fig, y_tag_fig, "(c)", ha="left", va="top",
             fontsize=7.6, fontweight="bold", color="#111827")

    save(fig, "Fig15.pdf")


# ------------------------------------------------------------------ Fig 16: 3D Periodic P-Wave & 3D Curved Sphere
def fig16_3d_benchmarks():
    d3 = jload("td_3d_benchmarks_supp_20261219")
    pw = d3["pwave_3d"]
    sp_dir = RUNS / "td_3d_benchmarks_supp_20261219"
    sph = d3["sphere_h10"]

    fig = plt.figure(figsize=(W2, 2.55))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.02, 1.05], wspace=0.45)
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    # (a) 3D periodic P-wave body-diagonal / axial ratio vs Prop 2 3D theory
    order = ["quad_np1_o0", "cubic_np1_o0", "cubic_np2_o05", "quad_np2_o05"]
    xlabs = ["Quad\n$1, o{=}0$", "Cubic\n$1, o{=}0$", "Cubic\n$2, o{=}\\frac{1}{2}$", "Quad\n$2, o{=}\\frac{1}{2}$"]
    xs = np.arange(len(order))
    th3 = [pw[k]["theory_ratio_3d"] for k in order]
    m3 = [pw[k]["runs"]["apic"]["ratio_diag_axis"] for k in order]
    ax1.axhline(1.0, color="#6B7280", ls="--", lw=0.85)
    ax1.axhspan(0.70, 1.0, color=C_SKY, alpha=0.07, zorder=0)
    ax1.axhspan(1.0, 1.25, color=C_ORANGE, alpha=0.07, zorder=0)
    ax1.bar(xs, m3, width=0.52, color=C_BLUE, edgecolor="#1F2937", lw=0.45, alpha=0.86, label="3D P-wave meas.", zorder=3)
    ax1.scatter(xs, th3, color=C_ORANGE, marker="D", s=26, edgecolor="white", lw=0.5, zorder=6, label="Prop. 2 (3D theory)")
    ax1.text(0.0, 0.92, r"$c_2^2<2c_4$", fontsize=6.4, fontweight="bold", color=C_BLUE, ha="center",
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85))
    ax1.text(2.45, 1.21, r"$c_2^2>2c_4$", fontsize=6.4, fontweight="bold", color=C_ORANGE, ha="center")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlabs, fontsize=6.3)
    ax1.set_ylabel(r"3D ratio $L_{\mathrm{diag}}/L_{\mathrm{axis}}$")
    ax1.set_ylim(0.72, 1.25)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper center", ncol=1, fontsize=6.4, bbox_to_anchor=(0.48, -0.24))
    panel_tag(ax1, "(a)", x=-0.24)

    # (b) 3D sphere energy loss vs dt at h = 10 mm
    dts_us = [0.625, 1.25, 2.5, 5.0]
    dts_s = [6.25e-7, 1.25e-6, 2.5e-6, 5.0e-6]
    for sc, col, ls, mk, lab in (
        ("flip99", C_GOLD, "-.", "^", "FLIP-0.99"),
        ("apic", C_ORANGE, "--", "s", "APIC"),
        ("aflip99", C_BLUE, "-", "o", "AFLIP-0.99"),
        ("aflip999", C_PURPLE, "-", "D", "AFLIP-0.999"),
    ):
        vals = [abs(sph[f"{sc}_h0.01_dt{d:g}"]["E_rel"]) * 100.0 for d in dts_s]
        ax2.semilogx(dts_us, vals, color=col, ls=ls, lw=1.45, marker=mk, ms=3.7, label=lab)
    ax2.annotate(r"$34.5\times$ lower", xy=(0.66, 0.85), xytext=(1.65, 5.2),
                 fontsize=6.4, fontweight="bold", color=C_PURPLE,
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#D8B4FE", lw=0.5, alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.75))
    ax2.set_xticks(dts_us)
    ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.set_xticklabels(["0.625", "1.25", "2.5", "5"])
    ax2.set_xlabel(r"Time step $\Delta t$ ($\mu$s)")
    ax2.set_ylabel(r"3D sphere loss $|E_{\mathrm{rel}}|$ (%)")
    ax2.set_ylim(-0.6, 27.5)
    ax2.grid(True)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.4, columnspacing=0.6, bbox_to_anchor=(0.48, -0.24))
    panel_tag(ax2, "(b)", x=-0.24)

    # (c) 3D sphere equatorial slice (h=6.25 mm, Np=137,376, AFLIP-0.99)
    sl = np.load(sp_dir / "sphere_slice_aflip99_h0.00625.npz")
    rx = sl["rx"] * 1e3
    ry = sl["ry"] * 1e3
    spec = sl["p_diss_norm"] / float(sl["mean_all_p_diss"])
    sc = ax3.scatter(rx, ry, c=spec, s=1.6, cmap="inferno", vmin=0.0, vmax=3.5, rasterized=True)
    th = np.linspace(0, 2 * math.pi, 200)
    ax3.plot(100.0 * np.cos(th), 100.0 * np.sin(th), color="#111827", lw=0.85)
    ax3.plot(87.5 * np.cos(th), 87.5 * np.sin(th), color="white", ls="--", lw=0.8)
    ax3.set_aspect("equal")
    ax3.set_xlim(-106, 106)
    ax3.set_ylim(-106, 106)
    ax3.set_xticks([-100, 0, 100])
    ax3.set_yticks([-100, 0, 100])
    ax3.set_xlabel("$x$ (mm)")
    ax3.set_ylabel("$y$ (mm)")
    cax = ax3.inset_axes([0.10, -0.34, 0.80, 0.065])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="max")
    cb.set_ticks([0, 1, 2, 3.5])
    cb.set_ticklabels(["0", "1", "2", r"$\geq 3.5$"])
    cb.set_label(r"Loss ($\times$ sphere avg.)", fontsize=6.5, labelpad=1.5)
    cb.ax.tick_params(labelsize=6.4, length=2.0)

    fig.canvas.draw()
    b1 = ax1.get_position()
    b3 = ax3.get_position()
    fig.text(b3.x0 - 0.24 * b3.width, b1.y0 + 1.09 * b1.height, "(c)", ha="left", va="top",
             fontsize=7.6, fontweight="bold", color="#111827")

    save(fig, "Fig16.pdf")


def main():
    fig01_transfer_cycle()
    fig02_offset_anisotropy()
    fig03_aflip_spectra()
    fig04_rod_closures()
    fig05_selection_map()
    fig06_cyl_operator_spectrum()
    fig07_cyl_split_recovery()
    fig12_plane_wave_anisotropy()
    fig13_curved_disk_nonconforming()
    fig08_q4_and_schemes()
    fig09_cyl_budget_layers()
    fig11_cyl_fields_compare()
    fig14_conv_and_alpha_pareto()
    fig10_cell_crossing_dissipation()
    fig15_colliding_disks_2d()
    fig16_3d_benchmarks()


if __name__ == "__main__":
    main()
