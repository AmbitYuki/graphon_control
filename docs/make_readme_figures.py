"""Generate the figures embedded in README.md from the package itself.

    python docs/make_readme_figures.py

The diagnostics use a randomly initialised policy on the benchmark plant; they illustrate what the tools measure and
are not trained benchmark results.
"""
import os
import sys

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from graphon_control.core import grid_placement, radial_kernel, sample_wiring, zeta  # noqa: E402
from graphon_control.core.wiring import operator_error, sample_dense_wiring  # noqa: E402
from graphon_control.eval import placement_gap_curve, sample_morphologies  # noqa: E402
from graphon_control.eval.mlmc_study import level_study  # noqa: E402
from graphon_control.plants import make_plant  # noqa: E402
from graphon_control.policies.graphon import BoundPolicy, GraphonNetwork, GraphonSpec  # noqa: E402
from graphon_control.rl.certificate import CertificateComputer, CertificateConfig  # noqa: E402

OUT = os.path.join(HERE, "assets")
BLUE, VERM, GREEN, ORANGE, SKY, PURPLE = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7"
INK, GRID = "#24292f", "#d0d7de"

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#eaeef2", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.dpi": 220, "savefig.facecolor": "white", "legend.frameon": False,
})
DIV = LinearSegmentedColormap.from_list("bv", [BLUE, "#FFFFFF", VERM])


def box(ax, x, y, w, h, title, lines, color, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=color, lw=1.6))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.32), w, 0.32, boxstyle="round,pad=0.02,rounding_size=0.06", fc=color, ec=color))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="center", color="white", fontweight="bold", fontsize=fs + 0.5)
    for i, t in enumerate(lines):
        ax.text(x + 0.12, y + h - 0.55 - 0.27 * i, t, ha="left", va="center", fontsize=fs - 0.5)


def arrow(ax, p, q, color=INK, rad=0.0, lw=1.4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


def fig_workflow():
    fig, ax = plt.subplots(figsize=(11, 2.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 2.5)
    ax.axis("off")
    ax.grid(False)
    specs = [
        (0.1, "1  Train", BLUE, ["coupled multilevel gradient", "levels n_l = n_0 r^l, shared Θ±σu", "+ certificate penalty  λ_c",
                                 "+ operator-norm budget  λ_L"]),
        (3.85, "2  Certify once", GREEN, ["reference instance n_ref ≈ 16", "r̂ = min σ_min(zI − M) on |z| = ϑ",
                                          "certified size n:  ω_n + ω_ref < r̂", "‖L_n^t‖ ≤ ϑ^{t+1} / (r̂ − ω_ref − ω_n)"]),
        (7.6, "3  Deploy", VERM, ["any morphology, any module count", "dense W/n  or  sampled wiring D(ε_w)",
                                  "cost per step  O(n D d²)", "no retraining, no new parameters"]),
    ]
    for x, title, c, lines in specs:
        box(ax, x, 0.35, 3.3, 1.95, title, lines, c)
    arrow(ax, (3.42, 1.1), (3.83, 1.1))
    arrow(ax, (7.17, 1.1), (7.58, 1.1))
    ax.text(3.62, 1.3, "Θ", ha="center", fontsize=10, fontweight="bold")
    ax.text(7.38, 1.3, "r̂", ha="center", fontsize=10, fontweight="bold")
    ax.text(5.5, 0.08, "one parameter vector  Θ  ·  size-independent  ·  verified on a single reference loop", ha="center",
            fontsize=9, color="#57606a", style="italic")
    fig.savefig(os.path.join(OUT, "workflow.png"), bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(-0.15, 3.55)
    ax.axis("off")
    ax.grid(False)

    def row(x, y, w, h, title, sub, c, fill="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=fill, ec=c, lw=1.6))
        ax.text(x + 0.15, y + h * 0.68, title, fontweight="bold", color=c, fontsize=10, va="center")
        ax.text(x + 0.15, y + h * 0.28, sub, fontsize=8, va="center")

    row(0.1, 2.85, 10.8, 0.62, "scripts/ · experiments/ · configs/",
        "command-line entry points, YAML configurations, scale-controlled reproduction driver", "#57606a")
    row(0.1, 2.1, 10.8, 0.62, "eval",
        "protocol · transfer · scaling laws · stability · MLMC study · ablations · sensitivity · robustness · latency", PURPLE)
    row(0.1, 1.35, 10.8, 0.62, "rl",
        "multilevel estimator · certificate (Alg. 2) · trainer (Alg. 1) · deployment (Alg. 3) · PPO", VERM)
    row(0.1, 0.6, 3.5, 0.62, "theory", "constants · bounds · certificates", GREEN)
    row(3.75, 0.6, 3.5, 0.62, "policies", "graphon policy · actor/critic · baselines", ORANGE)
    row(7.4, 0.6, 3.5, 0.62, "plants", "kernel-coupled plant · benchmarks", SKY)
    row(0.1, -0.05, 6.2, 0.52, "core", "role spaces · placements · kernels · sparse wiring", BLUE, "#f6f8fa")
    row(6.45, -0.05, 4.45, 0.52, "nn", "reverse-mode autograd · modules · optimisers", "#57606a", "#f6f8fa")
    for x in (1.85, 5.5, 9.15):
        arrow(ax, (x, 1.22), (x, 1.35), color="#57606a", lw=1.1)
    for x in (1.85, 5.5):
        arrow(ax, (x, 0.47), (x, 0.6), color="#57606a", lw=1.1)
    arrow(ax, (8.6, 0.47), (8.6, 0.6), color="#57606a", lw=1.1)
    fig.savefig(os.path.join(OUT, "architecture.png"), bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def morph_kernel(x, warp=0.08, tau=0.45):
    ph = 2 * np.pi * (x + warp * np.sin(2 * np.pi * x))
    e = np.stack([np.cos(ph), np.sin(ph)], axis=-1)[None]
    return radial_kernel(e, e, tau, 1.0)[0] - 0.5 * radial_kernel(e, e, 1.2, 1.0)[0]


def fig_overview():
    from graphon_control.core.roles import torus
    fig = plt.figure(figsize=(11, 3.7))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 0.95, 0.95, 0.95, 1.0], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.grid(False)
    cm = plt.get_cmap("cividis")
    sp = torus(1)
    for n, R in ((8, 1.0), (16, 0.72), (32, 0.44)):
        pl = grid_placement(sp, n, "warped")
        xi = 1 + 0.3 * np.cos(2 * np.pi * pl.coords[:, 0])
        for i in range(n):
            a0, a1 = 2 * np.pi * i / n, 2 * np.pi * (i + 1) / n
            t = np.linspace(a0, a1, 10)
            ax.fill(np.r_[(R + .1) * np.cos(t), (R - .1) * np.cos(t[::-1])], np.r_[(R + .1) * np.sin(t), (R - .1) * np.sin(t[::-1])],
                    fc=cm((xi[i] - .7) / .6), ec="white", lw=.6, alpha=.3)
        ax.scatter(R * np.cos(2 * np.pi * pl.coords[:, 0]), R * np.sin(2 * np.pi * pl.coords[:, 0]), s=12, c=xi, cmap=cm,
                   vmin=.7, vmax=1.3, edgecolor="white", linewidth=.4, zorder=3)
        ax.text(0, R, f"n={n}", ha="center", va="center", fontsize=7, bbox=dict(fc="white", ec="none", pad=.5))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.25)
    ax.set_title("role space  Ω  with\nequitable placements", fontsize=9, fontweight="bold")
    for k, n in enumerate((8, 32, 128), start=1):
        a = fig.add_subplot(gs[k])
        pl = grid_placement(sp, n, "warped")
        a.imshow(morph_kernel(pl.coords[:, 0]), cmap=DIV, vmin=-1, vmax=1, interpolation="nearest")
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        a.set_title(f"W(x_i, x_j),  n = {n}", fontsize=9, fontweight="bold")
        for s in a.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.6)
    a = fig.add_subplot(gs[4])
    a.set_aspect("equal")
    a.axis("off")
    a.grid(False)
    rng = np.random.default_rng(3)
    pl = grid_placement(sp, 48, "centered")
    W = morph_kernel(pl.coords[:, 0])
    A = sample_wiring(W, 8, rng).to_dense()
    P = np.stack([np.cos(2 * np.pi * pl.coords[:, 0]), np.sin(2 * np.pi * pl.coords[:, 0])], 1)
    for i, j in zip(*np.nonzero(A)):
        if i < j:
            t = np.linspace(0, 1, 20)[:, None]
            c = 0.3 * (P[i] + P[j]) / 2
            pts = (1 - t) ** 2 * P[i] + 2 * (1 - t) * t * c + t ** 2 * P[j]
            a.plot(pts[:, 0], pts[:, 1], color=BLUE if A[i, j] > 0 else VERM, lw=.55, alpha=.65)
    a.scatter(P[:, 0], P[:, 1], s=7, color=INK, zorder=3)
    a.set_xlim(-1.2, 1.2)
    a.set_ylim(-1.2, 1.2)
    a.text(0, 0, f"D = 8\n{int((A != 0).sum() // 2)} edges", ha="center", va="center", fontsize=8)
    a.set_title("sampled sparse wiring", fontsize=9, fontweight="bold")
    fig.savefig(os.path.join(OUT, "overview.png"), bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def diagnostic_setup():
    plant = make_plant("myriapod", horizon=60, authority=20.0)
    sp = plant.spec
    net = GraphonNetwork(GraphonSpec(sp.d_s, sp.d_a, sp.xi_dim, 1, d_h=16, layers=2, enc_hidden=16, dec_hidden=16, embed_hidden=8))
    theta = net.init(np.random.default_rng(1))
    return plant, net, theta


def fig_diagnostics():
    plant, net, theta = diagnostic_setup()
    morphs = sample_morphologies(plant, 4, 0)
    sizes = [4, 8, 16, 32, 64, 128, 256]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(wspace=0.32))
    ax = axs[0]
    for kind, c, ls in (("warped", VERM, "-"), ("centered", BLUE, "--")):
        g = placement_gap_curve(plant, net, theta, morphs, sizes, 1024, kind, 60)
        ax.loglog(sizes, g.mean, color=c, ls=ls, marker="o", ms=4, lw=1.6, label=f"{kind} (slope {g.slope:.2f})")
        if kind == "warped":
            ref = g.mean[2] * (np.array(sizes) / sizes[2]) ** -1.0
    ax.loglog(sizes, ref, color="#8c959f", ls=":", lw=1.4, label=r"$\eta_n = 1/n$")
    ax.set_xlabel("number of modules n")
    ax.set_ylabel(r"return gap $|J_n - J_\infty|$")
    ax.set_title("closed-loop transfer", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.5)

    ax = axs[1]
    inst = morphs[0].instantiate(grid_placement(plant.space, 512, "centered"))
    W = np.asarray(BoundPolicy(net, net.layout.unflatten(theta), inst).prepared.W[0])[0]
    rng = np.random.default_rng(0)
    Ds = np.array([4, 8, 16, 32, 64, 128, 256])
    obs = np.array([[operator_error(W, sample_dense_wiring(W, d, rng)) for _ in range(6)] for d in Ds])
    ax.fill_between(Ds, obs.min(1), obs.max(1), color=BLUE, alpha=0.18, lw=0)
    ax.loglog(Ds, np.median(obs, 1), color=BLUE, marker="o", ms=4, lw=1.6, label="observed (median, range)")
    ax.loglog(Ds, zeta(512, Ds), color=VERM, ls="--", lw=1.6, label=r"bound $\zeta_n(D)$")
    ax.set_xlabel("expected degree D")
    ax.set_ylabel(r"$\frac{1}{n}\|\tilde A - W\|_2$")
    ax.set_title("sparse wiring, n = 512", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.5)

    ax = axs[2]
    st = level_study(plant, net, theta, 3, n0=8, samples=48, horizon=40, seed=0)
    lv = np.arange(len(st.sizes))
    unc = st.unc_variance.copy()
    unc[0] = st.variance[0]
    ax.semilogy(lv, unc, color="#8c959f", marker="o", ms=4, lw=1.6, label="independent levels")
    ax.semilogy(lv, st.variance, color=VERM, marker="o", ms=4, lw=1.8, label="coupled levels")
    ax.set_xticks(lv)
    ax.set_xticklabels([f"{l}\nn={n}" for l, n in zip(lv, st.sizes)], fontsize=8)
    ax.set_ylabel("variance of the level term")
    ax.set_title("multilevel coupling", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.5)
    fig.savefig(os.path.join(OUT, "diagnostics.png"), bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def fig_certificate():
    plant, net, theta = diagnostic_setup()
    morph = plant.spec.family.sample(np.random.default_rng(2))
    decay = plant.spec.certificate_defaults()["theta"]
    sizes = [4, 8, 16, 32, 64, 128, 256]
    n_refs = [4, 8, 16]
    M = np.zeros((len(n_refs), len(sizes)))
    for i, nr in enumerate(n_refs):
        comp = CertificateComputer(plant, net, CertificateConfig(n_ref=nr, theta=decay, contour_points=48))
        c = comp.compute(theta, morph, with_gradient=False).certificate
        for j, n in enumerate(sizes):
            om = (c.L_P + 2 * c.L_Q) * plant.space.cell_diameter(n)
            M[i, j] = (c.r_hat - c.omega_ref - om) / c.r_hat
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    im = ax.imshow(M, cmap=LinearSegmentedColormap.from_list("cert", [ORANGE, "#FFFFFF", GREEN]),
                   norm=TwoSlopeNorm(0, M.min() - 1e-9 if M.min() < 0 else -1e-3, max(M.max(), 1e-3)), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "✓" if M[i, j] > 0 else "✗", ha="center", va="center", fontsize=10,
                    color="#1a7f37" if M[i, j] > 0 else "#9a6700", fontweight="bold")
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels(sizes)
    ax.set_yticks(range(len(n_refs)))
    ax.set_yticklabels([f"n_ref = {n}" for n in n_refs])
    ax.set_xlabel("deployment size n")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("certified deployment sizes:  ω_n + ω_ref < r̂", fontweight="bold", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("relative margin", fontsize=8)
    cb.outline.set_linewidth(0.3)
    fig.savefig(os.path.join(OUT, "certificate.png"), bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (fig_workflow, fig_architecture, fig_overview, fig_diagnostics, fig_certificate):
        f()
        print("wrote", f.__name__)
