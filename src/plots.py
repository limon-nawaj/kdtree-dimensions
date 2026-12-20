"""Plot benchmark results to ../figures (static PNGs for the paper)."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES, OUT = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "figures")
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.labelcolor": "#222222",
                     "xtick.color": "#555555", "ytick.color": "#555555", "axes.grid": True,
                     "grid.color": "#E6E6E6", "grid.linewidth": 0.6})
# categorical slots 1-4 from the validated default palette (adjacent pairs pass in light mode)
M = {"ckd": ("This paper's k-d tree (C)", "#257de0", "o"),
     "skkd": ("scikit-learn KDTree", "#f47230", "s"),
     "ball": ("scikit-learn BallTree", "#00b894", "^"),
     "brute": ("Brute force (BLAS)", "#f2a600", "D")}
INK = "#222222"


def lines(ax, df, x, y, methods=("ckd", "skkd", "ball", "brute")):
    for m in methods:
        s = df[df.method == m].sort_values(x)
        lab, c, mk = M[m]
        ax.plot(s[x], s[y], color=c, marker=mk, ms=5, lw=2, label=lab, markeredgecolor="white", markeredgewidth=0.8)


def fig_dims():
    d = pd.read_csv(os.path.join(RES, "dims.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, dist in zip(axes, ("uniform", "clustered")):
        lines(ax, d[d.dist == dist], "d", "us_per_query")
        ax.set_yscale("log"); ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16, 32, 64]); ax.set_xticklabels([2, 4, 8, 16, 32, 64])
        ax.set_title(f"{dist.capitalize()} data, n = 100,000", fontsize=10, color=INK)
        ax.set_xlabel("Dimensions (k)")
    axes[0].set_ylabel("Time per query (µs, log scale)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(OUT, "fig3_dims_time.png"), dpi=300); plt.close(fig)


def fig_nscale():
    d = pd.read_csv(os.path.join(RES, "nscale.csv"))
    k = d[d.method == "ckd"].set_index(["n", "d"])
    b = d[d.method == "brute"].set_index(["n", "d"])
    sp = (b["query_s"] / k["query_s"]).rename("speedup").reset_index()
    fr = k["dist_frac"].reset_index()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    cols = {10_000: "#257de0", 100_000: "#f47230", 1_000_000: "#00b894"}
    mks = {10_000: "o", 100_000: "s", 1_000_000: "^"}
    for n, c in cols.items():
        lab = f"n = {n:,}"
        s = fr[fr.n == n]; a1.plot(s.d, s.dist_frac * 100, color=c, marker=mks[n], ms=5, lw=2, label=lab, markeredgecolor="white")
        s = sp[sp.n == n]; a2.plot(s.d, s.speedup, color=c, marker=mks[n], ms=5, lw=2, label=lab, markeredgecolor="white")
        for ax in (a1, a2):
            ax.axvline(np.log2(n), color=c, lw=1, ls=":", alpha=0.9)
    a1.set_ylabel("Points examined per query (%)"); a1.set_xlabel("Dimensions (k)")
    a1.set_title("Share of the data each query touches", fontsize=10, color=INK)
    a2.set_yscale("log"); a2.axhline(1, color="#555555", lw=1)
    a2.set_ylabel("Speedup over brute force (log scale)"); a2.set_xlabel("Dimensions (k)")
    a2.set_title("Below 1, brute force wins", fontsize=10, color=INK)
    a2.text(31.5, 1.15, "break-even", ha="right", fontsize=8.5, color="#555555")
    h, l = a1.get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="#555555", ls=":", lw=1)); l.append("k = log₂ n (dotted, per n)")
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(OUT, "fig4_nscale.png"), dpi=300); plt.close(fig)


def fig_fashion():
    d = pd.read_csv(os.path.join(RES, "real.csv"))
    f = d[d.dataset.str.startswith("fashion-pca")].copy()
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    lines(ax, f, "d", "us_per_query")
    ax.set_yscale("log"); ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64]); ax.set_xticklabels([2, 4, 8, 16, 32, 64])
    ax.set_xlabel("PCA components kept (k)"); ax.set_ylabel("Time per query (µs, log scale)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_fashion.png"), dpi=300); plt.close(fig)


if __name__ == "__main__":
    fig_dims(); fig_nscale(); fig_fashion(); print("ok")
