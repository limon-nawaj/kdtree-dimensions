"""Compare a fresh run (results/) against the paper's numbers (results_paper/).

Reports points examined, 1-NN accuracy and break-even dimensions side by side.
Usage: python scripts/compare_results.py [repo_root]   (default: this repo)
"""
import sys, numpy as np, pandas as pd
import os
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
P, N = f"{root}/results_paper", f"{root}/results"
pd.set_option("display.width", 200, "display.max_rows", 500)

def load(name):
    return pd.read_csv(f"{P}/{name}.csv"), pd.read_csv(f"{N}/{name}.csv")

def pct(x):
    return "" if pd.isna(x) else f"{x*100:.3g}"

# ---------- points examined (dist_frac, our C tree) ----------
print("=" * 70, "\nPOINTS EXAMINED (% of n, C k-d tree)\n")
specs = {"dims": ["dist", "d"], "nscale": ["n", "d"], "real": ["dataset", "d"],
         "rule": ["dist", "d", "rule"], "leaf": ["d", "leaf"]}
allexact = True
for name, keys in specs.items():
    a, b = load(name)
    a, b = a[a.method == "ckd"], b[b.method == "ckd"]
    m = a.merge(b, on=keys, suffixes=("_paper", "_new"), how="outer")
    m["paper_%"] = m.dist_frac_paper.map(pct); m["new_%"] = m.dist_frac_new.map(pct)
    m["match"] = np.where(m.dist_frac_paper == m.dist_frac_new, "exact", "DIFF")
    allexact &= (m.match == "exact").all()
    print(f"-- {name}.csv ({(m.match=='exact').sum()}/{len(m)} exact)")
    print(m[keys + ["paper_%", "new_%", "match"]].to_string(index=False), "\n")

# ---------- 1-NN accuracy ----------
print("=" * 70, "\n1-NN ACCURACY, Fashion-MNIST after PCA (%)\n")
a, b = load("pca_agreement")
m = a.merge(b, on="d", suffixes=("_paper", "_new"))
for c in ("nn1_accuracy", "same_neighbor"):
    m[c + "_paper"] *= 100; m[c + "_new"] *= 100
m["match"] = np.where((m.nn1_accuracy_paper == m.nn1_accuracy_new) &
                      (m.same_neighbor_paper == m.same_neighbor_new), "exact", "DIFF")
print(m.round(1).to_string(index=False), "\n")

# ---------- break-even dimension (same interpolation as tables.py) ----------
print("=" * 70, "\nBREAK-EVEN DIMENSION (tree stops beating brute force, uniform data)\n")
def breakeven(df):
    k = df[df.method == "ckd"].set_index(["n", "d"]); br = df[df.method == "brute"].set_index(["n", "d"])
    sp = br.query_s / k.query_s; out = {}
    for n in sorted(sp.index.get_level_values(0).unique()):
        x = sp.loc[n]; ds = x.index.values; v = np.log(x.values)
        neg = np.where(v < 0)[0]
        if len(neg) == 0:
            out[n] = (np.nan, "", ""); continue
        i = neg[0]; d0, d1 = ds[i - 1], ds[i]
        c = d0 + (0 - v[i - 1]) * (d1 - d0) / (v[i] - v[i - 1])
        out[n] = (c, f"{x.loc[d0]:.2f}x @ k={d0}", f"{x.loc[d1]:.2f}x @ k={d1}")
    return out, sp
a, b = load("nscale")
ea, spa = breakeven(a); eb, spb = breakeven(b)
rows = [[f"{n:,}", f"{np.log2(n):.1f}", f"{ea[n][0]:.1f}", f"{eb[n][0]:.1f}",
         ea[n][1] + ", " + ea[n][2], eb[n][1] + ", " + eb[n][2]] for n in ea]
print(pd.DataFrame(rows, columns=["n", "log2 n", "paper", "new", "paper speedups", "new speedups"]).to_string(index=False))
print("\nSpeed-up brute/tree by dimension:")
print(pd.concat({"paper": spa.unstack(0), "new": spb.unstack(0)}, axis=1).round(2).to_string())

# housing headline (README: 270x on 2-D coordinates)
a, b = load("real")
for lab, x in (("paper", a), ("new", b)):
    s = x[x.dataset == "housing-geo"].set_index("method").us_per_query
    print(f"\nhousing-geo brute/tree speed-up, {lab}: {s['brute']/s['ckd']:.0f}x")

print("\nAll points-examined values exact:", allexact)
