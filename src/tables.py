"""Build the paper's tables directly from results/*.csv -> results/tables.json"""
import json, os, numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
f = lambda x, nd=1: f"{x:,.{nd}f}"
def us(x):
    return f"{x:,.2f}" if x < 10 else (f"{x:,.1f}" if x < 100 else f"{x:,.0f}")
def pct(x):
    return "<0.1" if x < 0.001 else (f"{x*100:.1f}" if x < 0.995 else ("100" if x >= 0.9995 else f"{x*100:.1f}"))
T = {}
d = pd.read_csv(f"{R}/dims.csv")
rows = []
for dist in ("uniform", "clustered"):
    for k in (2, 4, 8, 12, 16, 32, 64):
        s = d[(d.dist == dist) & (d.d == k)].set_index("method")
        rows.append([dist.capitalize() if k == 2 else "", str(k), us(s.us_per_query["ckd"]), us(s.us_per_query["skkd"]),
                     us(s.us_per_query["ball"]), us(s.us_per_query["brute"]), pct(s.dist_frac["ckd"])])
T["dims"] = rows
n = pd.read_csv(f"{R}/nscale.csv")
k_ = n[n.method == "ckd"].set_index(["n", "d"]); b_ = n[n.method == "brute"].set_index(["n", "d"])
sp = b_.query_s / k_.query_s
rows = []
for N in (10_000, 100_000, 1_000_000):
    x = sp.loc[N]; ds = x.index.values; v = np.log(x.values)
    i = np.where(v < 0)[0][0]; d0, d1 = ds[i - 1], ds[i]
    c = d0 + (0 - v[i - 1]) * (d1 - d0) / (v[i] - v[i - 1])
    rows.append([f"{N:,}", f"{np.log2(N):.1f}", f"{c:.1f}", f"{x.loc[d0]:.2f}× at k = {d0}", f"{x.loc[d1]:.2f}× at k = {d1}",
                 f"{pct(k_.loc[(N, d0)].dist_frac)}–{pct(k_.loc[(N, d1)].dist_frac)}"])
T["nscale"] = rows
r = pd.read_csv(f"{R}/real.csv")
names = {"housing-geo": "California Housing, coordinates", "housing-8d": "California Housing, 8 features"}
rows = []
for ds in ("housing-geo", "housing-8d"):
    s = r[r.dataset == ds].set_index("method")
    rows.append([names[ds], f"{int(s.n.iloc[0]):,}", str(int(s.d.iloc[0])), us(s.us_per_query["ckd"]), us(s.us_per_query["skkd"]),
                 us(s.us_per_query["ball"]), us(s.us_per_query["brute"]), pct(s.dist_frac["ckd"])])
T["housing"] = rows
a = pd.read_csv(f"{R}/pca_agreement.csv").set_index("d")
raw = r[r.dataset == "fashion-raw784"].set_index("method")
rawbrute = raw.us_per_query["brute"]
rows = []
for k in (2, 4, 8, 16, 32, 64, 784):
    ds = "fashion-raw784" if k == 784 else f"fashion-pca{k}"
    s = r[r.dataset == ds].set_index("method")
    ve = "100" if k == 784 else f"{s.var_explained.iloc[0]*100:.1f}"
    rows.append(["784 (raw)" if k == 784 else str(k), ve, f"{a.same_neighbor[k]*100:.1f}", f"{a.nn1_accuracy[k]*100:.1f}",
                 us(s.us_per_query["ckd"]), us(s.us_per_query["brute"]), pct(s.dist_frac["ckd"]),
                 (f"{rawbrute / s.us_per_query['ckd']:.2f}×" if rawbrute / s.us_per_query['ckd'] < 1 else f"{rawbrute / s.us_per_query['ckd']:,.1f}×") if rawbrute / s.us_per_query['ckd'] < 100 else f"{rawbrute / s.us_per_query['ckd']:,.0f}×"])
T["fashion"] = rows
ru = pd.read_csv(f"{R}/rule.csv")
rows = []
for dist in ("uniform", "anisotropic", "clustered"):
    for k in (4, 8, 16):
        s = ru[(ru.dist == dist) & (ru.d == k)].set_index("rule")
        rows.append([dist.capitalize() if k == 4 else "", str(k), pct(s.dist_frac["cyclic"]), pct(s.dist_frac["spread"]),
                     us(s.us_per_query["cyclic"]), us(s.us_per_query["spread"]),
                     f"{s.us_per_query['cyclic']/s.us_per_query['spread']:.1f}×"])
T["rule"] = rows
lf = pd.read_csv(f"{R}/leaf.csv")
T["leaf"] = [[str(b)] + [us(lf[(lf.d == k) & (lf.leaf == b)].us_per_query.iloc[0]) for k in (3, 8)] for b in (1, 2, 4, 8, 16, 32, 64, 128)]
json.dump(T, open(f"{R}/tables.json", "w"), indent=1, ensure_ascii=False)
for k, v in T.items():
    print(k); [print("  ", row) for row in v]
