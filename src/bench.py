"""Benchmarks for exact 1-NN search: C k-d tree vs scikit-learn KDTree / BallTree vs brute force.

Usage: python bench.py <experiment> [...]
Experiments: leaf, dims, nscale, rule, real
All runs single-threaded (BLAS pinned to one thread). Results go to ../results/*.csv
"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
import sys, time, gzip, csv, json, platform
import numpy as np
from sklearn.neighbors import KDTree as SKKD, BallTree as SKBall
from sklearn.decomposition import PCA

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kd import KDTree as CKD

RES = os.path.join(HERE, "..", "results")
DATA = os.environ.get("KD_DATA", os.path.join(HERE, "..", "data"))
SEED = 2026
REPEATS = 3


def timed(fn, repeats=REPEATS):
    best, out = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter(); out = fn(); dt = time.perf_counter() - t0
        best = min(best, dt)
    return best, out


def brute_nn(X, Q, chunk=128):
    xx = (X * X).sum(1)
    idx = np.empty(len(Q), np.int64)
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk]
        d2 = xx[None, :] - 2.0 * q @ X.T
        idx[s:s + chunk] = d2.argmin(1)
    return idx


def uniform(n, d, rng):
    return rng.random((n, d))


def clustered(n, d, rng, k=20, sd=0.05):
    centers = rng.random((k, d))
    lab = rng.integers(0, k, n)
    return centers[lab] + rng.normal(0, sd, (n, d))


def anisotropic(n, d, rng):
    # coordinate j has range 2^-j: data stretched along a few axes
    return rng.random((n, d)) * (0.5 ** np.arange(d))[None, :]


def run_methods(X, Q, methods=("ckd", "skkd", "ball", "brute"), leaf=16, sk_leaf=40, rule="cyclic", repeats=REPEATS):
    """Return dict of results per method. Correctness checked against brute force distances."""
    out = {}
    tb, ref_idx = timed(lambda: brute_nn(X, Q), repeats)
    ref_d = np.linalg.norm(X[ref_idx] - Q, axis=1)
    if "brute" in methods:
        out["brute"] = dict(build_s=0.0, query_s=tb)
    if "ckd" in methods:
        tbuild, t = timed(lambda: CKD(X, leaf, rule), 1)
        tq, (idx, dist, dc, nc) = timed(lambda: t.query(Q), repeats)
        assert np.allclose(dist, ref_d, rtol=1e-7, atol=1e-7), "ckd mismatch"
        out["ckd"] = dict(build_s=tbuild, query_s=tq, dist_frac=float(dc.mean() / len(X)),
                          dist_mean=float(dc.mean()), nodes_mean=float(nc.mean()))
    if "skkd" in methods:
        tbuild, t = timed(lambda: SKKD(X, leaf_size=sk_leaf), 1)
        tq, (dist, _) = timed(lambda: t.query(Q, k=1), repeats)
        assert np.allclose(dist[:, 0], ref_d, rtol=1e-7, atol=1e-7), "skkd mismatch"
        out["skkd"] = dict(build_s=tbuild, query_s=tq)
    if "ball" in methods:
        tbuild, t = timed(lambda: SKBall(X, leaf_size=sk_leaf), 1)
        tq, (dist, _) = timed(lambda: t.query(Q, k=1), repeats)
        assert np.allclose(dist[:, 0], ref_d, rtol=1e-7, atol=1e-7), "ball mismatch"
        out["ball"] = dict(build_s=tbuild, query_s=tq)
    return out


def write(name, rows):
    os.makedirs(RES, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(RES, name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", name, len(rows), "rows", flush=True)


def flatten(base, res):
    rows = []
    for m, r in res.items():
        row = dict(base); row["method"] = m; row.update(r)
        row["us_per_query"] = r["query_s"] / base["m"] * 1e6
        rows.append(row)
    return rows


def exp_leaf():
    rng = np.random.default_rng(SEED)
    rows = []
    for d in (3, 8):
        X = uniform(100_000, d, rng); Q = uniform(1000, d, rng)
        for leaf in (1, 2, 4, 8, 16, 32, 64, 128):
            res = run_methods(X, Q, methods=("ckd",), leaf=leaf)
            rows += flatten(dict(exp="leaf", dist="uniform", n=len(X), d=d, m=len(Q), leaf=leaf), res)
            print(d, leaf, res["ckd"]["query_s"], flush=True)
    write("leaf", rows)


def exp_dims():
    rows = []
    n, m = 100_000, 1000
    for dist_name, gen in (("uniform", uniform), ("clustered", clustered)):
        for d in (2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64):
            rng = np.random.default_rng(SEED + d)
            allp = gen(n + m, d, rng)
            X, Q = allp[:n], allp[n:]
            res = run_methods(X, Q)
            rows += flatten(dict(exp="dims", dist=dist_name, n=n, d=d, m=m), res)
            print(dist_name, d, {k: round(v["query_s"], 3) for k, v in res.items()}, flush=True)
    write("dims", rows)


def exp_nscale():
    rows = []
    for n in (10_000, 100_000, 1_000_000):
        m = 1000 if n <= 100_000 else 300
        for d in (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32):
            rng = np.random.default_rng(SEED + 7 * d + n)
            allp = uniform(n + m, d, rng)
            X, Q = allp[:n], allp[n:]
            res = run_methods(X, Q, methods=("ckd", "brute"), repeats=2 if n > 100_000 else 3)
            rows += flatten(dict(exp="nscale", dist="uniform", n=n, d=d, m=m), res)
            print(n, d, res["ckd"]["dist_frac"], res["ckd"]["query_s"] / res["brute"]["query_s"], flush=True)
    write("nscale", rows)


def exp_rule():
    rows = []
    n, m = 100_000, 1000
    for dist_name, gen in (("uniform", uniform), ("anisotropic", anisotropic), ("clustered", clustered)):
        for d in (4, 8, 16):
            rng = np.random.default_rng(SEED + 3 * d)
            allp = gen(n + m, d, rng)
            X, Q = allp[:n], allp[n:]
            for rule in ("cyclic", "spread"):
                res = run_methods(X, Q, methods=("ckd",), rule=rule)
                rows += flatten(dict(exp="rule", dist=dist_name, n=n, d=d, m=m, rule=rule), res)
                print(dist_name, d, rule, res["ckd"]["dist_frac"], flush=True)
    write("rule", rows)


def load_fashion():
    def read(fn):
        with gzip.open(os.path.join(DATA, fn)) as f:
            return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float64) / 255.0
    return read("train-images-idx3-ubyte.gz"), read("t10k-images-idx3-ubyte.gz")


def load_housing():
    import pandas as pd
    df = pd.read_csv(os.path.join(DATA, "housing.csv")).dropna()
    return df


def exp_real():
    rows = []
    rng = np.random.default_rng(SEED)
    # California Housing: 2-D coordinates and 8 standardized numeric features
    df = load_housing()
    for label, cols in (("housing-geo", ["longitude", "latitude"]),
                        ("housing-8d", ["longitude", "latitude", "housing_median_age", "total_rooms",
                                        "total_bedrooms", "population", "households", "median_income"])):
        A = df[cols].to_numpy(np.float64)
        A = (A - A.mean(0)) / A.std(0)
        A = A + rng.normal(0, 1e-9, A.shape)  # break exact ties so method results are comparable
        perm = rng.permutation(len(A)); q = perm[:1000]; x = perm[1000:]
        res = run_methods(A[x], A[q])
        rows += flatten(dict(exp="real", dataset=label, n=len(x), d=A.shape[1], m=1000), res)
        print(label, {k: round(v["query_s"], 4) for k, v in res.items()}, flush=True)
    # Fashion-MNIST: PCA to d dimensions (fit on training images), plus raw pixels
    Xtr, Xte = load_fashion()
    Qte = Xte[rng.permutation(len(Xte))[:1000]]
    pca = PCA(n_components=64, random_state=SEED).fit(Xtr)
    Ztr, Zte = pca.transform(Xtr), pca.transform(Qte)
    evr = np.cumsum(pca.explained_variance_ratio_)
    for d in (2, 4, 8, 16, 32, 64):
        res = run_methods(np.ascontiguousarray(Ztr[:, :d]), np.ascontiguousarray(Zte[:, :d]))
        rows += flatten(dict(exp="real", dataset=f"fashion-pca{d}", n=len(Ztr), d=d, m=1000,
                             var_explained=float(evr[d - 1])), res)
        print("fashion", d, {k: round(v["query_s"], 3) for k, v in res.items()}, flush=True)
    res = run_methods(Xtr, Qte, repeats=1)
    rows += flatten(dict(exp="real", dataset="fashion-raw784", n=len(Xtr), d=784, m=1000), res)
    print("fashion raw", {k: round(v["query_s"], 3) for k, v in res.items()}, flush=True)
    write("real", rows)


def env():
    import sklearn
    info = dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                cpu=platform.processor() or platform.machine(), threads=1)
    try:
        info["cpu"] = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    os.makedirs(RES, exist_ok=True)
    json.dump(info, open(os.path.join(RES, "environment.json"), "w"), indent=2)


if __name__ == "__main__":
    env()
    for name in sys.argv[1:]:
        t0 = time.time()
        globals()["exp_" + name]()
        print(f"[{name}] done in {time.time() - t0:.0f}s", flush=True)
