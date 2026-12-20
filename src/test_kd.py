"""Check the C k-d tree against brute force on random and duplicate-heavy data."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from kd import KDTree

def brute(X, Q):
    d2 = ((Q[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    return np.sqrt(d2.min(1))

rng = np.random.default_rng(0)
cases = 0
for d in (1, 2, 3, 5, 8, 16, 32):
    for n in (1, 7, 100, 3000):
        for leaf in (1, 4, 16):
            for rule in ("cyclic", "spread"):
                X = rng.random((n, d))
                if n > 10:  # add exact duplicates and a repeated coordinate
                    X[: n // 10] = X[0]; X[:, 0] = np.round(X[:, 0], 1)
                Q = rng.random((200, d))
                t = KDTree(X, leaf, rule)
                idx, dist, dc, _ = t.query(Q)
                ref = brute(X, Q)
                assert np.allclose(dist, ref), (d, n, leaf, rule)
                assert np.allclose(np.linalg.norm(X[idx] - Q, axis=1), ref)
                assert (dc <= n).all()
                cases += 1
print(f"all {cases} cases match brute force")
