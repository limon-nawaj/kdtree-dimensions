"""How often the exact 1-NN after PCA reduction equals the exact 1-NN in raw pixel space (Fashion-MNIST)."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="2")
import numpy as np, csv
from sklearn.decomposition import PCA
import bench
Xtr, Xte = bench.load_fashion()
rng = np.random.default_rng(bench.SEED)               # same query sample as bench.exp_real
sel = rng.permutation(len(Xte))[:1000]
Qte = Xte[sel]
import gzip
def labels(fn):
    with gzip.open(os.path.join(bench.DATA, fn)) as f:
        return np.frombuffer(f.read(), np.uint8, offset=8)
ytr, yte = labels("train-labels-idx1-ubyte.gz"), labels("t10k-labels-idx1-ubyte.gz")[sel]
raw = bench.brute_nn(Xtr, Qte)
raw_acc = float((ytr[raw] == yte).mean()); print("raw 1-NN accuracy", raw_acc)
pca = PCA(n_components=64, random_state=bench.SEED).fit(Xtr)
Z, Zq = pca.transform(Xtr), pca.transform(Qte)
rows = []
for d in (2, 4, 8, 16, 32, 64):
    idx = bench.brute_nn(np.ascontiguousarray(Z[:, :d]), np.ascontiguousarray(Zq[:, :d]))
    rows.append(dict(d=d, same_neighbor=float((idx == raw).mean()), nn1_accuracy=float((ytr[idx] == yte).mean())))
    print(rows[-1])
with open(os.path.join(bench.RES, "pca_agreement.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["d", "same_neighbor", "nn1_accuracy"]); w.writeheader(); w.writerows(rows + [dict(d=784, same_neighbor=1.0, nn1_accuracy=raw_acc)])
