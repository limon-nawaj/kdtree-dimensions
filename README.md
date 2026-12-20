# When does a k-d tree stop paying off?

Code and raw results for the paper *When Does a K-d Tree Stop Paying Off? An Empirical Study of Exact Nearest Neighbor Search Across Dimensions*.

The folk rule says a k-d tree beats a linear scan only when n ≫ 2^k. This repo measures where the line actually falls, using a small bucket k-d tree in C, scikit-learn's KDTree and BallTree, and a BLAS brute-force scan.

Short version: on uniform data the tree lost to brute force at about 11, 13 and 14 dimensions for 10k, 100k and 1M points, several dimensions before log₂ n. Clustered and real low-dimensional data are a different story (270× faster on 2-D housing coordinates).

## Layout

```
src/kdtree.c           the k-d tree (median split, bucket leaves, cyclic or widest-spread axis)
src/kd.py              ctypes wrapper
src/test_kd.py         checks every answer against brute force (168 configurations)
src/bench.py           all timing experiments
src/pca_agreement.py   Fashion-MNIST: neighbor agreement and 1-NN accuracy after PCA
src/concept_figures.py Figures 1-2 (drawn from a real tree and search trace)
src/plots.py           Figures 3-5
src/tables.py          paper tables, built straight from results/*.csv
results/               raw CSVs from the runs reported in the paper, plus environment.json
figures/               PNGs used in the paper
```

## Reproduce

```bash
pip install -r requirements.txt
make            # builds src/libkdtree.so
make test
make data       # downloads Fashion-MNIST and California Housing into ./data (make bench does this if needed)
make bench      # about 20 minutes on one core
make figures
```

Everything runs single-threaded (BLAS is pinned to one thread inside `bench.py`). Absolute times will differ on your machine; the shape of the curves is the point.

## License

Code: MIT. Fashion-MNIST is MIT-licensed by Zalando Research. California Housing comes from Pace & Barry (1997), via the copy in Géron's handson-ml2 repository.
