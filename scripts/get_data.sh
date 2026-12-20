#!/usr/bin/env bash
# Downloads the two real datasets into ./data
set -euo pipefail
mkdir -p data && cd data
FM=https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion
for f in train-images-idx3-ubyte.gz t10k-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -fsSL -o "$f" "$FM/$f"
done
curl -fsSL -o housing.csv https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv
echo "done"
