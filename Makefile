CC ?= gcc
CFLAGS ?= -O3 -march=native -fPIC

src/libkdtree.so: src/kdtree.c
	$(CC) $(CFLAGS) -shared -o $@ $<

test: src/libkdtree.so
	python3 src/test_kd.py

# Stamp written only after every download succeeds, so an interrupted
# fetch is retried and a finished one is not repeated.
data/.complete: scripts/get_data.sh
	bash scripts/get_data.sh
	touch $@

data: data/.complete

bench: src/libkdtree.so data/.complete
	cd src && python3 bench.py leaf dims rule real nscale && python3 pca_agreement.py

figures:
	cd src && python3 concept_figures.py && python3 plots.py && python3 tables.py

.PHONY: test data bench figures
