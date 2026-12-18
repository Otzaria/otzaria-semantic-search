#!/usr/bin/env python3
"""Generate the tiny FAISS indexes under `tests/data/ivf_fixture/`.

`semantic::ivf::layout` reads a FAISS index file's bytes itself, so its tests need files
FAISS really wrote, not only ones built from the format as the tests understand it. These
are a few KB each, small enough to commit, and this script regenerates them.

What is written, each an `IndexIVFScalarQuantizer` (8-bit, non-uniform, inner product,
residual) whose ids are `0..n` in the order added:

* `dense.faiss` — 16 lists, d = 24, 640 vectors: most lists hold some, so FAISS writes the
  list sizes as `full`.
* `sparse.faiss` — the same quantizer trained on the same data, with only 5 vectors
  added: at most 5 of 16 lists are non-empty, so the sizes are written as `sprs`.
* `sq4.faiss` — as `dense.faiss` with 4-bit codes (`QT_4bit`).
* `pq.faiss` — an `IndexIVFPQ` (6 sub-quantizers of 8 bits, inner product, residual) over
  the same data.
* `expected.json` — for each index: its list sizes and ids as `invlists` reports them,
  the centroids, the scalar quantizer's trained ranges or the product quantizer's shape,
  and for each query FAISS's top 20 over every list (`nprobe = nlist`), labels
  and inner products.

Vectors come from a seeded generator, so the output is stable for the versions below:

    faiss-cpu 1.16.1, numpy 2.x

Usage: `python tools/make_ivf_fixture.py [out_dir]`.
"""

import json
import os
import sys

import faiss
import numpy as np

D = 24
NLIST = 16
N = 640
QUERIES = 6
TOP = 20
PQ_M = 6


def unit(rows):
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype("float32")


def describe(index, queries):
    invlists = index.invlists
    sizes = [int(invlists.list_size(i)) for i in range(index.nlist)]
    ids = [
        faiss.rev_swig_ptr(invlists.get_ids(i), sizes[i]).tolist() if sizes[i] else []
        for i in range(index.nlist)
    ]
    index.nprobe = index.nlist
    k = min(TOP, index.ntotal)
    distances, labels = index.search(queries, k)
    return {
        "d": index.d,
        "nlist": index.nlist,
        "ntotal": index.ntotal,
        "sizes": sizes,
        "ids": ids,
        "centroids": index.quantizer.reconstruct_n(0, index.nlist).ravel().tolist(),
        **(
            {"pq": {"M": index.pq.M, "nbits": index.pq.nbits}}
            if isinstance(index, faiss.IndexIVFPQ)
            else {"trained": faiss.vector_to_array(index.sq.trained).tolist()}
        ),
        "labels": labels.tolist(),
        "distances": distances.tolist(),
    }


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "tests/data/ivf_fixture"
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(20261218)
    data = unit(rng.standard_normal((N, D)))
    queries = unit(rng.standard_normal((QUERIES, D)))

    quantizer = faiss.IndexFlatIP(D)
    dense = faiss.IndexIVFScalarQuantizer(
        quantizer, D, NLIST, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
    )
    dense.train(data)
    sparse = faiss.clone_index(dense)
    dense.add(data)
    sparse.add(data[:5])

    sq4 = faiss.IndexIVFScalarQuantizer(
        faiss.IndexFlatIP(D), D, NLIST, faiss.ScalarQuantizer.QT_4bit, faiss.METRIC_INNER_PRODUCT
    )
    sq4.train(data)
    sq4.add(data)
    pq = faiss.IndexIVFPQ(faiss.IndexFlatIP(D), D, NLIST, PQ_M, 8, faiss.METRIC_INNER_PRODUCT)
    pq.train(data)
    pq.add(data)

    expected = {"queries": queries.ravel().tolist()}
    for name, index in (("dense", dense), ("sparse", sparse), ("sq4", sq4), ("pq", pq)):
        faiss.write_index(index, os.path.join(out, f"{name}.faiss"))
        expected[name] = describe(index, queries)
    with open(os.path.join(out, "expected.json"), "w") as f:
        json.dump(expected, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
