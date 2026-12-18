#!/usr/bin/env python3
"""The Python FAISS reference for the real-data test of `semantic::ivf::faiss`.

Searches an IVF index with raw little-endian f32 queries and writes the top-k ids and
scores per nprobe as JSON, for `OTZARIA_IVF_REAL_REFERENCE`. Needs `faiss-cpu` and numpy,
at the FAISS version `build_faiss.sh` pins.

    python3 tools/faiss/ivf_reference.py INDEX QUERIES.f32 OUT.json [--k 80] [--nprobe 32 64]
"""

import argparse
import hashlib
import json

import faiss
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("index")
    parser.add_argument("queries")
    parser.add_argument("out")
    parser.add_argument("--k", type=int, default=80)
    parser.add_argument("--nprobe", type=int, nargs="+", default=[32, 64])
    args = parser.parse_args()

    index = faiss.read_index(args.index, faiss.IO_FLAG_MMAP_IFC | faiss.IO_FLAG_READ_ONLY)
    ivf = faiss.extract_index_ivf(index)
    queries = np.fromfile(args.queries, dtype="<f4")
    if queries.size % index.d:
        raise SystemExit(f"{args.queries}: {queries.size} floats is not a multiple of d={index.d}")
    queries = queries.reshape(-1, index.d)

    # Which index this is for: another build of the same segment answers otherwise.
    sizes = np.array([ivf.invlists.list_size(i) for i in range(ivf.nlist)], dtype="<u8")
    result = {
        "faiss_version": faiss.__version__,
        "k": args.k,
        "dim": index.d,
        "queries": len(queries),
        "list_sizes_sha256": hashlib.sha256(sizes.tobytes()).hexdigest(),
        "nprobe": {},
    }
    for nprobe in args.nprobe:
        ivf.nprobe = nprobe
        # One query per call, as the crate searches: a batch takes the coarse step
        # through BLAS, whose rounding moves scores by ~1e-7 and can swap near-ties.
        rows = [index.search(queries[i : i + 1], args.k) for i in range(len(queries))]
        result["nprobe"][str(nprobe)] = {
            "ids": [ids[0].tolist() for _, ids in rows],
            # float32 to float64 is exact, and JSON keeps every digit of the double.
            "scores": [[float(s) for s in scores[0]] for scores, _ in rows],
        }
    with open(args.out, "w") as out:
        json.dump(result, out)


if __name__ == "__main__":
    main()
