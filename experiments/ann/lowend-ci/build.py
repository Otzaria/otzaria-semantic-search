"""Build the IVF-SQ8 index straight from a published OXV segment, plus the inputs of the cold bench.

usage: build.py SEGMENT.oxv OUT_DIR QUERIES.f32
A stored vector is code * component_scale * vector_scale in the rotated space; queries are
rotated the same way, so inner products are unchanged.
"""
import json, os, struct, sys, time
import numpy as np
import faiss

seg, out, qpath = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
with open(seg, "rb") as f:
    head = f.read(4096)
sections = {}
for i in range(struct.unpack_from("<I", head, 28)[0]):
    kind, _, _, off, length, count, _ = struct.unpack_from("<HHIQQQI", head, 224 + i * 40)
    sections[kind] = (off, length, count)

off, length, _ = sections[0x0003]
with open(seg, "rb") as f:
    f.seek(off)
    params = f.read(length)
out_dim, head_n, tail_n = struct.unpack_from("<III", params, 8)
assert (out_dim, head_n, tail_n) == (256, 256, 0), (out_dim, head_n, tail_n)
floats = np.frombuffer(params[20:], dtype="<f4")
comp = floats[:head_n].copy()
rot = floats[head_n:].reshape(out_dim, 256).copy()

off, _, n = sections[0x0012]
LIMIT = int(os.environ.get("BUILD_LIMIT", "0"))  # smoke test: first slots only, few lists
codes = np.memmap(seg, dtype=np.int8, mode="r", offset=off, shape=(n, 256))
off, _, _ = sections[0x0013]
vscale = np.memmap(seg, dtype="<f4", mode="r", offset=off, shape=(n,))
if LIMIT:
    n = LIMIT

def rows(ids):
    return np.ascontiguousarray(codes[ids].astype(np.float32) * comp * vscale[ids][:, None])

q = np.fromfile(qpath, dtype=np.float32).reshape(-1, 256)
(q @ rot.T).astype(np.float32).tofile(f"{out}/queries_rot.f32")

faiss.omp_set_num_threads(os.cpu_count())
rng = np.random.default_rng(1)
quant = faiss.IndexFlatIP(256)
index = faiss.IndexIVFScalarQuantizer(quant, 256, 4096, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
if LIMIT:
    index = faiss.IndexIVFScalarQuantizer(faiss.IndexFlatIP(256), 256, 64, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
t = time.time()
index.train(rows(np.sort(rng.choice(n, min(n, 400_000), replace=False))))
train_s = time.time() - t
t = time.time()
for a in range(0, n, 500_000):
    ids = np.arange(a, min(n, a + 500_000), dtype=np.int64)
    index.add_with_ids(rows(ids), ids)
add_s = time.time() - t
faiss.write_index(index, f"{out}/ivf.faiss")

# Book filters: each book is one run per list it sits in (ids ascend inside every list).
CASES = json.load(open(os.path.join(os.path.dirname(__file__), "cases.json")))
il = index.invlists
where_list = np.full(n, -1, np.int32)
where_off = np.full(n, -1, np.int32)
for l in range(index.nlist):
    size = il.list_size(l)
    if size:
        ids = faiss.rev_swig_ptr(il.get_ids(l), size).copy()
        where_list[ids] = l
        where_off[ids] = np.arange(size)
for i, c in enumerate(CASES):
    if c["end"] > n:
        continue
    L = where_list[c["start"]:c["end"]]
    O = where_off[c["start"]:c["end"]]
    order = np.lexsort((O, L))
    L, O = L[order], O[order]
    brk = np.ones(len(L), bool)
    brk[1:] = (L[1:] != L[:-1]) | (O[1:] != O[:-1] + 1)
    starts = np.nonzero(brk)[0]
    ends = np.append(starts[1:], len(L))
    np.array([[L[s], O[s], e - s] for s, e in zip(starts, ends)], dtype=np.int32).tofile(f"{out}/runs_{i}.bin")
json.dump({"vectors": int(n), "train_s": train_s, "add_s": add_s,
           "index_bytes": os.path.getsize(f"{out}/ivf.faiss")}, open(f"{out}/build.json", "w"))
print(json.load(open(f"{out}/build.json")))
