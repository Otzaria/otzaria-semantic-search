"""One cold query in a fresh process, the page cache dropped by the caller.

usage: cold.py DIR QI NPROBE ivf|filter [CASE]
ivf: mmap the index, prefetch the centroids and the probed lists (MADV_WILLNEED), search.
filter: exact scan of one book's runs (list, offset, count), each run prefetched first.
Prints one JSON line; open time is reported apart, since the app opens the index once.
"""
import ctypes, ctypes.util, json, mmap, sys, time
import numpy as np
import faiss

d, qi, nprobe, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
PAGE, WILLNEED = mmap.PAGESIZE, 3

def advise(view):
    a = view.ctypes.data
    start = a - a % PAGE
    libc.madvise(start, a + view.nbytes - start, WILLNEED)

t = time.perf_counter()
index = faiss.read_index(f"{d}/ivf.faiss", faiss.IO_FLAG_MMAP_IFC)
open_ms = (time.perf_counter() - t) * 1000
ivf = faiss.downcast_index(faiss.extract_index_ivf(index))
il, cs = ivf.invlists, ivf.code_size
q = np.fromfile(f"{d}/queries_rot.f32", dtype=np.float32).reshape(-1, 256)[qi:qi + 1]

t = time.perf_counter()
if mode == "ivf":
    quant = faiss.downcast_index(ivf.quantizer)
    advise(faiss.rev_swig_ptr(quant.get_xb(), quant.ntotal * 256))
    _, lists = quant.search(q, nprobe)
    for l in lists[0]:
        size = il.list_size(int(l))
        if size:
            advise(faiss.rev_swig_ptr(il.get_codes(int(l)), size * cs))
            advise(faiss.rev_swig_ptr(il.get_ids(int(l)), size * 8))
    ivf.nprobe = nprobe
    index.search(q, 80)
    extra = {"nprobe": nprobe}
else:
    runs = np.fromfile(f"{d}/runs_{sys.argv[5]}.bin", dtype=np.int32).reshape(-1, 3)
    views = [faiss.rev_swig_ptr(il.get_codes(int(l)), int(o + c) * cs)[int(o) * cs:] for l, o, c in runs]
    for v in views:
        advise(v)
    best = []
    for v in views:
        x = ivf.sq.decode(v.reshape(-1, cs))
        best.append(np.partition(x @ q[0], -min(80, len(x)))[-min(80, len(x)):])
    np.sort(np.concatenate(best))[-80:]
    extra = {"case": int(sys.argv[5]), "runs": len(runs), "vectors": int(runs[:, 2].sum())}
ms = (time.perf_counter() - t) * 1000
print(json.dumps({"mode": mode, "q": qi, "open_ms": round(open_ms, 2), "ms": round(ms, 2), **extra}))
