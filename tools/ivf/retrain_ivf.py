#!/usr/bin/env python3
"""Retrain the coarse quantizer of a set's non-residual SQ8 IVF indexes, on the server.

A non-residual index codes each vector itself, so its lists only pick which codes a search
reads. Deltas are encoded on the base's centroids, which stay put while the library grows
and drifts: recall holds, but lists grow unbalanced and a search reads more codes. A retrain
release moves every code to the list of new centroids without changing a single code byte:

  check     decide, from the indexes' list sizes (and optionally sample queries), whether
            the set needs it
  release   train new centroids with FAISS's IVF k-means on the set's live vectors, keep the
            SQ ranges, assign every slot of every segment, and write the release

The release is small (centroids, and a u16 list per slot); a device moves its codes with it
(`install_ivf_retrain`). Its `<id>.quantizer.ivf.faiss` stays on the server as the
`--base-index` of every delta built after it. See tools/ivf/README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ivf = sys.modules.get("build_ivf")
if ivf is None:
    _spec = importlib.util.spec_from_file_location("build_ivf", Path(__file__).with_name("build_ivf.py"))
    ivf = importlib.util.module_from_spec(_spec)
    sys.modules["build_ivf"] = ivf
    _spec.loader.exec_module(ivf)

BuildError = ivf.BuildError
log = ivf.log

FORMAT = "otzaria-ivf-retrain"
FORMAT_VERSION = 1
TOMBSTONES = 0x0023
ASSIGN_CHUNK = 1 << 16  # IndexIVF::add_with_ids assigns in blocks of this many vectors

# The rule's defaults, from stress runs on the real library (11.5M x 256, nlist 4096): a
# fresh training gives max/mean 2.8-3.9, imbalance 1.13-1.17 and p95 probed codes 1.19x
# the balanced nprobe*N/nlist; heavy growth or topic drift on fixed centroids 11-12x,
# 1.25-1.31 and 1.42-1.50.
MAX_OVER_MEAN = 6.0
MAX_IMBALANCE = 1.22
MAX_P95_PROBED = 1.35


def read_index(faiss, path: Path):
    index = faiss.read_index(str(path), faiss.IO_FLAG_MMAP_IFC)
    if type(index) is not faiss.IndexIVFScalarQuantizer or index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise BuildError(f"{path}: not an inner-product IndexIVFScalarQuantizer")
    return index


def sizes_of(index) -> np.ndarray:
    return np.array([index.invlists.list_size(i) for i in range(index.nlist)], np.int64)


def centroids_of(faiss, index) -> np.ndarray:
    return faiss.downcast_index(index.quantizer).reconstruct_n(0, index.nlist)


def sq_bytes(faiss, index) -> bytes:
    return faiss.vector_to_array(index.sq.trained).astype("<f4").tobytes()


def list_stats(sizes: np.ndarray) -> dict:
    n = int(sizes.sum())
    nlist = len(sizes)
    mean = n / nlist if nlist else 0.0
    return {
        "ntotal": n,
        "nlist": nlist,
        "mean": round(mean, 3),
        "max": int(sizes.max()) if nlist else 0,
        "max_over_mean": round(float(sizes.max() / mean), 3) if n else 0.0,
        "imbalance": round(float(nlist * np.square(sizes, dtype=np.float64).sum() / float(n) ** 2), 4) if n else 0.0,
        "lists_over_2x": int((sizes > 2 * mean).sum()),
        "empty": int((sizes == 0).sum()),
    }


def check(args) -> dict:
    """The rule: the set's lists, summed over its indexes (a search probes the same list in
    each), and why it should be retrained, if it should."""
    faiss = ivf.require_faiss()
    indexes = [read_index(faiss, path) for path in args.indexes]
    first = indexes[0]
    centroids = centroids_of(faiss, first)
    for path, index in zip(args.indexes[1:], indexes[1:]):
        if index.nlist != first.nlist or index.d != first.d or not np.array_equal(centroids_of(faiss, index), centroids):
            raise BuildError(f"{path} is not on {args.indexes[0]}'s centroids")
    sizes = sum(sizes_of(index) for index in indexes)
    stats = list_stats(sizes)
    reasons = []
    if stats["max_over_mean"] > args.max_over_mean:
        reasons.append(f"the largest list holds {stats['max_over_mean']}x the mean, more than {args.max_over_mean}")
    if stats["imbalance"] > args.max_imbalance:
        reasons.append(f"imbalance factor {stats['imbalance']}, more than {args.max_imbalance}")
    if args.queries is not None:
        q = np.fromfile(args.queries, "<f4")
        if q.size == 0 or q.size % first.d:
            raise BuildError(f"{args.queries}: not rows of {first.d} f32")
        q = q.reshape(-1, first.d)
        rot = ivf.rot_path(args.indexes[0])
        if rot.exists():
            matrix, _, _ = ivf.read_rot(rot, first.d)
            q = q @ matrix.T
        nprobe = min(args.nprobe, first.nlist)
        _, lists = faiss.downcast_index(first.quantizer).search(np.ascontiguousarray(q, np.float32), nprobe)
        probed = sizes[lists].sum(axis=1)
        ideal = nprobe * stats["ntotal"] / first.nlist
        p95 = float(np.percentile(probed, 95))
        stats["probed"] = {"queries": int(len(q)), "nprobe": nprobe, "median": float(np.median(probed)),
                           "p95": p95, "p95_over_balanced": round(p95 / ideal, 4)}
        if p95 / ideal > args.max_p95_probed:
            reasons.append(f"p95 probed codes {p95:.0f}, {p95 / ideal:.3f}x the balanced {ideal:.0f}, "
                           f"more than {args.max_p95_probed}x")
    return {
        "retrain": bool(reasons),
        "reasons": reasons,
        "rule": {"max_over_mean": args.max_over_mean, "max_imbalance": args.max_imbalance,
                 "max_p95_probed": args.max_p95_probed if args.queries is not None else None},
        "indexes": [str(path) for path in args.indexes],
        "lists": stats,
    }


def key_rows(segment, kind: int, name: str) -> np.ndarray:
    entry = segment.sections.get(kind)
    if entry is None or entry.count == 0:
        return np.empty((0, ivf.key_len(segment.format_version)), np.uint8)
    return segment.fixed(kind, name, ivf.key_len(segment.format_version), entry.count)


def live_masks(segments) -> list[np.ndarray]:
    """Which slots the set serves: a key's newest slot, unless a later segment tombstoned it
    or shipped it again; inside one segment, a key's first slot."""
    masks = [None] * len(segments)
    later: set[bytes] = set()
    for i in range(len(segments) - 1, -1, -1):
        keys = np.asarray(segments[i].slot_keys())
        n = len(keys)
        dead = np.zeros(n, bool)
        if later:
            head = np.ascontiguousarray(keys[:, :8]).view("<u8").ravel()
            heads = np.array([int.from_bytes(k[:8], "little") for k in later], np.uint64)
            for slot in np.nonzero(np.isin(head, heads))[0]:
                dead[slot] = keys[slot].tobytes() in later
        if n > 1:
            order = np.lexsort(keys.T[::-1])
            same = np.all(keys[order[1:]] == keys[order[:-1]], axis=1)
            dead[order[1:][same]] = True
        masks[i] = ~dead
        if i:
            later |= {row.tobytes() for row in keys}
            later |= {row.tobytes() for row in key_rows(segments[i], TOMBSTONES, "TOMBSTONES")}
    return masks


def check_chain(segments) -> None:
    first = segments[0]
    if first.kind not in ("base", "compacted"):
        raise BuildError(f"{first.path}: a {first.kind} segment cannot start a set")
    for previous, segment in zip(segments, segments[1:]):
        if segment.kind != "delta":
            raise BuildError(f"{segment.path}: a {segment.kind} segment after the first")
        if segment.from_library_version != previous.to_library_version:
            raise BuildError(f"{segment.path} applies to version {segment.from_library_version}, "
                             f"and {previous.path} brings the set to {previous.to_library_version}")
        if (segment.identity_digest, segment.dim, segment.codec_params_sha256) != (
                first.identity_digest, first.dim, first.codec_params_sha256):
            raise BuildError(f"{segment.path} is of another identity, width or codec epoch")


def published_header(path: Path) -> tuple[str, int]:
    """The id and slot count of a segment as published, vectorless or not."""
    with path.open("rb") as source:
        header = source.read(ivf.HEADER_LEN)
    if len(header) < ivf.HEADER_LEN or header[:8] != ivf.MAGIC:
        raise BuildError(f"{path}: not an OXV segment")
    if struct.unpack_from("<I", header, ivf.HEADER_CRC_OFFSET)[0] != zlib.crc32(header[:ivf.HEADER_CRC_OFFSET]):
        raise BuildError(f"{path}: its header CRC does not match")
    return header[32:48].hex(), struct.unpack_from("<Q", header, 112)[0]


def compressed_size(path: Path) -> tuple[str, int]:
    """What the file downloads as, compressed as releases are (zstd -19), or by xz without it."""
    if shutil.which("zstd"):
        out = subprocess.run(["zstd", "-19", "-q", "-c", str(path)], check=True, capture_output=True).stdout
        return "zstd", len(out)
    import lzma
    return "xz", len(lzma.compress(path.read_bytes(), preset=9))


def release(args) -> dict:
    faiss = ivf.require_faiss()
    faiss.omp_set_num_threads(args.threads)
    started = time.time()
    segments = [ivf.Segment(path) for path in args.segments]
    check_chain(segments)
    current = read_index(faiss, args.index)
    d, nlist = current.d, current.nlist
    if current.by_residual:
        raise BuildError(f"{args.index} codes residuals: a retrain moves codes between the lists of a "
                         "non-residual index only")
    if current.sq.qtype != faiss.ScalarQuantizer.QT_8bit:
        raise BuildError(f"{args.index}: not SQ8")
    if segments[0].dim != d:
        raise BuildError(f"{args.index}: width {d}, the segments' {segments[0].dim}")
    if args.nlist is not None and args.nlist != nlist:
        raise BuildError(f"--nlist {args.nlist}: a retrain keeps the index's {nlist}")
    matrix = None
    if ivf.rot_path(args.index).exists():
        matrix, rot_nlist, crc = ivf.read_rot(ivf.rot_path(args.index), d)
        if rot_nlist != nlist or crc != ivf.centroid_crc(faiss, current):
            raise BuildError(f"{ivf.rot_path(args.index)} belongs to another index")

    log(f"{len(segments)} segment(s), {sum(s.slot_count for s in segments)} slots, nlist {nlist}")
    for segment in segments:
        segment.verify_crcs(args.threads)
    sources = [ivf.DecodedSource(s) if args.decode else
               ivf.WarehouseSource(args.warehouse, s, s.slot_keys(), args.threads) for s in segments]
    live = [np.nonzero(mask)[0] for mask in live_masks(segments)]
    n_live = sum(len(slots) for slots in live)
    if n_live < nlist:
        raise BuildError(f"{n_live} live vectors, fewer than the {nlist} lists")

    def rows(i, which):
        x = sources[i].rows(which)
        return np.ascontiguousarray(x @ matrix.T) if matrix is not None else x

    # FAISS's own training of an IVF's coarse quantizer (`train_q1`), on a seeded sample of
    # the live vectors, drawn as a base build draws its sample.
    trainer = ivf.new_index(faiss, d, nlist, by_residual=False)
    trainer.cp.seed = args.seed
    sample_size = min(n_live, trainer.cp.max_points_per_centroid * nlist)
    rng = np.random.default_rng(args.seed)
    picked = np.arange(n_live) if sample_size == n_live else np.sort(rng.choice(n_live, sample_size, replace=False))
    offsets = np.cumsum([0] + [len(slots) for slots in live])
    t = time.time()
    parts = []
    for i in range(len(segments)):
        mine = picked[(picked >= offsets[i]) & (picked < offsets[i + 1])] - offsets[i]
        if len(mine):
            parts.append(rows(i, live[i][mine]))
    xt = np.ascontiguousarray(np.concatenate(parts), np.float32)
    trainer.train_q1(len(xt), faiss.swig_ptr(xt), False, faiss.METRIC_INNER_PRODUCT)
    del xt, parts
    quantizer = faiss.downcast_index(trainer.quantizer)
    centroids = quantizer.reconstruct_n(0, nlist)
    train_s = time.time() - t
    log(f"trained {nlist} centroids on {sample_size} of {n_live} live vectors in {train_s:.1f}s")

    # Every slot, live or dead: a device's index holds them all. In the blocks
    # `add_with_ids` assigns, so the lists are the ones a build on these centroids makes.
    t = time.time()
    assignment = []
    for i, segment in enumerate(segments):
        lists = np.empty(segment.slot_count, np.int64)
        for start in range(0, segment.slot_count, ASSIGN_CHUNK):
            end = min(start + ASSIGN_CHUNK, segment.slot_count)
            lists[start:end] = quantizer.assign(rows(i, slice(start, end)), 1).ravel()
        assignment.append(lists)
    assign_s = time.time() - t
    every = np.concatenate(assignment)
    if every.min() < 0 or every.max() >= nlist:
        raise BuildError("a slot was assigned to no list")

    # The lists before, when every segment's index lies beside it.
    beside = [path.with_name(path.name.removesuffix(".oxv") + ".ivf.faiss") for path in args.segments]
    old_sizes = None
    if all(path.exists() for path in beside):
        old_sizes = sum(sizes_of(read_index(faiss, path)) for path in beside)
    new_sizes = np.bincount(every, minlength=nlist)

    centroid_bytes = centroids.astype("<f4").tobytes()
    assign_bytes = every.astype("<u2").tobytes()
    published = args.published or args.segments
    if len(published) != len(segments):
        raise BuildError(f"{len(published)} --published segment(s) for {len(segments)} --segments")
    entries = []
    for segment, path in zip(segments, published):
        segment_id, slots = published_header(path)
        if slots != segment.slot_count:
            raise BuildError(f"{path} holds {slots} slots, and {segment.path} {segment.slot_count}")
        entries.append({"id": segment_id, "sha256": ivf.sha256_file(path), "size": path.stat().st_size,
                        "slots": segment.slot_count})
    digest = hashlib.sha256()
    for part in (centroid_bytes, assign_bytes, json.dumps(entries, sort_keys=True).encode()):
        digest.update(hashlib.sha256(part).digest())
    rid = digest.hexdigest()[:32]

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    names = {k: f"{rid}.{k}" for k in ("centroids.f32", "assign.u16", "retrain.json")}
    for name, data in ((names["centroids.f32"], centroid_bytes), (names["assign.u16"], assign_bytes)):
        partial = out / (name + ".partial")
        partial.write_bytes(data)
        os.replace(partial, out / name)

    # The server's next `--base-index`: the old index's SQ ranges and encoding, the new
    # centroids, no vectors; and its rotation, whose CRC names the new centroids.
    reference, _, _ = ivf.from_base(faiss, args.index, d, nlist)
    reference.quantizer.reset()
    reference.quantizer.add(centroids)
    reference.nprobe = min(ivf.NPROBE, nlist)
    quantizer_path = out / f"{rid}.quantizer.ivf.faiss"
    faiss.write_index(reference, str(quantizer_path))
    if matrix is not None:
        ivf.write_rot(ivf.rot_path(quantizer_path), matrix, nlist, zlib.crc32(centroid_bytes))
    base = segments[0]
    ivf.write_json_atomic(quantizer_path.with_suffix(".json"), {
        "tool": "otzaria-ivf-retrain", "retrain_id": rid, "by_residual": False, "codes": "sq8",
        "d": d, "nlist": nlist, "ntotal": 0,
        "segment": {"segment_id": base.segment_id, "kind": base.kind, "identity_digest": base.identity_digest,
                    "to_library_version": segments[-1].to_library_version},
    })

    shipped = {}
    for key in ("centroids.f32", "assign.u16"):
        method, size = compressed_size(out / names[key])
        shipped[key] = {"compression": method, "size": size}
    manifest = {
        "format": FORMAT,
        "formatVersion": FORMAT_VERSION,
        "retrainId": rid,
        "identityDigest": base.identity_digest,
        "libraryVersion": segments[-1].to_library_version,
        "d": d,
        "nlist": nlist,
        "codes": "sq8",
        "byResidual": False,
        "rotated": matrix is not None,
        "sqSha256": hashlib.sha256(sq_bytes(faiss, current)).hexdigest(),
        "previousCentroidsSha256": hashlib.sha256(centroids_of(faiss, current).astype("<f4").tobytes()).hexdigest(),
        "centroids": {"file": names["centroids.f32"], "sha256": hashlib.sha256(centroid_bytes).hexdigest(),
                      "size": len(centroid_bytes)},
        "assignment": {"file": names["assign.u16"], "sha256": hashlib.sha256(assign_bytes).hexdigest(),
                       "size": len(assign_bytes)},
        "segments": entries,
        "training": {"faiss_version": faiss.__version__, "seed": args.seed, "train_points": int(sample_size),
                     "live_slots": int(n_live), "vector_source": sources[0].name},
        "lists": {"before": None if old_sizes is None else list_stats(old_sizes), "after": list_stats(new_sizes)},
        "shipped": shipped,
        "timings": {"train_s": round(train_s, 3), "assign_s": round(assign_s, 3),
                    "total_s": round(time.time() - started, 3)},
        "createdAt": args.created_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    ivf.write_json_atomic(out / names["retrain.json"], manifest)
    log(f"wrote retrain {rid}: {len(every)} slots, lists max/mean {manifest['lists']['after']['max_over_mean']}, "
        f"shipped {sum(v['size'] for v in shipped.values())} bytes")
    return manifest


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    rule = commands.add_parser("check", help="decide whether the set's indexes need a retrain")
    rule.add_argument("indexes", type=Path, nargs="+", help="the set's .ivf.faiss files, base first")
    rule.add_argument("--queries", type=Path, help="sample queries, rows of d little-endian f32")
    rule.add_argument("--nprobe", type=int, default=ivf.NPROBE)
    rule.add_argument("--max-over-mean", type=float, default=MAX_OVER_MEAN)
    rule.add_argument("--max-imbalance", type=float, default=MAX_IMBALANCE)
    rule.add_argument("--max-p95-probed", type=float, default=MAX_P95_PROBED)
    rel = commands.add_parser("release", help="train new centroids and write a retrain release")
    rel.add_argument("--segments", type=Path, nargs="+", required=True,
                     help="every segment published since the base, base first")
    rel.add_argument("--published", type=Path, nargs="+",
                     help="what devices installed in each segment's place, in the same order: the "
                          "vectorless segment published for a stripped one (default: --segments)")
    rel.add_argument("--index", type=Path, required=True,
                     help="the index whose SQ ranges devices hold: the base's, or the last retrain's quantizer")
    source = rel.add_mutually_exclusive_group(required=True)
    source.add_argument("--warehouse", type=Path, help="the warehouse directory (production)")
    source.add_argument("--decode", action="store_true", help="decode the segments' codes (testing only)")
    rel.add_argument("--nlist", type=int, help="must be the index's")
    rel.add_argument("--out-dir", type=Path, required=True)
    rel.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    rel.add_argument("--seed", type=int, default=ivf.DEFAULT_SEED)
    rel.add_argument("--created-at", help="manifest timestamp (default: now, UTC)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse(argv)
    try:
        result = check(args) if args.command == "check" else release(args)
    except BuildError as error:
        log(f"error: {error}")
        return 1
    if args.command == "check":
        print(json.dumps(result, indent=1))
    else:
        print(json.dumps({k: result[k] for k in ("retrainId", "nlist", "lists", "shipped")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
