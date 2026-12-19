#!/usr/bin/env python3
"""Build the IVF sidecar of one OXV vector segment: `<id>.oxv` -> `<id>.ivf.faiss` + `<id>.ivf.json`
(+ `<id>.ivf.rot` with --rotate).

The index is `IndexIVFScalarQuantizer(IndexFlatIP(d), d, nlist, QT_8bit, METRIC_INNER_PRODUCT)`
with residual encoding, one entry per slot, id = slot, added in ascending slot order so ids
ascend inside every inverted list (clients rely on that). Clients map it with
`IO_FLAG_MMAP_IFC`.

--codes picks a smaller code for a segment that keeps its VECTORS: sq4 (QT_4bit, half the
codes) or pq64 (`IndexIVFPQ`, 64 bytes a vector). Such an index only picks candidates; the
client rescores them from the segment's vectors, and never strips a segment to one.

With --rotate the index holds R·x for a seeded random orthogonal R, which spreads every
vector's energy evenly over the dimensions the scalar quantizer codes one by one. Inner
products are unchanged; clients rotate the query with the R stored in `<id>.ivf.rot`, whose
header names the CRC-32 of the index's centroids so a stale file is refused.

Vectors come from exactly one source:
  --warehouse DIR   production: the build machine's original f32 vectors, by slot key
  --decode          testing only: the segment's own codes, decoded (rounds twice)

See tools/ivf/README.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import resource
import struct
import sys
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FAISS_VERSION = "1.16.1"
TOOL = "otzaria-ivf-build"
TOOL_VERSION = 4

# OXV layout, from src/semantic/oxv/format.rs.
MAGIC = b"OXVSEG\r\n"
HEADER_LEN = 4096
HEADER_CRC_OFFSET = 4088
DIRECTORY_OFFSET = 224
DIRECTORY_ENTRY = struct.Struct("<HHIQQQI")
DIRECTORY_ENTRY_LEN = 40
MAX_SECTIONS = 32
BLOCK_SIZE = 1 << 20
READABLE_FORMATS = (2, 3)
SECTION_BLOCKSUMMED = 1 << 1
FLAG_BASE, FLAG_DELTA, FLAG_COMPACTED = 1, 2, 4
FLAG_VECTORLESS = 64  # its vectors are an index's codes: index the full segment instead

CODEC_PARAMS = 0x0003
SLOT_KEYS = 0x0010
VECTORS = 0x0012
VECTOR_SCALES = 0x0013
SLOT_WINDOWS = 0x0014
BLOCK_CRCS = 0x007F

CODEC_F32 = 0x0001
CODEC_I8_SYM_DIM = 0x0101
CODEC_I8_SYM_VEC = 0x0102
CODEC_ROT_I8I4 = 0x0103
CODEC_NAMES = {
    CODEC_F32: "f32",
    CODEC_I8_SYM_DIM: "i8-sym-dim",
    CODEC_I8_SYM_VEC: "i8-sym-vec",
    CODEC_ROT_I8I4: "rot192-i8i4",
}
PARAMS_VERSION = 1

# Warehouse layout, from src/distribution/warehouse.rs.
WAREHOUSE_FORMAT = "otzaria-vector-warehouse"
WAREHOUSE_VERSION = 1
INDEX_MAGIC = b"OXVWIDX1"
INDEX_HEADER = 16
INDEX_ENTRY = 40
NORM_TOLERANCE = 1e-3

NPROBE = 64  # the shipped search width; FAISS stores it in the file
DEFAULT_SEED = 1234  # ClusteringParameters' default seed
CHUNK = 1 << 18
ROT_MAGIC = b"OXVROT01"
ROT_HEADER = struct.Struct("<8sIIQ")  # magic, d, nlist, CRC-32 of the centroids' f32 bytes
RANGES = ("minmax", "optim", "quantiles", "meanstd")
# What --codes names: the FAISS index and its code. sq8 scores slots alone; the others only
# pick candidates for a client to rescore from the segment's VECTORS.
CODES = ("sq8", "sq4", "pq64")
PQ_M, PQ_NBITS = 64, 8


class BuildError(Exception):
    pass


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def key_len(format_version: int) -> int:
    return 8 if format_version >= 3 else 16


def default_nlist(slots: int) -> int:
    """4096 from 1M slots; below, the power of two nearest slots / 256, at least 1."""
    if slots >= 1_000_000:
        return 4096
    return 1 << max(0, round(math.log2(max(slots, 1) / 256)))


def peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


# ── the segment ──


@dataclass(frozen=True)
class Section:
    kind: int
    flags: int
    elem_size: int
    offset: int
    length: int
    count: int
    crc: int


class Segment:
    def __init__(self, path: Path):
        self.path = path
        size = path.stat().st_size
        with path.open("rb") as source:
            header = source.read(HEADER_LEN)
        if len(header) < HEADER_LEN:
            raise BuildError(f"{path}: {len(header)} bytes, fewer than a header's {HEADER_LEN}")
        if header[:8] != MAGIC:
            raise BuildError(f"{path}: not an OXV segment")
        (self.format_version, header_len, self.flags, self.dim, self.codec_id, block_size,
         sections) = struct.unpack_from("<IIIHHII", header, 8)
        if self.format_version not in READABLE_FORMATS:
            raise BuildError(f"{path}: format {self.format_version}, not one of {READABLE_FORMATS}")
        if header_len != HEADER_LEN:
            raise BuildError(f"{path}: its header is {header_len} bytes, not {HEADER_LEN}")
        stored = struct.unpack_from("<I", header, HEADER_CRC_OFFSET)[0]
        actual = zlib.crc32(header[:HEADER_CRC_OFFSET])
        if stored != actual:
            raise BuildError(f"{path}: header CRC is {actual:08x}, the header declares {stored:08x}")
        if block_size != BLOCK_SIZE:
            raise BuildError(f"{path}: block size {block_size}, not {BLOCK_SIZE}")
        if self.flags & FLAG_VECTORLESS:
            raise BuildError(f"{path}: a vectorless segment; build the index from the full segment "
                             "it was stripped from")
        if sections > MAX_SECTIONS:
            raise BuildError(f"{path}: {sections} sections, more than {MAX_SECTIONS}")
        self.segment_id = header[32:48].hex()
        self.identity_digest = header[48:80].hex()
        self.codec_params_sha256 = header[80:112].hex()
        (self.slot_count,) = struct.unpack_from("<Q", header, 112)
        self.from_library_version, self.to_library_version = struct.unpack_from("<II", header, 148)
        self.release_tag = header[160:224].rstrip(b"\0").decode("utf-8", "replace")
        self.directory: list[Section] = []
        self.sections: dict[int, Section] = {}
        for index in range(sections):
            entry = Section(*DIRECTORY_ENTRY.unpack_from(header, DIRECTORY_OFFSET + index * DIRECTORY_ENTRY_LEN))
            if entry.kind in self.sections:
                raise BuildError(f"{path}: two sections of kind {entry.kind:#06x}")
            if entry.offset + entry.length > size:
                raise BuildError(f"{path}: section {entry.kind:#06x} runs past the end of the file")
            self.directory.append(entry)
            self.sections[entry.kind] = entry
        self.map = np.memmap(path, dtype=np.uint8, mode="r")

    @property
    def kind(self) -> str:
        return {FLAG_BASE: "base", FLAG_DELTA: "delta", FLAG_COMPACTED: "compacted"}.get(
            self.flags & 7, "unknown")

    @property
    def codec_name(self) -> str:
        return CODEC_NAMES.get(self.codec_id, f"{self.codec_id:#06x}")

    def section(self, kind: int, name: str) -> Section:
        if kind not in self.sections:
            raise BuildError(f"{self.path}: no {name} section")
        return self.sections[kind]

    def raw(self, kind: int, name: str) -> np.ndarray:
        entry = self.section(kind, name)
        return self.map[entry.offset:entry.offset + entry.length]

    def fixed(self, kind: int, name: str, elem_size: int, count: int) -> np.ndarray:
        """The section as `count` rows of `elem_size` bytes, after checking it is that."""
        entry = self.section(kind, name)
        if entry.elem_size != elem_size or entry.count != count or entry.length != elem_size * count:
            raise BuildError(
                f"{self.path}: {name} holds {entry.count} x {entry.elem_size} bytes in {entry.length}, "
                f"expected {count} x {elem_size}")
        return self.raw(kind, name).reshape(count, elem_size)

    def slot_keys(self) -> np.ndarray:
        return self.fixed(SLOT_KEYS, "SLOT_KEYS", key_len(self.format_version), self.slot_count)

    def verify_crcs(self, threads: int) -> int:
        """Check every non-block-summed section's CRC and every block CRC, as the crate does."""
        for entry in self.directory:
            if not entry.flags & SECTION_BLOCKSUMMED and entry.length:
                actual = zlib.crc32(self.map[entry.offset:entry.offset + entry.length])
                if actual != entry.crc:
                    raise BuildError(f"{self.path}: section {entry.kind:#06x} has CRC {actual:08x}, "
                                     f"declared {entry.crc:08x}")
        blocks = []
        for entry in self.directory:
            if entry.flags & SECTION_BLOCKSUMMED:
                for start in range(entry.offset, entry.offset + entry.length, BLOCK_SIZE):
                    blocks.append((entry.kind, start, min(start + BLOCK_SIZE, entry.offset + entry.length)))
        crcs = self.raw(BLOCK_CRCS, "BLOCK_CRCS").view("<u4")
        if len(crcs) != len(blocks):
            raise BuildError(f"{self.path}: {len(crcs)} block CRCs for {len(blocks)} blocks")
        with concurrent.futures.ThreadPoolExecutor(threads) as pool:
            actual = list(pool.map(lambda block: zlib.crc32(self.map[block[1]:block[2]]), blocks))
        bad = np.nonzero(np.asarray(actual, dtype=np.uint64) != crcs.astype(np.uint64))[0]
        if len(bad):
            kind, start, _ = blocks[bad[0]]
            raise BuildError(f"{self.path}: {len(bad)} block CRC mismatch(es), first in section "
                             f"{kind:#06x} at byte {start}")
        return len(blocks)


# ── vector sources ──


class DecodedSource:
    """The segment's own codes decoded to unit vectors in the model's space. Testing only."""

    name = "decoded-oxv"

    def __init__(self, segment: Segment):
        self.segment = segment
        self.dim = dim = segment.dim
        n = segment.slot_count
        params = bytes(segment.raw(CODEC_PARAMS, "CODEC_PARAMS"))
        if len(params) < 8:
            raise BuildError("CODEC_PARAMS is shorter than its version and width")
        version, params_dim = struct.unpack_from("<II", params, 0)
        if version != PARAMS_VERSION or params_dim != dim:
            raise BuildError(f"CODEC_PARAMS version {version} width {params_dim}, expected "
                             f"{PARAMS_VERSION} and {dim}")
        if hashlib.sha256(params).hexdigest() != segment.codec_params_sha256:
            raise BuildError("CODEC_PARAMS does not hash to the header's codec_params_sha256")
        codec = segment.codec_id
        self.scales = None
        if codec == CODEC_F32:
            self.codes = segment.fixed(VECTORS, "VECTORS", 4 * dim, n)
        elif codec == CODEC_I8_SYM_DIM:
            if len(params) != 12 + 4 * dim:
                raise BuildError("i8-sym-dim CODEC_PARAMS has the wrong length")
            self.dim_scales = np.frombuffer(params, "<f4", dim, 12) / np.float32(127)
            self.codes = segment.fixed(VECTORS, "VECTORS", dim, n)
        elif codec == CODEC_I8_SYM_VEC:
            self.codes = segment.fixed(VECTORS, "VECTORS", dim, n)
            self.scales = segment.fixed(VECTOR_SCALES, "VECTOR_SCALES", 4, n).view("<f4").ravel()
        elif codec == CODEC_ROT_I8I4:
            if len(params) < 20:
                raise BuildError("rot192-i8i4 CODEC_PARAMS is shorter than its sizes")
            out, head, tail = struct.unpack_from("<III", params, 8)
            if out != head + tail or head == 0 or tail % 2 or out > dim:
                raise BuildError(f"rot192-i8i4 of {head} + {tail} components in {out} of width {dim}")
            if len(params) != 20 + 4 * (head + 2 * tail + out * dim):
                raise BuildError("rot192-i8i4 CODEC_PARAMS has the wrong length")
            floats = np.frombuffer(params, "<f4", offset=20)
            self.head, self.tail = head, tail
            self.comp_scale = floats[:head]
            self.lo = floats[head:head + tail]
            self.step = (floats[head + tail:head + 2 * tail] - self.lo) / np.float32(15)
            self.rotation = floats[head + 2 * tail:].reshape(out, dim)
            self.codes = segment.fixed(VECTORS, "VECTORS", head + tail // 2, n)
            self.scales = segment.fixed(VECTOR_SCALES, "VECTOR_SCALES", 4, n).view("<f4").ravel()
        else:
            raise BuildError(f"codec {codec:#06x} cannot be decoded")

    def identity(self) -> dict:
        return {"codec": self.segment.codec_name, "codec_params_sha256": self.segment.codec_params_sha256}

    def rows(self, which) -> np.ndarray:
        """Unit vectors of the slots `which` (a slice or an ascending index array)."""
        codes = np.asarray(self.codes[which])
        codec = self.segment.codec_id
        if codec == CODEC_F32:
            x = codes.view("<f4").astype(np.float32)
        elif codec == CODEC_I8_SYM_DIM:
            x = codes.view(np.int8).astype(np.float32) * self.dim_scales
        elif codec == CODEC_I8_SYM_VEC:
            x = codes.view(np.int8).astype(np.float32) * np.asarray(self.scales[which])[:, None]
        else:
            y = np.empty((len(codes), self.head + self.tail), np.float32)
            np.multiply(codes[:, :self.head].view(np.int8), self.comp_scale, out=y[:, :self.head])
            y[:, :self.head] *= np.asarray(self.scales[which])[:, None]
            if self.tail:
                packed = codes[:, self.head:]
                y[:, self.head::2][:, :self.tail // 2] = self.lo[0::2] + (packed & 0x0F) * self.step[0::2]
                y[:, self.head + 1::2][:, :self.tail // 2] = self.lo[1::2] + (packed >> 4) * self.step[1::2]
            x = y @ self.rotation
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0):
            raise BuildError("a decoded vector is zero or not finite")
        x /= norms
        return np.ascontiguousarray(x, dtype=np.float32)


class WarehouseSource:
    """The original f32 vectors: each slot's record found by its stored key prefix."""

    name = "warehouse"

    def __init__(self, directory: Path, segment: Segment, keys: np.ndarray, threads: int):
        self.directory = directory
        manifest_path = directory / "warehouse.json"
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, ValueError) as error:
            raise BuildError(f"{manifest_path}: {error}") from error
        if manifest.get("format") != WAREHOUSE_FORMAT or manifest.get("version") != WAREHOUSE_VERSION:
            raise BuildError(f"{manifest_path}: not a version {WAREHOUSE_VERSION} {WAREHOUSE_FORMAT}")
        self.identity_json = manifest.get("identity", {})
        dim = self.identity_json.get("embedding_dim")
        if dim != segment.dim:
            raise BuildError(f"the warehouse's vectors are {dim} wide, the segment's {segment.dim}")
        self.dim = dim
        self.records = records = int(manifest["records"])
        self.manifest_sha256 = sha256_file(manifest_path)

        index = np.memmap(directory / "index.bin", dtype=np.uint8, mode="r")
        if len(index) < INDEX_HEADER or bytes(index[:8]) != INDEX_MAGIC:
            raise BuildError(f"{directory / 'index.bin'}: no index header")
        count = int(index[8:16].view("<u8")[0])
        if count != records or len(index) != INDEX_HEADER + INDEX_ENTRY * records:
            raise BuildError(f"{directory / 'index.bin'}: {count} entries in {len(index)} bytes, and "
                             f"the warehouse counts {records} records (warehouse-verify --repair rebuilds it)")
        self.entries = index[INDEX_HEADER:].reshape(records, INDEX_ENTRY)
        self.keys = np.memmap(directory / "keys.bin", dtype=np.uint8, mode="r")
        if len(self.keys) < records * 32:
            raise BuildError("keys.bin is short of the warehouse's count")
        self.keys = self.keys[:records * 32].reshape(records, 32)
        vectors = np.memmap(directory / "vectors.f32", dtype="<f4", mode="r")
        if len(vectors) < records * dim:
            raise BuildError("vectors.f32 is short of the warehouse's count")
        self.vectors = vectors[:records * dim].reshape(records, dim)
        self.slot_records = self.map_slots(keys, threads)

    def identity(self) -> dict:
        return {"identity": self.identity_json, "records": self.records,
                "warehouse_json_sha256": self.manifest_sha256}

    def map_slots(self, keys: np.ndarray, threads: int) -> np.ndarray:
        """The warehouse record of every slot; refuses a missing, ambiguous or repeated key."""
        n, width = keys.shape
        entries = self.entries
        index_hi = np.ascontiguousarray(entries[:, :8]).view(">u8").ravel().astype(np.uint64)
        if np.any(index_hi[1:] < index_hi[:-1]):
            raise BuildError("index.bin is not sorted (warehouse-verify --repair rebuilds it)")
        slot_hi = np.ascontiguousarray(keys[:, :8]).view(">u8").ravel().astype(np.uint64)
        left = np.searchsorted(index_hi, slot_hi, "left")
        right = np.searchsorted(index_hi, slot_hi, "right")
        found = left.copy()
        missing = right == left
        ambiguous = right - left > 1
        if width > 8:
            index_lo_at = lambda at: np.ascontiguousarray(entries[at, 8:width])
            single = np.nonzero(right - left == 1)[0]
            mismatch = np.any(index_lo_at(left[single]) != keys[single, 8:], axis=1)
            missing[single[mismatch]] = True
            # A shared first 8 bytes is rare; resolve those slots one by one.
            for slot in np.nonzero(ambiguous)[0]:
                rows = np.arange(left[slot], right[slot])
                match = rows[np.all(index_lo_at(rows) == keys[slot, 8:], axis=1)]
                ambiguous[slot] = len(match) > 1
                missing[slot] = len(match) == 0
                if len(match) == 1:
                    found[slot] = match[0]
        for flag, what in ((missing, "has no record in the warehouse"),
                           (ambiguous, f"matches more than one warehouse record at its stored {width} bytes")):
            if flag.any():
                bad = np.nonzero(flag)[0]
                sample = ", ".join(f"slot {s} key {bytes(keys[s]).hex()}" for s in bad[:5])
                raise BuildError(f"{len(bad)} slot key(s) {what}: {sample}")
        records = np.ascontiguousarray(entries[found, 32:40]).view("<u8").ravel().astype(np.int64)
        if np.any(records >= self.records):
            raise BuildError("index.bin points past the warehouse's count")
        # Confirm each entry against keys.bin, as the crate's lookup does.
        for start in range(0, n, CHUNK * 4):
            stop = min(start + CHUNK * 4, n)
            order = np.argsort(records[start:stop], kind="stable")
            held = self.keys[records[start:stop][order]]
            wanted = np.ascontiguousarray(entries[found[start:stop][order], :32])
            if not np.array_equal(held, wanted):
                raise BuildError("keys.bin does not hold the key index.bin names (warehouse-verify)")
        if len(np.unique(records)) != n:
            raise BuildError("two slots map to one warehouse record: the segment repeats a key")
        return records

    def rows(self, which) -> np.ndarray:
        records = self.slot_records[which]
        order = np.argsort(records, kind="stable")
        x = np.empty((len(records), self.dim), np.float32)
        x[order] = self.vectors[records[order]]
        norms = np.linalg.norm(x, axis=1)
        if not np.all(np.isfinite(norms)) or np.any(np.abs(norms - 1) > NORM_TOLERANCE):
            raise BuildError("a warehouse vector is not finite or not of unit length")
        return x


# ── the index ──


def require_faiss():
    try:
        import faiss
    except ImportError as error:
        raise BuildError(f"faiss-cpu=={FAISS_VERSION} is not installed") from error
    if faiss.__version__ != FAISS_VERSION:
        raise BuildError(f"faiss {faiss.__version__} is installed; this tool is pinned to {FAISS_VERSION}")
    return faiss


def new_index(faiss, d: int, nlist: int, value_range: tuple[str, float] = ("minmax", 0.0),
              codes: str = "sq8"):
    quantizer = faiss.IndexFlatIP(d)
    if codes == "pq64":
        if d % PQ_M:
            raise BuildError(f"pq64 splits a vector into {PQ_M} parts, and the width {d} does not divide")
        return faiss.IndexIVFPQ(quantizer, d, nlist, PQ_M, PQ_NBITS, faiss.METRIC_INNER_PRODUCT)
    qtype = {"sq8": faiss.ScalarQuantizer.QT_8bit, "sq4": faiss.ScalarQuantizer.QT_4bit}[codes]
    index = faiss.IndexIVFScalarQuantizer(quantizer, d, nlist, qtype, faiss.METRIC_INNER_PRODUCT)
    index.sq.rangestat = getattr(faiss.ScalarQuantizer, "RS_" + value_range[0])
    index.sq.rangestat_arg = value_range[1]
    return index


def codes_of(faiss, index) -> str | None:
    """What --codes would have built `index`, or None for any other index."""
    if type(index) is faiss.IndexIVFPQ:
        return "pq64" if (index.pq.M, index.pq.nbits) == (PQ_M, PQ_NBITS) else None
    if type(index) is faiss.IndexIVFScalarQuantizer:
        return {faiss.ScalarQuantizer.QT_8bit: "sq8", faiss.ScalarQuantizer.QT_4bit: "sq4"}.get(index.sq.qtype)
    return None


def rotation(seed: int, d: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    return np.ascontiguousarray((q * np.sign(np.diag(r))).astype(np.float32))


def centroid_crc(faiss, index) -> int:
    flat = faiss.downcast_index(index.quantizer)
    return zlib.crc32(faiss.vector_to_array(flat.codes).tobytes())


def rot_path(index_path: Path) -> Path:
    return index_path.with_name(index_path.name.removesuffix(".faiss") + ".rot")


def write_rot(path: Path, matrix: np.ndarray, nlist: int, crc: int) -> None:
    d = matrix.shape[0]
    with open(path, "wb") as out:
        out.write(ROT_HEADER.pack(ROT_MAGIC, d, nlist, crc))
        out.write(matrix.astype("<f4").tobytes())


def read_rot(path: Path, d: int) -> tuple[np.ndarray, int, int]:
    raw = path.read_bytes()
    magic, dim, nlist, crc = ROT_HEADER.unpack_from(raw)
    if magic != ROT_MAGIC or dim != d or len(raw) != ROT_HEADER.size + 4 * d * d:
        raise BuildError(f"{path}: not a {d}-dimensional rotation")
    return np.frombuffer(raw, "<f4", offset=ROT_HEADER.size).reshape(d, d).copy(), nlist, crc


def parse_range(text: str) -> tuple[str, float]:
    name, _, arg = text.partition(":")
    if name not in RANGES:
        raise argparse.ArgumentTypeError(f"{text}: one of {', '.join(RANGES)}, optionally :ARG")
    try:
        return name, float(arg) if arg else 0.0
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text}: ARG is a number") from error


def base_segment(base_path: Path, segment) -> dict | None:
    """The segment the base index was built for, from the `.ivf.json` beside it: refused if
    another model's (its identity digest) or another codec epoch's; None, with a warning, if
    there is no metadata to check."""
    meta_path = base_path.with_suffix(".json")
    if not meta_path.exists():
        log(f"warning: no {meta_path.name} beside {base_path}: its segment's model is not checked")
        return None
    try:
        built_for = json.loads(meta_path.read_text())["segment"]
    except (ValueError, KeyError) as error:
        raise BuildError(f"{meta_path}: not an IVF build's metadata ({error})") from error
    if built_for.get("identity_digest") != segment.identity_digest:
        raise BuildError(f"{base_path} was built for a segment of identity "
                         f"{built_for.get('identity_digest')}, the delta's is {segment.identity_digest}")
    if built_for.get("kind") not in ("base", "compacted"):
        log(f"warning: {base_path} was built for a {built_for.get('kind')} segment, not a base")
    return {k: built_for.get(k) for k in ("segment_id", "kind", "to_library_version")}


def from_base(faiss, base_path: Path, d: int, nlist: int | None, codes: str | None = None):
    """An empty index on the base's centroids, rotation and code, and the code's name. SQ8
    is left to train its ranges on the delta's own vectors, under the base's range statistic;
    SQ4 and PQ64, which only pick candidates, take the base's ranges or codebooks."""
    base = faiss.read_index(str(base_path), faiss.IO_FLAG_MMAP_IFC)
    base_codes = codes_of(faiss, base)
    if base_codes is None:
        raise BuildError(f"{base_path}: a {type(base).__name__}, not an index --codes builds")
    if codes is not None and codes != base_codes:
        raise BuildError(f"{base_path} holds {base_codes} codes, --codes {codes}: a delta takes its base's")
    if base.d != d:
        raise BuildError(f"{base_path}: dimension {base.d}, the segment's is {d}")
    if nlist is not None and nlist != base.nlist:
        raise BuildError(f"{base_path}: nlist {base.nlist}, --nlist {nlist}")
    if base.metric_type != faiss.METRIC_INNER_PRODUCT or not base.by_residual or not base.is_trained:
        raise BuildError(f"{base_path}: not a trained residual inner-product index")
    index = new_index(faiss, d, base.nlist, codes=base_codes)
    index.quantizer.add(faiss.downcast_index(base.quantizer).reconstruct_n(0, base.nlist))
    if base_codes == "sq8":
        index.sq.rangestat, index.sq.rangestat_arg = base.sq.rangestat, base.sq.rangestat_arg
    else:
        if base_codes == "pq64":
            faiss.copy_array_to_vector(faiss.vector_to_array(base.pq.centroids), index.pq.centroids)
        else:
            faiss.copy_array_to_vector(faiss.vector_to_array(base.sq.trained), index.sq.trained)
        index.is_trained = True
    matrix = None
    if rot_path(base_path).exists():
        matrix, rot_nlist, crc = read_rot(rot_path(base_path), d)
        if rot_nlist != base.nlist or crc != centroid_crc(faiss, base):
            raise BuildError(f"{rot_path(base_path)} belongs to another index")
    return index, matrix, base_codes


def list_ids(faiss, index) -> list[np.ndarray]:
    invlists = index.invlists
    out = []
    for list_no in range(index.nlist):
        size = invlists.list_size(list_no)
        if size == 0:
            out.append(np.empty(0, np.int64))
            continue
        pointer = invlists.get_ids(list_no)
        out.append(faiss.rev_swig_ptr(pointer, size).copy())
        invlists.release_ids(list_no, pointer)
    return out


def check_written(faiss, path: Path, n: int, d: int, nlist: int) -> np.ndarray:
    """Read the file back as a client would and check every slot is there once, ids ascending."""
    index = faiss.read_index(str(path), faiss.IO_FLAG_MMAP_IFC)
    if index.ntotal != n or index.d != d or index.nlist != nlist or index.nprobe != min(NPROBE, nlist):
        raise BuildError(f"the written index holds {index.ntotal} x {index.d} in {index.nlist} lists, "
                         f"expected {n} x {d} in {nlist}, or its nprobe is not {NPROBE}")
    ids = list_ids(faiss, index)
    sizes = np.array([len(i) for i in ids], np.int64)
    if any(len(i) > 1 and np.any(np.diff(i) <= 0) for i in ids):
        raise BuildError("ids do not ascend inside every list")
    every = np.concatenate(ids) if ids else np.empty(0, np.int64)
    if len(every) != n or (n and (every.min() < 0 or every.max() >= n)):
        raise BuildError("the index's ids are not the slots")
    if n and np.any(np.bincount(every, minlength=n) != 1):
        raise BuildError("a slot is missing from the index or present twice")
    return sizes


def write_json_atomic(path: Path, value: dict) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=1) + "\n")
    os.replace(partial, path)


def build(args) -> dict:
    faiss = require_faiss()
    faiss.omp_set_num_threads(args.threads)
    started = time.time()
    segment = Segment(args.segment)
    stem = args.segment.name.removesuffix(".oxv")
    out_dir = args.out_dir or args.segment.parent
    out_index = out_dir / f"{stem}.ivf.faiss"
    out_json = out_dir / f"{stem}.ivf.json"
    out_rot = rot_path(out_index)
    if not args.force and (out_index.exists() or out_json.exists() or out_rot.exists()):
        raise BuildError(f"{out_index} or {out_json} exists (--force replaces them)")
    if segment.kind == "delta" and args.base_index is None:
        log("warning: a delta segment without --base-index trains on its own vectors")
    n, d = segment.slot_count, segment.dim
    if n == 0:
        raise BuildError("the segment has no slots")
    log(f"segment {segment.segment_id}: format {segment.format_version}, {segment.kind}, "
        f"{segment.codec_name}, {n} slots x {d}")

    hashes: dict[str, str] = {}
    hasher = threading.Thread(target=lambda: hashes.__setitem__("segment", sha256_file(args.segment)))
    hasher.start()
    timings: dict[str, float] = {}

    t = time.time()
    blocks = segment.verify_crcs(args.threads)
    keys = segment.slot_keys()
    if args.decode:
        source = DecodedSource(segment)
    else:
        source = WarehouseSource(args.warehouse, segment, keys, args.threads)
    timings["open_s"] = time.time() - t
    log(f"checked {blocks} block CRCs, vector source {source.name} ({timings['open_s']:.1f}s)")

    def train(index, nlist) -> dict:
        """Train `index` on FAISS's default sample: k-means unless its centroids are there,
        then its encoder."""
        sample_size = min(n, index.cp.max_points_per_centroid * nlist)
        rng = np.random.default_rng(args.seed)
        sample = np.arange(n) if sample_size == n else np.sort(rng.choice(n, sample_size, replace=False))
        t = time.time()
        xt = source.rows(sample)
        if matrix is not None:
            xt = np.ascontiguousarray(xt @ matrix.T)
        timings["train_sample_s"] = time.time() - t
        t = time.time()
        index.train(xt)
        timings["train_s"] = time.time() - t
        return {"train_points": int(sample_size), "seed": args.seed,
                "max_points_per_centroid": int(index.cp.max_points_per_centroid)}

    train_info: dict = {}
    matrix = None
    value_range = args.range or ("minmax", 0.0)
    if args.base_index:
        if args.rotate is not None:
            raise BuildError("--rotate with --base-index: a delta takes its base's rotation")
        if args.range is not None:
            raise BuildError("--range with --base-index: a delta takes its base's range statistic")
        built_for = base_segment(args.base_index, segment)
        index, matrix, codes = from_base(faiss, args.base_index, d, args.nlist, args.codes)
        nlist = index.nlist
        hashes["base_index"] = sha256_file(args.base_index)
        train_info = {"trained": False, "base_index": str(args.base_index), "base_segment": built_for}
        timings["train_s"] = 0.0
        if not index.is_trained:
            # SQ8 scores alone: ranges fitted to the delta's own vectors, as a base's are.
            train_info.update(trained="ranges", **train(index, nlist))
            log(f"trained the SQ ranges on {train_info['train_points']} points")
            stat = next(r for r in RANGES if getattr(faiss.ScalarQuantizer, "RS_" + r) == index.sq.rangestat)
            # The file stores the argument as f32; its shortest repr is the number given.
            value_range = (stat, float(np.format_float_positional(np.float32(index.sq.rangestat_arg))))
    else:
        nlist = args.nlist or default_nlist(n)
        if nlist > n:
            raise BuildError(f"nlist {nlist} exceeds the {n} slots it would be trained on")
        codes = args.codes or "sq8"
        if codes == "pq64" and args.range is not None:
            raise BuildError("--range sets a scalar quantizer's ranges, and pq64 has none")
        index = new_index(faiss, d, nlist, value_range, codes)
        index.cp.seed = args.seed
        if args.rotate is not None:
            matrix = rotation(args.rotate, d)
        train_info = {"trained": True, **train(index, nlist)}
        log(f"trained {nlist} lists on {train_info['train_points']} points in {timings['train_s']:.1f}s")

    t = time.time()
    fetch = 0.0
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        def rows(start):
            began = time.time()
            x = source.rows(slice(start, min(start + args.chunk, n)))
            if matrix is not None:
                x = np.ascontiguousarray(x @ matrix.T)
            return x, time.time() - began
        pending = pool.submit(rows, 0)
        for start in range(0, n, args.chunk):
            x, spent = pending.result()
            fetch += spent
            if start + args.chunk < n:
                pending = pool.submit(rows, start + args.chunk)
            index.add_with_ids(x, np.arange(start, start + len(x), dtype=np.int64))
            if (start // args.chunk) % 8 == 7:
                log(f"  added {start + len(x)}/{n} ({time.time() - t:.0f}s)")
    timings["add_s"] = time.time() - t
    timings["vector_fetch_s"] = fetch
    if index.ntotal != n:
        raise BuildError(f"the index holds {index.ntotal} vectors, the segment {n} slots")
    log(f"added {n} in {timings['add_s']:.1f}s")

    index.nprobe = min(NPROBE, nlist)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_index.with_name(out_index.name + ".partial")
    t = time.time()
    faiss.write_index(index, str(partial))
    timings["write_s"] = time.time() - t
    crc = centroid_crc(faiss, index)
    del index
    t = time.time()
    sizes = check_written(faiss, partial, n, d, nlist)
    hashes["index"] = sha256_file(partial)
    timings["check_s"] = time.time() - t
    # The rotation lands first; its CRC refuses it beside any other index.
    if matrix is not None:
        rot_partial = out_rot.with_name(out_rot.name + ".partial")
        write_rot(rot_partial, matrix, nlist, crc)
        hashes["rotation"] = sha256_file(rot_partial)
        os.replace(rot_partial, out_rot)
    elif out_rot.exists():
        out_rot.unlink()
    os.replace(partial, out_index)
    hasher.join()

    mean = sizes.mean()
    meta = {
        "tool": TOOL,
        "tool_version": TOOL_VERSION,
        "tool_sha256": sha256_file(Path(__file__)),
        "faiss_version": faiss.__version__,
        "index_type": "IndexIVFPQ" if codes == "pq64" else "IndexIVFScalarQuantizer",
        "quantizer": "IndexFlatIP",
        "metric": "inner_product",
        "codes": codes,
        "qtype": {"sq8": "QT_8bit", "sq4": "QT_4bit"}.get(codes),
        "pq": {"M": PQ_M, "nbits": PQ_NBITS} if codes == "pq64" else None,
        "scores_alone": codes == "sq8",
        "by_residual": True,
        "range": None if codes == "pq64" else "base" if args.base_index and codes != "sq8"
        else {"stat": value_range[0], "arg": value_range[1]},
        "rotation": None if matrix is None else {"file": out_rot.name, "seed": args.rotate,
                                                 "centroid_crc32": crc},
        "ids": "slot, ascending within every list",
        "d": d,
        "nlist": nlist,
        "nprobe": min(NPROBE, nlist),
        "ntotal": n,
        "vector_source": source.name,
        "source": source.identity(),
        "training": train_info,
        "segment": {
            "file": args.segment.name,
            "segment_id": segment.segment_id,
            "format_version": segment.format_version,
            "kind": segment.kind,
            "codec": segment.codec_name,
            "slot_count": n,
            "identity_digest": segment.identity_digest,
            "from_library_version": segment.from_library_version,
            "to_library_version": segment.to_library_version,
            "release_tag": segment.release_tag,
        },
        "sha256": hashes,
        "index_bytes": out_index.stat().st_size,
        "lists": {
            "imbalance_factor": float(nlist * np.square(sizes, dtype=np.float64).sum() / float(n) ** 2),
            "mean": float(mean),
            "max": int(sizes.max()),
            "min": int(sizes.min()),
            "p99": float(np.percentile(sizes, 99)),
            "empty": int((sizes == 0).sum()),
        },
        "timings": {k: round(v, 3) for k, v in timings.items()},
        "total_s": round(time.time() - started, 3),
        "threads": args.threads,
        "peak_rss_bytes": peak_rss_bytes(),
    }
    write_json_atomic(out_json, meta)
    log(f"wrote {out_index} ({meta['index_bytes']} bytes), imbalance {meta['lists']['imbalance_factor']:.3f}")
    return meta


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--segment", type=Path, required=True, help="the .oxv segment")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--warehouse", type=Path, help="the warehouse directory (production)")
    source.add_argument("--decode", action="store_true", help="decode the segment's codes (testing only)")
    parser.add_argument("--nlist", type=int, help="inverted lists (default: 4096 from 1M slots, "
                                                   "else the power of two nearest slots/256)")
    parser.add_argument("--base-index", type=Path, help="a base's .ivf.faiss whose quantizer a delta reuses")
    parser.add_argument("--out-dir", type=Path, help="where to write (default: beside the segment)")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="training sample and k-means seed")
    parser.add_argument("--rotate", type=int, metavar="SEED",
                        help="store R·x for a random orthogonal R from SEED (writes <id>.ivf.rot)")
    parser.add_argument("--codes", choices=CODES,
                        help="sq8 (default), or for a segment that keeps its vectors the smaller sq4 or "
                             "pq64, whose candidates the client rescores (default with --base-index: the base's)")
    parser.add_argument("--range", type=parse_range, metavar="STAT[:ARG]",
                        help="the SQ value range: minmax (default), optim, quantiles:0.001, meanstd:3")
    parser.add_argument("--chunk", type=int, default=CHUNK, help="vectors per add")
    parser.add_argument("--force", action="store_true", help="replace existing outputs")
    args = parser.parse_args(argv)
    if args.nlist is not None and args.nlist < 1:
        parser.error("--nlist must be positive")
    return args


def main(argv=None) -> int:
    try:
        meta = build(parse(argv))
    except BuildError as error:
        log(f"error: {error}")
        return 1
    print(json.dumps({k: meta[k] for k in ("codes", "nlist", "ntotal", "vector_source", "index_bytes")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
