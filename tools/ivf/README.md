# `tools/ivf/` — the IVF sidecar of a vector segment

`build_ivf.py` builds, on the server, the approximate-search index a client maps beside each
segment: `<id>.oxv` → `<id>.ivf.faiss` and `<id>.ivf.json`.

```sh
python3 tools/ivf/build_ivf.py --segment <id>.oxv --warehouse <dir>                    # a base
python3 tools/ivf/build_ivf.py --segment <id>.oxv --warehouse <dir> --base-index <base>.ivf.faiss  # a delta
python3 tools/ivf/build_ivf.py --segment <id>.oxv --warehouse <dir> --codes sq4       # smaller: candidates only
python3 tools/ivf/build_ivf.py --segment <id>.oxv --decode --out-dir /tmp/x            # testing only
```

Requires numpy and `faiss-cpu==1.16.1`; any other faiss version is refused, since the file
format and the k-means are what the clients and the runs table were checked against.

## The index

`IndexIVFScalarQuantizer(IndexFlatIP(d), d, nlist, QT_8bit, METRIC_INNER_PRODUCT)`, residual
encoding (the default), written with `faiss.write_index`, `nprobe` stored as **64**, the
shipped search width. Clients read it with `IO_FLAG_MMAP_IFC`.

- **ids are slots**, added in ascending slot order, so they ascend inside every inverted
  list. Clients (and the per-book runs table built from the finished index) rely on that.
- **nlist**: 4096 from 1M slots; below that, the power of two nearest `slots / 256`, at
  least 1. `--nlist` overrides it.
- **Training**: FAISS's default sample — at most 256 points per centroid, so 1,048,576 at
  4096 lists — drawn with a fixed seed (`--seed`, default 1234, also `index.cp.seed`). The
  scalar quantizer's ranges come from FAISS's own 100k subsample of the residuals. The same
  inputs build the same bytes.
- **A delta** (`--base-index`) is not clustered: it takes the base's centroids (and
  rotation), so a small delta is not clustered on its own handful of vectors. Its SQ8
  ranges are trained on its own vectors' residuals, as the base's are, under the base's
  range statistic: every segment is quantized from its own full-precision vectors, and
  codes are never re-encoded. On the real library (11.5M slots; as the delta, random books
  holding 3.5% of the slots, or the newest 5%) its own ranges and the base's score it
  alike (recall@80 of its hits 0.995 / 0.992 either way; 2.5e-5 of components clipped on
  the base's, as many as of the base's own vectors), and ranges wide enough never to clip
  (min-max over every base residual) would cost the base 0.007 of recall@10 and 0.001 of
  @80; but a 16-dimensional test base, which its ranges cover entirely, clips a delta on
  them by up to 0.10. A base of another dimension or nlist is refused, and so is one
  whose `.ivf.json` names a segment of another identity (model); without that file it is
  built with a warning. The base's segment is recorded as `training.base_segment`. Any base
  of the set's identity serves — the one installed, or a compaction's — since a quantizer
  is a clustering of the model's space, not of a library version. A delta built without
  `--base-index` trains on its own vectors, with a warning; clients search it alike. A
  device's compaction carries indexes over to its new segment only when all of them are on
  one quantizer — a base and its SQ4 or PQ64 deltas — so an SQ8 delta leaves a full set's
  compacted segment unindexed, and a vectorless set is not compacted until the next base.
- **Rotation** (`--rotate SEED`, off by default): the index holds `R·x` for a random
  orthogonal `R` (QR of a seeded Gaussian matrix), so no single dimension carries an outsized
  share of a vector and SQ8's per-dimension ranges fit better. Inner products are unchanged.
  `R` is written to `<id>.ivf.rot`: header `OXVROT01`, `u32 d`, `u32 nlist`, `u64` CRC-32 of
  the index's centroid bytes, then `d×d` little-endian f32, row-major. Clients rotate the
  query (`R·q`) and refuse a file whose CRC is not their index's centroids. A delta copies
  its base's rotation; `--rotate` with `--base-index` is refused. The crate
  (`SegmentIvf::open_beside`) loads `<id>.ivf.rot` when it is there and refuses the index,
  so the segment is scanned exactly, when the file's size, magic, `d` or `nlist` is wrong,
  its CRC is not the CRC-32 of the centroid bytes as they lie in the index file, or `R` is
  not orthogonal. Rotated or not, scores are the same inner products.
- **SQ ranges** (`--range`, default `minmax`): FAISS's `rangestat`, e.g. `quantiles:0.001`
  clips the 0.1% tails of every dimension. Not for `pq64`, nor with `--base-index`, which
  takes the base's statistic (and, for SQ4, its ranges).

## Smaller codes (`--codes`)

`--codes sq8` is the default and the only index a segment can leave its vectors to. For a
segment that keeps its VECTORS, a smaller index may ship instead:

| `--codes` | index | bytes a vector | real library (11.5M × 256) |
|---|---|---|---|
| `sq8` | `IndexIVFScalarQuantizer`, `QT_8bit` | 256 | 3.05 GB |
| `sq4` | `IndexIVFScalarQuantizer`, `QT_4bit` (two components a byte, the even one low) | 128 | 1.57 GB |
| `pq64` | `IndexIVFPQ`, 64 sub-quantizers of 8 bits, residual | 64 | 0.83 GB |

Their own scores are too coarse to rank by (recall@10 / @80 against the f32 truth, `nprobe`
64: SQ4 0.815 / 0.864, PQ64 0.711 / 0.786), so such an index **only picks candidates**: the
client rescores every one from the segment's VECTORS, hands over more of them the coarser
the code (`CodeKind::candidates`: SQ8 `max(4k, k + 64)`, SQ4 `max(4k, 320)`, PQ64
`max(12k, 1000)`), and scans a filtered search exactly — whatever `set_ivf_rerank` and
`set_ivf_for_filters` say. Rescored so, all three reach recall@10 0.9950 and @80 0.992 against
the f32 truth (the int8 exact scan: 0.9966 / 0.9949). `strip-vectors` refuses such an index,
and a vectorless segment beside one does not open. A delta (`--base-index`) takes its
base's codes, quantizer and SQ4 ranges or PQ codebooks; `--codes` naming other codes is
refused. The metadata records `codes`, `index_type`, `qtype` or `pq`, and `scores_alone`.
Measured through the client on the real library — recall against its exact scan, warm
latency on an Apple M4 — in `docs/ARTIFACT_CONTRACT.md` §3.8: SQ4 0.9983 / 0.9972 at
3.9 ms, PQ64 0.9983 / 0.9974 at 2.5 ms, SQ8 with rerank 0.9983 / 0.9975 at 4.9 ms.

## The vectors

Exactly one source:

- `--warehouse DIR` — **production**. The original f32 vectors of the build machine's
  warehouse (`docs/VECTOR_BUILD.md` §4). Each slot's stored key — the first 16 bytes of
  the text's SHA-256 in format 2, the first 8 in format 3 — is looked up in `index.bin`.
  A key with no record, a prefix that two records share, a repeated slot key, an index
  that is not `keys.bin`'s or not of `warehouse.json`'s count, and a vector that is not
  finite and unit-length are all refused. Building from the originals matters: decoding
  the int8 codes and quantizing again to SQ8 rounds twice.
- `--decode` — **testing only**. Decodes the segment's own codes (`f32`, `i8-sym-dim`,
  `i8-sym-vec`, `rot192-i8i4`, the last back through `Rᵀ` into the model's space) and
  re-normalises. The metadata says `"vector_source": "decoded-oxv"`, so such an index is
  never mistaken for a production one.

## Checks

Before building: the segment's header CRC, every section CRC and every block CRC, and that
CODEC_PARAMS hashes to the header's digest. After writing, the file is read back as a
client reads it and must hold every slot exactly once, ids ascending in every list. The
index is written as `.partial` and renamed only then; the JSON likewise.

## After the build

`otzaria-semantic-search ivf-runs --segment X.oxv --index X.ivf.faiss --out X.ivf.runs`
writes the runs table (version 2: each book's runs and each slot's list) the client needs
beside the index. `otzaria-semantic-search strip-vectors --segment X.oxv --out-dir D`
writes the segment's **vectorless** form — no VECTORS, its vectors the index's codes alone
(`docs/ARTIFACT_CONTRACT.md` §3.7) — as `Y.oxv`, with `Y.ivf.faiss` (a hard link) and its own
`Y.ivf.runs`. This tool refuses a vectorless segment: an index is built from the full one.

## `<id>.ivf.json`

The faiss version, the codes (`codes`, `index_type`, `qtype` or `pq`, `scores_alone`), d,
nlist, nprobe, ntotal, by_residual, the vector source (with the
warehouse's identity, record count and `warehouse.json` hash, or the codec), the training
sample, the segment's id, kind, format and library versions, SHA-256 of the segment, the
index and a delta's base, the list sizes and imbalance factor, timings and peak RSS.

## Tests

```sh
python3 -m pytest tools/ivf/test_build_ivf.py
```

Synthetic segments (only the sections the tool reads, every CRC correct) and warehouses:
the slot → record mapping in both formats, the refusals, ascending ids, byte-identical
rebuilds, the delta's reuse of the base (its codes, ranges and PQ codebooks), the smaller
codes, and the decoder against a hand computation. They
skip without faiss.
