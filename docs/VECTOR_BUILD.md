# Building the library's vectors

How a release's vectors are built on the build machine, file by file: the plan, the
external embedding interface, the warehouse, the ledger, assembly and the gates. The
segment and the release manifest an installation takes are in
[`ARTIFACT_CONTRACT.md`](ARTIFACT_CONTRACT.md). The code is in `src/distribution/`.

Every multi-byte integer is **little-endian**. Every digest is SHA-256, written as 64
lowercase hex digits where it is text. A *key* is the first 16 bytes of the SHA-256 of
the exact string the model is given — role prefix, context and cap included — and
`ChunkKey::of` computes it.

```text
plan        index → records.bin, books.json, embed.jsonl (+ manifest), tombstones.bin,
            plan-manifest.json                                    (export_semantic_plan)
embed       embed.jsonl window → a shard: vectors.f32, keys.bin, shard-manifest.json
                                                         (embed-shard, or any worker)
warehouse   shards → append-only f32 masters by full SHA-256      (warehouse-add)
assemble    plan + warehouse (+ previous ledger) → segment, package, release manifest,
            the next ledger                                       (assemble)
verify      the gates                                             (assemble --verify)
```

## 1. The plan

One directory, written by `export_semantic_plan` over the release index (in
`otzaria_search_engine`) or by `otzaria-semantic-search plan` over a transcription.

| File | Layout |
|---|---|
| `records.bin` | `b"OXVREC1\n"` (8 bytes), `u64` count, then per embedded line `{book u32, ordinal u32, sha256 [32]}` (40 bytes), strictly ascending by (book, ordinal); under `chunking_version` 2 or 3, `b"OXVREC2\n"`, `u64` count, then per embedded window `{book u32, ordinal u32, window u8, flags u8, pad [2], sha256 [32]}` (44 bytes), strictly ascending by (book, ordinal, window), window 0 being the line's first. `flags` bit 0, **short**: a first window whose line is shorter than `min_meaningful_chars` and so embedded with its neighbours' context (`Chunker::borrows_context`); only it may share a neighbour's vector. A plan written before the flag has 0 there and shares nothing |
| `books.json` | JSON array of the books' stable keys, strictly ascending by bytes; a record's `book` is an index into it |
| `embed.jsonl` | the texts to embed — §2 |
| `embed-manifest.json` | what `embed.jsonl` is — §2 |
| `tombstones.bin` | `b"OXVKEYS1"`, `u64` count, then 16-byte keys strictly ascending: the keys the previous release held and this one does not |
| `plan-manifest.json` | below |

`ordinal` is the line's position in its book, as the index stores it; a segment records it
as the line's hint. A line the recipe does not embed has no record.

`plan-manifest.json`:

```json
{
  "format": "otzaria-vector-plan", "version": 1,
  "identity": { "text": {…}, "model": {…}, "store": {…} },
  "library_version": 30, "library_release_tag": "v30-20261001120000",
  "previous": { "library_version": 29, "ledger_manifest_sha256": "…" },
  "counts": { "records": 0, "books": 0, "unique": 0, "reused": 0, "to_ship": 0,
              "to_embed": 0, "revived": 0, "tombstones": 0, "foreign_pairs": 0 },
  "files": { "records.bin": { "sha256": "…", "size": 0 }, "books.json": {…}, … },
  "parity": { "checked": 6910000, "mismatches": 0 },
  "created_at": "2026-10-01T12:00:00Z"
}
```

`previous` is `null` for a first base. The counts are the split against the previous
ledger (§4): `unique` distinct keys, `reused` of them held by the previous release,
`to_ship` the rest (a delta's slots), `revived` of those the warehouse holds already,
`tombstones`, and `foreign_pairs` — (book, key) records new in this release whose key the
previous release holds. `parity` is the planner's gate G2 — documents whose stored
`chunkKey` was compared with the key recomputed from their text, and how many disagreed —
and a plan with a mismatch is refused. A plan from a transcription reports `checked: 0`.

## 2. The external embedding interface

A worker — `otzaria-semantic-search embed-shard`, or any other program — is given the
plan's `embed.jsonl` and `embed-manifest.json`, and a window of records. It needs nothing
else: not the corpus, not the index.

### Input

`embed.jsonl`: one JSON object per line, LF-terminated, UTF-8:

```json
{"key":"<32 hex>","embedding_text_sha256":"<64 hex>","embedding_text":"[PASSAGE] …"}
```

- `embedding_text` is the exact string to embed. Do not trim, normalize or prefix it.
- `embedding_text_sha256` is the SHA-256 of its UTF-8 bytes; `key` is its first 32 hex
  digits.
- Each text appears once, in order of first appearance in the plan, and only where the
  warehouse holds no vector for it.

`embed-manifest.json`:

```json
{
  "format": "otzaria-embed-plan", "version": 2,
  "records": 6347587,
  "plan_sha256": "<SHA-256 of embed.jsonl's bytes>",
  "model": { "family_id": "…", "tokenizer_checksum": "…", "embedding_dim": 256,
             "pooling": "in-graph", "max_tokens": 256, "embedding_text_version": 2,
             "normalization_version": 1, "chunking_identity": 0,
             "query_packages": [ { "checksum": "…", "quantization": "int8" },
                                 { "checksum": "…", "quantization": "fp32" } ] },
  "chunking_identity": 0,
  "passage_package": { "checksum": "…", "quantization": "fp32" }
}
```

`passage_package` is the package to embed with — one of `model.query_packages`, and the
warehouse's (§3).

### What the worker checks

1. Before embedding a record: SHA-256 of `embedding_text` equals `embedding_text_sha256`,
   and `key` is its prefix. A mismatch means the plan was damaged on its way; stop.
2. Before embedding anything, if it runs the shipped ONNX graph: the package's checksum is
   `passage_package.checksum`, and its tokenizer checksum, width, pooling and token cap are
   the family's.

### Output: a shard directory

| File | Content |
|---|---|
| `vectors.f32` | `records × dim` little-endian `f32`, in plan order. Each vector finite and of unit L2 norm (within 1e-3) |
| `keys.bin` | `records × 32` bytes: each record's `embedding_text_sha256`, raw, in the same order |
| `shard-manifest.json` | below |

Write `vectors.f32` and `keys.bin` under `.partial` names, flush them, rename them, and
write the manifest last: a directory with all three is a finished shard, and nothing
overwrites one.

`shard-manifest.json` (version 2):

```json
{
  "format": "otzaria-embed-shard", "version": 2,
  "plan_sha256": "<the embed manifest's plan_sha256>",
  "skip": 0, "take": 1000000, "records": 1000000,
  "dim": 256,
  "vectors_sha256": "<SHA-256 of vectors.f32>",
  "keys_sha256": "<SHA-256 of keys.bin>",
  "model": { … the embed manifest's model, verbatim … },
  "passage_package": { "checksum": "…", "quantization": "fp32" },
  "worker": { "name": "seforim-gpu-worker", "version": "1.0", "device": "NVIDIA …",
              "ep": "cuda", "mode": "torch" },
  "parity": { "reference": "onnxruntime 1.28.0 cpu fp32", "samples": 1000,
              "min_cosine": 0.9999997, "mean_cosine": 0.99999995,
              "document_sha256": "<optional: SHA-256 of the full certificate>" }
}
```

- `records` is `take`, or what remained of the plan after `skip`.
- `worker.ep` is the execution provider (`cpu`, `cuda`, `dml`, `rocm`, …); `worker.mode` is
  what ran the graph: `onnxruntime` for ONNX Runtime with the shipped graph, anything else
  (e.g. `torch`) for a re-implementation.
- **`parity` is required unless the worker is ONNX Runtime on a CPU** (`ep` `cpu`, `mode`
  `onnxruntime`). It reports the worker's agreement with ONNX Runtime on a CPU: at least
  1,000 texts (the int8 goldens plus plan texts sampled across the plan), and a lowest
  cosine of at least **0.999**.

A whole-library output may be one shard (`skip` 0, `take` = `records` = the plan's
records) or many; the windows must tile the plan.

## 3. Acceptance

`verify_shards` (run by `warehouse-add`) accepts a set of shards when:

- every manifest is version 2 and names one plan, family and package; with the plan, they
  are the plan's;
- each width is the family's, and the package is one of its query packages;
- the windows tile `[0, records)` exactly — no hole, no overlap — and each holds what its
  window owed;
- each file has the length its count implies and the SHA-256 its manifest declares;
- every vector is finite and of unit norm;
- with the plan, every key is the plan's `embedding_text_sha256` at its position;
- each worker is the reference, or carries a parity certificate that passes.

Without the plan — the import of a whole-library worker's output — everything but the
plan's own keys is checked.

## 4. The warehouse

Every vector the build machine ever embedded, as `f32`, keyed by the **full SHA-256** of
its text. It makes a codec change, a new base and a revived key free of GPU work.

| File | Layout |
|---|---|
| `warehouse.json` | `{format: "otzaria-vector-warehouse", version: 1, identity, records, batches}` |
| `vectors.f32` | `records × dim` little-endian `f32`, append-only |
| `keys.bin` | `records × 32` bytes, each record's SHA-256, in the same order |
| `index.bin` | `b"OXVWIDX1"`, `u64` count, then `{sha256 [32], record u64}` ascending by sha256 |

- `identity` is what a vector depends on given its exact text: `family_id`,
  `tokenizer_checksum`, `embedding_dim`, `pooling`, `max_tokens` — and **one**
  `passage_package`. A shard of another package is refused: two packages of a family are
  close, not equal, and a segment must not mix them.
- `batches` records every add: its first record and count, the digests of what it
  appended, the plan it was checked against (`null` for an import), the worker and its
  parity certificate.
- `warehouse.json` is the commit point. An add appends both data files, writes a new
  index under a temporary name, renames it, and only then records the new count; the next
  add truncates whatever a crash left past the count.
- A key the warehouse holds is not added again.
- **Verified before reuse.** `assemble`, `assemble --verify`, G6's `ExactReference` and
  `warehouse-add` re-hash every batch and check that `index.bin` is exactly `keys.bin`'s.
  Bad data is refused and never repaired; a bad index over sound keys is rebuilt by the
  next add or by `warehouse-verify --repair`.
- **Cost**, at 6.35M records: a check hashes 6.7 GB, about 12 s with sha2's portable code
  (0.57 GB/s on an Apple M4). On x86-64 sha2 0.10.9 uses SHA-NI at run time, which Intel
  client CPUs before Ice Lake lack (13–20 s there). The mapped index and keys hold about
  460 MB of reclaimable page cache, and `--repair` allocates about 254 MB. A build checks
  3 times (2 when nothing is embedded), 4 once the plugin pins this sidecar, through G6.

```sh
otzaria-semantic-search warehouse-add --warehouse <dir> [--create --model <model.json>] \
    [--passage-quantization fp32] [--plan <plan dir>] --shards <dir> [--shards <dir> …]
otzaria-semantic-search warehouse-verify --warehouse <dir> [--repair]
```

With `--plan`, the shards are held to the plan (§3); without it — an import — to
everything but the plan's own keys.

### Importing a whole-library output

The v30 run on winpc (`$W/out/v30-meivin-r2-fp32/`: `vectors.f32` [6,347,587 × 256],
`keys.sha256` with 32 raw bytes a row, `manifest.json`, `certificate.json`) is the shard
layout but for two names. To import it:

```sh
cd $W/out/v30-meivin-r2-fp32
ln keys.sha256 keys.bin
otzaria-semantic-search adopt-shard --dir . \
    --model config/models/meivin-round2-onnx/model.json --passage-quantization fp32 \
    --plan-sha256 <the run manifest's plan_sha256> \
    --worker-name torch_bert --worker-version <the scripts' sha256> \
    --device "AMD Radeon RX 9060 XT" --ep rocm --mode torch-mixed \
    --parity-reference "onnxruntime 1.28.0 cpu fp32" --parity-samples 20480 \
    --parity-min-cosine 0.99999969 --parity-mean-cosine 0.99999986 \
    --parity-document certificate.json
otzaria-semantic-search warehouse-add --warehouse /srv/otzaria-vectors/<id8>/warehouse \
    --create --model config/models/meivin-round2-onnx/model.json \
    --passage-quantization fp32 --shards .
```

`adopt-shard` hashes both files and writes `shard-manifest.json` (window 0..records). The
import then re-reads every row: its digest, its finiteness, its unit norm, and the parity
rule for a worker that is not ONNX Runtime on a CPU. The worker's own plan was a version 1
`plan.jsonl`, so its digest is recorded and not compared. The fp32 package checksum in
`config/models/meivin-round2-onnx/model.json` (`4a4a2ae8…`) is the run's passage package.

## 5. Assembly

```sh
otzaria-semantic-search assemble --kind base --plan $P --warehouse $W --out $R \
    [--codec i8-sym-vec|i8-sym-dim|f32] [--clip-q 1] [--keep-epoch --previous $L] \
    [--codec rot192-i8i4 --rotation $F] \
    [--created-at T] [--built-by '{"runId":"…"}'] [--verify]
otzaria-semantic-search assemble --kind delta --plan $P --warehouse $W --previous $L \
    [--previous-version N] --out $R [--verify]
```

`$L` is the directory holding the previous release's ledger — the `--out` of its
assembly. The plan must have been split against that ledger.

* **A base** ships every (book, key) record of the plan: books in byte order, lines in
  order, a key's first record its slot, a later one in another book an extra.
* **A delta** ships the keys the previous ledger lacks as slots, their later records as
  extras, new (book, key) pairs of keys it holds as foreign records, and the ledger keys
  the plan no longer has as tombstones. A delta with no new key ships no vector, and its
  provenance names no worker: none embedded anything.
* **Vectors** come from the warehouse by the full SHA-256 of their text, read 4096 at a
  time in warehouse order. A key the warehouse lacks fails the assembly, with the count
  and the first missing digest.
* **The codec epoch.** A base takes a new one: `i8-sym-vec` (the default) needs no
  calibration. `i8-sym-dim` is calibrated here, exactly — the ⌊clip_q·(n−1)⌋-th smallest
  `|x|` per dimension over the slots' vectors, found in two histogram passes over the
  warehouse. A delta always keeps its ledger's epoch. The codec's name is the identity's
  `store.vector_precision`, so a delta in another epoch or identity is refused by the
  ledger.
* **`rot192-i8i4`** — the windows family's codec, 160 bytes and a scale a vector
  ([`ARTIFACT_CONTRACT.md`](ARTIFACT_CONTRACT.md) §3.5) — is fitted once, before its first
  base, and the file is the epoch:

  ```sh
  otzaria-semantic-search fit-rotation --warehouse $W [--sample 200000] [--head 128 --tail 64] --out $F
  ```

  It reads `--sample` vectors evenly spaced over the warehouse, takes the 192 leading
  eigenvectors of their uncentered second moment (a deterministic Jacobi decomposition in
  `f64`), each head component's scale (the square root of its standard deviation) and each
  tail component's range (its least and greatest value), and writes the
  codec's parameters section — 197,652 bytes — printing its SHA-256: the same warehouse
  and sample write the same bytes. `assemble --codec rot192-i8i4 --rotation $F` builds the
  base in it; the ledger then carries the parameters, so a delta, or a base with
  `--keep-epoch`, needs no file. A release in this codec is **segment format 3**
  (`store.store_format_version` 3), which stores eight bytes of each key: assembly refuses
  one in which two distinct keys of the plan — or, for a delta, of the plan and the
  previous ledger — share them, naming both. The anchor family keeps `i8-sym-vec` and
  format 2, byte for byte.
  The fitted codec already supports other layouts through the same parameters and runtime
  reader. `fit-rotation --warehouse $W --head 224 --tail 32 --out $F` keeps all 256 model
  dimensions: 224 components in int8 and 32 in 4 bits, or 240 code bytes plus a scale per
  vector. The query rotates through all 256 rows too. The `rot192-i8i4` registry name stays
  unchanged; the serialized layout and its epoch SHA-256 identify the actual dimensions.
  Defaults remain 128 + 64. A layout requires a positive head, an even tail and a sum no
  larger than the warehouse width. Keeping every dimension removes projection loss; it
  does **not** remove quantization error or establish recall. Run the existing G1/G5/G7/G8/G9
  gates and the engine's G3/G4/G6 validator before publishing. A family requiring recall
  floors of 0.98 / 0.99 must pass explicit `--min-recall-10 0.98 --min-recall-50 0.99`, since
  the validator's historical rotated-codec defaults are 0.98 / 0.98. This layout requires
  no embedding rerun: fit and reassemble from the verified fp32 warehouse, without aliases
  unless that family separately enables and validates them.

* **Short lines sharing a vector** (`--alias-threshold 0.99`, format 3 only, off by
  default): a record the plan flags short, whose first-window neighbour at −1, +1, −2 or +2
  in its book is not short and has a warehouse vector at least that cosine from its own
  (the `f32` threshold as given, compared in `f64`; it must be in [0, 1]),
  ships no vector — an alias occurrence names the neighbour's key, at the short line's place,
  with the short line's key as its anchor (see
  [`ARTIFACT_CONTRACT.md`](ARTIFACT_CONTRACT.md) §3.4). A key is aliased only if all its
  records are. The ledger records the threshold; a delta takes it and refuses another, and
  decides the previous release's aliases again from its ledger and the warehouse, so they
  are stable. `assemble` prints how many records and keys share a vector and the least
  cosine. `write_plan_ledger` cannot rebuild an aliased chain's ledger: it has no warehouse.
* **Memory.** Records, ledger and warehouse are mapped. About 70 bytes are held per slot
  shipped (key, hint, warehouse record, the classification's entry), plus 64 MB of
  histograms for `i8-sym-dim`; a format-3 release also sorts every key of the plan (and,
  for a delta, of the ledger), 16 bytes each, for the prefix check. The test `assembly_memory_is_bounded` holds the growth to
  under 200 bytes a slot.
* **Deterministic.** The same plan, warehouse, ledger and `--created-at` give the same
  bytes.

`--out` receives `segment.oxv`, `manifest.json` and `payloads.json` (the metadata-v3
package), `release.json` (the release manifest of
[`ARTIFACT_CONTRACT.md`](ARTIFACT_CONTRACT.md), with `requires` =
`{indexSchemaVersion: 5, lineTextVersion, keyVersion}` and `builtBy`), and this
version's ledger: `ledger-vN.keys`, `pairs-vN.bin` and `ledger-vN.manifest.json`. The ledger also
records the passage package, and a delta from a warehouse of another package is refused.

**Published files.** After compressing (and splitting) the segment, the manifest that is
published lists the files, each entry in the shape of the updater's `PatchFileEntry`:

```sh
otzaria-semantic-search release-files --release $R/release.json --compression zstd \
    --files otzaria-vectors-<id8>-v29-v30.oxv.zst --out otzaria-vectors-<id8>-v29-v30.manifest.json
```

Each entry is `{file, compression, sha256, size, uncompressedSha256, uncompressedSize}`.
The uncompressed values are the whole segment's, also for one part of a split file. The
command prints the SHA-256 of the manifest it wrote: that is the value published outside
it, which an install checks. `files` is not part of the package digest.

**The IVF index.** Optional, and outside the package: a client without it scans exactly.
Built on the server from the warehouse's original vectors, then named in the release
manifest's `ivf` before `release-files` lists the downloads:

```sh
python3 tools/ivf/build_ivf.py --segment $R/segment.oxv --warehouse $W                  # a base
python3 tools/ivf/build_ivf.py --segment $D/segment.oxv --warehouse $W \
    --base-index $R/segment.ivf.faiss                                                   # a delta
otzaria-semantic-search release-ivf --release $R/release.json --index $R/segment.ivf.faiss
```

`release-ivf` checks that the index holds the segment's slots, each once, at its width (it
builds the runs table to know), and records the index's SHA-256, size and `nlist` — and,
with `--rotation`, the `.ivf.rot` of an index built with `--rotate`; for a delta, the base
whose quantizer it reused, from the build's `.ivf.json`. A delta should reuse the published
base's quantizer (`--base-index`): its codes are then the ones that base would hold, and it
is not clustered on its own few vectors; it takes the base's encoding too, residual or
(`--no-residual`) not. Publish `<id>.ivf.faiss` (and `.ivf.rot`) beside
the segment's files; the runs table is not published. A client installs the segment and the
downloaded index together with `install_package_with_ivf`: the index is checked against the
manifest and the segment, its runs table is built there (about 0.1 s for the 11.5M-slot
base), and the files are placed beside the segment before the new generation is published.
A vectorless segment installs only this way. `install_ivf` adds an index to a full segment
already installed.

A segment a device compacts is never published, so no index is published for it. When
every segment compacted has an index, all on one quantizer — a base's and deltas built with
`--base-index` on it — the compaction carries them over: each new slot's code is copied
from where it was, under its new id, with no training and no vectors, and its runs table
is built. Otherwise (a delta trained alone, or without an index) the compacted
segment is scanned exactly until the next base. So deltas should always be built on the
published base's quantizer.

Fixed centroids keep recall but let the lists grow unbalanced as the library grows or
drifts. After each delta, run `tools/ivf/retrain_ivf.py check` on the set's indexes; when it
asks for a retrain, `retrain_ivf.py release --segments <base> <deltas…> --index <current
quantizer> --warehouse <dir>` trains new centroids, keeps the SQ8 ranges, and writes the
retrain release (`docs/ARTIFACT_CONTRACT.md` §3.9) and `<id>.quantizer.ivf.faiss` — the
`--base-index` of every delta built after it. Devices install it with `install_ivf_retrain`,
which relists each segment's index on its own in bounded memory — no compaction — and
publishes the new indexes with a new generation in one flip.

A removed book's records go when their keys go. A record of a removed book whose key
lives on in another book stays in the device's set, and a resolver drops it as stale. A
compaction keeps it too, because a `LiveKeySource` that does not know a book keeps that
book's records. It goes with the next base.

## 6. Gates

`assemble --verify` checks the release in `--out` against its inputs. It writes
`gates.json` and exits with status 2 if a gate fails. Without `--kind`, it checks a
release that was already assembled.

`gates.json` is `{segmentId, gates: [{gate, passed, status, detail}]}`, `status` one of
`passed`, `failed` (also: could not check) and `notApplicable` (nothing to check; passes).

| Gate | Checks |
|------|--------|
| G1 | The identity is complete and the segment's own; the codec is the declared one; every scale is finite and > 0; for `i8-sym-dim`, at most 1e-4 of the components are clipped, and for `rot192-i8i4` at most 1e-4 of the tail's |
| G5 | Every slot holds its key's warehouse vector, encoded; every alias's two vectors are in the warehouse and at least the release ledger's threshold apart in cosine, and the detail reports the count and the least cosine. On a 20,000-slot sample (`--samples`), the decoded vectors' cosine with their f32 originals is finite, with a mean ≥ 0.9995 and a 0.1st percentile ≥ 0.998 — for `rot192-i8i4`, which drops 64 components, ≥ 0.997 and ≥ 0.99 (measured on v31: 0.9975 and 0.9938). Not applicable to a delta with no slot; any other empty sample fails |
| G7 | A base is ≤ 4 × 10⁹ bytes (4 GB, decimal; enough for the complete-coverage notes recipe in i8-sym-vec); a delta is ≤ 0.15 × its base, otherwise publish a base |
| G8 | Assembling again into `<out>.g8` gives the same segment, package, release manifest and ledger, byte for byte |
| G9 | `verify_for_install` passes, reading every payload byte, under the manifest's `packageDigest`; the segment is the manifest's |
| G10 | Reported, not enforced: the base plus its deltas as a multiple of the base, with a note past 1.3 |

G2–G4 and G6 need the release index and belong to the plugin's validator. The library
gives it these pieces in `distribution::gates`:

* `simulate_device(dir, chain)` installs releases, oldest first, into a new set and
  opens it with the runtime reader.
* `coverage(set, plan)` counts the plan's records whose (book, key) a scan reaches (G3).
* `book_records(set, book, out)` lists a book's reachable records with their hints, for
  resolving (G4).
* `ExactReference::new(set, warehouse).top_k(query, k, threads)` is the exact f32 scan
  of the set's live keys. `recall(found, exact)` compares it with the set's own scan
  (G6). For `rot192-i8i4` the floors are `G6_ROT_MIN_RECALL_AT_10` and
  `G6_ROT_MIN_RECALL_AT_50`, both 0.98.

`coverage` counts a short line that shares a neighbour's vector as reached by an alias
record whose anchor is its key. For G4, an alias record resolves the line at its hint whose
key is the anchor, and scores it as the hit, less `alias_penalty`.

In a format-3 set every key a segment hands out — a hit's, a record's, the exact
reference's — is eight bytes followed by eight zeros (`ChunkKey::narrowed`); `coverage`
compares the plan's keys at that width. Compare a computed key with one by
`ChunkKey::same_text`.

On empty input, `coverage` of a plan with no record is complete, and `recall` of an empty
`exact` is 1.0: a validator must refuse empty input itself rather than rely on them.


## Complete main text and separate notes

The candidate profile in `config/models/meivin-qa491-complete-notes-onnx/` uses
chunking version 3 and embedding text version 4. It consumes an explicit semantic
projection alongside unchanged lexical text. Use the matching engine producer and
rebuilt index; changing the identity of an existing package cannot convert its vectors.
See [the measured audit and rollout requirements](ISSUE34_AUDIT_HE.md) and
[portable conformance fixtures](SEMANTIC_RECIPE_FIXTURES.md).

ONNX builds and CPU shard workers write `token-audit.json` before their completion
manifest. It counts actual inferred passages, over-budget passages, discarded tokens,
the configured passage cap and the longest uncapped input. This is an operational
report, outside the vector identity and package manifest; a backend without uncapped
counting emits no report. Counting includes role prefixes and special tokens, disables
padding/truncation, and adds no extra tokenization to search queries. External workers
should run the `audit_plan_tokens` example against their pending plan and tokenizer;
its default exit status 2 rejects truncation until explicitly accepted.
