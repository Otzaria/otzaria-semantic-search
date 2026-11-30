# Daas P256 build contract

Daas uses the existing **embedding text version 3** (`query: ` for queries,
no document prefix), and **normalization version 4** (`DaasClean1`).
Version 3 normalization remains BEREL and its behavior is unchanged.

The frozen Daas cleaner, on both query and passage sides, executes in this order:

1. Replace Python regex `<[^>]+>` matches with one ASCII space. `<>` is not a match.
2. Unicode NFKC.
3. Delete every codepoint U+0591 through U+05C7, inclusive (including maqaf).
4. Collapse Python Unicode whitespace to one space and strip both ends.
5. Replace Hebrew double/single quotation marks with ASCII quotes.

It does **not** unescape HTML entities. The 54 frozen Python goldens include empty
and malformed tags, Unicode whitespace, compatibility letters, entity literals,
Hebrew marks and punctuation. Existing BEREL/Pardes recipe goldens remain in place.

## Explicit rotated source-norm policy

A base is assembled with the supplied frozen 128+128 codec parameters and:

```sh
otzaria-semantic-search assemble \
  --plan /path/to/plan --warehouse /path/to/warehouse --kind base \
  --codec rot192-i8i4 --rotation /path/to/codec_params.bin \
  --vector-encoding rot-head-source-norm-v1 \
  --out /path/to/new-release --verify
```

`assemble` binds `store.vector_normalization="rot-head-source-norm-v1"` into the
release, segment and ledger identity. It records the same versioned algorithm in
`release.vector_encoding` for G8 replay. The planner may omit the policy, as it
omits the final codec epoch; a contradictory explicit declaration is refused.
A delta needs the explicit same flag. A different policy cannot reuse its ledger,
even when codec parameter bytes are identical. The absence of the optional store
field preserves legacy serialized JSON, identity digests and package digests.

The policy first uses the unchanged codec encoder. It preserves all codes and
parameters, and the original **tail-only** clipping count. It rotates the source
in f64, rounds each rotated component to f32 and sums its energy in f64. Head and
tail energies use the existing decoder's f32 primitives. Only the existing
per-vector head scale is multiplied by the f32 square-root correction. Zero,
non-finite or infeasible remaining/head energy fails the build; there is no
code/range change or fallback policy.

The frozen codec parameter SHA256 is:
`7e38a5b60f15acb23ba3ce695fc3c2eeeafa1c35d643efed82fdd6679a968225`.
Its legacy registry name `rot192-i8i4` is not its dimension declaration: these
parameters contain 256 input/output dimensions, 128 head i8 and 128 tail i4.

`VectorSink::push_encoded_counted` carries actual clipping into
`WrittenSegment`. Rejected writes do not increment it. G1 independently replays
the same strategy over the warehouse and divides by `slots * tail_components`.
G8 assembles the same policy again. Decoder and SIMD scan code are unchanged.
No gate thresholds are relaxed.

## Local verification

```sh
cargo test --lib --offline
cargo test --tests --offline --features mock-embedding
```

The small codec golden is committed under `tests/data/daas_codec`. Its document
indices and provenance are recorded beside it. The complete frozen 12,757-document
research fixture can also be checked **read-only**, without GPU or model inference:

```sh
DAAS_NATIVE_FIXTURE_DIR=/path/to/daas_review_v1/native_codec \
  cargo test --lib --offline all_retained_daas_native_frames -- --ignored --nocapture
```

This compares every code byte and decoded vector to the retained research frames,
and requires the original clipping totals 35 (8,924 old documents) and 20 (3,833
new documents). Scale/decoded parity allows only documented float32 rounding
between Python division and native decoder multiplication, not a change of codes.

A full-library build still must pass all build and plugin gates on its actual
new index, with a new model/index identity. The research DEV result is not a blind
language benchmark or proof of Intel 8th-generation / 8GB search latency.
