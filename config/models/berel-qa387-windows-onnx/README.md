# BEREL-QA387, independent native 768D family

Published prerelease: `model-berel-qa387-int8-v1` in Otzaria/otzaria-semantic-search.
Deploy the INT8 query graph `model.onnx` (192,653,137 bytes), not the larger
`document.fp32.onnx` asset. The latter is the unchanged FP32 reference used for
GPU passage generation and precision verification, not an additional search model.

Single encoder: Dicta BEREL 3.0, QA387 checkpoint. No Pardes weights or teacher
scores were used in training. Keep the base card, notice and Apache 2.0 license.

- Native tokenizer SHA-256: `ad4573ad3076ecb58509d044a79578d05fa695f7ef32fcb287327e3586bff94b`.
- Query: BEREL cleaner, then `query: `, 128 tokens including special tokens.
- Passage: BEREL cleaner, no prefix, 512 tokens including special tokens.
- Masked mean pooling and L2 normalization, 768 floating point outputs.
- Text recipe 5 and normalization 3. Old recipe versions are unchanged.
- Chunking 3: complete overlapping 512-character windows, 128-character overlap;
  short lines borrow nearby context. More than 255 windows is an explicit error.
- Corpus: every eligible line in the selected stored library index, with its DB
provenance checked; no sample filter. This recipe does not claim a separate
  notes projection that the source index does not contain.
- GPU FP32 reimplementation must pass CPU ONNX parity on at least 1,000 texts
  before a shard is committed. Completed atomic shards and the warehouse are kept.

The 768D family is incompatible with previous 256D/384D indexes. Generate a fresh
index; never relabel old vectors. The published vector base is
`vectors-berel-qa387-windows-v41-20261126162443` in Otzaria/SeforimLibrary,
with the `i8-norm-v1` encoding. Both releases are prereleases.
No app default is changed. Full-library relevance and Windows 8GB/Intel 8th-gen
latency remain to be measured; exposed DEV results are not a blind TEST result.
