# Optional build-side i8 encoding

`assemble --vector-encoding i8-angular-norm-v1` chooses the highest-cosine integer direction from nine unclipped grids (the legacy scale times 1.000 through 1.008, step0.001), then stores a per-vector scale that preserves the source vector norm. `i8-norm-v1` retains the legacy integer codes and only preserves the source norm.

`i8-angular-refine-v1` includes those same nine grids in 33 unclipped grids from 1.000 through 1.016 (step 0.0005), then performs at most two deterministic integer-coordinate sweeps. Each coordinate checks the floor and ceiling of the continuous cosine optimum within the existing [-127,127] integer range; a change is retained only when source-vector cosine strictly increases. It fits the source norm after refinement. G5 checks the declared encoder and the same cosine floors. No query, retrieval result or relevance label is an input to encoding. This does not certify G6: the earlier angular-norm full build reached recall@50 0.9898 and was correctly rejected at the unchanged 0.99 floor.

Neither strategy changes the model, tokenizer, dimension, codec ID, codec parameters, vector layout, index size, query path or decoder. The same `i8-sym-vec` codes plus per-vector floating scale are read by existing consumers. Encoding uses only the source vector, with no query or relevance-label input. The legacy max/127 encoder remains the default and byte-identical without an explicit option.

The release's optional `vectorEncoding` field records the versioned strategy. G5 checks every stored code and scale against that exact encoder and retains the same cosine floors. G8 replays the strategy and compares bit-identical package, segment, ledger and manifest outputs. Unknown strategies/settings and use with another codec are refused by the builder/verifier. Existing runtime readers need no encoder: they decode the stored codes and scale normally.

A changed encoding is a newly assembled base with new segment/package/file digests. Do not rewrite an accepted release or label the failed candidate as passed. Native full-index G3/G4/G6, unchanged recall floors, and consumer compatibility must pass before delivery. Smaller diagnostic subsets do not certify full-index quality or device performance.

The exact-reference batch helper is validation-only. It reuses a warehouse vector across queries while preserving the original floating accumulation, score/key tie order and top-k. Tests compare complete results (including zero-query ties and several thread/top-k counts) against the scalar implementation.
