# Daas unmatched-tag normalization

The frozen normalization-4 recipe is unchanged. After an opening `<` has no
closing `>` anywhere in the remaining text, no later opener can match either.
The cleaner now copies that suffix once and stops searching it. Previously every
opener searched the same suffix again, taking quadratic time. Successful matches
and `<>` retain their published Python regex semantics.

The tag scan now visits disjoint consumed prefixes and at most one unmatched
suffix. Normalization, output, recipe identity and vector keys remain unchanged;
there is no new length cap or truncation. Existing cancellation checkpoints around
query embedding are unchanged. Normalization itself has no cancellation token.

## Compatibility checks

- Existing frozen Python goldens, a 1 MiB unmatched-opener regression, and an
  exhaustive/seeded compatibility digest all pass. The digest covers 102,656
  inputs, independently generated with Python regex and Unicode 16.0.0 NFKC.
- `python3 tests/data/daas_clean_parity.py` regenerates the digest without calling
  the Rust implementation. The Rust test recreates the same corpus and hashes
  length-framed UTF-8 outputs.
- The public `query_input` path preserves a 1 MiB unmatched suffix, applies the
  published query prefix, keeps `<>`, and rejects text cleaned to empty.
- The mock library and integration test executables passed 792 tests, with two
  intentional ignores, including existing cancellation and v41 identity tests.
  `cargo test --all-targets` then entered the unrelated historical vector-search
  benchmark; that unoptimized benchmark was stopped after all tests completed.
  Use `cargo test --locked --features mock-embedding --lib --tests --examples`
  to run tests without that benchmark.

Two older test fixtures also require `vector_normalization: None` after the
preceding StoreIdentity field addition. This preserves their legacy identity and
allows the integration tests to compile; it changes no production policy.

## Release scaling benchmark

Run `cargo bench --locked --bench daas_clean`. Both the exact 343bdde baseline and
the production cleaner source are compiled in the same benchmark crate with the
same optimization and inlining opportunities. Outputs are compared first.
For ordinary inputs the reported duration is the median of nine rounds with
alternating execution order. Large quadratic cases run once each. There are no
wall-clock assertions in unit tests.

One arm64 macOS run with rustc 1.97.1 produced these milliseconds:

| Input | UTF-8 bytes | Previous | Linear fix |
| --- | ---: | ---: | ---: |
| Unclosed `<` | 10,000 | 1.504 | 0.109 |
| Unclosed `<` | 40,000 | 22.744 | 0.372 |
| Unclosed `<` | 160,000 | 606.518 | 1.570 |
| Unclosed `<` | 640,000 | 9,839.101 | 7.359 |
| Normal Hebrew/HTML/marks | 648 | 0.0103 | 0.0093 |
| Repeated literal `<>` | 600,000 | 10.855 | 13.615 |

The unmatched case improves about 1,337 times at 640,000 bytes and its new cost
scales with input size. Constant-factor differences on other inputs vary between
runs under concurrent work; rerun `-- --ordinary-only` to compare those cheaply.
These measurements establish the removed quadratic slope, not a universal speedup
for every input.

## Query-path compatibility

The coordinator passes raw queries to normalization 4. Its legacy Hebrew
pre-cleaner still supplies ranking features and recipes 1/2, but must not run
before Daas: `<\u05b0>הלכה` must lose the tag, rather than become the literal
`<>הלכה`. Search, split search, query embedding and token counts use the same
choice. The recipe and query prefix are applied exactly once, including when
NFKC itself introduces angle brackets after the HTML pass.

Daas embedding cache entries use the raw query. Repeating an identical query
reuses its vector; different raw strings that clean to the same model input may
occupy separate entries within the existing capacity. Legacy keys are unchanged.
The query model/recipe is fixed for a coordinator's lifetime; reloading vectors
does not replace it. Result-cache keys remain based on the raw query and vector
generation. Cancelled searches still publish neither embeddings nor results.

The separate ANN crate needs its own legacy identity initializer and lockfile
update. The main CI now compiles it with `--locked` on Linux, without running the
observational ANN benchmark matrix for unrelated source changes.
