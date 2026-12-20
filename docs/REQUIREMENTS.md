# Requirements for vector search on devices

These are binding for every change to vector search, its index, its updates and its
builds. A design that misses one is not done, however well it does on the others.

## The requirements

1. **A simple, tried-and-tested library.** FAISS's built-in features only: no custom
   rebalancing, no from-scratch index or search code. A small patch to the library only
   when truly needed.
2. **Small incremental updates only.** Devices download small deltas (and the small
   retrain update below); they never download the whole index again.
3. **No degradation over time.** Precision holds across deltas, deletes and drift; list
   imbalance is fixed by the server's retrain update, not left to grow.
4. **About today's SQ8 size, with high precision.** Small clipping of the value ranges is
   acceptable.
5. **Search unnoticeable on low-end devices.** Not a 1 ms target; a cold first search may
   be a little slower.
6. **Every platform the app ships on:** Windows, macOS, Linux, Android and iOS.
7. **In step with the library, on its own.** `seforim.db` book ids, line ids and line
   positions all change between library versions: after a library update every vector must
   still map to the right line, semantic deltas must stay small, and a removed or
   renumbered line must never come back as a stale result. Semantic updates must not depend
   on the library's delta files: this repository ships its own updates, from `seforim.db`
   and its own artifacts alone. Reusing the library delta's ideas, or shipping beside it,
   is fine.
8. **Self-contained.** Semantic search depends only on `seforim.db`, not on the lexical
   (Tantivy) search: the corpus and the display text come from `seforim.db`, vectors are
   keyed on something that survives library updates, and hybrid results are merged only
   through a shared stable key. The repository must be usable on its own by anyone who
   uses `seforim.db`.
9. **A retrain that never strains the device.** Installing the retrain update on a device
   uses at most a few hundred MB of memory, measured as the real peak resident set (file
   pages mapped in counted, not only allocations), and must not strain the device's
   resources in any other way. Parallel threads are fine when they help.

## How we work

- Use proven, ready-made solutions and established practice. Base a design on how mature
  libraries solve the problem, not on what the existing code happens to do.
- Verify properly: measure on real data, on every platform and configuration a claim
  covers. No unchecked shortcuts.
- No from-scratch components where a library provides one.

## The chosen design

- FAISS `IndexIVFScalarQuantizer`, 4096 lists, SQ8, inner product, `by_residual = False`:
  codes are the vectors themselves, so a list only picks which codes a search reads.
- Centroids and SQ8 ranges are trained once, on the server
  ([tools/ivf/README.md](../tools/ivf/README.md)).
- Every delta is encoded on its base's centroids and ranges (`build_ivf.py --base-index`).
- Devices install a segment and its index atomically (`install_package_with_ivf`), and
  merge by copying codes (compaction carries the indexes over).
- When lists grow unbalanced, the server retrains the centroids with FAISS's k-means,
  keeps the SQ8 ranges, and ships the new centroids and each slot's list; devices move
  their codes without re-encoding them, segment by segment, by an external sort in a fixed
  memory budget (`tools/ivf/retrain_ivf.py`, `install_ivf_retrain`).

Fuller documentation: [ARTIFACT_CONTRACT.md](ARTIFACT_CONTRACT.md),
[VECTOR_BUILD.md](VECTOR_BUILD.md), [tools/ivf/README.md](../tools/ivf/README.md),
[tools/faiss/README.md](../tools/faiss/README.md).
