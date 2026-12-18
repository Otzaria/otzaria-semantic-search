# `tools/faiss/` — the static FAISS behind feature `faiss-ivf`

`semantic::ivf::faiss` links FAISS statically. Nothing of FAISS is in this repository:
`build_faiss.sh` compiles the published sources, unchanged, from a pinned tag whose
commit it verifies, and installs them into a prefix outside the tree. `build.rs` links
that prefix when, and only when, the feature is on.

```sh
tools/faiss/build_faiss.sh --prefix ~/opt/faiss-1.16.1          # clones into <prefix>.work
tools/faiss/build_faiss.sh --prefix DIR --src path/to/faiss     # an existing checkout
OTZARIA_FAISS_DIR=~/opt/faiss-1.16.1 cargo test --features faiss-ivf
```

| Pin | Tag | Commit |
|---|---|---|
| FAISS | `v1.16.1` | `44f29b1cbd60a48af764a37d2eacf3fbe3bd004f` |
| OpenBLAS (Linux) | `v0.3.30` | `993fad6aebbce34a97d3f8c34d6d79d35b64cc48` |

FAISS is built with the C API, without GPU, Metal, MKL, Python, tests or extras, and with
`FAISS_OPT_LEVEL=generic`: no AVX2 compiled in, so the binary runs on any x86-64 the rest of
the crate runs on. The prefix gets `lib/libfaiss.a`, `lib/libfaiss_c.a`, the headers and
`FAISS_VERSION`.

## Platforms

* **macOS arm64** (tested). BLAS/LAPACK: Accelerate. OpenMP: Homebrew `libomp`
  (`brew install libomp`; `LIBOMP_PREFIX` overrides), whose `libomp.a` is copied into the
  prefix and linked statically, so the binary needs no OpenMP dylib. If `ld` reports
  "unknown architecture" in the SDK's `.tbd` files, the default SDK is broken on that host:
  point `SDKROOT` at another, e.g.
  `SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk`.
* **Linux x86-64** (the CI job `faiss-ivf`). OpenBLAS from its pinned tag, static and serial
  (`NOFORTRAN=1 C_LAPACK=1 NO_SHARED=1 USE_THREAD=0 DYNAMIC_ARCH=1`), installed into the same
  prefix. OpenMP: the compiler's `libgomp`, linked dynamically.
* **Android arm64** — TODO in the script; proven by hand with NDK r27: OpenBLAS
  `TARGET=ARMV8 NOFORTRAN=1 C_LAPACK=1 NO_SHARED=1 USE_THREAD=0`, the NDK's `libomp.a`
  (`-fopenmp -static-openmp`; `OTZARIA_FAISS_OPENMP=static=omp`), and stubs that abort for
  the LAPACK routines `C_LAPACK` leaves out and FAISS references but this crate never
  reaches: `dgesvd_`, `dgetri_`, `dsyev_`, `sgelsd_`, `sgeqrf_`, `sgesvd_`, `sgetri_`,
  `sorgqr_`.
* **Windows, iOS** — not done.

## Linking (`build.rs`)

`OTZARIA_FAISS_DIR` is the prefix; the build panics, naming the script, if it is unset or
the libraries are missing. It links `faiss_c`, `faiss`, OpenMP (the prefix's `libomp.a`
if there is one, else `gomp` on Linux and `omp` elsewhere; `OTZARIA_FAISS_OPENMP`, as
`static=…` or `dylib=…`, overrides), the C++ runtime, and BLAS (`Accelerate` on Apple,
the prefix's `libopenblas.a` on Linux and Android).

## The real-data check

`ivf_reference.py` writes Python FAISS's answers for a real index (same FAISS version, one
query per call, as the crate searches), and the ignored test
`semantic::ivf::faiss::tests::the_real_index_answers_as_python_faiss` compares the crate
with them; its doc comment lists the environment variables. Keep the JSON outside the
repository.
