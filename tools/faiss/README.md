# `tools/faiss/` — the static FAISS behind feature `faiss-ivf`

`semantic::ivf::faiss` links FAISS statically. Nothing of FAISS is in this repository:
`build_faiss.sh` compiles the published sources, unchanged, from a pinned tag whose
commit it verifies, and installs them into a prefix outside the tree. `build.rs` links
that prefix when, and only when, the feature is on.

```sh
tools/faiss/build_faiss.sh --prefix ~/opt/faiss-host                     # the host's target
tools/faiss/build_faiss.sh --prefix ~/opt/faiss-ios --target aarch64-apple-ios
tools/faiss/build_faiss.sh --prefix DIR --src path/to/faiss              # an existing checkout
OTZARIA_FAISS_DIR=~/opt/faiss-host cargo test --features faiss-ivf
OTZARIA_FAISS_DIR_aarch64_apple_ios=~/opt/faiss-ios cargo build --target aarch64-apple-ios --features faiss-ivf
```

`--target` takes the Rust target triple; sources and build trees go to `<prefix>.work`
(`--work` moves them), and only the prefix is needed afterwards.

| Pin | Tag | Commit | For |
|---|---|---|---|
| FAISS | `v1.16.1` | `44f29b1cbd60a48af764a37d2eacf3fbe3bd004f` | every target |
| OpenBLAS | `v0.3.30` | `993fad6aebbce34a97d3f8c34d6d79d35b64cc48` | Linux, Android, Windows |
| LLVM (`openmp/`, sparse) | `llvmorg-23.1.8` | `8bd1f7f0e77138b8a5a310dd1d74e74510aa32a3` | Apple |

FAISS is built with the C API, without GPU, Metal, MKL, Python, tests or extras. On
x86-64 Linux, macOS and Android it is built with `FAISS_OPT_LEVEL=dd`: its AVX2 and
AVX-512 kernels are compiled beside the generic ones and chosen by the CPU at run time.
SQ8 codes, scalar on a generic build, then score about ten times faster on an AVX2 CPU
(4.3 ms a search instead of 43 on the real library, two cores). That build assumes SSE4.2
and POPCNT, which every x86-64 CPU since 2009–2011 has. Windows keeps
`FAISS_OPT_LEVEL=generic`: built with MSVC, the dispatching library died of an illegal
instruction in SQ8 searches on a CPU without AVX-512 (FAISS 1.16.1, Visual Studio 2022).
Elsewhere it is generic too: nothing past the baseline (NEON on aarch64). The prefix gets `lib/` (FAISS, the C API, and the BLAS and
OpenMP runtime the target links), the headers, `FAISS_VERSION`, and `TARGET`, the triple
it was built for.

## Targets

The precompiled-binaries matrix of the plugin that ships the crate, plus where each was
checked (FAISS 1.16.1 on all of them).

| Target | BLAS / LAPACK | OpenMP | C++ runtime | Oldest OS | Checked |
|---|---|---|---|---|---|
| `aarch64-apple-darwin` | Accelerate | LLVM `libomp.a` | `libc++` | macOS 12.0 | all tests (macOS 26) |
| `x86_64-apple-darwin` | Accelerate | LLVM `libomp.a` | `libc++` | macOS 12.0 | all tests under Rosetta |
| `aarch64-apple-ios` | Accelerate | LLVM `libomp.a` | `libc++` | iOS 15.0 | test binaries link |
| `aarch64-apple-ios-sim` | Accelerate | LLVM `libomp.a` | `libc++` | iOS 15.0 | test binaries link |
| `x86_64-apple-ios` | Accelerate | LLVM `libomp.a` | `libc++` | iOS 15.0 | test binaries link |
| `aarch64-linux-android` | OpenBLAS `ARMV8` | NDK `libomp.a` | `libc++_static` | API 24 | all tests, arm64 emulator (API 35) |
| `armv7-linux-androideabi` | OpenBLAS `ARMV7` | NDK `libomp.a` | `libc++_static` | API 24 | test binaries link |
| `x86_64-linux-android` | OpenBLAS `ATOM` | NDK `libomp.a` | `libc++_static` | API 24 | test binaries link |
| `i686-linux-android` | OpenBLAS `ATOM` | NDK `libomp.a` | `libc++_static` | API 24 | not built |
| `x86_64-unknown-linux-gnu` | OpenBLAS `DYNAMIC_ARCH` | `libgomp` (shared) | `libstdc++` | the build host's glibc | all tests (Ubuntu 24.04) |
| `aarch64-unknown-linux-gnu` | OpenBLAS `DYNAMIC_ARCH` | `libgomp` (shared) | `libstdc++` | the build host's glibc | not built |
| `x86_64-pc-windows-msvc` | OpenBLAS `GENERIC` | `vcomp140.dll` | MSVC (`/MD`) | Windows 10 | all tests (Windows 11, MSVC 19.44) |
| `aarch64-pc-windows-msvc` | OpenBLAS `GENERIC` | `vcomp140.dll` | MSVC (`/MD`) | Windows 10 | not built |

"All tests" is `cargo test --features faiss-ivf` (lib and integration tests) on that
platform. The oldest OS is what the libraries are compiled for: `MACOSX_DEPLOYMENT_TARGET`,
`IPHONEOS_DEPLOYMENT_TARGET` and `ANDROID_API` override 12.0, 15.0 and 24 — the app's own
floors (Flutter's `minSdkVersion` is 24). Build the Rust side for the same or a newer one.

### Apple

* BLAS and LAPACK are Accelerate, on macOS and iOS alike.
* OpenMP: Apple's clang has no runtime, so the script builds LLVM's `libomp.a` for the
  target from a sparse checkout of the pinned tag (`runtimes/` with
  `LLVM_ENABLE_RUNTIMES=openmp`), and the prefix carries it: the binary links it
  statically and needs no OpenMP dylib. Not 21.1.8, the last release with an
  `openmp-*.src.tar.xz`: its runtime aborts (`OMP: Error #13: Assertion failure at
  kmp_alloc.cpp(2520)`) as soon as test threads search in parallel; 23.1.8 does not.
  `LIBOMP_PREFIX=<dir with include/omp.h and lib/libomp.a>` uses another build instead.
* The script names `CMAKE_SYSTEM_PROCESSOR`: FAISS picks its SIMD code by it, and left to
  CMake it is the host's — an x86-64 build on an arm64 Mac would get NEON code.
* If `ld` reports "unknown architecture" in the SDK's `.tbd` files, the default SDK is
  broken on that host: point `SDKROOT` at another, e.g.
  `SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk` (iOS builds take
  their SDK from Xcode and ignore it).
* iOS ran nowhere: no simulator runtime is installed on the build Mac. The code is the
  macOS arm64 build's, compiled against the iOS SDK.

### Android

* Needs the NDK (`ANDROID_NDK_HOME`, `ANDROID_NDK_ROOT` or `ANDROID_NDK`; r27c checked),
  on a macOS or Linux host. FAISS goes through the NDK's CMake toolchain
  (`ANDROID_STL=c++_static`); OpenBLAS through its own Makefile with the NDK's clang
  (`NOFORTRAN=1 C_LAPACK=1 NO_SHARED=1 USE_THREAD=0`, which includes all of LAPACK,
  translated to C). Its kernels are one CPU's (`ARMV8`, `ARMV7`, `ATOM`), not
  `DYNAMIC_ARCH`: a search never reaches BLAS (below), so the smallest build wins.
* API 24, not 21: bionic declares `conj`/`conjf`, which the C LAPACK calls, from API 23.
* OpenMP is the NDK's `libomp.a`, copied into the prefix and linked statically.
* `armv7` and `x86_64` were linked but not run: the arm64 emulator on Apple silicon runs
  neither 32-bit ARM (the CPU has no AArch32) nor x86-64.

### Linux

OpenBLAS with `DYNAMIC_ARCH=1` (kernels for every x86-64 generation, picked at run time),
static and serial; OpenMP is the compiler's `libgomp`, linked dynamically. The plugin
builds its Linux binary in Debian bookworm so that it runs on that glibc and newer; build
the prefix there too.

### Windows

* Run the script in Git Bash (as `shell: bash` on GitHub's runners) with Visual Studio
  2022's C++ tools; CMake picks the Visual Studio generator (`-A x64` or `-A ARM64`), so
  no developer prompt is needed. CMake must be on `PATH` (Visual Studio ships one under
  `Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin`).
* BLAS: OpenBLAS from the same pinned source, compiled by MSVC as `TARGET=GENERIC`, its
  portable C kernels — MSVC cannot assemble OpenBLAS's optimised ones, which would need
  clang-cl (and LLVM's flang for nothing, since LAPACK comes translated to C). That is
  enough because a search does not touch BLAS: the coarse quantizer scores one query
  against the centroids with FAISS's own loop (`IndexFlatIP` goes to `sgemm` only when
  queries × dimension reach 128,000: 500 queries at once at dimension 256) and the SQ8
  lists are scanned by FAISS's code. BLAS serves training
  and batched search, which the crate does only in tests. The alternatives were worse: the
  official prebuilt release is a DLL to ship (its static `.a` is MinGW's), and a hand-made
  minimal BLAS would be code of our own.
* OpenMP is MSVC's: `/openmp` makes every FAISS object name `vcomp.lib`, so the binary
  imports **`VCOMP140.DLL`**, part of the Visual C++ redistributable. The app bundles that
  redistributable's DLLs beside `otzaria.exe` (`installer/vcredist/<arch>`); `vcomp140.dll`
  (from the redistributable's `Microsoft.VC143.OpenMP` folder) has to join them, or the
  plugin's DLL — lexical search included — will not load on a machine without the
  redistributable.
* `FAISS_MAIN_LIB` is defined for the C API too. FAISS marks its globals
  `__declspec(dllimport)` outside its own target, so a static C API would import what is
  linked beside it, and every binary would warn `LNK4217`. FAISS's own objects export
  those globals all the same (`dllexport`): a binary that links FAISS exports 57 FAISS
  symbols (statistics and tuning knobs). Harmless; removing them would mean patching FAISS.
* Paths: FAISS opens files with `fopen` and `CreateFileA`, which read the path in the ANSI
  code page. `semantic::ivf::faiss` passes it in that code page when every character has
  an exact equivalent there (a Hebrew Windows is code page 1255), or the UTF-8 bytes when
  the process's code page is UTF-8, and otherwise the path's 8.3 short name.
* FAISS's C API returns its error message from a copy of the exception that MSVC has
  already freed, so on MSVC the crate reports FAISS failures without it.

## Sizes and build times

Measured on 2026-12-18 from fresh clones: Apple and Android on an M-series Mac (5 jobs,
two builds at a time, so the times are loose), Windows on an i7-14700 (20 jobs), Linux in
WSL on the same PC. "Added" is what
FAISS adds to a stripped release binary that opens an index and searches it with a
selector (`FaissIvf::open`, `coarse`, `search`), against the same binary reading the
index's layout without FAISS.

| Target | Build | `faiss` | `faiss_c` | BLAS | `omp` | Added |
|---|---|---|---|---|---|---|
| `aarch64-apple-darwin` | 151 s | 19.7 MB | 0.34 MB | Accelerate | 0.86 MB | 6.95 MB |
| `x86_64-apple-darwin` | 74 s | 15.4 MB | 0.36 MB | Accelerate | 0.96 MB | 7.00 MB |
| `aarch64-apple-ios` | 328 s | 19.3 MB | 0.34 MB | Accelerate | 0.87 MB | 6.62 MB |
| `aarch64-apple-ios-sim` | 152 s | 19.7 MB | 0.34 MB | Accelerate | 0.86 MB | 6.93 MB |
| `x86_64-apple-ios` | 80 s | 14.9 MB | 0.32 MB | Accelerate | 0.88 MB | 7.06 MB |
| `aarch64-linux-android` | 201 s | 221 MB | 4.5 MB | 23.5 MB | 2.1 MB | 8.31 MB |
| `armv7-linux-androideabi` | 255 s | 118 MB | 3.2 MB | 18.2 MB | 1.5 MB | 6.56 MB |
| `x86_64-linux-android` | 249 s | 155 MB | 4.3 MB | 28.5 MB | 1.9 MB | 9.32 MB |
| `x86_64-unknown-linux-gnu` | 873 s | 19.0 MB | 0.77 MB | 63.9 MB | shared | not measured |
| `x86_64-pc-windows-msvc` | 533 s | 49.6 MB | 1.5 MB | 60.9 MB | DLL | 6.06 MB |

The Android archives carry the NDK's default `-g`; stripping the app removes it.

## Linking (`build.rs`)

The prefix is `OTZARIA_FAISS_DIR_<triple>` (dashes or underscores, for builds that
cross-compile several targets in one environment), else `OTZARIA_FAISS_DIR`; the build
panics, naming the script, if neither is set, if the libraries are missing, or if the
prefix's `TARGET` names another target. It links `faiss_c` and `faiss`, then:

* OpenMP: the prefix's `libomp.a` if there is one (Apple, Android), `gomp` on Linux,
  nothing on MSVC (the objects name `vcomp`); `OTZARIA_FAISS_OPENMP`, as `static=…` or
  `dylib=…`, overrides;
* BLAS: `Accelerate` on Apple, the prefix's OpenBLAS elsewhere;
* the C++ runtime: `c++` on Apple, `libc++_static` and `libc++abi` (from the NDK's sysroot)
  on Android, `stdc++` on Linux, MSVC's own by its objects' directives.

## The real-data check

`ivf_reference.py` writes Python FAISS's answers for a real index (same FAISS version, one
query per call, as the crate searches), and the ignored test
`semantic::ivf::faiss::tests::the_real_index_answers_as_python_faiss` compares the crate
with them; its doc comment lists the environment variables. Keep the JSON outside the
repository.
