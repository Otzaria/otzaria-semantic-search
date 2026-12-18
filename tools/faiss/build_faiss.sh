#!/usr/bin/env bash
# Builds FAISS as static libraries (libfaiss.a, libfaiss_c.a) into a prefix outside the
# repository, for `cargo build --features faiss-ivf` with OTZARIA_FAISS_DIR=<prefix>.
# FAISS is compiled as published, from a pinned tag whose commit is verified; nothing of
# it is vendored. See tools/faiss/README.md.
#
#   tools/faiss/build_faiss.sh --prefix DIR [--src DIR] [--work DIR] [--jobs N]
#
# --src   an existing FAISS checkout (skips the clone; must be at the pinned commit)
# --work  scratch directory for clones and build trees (default: <prefix>.work)
set -euo pipefail

FAISS_TAG=v1.16.1
FAISS_SHA=44f29b1cbd60a48af764a37d2eacf3fbe3bd004f
FAISS_URL=https://github.com/facebookresearch/faiss.git

# Linux only: BLAS and LAPACK, built single-threaded (FAISS parallelises with OpenMP).
OPENBLAS_TAG=v0.3.30
OPENBLAS_SHA=993fad6aebbce34a97d3f8c34d6d79d35b64cc48
OPENBLAS_URL=https://github.com/OpenMathLib/OpenBLAS.git

prefix="" src="" work="" jobs=""
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) prefix="$2"; shift 2 ;;
    --src) src="$2"; shift 2 ;;
    --work) work="$2"; shift 2 ;;
    --jobs) jobs="$2"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$prefix" ] || { echo "--prefix is required" >&2; exit 2; }
mkdir -p "$prefix"
prefix="$(cd "$prefix" && pwd)"
work="${work:-$prefix.work}"
mkdir -p "$work"
work="$(cd "$work" && pwd)"
if [ -z "$jobs" ]; then
  jobs="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
fi

# Clones $3 at tag $2 into $1 unless $1 exists, then insists on commit $4.
checkout() {
  local dir="$1" tag="$2" url="$3" sha="$4"
  if [ ! -d "$dir/.git" ]; then
    git clone --quiet --depth 1 --branch "$tag" "$url" "$dir"
  fi
  local head
  head="$(git -C "$dir" rev-parse HEAD)"
  if [ "$head" != "$sha" ]; then
    echo "$dir is at $head, expected $tag = $sha" >&2
    exit 1
  fi
  if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]; then
    echo "$dir has local modifications; refusing to build it" >&2
    exit 1
  fi
}

src="${src:-$work/faiss}"
checkout "$src" "$FAISS_TAG" "$FAISS_URL" "$FAISS_SHA"
src="$(cd "$src" && pwd)"

cmake_args=(
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_INSTALL_PREFIX="$prefix"
  -DCMAKE_INSTALL_LIBDIR=lib
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  -DBUILD_SHARED_LIBS=OFF
  -DBUILD_TESTING=OFF
  -DFAISS_ENABLE_C_API=ON
  -DFAISS_ENABLE_GPU=OFF
  -DFAISS_ENABLE_METAL=OFF
  -DFAISS_ENABLE_MKL=OFF
  -DFAISS_ENABLE_PYTHON=OFF
  -DFAISS_ENABLE_EXTRAS=OFF
  # No AVX2 baked in: the binary must run on every CPU the rest of the crate does.
  -DFAISS_OPT_LEVEL=generic
)

os="$(uname -s)"
case "$os" in
  Darwin)
    # Apple clang has no OpenMP runtime: Homebrew's libomp, statically if it can.
    libomp="${LIBOMP_PREFIX:-$(brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)}"
    [ -f "$libomp/include/omp.h" ] || { echo "libomp not found at $libomp (brew install libomp)" >&2; exit 1; }
    omp_lib="$libomp/lib/libomp.a"
    [ -f "$omp_lib" ] || omp_lib="$libomp/lib/libomp.dylib"
    cmake_args+=(
      -DBLA_VENDOR=Apple
      "-DOpenMP_CXX_FLAGS=-Xpreprocessor -fopenmp -I$libomp/include"
      -DOpenMP_CXX_LIB_NAMES=omp
      "-DOpenMP_C_FLAGS=-Xpreprocessor -fopenmp -I$libomp/include"
      -DOpenMP_C_LIB_NAMES=omp
      -DOpenMP_omp_LIBRARY="$omp_lib"
    )
    ;;
  Linux)
    blas="$prefix/lib/libopenblas.a"
    if [ ! -f "$blas" ]; then
      checkout "$work/openblas" "$OPENBLAS_TAG" "$OPENBLAS_URL" "$OPENBLAS_SHA"
      # LAPACK in C (no Fortran), static, serial. DYNAMIC_ARCH: kernels for every CPU
      # generation, picked at run time.
      blas_flags=(NOFORTRAN=1 C_LAPACK=1 NO_SHARED=1 USE_THREAD=0 USE_OPENMP=0 DYNAMIC_ARCH=1)
      { make -C "$work/openblas" -j"$jobs" "${blas_flags[@]}" libs netlib &&
        make -C "$work/openblas" "${blas_flags[@]}" PREFIX="$prefix" install; } \
        >"$work/openblas.log" 2>&1 || { tail -40 "$work/openblas.log" >&2; exit 1; }
    fi
    cmake_args+=(-DBLAS_LIBRARIES="$blas" -DLAPACK_LIBRARIES="$blas")
    ;;
  *)
    echo "unsupported host: $os (Android: see tools/faiss/README.md)" >&2
    exit 1
    ;;
esac

build="$work/faiss-build-$(uname -m)"
cmake -S "$src" -B "$build" -G "${CMAKE_GENERATOR:-Unix Makefiles}" "${cmake_args[@]}"
cmake --build "$build" --target faiss faiss_c -j "$jobs"
cmake --install "$build"

if [ "$os" = Darwin ] && [ "${omp_lib##*.}" = a ]; then
  # build.rs links the prefix alone, so the OpenMP runtime travels with it.
  install -m 644 "$omp_lib" "$prefix/lib/libomp.a"
fi

for lib in libfaiss.a libfaiss_c.a; do
  [ -f "$prefix/lib/$lib" ] || { echo "missing $prefix/lib/$lib after install" >&2; exit 1; }
done
printf '%s %s\n' "$FAISS_TAG" "$FAISS_SHA" >"$prefix/FAISS_VERSION"
echo "FAISS $FAISS_TAG installed in $prefix"
echo "build with: OTZARIA_FAISS_DIR=$prefix cargo build --features faiss-ivf"
