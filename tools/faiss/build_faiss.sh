#!/usr/bin/env bash
# Builds FAISS as static libraries (faiss, faiss_c) into a prefix outside the repository,
# for `cargo build --features faiss-ivf` with OTZARIA_FAISS_DIR=<prefix>. FAISS and what
# it needs (OpenBLAS, LLVM's OpenMP runtime) are compiled as published, from pinned tags
# whose commits or checksums are verified; nothing of them is vendored. See
# tools/faiss/README.md.
#
#   tools/faiss/build_faiss.sh --prefix DIR [--target TRIPLE] [--src DIR] [--work DIR] [--jobs N]
#
# --target  a Rust target triple (default: the host's); see the README for the list
# --src     an existing FAISS checkout (skips the clone; must be at the pinned commit)
# --work    scratch directory for sources and build trees (default: <prefix>.work)
set -euo pipefail

FAISS_TAG=v1.16.1
FAISS_SHA=44f29b1cbd60a48af764a37d2eacf3fbe3bd004f
FAISS_URL=https://github.com/facebookresearch/faiss.git

# Everywhere but Apple: BLAS and LAPACK, serial (FAISS parallelises with OpenMP).
OPENBLAS_TAG=v0.3.30
OPENBLAS_SHA=993fad6aebbce34a97d3f8c34d6d79d35b64cc48
OPENBLAS_URL=https://github.com/OpenMathLib/OpenBLAS.git

# Apple: LLVM's OpenMP runtime, which Apple's clang does not ship. (21.1.8's aborts in
# __kmp_free when several threads search at once.)
LLVM_TAG=llvmorg-23.1.8
LLVM_SHA=8bd1f7f0e77138b8a5a310dd1d74e74510aa32a3
LLVM_URL=https://github.com/llvm/llvm-project.git

# Oldest OS each library is built for; the environment variables override, as for rustc.
MACOS_MIN="${MACOSX_DEPLOYMENT_TARGET:-12.0}"
IOS_MIN="${IPHONEOS_DEPLOYMENT_TARGET:-15.0}"
ANDROID_API="${ANDROID_API:-24}"

prefix="" target="" src="" work="" jobs=""
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) prefix="$2"; shift 2 ;;
    --target) target="$2"; shift 2 ;;
    --src) src="$2"; shift 2 ;;
    --work) work="$2"; shift 2 ;;
    --jobs) jobs="$2"; shift 2 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$prefix" ] || { echo "--prefix is required" >&2; exit 2; }

die() { echo "$*" >&2; exit 1; }

case "$(uname -s)" in
  Darwin) host_os=macos ;;
  Linux) host_os=linux ;;
  MINGW*|MSYS*|CYGWIN*) host_os=windows ;;
  *) die "unsupported host: $(uname -s)" ;;
esac
case "$(uname -m)" in
  arm64|aarch64) host_arch=aarch64 ;;
  x86_64|amd64) host_arch=x86_64 ;;
  *) die "unsupported host architecture: $(uname -m)" ;;
esac
if [ "$host_os" = windows ] && [ "${PROCESSOR_ARCHITECTURE:-}" = ARM64 ]; then
  host_arch=aarch64
fi
if [ -z "$target" ]; then
  case "$host_os" in
    macos) target="$host_arch-apple-darwin" ;;
    linux) target="$host_arch-unknown-linux-gnu" ;;
    windows) target="$host_arch-pc-windows-msvc" ;;
  esac
fi

case "$target" in
  aarch64-apple-darwin | x86_64-apple-darwin | aarch64-apple-ios | aarch64-apple-ios-sim | x86_64-apple-ios)
    [ "$host_os" = macos ] || die "$target builds on macOS only"
    family=apple ;;
  aarch64-linux-android | armv7-linux-androideabi | x86_64-linux-android | i686-linux-android)
    [ "$host_os" != windows ] || die "$target builds on macOS or Linux"
    family=android ;;
  x86_64-unknown-linux-gnu | aarch64-unknown-linux-gnu)
    [ "$host_os" = linux ] && [ "${target%%-*}" = "$host_arch" ] ||
      die "$target builds on a $target host only"
    family=linux ;;
  x86_64-pc-windows-msvc | aarch64-pc-windows-msvc)
    [ "$host_os" = windows ] || die "$target builds on Windows only (Git Bash, Visual Studio)"
    family=windows ;;
  *) die "unsupported target: $target (see tools/faiss/README.md)" ;;
esac

mkdir -p "$prefix"
prefix="$(cd "$prefix" && pwd)"
work="${work:-$prefix.work}"
mkdir -p "$work"
work="$(cd "$work" && pwd)"
if [ -z "$jobs" ]; then
  jobs="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo "${NUMBER_OF_PROCESSORS:-4}")"
fi

# CMake on Windows is a native program: it wants C:/… rather than Git Bash's /c/….
native() {
  if [ "$host_os" = windows ]; then cygpath -m "$1"; else printf '%s' "$1"; fi
}

# Runs "$@" with its output in $work/$1.log, printing the tail if it fails.
logged() {
  local name="$1"; shift
  "$@" >"$work/$name.log" 2>&1 || {
    grep -n -m 20 -E 'Error [0-9]|error:|\*\*\*' "$work/$name.log" >&2
    tail -60 "$work/$name.log" >&2
    die "$name failed; log: $work/$name.log"
  }
}

# Clones $3 at tag $2 into $1 unless $1 exists, then insists on commit $4. Further
# arguments make the checkout sparse, to those directories.
checkout() {
  local dir="$1" tag="$2" url="$3" sha="$4"
  shift 4
  if [ ! -d "$dir/.git" ]; then
    local name
    name="clone-$(basename "$dir")"
    if [ $# -gt 0 ]; then
      logged "$name" git -c advice.detachedHead=false clone --quiet --depth 1 \
        --filter=blob:none --sparse --branch "$tag" "$url" "$dir"
      logged "$name-sparse" git -C "$dir" sparse-checkout set "$@"
    else
      logged "$name" git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$tag" "$url" "$dir"
    fi
  fi
  local head
  head="$(git -C "$dir" rev-parse HEAD)"
  [ "$head" = "$sha" ] || die "$dir is at $head, expected $tag = $sha"
  [ -z "$(git -C "$dir" status --porcelain --untracked-files=no)" ] ||
    die "$dir has local modifications; refusing to build it"
}

src="${src:-$work/faiss}"
checkout "$src" "$FAISS_TAG" "$FAISS_URL" "$FAISS_SHA"
src="$(cd "$src" && pwd)"

# The binary must run on every CPU the rest of the crate does. On x86-64 FAISS's dynamic
# dispatch compiles its AVX2 and AVX-512 kernels beside the generic ones and picks by the
# CPU at run time; elsewhere nothing is baked in past the baseline (NEON on aarch64). Not
# with MSVC: built so, SQ8 searches die of an illegal instruction on a CPU without AVX-512.
opt_level=generic
[ "${target%%-*}" = x86_64 ] && [ "$host_os" != windows ] && opt_level=dd

cmake_args=(
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_INSTALL_PREFIX="$(native "$prefix")"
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
  -DFAISS_OPT_LEVEL="$opt_level"
)
generator=()
[ "$host_os" = windows ] || generator=(-G "${CMAKE_GENERATOR:-Unix Makefiles}")

# Apple: the target's CMake settings, shared by libomp and FAISS.
apple_cmake() {
  local arch="${target%%-*}"
  [ "$arch" = aarch64 ] && arch=arm64
  case "$target" in
    # Named, not detected: FAISS picks its SIMD code by CMAKE_SYSTEM_PROCESSOR, which is
    # otherwise the host's.
    *-apple-darwin) echo "-DCMAKE_SYSTEM_NAME=Darwin -DCMAKE_OSX_SYSROOT=${SDKROOT:-macosx} -DCMAKE_OSX_DEPLOYMENT_TARGET=$MACOS_MIN" ;;
    aarch64-apple-ios) echo "-DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos -DCMAKE_OSX_DEPLOYMENT_TARGET=$IOS_MIN" ;;
    *) echo "-DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphonesimulator -DCMAKE_OSX_DEPLOYMENT_TARGET=$IOS_MIN" ;;
  esac
  echo "-DCMAKE_OSX_ARCHITECTURES=$arch -DCMAKE_SYSTEM_PROCESSOR=$arch"
}

# Apple: a static libomp.a for the target from LLVM's sources, or LIBOMP_PREFIX's
# (include/omp.h and lib/libomp.a, e.g. Homebrew's for the host).
apple_openmp() {
  local omp="$work/openmp-$target"
  if [ -n "${LIBOMP_PREFIX:-}" ]; then
    omp="$LIBOMP_PREFIX"
    [ -f "$omp/include/omp.h" ] && [ -f "$omp/lib/libomp.a" ] ||
      die "LIBOMP_PREFIX=$omp has no include/omp.h and lib/libomp.a"
  elif [ ! -f "$omp/lib/libomp.a" ]; then
    local llvm="$work/llvm-project"
    checkout "$llvm" "$LLVM_TAG" "$LLVM_URL" "$LLVM_SHA" openmp runtimes cmake llvm/cmake \
      third-party/unittest
    # shellcheck disable=SC2046 # apple_cmake prints separate arguments
    logged libomp-configure cmake -S "$llvm/runtimes" -B "$work/libomp-build-$target" \
      "${generator[@]}" -DLLVM_ENABLE_RUNTIMES=openmp -DLLVM_INCLUDE_TESTS=OFF \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$omp" $(apple_cmake) \
      -DLIBOMP_ENABLE_SHARED=OFF -DOPENMP_ENABLE_LIBOMPTARGET=OFF -DLIBOMP_OMPD_SUPPORT=OFF \
      -DLIBOMP_USE_HWLOC=OFF -DOPENMP_ENABLE_OMPT_TOOLS=OFF -DLIBOMP_OMPT_SUPPORT=OFF
    logged libomp-build cmake --build "$work/libomp-build-$target" --target install -j "$jobs"
  fi
  omp_include="$omp/include"
  omp_lib="$omp/lib/libomp.a"
}

# The Android NDK: ANDROID_NDK_HOME, ANDROID_NDK_ROOT or ANDROID_NDK.
android_ndk() {
  ndk="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-${ANDROID_NDK:-}}}"
  [ -f "$ndk/build/cmake/android.toolchain.cmake" ] ||
    die "set ANDROID_NDK_HOME to an Android NDK (r27 tested); got '$ndk'"
  ndk_bin="$(echo "$ndk"/toolchains/llvm/prebuilt/*/bin)"
  [ -d "$ndk_bin" ] || die "no prebuilt LLVM toolchain under $ndk"
  case "$target" in
    aarch64-linux-android) abi=arm64-v8a clang_target=aarch64-linux-android omp_arch=aarch64
      blas_target=(TARGET=ARMV8 BINARY=64) ;;
    armv7-linux-androideabi) abi=armeabi-v7a clang_target=armv7a-linux-androideabi omp_arch=arm
      blas_target=(TARGET=ARMV7 BINARY=32 ARM_SOFTFP_ABI=1) ;;
    x86_64-linux-android) abi=x86_64 clang_target=x86_64-linux-android omp_arch=x86_64
      blas_target=(TARGET=ATOM BINARY=64) ;;
    i686-linux-android) abi=x86 clang_target=i686-linux-android omp_arch=i386
      blas_target=(TARGET=ATOM BINARY=32) ;;
  esac
  omp_lib="$(echo "$ndk_bin"/../lib/clang/*/lib/linux/"$omp_arch"/libomp.a)"
  [ -f "$omp_lib" ] || die "the NDK has no libomp.a for $abi"
}

# OpenBLAS with make, in a tree of its own per target (it builds in place). LAPACK is
# the f2c translation (no Fortran); DYNAMIC_ARCH (Linux) carries kernels for every CPU
# generation and picks one at run time.
openblas_make() {
  local tree="$work/openblas-$target"
  checkout "$tree" "$OPENBLAS_TAG" "$OPENBLAS_URL" "$OPENBLAS_SHA"
  local flags=(NOFORTRAN=1 C_LAPACK=1 NO_SHARED=1 USE_THREAD=0 USE_OPENMP=0 "$@")
  # Whatever an earlier run left was built with other settings, maybe another compiler.
  logged openblas-clean make -C "$tree" clean
  # One target a run: `libs netlib` in one parallel make races on ubuntu-latest.
  logged openblas-libs make -C "$tree" -j"$jobs" "${flags[@]}" libs
  logged openblas-netlib make -C "$tree" -j"$jobs" "${flags[@]}" netlib
  logged openblas-install make -C "$tree" "${flags[@]}" PREFIX="$prefix" install
}

# OpenBLAS with CMake and MSVC. MSVC cannot assemble OpenBLAS's kernels, so this is its
# portable C build (TARGET=GENERIC); see the README for why that is enough here.
openblas_cmake() {
  local tree="$work/openblas" arch=x64
  [ "${target%%-*}" = aarch64 ] && arch=ARM64
  checkout "$tree" "$OPENBLAS_TAG" "$OPENBLAS_URL" "$OPENBLAS_SHA"
  logged openblas-configure cmake -S "$(native "$tree")" -B "$(native "$work/openblas-build-$target")" \
    -A "$arch" -DCMAKE_INSTALL_PREFIX="$(native "$prefix")" -DTARGET=GENERIC \
    -DNOFORTRAN=1 -DC_LAPACK=ON -DBUILD_WITHOUT_LAPACK=OFF -DUSE_THREAD=0 -DUSE_OPENMP=0 \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_STATIC_LIBS=ON -DBUILD_TESTING=OFF -DBUILD_BENCHMARKS=OFF
  logged openblas-build cmake --build "$(native "$work/openblas-build-$target")" --config Release -j "$jobs"
  logged openblas-install cmake --install "$(native "$work/openblas-build-$target")" --config Release
}

case "$family" in
  apple)
    apple_openmp
    omp_flags="-Xpreprocessor -fopenmp -I$omp_include"
    # shellcheck disable=SC2207
    cmake_args+=(
      $(apple_cmake)
      "-DBLAS_LIBRARIES=-framework Accelerate"
      "-DLAPACK_LIBRARIES=-framework Accelerate"
      "-DOpenMP_CXX_FLAGS=$omp_flags" -DOpenMP_CXX_LIB_NAMES=omp
      "-DOpenMP_C_FLAGS=$omp_flags" -DOpenMP_C_LIB_NAMES=omp
      -DOpenMP_omp_LIBRARY="$omp_lib"
    )
    ;;
  android)
    android_ndk
    blas="$prefix/lib/libopenblas.a"
    if [ ! -f "$blas" ]; then
      host_cc="$(command -v cc || command -v clang || command -v gcc)"
      openblas_make "${blas_target[@]}" HOSTCC="$host_cc" \
        CC="$ndk_bin/$clang_target$ANDROID_API-clang" AR="$ndk_bin/llvm-ar" \
        RANLIB="$ndk_bin/llvm-ranlib"
    fi
    cmake_args+=(
      -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake"
      -DANDROID_ABI="$abi" -DANDROID_PLATFORM="android-$ANDROID_API" -DANDROID_STL=c++_static
      -DBLAS_LIBRARIES="$blas" -DLAPACK_LIBRARIES="$blas"
      -DOpenMP_CXX_FLAGS=-fopenmp -DOpenMP_CXX_LIB_NAMES=omp
      -DOpenMP_C_FLAGS=-fopenmp -DOpenMP_C_LIB_NAMES=omp
      -DOpenMP_omp_LIBRARY="$omp_lib"
    )
    ;;
  linux)
    blas="$prefix/lib/libopenblas.a"
    [ -f "$blas" ] || openblas_make DYNAMIC_ARCH=1
    cmake_args+=(-DBLAS_LIBRARIES="$blas" -DLAPACK_LIBRARIES="$blas")
    ;;
  windows)
    blas="$prefix/lib/openblas.lib"
    [ -f "$blas" ] || openblas_cmake
    arch=x64
    [ "${target%%-*}" = aarch64 ] && arch=ARM64
    cmake_args+=(-A "$arch" -DBLAS_LIBRARIES="$(native "$blas")" -DLAPACK_LIBRARIES="$(native "$blas")")
    # FAISS marks its globals dllimport outside its own target; built static, the C API
    # would then import what is linked beside it (LNK4217 in every binary).
    export CXXFLAGS="-DFAISS_MAIN_LIB ${CXXFLAGS:-}"
    ;;
esac

if [ "$family" != windows ]; then
  # A section per function, so the final link keeps only what the crate reaches (MSVC's
  # /O2 already implies /Gy). CXXFLAGS would not do: the NDK's toolchain file drops it.
  cmake_args+=("-DCMAKE_CXX_FLAGS=-ffunction-sections -fdata-sections ${CXXFLAGS:-}")
fi

build="$work/faiss-build-$target"
rm -rf "$build"
logged faiss-configure cmake -S "$(native "$src")" -B "$(native "$build")" "${generator[@]}" "${cmake_args[@]}"
logged faiss-build cmake --build "$(native "$build")" --config Release --target faiss faiss_c -j "$jobs"
logged faiss-install cmake --install "$(native "$build")" --config Release

# build.rs links the prefix alone, so the OpenMP runtime travels with it (MSVC's is
# the system's vcomp140.dll; see the README).
if [ "$family" = apple ] || [ "$family" = android ]; then
  install -m 644 "$omp_lib" "$prefix/lib/libomp.a"
fi

if [ "$family" = windows ]; then libs=(faiss.lib faiss_c.lib); else libs=(libfaiss.a libfaiss_c.a); fi
for lib in "${libs[@]}"; do
  [ -f "$prefix/lib/$lib" ] || die "missing $prefix/lib/$lib after install"
done
printf '%s %s\n' "$FAISS_TAG" "$FAISS_SHA" >"$prefix/FAISS_VERSION"
printf '%s\n' "$target" >"$prefix/TARGET"
echo "FAISS $FAISS_TAG for $target installed in $prefix"
echo "build with: OTZARIA_FAISS_DIR=$prefix cargo build --target $target --features faiss-ivf"
