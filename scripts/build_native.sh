#!/usr/bin/env bash
# Build the pinned ELPA source with our numerical fixes, then the HIP QR panel.
# Supply a compatible MPI/Fortran/ROCm environment; this script loads no modules.
set -euo pipefail
if [[ "${1:-}" == --help ]]; then
    echo 'Usage: MATH_PREFIX=/path/to/blas-scalapack GPU_ARCH=gfx90a scripts/build_native.sh'
    echo 'Optional: SOAP_TP_BUILD_ROOT, ELPA_PREFIX, BUILD_JOBS, CC, CXX, FC, HIPCC'
    exit 0
fi
root="$(cd "$(dirname "$0")/.." && pwd)"
build="${SOAP_TP_BUILD_ROOT:-$root/build}"
source="$build/elpa-source"
prefix="${ELPA_PREFIX:-$build/elpa-install}"
: "${GPU_ARCH:?Select the ROCm GPU target, e.g. gfx90a}"
: "${ROCM_PATH:?Set ROCm installation prefix}"
# An explicit math prefix reuses MPI-compatible libraries; otherwise build the
# pinned public math submodules. Compiler/MPI selection is always the caller's.
if [[ -z "${MATH_PREFIX:-}" ]]; then
    export MATH_PREFIX="$build/math-install"
    cmake -S "$root/third_party/openblas" -B "$build/openblas" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$MATH_PREFIX" \
        -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DBUILD_STATIC_LIBS=ON -DBUILD_SHARED_LIBS=ON \
        -DBUILD_WITHOUT_LAPACKE=ON -DBUILD_TESTING=OFF
    cmake --build "$build/openblas" --target openblas_static openblas_shared --parallel "${BUILD_JOBS:-1}"
    cmake --install "$build/openblas"
    cmake -S "$root/third_party/scalapack" -B "$build/scalapack" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$MATH_PREFIX" \
        -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DBUILD_SHARED_LIBS=OFF -DSCALAPACK_BUILD_TESTS=OFF \
        -DBLAS_LIBRARIES="$MATH_PREFIX/lib/libopenblas.a" \
        -DLAPACK_LIBRARIES="$MATH_PREFIX/lib/libopenblas.a"
    cmake --build "$build/scalapack" --parallel "${BUILD_JOBS:-1}"
    cmake --install "$build/scalapack"
fi
expected=202e14d535cb07e1193fdc5e5cea726eb5faa44f
[[ "$(git -C "$root/third_party/elpa" rev-parse HEAD)" == "$expected" ]] || {
    echo "ELPA submodule must be at $expected" >&2; exit 1;
}
# Copy pinned public source, never mutate the upstream submodule or reuse a
# stale patched source tree. A fresh build root makes the inputs unambiguous.
[[ ! -e "$source" ]] || { echo "Use a fresh build root: $source exists" >&2; exit 1; }
mkdir -p "$source" "$build/elpa" "$prefix"
git -C "$root/third_party/elpa" archive "$expected" | tar -x -C "$source"
patch --batch --fuzz=0 -p1 -d "$source" < "$root/patches/elpa-soap.patch"
(cd "$source" && ./autogen.sh)
(
    cd "$build/elpa"
    export CC="${CC:-mpicc}" CXX="${CXX:-mpicxx}" FC="${FC:-mpifort}"
    export HIPCC="${HIPCC:-hipcc}" HIPCCFLAGS="-O3 --offload-arch=$GPU_ARCH"
    export LDFLAGS="-L$MATH_PREFIX/lib -L$ROCM_PATH/lib ${LDFLAGS:-}"
    export LIBS="-lscalapack $MATH_PREFIX/lib/libopenblas.a ${LIBS:-}"
    export SCALAPACK_LDFLAGS="-L$MATH_PREFIX/lib -lscalapack $MATH_PREFIX/lib/libopenblas.a"
    "$source/configure" --prefix="$prefix" --with-mpi=yes --with-test-programs=no \
        --enable-amd-gpu-kernels --enable-gpu-streams=amd --with-rocsolver=yes \
        --disable-avx512-kernels
    # Build/install the production library without ELPA's unordered test helpers.
    make -j"${BUILD_JOBS:-1}" libelpa.la
    make install-exec-am install-data-am
)
"${HIPCC:-hipcc}" -O2 -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee \
    --offload-arch="$GPU_ARCH" -shared -fPIC "$root/src/soap_tp/csrc/blocked_panel_qr.hip" \
    -o "$build/libblocked_panel_qr.so"
printf 'ELPA_LIBRARY=%s/lib/libelpa.so\nSOAP_BLOCKED_PANEL_LIBRARY=%s/libblocked_panel_qr.so\n' "$prefix" "$build"
