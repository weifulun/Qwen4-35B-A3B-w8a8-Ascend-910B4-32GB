#!/bin/bash
# Build gdn_recurr_ext (AscendC recurrent GDN decode kernel + pybind extension)
# inside the qwen container. Usage: bash build.sh <src_dir> <out_dir>
set -euo pipefail
SRC_DIR="${1:?src_dir}"
OUT_DIR="${2:?out_dir}"
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
set -u
ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.3.0.P257}"
ARCH="$(uname -m)"
if [[ "${ARCH}" == "aarch64" || "${ARCH}" == "arm64" ]]; then CANN_ARCH="aarch64-linux"; else CANN_ARCH="x86_64-linux"; fi
CANN_ARCH_DIR="${ASCEND_HOME_PATH}/${CANN_ARCH}"
ASCENDC_CMAKE="${CANN_ARCH_DIR}/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
BDIR="/tmp/gdn_recurr_build_$$"
rm -rf "${BDIR}" && mkdir -p "${BDIR}" "${OUT_DIR}"
cmake -S "${SRC_DIR}" -B "${BDIR}" \
  -DSOC_VERSION=ascend910b4 \
  -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
  -DCONFIG_ASCENDC_CMAKE="${ASCENDC_CMAKE}"
cmake --build "${BDIR}" -j"$(nproc 2>/dev/null || echo 8)"

PY_INC="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')"
TORCH_DIR="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')"
TNPU_DIR="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import os, importlib.util; s=importlib.util.find_spec("torch_npu"); print(os.path.dirname(s.origin))')"
OUT_SO="${OUT_DIR}/gdn_recurr_ops.so"
g++ -O3 -std=c++17 -fPIC -shared \
  -DTORCH_EXTENSION_NAME=gdn_recurr_ops \
  -D_GLIBCXX_USE_CXX11_ABI=1 \
  -I"${SRC_DIR}" -I"${PY_INC}" -I"${TORCH_DIR}/include" -I"${TORCH_DIR}/include/torch/csrc/api/include" \
  -I"${TNPU_DIR}/include" -I"${CANN_ARCH_DIR}/include" \
  "${SRC_DIR}/gdn_recurr_launch.cpp" \
  "${BDIR}/lib/libgdn_recurr_kernels.a" \
  -L"${TORCH_DIR}/lib" -ltorch -ltorch_cpu -ltorch_python -lc10 \
  -L"${TNPU_DIR}/lib" -ltorch_npu \
  -L"${CANN_ARCH_DIR}/lib64" -lruntime -lascendcl \
  -Wl,-rpath,"${TORCH_DIR}/lib" -Wl,-rpath,"${TNPU_DIR}/lib" -Wl,-rpath,"${CANN_ARCH_DIR}/lib64" \
  -o "${OUT_SO}"
rm -rf "${BDIR}"
ls -lh "${OUT_SO}"
