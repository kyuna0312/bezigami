#!/usr/bin/env bash
# Build + install diffvg into the active venv, patched for modern toolchains.
#
# diffvg (2020) does NOT build out-of-the-box on CMake >= 3.27 or Python >= 3.11.
# This script clones it and applies the three fixes we hit on this machine
# (CMake 3.28 / 4.x, Python 3.12, GTX 1650). Run it AFTER torch is installed:
#
#     source .venv/bin/activate
#     ./scripts/build_diffvg.sh        # CPU build (default)
#     DIFFVG_CUDA=1 ./scripts/build_diffvg.sh   # GPU build (needs CUDA toolkit)
#
# Idempotent: re-running re-clones into ./diffvg (which is .gitignored).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DVG="$ROOT/diffvg"
CUDA="${DIFFVG_CUDA:-0}"

PYBIND11_TAG="v2.13.6"   # 2.6.0 (vendored) breaks on Python 3.11+ (opaque PyFrameObject)

command -v cmake >/dev/null || { echo "cmake not found"; exit 1; }
python -c "import torch" 2>/dev/null || { echo "install torch into the venv first"; exit 1; }

# 1. Clone (recursive: pybind11 + thrust submodules)
if [ ! -f "$DVG/setup.py" ]; then
    rm -rf "$DVG"
    git clone --recursive https://github.com/BachiLi/diffvg "$DVG"
fi

# 2. Upgrade vendored pybind11 -> Python 3.12-compatible tag
cd "$DVG/pybind11"
git fetch --tags --depth 1 origin "$PYBIND11_TAG"
git checkout "$PYBIND11_TAG"

# 3a. Patch setup.py: allow pre-3.5 CMake policy versions (CMake 3.27+ rejects them)
cd "$DVG"
if ! grep -q CMAKE_POLICY_VERSION_MINIMUM setup.py; then
    sed -i "s/'-DPYTHON_INCLUDE_PATH=' + include_path]/'-DPYTHON_INCLUDE_PATH=' + include_path,\n                          '-DCMAKE_POLICY_VERSION_MINIMUM=3.5']/" setup.py
fi

# 3b. Patch CMakeLists: drop legacy find_package(PythonLibs) (removed in modern
#     CMake, fails on standalone python). Reuse modern find_package(Python) result.
python - <<'PY'
import re, pathlib
f = pathlib.Path("CMakeLists.txt")
s = f.read_text()
s = s.replace(
    "include_directories(${PYTHON_INCLUDE_PATH})\n"
    "find_package(PythonLibs REQUIRED)\n"
    "include_directories(${PYTHON_INCLUDE_PATH})\n"
    "include_directories(${PYTHON_INCLUDE_DIRS})\n",
    "include_directories(${Python_INCLUDE_DIRS})\n",
)
f.write_text(s)
PY

# 4. Build + install (DIFFVG_CUDA env consumed by setup.py)
export DIFFVG_CUDA="$CUDA"
python setup.py install

# 5. Runtime deps of pydiffvg.parse_svg not pulled by setup.py
python -m pip install cssutils svgpathtools matplotlib 2>/dev/null \
  || uv pip install cssutils svgpathtools matplotlib

python -c "import pydiffvg; print('diffvg import OK (CUDA=%s)' % '$CUDA')"
echo "diffvg installed."
