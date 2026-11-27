#!/usr/bin/env bash
# Run manually in WSL. Installs dependencies.
set -euo pipefail
REPOSITORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-analysis}"
ENVIRONMENT="${THESIS3D_ENVIRONMENT:-$REPOSITORY/.venv-$MODE}"
PYTHON="${THESIS3D_PYTHON:-python3.10}"
if [[ "$MODE" != analysis && "$MODE" != research ]]; then
  echo 'Użyj: bash environment/setup_wsl.sh analysis albo research' >&2; exit 2
fi
if [[ "$MODE" == research ]]; then
  "$PYTHON" -c 'import sys; assert sys.version_info[:3] == (3, 10, 20), "Wymagany Python 3.10.20; patrz README.md"'
  command -v git >/dev/null
  "${CUDA_HOME:-/usr/local/cuda-12.8}/bin/nvcc" --version
fi
"$PYTHON" -m venv "$ENVIRONMENT"
PY="$ENVIRONMENT/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install 'setuptools==78.1.0' wheel ninja
if [[ "$MODE" == analysis ]]; then
  "$PY" -m pip install -r "$REPOSITORY/environment/requirements-analysis.txt"
elif [[ "$MODE" == research ]]; then
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
  export MAX_JOBS="${MAX_JOBS:-8}"
  "$PY" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
  "$PY" -m pip install numpy==1.26.4 mmengine==0.10.7
  mkdir -p "$REPOSITORY/vendor"
  if [[ ! -d "$REPOSITORY/vendor/mmcv" ]]; then
    git clone --depth 1 --branch v2.1.0 https://github.com/open-mmlab/mmcv.git "$REPOSITORY/vendor/mmcv"
  fi
  test "$(git -C "$REPOSITORY/vendor/mmcv" rev-parse HEAD)" = 57c4e25e06e2d4f8a9357c84bcd24089a284dc88
  MMCV_WITH_OPS=1 "$PY" -m pip install --no-build-isolation -e "$REPOSITORY/vendor/mmcv"
  "$PY" -m pip install -r "$REPOSITORY/environment/requirements-detectors.txt"
  if [[ ! -d "$REPOSITORY/vendor/mmdetection3d" ]]; then
    git clone https://github.com/open-mmlab/mmdetection3d.git "$REPOSITORY/vendor/mmdetection3d"
    git -C "$REPOSITORY/vendor/mmdetection3d" checkout --detach fe25f7a51d36e3702f961e198894580d83c4387b
  fi
  test "$(git -C "$REPOSITORY/vendor/mmdetection3d" rev-parse HEAD)" = fe25f7a51d36e3702f961e198894580d83c4387b
  "$PY" -m pip install --no-deps --no-build-isolation -e "$REPOSITORY/vendor/mmdetection3d"
  for patch in "$REPOSITORY"/patches/*.patch; do
    if git -C "$REPOSITORY/vendor/mmdetection3d" apply --reverse --check "$patch" 2>/dev/null; then
      echo "Poprawka już zastosowana: $patch"
    else
      git -C "$REPOSITORY/vendor/mmdetection3d" apply --check "$patch"
      git -C "$REPOSITORY/vendor/mmdetection3d" apply "$patch"
    fi
  done
  "$PY" -m pip install -r "$REPOSITORY/environment/requirements-tracker.txt"
  if [[ ! -d "$REPOSITORY/vendor/SimpleTrack" ]]; then
    git clone https://github.com/tusen-ai/SimpleTrack.git "$REPOSITORY/vendor/SimpleTrack"
    git -C "$REPOSITORY/vendor/SimpleTrack" checkout --detach 05c96bb7ed98fc179856f327544612a66c839b5e
  fi
  test "$(git -C "$REPOSITORY/vendor/SimpleTrack" rev-parse HEAD)" = 05c96bb7ed98fc179856f327544612a66c839b5e
  "$PY" -m pip install --no-deps --no-build-isolation -e "$REPOSITORY/vendor/SimpleTrack"
  "$PY" -m pip install -r "$REPOSITORY/environment/requirements-analysis.txt"
else
  echo 'Użyj: bash environment/setup_wsl.sh analysis albo research' >&2; exit 2
fi
"$PY" -m pip install --no-deps -e "$REPOSITORY"
"$PY" -m ipykernel install --user --name "thesis3d-$MODE" --display-name "Praca 3D ($MODE)"
echo "Środowisko gotowe: $ENVIRONMENT. Nie uruchomiono eksperymentów."
