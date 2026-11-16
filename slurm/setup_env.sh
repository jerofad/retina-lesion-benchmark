#!/usr/bin/env bash
# =============================================================================
# One-time setup on the cluster: conda env, repository symlinks, weight caches.
#
#   bash slurm/setup_env.sh            # create/update the env, link data + weights, warm caches
#   SKIP_WARM=1 bash slurm/setup_env.sh   # skip building every benchmark model once
#
# Safe to re-run: existing pieces are kept.
#   - conda env "$LB_ENV" (python 3.11) with CUDA PyTorch, the package in editable mode,
#     aria2 + p7zip (needed by scripts/download_datasets.sh)
#   - symlinks data/raw -> $LB_DATA and weights -> $LB_WEIGHTS inside the repository,
#     so the configs' relative paths (data/raw, weights/...) resolve unchanged
#   - every benchmark model is built once with its pretrained weights, which downloads the
#     ImageNet weights into the shared cache before parallel jobs would race for them and
#     checks that the local foundation-model weights load
# =============================================================================
set -euo pipefail

LB_NO_ACTIVATE=1 source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# PyTorch wheel index: CUDA 13.0 build (driver 595 supports CUDA <= 13.2; L40S is sm_89).
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"

source "$CONDA_BASE/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -qx "$LB_ENV"; then
  echo "[setup] creating conda env $LB_ENV"
  # conda-forge only: avoids the Anaconda 'defaults' channel terms-of-service prompt.
  conda create -y -n "$LB_ENV" --override-channels -c conda-forge python=3.11 pip aria2 p7zip
fi
conda activate "$LB_ENV"

echo "[setup] installing PyTorch from $TORCH_INDEX"
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url "$TORCH_INDEX"
echo "[setup] installing lesionbench (editable) + dev/download extras"
python -m pip install -e "$LB_REPO[dev,download]"

python - <<'EOF'
import torch, torchvision, timm, segmentation_models_pytorch as smp, albumentations, sklearn, cv2
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), torchvision {torchvision.__version__}, "
      f"timm {timm.__version__}, smp {smp.__version__}, albumentations {albumentations.__version__}, "
      f"sklearn {sklearn.__version__}, cv2 {cv2.__version__}")
print("CUDA available:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
EOF

echo "[setup] linking data and weights into the repository"
mkdir -p "$LB_REPO/data" "$LB_OUT" "$LB_LOGS"
link() {  # link TARGET LINK: create or update a symlink, never replace a real directory
  local target="$1" link="$2"
  if [[ -e "$link" && ! -L "$link" ]]; then
    echo "[setup] ERROR: $link exists and is not a symlink; move it away first" >&2; return 1
  fi
  ln -sfn "$target" "$link"
  echo "[setup]   $link -> $target"
}
link "$LB_DATA" "$LB_REPO/data/raw"
link "$LB_WEIGHTS" "$LB_REPO/weights"

if [[ "${SKIP_WARM:-0}" != "1" ]] && compgen -G "$LB_REPO/configs/benchmark/*.yaml" >/dev/null; then
  echo "[setup] building every benchmark model once (downloads ImageNet weights, checks local weights)"
  cd "$LB_REPO"
  python scripts/profile_models.py configs/benchmark/*.yaml --build-only --device cpu
fi
echo "[setup] done"
