# Source before working on Méliès. Environment, caches, data and weights live on a data disk;
# change the paths below to where you have room (weights and caches take about 40 GB).
export MELIES_DATA=/mnt/mimo/melies-data
export MELIES_MODELS=/mnt/mimo/melies-models
export UV_PROJECT_ENVIRONMENT=/mnt/mimo/melies-venv
export UV_CACHE_DIR=/mnt/mimo/melies-venv-cache
export HF_HOME=$MELIES_DATA/hf
export TORCH_HOME=$MELIES_DATA/torch

# Secrets such as ANTHROPIC_API_KEY live in an untracked .env next to this file.
if [ -f "$(dirname "${BASH_SOURCE[0]}")/.env" ]; then
  set -a; source "$(dirname "${BASH_SOURCE[0]}")/.env"; set +a
fi
