# Source before working on Méliès. Environment, caches, data and weights live on a data disk
# (weights and caches take about 40 GB). The paths below are placeholders: put your own exports
# in an untracked env.local.sh next to this file (it is gitignored), which is read after them.
# In zsh BASH_SOURCE is empty and $0 is the sourced file, so both shells find it.
export MELIES_DATA=/path/to/data-disk/melies-data
export MELIES_MODELS=/path/to/data-disk/melies-models
export UV_PROJECT_ENVIRONMENT=/path/to/data-disk/melies-venv
export UV_CACHE_DIR=/path/to/data-disk/melies-venv-cache
if [ -f "$(dirname "${BASH_SOURCE[0]:-$0}")/env.local.sh" ]; then
  source "$(dirname "${BASH_SOURCE[0]:-$0}")/env.local.sh"
fi
export HF_HOME=$MELIES_DATA/hf
export TORCH_HOME=$MELIES_DATA/torch

# Secrets such as ANTHROPIC_API_KEY live in an untracked .env next to this file.
if [ -f "$(dirname "${BASH_SOURCE[0]:-$0}")/.env" ]; then
  set -a; source "$(dirname "${BASH_SOURCE[0]:-$0}")/.env"; set +a
fi
