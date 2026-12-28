#!/usr/bin/env bash
# Run a command in the spike's Linux (WSL2) environment, from the project folder.
# Windows application control can block torch's CUDA libraries, so GPU work runs here.
cd "$(dirname "$0")/.." || exit 1
export UV_PROJECT_ENVIRONMENT=$HOME/venvs/fine-tune-spike HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
exec ~/.local/bin/uv run --frozen "$@"
