#!/usr/bin/env bash
# Extra environments for the vLLM / int8 session (run after bench/setup_vm.sh).
# Idempotent. Everything lives under the project folder (survives the VM on NFS).
#
#   bash bench/setup_vllm.sh
#
#   .venv-vllm   Python 3.12, vllm==0.34.0 (needs Python >= 3.11 and its own torch)
#   .venv-llmc   Python 3.12, latest llmcompressor (only builds the int8 checkpoint;
#                its docs say to keep it apart from the vLLM environment)
#   AR checkpoint (reconstructor) into hf_cache/
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"
log() { printf '\n[setup-vllm %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf '\n[setup-vllm] ERROR: %s\n' "$*" >&2; exit 1; }
trap 'die "failed at line $LINENO (exit $?). Fix and re-run; finished steps are skipped."' ERR

VLLM_VERSION="0.34.0"
AR_MODEL="kitft/nla-qwen2.5-7b-L20-ar"

[[ -f .env ]] && { set -a; source .env; set +a; }
export HF_HOME="${HF_HOME:-$PROJ/hf_cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJ/.uv_cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PROJ/.uv_python}"   # interpreter on NFS too
export UV_LINK_MODE=copy
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || die "uv not found; run bench/setup_vm.sh first"

# ── 1. vLLM ─────────────────────────────────────────────────────────────────
VPY="$PROJ/.venv-vllm/bin/python"
if [[ ! -x "$VPY" ]]; then
  log "creating .venv-vllm (python 3.12)"
  uv venv .venv-vllm --python 3.12 --seed
fi
if ! "$VPY" -c "import vllm, sys; sys.exit(0 if vllm.__version__=='$VLLM_VERSION' else 1)" 2>/dev/null; then
  log "installing vllm==$VLLM_VERSION (several minutes)"
  uv pip install --python "$VPY" "vllm==$VLLM_VERSION" || die "vllm install failed"
fi
uv pip install --python "$VPY" -q pyyaml httpx orjson safetensors pyarrow numpy pandas matplotlib pytest
"$VPY" - <<'EOF' || die "vllm import check failed"
import torch, vllm, transformers
print("vllm", vllm.__version__, "torch", torch.__version__, "cuda", torch.version.cuda,
      "transformers", transformers.__version__)
assert torch.cuda.is_available(), "torch cannot see the GPU"
EOF

# ── 2. llm-compressor ───────────────────────────────────────────────────────
LPY="$PROJ/.venv-llmc/bin/python"
if [[ ! -x "$LPY" ]]; then
  log "creating .venv-llmc (python 3.12)"
  uv venv .venv-llmc --python 3.12 --seed
fi
if ! "$LPY" -c "import llmcompressor" 2>/dev/null; then
  log "installing llmcompressor (latest release)"
  uv pip install --python "$LPY" llmcompressor || die "llmcompressor install failed"
fi
"$LPY" - <<'EOF' || die "llmcompressor import check failed"
import torch, llmcompressor, compressed_tensors
from importlib.metadata import version
print("llmcompressor", version("llmcompressor"), "compressed-tensors", version("compressed-tensors"),
      "torch", torch.__version__, "cuda", torch.cuda.is_available())
EOF

# ── 3. AR checkpoint ────────────────────────────────────────────────────────
log "downloading $AR_MODEL"
"$PROJ/.venv/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('$AR_MODEL', allow_patterns=['*.json','*.safetensors','*.yaml','*.txt','*.model','*.tiktoken']))" \
  || die "download of $AR_MODEL failed (HF_TOKEN set in .env?)"

log "done. Next: bench/extend_workload.py (once), then bash bench/run_vllm_session.sh"
