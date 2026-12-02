#!/usr/bin/env bash
# One-time VM setup for the NLA inference profile (A100 / H100, Ubuntu 22.04).
# Idempotent: re-running skips finished steps. Stops with a clear message on failure.
#
#   bash bench/setup_vm.sh            # full setup
#   SKIP_MODELS=1 bash bench/setup_vm.sh
#
# Everything heavy (venv, HF cache, repo clone) lives under the project folder so
# it survives the VM (e.g. on a Lambda NFS volume). Nsight goes to /opt (system).
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ"
log() { printf '\n[setup %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf '\n[setup] ERROR: %s\n' "$*" >&2; exit 1; }
trap 'die "failed at line $LINENO (exit $?). Fix and re-run; finished steps are skipped."' ERR

# ── Pins ────────────────────────────────────────────────────────────────────
SGLANG_VERSION="0.5.6"
TORCH_PIN="torch<2.11"            # docs/setup.md: avoid cu130 wheels vs sgl-kernel cu12
NLA_REPO_URL="https://github.com/kitft/natural_language_autoencoders"
NLA_COMMIT="0577769b55ad4fdd96d159e983361b97fa4e7331"
AV_MODEL="kitft/nla-qwen2.5-7b-L20-av"
TARGET_MODEL="Qwen/Qwen2.5-7B-Instruct"
# NVIDIA's versioned package. Lambda's own "nsight-systems" (2024.6.2, apt priority
# 1001) hung after --duration with --kill=none on this setup.
NSYS_PKG="${NSYS_PKG:-nsight-systems-2025.6.3}"
NSYS_VERSION="${NSYS_PKG#nsight-systems-}"
NCU_PKG="${NCU_PKG:-nsight-compute}"

# ── Env ─────────────────────────────────────────────────────────────────────
[[ -f .env ]] && { set -a; source .env; set +a; }
export HF_HOME="${HF_HOME:-$PROJ/hf_cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJ/.uv_cache}"
export UV_LINK_MODE=copy
mkdir -p "$HF_HOME"

# ── 1. uv + venv ────────────────────────────────────────────────────────────
if ! command -v uv >/dev/null; then
  log "installing uv"
  python3 -m pip install --user -q uv || die "pip install uv failed"
  export PATH="$HOME/.local/bin:$PATH"
fi
if [[ ! -x .venv/bin/python ]]; then
  log "creating venv (.venv, python3.10)"
  uv venv .venv --python python3.10 --seed
fi
PY="$PROJ/.venv/bin/python"

if ! "$PY" -c "import sglang, sys; sys.exit(0 if sglang.__version__=='$SGLANG_VERSION' else 1)" 2>/dev/null; then
  log "installing sglang==$SGLANG_VERSION + $TORCH_PIN (several minutes)"
  uv pip install --python "$PY" "sglang==$SGLANG_VERSION" "$TORCH_PIN" \
    || die "sglang install failed; check torch/sgl-kernel compatibility in the log above"
fi
log "installing client/analysis deps"
uv pip install --python "$PY" -q httpx orjson pyyaml numpy pyarrow pandas matplotlib \
  "datasets>=3.0" safetensors pytest py-spy "huggingface_hub[cli]<1.0"  # old datasets breaks on pyarrow>=21
"$PY" - <<'EOF' || die "import check failed"
import torch, sglang, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
print("sglang", sglang.__version__, "transformers", transformers.__version__)
assert torch.cuda.is_available(), "torch cannot see the GPU"
EOF

# ── 2. NLA repo at pinned commit ───────────────────────────────────────────
NLA_DIR="$PROJ/external/natural_language_autoencoders"
if [[ ! -d "$NLA_DIR/.git" ]]; then
  log "cloning NLA repo"
  mkdir -p "$PROJ/external"
  git clone -q "$NLA_REPO_URL" "$NLA_DIR"
fi
git -C "$NLA_DIR" fetch -q origin || true
git -C "$NLA_DIR" checkout -q "$NLA_COMMIT" || die "cannot check out NLA commit $NLA_COMMIT"
log "NLA repo at $(git -C "$NLA_DIR" rev-parse HEAD)"

# ── 3. Nsight Systems / Compute ────────────────────────────────────────────
if [[ ! -x "/opt/nvidia/nsight-systems/$NSYS_VERSION/bin/nsys" ]] || ! command -v ncu >/dev/null; then
  log "installing Nsight Systems + Compute from the NVIDIA CUDA apt repo"
  if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
    . /etc/os-release
    REPO="ubuntu${VERSION_ID//./}"
    tmp=$(mktemp -d)
    curl -fsSL -o "$tmp/keyring.deb" \
      "https://developer.download.nvidia.com/compute/cuda/repos/$REPO/x86_64/cuda-keyring_1.1-1_all.deb" \
      || die "cannot download cuda-keyring"
    sudo dpkg -i "$tmp/keyring.deb"
  fi
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$NSYS_PKG" "$NCU_PKG" \
    || die "apt install of Nsight failed"
  # Packages install under /opt/nvidia/...; expose the binaries.
  if ! command -v ncu >/dev/null; then
    p=$(ls -d /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda/bin/ncu 2>/dev/null | sort -V | tail -1 || true)
    [[ -n "$p" ]] && sudo ln -sf "$p" /usr/local/bin/ncu
  fi
fi
# /usr/local/bin comes before /usr/bin on PATH, so this wins over a distro nsys.
sudo ln -sf "/opt/nvidia/nsight-systems/$NSYS_VERSION/bin/nsys" /usr/local/bin/nsys
hash -r
command -v nsys >/dev/null || die "nsys not on PATH after install"
log "$(nsys --version)"
command -v ncu >/dev/null && log "$(ncu --version | tail -1)" || log "ncu missing (only needed for session 2)"

# ── 4. Kernel knobs for py-spy / perf / GPU counters ───────────────────────
log "setting perf_event_paranoid=-1, ptrace_scope=0"
sudo sysctl -q -w kernel.perf_event_paranoid=-1
sudo sysctl -q -w kernel.yama.ptrace_scope=0 2>/dev/null || true
# GPU counters for non-admin users (needed for nsys --gpu-metrics / ncu without sudo).
if ! grep -q "NVreg_RestrictProfilingToAdminUsers=0" /etc/modprobe.d/*.conf 2>/dev/null; then
  echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvprof.conf >/dev/null
  log "NOTE: wrote /etc/modprobe.d/nvprof.conf; takes effect after reboot. run_session.sh runs nsys via sudo if counters are restricted."
fi

# ── 5. Models ──────────────────────────────────────────────────────────────
if [[ -z "${SKIP_MODELS:-}" ]]; then
  for m in "$AV_MODEL" "$TARGET_MODEL"; do
    log "downloading $m"
    "$PY" -c "from huggingface_hub import snapshot_download as s; print(s('$m', allow_patterns=['*.json','*.safetensors','*.yaml','*.txt','*.model','*.tiktoken']))" \
      || die "download of $m failed (HF_TOKEN set in .env?)"
  done
fi

log "setup done. Next: bash bench/run_session.sh"
