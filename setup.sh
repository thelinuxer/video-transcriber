#!/usr/bin/env bash
# Setup script for video transcriber.
#
# Installs system dependencies (Debian/Ubuntu via apt), creates a Python
# virtual environment, and installs Python dependencies.
#
# Usage:
#   ./setup.sh                  # base install (system deps + venv + pip install)
#   ./setup.sh --with-gpu       # also install nvidia-cuda-toolkit
#   ./setup.sh --with-ollama    # also install Ollama and pull the default model
#   ./setup.sh --with-gpu --with-ollama
#
# The script is idempotent: it skips work that's already done.

set -euo pipefail

WITH_GPU=0
WITH_OLLAMA=0
DEFAULT_OLLAMA_MODEL="${OLLAMA_MODEL:-llama3.1:latest}"

for arg in "$@"; do
    case "$arg" in
        --with-gpu) WITH_GPU=1 ;;
        --with-ollama) WITH_OLLAMA=1 ;;
        -h|--help)
            sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            echo "Run '$0 --help' for usage." >&2
            exit 1
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

log()  { printf '\033[1;34m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m  %s\n' "$*" >&2; }
err()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; }

have() { command -v "$1" >/dev/null 2>&1; }

is_debian_like() {
    [[ -r /etc/os-release ]] && grep -qE '^ID(_LIKE)?=.*(debian|ubuntu)' /etc/os-release
}

apt_install_if_missing() {
    local missing=()
    for pkg in "$@"; do
        if ! dpkg -s "$pkg" >/dev/null 2>&1; then
            missing+=("$pkg")
        fi
    done
    if [[ ${#missing[@]} -eq 0 ]]; then
        log "apt: all of [$*] already installed"
        return 0
    fi
    log "apt: installing ${missing[*]}"
    sudo apt-get update -qq
    sudo apt-get install -y "${missing[@]}"
}

# ---- 1. Python 3 ----
if ! have python3; then
    err "python3 is required but not installed."
    if is_debian_like; then
        echo "       Install it with: sudo apt-get install python3 python3-venv python3-pip"
    fi
    exit 1
fi
log "python3: $(python3 --version)"

# ---- 2. System packages ----
if is_debian_like; then
    apt_install_if_missing python3-venv python3-pip ffmpeg
else
    warn "Non-Debian system detected; skipping automatic system-package install."
    warn "Make sure these are installed manually: python3-venv, python3-pip, ffmpeg"
    if ! have ffmpeg; then
        err "ffmpeg not found on PATH — please install it before continuing."
        exit 1
    fi
fi

# ---- 3. Optional: CUDA toolkit ----
if [[ $WITH_GPU -eq 1 ]]; then
    if ! is_debian_like; then
        warn "--with-gpu only handles Debian/Ubuntu automatically. See GPU_SETUP.md."
    elif ! have nvidia-smi; then
        warn "nvidia-smi not found — no NVIDIA driver detected. Skipping CUDA toolkit install."
    else
        apt_install_if_missing nvidia-cuda-toolkit
    fi
fi

# ---- 4. Virtual environment ----
if [[ ! -d venv ]]; then
    log "creating virtual environment in ./venv"
    python3 -m venv venv
else
    log "venv already exists; reusing"
fi

# shellcheck disable=SC1091
source venv/bin/activate

log "upgrading pip"
pip install --quiet --upgrade pip

log "installing Python dependencies from requirements.txt"
pip install --quiet -r requirements.txt

# ---- 5. Optional: Ollama ----
if [[ $WITH_OLLAMA -eq 1 ]]; then
    if have ollama; then
        log "ollama already installed: $(ollama --version 2>&1 | head -1)"
    else
        log "installing Ollama via official install script"
        if ! have curl; then
            if is_debian_like; then
                apt_install_if_missing curl
            else
                err "curl is required to install Ollama. Install it and re-run."
                exit 1
            fi
        fi
        curl -fsSL https://ollama.com/install.sh | sh
    fi

    if have ollama; then
        log "pulling default translation model: $DEFAULT_OLLAMA_MODEL"
        ollama pull "$DEFAULT_OLLAMA_MODEL" || warn "ollama pull failed; you can retry later with: ollama pull $DEFAULT_OLLAMA_MODEL"
    fi
fi

# ---- Summary ----
echo
log "setup complete!"
echo
echo "Next steps:"
echo "  source venv/bin/activate"
echo "  python transcribe_video.py <video_file>"
echo
echo "Or use the wrapper that handles env activation + CUDA libs:"
echo "  ./run_transcribe.sh <video_file>"
echo
if [[ $WITH_GPU -eq 0 ]]; then
    echo "Tip: re-run with --with-gpu to install the CUDA toolkit (NVIDIA only)."
fi
if [[ $WITH_OLLAMA -eq 0 ]]; then
    echo "Tip: re-run with --with-ollama to install Ollama for translation support."
fi
