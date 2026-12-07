#!/usr/bin/env bash
#
# Neme-Anima one-click installer
# ------------------------------
#
# Walks an entry-level user from a fresh checkout to a running UI:
#   1. installs uv (Python package manager) if missing
#   2. installs ffmpeg + git + a C compiler (build-essential) via apt if
#      missing (sudo will prompt if needed, or runs directly as root). ffmpeg
#      is used for thumbnails and segment-editor previews, git for the trainer
#      clone, and gcc so torch.compile / Triton can build CUDA kernels at
#      training time.
#   3. installs Node.js + npm if missing (apt with sudo, or nvm fallback)
#   4. installs Python deps with the GPU extras (`uv sync --group gpu`)
#   5. builds the frontend bundle
#   6. clones tdrussell/diffusion-pipe into $DIFFUSION_PIPE_DIR (default: <repo>/diffusion-pipe)
#   7. creates a venv inside that clone and installs its requirements
#   8. downloads the three Anima training weight files from HuggingFace
#   9. writes <repo>/.neme-anima/training-defaults.json so the UI's Settings tab
#      shows the four trainer paths pre-filled for new projects
#  10. downloads the danbooru tag list used for tag autocomplete
#  11. launches `uv run neme-anima ui`
#
# Usage: bash install_and_run.sh
#
# The script is idempotent: re-running skips work that's already done.
#
# Environment variables you can override:
#   DIFFUSION_PIPE_DIR  where to clone diffusion-pipe (default: <repo>/diffusion-pipe)
#   MODELS_DIR          where to store downloaded weights (default: <repo>/models)
#   NEME_STATE_DIR      server state: project list, global defaults, tag list
#                       (default: <repo>/.neme-anima)
#
# Everything stays inside the checkout. ~/.neme-anima (upstream neme-anima's
# state) is never moved: its settings are copied once and its projects are
# listed here too. An older install that used
# ~/diffusion-pipe and ~/.cache/neme-anima/models is reused where it is (no
# second clone or 14 GB re-download); `uv run neme-anima migrate-dirs`
# moves those folders into the checkout and rewrites the paths to them.
#   SKIP_MODELS=1       skip the ~14 GB weight download (useful for testing)
#   SKIP_LAUNCH=1       install everything but don't start the UI at the end
#   SKIP_TAGS=1         skip the danbooru tag-list download (autocomplete)
#   DIFFUSION_PIPE_PYTHON  Python for diffusion-pipe's venv (default: 3.12)
#

set -euo pipefail

# ----- terminal styling -----------------------------------------------------

if [[ -t 1 ]]; then
    BOLD=$'\033[1m'; RED=$'\033[31m'; GREEN=$'\033[32m'
    YELLOW=$'\033[33m'; BLUE=$'\033[34m'; CYAN=$'\033[36m'; RESET=$'\033[0m'
else
    BOLD=""; RED=""; GREEN=""; YELLOW=""; BLUE=""; CYAN=""; RESET=""
fi

step()    { printf '\n%s==>%s %s%s%s\n' "$BLUE" "$RESET" "$BOLD" "$*" "$RESET"; }
info()    { printf '    %s\n' "$*"; }
success() { printf '    %s✓%s %s\n' "$GREEN" "$RESET" "$*"; }
warn()    { printf '    %s!%s %s\n' "$YELLOW" "$RESET" "$*"; }
fail()    { printf '\n%sError:%s %s\n' "$RED" "$RESET" "$*" >&2; exit 1; }

# ----- preconditions --------------------------------------------------------

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

if [[ ! -f pyproject.toml ]] || ! grep -q '^name = "neme-anima"' pyproject.toml; then
    fail "this script must live at the root of the neme-extractor repo"
fi

DIFFUSION_PIPE_PYTHON="${DIFFUSION_PIPE_PYTHON:-3.12}"
DEFAULTS_FILE="${NEME_STATE_DIR:-$REPO_ROOT/.neme-anima}/training-defaults.json"

# Defaults live inside the checkout, but an install from before that change
# keeps working from its old home-dir folders until `migrate-dirs` moves them.
LEGACY_DIRS=()
if [[ -z "${DIFFUSION_PIPE_DIR:-}" ]]; then
    DIFFUSION_PIPE_DIR="$REPO_ROOT/diffusion-pipe"
    if [[ ! -e "$DIFFUSION_PIPE_DIR" && -f "$HOME/diffusion-pipe/train.py" ]]; then
        DIFFUSION_PIPE_DIR="$HOME/diffusion-pipe"
        LEGACY_DIRS+=("$DIFFUSION_PIPE_DIR")
    fi
fi
if [[ -z "${MODELS_DIR:-}" ]]; then
    MODELS_DIR="$REPO_ROOT/models"
    if [[ ! -e "$MODELS_DIR" && -d "$HOME/.cache/neme-anima/models" ]]; then
        MODELS_DIR="$HOME/.cache/neme-anima/models"
        LEGACY_DIRS+=("$MODELS_DIR")
    fi
fi

DIT_FILE="$MODELS_DIR/anima-base-v1.0.safetensors"
VAE_FILE="$MODELS_DIR/qwen_image_vae.safetensors"
LLM_FILE="$MODELS_DIR/qwen_3_06b_base.safetensors"

printf '%s%sNeme-Anima installer%s\n' "$BOLD" "$CYAN" "$RESET"
info "repo:           $REPO_ROOT"
info "diffusion-pipe: $DIFFUSION_PIPE_DIR"
info "dp python:      $DIFFUSION_PIPE_PYTHON"
info "models:         $MODELS_DIR"
for d in ${LEGACY_DIRS[@]+"${LEGACY_DIRS[@]}"}; do
    warn "using the existing $d (outside the repo) — run 'uv run neme-anima migrate-dirs' to move it in"
done

# ----- 1. uv ----------------------------------------------------------------

step "1/11  Checking for uv"

if ! command -v uv >/dev/null 2>&1; then
    info "installing uv via the official script…"
    if ! command -v curl >/dev/null 2>&1; then
        fail "curl is required to install uv. Install curl first (e.g. 'sudo apt install curl')."
    fi
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # The installer writes to ~/.local/bin or ~/.cargo/bin; pull both onto PATH
    # for the rest of this script even if the user hasn't restarted their shell.
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

if ! command -v uv >/dev/null 2>&1; then
    fail "uv install failed. Try installing manually: https://docs.astral.sh/uv/getting-started/installation/"
fi
success "uv $(uv --version | awk '{print $2}')"

# ----- 2. system packages (ffmpeg, git, C compiler) ------------------------

step "2/11  Checking for system packages (ffmpeg, git, C compiler)"

need_pkgs=()
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    need_pkgs+=("ffmpeg")
fi
if ! command -v git >/dev/null 2>&1; then
    need_pkgs+=("git")
fi
# torch.compile / Triton shell out to a host C compiler at training time to
# build CUDA kernels. Bare GPU containers often ship without one, which only
# surfaces deep into a training run as:
#   "Failed to find C compiler. Please specify via CC environment variable…"
# Triton auto-discovers gcc/clang on PATH, so installing build-essential (gcc,
# cc, make) is enough — no CC env var needed.
if ! command -v gcc >/dev/null 2>&1 && ! command -v clang >/dev/null 2>&1; then
    need_pkgs+=("build-essential")
fi

if (( ${#need_pkgs[@]} == 0 )); then
    success "ffmpeg / ffprobe / git all present"
else
    info "missing: ${need_pkgs[*]}"
    if [[ "$(uname -s)" != "Linux" ]] || ! command -v apt-get >/dev/null 2>&1; then
        fail "can't install ${need_pkgs[*]} automatically on this system.
   Install them manually with your package manager and re-run.
   On Debian/Ubuntu/WSL2: sudo apt-get install -y ${need_pkgs[*]}"
    fi
    # Run apt directly as root (common in GPU containers, where sudo often
    # isn't installed), otherwise via sudo for an unprivileged user.
    apt_runner=()
    if [[ "$(id -u)" == "0" ]]; then
        info "installing via apt (running as root)…"
    elif command -v sudo >/dev/null 2>&1; then
        if sudo -n true 2>/dev/null; then
            info "installing via apt (passwordless sudo)…"
        else
            info "installing via apt (sudo may prompt for your password)…"
        fi
        apt_runner=(sudo)
    else
        fail "need root or sudo to install ${need_pkgs[*]} — install manually:
       apt-get install -y ${need_pkgs[*]}"
    fi
    "${apt_runner[@]}" apt-get update -y
    "${apt_runner[@]}" apt-get install -y "${need_pkgs[@]}"

    # Verify only the binaries for packages we actually requested.
    verify_bins=()
    for pkg in "${need_pkgs[@]}"; do
        case "$pkg" in
            ffmpeg)          verify_bins+=(ffmpeg ffprobe) ;;
            git)             verify_bins+=(git) ;;
            build-essential) verify_bins+=(gcc) ;;
        esac
    done
    for bin in "${verify_bins[@]}"; do
        if ! command -v "$bin" >/dev/null 2>&1; then
            fail "$bin still not found after install — bailing out."
        fi
    done
    success "installed: ${need_pkgs[*]}"
fi

# ----- 3. node + npm --------------------------------------------------------

step "3/11  Checking for Node.js + npm"

need_node=true
if command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1; then
    node_major="$(node -v 2>/dev/null | sed -E 's/^v([0-9]+).*/\1/')"
    if [[ -n "$node_major" && "$node_major" -ge 18 ]]; then
        need_node=false
    else
        warn "found node $(node -v) — too old; need >= v18"
    fi
fi

if $need_node; then
    if [[ "$(uname -s)" != "Linux" ]]; then
        fail "Node.js auto-install only supports Linux. Install Node 20+ from https://nodejs.org and re-run."
    fi
    if command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null && command -v apt-get >/dev/null 2>&1; then
        info "installing Node.js 20.x via NodeSource (apt)…"
        curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
        sudo apt-get install -y nodejs
    else
        info "no passwordless sudo available — falling back to nvm (per-user install)"
        export NVM_DIR="${NVM_DIR:-$HOME/.nvm}"
        if [[ ! -s "$NVM_DIR/nvm.sh" ]]; then
            curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
        fi
        # shellcheck disable=SC1091
        . "$NVM_DIR/nvm.sh"
        nvm install --lts
        nvm use --lts
    fi
fi

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
    fail "Node.js install failed. Install Node 20+ manually and re-run."
fi
success "node $(node -v) / npm $(npm -v)"

# ----- 4. python deps -------------------------------------------------------

step "4/11  Installing Python dependencies (uv sync --group gpu)"
info "this fetches PyTorch CUDA wheels — first run may take several minutes…"
uv sync --group gpu
success "Python deps installed"

# ----- 5. frontend ----------------------------------------------------------

step "5/11  Building the frontend"
pushd frontend >/dev/null
if [[ ! -d node_modules ]] || [[ package.json -nt node_modules ]]; then
    info "running npm install…"
    npm install
else
    info "node_modules up to date"
fi
info "running npm run build…"
npm run build
popd >/dev/null
success "frontend bundle built into src/neme_anima/server/static"

# ----- 6. clone diffusion-pipe ---------------------------------------------

step "6/11  Cloning tdrussell/diffusion-pipe"
if [[ -d "$DIFFUSION_PIPE_DIR/.git" ]]; then
    info "already present at $DIFFUSION_PIPE_DIR — pulling latest"
    git -C "$DIFFUSION_PIPE_DIR" pull --ff-only || warn "git pull failed (continuing with current checkout)"
    # A pull doesn't move submodules; train.py imports ComfyUI and others
    # from them, so a new train.py against old submodules fails to import.
    git -C "$DIFFUSION_PIPE_DIR" submodule update --init --recursive \
        || warn "git submodule update failed (continuing with current submodules)"
else
    git clone --recurse-submodules https://github.com/tdrussell/diffusion-pipe "$DIFFUSION_PIPE_DIR"
fi
if [[ ! -f "$DIFFUSION_PIPE_DIR/train.py" ]]; then
    fail "diffusion-pipe clone is missing train.py at $DIFFUSION_PIPE_DIR"
fi
success "diffusion-pipe at $DIFFUSION_PIPE_DIR"

# ----- 7. diffusion-pipe venv ----------------------------------------------

step "7/11  Setting up diffusion-pipe's Python venv"
pushd "$DIFFUSION_PIPE_DIR" >/dev/null
needs_dp_venv=true
if [[ ! -d .venv ]]; then
    info "creating venv with uv (Python $DIFFUSION_PIPE_PYTHON)…"
elif [[ ! -x .venv/bin/python ]]; then
    warn "existing .venv is missing bin/python — recreating it"
    rm -rf .venv
else
    if ! dp_python_version="$(.venv/bin/python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"; then
        warn "could not determine existing diffusion-pipe venv Python version — recreating it"
        rm -rf .venv
    elif [[ "$dp_python_version" == "3.12" ]]; then
        needs_dp_venv=false
        info "existing diffusion-pipe venv uses Python $dp_python_version"
    else
        warn "existing diffusion-pipe venv uses Python $dp_python_version; diffusion-pipe needs Python 3.12"
        warn "recreating .venv with Python $DIFFUSION_PIPE_PYTHON"
        rm -rf .venv
    fi
fi
if $needs_dp_venv; then
    uv venv --python "$DIFFUSION_PIPE_PYTHON"
fi
info "installing diffusion-pipe requirements (this can take a while)…"
if [[ -f requirements.txt ]]; then
    uv pip install --python .venv/bin/python -r requirements.txt
else
    warn "no requirements.txt found in $DIFFUSION_PIPE_DIR — skipping (upstream layout may have changed)"
fi
# torchvision and torchaudio are imported by diffusion-pipe but are not in its
# requirements.txt (its README has you install torch by hand first). Install
# whichever is missing, matched to the torch that is already there, and keep
# torch itself where it is (--constraint). torchaudio's version matched
# torch's up to 2.11; it has had no release since, and 2.11.x works with any
# newer torch. "torchaudio<=<torch version>" picks the right one for both
# (2.9.1 for torch 2.9.1, 2.11.1 for torch 2.15.0).
dp_torch="$(.venv/bin/python -c 'import torch; print(torch.__version__)' 2>/dev/null || true)"
if [[ -z "$dp_torch" ]]; then
    warn "torch is not importable in diffusion-pipe's venv — skipping torchvision/torchaudio"
else
    dp_torch_base="${dp_torch%%+*}"   # 2.9.1+cu128 -> 2.9.1
    dp_torch_index=()
    if [[ "$dp_torch" == *+* ]]; then
        # A local build tag (cu128, cpu, rocm6.4, ...) means torch came from
        # PyTorch's own index; take the companions from the same one.
        dp_torch_index=(--extra-index-url "https://download.pytorch.org/whl/${dp_torch#*+}")
    fi
    dp_torch_pin="$(mktemp)"
    echo "torch==$dp_torch_base" >"$dp_torch_pin"
    if ! .venv/bin/python -c "import torchvision" 2>/dev/null; then
        info "torchvision missing from diffusion-pipe venv — installing (torch $dp_torch)…"
        uv pip install --python .venv/bin/python "${dp_torch_index[@]}" \
            --constraint "$dp_torch_pin" torchvision \
            || warn "could not install torchvision — the Training tab will show the fix command"
    fi
    if ! .venv/bin/python -c "import torchaudio" 2>/dev/null; then
        info "torchaudio missing from diffusion-pipe venv — installing torchaudio<=$dp_torch_base…"
        uv pip install --python .venv/bin/python "${dp_torch_index[@]}" \
            --constraint "$dp_torch_pin" "torchaudio<=$dp_torch_base" \
            || warn "could not install torchaudio — the Training tab will show the fix command"
    fi
    rm -f "$dp_torch_pin"
fi
# deepspeed is the default launcher; verify it landed.
if [[ ! -x .venv/bin/deepspeed ]] && [[ ! -x venv/bin/deepspeed ]]; then
    warn "deepspeed binary not found in the venv — training may fail to launch."
    warn "you may need to: cd '$DIFFUSION_PIPE_DIR' && uv pip install deepspeed"
fi
popd >/dev/null
success "diffusion-pipe venv ready"

# ----- 8. download model weights --------------------------------------------

step "8/11  Downloading Anima training weights"
if [[ "${SKIP_MODELS:-}" == "1" ]]; then
    warn "SKIP_MODELS=1 set — skipping ~14 GB download"
else
    mkdir -p "$MODELS_DIR"
    # Use the `hf` CLI shipped by huggingface-hub (>=0.29). Older releases
    # only have `huggingface-cli`; fall back to that.
    HF_BIN=""
    if uv run --quiet -- hf --help >/dev/null 2>&1; then
        HF_BIN="hf"
    elif uv run --quiet -- huggingface-cli --help >/dev/null 2>&1; then
        HF_BIN="huggingface-cli"
    else
        fail "neither 'hf' nor 'huggingface-cli' is available. Re-run 'uv sync --group gpu'."
    fi

    download_one() {
        local repo_path="$1" dest="$2" label="$3"
        if [[ -f "$dest" && -s "$dest" ]]; then
            success "$label already present ($(du -h "$dest" | awk '{print $1}'))"
            return
        fi
        info "downloading $label …"
        # Strategy: download the single file from the repo into a temp staging
        # directory, then move it to MODELS_DIR with the flat name the docs
        # use. We avoid `--local-dir` directly on MODELS_DIR because the repo
        # nests files under split_files/<kind>/<file>.
        local tmpdir
        tmpdir="$(mktemp -d)"
        # `hf download` (and `huggingface-cli download`) accept positional args:
        # <repo_id> <filename> --local-dir <dir>.
        if ! uv run --quiet -- "$HF_BIN" download circlestone-labs/Anima \
                "$repo_path" --local-dir "$tmpdir" >/dev/null; then
            rm -rf "$tmpdir"
            fail "failed to download $repo_path from circlestone-labs/Anima.
   If you hit a 401/403, run 'uv run -- hf auth login' and retry.
   If your network is the bottleneck, set SKIP_MODELS=1 and grab the files
   manually into $MODELS_DIR (filenames: anima-base-v1.0.safetensors,
   qwen_image_vae.safetensors, qwen_3_06b_base.safetensors)."
        fi
        local src="$tmpdir/$repo_path"
        if [[ ! -f "$src" ]]; then
            # Some hf-cli versions place the file at the leaf basename.
            src="$tmpdir/$(basename "$repo_path")"
        fi
        if [[ ! -f "$src" ]]; then
            rm -rf "$tmpdir"
            fail "downloader didn't produce the expected file for $repo_path"
        fi
        mv "$src" "$dest"
        rm -rf "$tmpdir"
        success "$label saved to $dest"
    }

    download_one "split_files/diffusion_models/anima-base-v1.0.safetensors" \
                 "$DIT_FILE" "Anima DiT"
    download_one "split_files/vae/qwen_image_vae.safetensors" \
                 "$VAE_FILE" "Qwen image VAE"
    download_one "split_files/text_encoders/qwen_3_06b_base.safetensors" \
                 "$LLM_FILE" "Qwen 3 0.6B text encoder"
fi

# ----- 9. write training-defaults.json --------------------------------------

step "9/11  Writing training defaults to $DEFAULTS_FILE"
# Merges the four trainer paths into the file, keeping any global defaults
# set in the UI (Settings → Global defaults). Re-running the installer used
# to overwrite the whole file.
if uv run neme-anima settings set-paths \
        --diffusion-pipe-dir "$DIFFUSION_PIPE_DIR" \
        --dit-path "$DIT_FILE" --vae-path "$VAE_FILE" --llm-path "$LLM_FILE"; then
    success "defaults written — new projects will load these in the Settings tab"
else
    warn "could not write $DEFAULTS_FILE — set the trainer paths in the Training tab instead"
fi

# ----- 10. danbooru tag list (autocomplete) --------------------------------

step "10/11  Downloading the danbooru tag list (tag autocomplete)"
if [[ "${SKIP_TAGS:-}" == "1" ]]; then
    warn "SKIP_TAGS=1 set — skipping tag-list download"
else
    if uv run neme-anima tags fetch; then
        success "tag list ready"
    else
        warn "tag-list download failed — autocomplete stays off until you run 'uv run neme-anima tags fetch'"
    fi
fi

# ----- 11. launch -----------------------------------------------------------

step "11/11  Launching the UI"
if [[ "${SKIP_LAUNCH:-}" == "1" ]]; then
    info "SKIP_LAUNCH=1 set — install complete, not starting the UI."
    info "to start it later, run: ${BOLD}uv run neme-anima ui${RESET}"
    exit 0
fi
info "starting ${BOLD}uv run neme-anima ui${RESET} (Ctrl+C to stop)…"
exec uv run neme-anima ui
