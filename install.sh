#!/usr/bin/env bash
set -euo pipefail

# Pass OWNER/REPO when piping this script from GitHub.
repo=${1:-${VOCAB_GITHUB_REPO:-}}
ref=${VOCAB_INSTALL_REF:-main}
python=${VOCAB_PYTHON:-python3}
install_dir=${VOCAB_INSTALL_DIR:-"$HOME/.local/share/vocab/venv"}
bin_dir=${VOCAB_BIN_DIR:-"$HOME/.local/bin"}

add_bin_path() {
    local profile=$1 line
    printf -v line 'case ":$PATH:" in *:%q:*) ;; *) export PATH=%q:"$PATH";; esac # vocab installer' "$bin_dir" "$bin_dir"
    if ! grep -Fqx -- "$line" "$profile" 2>/dev/null; then
        if ! printf '\n%s\n' "$line" >> "$profile"; then
            printf 'Could not update %s. Add %s to PATH to run vocab in new terminals.\n' "$profile" "$bin_dir" >&2
        fi
    fi
}

if [[ -n "$repo" ]]; then
    if [[ ! "$repo" =~ ^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$ || ! "$ref" =~ ^[a-zA-Z0-9_.-]+$ ]]; then
        printf '%s\n' 'Usage: bash install.sh OWNER/REPO' >&2
        exit 2
    fi
    requirement="vocab[inference] @ https://github.com/$repo/archive/$ref.tar.gz"
elif [[ -n "${BASH_SOURCE[0]:-}" && -f "$(dirname "${BASH_SOURCE[0]}")/pyproject.toml" ]]; then
    source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    requirement="$source_dir[inference]"
else
    printf '%s\n' 'Pass the GitHub repository as OWNER/REPO to bash -s -- OWNER/REPO.' >&2
    exit 2
fi

if ! "$python" -c 'import sys; raise SystemExit(sys.version_info < (3, 11))'; then
    printf '%s\n' 'Install Python 3.11 or newer, or set VOCAB_PYTHON to its path.' >&2
    exit 1
fi
if [[ -e "$bin_dir/vocab" || -L "$bin_dir/vocab" ]]; then
    if [[ ! -L "$bin_dir/vocab" || "$(readlink "$bin_dir/vocab")" != "$install_dir/bin/vocab" ]]; then
        printf 'An existing command at %s would be overwritten. Set VOCAB_BIN_DIR to use a different directory.\n' "$bin_dir/vocab" >&2
        exit 1
    fi
fi

if [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]]; then
    "$python" -c 'import platform; raise SystemExit(platform.machine() != "arm64")' || {
        printf '%s\n' 'Use a native arm64 Python on Apple Silicon.' >&2
        exit 1
    }
    export CMAKE_ARGS="${CMAKE_ARGS:+$CMAKE_ARGS }-DGGML_METAL=ON"
fi

"$python" -m venv "$install_dir"
"$install_dir/bin/python" -m pip install --upgrade "$requirement"
mkdir -p "$bin_dir"
if [[ ! -L "$bin_dir/vocab" ]]; then
    ln -s "$install_dir/bin/vocab" "$bin_dir/vocab"
fi
printf 'Installed %s\n' "$bin_dir/vocab"
case ":$PATH:" in
    *":$bin_dir:"*) ;;
    *)
        case "${SHELL:-}" in
            */zsh|zsh) add_bin_path "${ZDOTDIR:-$HOME}/.zshrc" ;;
            */bash|bash)
                add_bin_path "$HOME/.bashrc"
                login_profile="$HOME/.bash_profile"
                if [[ ! -e "$login_profile" ]]; then
                    if [[ -e "$HOME/.bash_login" ]]; then
                        login_profile="$HOME/.bash_login"
                    elif [[ -e "$HOME/.profile" ]]; then
                        login_profile="$HOME/.profile"
                    fi
                fi
                add_bin_path "$login_profile"
                ;;
            *) printf 'Add %s to your shell PATH, or run %s directly.\n' "$bin_dir" "$bin_dir/vocab" ;;
        esac
        ;;
esac
printf '%s\n' 'Run vocab, then open /model to download a model.'
