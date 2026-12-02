#!/usr/bin/env bash
# Prepare the shared training environment; safe to run repeatedly.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
venv_python="${project_root}/.venv/bin/python"
requirements="${project_root}/requirements-training.txt"
cache_dir="${SPIKING_RL_CACHE_DIR:-${TMPDIR:-/tmp}/spiking-rl-uv-cache}"

if command -v flock >/dev/null 2>&1; then
    exec 9> "${project_root}/.dependency-install.lock"
    flock 9
fi

if [[ ! -x "$venv_python" ]]; then
    python_command="${SPIKING_RL_PYTHON:-python3.12}"
    if ! command -v "$python_command" >/dev/null 2>&1; then
        echo "Python 3.12 is required. Install it or set SPIKING_RL_PYTHON to its executable." >&2
        exit 1
    fi
    "$python_command" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)' || {
        echo "SPIKING_RL_PYTHON must point to Python 3.12." >&2
        exit 1
    }
    "$python_command" -m venv --without-pip "${project_root}/.venv"
fi

"$venv_python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)' || {
    echo "The existing .venv must use Python 3.12; choose a compatible environment before continuing." >&2
    exit 1
}

# Check every direct pin and the installed dependency graph without contacting
# package indexes. A deleted package or changed requirements triggers installation.
if "$venv_python" - "$requirements" <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

try:
    version("pip")
    for line in Path(sys.argv[1]).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "--")):
            continue
        name, separator, expected = line.partition("==")
        if not separator or version(name.strip()) != expected.strip():
            raise ValueError(line)
except (PackageNotFoundError, ValueError):
    sys.exit(1)
PY
then
    if PIP_DISABLE_PIP_VERSION_CHECK=1 "$venv_python" -m pip check >/dev/null 2>&1; then
        echo "Training dependencies are ready."
        exit 0
    fi
fi

echo "Installing training dependencies into ${project_root}/.venv ..."
if command -v uv >/dev/null 2>&1; then
    uv --cache-dir "$cache_dir" pip install \
        --python "$venv_python" --link-mode copy \
        --index-strategy unsafe-best-match -r "$requirements" pip
elif "$venv_python" -m pip --version >/dev/null 2>&1; then
    "$venv_python" -m pip install -r "$requirements"
elif python3 -m pip --version >/dev/null 2>&1; then
    # pip's --python option also supports a venv created without ensurepip.
    python3 -m pip --python "$venv_python" install -r "$requirements" pip
else
    echo "Install uv or pip, then rerun this script." >&2
    exit 1
fi

"$venv_python" -m pip check
echo "Training dependencies are ready."
