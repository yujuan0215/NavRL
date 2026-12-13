#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="$(dirname "$ROOT")"
RUNTIME=""
while (($#)); do
    case "$1" in
        --workspace) WORKSPACE="${2:?missing workspace}"; shift 2 ;;
        --runtime) RUNTIME="${2:?missing runtime}"; shift 2 ;;
        *) echo "Usage: $0 [--workspace DIR] [--runtime DIR]" >&2; exit 2 ;;
    esac
done
RUNTIME="${RUNTIME:-$WORKSPACE/runtimes/navrl-isaac51}"
RUNTIME="$(realpath -m "$RUNTIME")"
case "$RUNTIME/" in "$ROOT/"*) echo "Choose a runtime outside the repository." >&2; exit 2 ;; esac
PYTHON="$RUNTIME/.venv/bin/python"
if [[ -f "$RUNTIME/ready" ]]; then
    "$PYTHON" -m pip check
    exit
fi
umask 027
if [[ ! -d "$(dirname "$RUNTIME")" ]]; then
    install -d -m 2750 -g "${NAVRL_SHARED_GROUP:-$(id -gn)}" "$(dirname "$RUNTIME")"
fi
mkdir -p "$RUNTIME"
if [[ "${NAVRL_SHARED_GROUP:-$(id -gn)}" != "$(stat -c %G "$RUNTIME")" ]]; then
    chgrp "${NAVRL_SHARED_GROUP:-$(id -gn)}" "$RUNTIME"
fi
chmod g+rx,g+s "$RUNTIME"
export UV_PYTHON_INSTALL_DIR="$RUNTIME/python"
export UV_PYTHON_BIN_DIR="$RUNTIME/bin"
export UV_CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/uv"
require_uv() {
    command -v uv >/dev/null || { echo 'Install uv for the account performing setup and add it to PATH.' >&2; exit 1; }
}

if [[ ! -x "$PYTHON" ]]; then
    require_uv
    uv python install 3.11.13
    uv venv --python 3.11.13 --managed-python --allow-existing "$RUNTIME/.venv"
fi
if ! "$PYTHON" -m pip --version >/dev/null 2>&1; then
    require_uv
    uv pip install --python "$PYTHON" pip==25.3
fi
"$PYTHON" -m pip install pip==25.3
# Repair prefixes made by the old seeded bootstrap. Wheel is a build tool here.
"$PYTHON" -m pip uninstall -y wheel
"$PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cu128 --constraint "$ROOT/benchmark/constraints-linux-x86_64.txt" 'torch==2.7.0+cu128' 'torchvision==0.22.0+cu128'
LAB_REV=37ddf626871758333d6ed89cf64ad702aef127d0
if [[ ! -e "$RUNTIME/IsaacLab/.git" ]]; then
    git clone https://github.com/isaac-sim/IsaacLab.git "$RUNTIME/IsaacLab"
fi
if [[ "$(git -C "$RUNTIME/IsaacLab" rev-parse HEAD)" != "$LAB_REV" ]]; then
    git -C "$RUNTIME/IsaacLab" checkout --detach "$LAB_REV"
fi
"$PYTHON" -m pip install --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu128 --constraint "$ROOT/benchmark/constraints-linux-x86_64.txt" --build-constraint "$ROOT/benchmark/build-constraints.txt" -r "$ROOT/benchmark/requirements.txt"
# Load the pinned Lab source directly. Its optional livestream dependencies
# conflict with the HTTP stack pinned by the Isaac Sim 5.1 wheels.
SITE_PACKAGES="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
printf '%s\n' \
    "$RUNTIME/IsaacLab/source/isaaclab" \
    "$RUNTIME/IsaacLab/source/isaaclab_assets" \
    "$RUNTIME/IsaacLab/source/isaaclab_contrib" > "$SITE_PACKAGES/navrl_isaaclab.pth"
"$PYTHON" -I - "$RUNTIME/IsaacLab" <<'PYTHON'
import importlib.util
from pathlib import Path
import sys

import isaaclab

checkout = Path(sys.argv[1]).resolve()
for name, origin in (
    ("isaaclab", isaaclab.__file__),
    ("isaaclab_assets", getattr(importlib.util.find_spec("isaaclab_assets"), "origin", None)),
    ("isaaclab_contrib", getattr(importlib.util.find_spec("isaaclab_contrib"), "origin", None)),
):
    expected = checkout / "source" / name / name / "__init__.py"
    if not origin or Path(origin).resolve() != expected:
        raise SystemExit(f"{name} resolved to {origin!r}, expected {expected}")
    print(f"{name}: {origin}")
PYTHON
"$PYTHON" -m pip check
"$PYTHON" -m pip freeze > "$RUNTIME/resolved-dependencies.txt"
touch "$RUNTIME/ready"
