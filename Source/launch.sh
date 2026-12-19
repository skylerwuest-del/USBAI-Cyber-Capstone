#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
CAPSTONE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$CAPSTONE_ROOT"
CAPSTONE_PYTHON="$CAPSTONE_ROOT/hermes/python/bin/python3.12"
if [[ ! -x "$CAPSTONE_PYTHON" ]]; then
    # A host Python can report missing portable assets before starting the app.
    CAPSTONE_PYTHON=python3
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
if ! command -v "$CAPSTONE_PYTHON" >/dev/null 2>&1; then
    echo 'Cannot launch: Python is missing. Install python3, then run bash setup.sh.' >&2
    exit 1
fi
"$CAPSTONE_PYTHON" -s -B launch_check.py
if [[ $# -eq 0 ]]; then
    exec "$CAPSTONE_PYTHON" -s -B model_startup.py
fi
exec "$CAPSTONE_PYTHON" -s -B capstone.py "$@"
