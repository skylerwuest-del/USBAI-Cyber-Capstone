#!/usr/bin/env bash
set -euo pipefail
CAPSTONE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$CAPSTONE_ROOT"
# A bare snapshot lacks these caches. Check before any online action.
missing=0
for asset in hermes/cache/python.tar.gz hermes/cache/source.tar.gz hermes/wheels; do
    if [[ ! -e "$asset" ]]; then
        printf 'Missing demo cache: %s\n' "$asset" >&2
        missing=1
    fi
done
if [[ " $* " != *" --model-only "* && ! -f state/ubuntu-runtime-libs.tar.gz ]]; then
    echo 'Missing demo cache: state/ubuntu-runtime-libs.tar.gz' >&2
    missing=1
fi
if (( missing )); then
    echo 'This demo snapshot requires a prepared image. No downloads started.' >&2
    exit 1
fi
python3 setup.py "$@"
python3 setup_hermes.py --offline
