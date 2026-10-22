#!/usr/bin/env bash
# This repository OWNS the shared pieces; the public mirrors run this script to copy them.
# Kept for symmetry so the same command exists in all three checkouts.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "mkct-oqs is canonical for: source/heom.py, source/config/, source/library/{qutils,fsutils,pltools,extended_heom}.py"
echo "After changing them, run in ../heomXdmrg-spin_boson and ../sh-oqs:"
echo "  bash tools/sync_from_mkct.sh && git commit -am 'chore: sync shared pieces from mkct-oqs' && git push"
