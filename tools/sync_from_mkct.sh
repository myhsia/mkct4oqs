#!/usr/bin/env bash
# This repository OWNS the shared pieces; the public mirrors run this script to copy them.
# Kept for symmetry so the same command exists in all three checkouts.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "mkct4oqs is canonical for the compute pieces: source/reference.py, source/config/, source/library/{qutils,fsutils,paths,mre,extended_deom,corrmat}.py, source/tools/link_heom.sh. Plotting scripts and plotting modules live only in talks."
echo "After changing them, run in ../dmrg4oqs and ../sh4oqs:"
echo "  bash tools/sync_from_mkct.sh && git commit -am 'chore: sync shared pieces from mkct4oqs' && git push"
