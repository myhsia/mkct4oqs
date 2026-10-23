#!/usr/bin/env bash
# Link the HEOM reference data produced in ../dmrg4oqs into ./output/data.
# The files are *_heom.npz and follow the shared save_time schema; the links are local
# (output/ is gitignored).  Missing sources are skipped, so existing data stays usable.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"        # .../mkct4oqs/source
# The sibling reference checkout: ../dmrg4oqs in a plain layout,
# ../../dmrg4oqs inside the oqs workspace.
src=""
for cand in "$here/../dmrg4oqs/source/output/data" \
            "$here/../../dmrg4oqs/source/output/data"; do
  if [ -d "$cand" ]; then src="$cand"; break; fi
done
dst="$here/output/data"
[ -d "$src" ] || { echo "no HEOM data at $src"; exit 0; }
n=0
for dir in "$src"/*/; do
  p="$(basename "$dir")"
  mkdir -p "$dst/$p"
  # prune links whose target is gone (e.g. a retired prefix)
  for f in "$dst/$p"/*.npz; do
    [ -L "$f" ] && [ ! -e "$f" ] && rm -f "$f"
  done
  for f in "$dir"*_heom.npz; do
    [ -e "$f" ] || continue
    ln -sfn "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$dst/$p/$(basename "$f")"
    n=$((n + 1))
  done
done
echo "linked $n *_heom.npz files from $src"
