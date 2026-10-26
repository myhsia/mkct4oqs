#!/usr/bin/env bash
# Link the reference correlation matrix produced in ../dmrg4oqs into ./output/data.
# The reference is one archive per config, corrmat_heom.npz (save_group schema,
# keyed by qhm); the links are local (output/ is gitignored).  Missing sources
# are skipped, so existing data stays usable.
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
[ -d "$src" ] || { echo "no reference data at $src"; exit 0; }
n=0
for dir in "$src"/*/; do
  p="$(basename "$dir")"
  mkdir -p "$dst/$p"
  # prune links whose target is gone (e.g. a retired prefix)
  for f in "$dst/$p"/*.npz; do
    [ -L "$f" ] && [ ! -e "$f" ] && rm -f "$f"
  done
  # drop the obsolete per-quantity reference links of the pre-corrmat layout
  for f in "$dst/$p"/{pop,cohe,cohem,corr,xorr}_heom.npz; do
    [ -L "$f" ] && rm -f "$f"
  done
  f="$dir"corrmat_heom.npz
  [ -e "$f" ] || continue
  ln -sfn "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$dst/$p/corrmat_heom.npz"
  n=$((n + 1))
done
echo "linked $n corrmat_heom.npz files from $src"
