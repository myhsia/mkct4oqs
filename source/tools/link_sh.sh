#!/usr/bin/env bash
# Link the surface-hopping data produced in ../sh4oqs into ./output/data.
# The files are *_fssh_*.npz and *_mash_*.npz; the links are local (output/ is
# gitignored).  Missing sources are skipped, so existing data stays usable.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"        # .../mkct4oqs/source
# The sibling sh4oqs checkout: ../sh4oqs in a plain layout, ../../sh4oqs inside
# the oqs workspace (where mkct4oqs and sh4oqs are siblings).
src=""
for cand in "$here/../sh4oqs/source/output/data" \
            "$here/../../sh4oqs/source/output/data"; do
  if [ -d "$cand" ]; then src="$cand"; break; fi
done
dst="$here/output/data"
[ -d "$src" ] || { echo "no surface-hopping data at $src"; exit 0; }
n=0
for dir in "$src"/*/; do
  p="$(basename "$dir")"
  mkdir -p "$dst/$p"
  # Merged archives first (one file per quantity and method), then any
  # remaining per-case files so partially merged data stay usable.
  for f in "$dir"*_fssh.npz "$dir"*_mash.npz "$dir"*_ehrenfest.npz \
           "$dir"*_lsc.npz "$dir"*_fssh_*.npz "$dir"*_mash_*.npz \
           "$dir"*_ehrenfest_*.npz "$dir"*_lsc_*.npz; do
    [ -e "$f" ] || continue
    ln -sfn "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$dst/$p/$(basename "$f")"
    n=$((n + 1))
  done
done
echo "linked $n surface-hopping files from $src"
