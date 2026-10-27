#!/usr/bin/env bash
# Link the surface-hopping data produced in ../sh4oqs into ./output/data.
# The data are the merged basis correlation matrices ``corrmat_<method>.npz``
# produced by ``sh_merge.py``; the links are local (output/ is gitignored).
# Missing sources are skipped, so existing data stays usable.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"        # .../mkct4oqs/source
# The sibling sh4oqs checkout: ../sh4oqs in a plain layout,
# ../../sh4oqs inside the oqs workspace (where mkct4oqs and sh4oqs are siblings).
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
  # Prune the retired per-quantity links of the pre-corrmat layout
  # (<quantity>_<method>[_<case>].npz, targets removed by sh_merge.py --clean).
  for q in pop cohe cohem corr xorr; do
    for m in fssh mash ehrenfest lsc; do
      [ -L "$dst/$p/${q}_${m}.npz" ] && rm -f "$dst/$p/${q}_${m}.npz"
      for c in qhm qah chm cah; do
        f="$dst/$p/${q}_${m}_${c}.npz"
        [ -L "$f" ] && rm -f "$f"
      done
    done
  done
  for f in "$dst/$p"/*.npz; do
    [ -L "$f" ] && [ ! -e "$f" ] && rm -f "$f"
  done
  # Correlation-matrix archives: one per method and case (plus any labelled
  # sweep run); the observables are contracted from them at plot time.
  for f in "$dir"/corrmat_*.npz; do
    [ -e "$f" ] || continue
    ln -sfn "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$dst/$p/$(basename "$f")"
    n=$((n + 1))
  done
done
echo "linked $n corrmat_*.npz files from $src"
