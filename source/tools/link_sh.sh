#!/usr/bin/env bash
# Link the FSSH surface-hopping data produced in ../sh-oqs into ./output/data.
# The files are *_fssh_*.npz; the links are local (output/ is gitignored).  Missing
# sources are skipped, so existing data stays usable.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"        # .../mkct-oqs/source
src="$here/../sh-oqs/source/output/data"
dst="$here/output/data"
[ -d "$src" ] || { echo "no surface-hopping data at $src"; exit 0; }
n=0
for dir in "$src"/*/; do
  p="$(basename "$dir")"
  mkdir -p "$dst/$p"
  for f in "$dir"*_fssh_*.npz; do
    [ -e "$f" ] || continue
    ln -sfn "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$dst/$p/$(basename "$f")"
    n=$((n + 1))
  done
done
echo "linked $n *_fssh_*.npz files from $src"
