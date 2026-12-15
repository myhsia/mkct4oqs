#!/usr/bin/env python3
"""Pack context/NCTCC2026/docx/ back into the submission docx, in that folder.

The docx is a zip, and its bytes depend on things a folder cannot hold: the
entry order, the timestamp on every entry, and the per-entry metadata.  Those
are pinned here, so the tree plus this file reproduce the document.  The one
binary, word/media/compare@AF.png, is not tracked; it is taken from the
generated figures.

    python3 tools/pack-docx.py            # write the docx
    python3 tools/pack-docx.py --check    # verify it matches what is on disk

A mismatch after an upgrade of Python or zlib is expected: the document is the
same, only the deflate stream differs.  The check says which case it is.
"""

import argparse
import hashlib
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TREE = ROOT / "context/NCTCC2026/docx"
# the product sits beside the parts it packs
OUT = ROOT / "context/NCTCC2026/docx/NCTCC2026Abstract_MingyuXia.docx"

# the order the entries must appear in; media last, as Word wrote it
ORDER = [
    "[Content_Types].xml",
    "_rels/.rels",
    "word/document.xml",
    "word/_rels/document.xml.rels",
    "word/header1.xml",
    "word/theme/theme1.xml",
    "word/settings.xml",
    "word/styles.xml",
    "word/webSettings.xml",
    "word/fontTable.xml",
    "docProps/core.xml",
    "docProps/app.xml",
    "word/media/compare@AF.png",
]

# parts that are generated, and where they come from
EXTERNAL = {"word/media/compare@AF.png": "source/output/figures/compare@AF.png"}

STAMP = (2026, 11, 30, 20, 0, 0)
EXT_ATTR = 0o600 << 16


def parts():
    """Yield (name, bytes) in the pinned order, checking the tree is complete."""
    # macOS leaves .DS_Store and ._* beside the parts; they are not content.
    # The packed docx is written here too, and it is the product, not a part.
    junk = lambda p: (p.name == ".DS_Store" or p.name.startswith("._")
                      or p.suffix == ".docx")
    tree_parts = {p.relative_to(TREE).as_posix() for p in TREE.rglob("*")
                  if p.is_file() and not junk(p)}
    expected = set(ORDER) - set(EXTERNAL)
    missing = sorted(expected - tree_parts)
    extra = sorted(tree_parts - expected)
    if missing or extra:
        raise SystemExit("tree does not match the pinned part list\n"
                         "  missing: %s\n  extra:   %s" % (missing, extra))
    for name in ORDER:
        if name in EXTERNAL:
            src = ROOT / EXTERNAL[name]
            if not src.exists():
                raise SystemExit("missing generated part: %s" % src)
            yield name, src.read_bytes()
        else:
            yield name, (TREE / name).read_bytes()


def build(path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts():
            info = zipfile.ZipInfo(name, date_time = STAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = EXT_ATTR
            info.create_system = 3
            z.writestr(info, data)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def content(path):
    with zipfile.ZipFile(path) as z:
        return {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}


def main():
    ap = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    ap.add_argument("--check", action = "store_true",
                    help = "build to a temporary file and compare with the docx on disk")
    args = ap.parse_args()

    if not args.check:
        build(OUT)
        print("wrote %s (%d bytes, sha256 %s)"
              % (OUT.relative_to(ROOT), OUT.stat().st_size, digest(OUT)[:16]))
        return 0

    if not OUT.exists():
        print("no %s to compare against" % OUT.relative_to(ROOT))
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        cand = Path(tmp) / "packed.docx"
        build(cand)
        if digest(cand) == digest(OUT):
            print("identical: %s (%d bytes, sha256 %s)"
                  % (OUT.relative_to(ROOT), OUT.stat().st_size,
                     digest(OUT)[:16]))
            return 0
        same_content = content(cand) == content(OUT)
        print("differs from %s" % OUT.relative_to(ROOT))
        if same_content:
            print("  every part is byte-identical, so only the encoding differs"
                  " (Python or zlib changed); the document itself is unchanged")
        else:
            a, b = content(OUT), content(cand)
            for name in ORDER:
                if a.get(name) != b.get(name):
                    print("  content differs in: %s" % name)
        return 1


if __name__ == "__main__":
    sys.exit(main())
