"""Compose a wide page from one PDF page and a panel page.

The manuscript figures that pair a reference-scenario page with the error panel
need the first *as drawn* (a page copied, never redrawn), so the two cannot be
built in one matplotlib figure.  :func:`attach_right` places that page at the
left of a wider sheet and the panel at its right, scaled so the panel's own ink
edges meet the page's ink edges.

The panel file is expected tight-cropped (``pad_inches = 0``), so its page box
*is* its ink; the base page's ink is measured by rendering it at ``INK_DPI`` and
thresholding, which sees every label rather than only the plot frame.  When no
rasteriser is available the page box is used instead and a warning says so.
"""

import os
import shutil
import subprocess
import tempfile
import warnings

from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from pypdf.generic import ContentStream, DecodedStreamObject, NameObject

#: Resolution of the ink measurement (dpi); 300 puts one pixel at 0.24 pt.
INK_DPI = 300
#: Grey level at or below which a pixel counts as ink.
INK_LEVEL = 250


def _render(pdf_path: str, page_index: int, out_png: str) -> bool:
    """Render one page to greyscale PNG; ``False`` when no rasteriser exists."""
    gs = shutil.which("gs")
    if gs is None:
        return False
    subprocess.run(
        [gs, "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pnggray",
         f"-r{INK_DPI}", f"-dFirstPage={page_index + 1}",
         f"-dLastPage={page_index + 1}", f"-sOutputFile={out_png}", pdf_path],
        check = True, stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
    return True


def ink_box(pdf_path: str, page_index: int = 0) -> tuple[float, float, float, float]:
    """Ink bounding box ``(x0, y0, x1, y1)`` of one page, in points.

    Falls back to the page box (a warning) when the page cannot be rendered.
    """
    page = PdfReader(pdf_path).pages[page_index]
    w, h = float(page.mediabox.width), float(page.mediabox.height)
    with tempfile.TemporaryDirectory() as tmp:
        png = os.path.join(tmp, "page.png")
        if not _render(pdf_path, page_index, png):
            warnings.warn(f"{pdf_path}: no rasteriser (gs); using the page box",
                          stacklevel = 2)
            return 0.0, 0.0, w, h
        im = Image.open(png).convert("L")
        mask = im.point(lambda v: 255 if v <= INK_LEVEL else 0)
        x0, y0, x1, y1 = mask.getbbox()
    k = 72.0 / INK_DPI
    # PIL's y axis runs down from the top; the page's runs up from the bottom.
    return x0 * k, (im.height - y1) * k, x1 * k, (im.height - y0) * k


def strip_ground(page, reader) -> None:
    """Remove the page's white fills, so it has no paper of its own.

    A generator that saves with an opaque figure patch, and older figures whose
    axes carried their own white patch, paint filled white paths; on a coloured
    background (a beamer frame) those are white boxes.  Each fill whose colour is
    white is turned into an unpainted path end (``f`` -> ``n``, ``b``/``B`` ->
    ``S``), which keeps the path, its clip and every graphics-state operator in
    place -- only the paint goes.  Strokes, glyphs and non-white fills are
    untouched.
    """
    try:
        cs = ContentStream(page.get_contents(), reader)
    except Exception:
        return
    ops = list(cs.operations)
    white = False
    changed = False
    for i, (operands, op) in enumerate(ops):
        if op in (b"g", b"rg", b"k"):
            white = bool(operands) and all(abs(float(v) - 1.0) < 1e-6
                                           for v in operands)
            continue
        if not white:
            continue
        if op in (b"f", b"f*"):
            ops[i] = (operands, b"n")
            changed = True
        elif op in (b"b", b"B", b"b*", b"B*"):
            ops[i] = (operands, b"S")
            changed = True
    if not changed:
        return
    cs.operations = ops
    stream = DecodedStreamObject()
    stream.set_data(cs.get_data())
    page[NameObject("/Contents")] = stream


def attach_right(base_pdf: str, page_index: int, panel_pdf: str,
                 gap_in: float, out_pdf: str, front_pdf: str | None = None,
                 match: str = "ink", width_pt: float | None = None) -> int:
    """Write ``out_pdf`` = ``front_pdf``'s pages, then base page + panel.

    ``base_pdf``'s page ``page_index`` keeps its size at the left; the single
    page of ``panel_pdf`` is scaled uniformly and placed ``gap_in`` inches to the
    right.  ``match = "ink"`` scales the panel's ink to the base's ink box (a
    plotted panel); ``match = "page"`` scales its page so the two pages are the
    same height, which is what a legend column needs: its frame is drawn at the
    body's panel band and must stay there.  Every page written here has its white ground stripped, so the sheet
    is strokes and glyphs only.  Returns the composed page's width in points.
    """
    base_reader = PdfReader(base_pdf)
    panel_reader = PdfReader(panel_pdf)
    base = base_reader.pages[page_index]
    panel = panel_reader.pages[0]
    bw, bh = float(base.mediabox.width), float(base.mediabox.height)
    pw, ph = float(panel.mediabox.width), float(panel.mediabox.height)
    if width_pt is not None:
        # a panel fitted to an explicit ink width, its height following the
        # aspect; used to make the error panel as wide as a body column
        x0, y0, x1, _ = ink_box(panel_pdf, 0)
        scale = width_pt / (x1 - x0)
        ink_y0 = y0
        bw_panel = width_pt
    elif match == "page":
        ink_y0, ink_y1 = 0.0, bh
        scale = bh / ph
    else:
        _, ink_y0, _, ink_y1 = ink_box(base_pdf, page_index)
        scale = (ink_y1 - ink_y0) / ph
    gap = gap_in * 72.0
    width = bw + gap + (bw_panel if width_pt is not None else pw * scale)
    for pg, rd in ((base, base_reader), (panel, panel_reader)):
        strip_ground(pg, rd)
    page = PageObject.create_blank_page(width = width, height = bh)
    page.merge_transformed_page(base, Transformation())
    page.merge_transformed_page(
        panel, Transformation().scale(scale).translate(bw + gap, ink_y0))
    writer = PdfWriter()
    if front_pdf is not None:
        front_reader = PdfReader(front_pdf)
        for p in front_reader.pages:
            strip_ground(p, front_reader)
            writer.add_page(p)
    writer.add_page(page)
    with open(out_pdf, "wb") as f:
        writer.write(f)
    return width


def strip_file(path: str, out_path: str | None = None) -> int:
    """Strip every page of ``path`` of its white ground; returns the page count.

    Rewrites in place by default (through a temporary file), for the figures
    another script produced before pages were drawn without an artboard; a
    regenerated figure already comes out transparent, so this is the repair for
    old artefacts rather than the usual path.
    """
    reader = PdfReader(path)
    writer = PdfWriter()
    for p in reader.pages:
        strip_ground(p, reader)
        writer.add_page(p)
    target = out_path or path
    if out_path is None:
        with tempfile.NamedTemporaryFile(dir = os.path.dirname(path),
                                         suffix = ".pdf", delete = False) as tmp:
            tmp_path = tmp.name
        writer.write(tmp_path)
        os.replace(tmp_path, path)
    else:
        writer.write(target)
    return len(reader.pages)
