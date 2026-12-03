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


def append_page(pdf_path: str, page_pdf: str) -> None:
    """Append the single page of ``page_pdf`` to ``pdf_path``."""
    writer = PdfWriter()
    for p in PdfReader(pdf_path).pages:
        writer.add_page(p)
    writer.add_page(PdfReader(page_pdf).pages[0])
    with open(pdf_path, "wb") as f:
        writer.write(f)


def attach_right(base_pdf: str, page_index: int, panel_pdf: str,
                 gap_in: float, out_pdf: str, front_pdf: str | None = None) -> int:
    """Write ``out_pdf`` = ``front_pdf``'s pages, then base page + panel.

    ``base_pdf``'s page ``page_index`` keeps its size at the left; the single
    page of ``panel_pdf`` is scaled uniformly so its top and bottom edges meet
    the base page's ink top and bottom, and placed ``gap_in`` inches to the
    right.  Returns the composed page's width in points.
    """
    base = PdfReader(base_pdf).pages[page_index]
    panel = PdfReader(panel_pdf).pages[0]
    bw, bh = float(base.mediabox.width), float(base.mediabox.height)
    pw, ph = float(panel.mediabox.width), float(panel.mediabox.height)
    _, ink_y0, _, ink_y1 = ink_box(base_pdf, page_index)
    scale = (ink_y1 - ink_y0) / ph
    gap = gap_in * 72.0
    width = bw + gap + pw * scale
    page = PageObject.create_blank_page(width = width, height = bh)
    page.merge_transformed_page(base, Transformation())
    page.merge_transformed_page(
        panel, Transformation().scale(scale).translate(bw + gap, ink_y0))
    writer = PdfWriter()
    if front_pdf is not None:
        for p in PdfReader(front_pdf).pages:
            writer.add_page(p)
    writer.add_page(page)
    with open(out_pdf, "wb") as f:
        writer.write(f)
    return width
