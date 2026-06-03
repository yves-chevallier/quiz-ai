"""
Split a single scanned PDF that bundles several student copies into one PDF per
copy.

The TE2 scan is a flat 50-page PDF holding five 10-page student packets (a cover
page, the printed problems, and a blank back page). The grading pipeline expects
*one student per PDF*, so this module slices the bundle into per-copy packets
before analysis.

Two strategies are available:

* fixed stride — every ``pages_per_copy`` pages start a new copy (robust when the
  packets are uniform, which is the case for TE2);
* cover detection — a callback flags the pages that look like a cover; each cover
  starts a new copy (useful when packet length varies).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import fitz  # PyMuPDF

from .utils import ensure_directory


@dataclass(frozen=True)
class CopyPacket:
    """A single extracted student copy."""

    index: int  # 1-based copy number
    pdf_path: Path
    start_page: int  # inclusive, 0-based, in the source PDF
    end_page: int  # exclusive
    page_count: int


def _boundaries_from_stride(total_pages: int, pages_per_copy: int) -> List[int]:
    """Return the 0-based start page of every copy for a fixed stride."""
    if pages_per_copy <= 0:
        raise ValueError("pages_per_copy must be a positive integer.")
    return list(range(0, total_pages, pages_per_copy))


def _boundaries_from_detector(
    pdf_path: Path,
    is_cover: Callable[[fitz.Page, int], bool],
) -> List[int]:
    """Return the 0-based start page of every copy using a cover detector."""
    starts: List[int] = []
    with fitz.open(str(pdf_path)) as doc:
        for pno in range(doc.page_count):
            if is_cover(doc[pno], pno):
                starts.append(pno)
    if not starts or starts[0] != 0:
        starts.insert(0, 0)
    return starts


def split_pdf(
    pdf_path: Path,
    output_dir: Path,
    *,
    pages_per_copy: Optional[int] = None,
    copies: Optional[int] = None,
    cover_detector: Optional[Callable[[fitz.Page, int], bool]] = None,
    prefix: str = "copy",
) -> List[CopyPacket]:
    """
    Split ``pdf_path`` into per-copy PDFs written to ``output_dir``.

    Provide exactly one boundary strategy:

    * ``pages_per_copy`` — fixed packet length;
    * ``copies`` — number of equal packets (derives ``pages_per_copy``);
    * ``cover_detector`` — callback ``(page, index) -> bool`` flagging covers.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    output_dir = ensure_directory(output_dir)

    with fitz.open(str(pdf_path)) as doc:
        total_pages = doc.page_count

    if cover_detector is not None:
        starts = _boundaries_from_detector(pdf_path, cover_detector)
    else:
        if pages_per_copy is None and copies is not None:
            if copies <= 0:
                raise ValueError("copies must be a positive integer.")
            if total_pages % copies != 0:
                raise ValueError(
                    f"{total_pages} pages do not divide evenly into {copies} copies; "
                    "pass --pages-per-copy instead."
                )
            pages_per_copy = total_pages // copies
        if pages_per_copy is None:
            raise ValueError("Provide pages_per_copy, copies, or a cover_detector.")
        starts = _boundaries_from_stride(total_pages, pages_per_copy)

    packets: List[CopyPacket] = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else total_pages
        if end <= start:
            continue
        out_path = output_dir / f"{prefix}_{i + 1:02d}.pdf"
        src = fitz.open(str(pdf_path))
        try:
            dst = fitz.open()
            dst.insert_pdf(src, from_page=start, to_page=end - 1)
            dst.save(str(out_path))
            dst.close()
        finally:
            src.close()
        packets.append(
            CopyPacket(
                index=i + 1,
                pdf_path=out_path,
                start_page=start,
                end_page=end,
                page_count=end - start,
            )
        )

    return packets
