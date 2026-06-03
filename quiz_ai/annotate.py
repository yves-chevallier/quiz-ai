"""Annotate a PDF with feedback icons and comments at question anchors."""

from __future__ import annotations

import contextlib
import io
import logging
import re
import urllib.parse
import urllib.request
import zipfile
from xml.sax import saxutils
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Tuple, Union

import fitz  # PyMuPDF
from reportlab import rl_config
from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.colors import Color
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ReportLab (move these to top-level to avoid import-outside-toplevel)
from reportlab.pdfgen import canvas
from reportlab.platypus import Frame, KeepInFrame, Paragraph

# svglib
from svglib.svglib import svg2rlg

from .anchors import Anchors  # type: ignore[reportMissingImports]

LOGGER = logging.getLogger(__name__)

SCRIPT_PATH = Path(__file__).parent.resolve()
FONT_STORAGE_DIR = SCRIPT_PATH / "assets" / "fonts"
FONT_HAND_FILENAME = "IndieFlower-Regular.ttf"
FONT_HAND_PATH = FONT_STORAGE_DIR / FONT_HAND_FILENAME
FontSource = Tuple[str, Optional[str]]
FONT_HAND_REMOTE_SOURCES: Tuple[FontSource, ...] = (
    ("https://fonts.cdnfonts.com/s/16010/IndieFlower-Regular.ttf", None),
    ("https://fonts.google.com/download?family=Indie%20Flower", FONT_HAND_FILENAME),
    ("https://raw.githubusercontent.com/google/fonts/main/ofl/indieflower/IndieFlower-Regular.ttf", None),
)
FONT_HAND_STYLESHEETS: Tuple[str, ...] = (
    "https://fonts.cdnfonts.com/css/indie-flower",
)
PREFERRED_FONT_EXTENSIONS: Tuple[str, ...] = (".ttf", ".otf")

# Geometry/appearance constants
PT_TO_MM = 25.4 / 72.0
LEFT_MARGIN_MM = 1.0
RIGHT_MARGIN_MM = 0.0
GAP_ABOVE_NEXT_ANCHOR_MM = 5.0
BOTTOM_MARGIN_MM = 10.0
ICON_SIZE_MM = 3.0
ICON_OFFSET_X_MM = 4.0
ICON_OFFSET_Y_MM = 5.0
TEXT_PADDING_MM = 0.0
PEN_COLOR = (0.85, 0.10, 0.10)
ICON_EXTRA_SHIFT_X_MM = 5.0
ANNOTATION_EXTRA_WIDTH_MM = 10.0  # Extend comment boxes by 1cm


@dataclass(frozen=True)
class MarkItem:
    """Represents a mark (text stamp) on the PDF."""

    kind: Literal["mark"]
    x_mm: float
    y_mm: float
    text: str
    fontsize: int
    align: Literal["left", "center", "right"] = "center"


@dataclass(frozen=True)
class SvgItem:
    """
    Represents an SVG image on the PDF.
    """

    kind: Literal["svg"]
    path: Path
    x_mm: float
    y_mm: float
    w_mm: float
    h_mm: float
    color: Tuple[float, float, float]


@dataclass(frozen=True)
class TextBoxItem:
    """
    Represents a text box on the PDF.
    """

    kind: Literal["textbox"]
    x_mm: float
    y_mm: float
    w_mm: float
    h_mm: float
    pad_mm: float
    text: str
    fontSize: int
    align: int  # TA_LEFT/TA_RIGHT/TA_CENTER
    overflow: Literal["shrink", "truncate"]  # whatever you use


OverlayItem = Union[MarkItem, SvgItem, TextBoxItem]


@dataclass(frozen=True)
class Feedback:
    """Single feedback item mapped to a question id (anchor qnum)."""

    id: int
    status: Literal["correct", "incorrect", "partial", "unknown"]
    comment: str
    awarded_points: Optional[float] = None
    max_points: Optional[float] = None
    awarded_ratio: Optional[float] = None
    flags: Tuple[str, ...] = ()

    def is_correct(self) -> bool:
        return self.status == "correct"

    def has_partial_credit(self) -> bool:
        ratio = self._ratio()
        return ratio is not None and 0.0 < ratio < 1.0

    def score_display(self) -> Optional[str]:
        """Return an x/y style score for partial credit, if available."""
        if not self.has_partial_credit():
            return None

        if self.awarded_points is not None and self.max_points not in (None, 0):
            awarded = _format_points(round(self.awarded_points * 2.0) / 2.0)
            maximum = _format_points(self.max_points or 0.0)
            return f"{awarded}/{maximum}"

        ratio = self._ratio()
        if ratio is None:
            return None
        frac = Fraction(ratio).limit_denominator(20)
        return f"{frac.numerator}/{frac.denominator}"

    def _ratio(self) -> Optional[float]:
        if self.awarded_points is not None and self.max_points not in (None, 0):
            if self.max_points:
                return self.awarded_points / self.max_points
        if self.awarded_ratio is not None:
            return self.awarded_ratio
        return None

    def has_icon(self) -> bool:
        # Only show icons for full correctness or incorrectness.
        return self.status in {"correct", "incorrect"}


def _format_points(value: float) -> str:
    rounded = round(value)
    if abs(value - rounded) < 1e-6:
        return str(int(rounded))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _resolve_asset_path(path: Path) -> Path:
    """Return an absolute path for bundled assets while respecting user overrides."""
    if path.is_absolute():
        return path
    if path.exists():
        return path
    candidate = SCRIPT_PATH / path
    if candidate.exists():
        return candidate
    return path


def _download_bytes(url: str) -> Optional[bytes]:
    """Download raw bytes from a URL."""
    try:
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; quiz-ai/1.0)",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read()
    except Exception as exc:  # pragma: no cover - defensive
        LOGGER.warning("Unable to fetch font from %s: %s", url, exc)
        return None


def _write_bytes(destination: Path, data: bytes) -> bool:
    """Safely write bytes to disk."""
    if not data:
        LOGGER.warning("Empty font payload for %s", destination)
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")
    try:
        tmp_path.write_bytes(data)
        tmp_path.replace(destination)
    except OSError as exc:
        LOGGER.warning("Unable to store font at %s: %s", destination, exc)
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        return False

    return True


def _download_file(url: str, destination: Path) -> bool:
    """Download a remote resource to destination, returning success."""
    data = _download_bytes(url)
    if data is None:
        return False
    return _write_bytes(destination, data)


def _download_font_from_zip(url: str, member: str, destination: Path) -> bool:
    """Download a ZIP archive containing fonts and extract the requested member."""
    data = _download_bytes(url)
    if data is None:
        return False

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            with archive.open(member) as handle:
                font_bytes = handle.read()
    except KeyError:
        LOGGER.warning("Font %s not found in archive from %s", member, url)
        return False
    except (zipfile.BadZipFile, OSError) as exc:
        LOGGER.warning("Invalid font archive from %s: %s", url, exc)
        return False

    return _write_bytes(destination, font_bytes)


def _download_font_from_stylesheets(
    urls: Iterable[str],
    destination: Path,
    *,
    preferred_extensions: Tuple[str, ...] = PREFERRED_FONT_EXTENSIONS,
) -> bool:
    """Fetch a stylesheet and download the first matching font asset."""
    for sheet_url in urls:
        css_bytes = _download_bytes(sheet_url)
        if css_bytes is None:
            continue
        try:
            css_text = css_bytes.decode("utf-8")
        except UnicodeDecodeError:
            css_text = css_bytes.decode("latin-1", errors="ignore")

        raw_urls = re.findall(r"url\(([^)]+)\)", css_text)
        candidates: List[Tuple[str, str]] = []
        for raw in raw_urls:
            cleaned = raw.strip().strip('\'"')
            if not cleaned:
                continue
            absolute = urllib.parse.urljoin(sheet_url, cleaned)
            parsed = urllib.parse.urlparse(absolute)
            ext = Path(parsed.path).suffix.lower()
            if not ext:
                continue
            candidates.append((ext, absolute))

        for ext in preferred_extensions:
            for candidate_ext, candidate_url in candidates:
                if candidate_ext == ext and _download_file(candidate_url, destination):
                    return True

    return False


def _ensure_font_cached(font_path: Path, sources: Iterable[FontSource]) -> Path:
    """Ensure the handwriting font is available locally."""
    if font_path.exists() and font_path.stat().st_size > 0:
        return font_path

    if _download_font_from_stylesheets(FONT_HAND_STYLESHEETS, font_path):
        return font_path

    for url, member in sources:
        if member:
            if _download_font_from_zip(url, member, font_path):
                return font_path
        elif _download_file(url, font_path):
            return font_path

    return font_path


def _resolve_font_path(font_path: Path | None) -> Path:
    candidate: Optional[Path] = None
    if font_path is not None:
        candidate = _resolve_asset_path(font_path)
        if candidate.exists():
            return candidate
    default_font = _ensure_font_cached(FONT_HAND_PATH, FONT_HAND_REMOTE_SOURCES)
    if default_font.exists():
        return default_font
    if candidate is not None:
        return candidate
    return FONT_HAND_PATH


def _maybe_float(value: object) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _get_value(data: object, key: str) -> object:
    if isinstance(data, dict):
        return data.get(key)
    return getattr(data, key, None)


def _collect_flags(payload: object) -> Tuple[str, ...]:
    raw = _get_value(payload, "flags")
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple, set)):
        return tuple(str(item).strip() for item in raw if str(item).strip())
    text = str(raw).strip()
    return (text,) if text else ()


def _first_sentences(text: str, max_sentences: int = 2) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    selected = " ".join(sentences[:max_sentences]).strip()
    return selected or cleaned


def _truncate_text(text: str, max_length: int = 240) -> str:
    if len(text) <= max_length:
        return text
    truncated = text[: max_length - 1].rstrip()
    return truncated + "…"


def _summarise_comment(
    *,
    status: str,
    comment_text: object,
    remarks: object,
    justification: object,
    flags: Tuple[str, ...],
) -> str:
    status = (status or "").lower()

    def _to_text(value: object) -> str:
        if value is None:
            return ""
        return str(value).strip()

    candidates = []
    # Prioritise remarks, then comment, then justification.
    for source in (_to_text(remarks), _to_text(comment_text), _to_text(justification)):
        if source:
            candidates.append(source)

    summary = ""
    for candidate in candidates:
        summary = _first_sentences(candidate, max_sentences=2)
        if summary:
            break

    if not summary and flags:
        summary = _first_sentences("; ".join(flags), max_sentences=1)

    if status == "correct" and not flags:
        return ""

    if not summary:
        return ""

    return _truncate_text(summary, max_length=200)


def _grade_stamp_item(
    page_w_mm: float,
    page_h_mm: float,
    overall_points: Tuple[float, float],
) -> Optional[MarkItem]:
    obtained, total = overall_points
    try:
        total = float(total)
        obtained = float(obtained)
    except (TypeError, ValueError):
        return None
    if total <= 0:
        return None
    ratio = max(0.0, min(1.0, obtained / total))
    note = round((ratio * 5.0) + 1.0, 1)
    x_mm = max(0.0, page_w_mm - 70.0)
    y_mm = max(0.0, page_h_mm - 50.0)
    return MarkItem(
        kind="mark",
        x_mm=x_mm,
        y_mm=y_mm,
        text=f"{note:.1f}",
        fontsize=45,
        align="left",
    )


def _register_hand_font(c: canvas.Canvas, font_path: Path | None = None) -> None:
    """Register a handwriting font if available; fallback to Helvetica."""
    font_to_use = _resolve_font_path(font_path)
    try:
        if font_to_use.exists():
            pdfmetrics.registerFont(TTFont("HandFont", str(font_to_use)))
            c.setFont("HandFont", 14)
        else:
            c.setFont("Helvetica", 12)
    except (OSError, RuntimeError, ValueError):
        c.setFont("Helvetica", 12)


def _recolor_drawing(drawing, rgb: Tuple[float, float, float]) -> None:
    """Recursively apply fill/stroke colors to an svglib drawing."""
    if hasattr(drawing, "contents"):
        for elem in drawing.contents:
            _recolor_drawing(elem, rgb)
    if hasattr(drawing, "fillColor"):
        drawing.fillColor = colors.Color(*rgb)
    if hasattr(drawing, "strokeColor"):
        drawing.strokeColor = colors.Color(*rgb)


def _overlay_pdf(
    page_size_pts: Tuple[float, float],
    items: List[OverlayItem],
    *,
    font_path: Path | None = None,
) -> bytes:
    """Build a one-page overlay PDF (bottom-left origin)."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=page_size_pts)

    rl_config.warnOnMissingFontGlyphs = False
    _register_hand_font(c, font_path=font_path)

    base_style = ParagraphStyle(
        name="base",
        fontName="HandFont",  # ReportLab will fallback if not registered
        fontSize=10,
        leading=12,
        alignment=TA_LEFT,
        spaceBefore=0,
        spaceAfter=0,
        textColor=Color(*PEN_COLOR),
    )

    def to_xy(x_mm: float, y_mm: float) -> Tuple[float, float]:
        return (x_mm * mm, y_mm * mm)

    for it in items:
        if isinstance(it, MarkItem):
            x, y = to_xy(it.x_mm, it.y_mm)
            c.setFillColorRGB(*PEN_COLOR)
            try:
                c.setFont("HandFont", it.fontsize)
            except (ValueError, RuntimeError):
                c.setFont("Helvetica-Bold", it.fontsize)
            if it.align == "left":
                c.drawString(x, y, it.text)
            elif it.align == "right":
                c.drawRightString(x, y, it.text)
            else:
                c.drawCentredString(x, y, it.text)

        elif isinstance(it, SvgItem):
            x, y = to_xy(it.x_mm, it.y_mm)
            drawing: Optional[Drawing] = svg2rlg(str(it.path))
            if drawing is None:
                # Skip silently if the SVG cannot be parsed
                continue

            bw = max(drawing.minWidth(), 1e-6)
            bh = max(drawing.height, 1e-6)
            sx = (it.w_mm * mm) / bw
            sy = (it.h_mm * mm) / bh
            drawing.scale(sx, sy)

            # Recolor recursively
            def recolor(d):
                if hasattr(d, "contents"):
                    for e in d.contents:
                        recolor(e)
                if hasattr(d, "fillColor"):
                    d.fillColor = colors.Color(*it.color)
                if hasattr(d, "strokeColor"):
                    d.strokeColor = colors.Color(*it.color)

            recolor(drawing)
            renderPDF.draw(drawing, c, x, y)

        elif isinstance(it, TextBoxItem):
            x, y = to_xy(it.x_mm, it.y_mm)
            w = it.w_mm * mm
            h = it.h_mm * mm
            pad = it.pad_mm * mm

            px = x + pad
            py = y + pad
            pw = max(0.0, w - 2 * pad)
            ph = max(0.0, h - 2 * pad)

            st = ParagraphStyle(
                name="box",
                parent=base_style,
                fontSize=it.fontSize,
                leading=int(1.2 * it.fontSize),
                alignment=it.align,
            )

            # Escape so C++ snippets (e.g. "vector<thread>", "a & b") in the
            # feedback are not parsed as ReportLab inline markup; keep explicit
            # line breaks.
            safe_text = saxutils.escape(it.text).replace("\n", "<br/>")
            story = [Paragraph(safe_text, st)]
            kif = KeepInFrame(pw, ph, story, mode=it.overflow)
            Frame(px, py, pw, ph, showBoundary=0).addFromList([kif], c)

    c.showPage()
    c.save()
    return buf.getvalue()


def _items_from_anchors_for_page(
    anchors_mm: List[Dict[str, float]],
    feedback_by_id: Dict[int, Feedback],
    check_svg: Path,
    cross_svg: Path,
    *,
    page_w_mm: float | None = None,
    page_h_mm: float | None = None,
) -> List[OverlayItem]:
    """Build overlay items for one page from anchors and feedback mapping."""
    items: List[OverlayItem] = []
    if not anchors_mm:
        return items

    for j, a in enumerate(anchors_mm):
        qnum = int(a["qnum"])  # type: ignore[index]
        fb = feedback_by_id.get(qnum)
        if not fb:
            continue

        x_mm = float(a["x_mm"])  # type: ignore[index]
        y_mm = float(a["y_mm"])  # type: ignore[index]

        if j + 1 < len(anchors_mm):
            y_next = float(anchors_mm[j + 1]["y_mm"])  # type: ignore[index]
        else:
            y_next = BOTTOM_MARGIN_MM

        top_y = y_mm
        bottom_y = max(0.0, y_next + GAP_ABOVE_NEXT_ANCHOR_MM)
        if bottom_y >= top_y:
            continue

        h = top_y - bottom_y
        base_width = max(0.0, max(LEFT_MARGIN_MM, x_mm - RIGHT_MARGIN_MM) - LEFT_MARGIN_MM)
        w = base_width + ANNOTATION_EXTRA_WIDTH_MM
        if page_w_mm is not None:
            w = min(w, max(0.0, page_w_mm - LEFT_MARGIN_MM))
        if w <= 0.1 or h <= 0.1:
            continue

        icon_path = check_svg if fb.is_correct() else cross_svg
        icon_x = x_mm - ICON_OFFSET_X_MM + ICON_EXTRA_SHIFT_X_MM
        icon_y = top_y - ICON_OFFSET_Y_MM

        if fb.has_icon():
            items.append(
                SvgItem(
                    kind="svg",
                    path=icon_path,
                    x_mm=icon_x,
                    y_mm=icon_y,
                    w_mm=ICON_SIZE_MM,
                    h_mm=ICON_SIZE_MM,
                    color=PEN_COLOR,
                )
            )

        score_text = fb.score_display()
        comment_text = fb.comment.strip()
        if fb.has_partial_credit() and score_text:
            # Show the score close to the anchor, using a smaller font size.
            if fb.has_icon():
                score_center_x = icon_x + (ICON_SIZE_MM / 2.0)
                score_y = icon_y - (ICON_SIZE_MM * 0.65)
            else:
                score_center_x = x_mm
                score_y = top_y - (ICON_OFFSET_Y_MM * 0.6)
            items.append(
                MarkItem(
                    kind="mark",
                    x_mm=score_center_x,
                    y_mm=score_y,
                    text=score_text,
                    fontsize=9,
                )
            )
            if comment_text:
                comment_text = f"{score_text}\n\n{comment_text}"
            else:
                comment_text = score_text

        if comment_text:
            items.append(
                TextBoxItem(
                    kind="textbox",
                    x_mm=LEFT_MARGIN_MM,
                    y_mm=bottom_y,
                    w_mm=w,
                    h_mm=max(0.0, h - 3.0),
                    pad_mm=0.0,
                    text=comment_text,
                    fontSize=10,
                    align=TA_LEFT,
                    overflow="shrink",
                )
            )

    return items


def _normalize_feedback(
    feedback: Iterable[Dict[str, object]] | Iterable[Feedback],
) -> Dict[int, Feedback]:
    """Normalise a feedback iterable into a mapping ``question_id -> Feedback``."""
    fb_map: Dict[int, Feedback] = {}
    for f in feedback:
        if isinstance(f, Feedback):
            fb_map[f.id] = f
            continue

        fid_raw = _get_value(f, "id")
        if fid_raw is None:
            raise ValueError("Feedback entry is missing required field 'id'.")
        try:
            fid = int(fid_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid feedback id: {fid_raw!r}") from exc
        status = str(_get_value(f, "status") or "").lower()
        if status not in {"correct", "incorrect", "partial"}:
            # Fall back to legacy boolean flags
            legacy_correct = _get_value(f, "correct")
            if isinstance(legacy_correct, bool):
                status = "correct" if legacy_correct else "incorrect"
            else:
                status = "unknown"

        awarded_points = _maybe_float(_get_value(f, "awarded_points"))
        max_points = _maybe_float(_get_value(f, "max_points"))
        awarded_ratio = _maybe_float(_get_value(f, "awarded_ratio"))

        flags = _collect_flags(f)

        comment = _summarise_comment(
            status=status,
            comment_text=_get_value(f, "comment"),
            remarks=_get_value(f, "remarks"),
            justification=_get_value(f, "justification"),
            flags=flags,
        )

        if status == "correct" and not flags:
            # Keep correct answers silent unless a special flag applies.
            comment = ""

        fb_map[fid] = Feedback(
            id=fid,
            status=status,  # type: ignore[arg-type]
            comment=comment,
            awarded_points=awarded_points,
            max_points=max_points,
            awarded_ratio=awarded_ratio,
            flags=flags,
        )
    return fb_map


def annotate_pdf(
    pdf_input: Path,
    pdf_output: Path,
    anchors: Anchors,
    feedback: Iterable[Dict[str, object]] | Iterable[Feedback],
    *,
    overall_points: Optional[Tuple[float, float]] = None,
    font_path: Optional[Path] = None,
    check_icon: Path = Path("assets/glyphs/check.svg"),
    cross_icon: Path = Path("assets/glyphs/cross.svg"),
) -> None:
    """
    Annotate `pdf_input` with icons/comments based on `anchors` and `feedback`, and save to `pdf_output`.

    Parameters
    ----------
    pdf_input : Path
        Source PDF to annotate.
    pdf_output : Path
        Destination PDF file path.
    anchors : Anchors
        Pydantic schema produced by the extraction step.
    feedback : iterable of dicts or Feedback
        Each element must provide at least an ``id`` and ``status`` (``correct``,
        ``incorrect`` or ``partial``) plus optional ``awarded_points``,
        ``max_points``, ``awarded_ratio`` and textual feedback (``comment``,
        ``remarks``, ``justification``).
    overall_points : Optional[Tuple[float, float]]
        Tuple ``(points_obtenus, points_totaux)`` to display the hybrid grade on the first page.
    font_path : Optional[Path]
        Optional path to a TTF font used for text rendering. Falls back to the bundled handwriting font.
    check_icon : Path
        Path to the SVG icon for correct answers.
    cross_icon : Path
        Path to the SVG icon for incorrect answers.
    """
    font_path_resolved = _resolve_font_path(font_path)
    check_icon = _resolve_asset_path(check_icon)
    cross_icon = _resolve_asset_path(cross_icon)

    # Normalize feedback into a mapping by question id
    fb_map = _normalize_feedback(feedback)

    doc = fitz.open(str(pdf_input))
    try:
        # Loop by explicit index to avoid Pylance complaints about fitz.Document iterability
        for pno in range(len(doc)):
            page = doc[pno]
            page_w_mm = page.rect.width * PT_TO_MM
            page_h_mm = page.rect.height * PT_TO_MM
            extra_items: List[OverlayItem] = []
            if pno == 0 and overall_points:
                stamp = _grade_stamp_item(page_w_mm, page_h_mm, overall_points)
                if stamp:
                    extra_items.append(stamp)

            # Find the matching page entry in anchors (O(n) is fine; page count is small)
            page_entry = next((p for p in anchors.pages if p.page_index == pno), None)
            if not page_entry or not page_entry.anchors_mm:
                if extra_items:
                    ov_pdf = _overlay_pdf(
                        (page.rect.width, page.rect.height),
                        items=extra_items,
                        font_path=font_path_resolved,
                    )
                    ov = fitz.open("pdf", ov_pdf)
                    page.show_pdf_page(page.rect, ov, 0)
                    ov.close()
                continue

            # anchors_mm are Pydantic models; convert to dicts for generic handling
            anchors_mm = [a.model_dump() for a in page_entry.anchors_mm]

            items = _items_from_anchors_for_page(
                page_w_mm=page_w_mm,
                page_h_mm=page_h_mm,
                anchors_mm=anchors_mm,
                feedback_by_id=fb_map,
                check_svg=check_icon,
                cross_svg=cross_icon,
            )
            if extra_items:
                items = extra_items + items
            if not items:
                continue

            ov_pdf = _overlay_pdf(
                (page.rect.width, page.rect.height),
                items=items,
                font_path=font_path_resolved,
            )
            ov = fitz.open("pdf", ov_pdf)
            page.show_pdf_page(page.rect, ov, 0)
            ov.close()

        doc.save(str(pdf_output))
    finally:
        doc.close()


# Geometry constants for left-margin (anchorless) annotation.
# The exam uses a ~24 mm left margin; the question number sits at its right
# edge. We place the icon/score in that margin *just left of the number* so the
# mark reads as belonging to the question, and flow the comment down the margin.
MARGIN_ICON_X_MM = 16.5  # icon left edge — its right edge lands ~3 mm before the number
MARGIN_SCORE_X_MM = 16.5  # partial-score x, same column as the icon
MARGIN_TEXT_X_MM = 1.5  # left start of the comment column
MARGIN_WIDTH_MM = 22.0  # comment column width (fits inside the left margin)
MARGIN_ICON_SIZE_MM = 5.0
MARGIN_TOP_PAD_MM = 1.0  # gap above the marker line
MARGIN_BOTTOM_FRACTION = 0.93  # treat the bottom 7% of the page as footer


@dataclass(frozen=True)
class _Located:
    """A question's resolved marker position on a page (normalized, top-left)."""

    qid: int
    page_index: int
    marker_y: float  # 0 = top of page, 1 = bottom
    legibility: str = ""  # "high" | "medium" | "low" | ""
    kind: str = ""  # "mcq" | "fillin" | "open" | "other" | ""


OCR_FLAG_TEXT = "Lecture difficile (à vérifier)"

# Cover "Score" table: normalized (top-left) position of the Score-column cells,
# measured on the printed cover. Rows: Connaissances, Analyse, Programmation,
# Total. The layout is identical on every copy; the cells are large enough to
# absorb the small per-scan skew.
COVER_SCORE_X_NORM = 0.622
COVER_SCORE_ROW_Y_NORM = (0.498, 0.520, 0.542, 0.564)
COVER_SCORE_FONTSIZE = 12


def section_obtained_from_grades(grades: Dict[str, object]) -> List[Optional[float]]:
    """
    Sum awarded points per exam section for the cover Score table.

    Questions are grouped by the leading number of their ``label`` (``1(a)`` →
    section 1, …). Returns ``[sec1, sec2, sec3, total]`` (obtained points), with
    ``None`` for a section that has no graded question.
    """
    sums: Dict[int, float] = {}
    questions = grades.get("questions") if isinstance(grades, dict) else None
    for q in questions or []:
        if not isinstance(q, dict):
            continue
        label = str(q.get("label") or "")
        head = label.split("(")[0].strip()
        if not head.isdigit():
            continue
        try:
            awarded = float(q.get("awarded_points") or 0.0)
        except (TypeError, ValueError):
            awarded = 0.0
        sums[int(head)] = sums.get(int(head), 0.0) + awarded

    rows: List[Optional[float]] = [sums.get(i) for i in (1, 2, 3)]
    total = sum(v for v in sums.values()) if sums else None
    rows.append(total)
    return rows


def _cover_score_items(page_w_mm: float, page_h_mm: float, scores: List[Optional[float]]) -> List[MarkItem]:
    """Build the Score-column marks for the cover table."""
    items: List[MarkItem] = []
    x_mm = COVER_SCORE_X_NORM * page_w_mm
    for i, value in enumerate(scores[: len(COVER_SCORE_ROW_Y_NORM)]):
        if value is None:
            continue
        y_mm = page_h_mm * (1.0 - COVER_SCORE_ROW_Y_NORM[i]) - 1.5
        items.append(
            MarkItem(
                kind="mark",
                x_mm=x_mm,
                y_mm=y_mm,
                text=_format_points(round(float(value) * 2.0) / 2.0),
                fontsize=COVER_SCORE_FONTSIZE,
                align="center",
            )
        )
    return items


def _items_for_margin(
    fb: Feedback,
    *,
    marker_y: float,
    next_marker_y: float,
    page_h_mm: float,
    check_svg: Path,
    cross_svg: Path,
    legibility: str = "",
    kind: str = "",
) -> List[OverlayItem]:
    """
    Build overlay items for one question, laid out in the page's LEFT margin and
    vertically anchored on the printed question number (``marker_y``).

    ``marker_y``/``next_marker_y`` use a TOP-LEFT origin; the overlay canvas uses
    a BOTTOM-LEFT origin, so y is flipped here. ``next_marker_y`` bounds how far
    down the comment may extend (the next question on the same page).
    """
    marker_y = max(0.0, min(1.0, marker_y))
    # `marker_y` points at the printed number's line. The overlay uses a
    # bottom-left origin, so the line sits at this height; the icon/score are
    # vertically *centered* on it (rather than hanging below) so they line up
    # with the question number.
    line_mm = page_h_mm * (1.0 - marker_y)
    next_line_mm = page_h_mm * (1.0 - min(next_marker_y, MARGIN_BOTTOM_FRACTION))

    items: List[OverlayItem] = []
    have_top_mark = False

    # Icon for fully correct / incorrect answers, beside the question number.
    if fb.has_icon():
        icon_path = check_svg if fb.is_correct() else cross_svg
        items.append(
            SvgItem(
                kind="svg",
                path=icon_path,
                x_mm=MARGIN_ICON_X_MM,
                y_mm=line_mm - MARGIN_ICON_SIZE_MM / 2.0,  # centered on the number line
                w_mm=MARGIN_ICON_SIZE_MM,
                h_mm=MARGIN_ICON_SIZE_MM,
                color=PEN_COLOR,
            )
        )
        have_top_mark = True

    # Partial-credit score, e.g. "1/3", on the marker line beside the number.
    score_text = fb.score_display()
    if fb.has_partial_credit() and score_text:
        items.append(
            MarkItem(
                kind="mark",
                x_mm=MARGIN_SCORE_X_MM,
                y_mm=line_mm - 1.6,  # text baseline roughly centered on the line
                text=score_text,
                fontsize=11,
                align="left",
            )
        )
        have_top_mark = True

    # Comment underneath, filling the margin band down to the next question.
    # Flag low-legibility answers so the teacher double-checks the OCR reading,
    # even when the answer was scored correct (which is otherwise silent).
    comment_text = fb.comment.strip()
    # Flag only genuinely hard-to-read answers ("low"); "medium" is ordinary
    # cursive and would flag almost every open answer (noise).
    if str(legibility).lower() == "low":
        comment_text = f"{OCR_FLAG_TEXT}\n{comment_text}".strip() if comment_text else OCR_FLAG_TEXT
    if comment_text:
        comment_top_mm = line_mm - (MARGIN_ICON_SIZE_MM / 2.0 + 1.0 if have_top_mark else 0.0)
        band_bottom_mm = next_line_mm + 2.0
        comment_h_mm = comment_top_mm - band_bottom_mm
        if comment_h_mm > 3.0:
            items.append(
                TextBoxItem(
                    kind="textbox",
                    x_mm=MARGIN_TEXT_X_MM,
                    y_mm=band_bottom_mm,
                    w_mm=MARGIN_WIDTH_MM,
                    h_mm=comment_h_mm,
                    pad_mm=0.0,
                    text=comment_text,
                    fontSize=8,
                    align=TA_LEFT,
                    overflow="shrink",
                )
            )

    return items


def _locations_by_id(analysis: Dict[str, object]) -> List[_Located]:
    """
    Extract per-question marker positions from an analysis JSON produced in
    *located* mode (``json.location = {page_index, marker_y}``).

    Falls back to the top of a legacy ``box`` if ``marker_y`` is absent.
    """
    out: List[_Located] = []
    items = analysis.get("items") if isinstance(analysis, dict) else None
    if not isinstance(items, list):
        return out
    for item in items:
        if not isinstance(item, dict):
            continue
        payload = item.get("json")
        qid_raw = item.get("question_id")
        location = None
        if isinstance(payload, dict):
            location = payload.get("location")
            if qid_raw is None:
                qid_raw = payload.get("id")
        if not isinstance(location, dict):
            continue
        marker_y = location.get("marker_y")
        if not isinstance(marker_y, (int, float)):
            box = location.get("box")
            marker_y = box.get("y") if isinstance(box, dict) else None
        if not isinstance(marker_y, (int, float)):
            continue
        page_index = location.get("page_index")
        if not isinstance(page_index, int):
            page_index = item.get("page_index")
        legibility = payload.get("legibility") if isinstance(payload, dict) else ""
        if not isinstance(legibility, str):
            legibility = ""
        kind = payload.get("kind") if isinstance(payload, dict) else ""
        if not isinstance(kind, str):
            kind = ""
        try:
            qid = int(qid_raw)  # type: ignore[arg-type]
            page_index = int(page_index)
        except (TypeError, ValueError):
            continue
        out.append(
            _Located(
                qid=qid,
                page_index=page_index,
                marker_y=float(marker_y),
                legibility=legibility,
                kind=kind,
            )
        )
    return out


def annotate_pdf_located(
    pdf_input: Path,
    pdf_output: Path,
    analysis: Dict[str, object],
    feedback: Iterable[Dict[str, object]] | Iterable[Feedback],
    *,
    overall_points: Optional[Tuple[float, float]] = None,
    cover_scores: Optional[List[Optional[float]]] = None,
    font_path: Optional[Path] = None,
    check_icon: Path = Path("assets/glyphs/check.svg"),
    cross_icon: Path = Path("assets/glyphs/cross.svg"),
) -> None:
    """
    Annotate ``pdf_input`` with feedback in each page's LEFT margin, anchored on
    the printed question number (no anchors required).

    ``cover_scores`` (``[sec1, sec2, sec3, total]`` obtained points) fills the
    Score column of the cover table on page 0.

    The ``analysis`` JSON must have been produced in *located* mode so that each
    item carries ``json.location = {page_index, marker_y}``. Feedback (status,
    score, comment) is matched to questions by id.
    """
    font_path_resolved = _resolve_font_path(font_path)
    check_icon = _resolve_asset_path(check_icon)
    cross_icon = _resolve_asset_path(cross_icon)

    fb_map = _normalize_feedback(feedback)
    located = _locations_by_id(analysis)

    # Group markers per page and order them top → bottom so each comment can be
    # bounded by the next question on the same page.
    by_page: Dict[int, List[_Located]] = {}
    for loc in located:
        by_page.setdefault(loc.page_index, []).append(loc)
    for page_locs in by_page.values():
        page_locs.sort(key=lambda m: m.marker_y)

    doc = fitz.open(str(pdf_input))
    try:
        items_by_page: Dict[int, List[OverlayItem]] = {}
        for page_index, page_locs in by_page.items():
            if page_index < 0 or page_index >= len(doc):
                continue
            page = doc[page_index]
            page_h_mm = page.rect.height * PT_TO_MM
            for i, loc in enumerate(page_locs):
                fb = fb_map.get(loc.qid)
                if fb is None:
                    continue
                next_y = page_locs[i + 1].marker_y if i + 1 < len(page_locs) else 1.0
                margin_items = _items_for_margin(
                    fb,
                    marker_y=loc.marker_y,
                    next_marker_y=next_y,
                    page_h_mm=page_h_mm,
                    check_svg=check_icon,
                    cross_svg=cross_icon,
                    legibility=loc.legibility,
                    kind=loc.kind,
                )
                if margin_items:
                    items_by_page.setdefault(page_index, []).extend(margin_items)

        for pno in range(len(doc)):
            page = doc[pno]
            page_w_mm = page.rect.width * PT_TO_MM
            page_h_mm = page.rect.height * PT_TO_MM
            items: List[OverlayItem] = []
            if pno == 0:
                if overall_points:
                    stamp = _grade_stamp_item(page_w_mm, page_h_mm, overall_points)
                    if stamp:
                        items.append(stamp)
                if cover_scores:
                    items.extend(_cover_score_items(page_w_mm, page_h_mm, cover_scores))
            items.extend(items_by_page.get(pno, []))
            if not items:
                continue
            ov_pdf = _overlay_pdf(
                (page.rect.width, page.rect.height),
                items=items,
                font_path=font_path_resolved,
            )
            ov = fitz.open("pdf", ov_pdf)
            page.show_pdf_page(page.rect, ov, 0)
            ov.close()

        doc.save(str(pdf_output))
    finally:
        doc.close()
