"""Extract reviewable text and figure locations from local PDFs.

Copyright 2026 Scrawler MCP contributors.
"""

import asyncio
import csv
import io
import os
import re
import shutil
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any

import pymupdf as pdf
from PIL import Image, ImageChops, ImageDraw, ImageStat

from scrawler_mcp import process as child

BASELINE_DRIFT = 0.2
MIN_CONFIDENCE = 80
AXIS_EPSILON = 0.5
OPEN_SIDES = 3
MAX_RULE_THICKNESS = 2.5
MIN_RULE_WIDTH = 4
MAX_RULE_WIDTH = 160
MAX_TERM_LENGTH = 40
TERM_OVERLAP = -3
TERM_GAP = 9
MAX_FRAGMENT_WIDTH = 40
MAX_FRAGMENT_LENGTH = 14
FRAGMENT_OVERLAP = -6
MIN_BAR_WIDTH = 5
MIN_BAR_HEIGHT = 10
BAR_BASE_TOLERANCE = 2.5
MIN_WIDTH_RATIO = 0.55
MAX_WIDTH_RATIO = 1.8
MIN_BARS = 3
MIN_BAR_VARIATION = 6
MIN_STROKE_SPAN = 4
MIN_OUTLINE_CURVES = 5
OUTLINE_WIDTH = 30
OUTLINE_HEIGHT = 30
MAX_CURVE_SIZE = 24
MIN_PLOT_SPAN = 14
ENCLOSED_WIDTH = 6
ENCLOSED_HEIGHT = 9
MIN_AXIS_SPAN = 25
MIN_ENCLOSED_BARS = 2
FLAT_DEVIATION = 4
MIN_RASTER_SIZE = 9
MIN_PATCH_DEVIATION = 5
MIN_TEXT_BANDS = 5
MIN_TILES = 3
BLANK_CONTRAST = 9
MIN_COLUMN_ITEMS = 2
COLUMN_OVERLAP = 13
type Record = dict[str, Any]
type Region = tuple[pdf.Rect, str]
type OcrResult = tuple[list[Record], str | None]
type Words = dict[tuple[str, str, str], list[Record]]

MATH_FONT = re.compile(
    r"math|symbol|cm(?:mi|sy|ex)\d|msam|msbm|stix", re.IGNORECASE
)
MATH_MARK = re.compile(r"[=<>≤≥≈≠+\u2212±\u00d7÷\u2215∑∏∫√∂^_⁰-⁹₀-₉]")
FORMULA_STRUCTURE = re.compile(r"[∑∏∫√∮⎛-⎟⎡-⎦⎧-⎭]")


def _bounds(rect: pdf.Rect | pdf.Point) -> list[float]:
    return [round(value, 3) for value in rect]


def _relative(path: Path, work: Path) -> str:
    return path.relative_to(work).as_posix()


def save_review_crop(work: Path, page: Record, item: Record, name: str) -> str:
    """Save a named region of the source preview.

    Returns:
        A crop path relative to the work folder.

    Raises:
        ValueError: The crop identifier contains unsafe characters.

    """
    if not re.fullmatch(r"[\w-]+", name):
        msg = f"Invalid review crop name: {name}"
        raise ValueError(msg)
    work = Path(work)
    target = work / "pdf-assets" / f"{name}.png"
    with Image.open(work / page["preview"]) as preview:
        _crop(preview, page, item.get("review_bbox", item["bbox"]), 8).save(
            target
        )
    return _relative(target, work)


def _crop(
    image: Image.Image,
    page: Record,
    bounds: Iterable[float] | pdf.Rect,
    padding: float = 0,
) -> Image.Image:
    x0, y0, x1, y1 = bounds
    sx, sy = image.width / page["width"], image.height / page["height"]
    return image.crop((
        max(0, int((x0 - padding) * sx)),
        max(0, int((y0 - padding) * sy)),
        min(image.width, int((x1 + padding) * sx + 1)),
        min(image.height, int((y1 + padding) * sy + 1)),
    ))


def _needs_review(item: Record, reason: str) -> None:
    reasons = item.setdefault("review_reasons", [])
    if reason not in reasons:
        reasons.append(reason)


def _bad_unicode(text: str) -> bool:
    return any(
        c in "\ufffd\x00" or unicodedata.category(c) == "Co" for c in text
    )


def _covers(rect: pdf.Rect, other: pdf.Rect, fraction: float = 0.9) -> bool:
    return other.get_area() > 0 and float(
        (rect & other).get_area()
    ) >= fraction * float(other.get_area())


def _overlap_x(a: pdf.Rect, b: pdf.Rect) -> float:
    return float(min(a.x1, b.x1) - max(a.x0, b.x0))


def _padded(rect: pdf.Rect, padding: float) -> pdf.Rect:
    return pdf.Rect(
        rect.x0 - padding,
        rect.y0 - padding,
        rect.x1 + padding,
        rect.y1 + padding,
    )


def _native_text(page: pdf.Page) -> list[Record]:
    flags = (
        pdf.TEXTFLAGS_DICT
        & ~pdf.TEXT_PRESERVE_IMAGES
        & ~pdf.TEXT_CID_FOR_UNKNOWN_UNICODE
    )
    transform = page.rotation_matrix
    result: list[Record] = []
    content = page.get_text("dict", flags=flags)
    if not isinstance(content, dict):
        msg = "Expected a dictionary of PDF text blocks"
        raise TypeError(msg)
    for block_number, block in enumerate(content["blocks"], 1):
        for line_number, line in enumerate(block.get("lines", []), 1):
            spans: list[Record] = [
                {
                    "text": span["text"],
                    "bbox": _bounds(pdf.Rect(span["bbox"]) * transform),
                    "font": span["font"],
                    "size": round(span["size"], 3),
                    "flags": span["flags"],
                    "origin": _bounds(pdf.Point(span["origin"]) * transform),
                }
                for span in line["spans"]
            ]
            text = "".join(span["text"] for span in spans).strip()
            rect = (pdf.Rect(line["bbox"]) * transform) & page.rect
            if not text or rect.is_empty:
                continue
            item = {
                "kind": "text",
                "text": text,
                "bbox": _bounds(rect),
                "source": "pdf",
                "block": block_number,
                "line": line_number,
                "spans": spans,
            }
            if _bad_unicode(text):
                _needs_review(
                    item,
                    (
                        "PDF text contains an unmapped glyph. Read the "
                        "source crop."
                    ),
                )
            a, b = (
                pdf.Point(0, 0) * transform,
                pdf.Point(line["dir"]) * transform,
            )
            if abs(b.y - a.y) > BASELINE_DRIFT or b.x < a.x:
                _needs_review(
                    item,
                    (
                        "Text direction differs from ordinary horizontal "
                        "reading order."
                    ),
                )
            math_font = any(MATH_FONT.search(span["font"]) for span in spans)
            visible_spans = [span for span in spans if span["text"].strip()]
            baselines = [span["origin"][1] for span in visible_spans]
            shifted = any(
                span["flags"] & pdf.TEXT_FONT_SUPERSCRIPT
                for span in visible_spans
            ) or max(baselines) - min(baselines) > max(
                1.4, median(s["size"] for s in visible_spans) * 0.16
            )
            if shifted:
                _needs_review(
                    item,
                    (
                        "Raised or lowered spans may encode a script, "
                        "limit, or another layout-dependent symbol."
                    ),
                )
            if math_font or FORMULA_STRUCTURE.search(text):
                _needs_review(
                    item,
                    (
                        "A mathematical font or operator may require "
                        "transcription from the visual formula."
                    ),
                )
            if not any(
                prev["text"] == text
                and _covers(pdf.Rect(prev["bbox"]), rect, 0.95)
                for prev in result
            ):
                result.append(item)
    return result


def _tesseract() -> str | None:
    binary = shutil.which("tesseract")
    if binary is not None:
        return binary
    for envvar, relative in (
        ("ProgramFiles", "Tesseract-OCR"),
        ("ProgramFiles(x86)", "Tesseract-OCR"),
        ("LOCALAPPDATA", "Programs/Tesseract-OCR"),
    ):
        if os.environ.get(envvar, ""):
            candidate = Path(os.environ[envvar]) / relative / "tesseract.exe"
            if candidate.is_file():
                return str(candidate)
    return None


def _ocr_lines(page: pdf.Page, image_path: Path, lang: str) -> OcrResult:
    binary = _tesseract()
    if binary is None:
        return (
            [],
            (
                "Local Tesseract was not found. Supply a text layer or "
                "transcribe this page from the preview."
            ),
        )
    try:
        process = child.run(
            [
                binary,
                str(image_path),
                "stdout",
                "-l",
                lang,
                "--psm",
                "3",
                "tsv",
            ],
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            timeout=90,
        )
    except (OSError, TimeoutError) as exc:
        return [], f"Local OCR could not finish: {exc}."
    if process.returncode:
        detail = " ".join(process.stderr.split())[:350]
        return (
            [],
            (
                f"Local OCR failed for language '{lang}': "
                f"{detail or process.returncode}."
            ),
        )
    return _parse_ocr(page, image_path, process.stdout)


def _collect_words(
    reader: csv.DictReader[str],
    words: Words,
    page: pdf.Page,
    scale: tuple[float, float],
) -> None:
    sx, sy = scale
    for row in reader:
        if row["level"] != "5" or not str(row["text"] or "").strip():
            continue
        x, y, width, height = (
            int(row[key]) for key in ("left", "top", "width", "height")
        )
        rect = (
            pdf.Rect(x * sx, y * sy, (x + width) * sx, (y + height) * sy)
            & page.rect
        )
        if rect.is_empty:
            continue
        words[row["block_num"], row["par_num"], row["line_num"]].append({
            "text": row["text"],
            "bbox": _bounds(rect),
            "confidence": float(row["conf"]),
        })


def _parse_ocr(page: pdf.Page, image_path: Path, tsv: str) -> OcrResult:
    words: Words = defaultdict(list)
    with Image.open(image_path) as image:
        sx, sy = page.rect.width / image.width, page.rect.height / image.height
    fields = {
        "level",
        "block_num",
        "par_num",
        "line_num",
        "left",
        "top",
        "width",
        "height",
        "conf",
        "text",
    }
    reader = csv.DictReader(
        io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE
    )
    if not fields.issubset(reader.fieldnames or []):
        return [], "Local OCR returned no usable TSV results."
    try:
        _collect_words(reader, words, page, (sx, sy))
    except (ValueError, TypeError, KeyError):
        return (
            [],
            (
                "Local OCR returned malformed word positions or confidence "
                "scores."
            ),
        )
    return _group_lines(words), None


def _group_lines(words: Words) -> list[Record]:
    result = []
    blocks = {}
    for (block, para, line), group in words.items():
        rect = pdf.Rect(group[0]["bbox"])
        for word in group[1:]:
            rect |= pdf.Rect(word["bbox"])
        confidence = min(word["confidence"] for word in group)
        text = " ".join(word["text"] for word in group)
        item = {
            "kind": "text",
            "text": text,
            "bbox": _bounds(rect),
            "source": "ocr",
            "block": blocks.setdefault((block, para), len(blocks) + 1),
            "line": int(line),
            "confidence": round(confidence, 2),
            "words": group,
        }
        if confidence < MIN_CONFIDENCE or _bad_unicode(text):
            _needs_review(
                item,
                (
                    "OCR has uncertain words (minimum confidence "
                    f"{confidence:.0f}%)."
                ),
            )
        if MATH_MARK.search(text) or FORMULA_STRUCTURE.search(text):
            _needs_review(
                item,
                (
                    "OCR cannot reliably preserve formula structure. Read "
                    "the visual formula."
                ),
            )
        result.append(item)
    return result


def _axis_line(segment: tuple[Any, ...]) -> bool:
    if segment[0] != "l":
        return False
    a, b = segment[1:]
    return bool(abs(a.x - b.x) < AXIS_EPSILON or abs(a.y - b.y) < AXIS_EPSILON)


def _plain_rectangle(path: Record, rect: pdf.Rect) -> bool:
    segments = path["items"]
    if len(segments) == 1 and segments[0][0] == "re":
        return True
    if len(segments) == 1 and segments[0][0] == "qu":
        quad = segments[0][1]
        return bool(
            quad.is_rectangular and abs(quad.ul.y - quad.ur.y) < AXIS_EPSILON
        )
    if len(segments) not in {3, 4} or not all(
        _axis_line(seg) for seg in segments
    ):
        return False
    if len(segments) == OPEN_SIDES and not (
        path.get("closePath") or path["type"] in {"f", "fs"}
    ):
        return False
    ends = {
        (round(point.x, 1), round(point.y, 1))
        for seg in segments
        for point in seg[1:]
    }
    corners = {
        (round(x, 1), round(y, 1))
        for x in (rect.x0, rect.x1)
        for y in (rect.y0, rect.y1)
    }
    return ends == corners and all(a[2] == b[1] for a, b in pairwise(segments))


def _fraction_rule(rect: pdf.Rect, items: list[Record]) -> bool:
    if (
        rect.height > MAX_RULE_THICKNESS
        or not MIN_RULE_WIDTH <= rect.width <= MAX_RULE_WIDTH
    ):
        return False
    before, after = [], []
    for item in items:
        text_rect = pdf.Rect(item["bbox"])
        if (
            _overlap_x(rect, text_rect)
            < min(rect.width, text_rect.width) * 0.65
        ):
            continue
        if (
            text_rect.width > rect.width * 1.6
            or len(item["text"]) > MAX_TERM_LENGTH
        ):
            continue
        center = (text_rect.y0 + text_rect.y1) / 2
        if (
            center < rect.y0
            and TERM_OVERLAP < rect.y0 - text_rect.y1 < TERM_GAP
        ):
            before.append(item)
        if (
            center > rect.y1
            and TERM_OVERLAP < text_rect.y0 - rect.y1 < TERM_GAP
        ):
            after.append(item)
    if not before or not after:
        return False
    candidate = rect
    for item in before + after:
        candidate |= pdf.Rect(item["bbox"])
    for item in before + after:
        _needs_review(
            item, "Neighboring text spans straddle a possible fraction rule."
        )
        item["review_bbox"] = _bounds(
            pdf.Rect(item.get("review_bbox", item["bbox"])) | candidate
        )
    return True


def _expand_math_crops(items: list[Record]) -> None:
    for item in items:
        if not FORMULA_STRUCTURE.search(item["text"]):
            continue
        rect = pdf.Rect(item["bbox"])
        candidate = rect
        for other in items:
            fragment = pdf.Rect(other["bbox"])
            if (
                other is item
                or fragment.width > MAX_FRAGMENT_WIDTH
                or len(other["text"]) > MAX_FRAGMENT_LENGTH
            ):
                continue
            gap = max(rect.y0 - fragment.y1, fragment.y0 - rect.y1)
            if (
                -min(rect.height, fragment.height) * 0.6 <= gap <= TERM_GAP
                and _overlap_x(rect, fragment) > FRAGMENT_OVERLAP
            ):
                _needs_review(
                    other,
                    "This nearby fragment may belong to a displayed formula.",
                )
                candidate |= fragment
        item["review_bbox"] = _bounds(
            pdf.Rect(item.get("review_bbox", item["bbox"])) | candidate
        )


def _connected_rects(
    entries: list[Region], gap: float
) -> list[tuple[pdf.Rect, list[Region]]]:
    """Group nearby visual primitives.

    Returns:
        Bounding rectangles and their constituent parts.

    """
    groups: list[tuple[pdf.Rect, list[Region]]] = []
    for original, kind in sorted(entries, key=lambda entry: entry[0].x0):
        rect = original
        expanded = _padded(rect, gap)
        connected = [
            idx
            for idx, (bounds, _) in enumerate(groups)
            if expanded.intersects(bounds)
        ]
        parts = [(rect, kind)]
        for idx in reversed(connected):
            bounds, neighbors = groups.pop(idx)
            rect |= bounds
            parts.extend(neighbors)
        groups.append((rect, parts))
    return groups


def _bar_groups(fills: list[pdf.Rect], page_area: float) -> list[Region]:
    fills = [
        r
        for r in fills
        if r.width >= MIN_BAR_WIDTH
        and r.height >= MIN_BAR_HEIGHT
        and r.get_area() < page_area * 0.1
    ]
    groups: list[list[pdf.Rect]] = []
    for rect in sorted(fills, key=lambda rect: rect.x0):
        for group in groups:
            first, last = group[0], group[-1]
            if (
                abs(rect.y1 - first.y1) <= BAR_BASE_TOLERANCE
                and MIN_WIDTH_RATIO
                < rect.width / first.width
                < MAX_WIDTH_RATIO
                and -1.0 <= rect.x0 - last.x1 < first.width * 3
            ):
                group.append(rect)
                break
        else:
            groups.append([rect])
    result: list[Region] = []
    for group in groups:
        heights = [bar.height for bar in group]
        if (
            len(group) >= MIN_BARS
            and max(heights) - min(heights) >= MIN_BAR_VARIATION
        ):
            rect = pdf.Rect(group[0])
            for bar in group[1:]:
                rect |= bar
            result.append((rect, "bars"))
    return result


def _rectangles(path: Record, rect: pdf.Rect) -> list[pdf.Rect]:
    if path["items"] and all(seg[0] == "re" for seg in path["items"]):
        rectangles: list[pdf.Rect] = [seg[1] for seg in path["items"]]
        return rectangles
    return [rect] if _plain_rectangle(path, rect) else []


def _drawing_paths(
    page: pdf.Page, texts: list[Record]
) -> tuple[list[Region], list[pdf.Rect]]:

    axes: list[pdf.Rect] = []
    decorations: list[pdf.Rect] = []
    fills: list[pdf.Rect] = []
    entries: list[Region] = []
    for path in page.get_drawings():
        rect = pdf.Rect(path["rect"])
        rectangles = _rectangles(path, rect)
        if rectangles:
            for r in rectangles:
                visual = (r * page.rotation_matrix) & page.rect
                if not visual.is_empty and not _fraction_rule(visual, texts):
                    decorations.append(visual)
                    if "f" in path["type"]:
                        fills.append(visual)
            continue
        if path["items"] and all(
            seg[0] in {"re", "qu"} for seg in path["items"]
        ):
            continue
        stroke = max((path.get("width") or 0) / 2, 0.35)
        rect *= page.rotation_matrix
        rect = _padded(rect, stroke) & page.rect
        if rect.is_empty or max(rect.width, rect.height) < MIN_STROKE_SPAN:
            continue
        if _fraction_rule(rect, texts):
            continue
        if all(_axis_line(seg) for seg in path["items"]):
            axes.append(rect)
        else:
            entries.append((rect, "curve"))
    return [
        *entries,
        *_axes(axes, page),
        *_bar_groups(fills, page.rect.get_area()),
    ], decorations


def _axes(axes: list[pdf.Rect], page: pdf.Page) -> list[Region]:
    entries: list[Region] = []
    for rect in axes:
        if (
            rect.width > page.rect.width * 0.85
            or rect.height > page.rect.height * 0.85
        ):
            continue
        entries.append((rect, "axis"))
    return entries


def _vector_figures(
    page: pdf.Page, texts: list[Record]
) -> tuple[list[Region], list[pdf.Rect]]:
    entries, decorations = _drawing_paths(page, texts)
    result = []
    for rect, parts in _connected_rects(entries, 5):
        curves = [r for r, kind in parts if kind == "curve"]
        if (
            len(curves) >= MIN_OUTLINE_CURVES
            and rect.width >= OUTLINE_WIDTH
            and rect.height < OUTLINE_HEIGHT
            and max(max(r.width, r.height) for r in curves) < MAX_CURVE_SIZE
        ):
            result.append((rect, "outline"))
            continue
        if min(rect.width, rect.height) < MIN_PLOT_SPAN:
            continue
        if curves or any(kind == "bars" for _, kind in parts):
            result.append((rect, "vector"))
            continue
        tall = [
            r
            for r, _ in parts
            if r.height > MIN_PLOT_SPAN and r.height > r.width * 3
        ]
        wide = [
            r
            for r, _ in parts
            if r.width > MIN_PLOT_SPAN and r.width > r.height * 3
        ]
        enclosed_bars = [
            r
            for r in decorations
            if _covers(_padded(rect, 3), r)
            and r.width >= ENCLOSED_WIDTH
            and r.height >= ENCLOSED_HEIGHT
            and r.get_area() < rect.get_area() * 0.4
        ]
        # Orthogonal paths alone can also be tables or formatting. Keep
        # the candidate available for review when no data marks
        # establish a chart.
        if (tall and wide) or (
            len(parts) == 1 and min(rect.width, rect.height) >= MIN_AXIS_SPAN
        ):
            result.append((
                rect,
                "vector"
                if len(enclosed_bars) >= MIN_ENCLOSED_BARS
                else "orthogonal",
            ))
    rectangles = [
        r
        for r in decorations
        if not any(
            kind == "vector" and _covers(bounds, r) for bounds, kind in result
        )
    ]
    return result, rectangles


def _raster_regions(page: pdf.Page) -> list[pdf.Rect]:
    result: list[pdf.Rect] = []
    flat: dict[int, bool] = {}
    for image in page.get_image_info(xrefs=True):
        rect = (pdf.Rect(image["bbox"]) * page.rotation_matrix) & page.rect
        if rect.is_empty:
            continue
        xref = image["xref"]
        if xref and xref not in flat and page.parent is not None:
            flat[xref] = False
            info = page.parent.extract_image(xref)
            if info and info.get("image"):
                with (
                    suppress(OSError),
                    Image.open(io.BytesIO(info["image"])) as source,
                ):
                    source.thumbnail((80, 80))
                    flat[xref] = (
                        max(ImageStat.Stat(source.convert("RGB")).stddev)
                        < FLAT_DEVIATION
                    )
        if flat.get(xref) is not True:
            result.append(rect)
    return result


def _raster_figures(
    image: Image.Image, page_data: Record, regions: list[pdf.Rect]
) -> list[Region]:
    result = []
    for rect in regions:
        if min(rect.width, rect.height) < MIN_RASTER_SIZE:
            continue
        patch = _crop(image, page_data, rect)
        if (
            max(ImageStat.Stat(patch.convert("RGB")).stddev)
            < MIN_PATCH_DEVIATION
        ):
            continue
        gray = patch.convert("L")
        gray.thumbnail((180, 190))
        rows = [
            sum(gray.crop((0, y, gray.width, y + 1)).histogram()[:150])
            for y in range(gray.height)
        ]
        hits = [
            gray.width * 0.09 < amount < gray.width * 0.8 for amount in rows
        ]
        bands = sum(
            hit and (y == 0 or not hits[y - 1]) for y, hit in enumerate(hits)
        )
        has_text_bands = (
            rect.width >= page_data["width"] * 0.45 and bands >= MIN_TEXT_BANDS
        )
        result.append((
            rect,
            "raster-with-possible-text" if has_text_bands else "raster",
        ))
    return result


def _scan_residual(
    image: Image.Image, page_data: Record, texts: list[Record]
) -> list[Region]:
    # OCR boxes cover recognized words. Residual marks may be figures or
    # missed text. Coarse tiles provide review crops without guessing
    # which.
    gray = image.convert("L")
    gray.thumbnail((480, 600))
    sx, sy = gray.width / page_data["width"], gray.height / page_data["height"]
    draw = ImageDraw.Draw(gray)
    for item in texts:
        x0, y0, x1, y1 = _padded(pdf.Rect(item["bbox"]), 2)
        draw.rectangle(
            (int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)), fill=255
        )
    entries = []
    tile = 10
    for y in range(tile, gray.height - tile * 2, tile):
        for x in range(tile, gray.width - tile * 2, tile):
            hist = gray.crop((x, y, x + tile, y + tile)).histogram()
            if sum(hist[:162]) >= tile * tile * 0.075:
                entries.append((
                    pdf.Rect(x / sx, y / sy, (x + tile) / sx, (y + tile) / sy),
                    "scan-residual",
                ))
    return [
        (rect, "scan-residual")
        for rect, parts in _connected_rects(entries, 5)
        if len(parts) >= MIN_TILES
    ]


def _looks_blank(image: Image.Image) -> bool:
    gray = image.convert("L")
    gray.thumbnail((120, 180))
    background = Image.new("L", gray.size, gray.getpixel((0, 0)))
    # Uniform fills are page decoration. Faint or tiny rendered content
    # gets a preview for review when no extraction item accounts for it.
    _, maximum = ImageChops.difference(gray, background).getextrema()
    return isinstance(maximum, (int, float)) and maximum < BLANK_CONTRAST


def _reading_order(items: list[Record], page_data: Record) -> list[Record]:
    def geometric(item: Record) -> tuple[float, float]:
        x, y = item["bbox"][:2]
        return float(y), float(x)

    texts = [item for item in items if item["kind"] == "text"]
    width = page_data["width"]
    # Test candidate gutters around the middle of the page. A heading
    # can span the gutter above the parallel columns.
    for fraction in (0.5, 0.4, 0.6):
        gutter = width * fraction
        left = [i for i in texts if i["bbox"][2] < gutter - 5]
        right = [i for i in texts if i["bbox"][0] > gutter + 5]
        if min(len(left), len(right)) < MIN_COLUMN_ITEMS:
            continue
        top = max(
            min(i["bbox"][1] for i in left), min(i["bbox"][1] for i in right)
        )
        bottom = min(
            max(i["bbox"][3] for i in left), max(i["bbox"][3] for i in right)
        )
        if bottom - top <= COLUMN_OVERLAP:
            continue
        middle = [
            i for i in items if i["bbox"][3] > top and i["bbox"][1] < bottom
        ]
        if any(i["bbox"][0] < gutter < i["bbox"][2] for i in middle):
            continue
        before = [i for i in items if i["bbox"][3] <= top]
        after = [i for i in items if i["bbox"][1] >= bottom]
        _needs_review(
            page_data,
            (
                "Parallel text columns or table cells were detected. Verify "
                "the reading order."
            ),
        )
        return (
            sorted(before, key=geometric)
            + sorted(
                (i for i in middle if i["bbox"][2] <= gutter), key=geometric
            )
            + sorted(
                (i for i in middle if i["bbox"][2] > gutter), key=geometric
            )
            + sorted(after, key=geometric)
        )
    return sorted(items, key=geometric)


def _merge_ocr(recognized: list[Record], texts: list[Record]) -> None:
    for item in recognized:
        rect = pdf.Rect(item["bbox"])
        if any(
            _covers(_padded(pdf.Rect(t["bbox"]), 3), rect, 0.6)
            and not _bad_unicode(t["text"])
            for t in texts
        ):
            continue
        item["block"] += max(
            (t["block"] for t in texts if t["source"] == "pdf"),
            default=0,
        )
        texts.append(item)


def _save_figures(
    image: Image.Image, page_data: Record, preview: Path, regions: list[Region]
) -> list[Record]:
    assets, prefix, work = preview.parent, preview.stem, preview.parent.parent
    figures = []
    for rect, parts in _connected_rects(regions, 4):
        kinds = sorted({kind for _, kind in parts})
        filename = assets / f"{prefix}-figure-{len(figures) + 1:02d}.png"
        _crop(image, page_data, rect, 3).save(filename)
        figure = {
            "kind": "figure",
            "bbox": _bounds(rect),
            "file": _relative(filename, work),
            "crop": _relative(filename, work),
            "source": "+".join(kinds),
        }
        if "scan-residual" in kinds or kinds == ["orthogonal"]:
            _needs_review(
                figure,
                (
                    "This region may contain a figure, table, decoration, "
                    "or text missed by extraction."
                ),
            )
        figures.append(figure)
    return figures


@dataclass(frozen=True)
class _Extraction:
    work: Path
    assets: Path
    ocr: str
    ocr_lang: str

    def recognize(
        self,
        page: pdf.Page,
        preview: Path,
        page_data: Record,
        texts: list[Record],
    ) -> None:
        with Image.open(preview) as image:
            if _looks_blank(image):
                return
        prefix = preview.stem
        ocr_image = self.assets / f"{prefix}-ocr.png"
        dpi = max(
            24,
            min(
                260,
                int(5200 * 72 / max(page.rect.width, page.rect.height)),
            ),
        )
        page.get_pixmap(dpi=dpi, alpha=False).save(str(ocr_image))
        recognized, error = _ocr_lines(page, ocr_image, self.ocr_lang)
        if error is not None:
            _needs_review(page_data, error)
        _merge_ocr(recognized, texts)

    def extract(self, page: pdf.Page) -> Record:
        if page.number is None:
            msg = "Cannot extract a detached PDF page"
            raise ValueError(msg)
        number = page.number + 1
        prefix = f"page-{number:03d}"
        preview = self.assets / f"{prefix}.png"
        dpi = max(
            18,
            min(
                144,
                int(4096 * 72 / max(page.rect.width, page.rect.height)),
            ),
        )
        page.get_pixmap(dpi=dpi, alpha=False).save(str(preview))
        page_data: Record = {
            "page": number,
            "width": page.rect.width,
            "height": page.rect.height,
            "preview": _relative(preview, self.work),
            "crop": _relative(preview, self.work),
        }
        texts = _native_text(page)
        raster = _raster_regions(page)
        area = page.rect.get_area()
        scan = (
            any(rect.get_area() >= area * 0.52 for rect in raster)
            or sum(rect.get_area() for rect in raster) >= area * 0.72
        )
        if self.ocr == "always" or (
            self.ocr == "auto" and (scan or not texts)
        ):
            self.recognize(page, preview, page_data, texts)
        if scan:
            _needs_review(
                page_data,
                (
                    "A page-sized raster can contain text and figures. "
                    "Verify OCR completeness and figure locations against "
                    "the preview."
                ),
            )
        vectors, decorations = _vector_figures(page, texts)
        with Image.open(preview) as image:
            regions = vectors + (
                _scan_residual(image, page_data, texts)
                if scan and texts
                else []
            )
            if not scan:
                regions.extend(_raster_figures(image, page_data, raster))
            figures = _save_figures(image, page_data, preview, regions)
            if not texts and not figures:
                page_data["blank"] = _looks_blank(image)
                if not page_data["blank"]:
                    _needs_review(
                        page_data,
                        (
                            "The page has visible marks but no usable text "
                            "or figure regions were extracted."
                        ),
                    )
            if not texts and figures:
                _needs_review(
                    page_data,
                    (
                        "Verify that this figure-only extraction captures "
                        "all source content."
                    ),
                )
            page_data["ignored_rectangles"] = [
                _bounds(rect) for rect in decorations
            ]
            page_data["items"] = _reading_order(texts + figures, page_data)
            for index, item in enumerate(page_data["items"], 1):
                if item.get("review_reasons") and "crop" not in item:
                    crop = self.assets / f"{prefix}-item-{index:03d}.png"
                    _crop(
                        image,
                        page_data,
                        item.get("review_bbox", item["bbox"]),
                        8,
                    ).save(crop)
                    item["crop"] = _relative(crop, self.work)
        return page_data


def extract_pdf(
    path: str | Path,
    work: str | Path,
    *,
    ocr: str = "auto",
    ocr_lang: str = "rus+eng",
) -> Record:
    """Extract text and figures and write local page previews.

    Returns:
        Page metadata, warnings and the review status.

    Raises:
        ValueError: The input or OCR settings are invalid.

    """
    if ocr not in {"auto", "never", "always"}:
        msg = "OCR mode must be auto, never, or always."
        raise ValueError(msg)
    if not re.fullmatch(r"[\w.+-]+", ocr_lang) or ocr_lang.startswith("-"):
        msg = (
            "OCR language must be a Tesseract language code or codes joined "
            "with '+'."
        )
        raise ValueError(msg)
    path, work = Path(path), Path(work)
    assets = work / "pdf-assets"
    assets.mkdir(parents=True, exist_ok=True)
    pages = []
    with pdf.open(path) as document:
        if (
            not document.is_pdf
            or document.needs_pass
            or not document.page_count
        ):
            msg = (
                "A readable, unlocked PDF with at least one page is "
                f"required: {path}"
            )
            raise ValueError(msg)
        settings = _Extraction(work, assets, ocr, ocr_lang)
        pages = [settings.extract(page) for page in document]
    warnings = []
    for page in pages:
        warnings.extend(
            f"Page {page['page']}: {reason}"
            for reason in page.get("review_reasons", [])
        )
        for index, item in enumerate(page["items"], 1):
            warnings.extend(
                f"Page {page['page']}, item {index}: {reason}"
                for reason in item.get("review_reasons", [])
            )
    return {
        "pages": pages,
        "warnings": warnings,
        "review_required": bool(warnings),
    }
