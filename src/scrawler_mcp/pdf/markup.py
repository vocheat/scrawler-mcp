"""Translate checked PDF items into marked Scrawler source.

Copyright 2026 Scrawler MCP contributors.
"""

import json
import re
import textwrap
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import count
from typing import Any

from scrawler_mcp.render.layout import PAGE_W
from scrawler_mcp.source import TAG, UNAMBIGUOUS_TASK_NUMBER, is_legacy_marker

type Record = dict[str, Any]
CAPTION_TOP = -2
CAPTION_BOTTOM = 24
MAX_SIDE_HEIGHT = 128
PARAGRAPH_CHARS = 380
CAPTION = re.compile(
    r"^(?:рис(?:унок)?\.?|fig(?:ure)?\.?|схема|график)\s+\d", re.IGNORECASE
)


@dataclass
class Section:
    """A group of PDF items mapped to one marked block."""

    id: str
    role: str
    items: list[Record] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    task: str = ""
    figure: Record | None = None

    def append_line(self, item: Record, line: str) -> None:
        """Group consecutive lines from one item in a record."""
        if not self.items or self.items[-1] is not item:
            self.items.append(item)
        self.lines.append(line)


def _intersect(a: list[float], b: list[float], axis: int) -> float:
    return max(0, min(a[axis + 2], b[axis + 2]) - max(a[axis], b[axis]))


def _near_caption(figure: Record, item: Record) -> bool:
    if item["kind"] != "text" or not CAPTION.match(item["text"]):
        return False
    a = [float(x) for x in figure["bbox"]]
    b = [float(x) for x in item["bbox"]]
    return (
        CAPTION_TOP <= b[1] - a[3] <= CAPTION_BOTTOM
        and _intersect(a, b, 0) > 0
    )


def _lines(item: Record) -> Iterator[str]:
    value: object = item["text"]
    if not isinstance(value, str):
        msg = "Expected text in a PDF line"
        raise TypeError(msg)
    if item.get("literal"):
        value = value.replace("$", r"\$")
    for line in value.splitlines():
        if "$" not in line and len(line) > PARAGRAPH_CHARS:
            yield from textwrap.wrap(
                line,
                PARAGRAPH_CHARS,
                break_long_words=False,
                break_on_hyphens=False,
            )
        else:
            yield line


def _continues(section: Section, line: str) -> bool:
    follows_number = bool(section and section.task and len(section.lines) == 1)
    follows_math = bool(
        section
        and section.lines
        and re.fullmatch(r"\$[^$]+\$[.,;:!?]?", section.lines[-1])
        and TAG.fullmatch(line)
    )
    return follows_number or follows_math


def _caption_of(section: Section | None, item: Record) -> bool:
    return bool(
        section
        and section.role == "figure"
        and section.figure is not None
        and _near_caption(section.figure, item)
    )


def _same_block(section: Section | None, item: Record) -> bool:
    return bool(
        section
        and section.items
        and item.get("block") is not None
        and section.items[-1].get("block") == item["block"]
        and section.role != "figure"
    )


def _new_section(
    sections: list[Section],
    counter: Iterator[int],
    role: str,
    *,
    task: str = "",
    figure: Record | None = None,
) -> Section:
    section = Section(f"B{next(counter):04}", role, task=task, figure=figure)
    sections.append(section)
    return section


def _sections(page: Record, counter: Iterator[int]) -> list[Section]:
    sections = []

    for item in page["items"]:
        section = sections[-1] if sections else None
        if item["kind"] == "figure":
            _new_section(sections, counter, "figure", figure=item)
            continue
        if section is not None and _caption_of(section, item):
            section.items.append(item)
            section.lines.extend(_lines(item))
            continue

        same_block = _same_block(section, item)
        for line in _lines(item):
            if UNAMBIGUOUS_TASK_NUMBER.fullmatch(line):
                section = _new_section(sections, counter, "setup", task=line)
            elif section is None:
                section = _new_section(sections, counter, "calculation")
            elif not _continues(section, line):
                if not same_block:
                    section = _new_section(sections, counter, "calculation")
                elif (
                    sum(map(len, section.lines)) + len(line) > PARAGRAPH_CHARS
                ):
                    section = _new_section(sections, counter, "continuation")
            section.append_line(item, line)
            same_block = True
    return sections


def _side_for(
    figure: Record, section: Section, page_width: float
) -> str | None:
    a = figure["bbox"]
    if a[2] <= page_width * 0.49:
        side = "left"
    elif a[0] >= page_width * 0.51:
        side = "right"
    else:
        return None
    for item in section.items:
        b = item["bbox"]
        beside = (b[0] >= a[2] - 3) if side == "left" else (b[2] <= a[0] + 3)
        if beside and _intersect(a, b, 1) >= (b[3] - b[1]) * 0.35:
            return side
    return None


def _attach_figures(
    sections: list[Section], page_width: float, margin: float
) -> tuple[list[Section], list[Record]]:
    working_width = PAGE_W - 2 * margin
    figures = []
    standalone = set()
    for index, section in enumerate(sections):
        if section.role != "figure":
            continue
        figure = section.figure
        if figure is None:
            msg = f"Missing figure for {section.id}"
            raise ValueError(msg)
        width = figure["bbox"][2] - figure["bbox"][0]
        ratio = (figure["bbox"][3] - figure["bbox"][1]) / width
        # Measure a reservation from the source proportions plus
        # clearance for manual drawing.
        width_pct = min(45, max(24, width * 112 / page_width))
        side_height = max(28, working_width * width_pct / 100 * ratio + 5)
        side = None
        anchor = section
        if not section.lines and side_height <= MAX_SIDE_HEIGHT:
            for candidate in (
                sections[max(0, index - 1) : index]
                + sections[index + 1 : index + 2]
            ):
                if candidate.role == "figure" or candidate.figure is not None:
                    continue
                side = _side_for(figure, candidate, page_width)
                if side is not None:
                    anchor = candidate
                    anchor.figure = figure
                    standalone.add(section.id)
                    break
        if side is not None:
            height = side_height
        else:
            natural_width = working_width * min(
                1, max(0.35, width * 1.12 / page_width)
            )
            height = min(190, max(32, natural_width * ratio + 7))
            side = "full"
            width_pct = 100
        figures.append({
            "id": f"F{section.id[1:]}",
            "anchor": anchor.id,
            "after": "task_number" if anchor.task else "block_start",
            "side": side,
            "width_pct": round(width_pct, 2),
            "height_mm": round(height, 2),
            "source_item": figure.get("id"),
            "source_file": figure.get("file"),
            "source_bbox": figure["bbox"],
        })
    return [
        section for section in sections if section.id not in standalone
    ], figures


def build_flow(
    pages: list[Record], margin: float
) -> tuple[list[Section], list[Record]]:
    """Build sections and attach their reserved figure areas.

    Returns:
        Ordered sections and their anchored figures.

    Raises:
        ValueError: The document contains no text or figures.

    """
    sections, figures = [], []
    counter = count(1)
    for page in pages:
        page_sections = _sections(page, counter)
        page_sections, page_figures = _attach_figures(
            page_sections, page["width"], margin
        )
        sections.extend(page_sections)
        figures.extend(page_figures)
    if not sections:
        msg = "The PDF contains no transcribed text or figures."
        raise ValueError(msg)
    return sections, figures


def markup(
    page_number: int, sections: list[Section], figures: list[Record]
) -> str:
    """Serialize one sheet using Scrawler service directives.

    Returns:
        Marked TXT with literal source markers escaped.

    """
    lines = [f"// @page id={page_number:02} format=A4"]
    by_anchor = {figure["anchor"]: figure for figure in figures}
    for section in sections:
        if section.id in by_anchor:
            figure = by_anchor[section.id]
            attrs = ("id", "anchor", "after", "side", "width_pct", "height_mm")
            lines.append(
                "// @figure "
                + " ".join(f"{key}={figure[key]}" for key in attrs)
            )
        task = f" task={section.task}" if section.task else ""
        lines.append(f"// @block id={section.id} role={section.role}{task}")
        for raw in section.lines:
            line = raw
            stripped = line.strip()
            if stripped.startswith("//") or is_legacy_marker(stripped):
                line = "// @line " + json.dumps(line, ensure_ascii=False)
            lines.append(line)
        lines.extend(("// @endblock", ""))
    return "\n".join(lines)
