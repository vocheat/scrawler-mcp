"""Seeded handwritten page layout in millimetres.

Copyright 2026 Scrawler MCP contributors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import TYPE_CHECKING, TypedDict

import numpy as np

from scrawler_mcp.domain.document import (
    Block,
    DiagramEnd,
    DiagramStart,
    LegacyText,
)
from scrawler_mcp.domain.layout import (
    MIN_DENSITY,
    MIN_SIZE_FACTOR,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from scrawler_mcp.domain.content import Figure, Part, PartKind, Row
    from scrawler_mcp.domain.document import (
        Document,
        LegacyPage,
        Page,
        PageBlock,
    )
    from scrawler_mcp.domain.ink import InkCache, InkVariant
    from scrawler_mcp.domain.layout import (
        LayoutScale,
    )

PAGE_W, PAGE_H = 210.0, 297.0
PT_PER_MM = 72 / 25.4
DIAGRAM_SHARE = 0.33
DIAGRAM_CLEARANCE = 7.0
BASE_SCALE = 0.80 / PT_PER_MM
FULL_FIGURE_GAP = 1.0


type Point = tuple[float, float]
type Box = tuple[float, float, float, float]
type Polygon = tuple[Point, ...]
EPSILON = 1e-7
MIN_MARGIN = 5
MAX_MARGIN = 15
ROTATION_CHANCE = 0.58
RESCALE_CHANCE = 0.38
LOOSE_ROW_CHANCE = 0.45
DENSITY_CHANCE = 0.65
FLAT_BLOCK_CHANCE = 0.30
DRIFT_CHANCE = 0.68
ROW_GAP = 0.24


class RowReport(TypedDict):
    """Geometry of one printed row in the layout report."""

    text: str
    block: int
    angle: float
    indent_mm: float
    baseline_mm: float
    bounds_mm: Box
    polygons: list[Polygon]
    x_height_mm: float
    block_density: float


class _LayoutRandom:
    """Keep page geometry reproducible for existing integer seeds.

    The layout consumes 53-bit fractions and two-bit direction draws.
    Rejecting 2 and 3 keeps later draws aligned with older reports.
    """

    def __init__(self, seed: int) -> None:
        """Seed MT19937 with least-significant 32-bit words first."""
        value = abs(seed)
        words = [
            (value >> shift) & 0xFFFFFFFF
            for shift in range(0, value.bit_length() or 1, 32)
        ]
        self.engine = np.random.RandomState(words)

    def random(self) -> float:
        return float(self.engine.random_sample())

    def uniform(self, low: float, high: float) -> float:
        return low + (high - low) * self.random()

    def direction(self) -> int:
        choices = (-1, 1)
        while True:
            index = int(self.engine.randint(0, 1 << 32, dtype=np.uint32)) >> 30
            if index < len(choices):
                return choices[index]

    def space(self, ink: Ink) -> float:
        return self.uniform(0.85, 1.25) * 1.45 * ink.space

    def indent(self) -> float:
        roll = self.random()
        small = 0.28
        large = 0.68
        if roll < small:
            return self.uniform(0, 2.5)
        if roll < large:
            return self.uniform(10, 20)
        return self.uniform(2.5, 10)


class FitError(ValueError):
    """The selected page settings leave too little room for ink."""


@dataclass(frozen=True)
class Ink:
    """A cached fragment with its spacing and possible breaks."""

    text: str
    item: InkVariant
    space: float
    continuation: tuple[str, ...] = ()

    def width(self, scale: float) -> float:
        """Scale the stored fragment width.

        Returns:
            The width in millimetres.

        """
        return self.item.width * scale


@dataclass(frozen=True)
class Positioned:
    """A transformed fragment and its page coordinates."""

    ink: Ink
    scale: float
    x: float
    y: float
    angle: float
    polygon: tuple[tuple[float, float], ...]
    box: tuple[float, float, float, float]


def bounds(polygon: Polygon) -> Box:
    """Find the rectangle enclosing a polygon.

    Returns:
        The minimum and maximum horizontal and vertical coordinates.

    """
    xs, ys = zip(*polygon, strict=True)
    return min(xs), min(ys), max(xs), max(ys)


def enters_diagram(box: Box, diagram: Box, bottom_gap: float = 0) -> bool:
    """Check a fragment against a reserved area and clearance.

    Returns:
        Whether the fragment intrudes on the diagram.

    """
    x0, y0, x1, y1 = box
    dx0, dy0, dx1, dy1 = diagram
    return (
        dy0 < dy1
        and x1 > dx0 - DIAGRAM_CLEARANCE + 0.001
        and x0 < dx1 + DIAGRAM_CLEARANCE - 0.001
        and y1 > dy0 + 0.001
        and y0 < dy1 + bottom_gap - 0.001
    )


def position(
    ink: Ink, scale: float, origin: Point, angle: float, distance: float
) -> Positioned:
    """Rotate a fragment around the row origin.

    Returns:
        The transformed stroke, polygon and bounds.

    """
    x, y = origin
    rad = math.radians(angle)
    cosine, sine = math.cos(rad), math.sin(rad)
    shift = -ink.item.baseline * scale
    points = []
    for dx, dy in (
        (0, 0),
        (ink.item.width, 0),
        (ink.item.width, ink.item.height),
        (0, ink.item.height),
    ):
        local_x, local_y = distance + dx * scale, shift + dy * scale
        points.append((
            x + cosine * local_x - sine * local_y,
            y + sine * local_x + cosine * local_y,
        ))
    draw_x, draw_y = (
        x + cosine * distance - sine * shift,
        y + sine * distance + cosine * shift,
    )
    polygon = tuple(points)
    return Positioned(
        ink, scale, draw_x, draw_y, angle, polygon, bounds(polygon)
    )


def vertical_band_at(polygon: Polygon, x: float) -> Point:
    """Intersect the polygon with a vertical line.

    Returns:
        The top and bottom at the given horizontal coordinate.

    """
    values = []
    for (ax, ay), (bx, by) in pairwise((*polygon, polygon[0])):
        if min(ax, bx) - EPSILON <= x <= max(ax, bx) + EPSILON:
            if abs(bx - ax) < EPSILON:
                values.extend((ay, by))
            else:
                values.append(ay + (by - ay) * ((x - ax) / (bx - ax)))
    return min(values), max(values)


def vertical_clearance(
    above: Polygon,
    below: Polygon,
    left: float | None = None,
    right: float | None = None,
) -> float:
    """Measure the smallest vertical gap over shared columns.

    Returns:
        The gap or infinity for disjoint horizontal ranges.

    """
    if left is None or right is None:
        ax0, _, ax1, _ = bounds(above)
        bx0, _, bx1, _ = bounds(below)
        left, right = max(ax0, bx0), min(ax1, bx1)
    if left >= right:
        return math.inf
    events = [
        left,
        right,
        *(x for x, _ in (*above, *below) if left < x < right),
    ]
    return min(
        vertical_band_at(below, x)[0] - vertical_band_at(above, x)[1]
        for x in events
    )


type Placement = tuple[list[Positioned], Box, float, float, float, float]


@dataclass(frozen=True)
class _RowTarget:
    index: int
    angle: float
    desired_x: float
    start_y: float
    state: dict[str, object]


@dataclass
class _Line:
    items: list[Ink] = field(default_factory=list)
    distances: list[float] = field(default_factory=list)
    width: float = 0.0

    def append(self, ink: Ink, space: float, scale: float) -> None:
        self.items.append(ink)
        self.distances.append(self.width + space)
        self.width += space + ink.width(scale)

    def prefix(self, count: int) -> _Line:
        return _Line(self.items[:count], self.distances[:count])

    def render(
        self, scale: float, angle: float, origin: Point, ratio: float
    ) -> list[Positioned]:
        return [
            position(ink, scale, origin, angle, distance * ratio)
            for ink, distance in zip(self.items, self.distances, strict=True)
        ]


@dataclass
class _BlockFlow:
    page: PageLayout
    block_index: int
    angle: float
    indent: float
    start: float
    previous_top: float
    baseline: float | None = None
    index: int = 0
    line: _Line = field(default_factory=_Line)
    pending: Figure | None = None

    def split_first(self) -> None:
        first = self.line.items[0]
        if not first.continuation:
            msg = f"Too wide alongside figure: {first.text}"
            raise FitError(msg)
        fragments = self.page.split_ink(first)
        steps = [0.0]
        for fragment, following in pairwise(fragments):
            gap = self.page.rng.space(following)
            steps.append(steps[-1] + fragment.width(self.page.scale) + gap)
        extra = (
            steps[-1]
            + fragments[-1].width(self.page.scale)
            - first.width(self.page.scale)
        )
        self.line.items = [*fragments, *self.line.items[1:]]
        self.line.distances = [
            *steps,
            *(offset + extra for offset in self.line.distances[1:]),
        ]

    def flush(self, *, one: bool = False) -> None:
        while self.line.items:
            placed = self.page.row(self.line, self, self.indent)
            if placed is None:
                self.split_first()
                continue
            self.baseline, self.previous_top, count = placed
            self.index += 1
            rest = self.line.distances[count:]
            items = self.line.items[count:]
            distances = [offset - rest[0] for offset in rest]
            width = (
                distances[-1] + items[-1].width(self.page.scale)
                if items
                else 0.0
            )
            self.line = _Line(items, distances, width)
            if one:
                return

    def number(self, row: Row) -> None:
        self.flush()
        line = _Line()
        for ink in self.page.pieces(row.parts):
            gap = self.page.rng.space(ink) if line.items else 0.0
            line.append(ink, gap, self.page.scale)
        if not line.items:
            return
        placed = self.page.row(line, self, min(self.indent, 4))
        if placed is None or placed[2] != len(line.items):
            msg = (
                "Task number is too wide alongside figure: "
                f"{line.items[0].text}"
            )
            raise FitError(msg)
        self.baseline, self.previous_top, _ = placed
        self.index += 1
        if self.pending is not None:
            number_bottom = self.page.rows[-1]["bounds_mm"][3]
            bottom = self.page.open_figure(
                self.pending, number_bottom + DIAGRAM_CLEARANCE
            )
            if self.pending.side == "full":
                self.start = bottom + FULL_FIGURE_GAP
                self.baseline = None
                self.previous_top = self.start
            self.pending = None

    def add(self, row: Row) -> None:
        if row.number:
            self.number(row)
            return
        joined_row = bool(self.line.items)
        for ink in self.page.pieces(row.parts):
            gap = self.page.rng.space(ink) if self.line.items else 0.0
            if joined_row:
                gap = max(gap, 4.5)
                joined_row = False
            width = ink.width(self.page.scale)
            while (
                self.line.items
                and (self.line.width + gap + width) * 1.02 + 1.1
                > self.page.right - self.page.left
            ):
                self.flush(one=True)
            self.line.append(
                ink, gap if self.line.items else 0.0, self.page.scale
            )


class PageLayout:
    """Place consecutive blocks within the margins of one A4 page."""

    def __init__(
        self,
        cache: InkCache,
        page_number: int,
        seed: int,
        margin: float,
        metrics: Point,
    ) -> None:
        """Set up the page margins, scale and reproducible spacing."""
        scale, density = metrics
        self.cache = cache
        self.seed = seed * 1009 + page_number * 917
        self.rng = _LayoutRandom(self.seed)
        self.occurrences: dict[tuple[PartKind, str], int] = {}
        self.margin = margin
        self.scale = scale
        self.density = density
        self.block_density = density
        self.rows: list[RowReport] = []
        self.legacy_diagrams: list[Box] = []
        self.figures: dict[str, Box] = {}
        self.active: Box | None = None
        self.ink: list[Positioned] = []
        self.bottom = margin
        self.last_kind: str | None = None

    @property
    def left(self) -> float:
        """The first usable horizontal coordinate."""
        return self.margin

    @property
    def right(self) -> float:
        """The right edge after reserving any active diagram."""
        if self.active:
            return self.active[0] - DIAGRAM_CLEARANCE
        return PAGE_W - self.margin

    @property
    def diagrams(self) -> list[Box]:
        """All legacy and marked figure rectangles."""
        return self.legacy_diagrams + list(self.figures.values())

    def ink_for(
        self,
        kind: PartKind,
        text: str,
        space: float = 1,
        continuation: tuple[str, ...] = (),
    ) -> Ink:
        """Select a variant in occurrence order.

        Returns:
            A fragment with its spacing and possible continuations.

        """
        key = (kind, text)
        count = self.occurrences.get(key, 0)
        self.occurrences[key] = count + 1
        return Ink(
            text, self.cache.variant(kind, text, count), space, continuation
        )

    def split_ink(self, ink: Ink) -> list[Ink]:
        """Split a formula at permitted continuation points.

        Returns:
            The individual cached fragments.

        """
        return [
            self.ink_for("math", text, ink.space if i == 0 else 1)
            for i, text in enumerate(ink.continuation)
        ]

    def pieces(self, parts: tuple[Part, ...]) -> Iterator[Ink]:
        """Fit fragments or split long equations at the page width.

        Yields:
            Drawable fragments in source order.

        Raises:
            FitError: A fragment cannot fit even after splitting.

        """
        for part in parts:
            ink = self.ink_for(
                part.kind, part.text, part.space, part.continuation
            )
            width = self.right - self.left - 1.1
            if ink.width(self.scale * 1.02) <= width:
                yield ink
            elif part.continuation:
                for candidate in self.split_ink(ink):
                    if candidate.width(self.scale * 1.02) > width:
                        msg = f"Too wide at this size: {candidate.text}"
                        raise FitError(msg)
                    yield candidate
            else:
                msg = f"Too wide at this size: {part.text}"
                raise FitError(msg)

    def figure_geometry(self, figure: Figure) -> Point:
        """Measure the figure width from its placement rule.

        Returns:
            Left and right edges in millimetres.

        """
        if figure.side == "full":
            return self.margin, PAGE_W - self.margin
        working = PAGE_W - 2 * self.margin
        width = working * figure.width_pct / 100
        if figure.side == "right":
            x1 = PAGE_W - self.margin
            x0 = x1 - width
        else:
            x0 = self.margin
            x1 = x0 + width
        return x0, x1

    def check_figure(self, figure: Figure, box: Box) -> None:
        """Check page bounds and existing figure reservations.

        Raises:
            FitError: The proposed figure exceeds or overlaps a
                reservation.

        """
        x0, top, x1, bottom = box
        if bottom <= top:
            return
        if bottom > PAGE_H - self.margin + EPSILON:
            msg = f"Reserved figure {figure.id!r} does not fit on this page."
            raise FitError(msg)
        for other_id, (
            other_x0,
            other_top,
            other_x1,
            other_bottom,
        ) in self.figures.items():
            if other_id == figure.id:
                continue
            width = min(x1, other_x1) - max(x0, other_x0)
            height = min(bottom, other_bottom) - max(top, other_top)
            if width > EPSILON and height > EPSILON:
                msg = (
                    f"Reserved figures {other_id!r} and {figure.id!r} overlap."
                )
                raise FitError(msg)

    def open_figure(self, figure: Figure, top: float) -> float:
        """Reserve space before placing the anchored text.

        Returns:
            The lower edge of the reserved area.

        Raises:
            FitError: A full-width reservation has no height.

        """
        x0, x1 = self.figure_geometry(figure)
        if figure.side == "full":
            # A full-width reservation occupies its own band, including
            # when the preceding text ended above the bottom of a side
            # figure.
            top = max(
                top,
                max((diagram[3] for diagram in self.diagrams), default=top),
            )
            height = (
                figure.min_height_mm
                if figure.height_mm is None
                else figure.height_mm
            )
            if height <= 0:
                msg = "A full-width figure needs a positive height."
                raise FitError(msg)
        elif figure.height_mm is None:
            height = figure.min_height_mm
        else:
            height = figure.height_mm
        bottom = top + height
        self.check_figure(figure, (x0, top, x1, bottom))
        if figure.side != "full" and figure.height_mm is None:
            # During the anchor block the automatic area follows its
            # last row.
            bottom = PAGE_H - self.margin
        self.figures[figure.id] = (x0, top, x1, bottom)
        if figure.side == "full":
            self.bottom = bottom
        return bottom

    def place_row(
        self, line: _Line, target: _RowTarget, limits: Point
    ) -> Placement | None:
        """Fit and position one row within horizontal limits.

        Returns:
            A complete placement or None when the row is too wide.

        """
        left, right = limits
        angle = target.angle
        rotation = (
            self.rng.uniform(-1, 1)
            if target.index and self.rng.random() < ROTATION_CHANCE
            else 0
        )
        angle = min(3.0, max(-3.0, angle + rotation))
        scale = self.scale * (
            self.rng.uniform(0.96, 1.03)
            if self.rng.random() < RESCALE_CHANCE
            else 1
        )
        ratio = scale / self.scale
        draft = line.render(scale, angle, (0, 0), ratio)
        x0 = min(p.box[0] for p in draft)
        x1 = max(p.box[2] for p in draft)
        if x1 - x0 > right - left:
            angle = 0
            draft = line.render(scale, angle, (0, 0), ratio)
            x0, _, x1, _ = bounds(
                tuple(pt for piece in draft for pt in piece.polygon)
            )
        if x1 - x0 > right - left + 0.001:
            return None
        x = max(left - x0, min(right - x1, target.desired_x))
        provisional = line.render(scale, angle, (x, 0), ratio)
        y = self.clear_baseline(provisional, target.start_y)
        ink = line.render(scale, angle, (x, y), ratio)
        box = bounds(tuple(pt for piece in ink for pt in piece.polygon))
        return ink, box, angle, scale, x, y

    def clear_baseline(
        self, provisional: list[Positioned], start_y: float
    ) -> float:
        """Move the row down until it clears earlier strokes.

        Returns:
            The adjusted baseline.

        """
        y = start_y - min(p.box[1] for p in provisional)
        # Vary line spacing by roughly 10-20% on part of the rows, not
        # on every row, and keep the rest close to the block's own
        # rhythm.
        if self.rng.random() < LOOSE_ROW_CHANCE:
            gap = self.block_density * self.rng.uniform(1.06, 1.20)
        else:
            gap = self.block_density * self.rng.uniform(0.97, 1.04)
        near = [p for p in self.ink if p.box[3] >= start_y - 24]
        for prev in near:
            for candidate in provisional:
                # Most pieces are either side by side or already
                # separated vertically. Their boxes can rule out a
                # collision without finding the precise edges of both
                # rotated polygons.
                if y + candidate.box[1] - prev.box[3] >= gap:
                    continue
                left = max(prev.box[0], candidate.box[0])
                right = min(prev.box[2], candidate.box[2])
                if left >= right:
                    continue
                clearance = vertical_clearance(
                    prev.polygon, candidate.polygon, left, right
                )
                y = max(y, gap - clearance)
        return y

    def record_row(self, placement: Placement, block: int) -> Point:
        """Append the positioned ink and report its geometry.

        Returns:
            The new baseline and top edge.

        Raises:
            FitError: The row extends beyond the bottom margin.

        """
        ink, box, angle, scale, x, y = placement
        self.bottom = max(self.bottom, box[3])
        if self.bottom > PAGE_H - self.margin:
            msg = f"Page does not fit near: {ink[0].ink.text}"
            raise FitError(msg)
        self.ink.extend(ink)
        self.rows.append({
            "text": " ".join(piece.ink.text for piece in ink),
            "block": block,
            "angle": round(angle, 3),
            "indent_mm": round(x, 3),
            "baseline_mm": round(y, 3),
            "bounds_mm": box,
            "polygons": [piece.polygon for piece in ink],
            "x_height_mm": round(scale * 18 * 0.442, 3),
            "block_density": round(self.block_density, 3),
        })
        return y, box[1]

    def _diagram(self, block: DiagramStart | DiagramEnd) -> None:
        if block.kind == "diagram_start":
            top = self.bottom + DIAGRAM_CLEARANCE
            x1 = PAGE_W - self.margin
            x0 = x1 - (PAGE_W - 2 * self.margin) * DIAGRAM_SHARE
            self.active = (x0, top, x1, top + block.height)
            self.legacy_diagrams.append(self.active)
            if self.active[3] > PAGE_H - self.margin:
                msg = "Reserved diagram does not fit on this page."
                raise FitError(msg)
            return
        if self.active is None:
            msg = "Missing diagram opening marker."
            raise FitError(msg)
        self.bottom = max(self.bottom, self.active[3] + DIAGRAM_CLEARANCE)
        self.active = None
        self.last_kind = None
        return

    def _gap(self, block: Block | LegacyText, *, starts_number: bool) -> float:
        if not self.rows and not self.figures:
            block_gap = 0.0
        elif isinstance(block, Block) and block.role == "continuation":
            block_gap = 0.6 * self.density
        else:
            block_gap = self.rng.uniform(1.7, 3.9) * self.density
            if starts_number:
                block_gap += self.rng.uniform(1.2, 2.8)
            elif self.last_kind == "number":
                block_gap = 0.0
        return block_gap

    def _flow(self, block_index: int, block: Block | LegacyText) -> _BlockFlow:
        self.block_density = self.density
        if block.kind == "block":
            # Use a separate seeded stream so the block's spacing does
            # not disturb the selection of its indent, tilt, or
            # handwriting.
            spacing_rng = _LayoutRandom(self.seed + (block_index + 1) * 65537)
            if spacing_rng.random() < DENSITY_CHANCE:
                self.block_density *= spacing_rng.uniform(0.87, 1.13)

        starts_number = (
            block.starts_number
            if isinstance(block, Block)
            else block.kind == "number"
        )
        angle = self.rng.uniform(-2.7, 2.7)
        if self.rng.random() < FLAT_BLOCK_CHANCE:
            angle *= 0.22
        indent = self.rng.indent()
        if self.active:
            indent = min(indent, 8)
        if isinstance(block, LegacyText) and block.aside:
            indent += min(25, (self.right - self.left) * 0.18)
        if starts_number:
            indent = min(indent, 8)
        start = self.bottom + self._gap(block, starts_number=starts_number)
        figure = block.figure if isinstance(block, Block) else None
        figure_pending = None
        if figure is not None:
            if figure.after == "block_start" or not starts_number:
                area_bottom = self.open_figure(figure, start)
                if figure.side == "full":
                    start = area_bottom + FULL_FIGURE_GAP
            else:
                figure_pending = figure

        return _BlockFlow(
            self,
            block_index,
            angle,
            indent,
            start,
            start,
            pending=figure_pending,
        )

    def block(self, block_index: int, block: PageBlock) -> None:
        """Place a source block and update its figure reservation."""
        if isinstance(block, (DiagramStart, DiagramEnd)):
            self._diagram(block)
            return
        flow = self._flow(block_index, block)
        for source_index, row in enumerate(block.rows):
            if row.break_before or (
                source_index and self.active and flow.line.items
            ):
                flow.flush()
            flow.add(row)
        flow.flush()
        figure = block.figure if isinstance(block, Block) else None
        if (
            figure is not None
            and figure.side != "full"
            and figure.height_mm is None
        ):
            x0, area_top, x1, _ = self.figures[figure.id]
            area_bottom = max(self.bottom, area_top + figure.min_height_mm)
            if area_bottom > area_top:
                box = (x0, area_top, x1, area_bottom)
                self.check_figure(figure, box)
                self.figures[figure.id] = box
            else:
                del self.figures[figure.id]
        self.last_kind = block.kind

    def wrap_row(
        self, line: _Line, target: _RowTarget
    ) -> tuple[Placement | None, bool]:
        """Retry the row beside any intersecting figure.

        Returns:
            A placement and whether available width was reduced.

        """
        left, right = self.left, self.right
        while left < right:
            self.rng.engine.set_state(target.state)
            placement = self.place_row(line, target, (left, right))
            if placement is None:
                break
            limits = (left, right)
            for diagram in self.figures.values():
                if not any(
                    enters_diagram(piece.box, diagram)
                    for piece in placement[0]
                ):
                    continue
                if diagram[0] == self.margin:
                    left = max(left, diagram[2] + DIAGRAM_CLEARANCE)
                else:
                    right = min(right, diagram[0] - DIAGRAM_CLEARANCE)
            if (left, right) == limits:
                return placement, limits != (self.left, self.right)
        return None, False

    def recover_row_width(
        self, line: _Line, target: _RowTarget, placement: Placement, count: int
    ) -> tuple[Placement, int]:
        """Try a wider row below the figure without losing height.

        Returns:
            The best placement and number of fitted fragments.

        """
        start_y = target.start_y
        top = placement[1][1]
        ends = sorted({
            box[3]
            for box in self.figures.values()
            if start_y < box[3] <= top + EPSILON
        })
        if not ends:
            return placement, count
        best_state = self.rng.engine.get_state(legacy=False)
        for length in range(len(line.items), count - 1, -1):
            for bottom in ends:
                candidate, _ = self.wrap_row(
                    line.prefix(length), replace(target, start_y=bottom)
                )
                if candidate is not None and candidate[1][1] <= top + EPSILON:
                    placement, count = candidate, length
                    top = candidate[1][1]
                    best_state = self.rng.engine.get_state(legacy=False)
            if count == length:
                break
        self.rng.engine.set_state(best_state)
        return placement, count

    def row(
        self, line: _Line, flow: _BlockFlow, indent: float
    ) -> tuple[float, float, int] | None:
        """Fit the longest available prefix of a row.

        Returns:
            Baseline, top and count or None when splitting is needed.

        Raises:
            FitError: The rotated ink exceeds the available width.

        """
        index, angle, start = flow.index, flow.angle, flow.start
        previous_top, baseline = flow.previous_top, flow.baseline
        initial_state = self.rng.engine.get_state(legacy=False)
        shift = (
            self.rng.direction() * self.rng.uniform(2, 7)
            if index and self.rng.random() < DRIFT_CHANCE
            else 0
        )
        drift = math.sin(math.radians(angle)) * (previous_top - start)
        desired_x = self.left + indent + shift - drift
        start_y = (
            start
            if baseline is None
            else max(previous_top + 1.3, baseline - 4)
        )
        target = _RowTarget(
            index,
            angle,
            desired_x,
            start_y,
            self.rng.engine.get_state(legacy=False),
        )
        for count in range(len(line.items), 0, -1):
            placement, narrowed = self.wrap_row(line.prefix(count), target)
            if placement is None:
                if not self.figures:
                    msg = f"Rotated row is too wide: {line.items[0].text}"
                    raise FitError(msg)
                continue
            if narrowed or count < len(line.items):
                placement, _ = self.recover_row_width(
                    line, target, placement, count
                )
            return (
                *self.record_row(placement, flow.block_index),
                len(placement[0]),
            )
        self.rng.engine.set_state(initial_state)
        return None

    def verify(self) -> None:
        """Check margins, figure reservations and gaps between rows."""
        for piece in self.ink:
            x0, y0, x1, y1 = piece.box
            ensure(
                min(x0, y0, PAGE_W - x1, PAGE_H - y1) >= self.margin - 0.001,
                "Drawing outside the page margins",
            )
            for diagram in self.figures.values():
                ensure(
                    not enters_diagram((x0, y0, x1, y1), diagram),
                    "ink enters reserved figure area",
                )
            for diagram in self.legacy_diagrams:
                ensure(
                    not enters_diagram(
                        (x0, y0, x1, y1), diagram, DIAGRAM_CLEARANCE
                    ),
                    "ink enters legacy diagram area",
                )
        for dx0, dy0, dx1, dy1 in self.diagrams:
            ensure(
                dx0 >= self.margin - 0.001, "Drawing outside the page margins"
            )
            ensure(
                dx1 <= PAGE_W - self.margin + 0.001,
                "Drawing outside the page margins",
            )
            ensure(
                dy0 >= self.margin - 0.001, "Drawing outside the page margins"
            )
            ensure(
                dy1 <= PAGE_H - self.margin + 0.001,
                "Drawing outside the page margins",
            )
        # Compare rows in writing order, rather than symbols within an
        # equation.
        for i, above in enumerate(self.rows):
            for below in self.rows[i + 1 :]:
                if above["bounds_mm"][3] + 0.25 <= below["bounds_mm"][1]:
                    continue
                ensure(
                    all(
                        vertical_clearance(a, b) >= ROW_GAP
                        for a in above["polygons"]
                        for b in below["polygons"]
                    ),
                    "Insufficient clearance between rows",
                )


def ensure(condition: object, message: str) -> None:
    """Reject invalid output even when running optimized Python.

    Raises:
        AssertionError: A geometric or export invariant failed.

    """
    if not condition:
        raise AssertionError(message)


def validate_margin(margin: float) -> None:
    """Check the requested margin in millimetres.

    Raises:
        ValueError: The margin is outside 5 to 15 mm.

    """
    if not MIN_MARGIN <= margin <= MAX_MARGIN:
        msg = "Page margin must be 5\u201315 mm."
        raise ValueError(msg)


def layout(
    document: Document[Page | LegacyPage],
    cache: InkCache,
    seed: int,
    margin: float,
    *,
    fixed: LayoutScale | None = None,
) -> tuple[list[PageLayout], float]:
    """Place every page at a single scale for this seed.

    Returns:
        Positioned pages and the selected size factor.

    Raises:
        FitError: No available scale fits every page.

    """
    validate_margin(margin)
    errors = []
    options = (
        (1.00, 1.0),
        (1.00, 0.83),
        (0.97, 0.88),
        (0.94, 0.85),
        (0.92, 0.80),
        (0.90, 0.82),
        (0.90, 0.78),
        (0.88, 0.78),
        (0.86, 0.76),
        (0.84, 0.74),
        (0.82, 0.72),
        (0.80, 0.70),
        (0.78, 0.68),
        (MIN_SIZE_FACTOR, MIN_DENSITY),
    )
    if fixed is not None:
        options = ((fixed.size_factor, fixed.density),)
    for size, density in options:
        result = []
        try:
            for page_index, source in enumerate(document.pages, 1):
                page = PageLayout(
                    cache,
                    page_index,
                    seed,
                    margin,
                    (BASE_SCALE * size, density),
                )
                for index, block in enumerate(source.blocks):
                    page.block(index, block)
                page.verify()
                result.append(page)
        except FitError as error:
            errors.append(str(error))
        else:
            return result, size
    msg = f"Cannot fit the requested A4 pages. {errors[-1]}"
    raise FitError(msg)
