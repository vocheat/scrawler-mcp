"""Seeded handwritten page layout in millimetres."""

from dataclasses import dataclass
import math
from random import Random

PAGE_W, PAGE_H = 210.0, 297.0
PT_PER_MM = 72 / 25.4
DIAGRAM_SHARE = 0.33
DIAGRAM_CLEARANCE = 7.0
BASE_SCALE = 0.80 / PT_PER_MM
MIN_SIZE_FACTOR = .76
MIN_DENSITY = .66
FULL_FIGURE_GAP = 1.0


class FitError(ValueError):
    pass


@dataclass(frozen=True)
class Ink:
    text: str
    item: dict
    space: float
    continuation: tuple[str, ...] = ()
    kind: str = "text"  # "text" or "math"
    variant: int = 0  # which of the cached strokes of this fragment the page uses

    def width(self, scale):
        return self.item["width"] * scale


@dataclass(frozen=True)
class Positioned:
    ink: Ink
    scale: float
    x: float
    y: float
    angle: float
    polygon: tuple[tuple[float, float], ...]
    box: tuple[float, float, float, float]


def bounds(polygon):
    xs, ys = zip(*polygon)
    return min(xs), min(ys), max(xs), max(ys)


def enters_diagram(box, diagram, bottom_gap=0):
    x0, y0, x1, y1 = box
    dx0, dy0, dx1, dy1 = diagram
    return (
        dy0 < dy1
        and x1 > dx0 - DIAGRAM_CLEARANCE + 0.001
        and x0 < dx1 + DIAGRAM_CLEARANCE - 0.001
        and y1 > dy0 + 0.001
        and y0 < dy1 + bottom_gap - 0.001
    )


def position(ink, scale, x, y, angle, distance):
    rad = math.radians(angle)
    cosine, sine = math.cos(rad), math.sin(rad)
    shift = -ink.item["baseline"] * scale
    points = []
    for dx, dy in ((0, 0), (ink.item["width"], 0),
                   (ink.item["width"], ink.item["height"]), (0, ink.item["height"])):
        local_x, local_y = distance + dx * scale, shift + dy * scale
        points.append((x + cosine * local_x - sine * local_y, y + sine * local_x + cosine * local_y))
    draw_x, draw_y = x + cosine * distance - sine * shift, y + sine * distance + cosine * shift
    polygon = tuple(points)
    return Positioned(ink, scale, draw_x, draw_y, angle, polygon, bounds(polygon))


def vertical_band_at(polygon, x):
    values = []
    for (ax, ay), (bx, by) in zip(polygon, (*polygon[1:], polygon[0])):
        if min(ax, bx) - 1e-7 <= x <= max(ax, bx) + 1e-7:
            if abs(bx - ax) < 1e-7:
                values.extend((ay, by))
            else:
                values.append(ay + (by - ay) * ((x - ax) / (bx - ax)))
    return min(values), max(values)


def vertical_clearance(above, below, left=None, right=None):
    """Smallest vertical gap over the shared x coordinates."""
    if left is None or right is None:
        ax0, _, ax1, _ = bounds(above)
        bx0, _, bx1, _ = bounds(below)
        left, right = max(ax0, bx0), min(ax1, bx1)
    if left >= right:
        return math.inf
    events = [left, right, *(x for x, _ in (*above, *below) if left < x < right)]
    return min(vertical_band_at(below, x)[0] - vertical_band_at(above, x)[1] for x in events)


class PageLayout:
    def __init__(self, cache, page_number, seed, margin, scale, density):
        self.cache = cache
        self.seed = seed * 1009 + page_number * 917
        self.rng = Random(self.seed)
        self.occurrences = {}
        self.margin = margin
        self.scale = scale
        self.density = density
        self.block_density = density
        self.rows = []
        self.legacy_diagrams = []
        self.figures = {}
        self.growing = set()  # ids of automatic side figures whose block is still being written
        self.active = None
        self.below_diagram = False  # a row of the running legacy diagram's block is below it
        self.ink = []
        self.bottom = margin
        self.last_kind = None

    @property
    def left(self):
        return self.margin

    @property
    def right(self):
        if self.active and not self.below_diagram:
            return self.active[0] - DIAGRAM_CLEARANCE
        return PAGE_W - self.margin

    @property
    def diagrams(self):
        return self.legacy_diagrams + list(self.figures.values())

    def ink_for(self, kind, text, space=1, continuation=()):
        candidates = self.cache[kind][text]
        key = (kind, text)
        count = self.occurrences.get(key, 0)
        self.occurrences[key] = count + 1
        return Ink(text, candidates[count % len(candidates)], space, continuation, kind, count % len(candidates))

    def split_ink(self, ink):
        return [
            self.ink_for("math", text, ink.space if i == 0 else 1)
            for i, text in enumerate(ink.continuation)
        ]

    def pieces(self, parts):
        # A fragment has to fit the page only: a row that is too wide beside a figure or a
        # legacy diagram moves below it (see below_figures).
        for part in parts:
            ink = self.ink_for(part.kind, part.text, part.space, part.continuation)
            width = PAGE_W - 2 * self.margin - 1.1
            if ink.width(self.scale * 1.02) <= width:
                yield ink
            elif part.continuation:
                for candidate in self.split_ink(ink):
                    if candidate.width(self.scale * 1.02) > width:
                        raise FitError(f"Too wide at this size: {candidate.text}")
                    yield candidate
            else:
                raise FitError(f"Too wide at this size: {part.text}")

    def figure_geometry(self, figure):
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

    def check_figure(self, figure, box):
        x0, top, x1, bottom = box
        if bottom <= top:
            return
        if bottom > PAGE_H - self.margin + 1e-7:
            raise FitError(f"Reserved figure {figure.id!r} does not fit on this page.")
        for other_id, (other_x0, other_top, other_x1, other_bottom) in self.figures.items():
            if other_id == figure.id:
                continue
            width = min(x1, other_x1) - max(x0, other_x0)
            height = min(bottom, other_bottom) - max(top, other_top)
            if width > 1e-7 and height > 1e-7:
                raise FitError(f"Reserved figures {other_id!r} and {figure.id!r} overlap.")

    def open_figure(self, figure, top):
        x0, x1 = self.figure_geometry(figure)
        height = figure.min_height_mm if figure.height_mm is None else figure.height_mm
        if figure.side == "full":
            # A full-width reservation occupies its own band, including when
            # the preceding text ended above the bottom of a side figure.
            top = max(top, max((diagram[3] for diagram in self.diagrams), default=top))
            if height <= 0:
                raise FitError("A full-width figure needs a positive height.")
        else:
            # A side area starts below the earlier areas it would meet, so that two blocks
            # with figures on one side stack them; areas on opposite sides of the page
            # may still share a band.
            top = max((top, *(diagram[3] for diagram in self.diagrams
                              if min(x1, diagram[2]) > max(x0, diagram[0]))))
        bottom = top + height
        self.check_figure(figure, (x0, top, x1, bottom))
        if figure.side != "full" and figure.height_mm is None:
            # During the anchor block the automatic area follows its last row.
            bottom = PAGE_H - self.margin
            self.growing.add(figure.id)
        self.figures[figure.id] = (x0, top, x1, bottom)
        if figure.side == "full":
            self.bottom = bottom
        return bottom

    def place_row(self, items, distances, row_index, angle, desired_x, start_y, left, right):
        rotation = self.rng.uniform(-1, 1) if row_index and self.rng.random() < 0.58 else 0
        angle = min(3.0, max(-3.0, angle + rotation))
        scale = self.scale * (self.rng.uniform(0.96, 1.03) if self.rng.random() < 0.38 else 1)
        # Distances were measured at the block's base scale; keep the row's own
        # spacing in proportion when the whole row is scaled up or down.
        ratio = scale / self.scale
        distances = [distance * ratio for distance in distances]
        draft = [position(ink, scale, 0, 0, angle, distance) for ink, distance in zip(items, distances)]
        x0 = min(p.box[0] for p in draft)
        x1 = max(p.box[2] for p in draft)
        if x1 - x0 > right - left:
            angle = 0
            draft = [position(ink, scale, 0, 0, angle, distance) for ink, distance in zip(items, distances)]
            x0, _, x1, _ = bounds(tuple(pt for piece in draft for pt in piece.polygon))
        if x1 - x0 > right - left + 0.001:
            return None
        x = max(left - x0, min(right - x1, desired_x))
        provisional = [position(ink, scale, x, 0, angle, distance) for ink, distance in zip(items, distances)]
        y = start_y - min(p.box[1] for p in provisional)
        # Vary line spacing by roughly 10–20% on part of the rows, not on every
        # row, and keep the rest close to the block's own rhythm.
        if self.rng.random() < 0.45:
            gap = self.block_density * self.rng.uniform(1.06, 1.20)
        else:
            gap = self.block_density * self.rng.uniform(0.97, 1.04)
        near = [p for p in self.ink if p.box[3] >= start_y - 24]
        for prev in near:
            for candidate in provisional:
                # Most pieces are either side by side or already separated
                # vertically. Their boxes can rule out a collision without
                # finding the precise edges of both rotated polygons.
                if y + candidate.box[1] - prev.box[3] >= gap:
                    continue
                left = max(prev.box[0], candidate.box[0])
                right = min(prev.box[2], candidate.box[2])
                if left >= right:
                    continue
                clearance = vertical_clearance(prev.polygon, candidate.polygon, left, right)
                y = max(y, gap - clearance)
        ink = [position(item, scale, x, y, angle, distance) for item, distance in zip(items, distances)]
        box = bounds(tuple(pt for piece in ink for pt in piece.polygon))
        return ink, box, angle, scale, x, y

    def record_row(self, placement, block):
        ink, box, angle, scale, x, y = placement
        self.bottom = max(self.bottom, box[3])
        if self.bottom > PAGE_H - self.margin:
            raise FitError(f"Page does not fit near: {ink[0].ink.text}")
        self.ink.extend(ink)
        self.rows.append({
            "text": " ".join(piece.ink.text for piece in ink),
            "block": block,
            "angle": round(angle, 3),
            "indent_mm": round(x, 3),
            "baseline_mm": round(y, 3),
            "bounds_mm": box,
            "polygons": [piece.polygon for piece in ink],
            # What each drawn fragment is and which cached strokes it uses, for redraw_fragments.
            "pieces": [{"kind": piece.ink.kind, "text": piece.ink.text, "variant": piece.ink.variant,
                        "box_mm": [round(v, 2) for v in piece.box]} for piece in ink],
            "x_height_mm": round(scale * 18 * 0.442, 3),
            "block_density": round(self.block_density, 3),
        })
        return y, box[1]

    def block(self, block_index, block):
        if block.kind == "diagram_start":
            top = self.bottom + DIAGRAM_CLEARANCE
            x1 = PAGE_W - self.margin
            x0 = x1 - (PAGE_W - 2 * self.margin) * DIAGRAM_SHARE
            self.active = (x0, top, x1, top + block.height)
            self.below_diagram = False
            self.legacy_diagrams.append(self.active)
            if self.active[3] > PAGE_H - self.margin:
                raise FitError("Reserved diagram does not fit on this page.")
            return
        if block.kind == "diagram_end":
            self.bottom = max(self.bottom, self.active[3] + DIAGRAM_CLEARANCE)
            self.active = None
            self.last_kind = None
            return

        self.block_density = self.density
        if block.kind == "block":
            # Use a separate seeded stream so the block's spacing does not
            # disturb the selection of its indent, tilt, or handwriting.
            spacing_rng = Random(self.seed + (block_index + 1) * 65537)
            if spacing_rng.random() < 0.65:
                self.block_density *= spacing_rng.uniform(0.87, 1.13)

        starts_number = bool(block.rows) and block.rows[0].number
        angle = self.rng.uniform(-2.7, 2.7)
        if self.rng.random() < 0.30:
            angle *= 0.22
        roll = self.rng.random()
        if roll < 0.28:
            indent = self.rng.uniform(0, 2.5)
        elif roll < 0.68:
            indent = self.rng.uniform(10, 20)
        else:
            indent = self.rng.uniform(2.5, 10)
        if self.active:
            indent = min(indent, 8)
        if block.aside:
            indent += min(25, (self.right - self.left) * 0.18)
        if block.kind == "number" or starts_number:
            indent = min(indent, 8)
        if not self.rows and not self.figures:
            block_gap = 0.0
        elif block.role == "continuation":
            block_gap = 0.6 * self.density
        else:
            block_gap = self.rng.uniform(1.7, 3.9) * self.density
            if block.kind == "number" or starts_number:
                block_gap += self.rng.uniform(1.2, 2.8)
            elif self.last_kind == "number":
                block_gap = 0.0
        start = self.bottom + block_gap

        figure = block.figure
        figure_pending = None
        if figure is not None:
            if figure.after == "block_start" or not starts_number:
                area_bottom = self.open_figure(figure, start)
                if figure.side == "full":
                    start = area_bottom + FULL_FIGURE_GAP
            else:
                figure_pending = figure

        items, distances = [], []
        width = 0.0
        row_index = 0
        baseline = None
        previous_top = start

        def flush(one=False):
            nonlocal baseline, previous_top, row_index, items, distances, width
            while items:
                placed = self.row(
                    items, distances, block_index, row_index, angle, indent, start, baseline, previous_top
                )
                if placed is None:
                    if not items[0].continuation:
                        placed = self.below_figures(
                            items, distances, block_index, row_index, angle, indent, start
                        )
                        if placed is None:
                            raise FitError(f"Too wide alongside figure: {items[0].text}")
                    else:
                        fragments = self.split_ink(items[0])
                        steps = [0.0]
                        for fragment, next_fragment in zip(fragments, fragments[1:]):
                            gap = self.rng.uniform(0.85, 1.25) * 1.45 * next_fragment.space
                            steps.append(steps[-1] + fragment.width(self.scale) + gap)
                        extra = steps[-1] + fragments[-1].width(self.scale) - items[0].width(self.scale)
                        items = fragments + items[1:]
                        distances = steps + [offset + extra for offset in distances[1:]]
                        continue
                baseline, previous_top, count = placed
                row_index += 1
                items = items[count:]
                rest = distances[count:]
                distances = [offset - rest[0] for offset in rest] if rest else []
                width = distances[-1] + items[-1].width(self.scale) if items else 0.0
                if one:
                    return

        for source_index, row in enumerate(block.rows):
            if row.break_before:
                flush()
            elif source_index and self.active and items:
                flush()
            if row.number:
                flush()
                number_items, number_distances, number_width = [], [], 0.0
                for ink in self.pieces(row.parts):
                    word_space = (
                        self.rng.uniform(0.85, 1.25) * 1.45 * ink.space if number_items else 0.0
                    )
                    number_items.append(ink)
                    number_distances.append(number_width + word_space)
                    number_width += word_space + ink.width(self.scale)
                if number_items:
                    placed = self.row(
                        number_items,
                        number_distances,
                        block_index,
                        row_index,
                        angle,
                        min(indent, 4),
                        start,
                        baseline,
                        previous_top,
                    )
                    if placed is None or placed[2] != len(number_items):
                        raise FitError(f"Task number is too wide alongside figure: {number_items[0].text}")
                    baseline, previous_top, _ = placed
                    row_index += 1
                    if figure_pending is not None:
                        number_bottom = self.rows[-1]["bounds_mm"][3]
                        area_bottom = self.open_figure(figure_pending, number_bottom + DIAGRAM_CLEARANCE)
                        if figure_pending.side == "full":
                            start = area_bottom + FULL_FIGURE_GAP
                            baseline = None
                            previous_top = start
                        figure_pending = None
                continue
            joined_row = bool(items)
            for ink in self.pieces(row.parts):
                word_space = (
                    self.rng.uniform(0.85, 1.25) * 1.45 * ink.space if items else 0.0
                )
                if joined_row:
                    word_space = max(word_space, 4.5)
                    joined_row = False
                candidate_width = ink.width(self.scale)
                while items and (width + word_space + candidate_width) * 1.02 + 1.1 > self.right - self.left:
                    flush(one=True)
                if not items:
                    word_space = 0.0
                items.append(ink)
                distances.append(width + word_space)
                width += word_space + candidate_width
        flush()

        if figure is not None and figure.side != "full" and figure.height_mm is None:
            self.growing.discard(figure.id)
            x0, area_top, x1, _ = self.figures[figure.id]
            area_bottom = max(self.bottom, area_top + figure.min_height_mm)
            if area_bottom > area_top:
                box = (x0, area_top, x1, area_bottom)
                self.check_figure(figure, box)
                self.figures[figure.id] = box
            else:
                del self.figures[figure.id]
        self.last_kind = block.kind

    def wrap_row(self, items, distances, index, angle, desired_x, start_y, state):
        left, right = self.left, self.right
        while left < right:
            self.rng.setstate(state)
            placement = self.place_row(items, distances, index, angle, desired_x, start_y, left, right)
            if placement is None:
                break
            limits = (left, right)
            for diagram in self.figures.values():
                if not any(enters_diagram(piece.box, diagram) for piece in placement[0]):
                    continue
                if diagram[0] == self.margin:
                    left = max(left, diagram[2] + DIAGRAM_CLEARANCE)
                else:
                    right = min(right, diagram[0] - DIAGRAM_CLEARANCE)
            if (left, right) == limits:
                return placement, limits != (self.left, self.right)
        return None, False

    def recover_row_width(self, items, distances, index, angle, desired_x, start_y, state, placement, count):
        # Shifting to one side can move this row further down when it meets
        # earlier ink. Try using the wider area below the figure if that
        # places the row no later than its position beside the figure.
        top = placement[1][1]
        ends = sorted({box[3] for box in self.figures.values() if start_y < box[3] <= top + 1e-7})
        if not ends:
            return placement, count
        best_state = self.rng.getstate()
        for length in range(len(items), count - 1, -1):
            for bottom in ends:
                candidate, _ = self.wrap_row(
                    items[:length], distances[:length], index, angle, desired_x, bottom, state
                )
                if candidate is not None and candidate[1][1] <= top + 1e-7:
                    placement, count = candidate, length
                    top = candidate[1][1]
                    best_state = self.rng.getstate()
            if count == length:
                break
        self.rng.setstate(best_state)
        return placement, count

    def below_figures(self, items, distances, block, index, angle, indent, start):
        """A row that fits beside no figure: the full width from the bottom of a finished area below start.

        The bottom of an automatic side figure is known only once its block is over, so such an
        area is of no help while it grows. A running legacy diagram narrows every row of its
        block: the try is made from its lower edge on, and the block keeps the full width once
        a row is there. -> what row() returns, or None.
        """
        bottoms = {box[3] for key, box in self.figures.items() if key not in self.growing and box[3] > start}
        active, placed = self.active, None
        if active:
            limit = active[3] + DIAGRAM_CLEARANCE
            bottoms = {bottom for bottom in bottoms if bottom >= limit} | {limit}
            self.below_diagram = True
        try:
            for bottom in sorted(bottoms):
                placed = self.row(items, distances, block, index, angle, indent, bottom, None, bottom)
                if placed is not None:
                    return placed
        finally:
            if active and placed is None:
                self.below_diagram = False
        return None

    def row(self, items, distances, block, index, angle, indent, start, baseline, previous_top):
        initial_state = self.rng.getstate()
        shift = self.rng.choice((-1, 1)) * self.rng.uniform(2, 7) if index and self.rng.random() < 0.68 else 0
        drift = math.sin(math.radians(angle)) * (previous_top - start)
        desired_x = self.left + indent + shift - drift
        start_y = start if baseline is None else max(previous_top + 1.3, baseline - 4)
        state = self.rng.getstate()
        # Try the regular row first. Restrict its width only on an intersection,
        # and reuse its random choices when trying a shorter prefix.
        for count in range(len(items), 0, -1):
            prefix, offsets = items[:count], distances[:count]
            placement, narrowed = self.wrap_row(prefix, offsets, index, angle, desired_x, start_y, state)
            if placement is None:
                if not self.figures and not self.active:
                    raise FitError(f"Rotated row is too wide: {items[0].text}")
                continue
            if narrowed or count < len(items):
                placement, count = self.recover_row_width(
                    items, distances, index, angle, desired_x, start_y, state, placement, count
                )
            return (*self.record_row(placement, block), count)
        self.rng.setstate(initial_state)
        return None

    def verify(self):
        # Plain ValueError, not FitError: a broken invariant is a fault of the layout, and
        # layout() must not mend it by trying a smaller scale.
        for piece in self.ink:
            x0, y0, x1, y1 = piece.box
            if min(x0, y0, PAGE_W - x1, PAGE_H - y1) < self.margin - 0.001:
                raise ValueError(f"Ink of {piece.ink.text!r} leaves the page margin.")
            for diagram in self.figures.values():
                if enters_diagram((x0, y0, x1, y1), diagram):
                    raise ValueError("ink enters reserved figure area")
            for diagram in self.legacy_diagrams:
                if enters_diagram((x0, y0, x1, y1), diagram, DIAGRAM_CLEARANCE):
                    raise ValueError("ink enters legacy diagram area")
        for dx0, dy0, dx1, dy1 in self.diagrams:
            if min(dx0, dy0, PAGE_W - dx1, PAGE_H - dy1) < self.margin - 0.001:
                raise ValueError("reserved figure area leaves the page margin.")
        # Compare rows in writing order, rather than symbols within an equation.
        for i, above in enumerate(self.rows):
            for below in self.rows[i + 1:]:
                if above["bounds_mm"][3] + .25 <= below["bounds_mm"][1]:
                    continue
                if not all(vertical_clearance(a, b) >= .24 for a in above["polygons"] for b in below["polygons"]):
                    raise ValueError(f"Rows overlap: {above['text']!r} and {below['text']!r}.")


def validate_margin(margin):
    if not 5 <= margin <= 15:
        raise ValueError("Page margin must be 5–15 mm.")


def layout(pages, cache, seed, margin, *, size_factor=None, density=None):
    validate_margin(margin)
    errors = []
    options = (
        (1.00, 1.0),
        (1.00, .83),
        (.97, .88),
        (.94, .85),
        (.92, .80),
        (.90, .82),
        (.90, .78),
        (.88, .78),
        (.86, .76),
        (.84, .74),
        (.82, .72),
        (.80, .70),
        (.78, .68),
        (MIN_SIZE_FACTOR, MIN_DENSITY),
    )
    if size_factor is not None or density is not None:
        if size_factor is None or density is None:
            raise ValueError("Set both size_factor and density for fixed page layout.")
        if not MIN_SIZE_FACTOR <= size_factor <= 1 or not MIN_DENSITY <= density <= 1:
            raise ValueError(f"Size factor must be {MIN_SIZE_FACTOR}–1 and density {MIN_DENSITY}–1.")
        options = ((size_factor, density),)
    for size, density in options:
        result = []
        try:
            for page_index, blocks in enumerate(pages, 1):
                page = PageLayout(cache, page_index, seed, margin, BASE_SCALE * size, density)
                for index, block in enumerate(blocks):
                    page.block(index, block)
                page.verify()
                result.append(page)
            return result, size
        except FitError as error:
            errors.append(f"Page {page_index}: {error}")
    raise FitError(f"Cannot fit the requested A4 pages. {errors[-1]}")
