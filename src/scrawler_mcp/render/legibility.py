"""Check glyph recognition and spacing in composed formulas.

Guard retries easily confused letters before accepting a weak
sample. The clearance pass adjusts collisions around slashes,
fraction bars and screened letters. Coordinates follow MathJax with
the y axis pointing down. Gaps use the x-height as a unit.

Copyright 2026 Scrawler MCP contributors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch
from scrawler import formula
from scrawler.glyph_model import (
    MIN_STROKE_SHARE,
    PICK_MARGIN,
)

from scrawler_mcp.render.upstream import raster, shape_features, stroke_share

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from scrawler.glyph_model import (
        GlyphPicker,
    )

type Strokes = list[list[list[float]]]
type Glyph = dict[str, Any]
type Marks = list[tuple[int, str, Strokes]]
type Hook = list[tuple[int, Strokes]]
type Groups = list[tuple[int | None, Strokes]]


class _Writer(Protocol):
    def variants(
        self,
        classes: list[str],
        rng: np.random.Generator | None,
        groups: int,
        /,
    ) -> list[Glyph]: ...


STRICT = {
    "q": 0.50,
    "g": 0.50,
    "9": 0.50,
    "F": 0.70,
    "G": 0.70,
}  # the decision margin these letters need
CLEAR = 0.50  # below this margin a decision is reported as weak
EXTRA = 32  # more variants drawn before a rejected shape has to be used

SLASH_GAP = 0.10  # a neighbour against the strokes of a slash
BAR_GAP = 0.14  # a symbol against the end of a fraction bar
LETTER_GAP = 0.35
TOUCH_GAP = 0.10
BIN = 0.08  # height of the strips in which two symbols are compared
SAME_ROW = 0.25
CAP = 0.80
LETTER_CAP = 2.0
WORD_GAP = 0.5
DASH = "\N{EN DASH}"
FAR = 0.70
BARS = (
    "BAR",
    DASH,
)  # fraction bars: the pen stroke of the model is drawn as a dash
RADICALS = ("√",)
BRACKETS = (
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    "|",
    "∫",
)  # a bar may end right next to these, as in writing


def score(
    picker: GlyphPicker | None,
    variants: list[Glyph],
    cls: str,
    relative_height: float,
    *,
    force: bool,
) -> tuple[int | None, float | None]:
    """Rank candidates using the glyph classifier.

    Returns:
        The selected index and its confidence margin.

    Raises:
        ValueError: No classifier is available.

    """
    if picker is None:
        msg = "A glyph classifier is required to score variants"
        raise ValueError(msg)
    stats = picker.stats
    if cls not in picker.index:
        stats["unscored"] += 1
        return 0, None

    def drawn(q: Glyph) -> bool:
        minimum_points = 2
        return sum(len(t) for t in q["strokes"]) >= minimum_points

    ok = [
        k
        for k, q in enumerate(variants)
        if drawn(q)
        and stroke_share(picker, cls, len(q["strokes"])) >= MIN_STROKE_SHARE
    ]
    if cls in {"0", "O", "o"}:
        ok = [k for k in ok if len(variants[k]["strokes"]) == 1]
    if not ok and force:
        ok = [k for k, q in enumerate(variants) if drawn(q)]
    if not ok:
        stats["fallback_nstrokes"] += 1
        return None, None
    images = np.stack([raster(variants[k]["strokes"]) for k in ok])
    extras = np.stack([
        shape_features(variants[k]["strokes"], relative_height) for k in ok
    ])
    device = next(picker.net.parameters()).device
    with torch.no_grad():
        logits = picker.net(
            torch.from_numpy(images)[:, None].to(device),
            torch.from_numpy(extras).to(device),
        )
        probs = torch.softmax(logits, -1).cpu().numpy()
    own = probs[:, picker.index[cls]]
    others = probs.copy()
    others[:, picker.index[cls]] = -1
    margin = own - others.max(1)
    best = int(np.argmax(margin))
    if margin[best] >= PICK_MARGIN:
        stats["selected"] += 1
        return ok[best], float(margin[best])
    if not force:
        stats["fallback"] += 1
        return None, None
    stats["forced"] += 1
    return ok[best], float(margin[best])


class Guard:
    """Select glyphs while composing a formula."""

    def __init__(
        self,
        picker: GlyphPicker | None,
        writer: _Writer,
        rng: np.random.Generator | None,
    ) -> None:
        """Track the sampled variants and their recognition margins."""
        self.picker, self.writer, self.rng = picker, writer, rng
        self.serial = (
            0  # counts the calls; the glyph hook notes where each glyph ended
        )
        self.events: list[tuple[str, float, str]] = []
        self.unscored = (
            set()
        )  # classes the classifier does not know; they are drawn unchecked

    def pick(
        self,
        variants: list[Glyph],
        cls: str,
        relative_height: float,
        *,
        force: bool = False,
    ) -> int | None:
        """Retry doubtful glyphs and record unresolved cases.

        Returns:
            A chosen index or None to request more samples.

        """
        self.serial += 1
        need = max(PICK_MARGIN, STRICT.get(cls, 0.0))
        index, margin = score(
            self.picker, variants, cls, relative_height, force=force
        )
        if margin is None and index is not None:
            self.unscored.add(cls)
        if not force and margin is not None and margin < need:
            index = None
        if force and (
            index is None or (margin is not None and margin < PICK_MARGIN)
        ):
            # Nothing recognised so far: draw more before the best of
            # the rejected shapes is used. The caller reads the chosen
            # variant from the list it passed, so it is extended in
            # place.
            variants += self.writer.variants([cls] * EXTRA, self.rng, 2)
            index, margin = score(
                self.picker, variants, cls, relative_height, force=force
            )
        if index is None:
            return None
        if margin is None:
            return index  # unscored: nothing to report per formula
        state = (
            "forced"
            if margin < PICK_MARGIN
            else "weak"
            if margin < CLEAR
            else "ok"
        )
        self.events.append((cls, margin, state))
        return index


@dataclass
class Cell:
    """The strokes of one symbol of a composed formula."""

    strokes: Strokes
    cls: str = ""  # "" for dots, accents, arrows and words
    pos: float = 0.0  # place in the layout order
    script: bool = False  # a superscript or subscript
    seq: int = 0  # order of composition; pen marks count from -1
    own: bool = False
    moved: float = 0.0  # how far the clearance pass moved the symbol
    pushed: bool = False
    left: dict[int, float] = field(
        init=False, repr=False
    )  # strip of height -> where the symbol begins in that strip
    right: dict[int, float] = field(
        init=False, repr=False
    )  # strip of height -> where it ends in that strip

    def measure(self, bin_: float) -> Cell:
        """Measure the horizontal extent of each vertical strip.

        Returns:
            This cell with its left and right edges populated.

        """
        self.left, self.right = {}, {}
        for stroke in self.strokes:
            for a, b in pairwise(stroke):
                low, high = sorted((a[1], b[1]))
                if high == low:
                    self._mark(int(low // bin_), a[0], b[0])
                    continue
                for k in range(int(low // bin_), int(high // bin_) + 1):
                    ta = min(max((k * bin_ - a[1]) / (b[1] - a[1]), 0.0), 1.0)
                    tb = min(
                        max(((k + 1) * bin_ - a[1]) / (b[1] - a[1]), 0.0), 1.0
                    )
                    self._mark(
                        k, a[0] + (b[0] - a[0]) * ta, a[0] + (b[0] - a[0]) * tb
                    )
            if len(stroke) == 1:
                self._mark(
                    int(stroke[0][1] // bin_), stroke[0][0], stroke[0][0]
                )
        return self

    def _mark(self, key: int, x: float, y: float) -> None:
        self.left[key] = min(self.left.get(key, x), x, y)
        self.right[key] = max(self.right.get(key, x), x, y)

    @property
    def x0(self) -> float:
        """The leftmost measured point."""
        return min(self.left.values())

    @property
    def x1(self) -> float:
        """The rightmost measured point."""
        return max(self.right.values())

    def move(self, dx: float) -> None:
        """Shift the strokes and their measured edges together."""
        if dx:
            for s in self.strokes:
                for p in s:
                    p[0] += dx
            self.left = {k: v + dx for k, v in self.left.items()}
            self.right = {k: v + dx for k, v in self.right.items()}


def between(before: Cell, after: Cell) -> float | None:
    """Measure separation where both cells have strokes.

    Returns:
        Minimum horizontal gap or None for disjoint strips.

    """
    shared = before.right.keys() & after.left.keys()
    if not shared:
        return None
    return min(after.left[k] - before.right[k] for k in shared)


def beside(before: Cell, after: Cell) -> bool:
    """Check whether two symbols occupy the same row.

    Returns:
        Whether they overlap enough vertical strips.

    """
    shared = len(before.left.keys() & after.left.keys())
    return shared >= SAME_ROW * min(len(before.left), len(after.left))


def stands_before(before: Cell, after: Cell) -> bool:
    """Compare positions before the clearance adjustments.

    Returns:
        Whether the first cell starts before the second ends.

    """
    return before.x0 - before.moved < after.x1 - after.moved


def required(before: Cell, after: Cell, xh: float) -> float:
    """Compute the shift needed to separate neighboring cells.

    Returns:
        A nonnegative distance to move the second cell.

    """
    if before.cls in RADICALS or after.cls in RADICALS:
        return 0.0  # the radical is fitted to its radicand on its own
    if before.cls in BARS or after.cls in BARS:
        return _bar_gap(before, after, xh)
    if before.cls == "/" or after.cls == "/":
        room = between(before, after)
        return max(0.0, SLASH_GAP * xh - room) if room is not None else 0.0
    return _letter_gap(before, after, xh)


def _bar_gap(before: Cell, after: Cell, xh: float) -> float:
    bar, other = (before, after) if before.cls in BARS else (after, before)
    if other.cls in BRACKETS:
        return 0.0
    if bar is before:
        if other.x0 < bar.x1 - 0.8 * xh:
            return 0.0  # it begins under the bar, not after its end
        room = between(bar, other)
    else:
        if other.x1 > bar.x0 + 0.8 * xh:
            return 0.0
        room = between(other, bar)
    return max(0.0, BAR_GAP * xh - room) if room is not None else 0.0


def _letter_gap(before: Cell, after: Cell, xh: float) -> float:
    if after.own:
        # The model keeps its own glyphs off each other: side by side on
        # one row, there is LETTER_GAP between them. A letter drawn from
        # a screened sample is placed in its layout box and would land
        # on what stands before it, as ``2q`` where the q covers the
        # foot of the 2.
        if (
            (before.cls in BRACKETS and not before.pushed)
            or not beside(before, after)
            or not stands_before(before, after)
        ):
            return 0.0
        return max(0.0, before.x1 + LETTER_GAP * xh - after.x0)
    if before.pushed and after.cls not in BARS:
        # What a moved letter crowds follows it, as the model's own
        # glyphs follow each other. A bracket, a dot or a script only
        # has to come clear of it.
        if not beside(before, after) or not stands_before(before, after):
            return 0.0
        loose = after.cls and after.cls not in BRACKETS and not after.script
        return max(
            0.0,
            before.x1 + (LETTER_GAP if loose else TOUCH_GAP) * xh - after.x0,
        )
    return 0.0


def clearance(cells: list[Cell], xh: float) -> list[str]:
    """Move crowded marks and letters within their travel limits.

    Returns:
        Descriptions of unresolved collisions.

    """
    bin_ = BIN * xh
    placed: list[Cell] = []
    issues: list[str] = []
    for cell in cells:
        if not any(len(s) for s in cell.strokes):
            continue
        cell.measure(bin_)
        need, cause, mover = 0.0, "", None
        for prev in placed:
            shift = required(prev, cell, xh)
            if shift > need:
                need, cause, mover = (
                    shift,
                    f"{prev.cls or 'mark'}->{cell.cls or 'mark'}",
                    prev,
                )
        letter = cell.own or (mover is not None and mover.pushed)
        cap = LETTER_CAP if letter else CAP
        if need > cap * xh:
            issues.append(f"touch {cause}")
            need = cap * xh
        cell.move(need)
        cell.moved, cell.pushed = need, letter and need > 0
        placed.append(cell)
    return issues


def is_pushable(glyph: Glyph) -> bool:
    """Check whether the model positions a glyph individually.

    Returns:
        Whether the glyph participates in the placement hook.

    """
    c = symbol_class(glyph)
    return (
        c != "TEXT"
        and c not in formula.LINE_MARKS
        and c not in formula.DOTS
        and c not in formula.DOT_ACCENTS
    )


def partition(strokes: Strokes, hook: Hook) -> Groups:
    """Recover the composed symbols in a flat stroke sequence.

    Returns:
        Symbol groups and the unassigned strokes between them.

    Raises:
        LookupError: A recorded symbol has no matching strokes.

    """
    groups: Groups = []
    start = 0
    for serial, block in hook:
        n = len(block)
        at = start
        while at + n <= len(strokes) and strokes[at : at + n] != block:
            at += 1
        if at + n > len(strokes):
            msg = "the strokes of a symbol were not found in the formula"
            raise LookupError(msg)
        if at > start:
            groups.append((None, strokes[start:at]))
        groups.append((serial, strokes[at : at + n]))
        start = at + n
    if start < len(strokes):
        groups.append((None, strokes[start:]))
    return groups


def symbol_class(glyph: Glyph) -> str:
    """Resolve the model label for a MathJax glyph.

    Returns:
        The donor label when the model shares handwriting samples.

    """
    c = (
        formula.class_of(glyph["c"])
        if glyph["c"] not in {"BAR", "TEXT"}
        else glyph["c"]
    )
    return formula.DONORS.get(c, c)


def middle(strokes: Strokes) -> float:
    """Measure the horizontal midpoint of a group of strokes.

    Returns:
        The midpoint or zero for an empty group.

    """
    xs = [p[0] for s in strokes if len(s) for p in s]
    return (min(xs) + max(xs)) / 2 if xs else 0.0


def clusters(strokes: Strokes, gap: float) -> list[Strokes]:
    """Group strokes belonging to a word or punctuation mark.

    Returns:
        Groups in horizontal order.

    """
    out: list[Strokes] = []
    group: Strokes = []
    end = None
    for stroke in sorted(
        (s for s in strokes if len(s)), key=lambda s: min(p[0] for p in s)
    ):
        reach = max(p[0] for p in stroke)
        if group and end is not None and min(p[0] for p in stroke) - end > gap:
            out.append(group)
            group = []
            end = None
        group.append(stroke)
        end = reach if end is None else max(end, reach)
    if group:
        out.append(group)
    return out


def cells_of(
    groups: Groups,
    glyphs: list[Glyph],
    pen: Marks,
    is_script: Callable[[Glyph], bool],
    own: Collection[int] = (),
) -> list[Cell]:
    """Reconcile composition order with glyph positions.

    Returns:
        Measured symbols, words and marks in layout order.

    Raises:
        LookupError: The glyph and stroke counts disagree.

    """
    pushable = [is_pushable(g) for g in glyphs]
    hooked = [g for g in groups if g[0] is not None]
    if len(hooked) != sum(pushable):
        msg = "the order of the symbols could not be matched to the layout"
        raise LookupError(msg)
    order = [i for i, yes in enumerate(pushable) if yes]
    cells: list[Cell] = []
    written: list[tuple[int, bool, Strokes, int]] = []
    k, last = 0, -1
    for seq, (serial, strokes) in enumerate(groups):
        if serial is None:
            written.append((
                seq,
                k == 0,
                strokes,
                last,
            ))  # what comes first is every word of the formula
            continue
        index = order[k]
        cells.append(
            Cell(
                strokes=strokes,
                cls=symbol_class(glyphs[index]),
                pos=index,
                seq=seq,
                script=is_script(glyphs[index]),
            )
        )
        last, k = index, k + 1
    symbols = [
        middle(cell.strokes) for cell in cells
    ]  # what the composer drew through its own order
    for seq, first, strokes, last in written:
        for group in clusters(strokes, WORD_GAP * formula.X_HEIGHT):
            if first:
                # A word lies where its ink lies, not before everything
                # that was composed after it.
                slot = sum(1 for at in symbols if at < middle(group)) - 0.5
            else:
                slot = last + 0.5  # a dot after the symbols composed before it
            cells.append(Cell(strokes=group, cls="", pos=slot, seq=seq))
    for n, (pos, cls, strokes) in enumerate(pen):
        cells.append(
            Cell(
                strokes=strokes,
                cls=cls,
                pos=pos - 0.25,
                seq=-n - 1,
                own=n in own,
            )
        )
    cells.sort(key=lambda cell: cell.pos)
    return cells


def oval(
    cx: float, cy: float, rx: float, ry: float
) -> list[tuple[float, float]]:
    """Trace a hand-drawn oval.

    Returns:
        Points along a slightly overlapping loop.

    """
    start, turns, count = 0.35, 1.06, 26
    angles = np.linspace(start, start + turns * 2 * np.pi, count)
    return [(cx + rx * np.sin(a), cy - ry * np.cos(a)) for a in angles]
