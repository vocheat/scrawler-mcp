"""Legibility of handwritten formulas: stricter symbol acceptance, and room where strokes run into each other.

The pages should look written, not laid out, so this module touches as little as possible. Two things
are added on top of the model, and both also report what they could not fix:

* ``Guard`` stands in for the picker of symbol variants. A few letters that readers confuse (q, g, 9,
  F, G) need a clearer decision than the rest, and before a shape the classifier rejected has to be
  used, more variants are drawn.
* ``clearance`` moves a symbol to the right in three cases only: a slash that runs into a neighbour
  (``t/2`` read as ``4/2``), a fraction bar whose end touches the symbol after it, and a letter
  drawn from a screened sample (``q``, the letters of ``Log``) that lands on what stands before it.
  Such a letter is placed in its layout box, past the model's own pushing, so it keeps the room the
  model keeps between its glyphs, and what it crowds follows it. Everywhere else the spacing is
  MathJax's with the model's own jitter. A superscript close to a bracket or a limit against the
  hook of an integral is what a hand does; moving symbols about would only make the page look
  laid out rather than written.

Coordinates are those of the composed formula (``scrawler.formula``): MathJax units times
``LAYOUT_SCALE``, y down. Distances are given in shares of the x-height.
"""

from dataclasses import dataclass, field

import numpy as np
import torch

from scrawler import formula
from scrawler.glyph_model import MIN_STROKE_SHARE, PICK_MARGIN, _raster, _shape_features

STRICT = {"q": 0.50, "g": 0.50, "9": 0.50, "F": 0.70, "G": 0.70}  # the decision margin these letters need
CLEAR = 0.50  # below this margin a decision is reported as weak
EXTRA = 32  # more variants drawn before a rejected shape has to be used

SLASH_GAP = 0.10  # a neighbour against the strokes of a slash
BAR_GAP = 0.14  # a symbol against the end of a fraction bar
LETTER_GAP = 0.35  # the room the model keeps between its own glyphs; a letter drawn from a screened sample keeps it too
TOUCH_GAP = 0.10  # what follows such a letter once it has moved: a bracket, a dot or a script may come this close
BIN = 0.08  # height of the strips in which two symbols are compared
SAME_ROW = 0.25  # vertical overlap that makes two symbols neighbours, of the smaller height
CAP = 0.80  # the most the neighbour of a slash or a bar is moved, of the x-height
LETTER_CAP = 2.0  # the most a letter and what follows it are moved, as in the model's own pushing
WORD_GAP = 0.5  # strokes further apart than this, of the x-height, are a word and a mark of their own
FAR = 0.70  # a letter moved further than this, of the x-height, had ink over it: the formula is drawn again
BARS = ("BAR", "–")  # fraction bars: the pen stroke of the model is drawn as a dash
RADICALS = ("√",)
BRACKETS = ("(", ")", "[", "]", "{", "}", "|", "∫")  # a bar may end right next to these, as in writing


def score(picker, variants, cls, relative_height, force):
    """The decision of ``GlyphPicker.pick`` together with the margin of the chosen variant."""
    stats = picker.stats
    if cls not in picker.index:
        stats["unscored"] += 1
        return 0, None
    drawn = lambda q: q["strokes"] and sum(len(t) for t in q["strokes"]) >= 2
    ok = [k for k, q in enumerate(variants) if drawn(q) and picker._stroke_share(cls, len(q["strokes"])) >= MIN_STROKE_SHARE]
    if cls in ("0", "O", "o"):
        ok = [k for k in ok if len(variants[k]["strokes"]) == 1]
    if not ok and force:
        ok = [k for k, q in enumerate(variants) if drawn(q)]
    if not ok:
        stats["fallback_nstrokes"] += 1
        return None, None
    images = np.stack([_raster(variants[k]["strokes"]) for k in ok])
    extras = np.stack([_shape_features(variants[k]["strokes"], relative_height) for k in ok])
    device = picker.net.c[0].weight.device
    with torch.no_grad():
        logits = picker.net(torch.from_numpy(images)[:, None].to(device), torch.from_numpy(extras).to(device))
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
    """Stands in for ``writer.picker.pick`` while one formula is composed."""

    def __init__(self, picker, writer, rng):
        self.picker, self.writer, self.rng = picker, writer, rng
        self.serial = 0  # counts the calls; the glyph hook notes where each glyph ended
        self.events = []  # (class, margin, state) in the order of the symbols
        self.unscored = set()  # classes the classifier does not know; they are drawn unchecked

    def pick(self, variants, cls, relative_height, force=False):
        self.serial += 1
        need = max(PICK_MARGIN, STRICT.get(cls, 0.0))
        index, margin = score(self.picker, variants, cls, relative_height, force)
        if margin is None and index is not None:
            self.unscored.add(cls)
        if not force and margin is not None and margin < need:
            index = None  # ask for the model's retries before settling for a doubtful letter
        if force and (index is None or (margin is not None and margin < PICK_MARGIN)):
            # Nothing recognised so far: draw more before the best of the rejected shapes is used.
            # The caller reads the chosen variant from the list it passed, so it is extended in place.
            # An unscored class (margin is None, index set) is drawn as it is: more variants would not be judged.
            variants += self.writer._variants([cls] * EXTRA, self.rng, 2)
            index, margin = score(self.picker, variants, cls, relative_height, force)
        if index is None:
            return None
        if margin is None:
            return index  # unscored: nothing to report per formula
        state = "forced" if margin < PICK_MARGIN else "weak" if margin < CLEAR else "ok"
        self.events.append((cls, margin, state))
        return index


@dataclass
class Cell:
    """The strokes of one symbol of a composed formula."""

    strokes: list
    cls: str = ""  # "" for dots, accents, arrows and words
    pos: float = 0.0  # place in the layout order
    script: bool = False  # a superscript or subscript
    seq: int = 0  # order of composition; pen marks count from -1
    own: bool = False  # a letter drawn from a screened sample in _own_marks, past the model's own pushing
    moved: float = 0.0  # how far the clearance pass moved the symbol
    pushed: bool = False  # whether it moved because of such a letter, so that what it crowds follows it
    left: dict = field(init=False, repr=False)  # strip of height -> where the symbol begins in that strip
    right: dict = field(init=False, repr=False)  # strip of height -> where it ends in that strip

    def measure(self, bin_):
        """Where the symbol begins and ends in every strip of height ``bin_`` it passes through.

        Strokes count as lines between their points, so a slash drawn with ten points covers
        every strip it crosses.
        """
        self.left, self.right = {}, {}
        for stroke in self.strokes:
            for a, b in zip(stroke, stroke[1:]):
                low, high = sorted((a[1], b[1]))
                if high == low:
                    self._mark(int(low // bin_), a[0], b[0])
                    continue
                for k in range(int(low // bin_), int(high // bin_) + 1):
                    ta = min(max((k * bin_ - a[1]) / (b[1] - a[1]), 0.0), 1.0)
                    tb = min(max(((k + 1) * bin_ - a[1]) / (b[1] - a[1]), 0.0), 1.0)
                    self._mark(k, a[0] + (b[0] - a[0]) * ta, a[0] + (b[0] - a[0]) * tb)
            if len(stroke) == 1:
                self._mark(int(stroke[0][1] // bin_), stroke[0][0], stroke[0][0])
        return self

    def _mark(self, key, x, y):
        self.left[key] = min(self.left.get(key, x), x, y)
        self.right[key] = max(self.right.get(key, x), x, y)

    @property
    def x0(self):
        return min(self.left.values())

    @property
    def x1(self):
        return max(self.right.values())

    def move(self, dx):
        if dx:
            for s in self.strokes:
                for p in s:
                    p[0] += dx
            self.left = {k: v + dx for k, v in self.left.items()}
            self.right = {k: v + dx for k, v in self.right.items()}


def between(before, after):
    """How much room there is from ``before`` to ``after`` on the strips of height they share.

    Negative when the strokes of the two overlap sideways. None when one is above the other.
    """
    shared = before.right.keys() & after.left.keys()
    if not shared:
        return None
    return min(after.left[k] - before.right[k] for k in shared)


def beside(before, after):
    """Whether two symbols share enough strips of height to stand on one row."""
    shared = len(before.left.keys() & after.left.keys())
    return shared >= SAME_ROW * min(len(before.left), len(after.left))


def stands_before(before, after):
    r"""Whether ``before`` lies before ``after``: it begins before ``after`` ends, where both lay before anything was moved.

    What follows a letter can come before it in the list of symbols, as the full stop of ``\sin q.``;
    and a letter that has moved already lies past the bracket that has to follow it.
    """
    return before.x0 - before.moved < after.x1 - after.moved


def required(before, after, xh):
    """How far ``after`` has to move right so that it keeps its distance from ``before`` (>= 0)."""
    if before.cls in RADICALS or after.cls in RADICALS:
        return 0.0  # the radical is fitted to its radicand on its own
    if before.cls in BARS or after.cls in BARS:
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
    if before.cls == "/" or after.cls == "/":
        room = between(before, after)
        return max(0.0, SLASH_GAP * xh - room) if room is not None else 0.0
    if after.own:
        # The model keeps its own glyphs off each other: side by side on one row, there is
        # LETTER_GAP between them. A letter drawn from a screened sample is placed in its layout
        # box and would land on what stands before it, as ``2q`` where the q covers the foot of the 2.
        if (before.cls in BRACKETS and not before.pushed) or not beside(before, after) or not stands_before(before, after):
            return 0.0  # a bracket may hug its content; one above the other; it lies to the right
        return max(0.0, before.x1 + LETTER_GAP * xh - after.x0)
    if before.pushed and after.cls not in BARS:
        # What a moved letter crowds follows it, as the model's own glyphs follow each other.
        # A bracket, a dot or a script only has to come clear of it.
        if not beside(before, after) or not stands_before(before, after):
            return 0.0
        loose = after.cls and after.cls not in BRACKETS and not after.script
        return max(0.0, before.x1 + (LETTER_GAP if loose else TOUCH_GAP) * xh - after.x0)
    return 0.0


def clearance(cells, xh):
    """Give a slash, a fraction bar and a letter drawn from a screened sample their room. -> what could not be resolved."""
    bin_ = BIN * xh
    placed, issues = [], []
    for cell in cells:
        if not any(len(s) for s in cell.strokes):
            continue
        cell.measure(bin_)
        need, cause, mover = 0.0, "", None
        for prev in placed:
            shift = required(prev, cell, xh)
            if shift > need:
                need, cause, mover = shift, f"{prev.cls or 'mark'}->{cell.cls or 'mark'}", prev
        letter = cell.own or (mover is not None and mover.pushed)
        cap = LETTER_CAP if letter else CAP
        if need > cap * xh:
            issues.append(f"touch {cause}")
            need = cap * xh
        cell.move(need)
        cell.moved, cell.pushed = need, letter and need > 0
        placed.append(cell)
    return issues


def is_pushable(glyph):
    """Whether the model's composer places this glyph through ``_push_right``.

    Dots, accents and arrows bypass it, and so do words: the composer writes them first, outside its order.
    """
    c = symbol_class(glyph)
    return c not in ("TEXT",) and c not in formula.LINE_MARKS and c not in formula.DOTS and c not in formula.DOT_ACCENTS


def partition(strokes, hook):
    """Split the composer's flat stroke list into the hooked symbols and what lies between them.

    ``hook`` is [(serial, strokes)] in composition order, as recorded by ``_push_right``.
    """
    groups, start = [], 0
    for serial, block in hook:
        n = len(block)
        at = start
        while at + n <= len(strokes) and strokes[at:at + n] != block:
            at += 1
        if at + n > len(strokes):
            raise LookupError("the strokes of a symbol were not found in the formula")
        if at > start:
            groups.append([None, strokes[start:at]])
        groups.append([serial, strokes[at:at + n]])
        start = at + n
    if start < len(strokes):
        groups.append([None, strokes[start:]])
    return groups


def symbol_class(glyph):
    c = formula.class_of(glyph["c"]) if glyph["c"] not in ("BAR", "TEXT") else glyph["c"]
    return formula.DONORS.get(c, c)


def middle(strokes):
    """The middle of the width of some strokes."""
    xs = [p[0] for s in strokes if len(s) for p in s]
    return (min(xs) + max(xs)) / 2 if xs else 0.0


def clusters(strokes, gap):
    """Split the strokes that lie between two symbols into what lies together: a word, a full stop."""
    out, group, end = [], [], None
    for stroke in sorted((s for s in strokes if len(s)), key=lambda s: min(p[0] for p in s)):
        reach = max(p[0] for p in stroke)
        if group and min(p[0] for p in stroke) - end > gap:
            out.append(group)
            group, end = [], None
        group.append(stroke)
        end = reach if end is None else max(end, reach)
    if group:
        out.append(group)
    return out


def cells_of(groups, glyphs, pen, is_script, own=()):
    r"""Cells in layout order: the composer's groups, the glyphs they stand for and the pen marks made earlier.

    ``pen`` is [(position, class, strokes)] with the position counted in glyphs of ``glyphs``;
    ``own`` numbers the pen marks that are letters drawn from a screened sample.
    The composer writes words and dots outside the order of its glyphs, so what follows a letter
    can come before it in the list, as the full stop of ``\sin q.``: each word and each dot is a
    cell of its own, and a word takes the place it lies in.
    """
    pushable = [is_pushable(g) for g in glyphs]
    hooked = [g for g in groups if g[0] is not None]
    if len(hooked) != sum(pushable):
        raise LookupError("the order of the symbols could not be matched to the layout")
    order = [i for i, yes in enumerate(pushable) if yes]
    cells, written, k, last = [], [], 0, -1
    for seq, (serial, strokes) in enumerate(groups):
        if serial is None:
            written.append((seq, k == 0, strokes, last))  # what comes first is every word of the formula
            continue
        index = order[k]
        cells.append(Cell(strokes=strokes, cls=symbol_class(glyphs[index]), pos=index, seq=seq,
                          script=is_script(glyphs[index])))
        last, k = index, k + 1
    symbols = [middle(cell.strokes) for cell in cells]  # what the composer drew through its own order
    for seq, first, strokes, last in written:
        for group in clusters(strokes, WORD_GAP * formula.X_HEIGHT):
            if first:
                # A word lies where its ink lies, not before everything that was composed after it.
                slot = sum(1 for at in symbols if at < middle(group)) - 0.5
            else:
                slot = last + 0.5  # a dot after the symbols composed before it
            cells.append(Cell(strokes=group, cls="", pos=slot, seq=seq))
    for n, (pos, cls, strokes) in enumerate(pen):
        cells.append(Cell(strokes=strokes, cls=cls, pos=pos - 0.25, seq=-n - 1, own=n in own))
    cells.sort(key=lambda cell: cell.pos)
    return cells


def oval(cx, cy, rx, ry, start=0.35, turns=1.06, count=26):
    """A closed pen stroke: a hand-drawn looking oval."""
    angles = np.linspace(start, start + turns * 2 * np.pi, count)
    return [(cx + rx * np.sin(a), cy - ry * np.cos(a)) for a in angles]
