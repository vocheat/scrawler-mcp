import argparse
from collections import Counter
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from source import parse_sources, requests, resolve_sources

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model"))

from scrawler import formula
from scrawler.render import _bezier, _smooth
from scrawler.site_model import SiteModel, to_strokes
from scrawler.style_encoder import load_style_net, style_vector
from scrawler.text_model import TextModel
from write_pages import x_height

from legibility import CLEAR, FAR, Guard, cells_of, clearance, oval, partition

# Explicit pen trajectories for signs that are easy to confuse in a small index.
SIGNS = {
    "1": [[(0.08, 0.27), (0.64, 0.06), (0.63, 0.25), (0.44, 0.98)]],
    "−": [[(0.02, 0.60), (0.31, 0.57), (0.68, 0.48), (0.99, 0.44)]],
    "+": [[(0.04, 0.49), (0.48, 0.47), (0.95, 0.51)], [(0.53, 0.03), (0.50, 0.53), (0.49, 0.96)]],
    "±": [[(0.04, 0.34), (0.54, 0.33), (0.95, 0.35)], [(0.52, 0.03), (0.50, 0.33), (0.49, 0.65)],
          [(0.05, 0.97), (0.50, 0.95), (0.95, 0.96)]],
    "∓": [[(0.05, 0.05), (0.50, 0.03), (0.95, 0.04)], [(0.04, 0.65), (0.54, 0.64), (0.95, 0.67)],
          [(0.52, 0.35), (0.50, 0.65), (0.49, 0.97)]],
    "=": [[(0.04, 0.22), (0.46, 0.16), (0.96, 0.18)], [(0.06, 0.80), (0.51, 0.77), (0.92, 0.79)]],
    "!": [[(0.54, 0.02), (0.47, 0.39), (0.43, 0.70)], [(0.43, 0.95), (0.43, 0.99)]],
}

NEURAL_SIGNS = ("∫", "√", "[", "]", "–")
LOGARITHM_LETTERS = ("L", "l", "o", "g")
LOG_SHAPES = 6  # shapes kept for every letter of Log and log
LOG_BATCH = 48  # samples per round for a letter that still has fewer shapes
LOG_ROUNDS = 10  # rounds at most: a closed o is rare in some hands
SCREENED = {"q": 12}  # letters drawn only from samples whose shape reads as the letter; shapes kept
SCRIPT_DIGIT = 1.0  # a digit in a superscript or subscript keeps MathJax's script scale
TEXT_RETRIES = 6  # more batches of four attempts while a text line is not read as its text
FORMULA_ATTEMPTS = 4  # a formula is drawn again with other random numbers while a symbol stays doubtful
DOUBT = {"forced": 4, "touch": 4, "unmapped": 6, "fallback": 2, "no clean sample": 1, "weak": 1,
         "letter moved": 1}  # a letter from a screened sample had ink over it and was moved far: worth another draw
HARMLESS = {"ε", "′"}  # the classifier is never sure of these, and they read fine: shown, not redrawn

# Pen trajectories for a letter of Log or log when the model gave no readable sample of it.
FALLBACK_LETTERS = {
    "L": [[(0.34, 0.03), (0.27, 0.36), (0.22, 0.70), (0.20, 0.95), (0.44, 0.93), (0.68, 0.88), (0.90, 0.81)]],
    "o": [oval(0.5, 0.5, 0.42, 0.47)],
    "g": [[(0.78, 0.17), (0.62, 0.05), (0.42, 0.07), (0.29, 0.21), (0.26, 0.38), (0.35, 0.52), (0.54, 0.55), (0.72, 0.46),
           (0.79, 0.30), (0.78, 0.72), (0.75, 0.98), (0.65, 1.12), (0.49, 1.15), (0.37, 1.09)]],
    "l": [[(0.54, 0.02), (0.45, 0.22), (0.37, 0.52), (0.31, 0.80), (0.34, 0.94), (0.45, 1.00), (0.59, 0.98)]],
}

# What the recogniser reads instead of a letter. Apart from markup these are the same to the eye.
LOOK_ALIKE = str.maketrans({
    "u": "и", "0": "о", "o": "о", "a": "а", "e": "е", "c": "с", "p": "р", "x": "х", "y": "у", "k": "к",
    "b": "в", "t": "т", "h": "н", "m": "м", "3": "з", "6": "б",
})


def varied_strokes(char, glyph_index, box, seed):
    rng = np.random.default_rng(seed + int(abs(sum(box)) * 100) + glyph_index)
    strokes = [np.asarray(stroke, dtype=float) for stroke in SIGNS[char]]
    amplitude = 0.45
    lean = amplitude * rng.uniform(-0.14, 0.14)
    bow = amplitude * rng.choice((-1, 1)) * rng.uniform(0.04, 0.13)
    tilt = amplitude * rng.uniform(-0.05, 0.05)
    width_scale = 1 + amplitude * rng.uniform(-0.05, 0.05)
    height_scale = 1 + amplitude * rng.uniform(-0.04, 0.04)
    top, bottom = amplitude * rng.uniform(-0.05, 0.05, size=2)
    for points in strokes:
        x = points[:, 0].copy()
        y = points[:, 1].copy()
        # Smooth, symbol-specific variation: curvature for upright signs and a
        # slight slope, bow and size change for horizontal signs such as '='.
        nx = x + lean * (y - 0.5) + bow * np.sin(np.pi * y)
        ny = y + tilt * (x - 0.5) + 0.3 * bow * np.sin(np.pi * x)
        ny += top * (1 - y) ** 3 + bottom * y ** 3
        points[:, 0] = 0.5 + (nx - 0.5) * width_scale
        points[:, 1] = 0.5 + (ny - 0.5) * height_scale
    return strokes


def radical_parts(path):
    """Split the model's pen stroke at the start of the overbar."""
    x, y = path.T
    valley = int(np.argmax(y))
    height = np.ptp(y)
    if not 1 <= valley < len(path) - 5 or y[valley] - y[0] < 0.13 * height:
        return None
    rail_level = np.median(y[-max(3, len(y) // 5):])
    joints = np.flatnonzero(y[valley + 1:-3] <= rail_level + 0.08 * height)
    if not len(joints):
        return None
    joint = valley + 1 + joints[0]
    hook, rail = path[:joint + 1], path[joint:]
    if not x[0] < x[valley] < x[joint] < x[-1]:
        return None
    hook_width = np.ptp(hook[:, 0])
    if x[joint] - x[valley] < 0.30 * hook_width or x[:joint].max() - x[joint] > 0.02 * hook_width:
        return None
    if np.ptp(rail[:, 1]) > 0.24 * height or x[-1] - x[joint] < 0.17 * np.ptp(x):
        return None
    if np.ptp(rail[:, 1]) <= 0 or np.any(np.diff(rail[:, 0]) < -0.035 * np.ptp(rail[:, 0])):
        return None
    # Some samples start with a small horizontal lead-in before the descent.
    descent = np.flatnonzero(y[:valley + 1] >= y[0] + 0.025 * height)
    return hook[max(0, descent[0] - 1):], rail


def neural_shape(char, strokes):
    """Keep Scrawler pen paths with the geometry required for this sign."""
    paths = [np.asarray(stroke, dtype=float)[:, :2] for stroke in strokes if len(stroke) >= 5]
    paths = [path for path in paths if np.isfinite(path).all()]
    if not paths:
        return None
    # The radical itself starts at the left. Additional strokes can be a
    # spurious radicand from the training samples and belong outside the mark.
    path = (min(paths, key=lambda p: p[:, 0].min()) if char == "√"
            else max(paths, key=lambda p: np.linalg.norm(np.ptp(p, axis=0))))
    if char in ("√", "–") and path[0, 0] > path[-1, 0]:
        path = path[::-1]
    if char in ("∫", "[", "]") and path[0, 1] > path[-1, 1]:
        path = path[::-1]
    w, h = np.ptp(path, axis=0)
    if w <= 0 or h <= 0:
        return None
    if char == "√":
        return radical_parts(path)
    if char == "–":
        if w / h < 6 or path[-1, 0] - path[0, 0] < 0.94 * w:
            return None
        if np.any(np.diff(path[:, 0]) < -0.025 * w):
            return None
    else:
        x, y = ((path - path.min(0)) / (w, h)).T
        if y[-1] - y[0] < 0.70 or not 0.06 < w / h < 0.95:
            return None
        spine = x[(y > 0.24) & (y < 0.76)]
        if not len(spine):
            return None
        middle = np.median(spine)
        if char in ("[", "]"):
            direction = 1 if char == "[" else -1
            top_arm = np.max(direction * (x[0] - x[y < y[0] + 0.16]))
            bottom_arm = np.max(direction * (x[-1] - x[y > y[-1] - 0.16]))
            if min(top_arm, bottom_arm) < 0.57:
                return None
            if min(direction * (x[0] - middle), direction * (x[-1] - middle)) < 0.35:
                return None
        elif not (x[0] > middle > x[-1] and np.argmin(y) > 0 and np.argmax(y) < len(y) - 1):
            return None
    return path


def logarithm_shape(char, strokes):
    """Keep single-letter samples with distinct stems, bowls and descenders."""
    if len(strokes) != 1 or len(strokes[0]) < 5:
        return None
    path = np.asarray(strokes[0], dtype=float)[:, :2]
    w, h = np.ptp(path, axis=0)
    if not np.isfinite(path).all() or min(w, h) <= 0:
        return None
    x, y = ((path - path.min(axis=0)) / (w, h)).T
    aspect = w / h
    if char == "o":
        # A single pen stroke can still contain two bowls. Require one turn
        # around the centre with a small opening and no stroke through it.
        angle = np.unwrap(np.arctan2(y - 0.5, x - 0.5))
        closure = np.linalg.norm([x[-1] - x[0], y[-1] - y[0]])
        if not (0.62 < aspect < 1.55 and closure < 0.40
                and 1.65 * np.pi < abs(angle[-1] - angle[0]) < 2.4 * np.pi
                and np.abs(np.diff(angle)).sum() < 2.6 * np.pi
                and np.hypot(x - 0.5, y - 0.5).min() > 0.24):
            return None
    elif char == "g":
        if not (0.32 < aspect < 0.80 and y[0] < 0.38 and y[-1] > 0.52
                and x[y > 0.78].mean() < x[y < 0.38].mean()):
            return None
    elif char == "L":
        if y[0] > y[-1]:
            x, y = x[::-1], y[::-1]
        if not (0.30 < aspect < 1.15 and y[0] < 0.10 and y[-1] > 0.76
                and x[y < 0.70].max() < 0.60 and x[-1] > 0.83):
            return None
    elif not (0.15 < aspect < 0.50 and abs(y[-1] - y[0]) > 0.68):
        return None
    return path


def logarithm_glyphs(glyphs):
    """Locate adjacent Log/log letters on the same MathJax baseline."""
    for index, (first, oval, last) in enumerate(zip(glyphs, glyphs[1:], glyphs[2:])):
        letters = [first, oval, last]
        if any(g.get("node") != "mi" or g["c"] == "TEXT" for g in letters):
            continue
        word = "".join(formula.class_of(g["c"]) for g in letters)
        if word not in ("Log", "log"):
            continue
        stem, body, descender = (g["bbox"] for g in letters)
        height = body[3] - body[1]
        if (abs(stem[3] - body[3]) < 0.15 * height
                and abs(descender[1] - body[1]) < 0.15 * height
                and descender[3] > body[3] + 0.20 * height
                and 0 <= body[0] - stem[2] < 0.25 * height
                and 0 <= descender[0] - body[2] < 0.25 * height):
            yield index, word


def fit_neural_sign(path, box):
    left, top, right, bottom = np.asarray(box) * formula.LAYOUT_SCALE
    span = np.ptp(path, axis=0)
    width = min(right - left, (bottom - top) * span[0] / span[1])
    center = (left + right) / 2
    return (path - path.min(0)) / span * [width, bottom - top] + [center - width / 2, top]


def fit_integral(path, box, neighbors):
    fitted = fit_neural_sign(path, box)
    left, top, right, bottom = np.asarray(box) * formula.LAYOUT_SCALE
    gap = 0.36 * formula.X_HEIGHT
    # MathJax tucks the lower limit underneath a slanted integral. Keep that
    # layout while making room for the sampled pen stroke, which can be upright.
    for neighbor in neighbors:
        x0, y0, _, y1 = np.asarray(neighbor["bbox"]) * formula.LAYOUT_SCALE
        if not (left + gap < x0 < right + gap and y0 > (top + bottom) / 2):
            continue
        near_limit = fitted[(fitted[:, 1] >= y0 - gap) & (fitted[:, 1] <= y1 + gap)]
        if len(near_limit) and (edge := near_limit[:, 0].max()) > x0 - gap:
            fitted[:, 0] = left + (fitted[:, 0] - left) * ((x0 - gap - left) / (edge - left))
    return fitted


def fit_neural_bar(path, box):
    left, top, right, bottom = np.asarray(box) * formula.LAYOUT_SCALE
    x, y = path.T
    # Use the model's slope and small changes of direction. On a long fraction
    # or radical the height is limited by the gap between the surrounding terms.
    x = left + (right - left) * np.clip((x - x[0]) / (x[-1] - x[0]), 0, 1)
    y = (y - (y.min() + y.max()) / 2) * min(
        (right - left) / np.ptp(path[:, 0]), 0.86 * (bottom - top) / np.ptp(y)
    )
    return np.column_stack((x, (top + bottom) / 2 + y))


def fit_radical(shape, hook_box, bar_box):
    hook, rail = shape
    left, _, _, bottom = np.asarray(hook_box) * formula.LAYOUT_SCALE
    bar_box = np.asarray(bar_box, dtype=float).copy()
    hook_width = bar_box[0] * formula.LAYOUT_SCALE - left
    # The first handwritten glyph can extend left of its MathJax box.
    # Shorten the hook inside its slot and extend the rail to meet it.
    bar_box[0] -= min(0.38 * formula.X_HEIGHT, 0.20 * hook_width) / formula.LAYOUT_SCALE
    rail = fit_neural_bar(rail, bar_box)
    joint_x, joint_y = rail[0]
    x, y = hook.T
    # Keep the two pen segments joined while allowing each to be smoothed on
    # its own: a wide rail should not pull the end of the hook sideways.
    x = joint_x + (x - x[-1]) * (0.95 * (joint_x - left) / (x[-1] - x.min()))
    y = joint_y + (y - y[-1]) * ((bottom - joint_y) / (y.max() - y[-1]))
    return np.column_stack((x, y)), rail


def logarithm_quality(char, shape):
    """Ranks accepted letter samples: a round o with a small opening first."""
    if char != "o":
        return 0.0
    path = np.asarray(shape, dtype=float)
    x, y = ((path - path.min(0)) / np.ptp(path, axis=0)).T
    angle = np.unwrap(np.arctan2(y - 0.5, x - 0.5))
    closure = np.hypot(x[-1] - x[0], y[-1] - y[0])
    inner = np.hypot(x - 0.5, y - 0.5).min()
    return -abs(angle[-1] - angle[0] - 2 * np.pi) / np.pi - 2 * closure - 3 * max(0.0, 0.34 - inner)


def descender_shape(char, strokes):
    """A q that reads as q and not as 9 or g: a round bowl on a straight, upright stem.

    In the model's hand the tail of a q curves to the right like a 9, and the tail of a g curls
    to the left. A stem that goes straight down is what tells the three apart.
    """
    if char != "q" or len(strokes) != 1 or len(strokes[0]) < 8:
        return None
    path = np.asarray(strokes[0], dtype=float)[:, :2]
    w, h = np.ptp(path, axis=0)
    if not np.isfinite(path).all() or min(w, h) <= 0 or not 0.38 < w / h < 0.80:
        return None
    x, y = ((path - path.min(axis=0)) / (w, h)).T
    if y[0] > 0.66 >= y[-1]:  # drawn stem first
        x, y = x[::-1], y[::-1]
    body = np.flatnonzero(y <= 0.66)
    tail = np.flatnonzero(y > 0.66)
    if not len(body) or len(tail) < 3 or tail[0] < body[-1] or y[-1] < 0.90:
        return None
    tx, ty = x[tail], y[tail]
    line = np.polyfit(ty, tx, 1)
    if abs(line[0]) > 0.35 or np.ptp(tx) > 0.34 or np.abs(tx - np.polyval(line, ty)).max() > 0.16:
        return None  # the stem leans, bows or ends in a hook
    bowl = x[y < 0.55]
    if np.ptp(bowl) < 0.70 or np.median(tx) < bowl.min() + 0.45 * np.ptp(bowl):
        return None  # no round bowl over the stem
    return path


class HandFormula(formula.FormulaWriter):
    _hook = None  # [(picker call, final strokes)] of the symbols composed so far
    _pen = None  # [(position, class, strokes)] of the pen marks of the formula being composed
    fallback = []
    unscreened = []
    touch = []
    unmapped = False
    report = {}

    @cached_property
    def neural_signs(self):
        pool = {char: [] for char in NEURAL_SIGNS}
        # Separate seed keeps the usual letter and number sampling independent.
        rng = np.random.default_rng(14025)
        for _ in range(3):
            labels = [char for char, shapes in pool.items() if len(shapes) < 8 for _ in range(32)]
            if not labels:
                break
            for char, sample in zip(labels, self.glyphs.sample(labels, self.style_row, rng), strict=True):
                shape = neural_shape(char, sample["strokes"])
                if shape is not None:
                    pool[char].append(shape)
        return pool

    def _neural_sign(self, char, seed):
        variants = self.neural_signs[char]
        if not variants:
            raise ValueError(f"Scrawler could not draw a readable {char!r} from this reference")
        return variants[int(np.random.default_rng(seed).integers(len(variants)))]

    @cached_property
    def logarithm_letters(self):
        """Readable single-letter samples of L, l, o, g, best first.

        A closed o is rare in some hands: sampling stops only when every letter has
        ``LOG_SHAPES`` shapes or ``LOG_ROUNDS`` rounds are over. A letter that stays empty is
        written with ``FALLBACK_LETTERS`` instead of stopping the page.
        """
        pool = {char: [] for char in LOGARITHM_LETTERS}
        rng = np.random.default_rng(14025)
        for _ in range(LOG_ROUNDS):
            labels = [char for char, shapes in pool.items() if len(shapes) < LOG_SHAPES for _ in range(LOG_BATCH)]
            if not labels:
                break
            for char, sample in zip(labels, self.glyphs.sample(labels, self.style_row, rng), strict=True):
                shape = logarithm_shape(char, sample["strokes"])
                if shape is not None:
                    pool[char].append((logarithm_quality(char, shape), shape))
        for char, shapes in pool.items():
            shapes.sort(key=lambda item: -item[0])
            pool[char] = [shape for _, shape in shapes[:LOG_SHAPES]]
        return pool

    @cached_property
    def screened_letters(self):
        """Samples of q with a round bowl on a straight upright stem, which is what tells a q
        from a 9 and a g. Without such a sample the letter is left to the glyph model."""
        pool = {char: [] for char in SCREENED}
        rng = np.random.default_rng(14025)
        for _ in range(LOG_ROUNDS):
            labels = [char for char in pool if len(pool[char]) < SCREENED[char] for _ in range(LOG_BATCH)]
            if not labels:
                break
            for char, sample in zip(labels, self.glyphs.sample(labels, self.style_row, rng), strict=True):
                shape = descender_shape(char, sample["strokes"])
                if shape is not None:
                    pool[char].append(shape)
        return pool

    def _log_letter(self, char, box, seed):
        """One letter of Log or log, fitted to its MathJax box."""
        variants = self.logarithm_letters[char]
        if variants:
            return fit_neural_sign(variants[int(np.random.default_rng(seed).integers(len(variants)))], box)
        self.fallback.append(char)
        return fit_neural_sign(np.asarray(FALLBACK_LETTERS[char][0], dtype=float), box)

    def _own_marks(self, glyphs, rng):
        ordinary = []
        pen = []
        record = getattr(self, "_pen", None)  # [(position, class, strokes)]: the pen marks of the formula being composed
        self.fallback = []
        self.unscreened = []
        self.own = set()  # the pen marks that are letters drawn from screened samples
        seed = int(rng.integers(1 << 29))
        consumed_bars = set()
        log_letters = {start + offset: char for start, word in logarithm_glyphs(glyphs)
                       for offset, char in enumerate(word)}
        for index, glyph in enumerate(glyphs):
            if index in consumed_bars:
                continue
            code = glyph["c"]
            char = formula.class_of(code) if code not in ("BAR", "TEXT") else code
            following = glyphs[index + 1] if index + 1 < len(glyphs) else None
            paths, cls = None, char
            if index in log_letters:
                paths = [self._log_letter(char, glyph["bbox"], seed + index)]
            elif char in SCREENED:
                pool = self.screened_letters[char]
                if pool:
                    paths = [fit_neural_sign(pool[int(np.random.default_rng(seed + index).integers(len(pool)))], glyph["bbox"])]
                else:
                    self.unscreened.append(char)
            elif char == "√":
                shape = self._neural_sign(char, seed + index)
                if following and following["c"] == "BAR" and following.get("node") in ("msqrt", "mroot"):
                    paths = fit_radical(shape, glyph["bbox"], following["bbox"])
                    consumed_bars.add(index + 1)
                else:
                    paths = [fit_neural_sign(np.concatenate(shape), glyph["bbox"])]
            elif code == "BAR" and glyph.get("node") == "mfrac":
                paths = [fit_neural_bar(self._neural_sign("–", seed + index), glyph["bbox"])]
                cls = "–"
            elif char == "∫":
                paths = [fit_integral(self._neural_sign(char, seed + index), glyph["bbox"],
                                      glyphs[index + 1:index + 4])]
            elif char in ("[", "]"):
                paths = [fit_neural_sign(self._neural_sign(char, seed + index), glyph["bbox"])]
            elif char == "/":
                # Drawn here, not by the model, so that the clearance pass sees the slash as a symbol.
                x0, y0, x1, y1 = np.asarray(glyph["bbox"]) * formula.LAYOUT_SCALE
                w, h = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
                paths = [formula._polyline([[x0 + 0.15 * w, y1], [x1 - 0.15 * w, y0]], rng, 0.015 * formula.X_HEIGHT, 10)]
            if paths is not None:
                strokes = [[[x, y, 0.5] for x, y in path] if len(path[0]) == 2 else [list(point) for point in path]
                           for path in paths]
                if record is not None:
                    record.append((len(ordinary), cls, strokes))
                    if index in log_letters or char in SCREENED:
                        self.own.add(len(record) - 1)  # drawn here, past the model's own pushing
                pen.extend(strokes)
                continue
            if char not in SIGNS:
                ordinary.append(glyph)
                continue
            x0, y0, x1, y1 = np.asarray(glyph["bbox"]) * formula.LAYOUT_SCALE
            strokes = [[[x0 + x * (x1 - x0), y0 + y * (y1 - y0), 0.5] for x, y in stroke]
                       for stroke in varied_strokes(char, index, glyph["bbox"], seed)]
            if record is not None:
                record.append((len(ordinary), char, strokes))
            pen.extend(strokes)
        remaining, marks = super()._own_marks(ordinary, rng)
        return remaining, marks + pen

    def _push_right(self, strokes, placed):
        super()._push_right(strokes, placed)
        if self._hook is not None:
            # Remember the final strokes of this symbol and which picker decision it followed.
            self._hook.append((self.guard.serial, [t.tolist() for t in strokes]))

    def _script_factor(self, glyph):
        # MathJax already gives a superscript its scale of 0.71. The model shrinks a digit in it
        # once more, to half a digit: too small to read on the page.
        factor = super()._script_factor(glyph)
        return SCRIPT_DIGIT if factor == 0.71 else factor

    def _tidy(self, strokes, glyphs, pen, hook):
        """Keep every symbol clear of the one before it. -> (the composed strokes, the pen strokes)."""
        self.shifted = []
        try:
            cells = cells_of(partition(strokes, hook), glyphs, pen, lambda g: self._script_factor(g) != 1.0, self.own)
            self.touch = clearance(cells, formula.X_HEIGHT)
        except LookupError:
            self.touch, self.unmapped = [], True
            return strokes, [s for _, _, group in pen for s in group]
        self.shifted = [f"{cell.cls} {cell.moved / formula.X_HEIGHT:.2f}" for cell in cells
                        if cell.own and cell.moved > FAR * formula.X_HEIGHT]
        return ([s for cell in cells if cell.seq >= 0 for s in cell.strokes],
                [s for cell in sorted((c for c in cells if c.seq < 0), key=lambda c: -c.seq) for s in cell.strokes])

    def _report(self):
        """What the legibility checks could not settle in the formula just composed."""
        report = {}
        forced = [cls for cls, margin, state in self.guard.events if state == "forced"]
        weak = [f"{cls} {margin:.2f}" for cls, margin, state in self.guard.events if state == "weak"]
        if forced:
            report["forced"] = forced
        if weak:
            report["weak"] = weak
        if self.fallback:
            report["fallback"] = list(self.fallback)
        if self.unscreened:
            report["no clean sample"] = sorted(set(self.unscreened))
        if self.touch:
            report["touch"] = list(self.touch)
        if self.shifted:
            report["letter moved"] = list(self.shifted)
        if getattr(self, "unmapped", False):
            report["unmapped"] = True
        return report

    def compose(self, tex, rng):
        parsed = formula.layout([tex])[0]
        if not parsed or not parsed.get("ok"):
            raise RuntimeError(f"Invalid formula: {tex}")
        if not hasattr(self, "_picker"):  # the marks alone, without the model's composer
            glyphs, marks = self._own_marks(parsed["glyphs"], rng)
            strokes, missing = self._compose_layout(glyphs, rng)
            return strokes + marks, missing
        self.guard = Guard(self.picker, self, rng)
        self.picker.pick = self.guard.pick
        self._hook, self._pen = [], []
        try:
            glyphs, marks = self._own_marks(parsed["glyphs"], rng)
            strokes, missing = self._compose_layout(glyphs, rng)
        finally:
            self.picker.__dict__.pop("pick", None)
        hook, pen = self._hook, self._pen
        self._hook = self._pen = None
        self.touch, self.unmapped, self.shifted = [], False, []
        if hook and not missing:
            written, drawn = self._tidy(strokes, glyphs, pen, hook)
            count = sum(len(group) for _, _, group in pen)
            strokes = written + marks[:len(marks) - count] + drawn
        else:
            strokes = strokes + marks  # signs and dots only: nothing went through the glyph hook
        self.report = self._report()
        return strokes, missing


def make_ink(strokes, scale):
    points = np.concatenate(strokes)
    padding = 1.0 / scale
    origin = points.min(0) - padding
    width, height = (points.max(0) + padding - origin) * scale
    paths = []
    for stroke in strokes:
        coords = _smooth((stroke - origin) * scale, True)
        loc = lambda point: f"{point[0]:.3f} {point[1]:.3f}"
        path = f"M {loc(coords[0])}"
        path += "".join(f" C {loc(a)} {loc(b)} {loc(c)}" for _, a, b, c in _bezier(coords))
        paths.append(path if len(coords) > 1 else path + " l 0.05 0")
    return {
        "width": float(width),
        "height": float(height),
        "baseline": float(-origin[1] * scale),
        "path": " ".join(paths),
    }


def doubt_of(report):
    """How much of a formula is still doubtful after the legibility checks (0: nothing to look at)."""
    total = 0
    for key, value in report.items():
        if key == "weak":
            total += sum(0 if note.split(" ")[0] in HARMLESS else DOUBT["weak"] for note in value)
        else:
            total += DOUBT.get(key, 1) * (len(value) if isinstance(value, list) else 1)
    return total


def invalid_formulas(texts):
    """The formulas MathJax cannot lay out, all of them in one call: what HandFormula.compose rejects."""
    if not texts:
        return []
    return [text for text, parsed in zip(texts, formula.layout(list(texts))) if not parsed or not parsed.get("ok")]


def write_formula(writer, text, seed):
    """Compose a formula. While symbols stay doubtful, draw it again with other random numbers and keep the best."""
    best = None
    for attempt in range(FORMULA_ATTEMPTS):
        raw, missing = writer.compose(text, np.random.default_rng(seed + attempt * 1_000_003))
        if not raw or missing:
            raise ValueError(f"Missing mathematical symbols {missing} in {text!r}")
        report = writer.report
        doubt = doubt_of(report)
        if best is None or doubt < best[0]:
            best = (doubt, raw, report, attempt)
        if not doubt:
            break
    doubt, raw, report, attempt = best
    result = make_ink([np.asarray(stroke)[:, :2] for stroke in raw], 18 / (1000 * formula.LAYOUT_SCALE))
    if report:
        result["risk"] = report
    if attempt:
        result["drawn again"] = attempt
        report = dict(report, **{"drawn again": attempt})
    if report:
        print(f"   risk {report}", flush=True)
    return result


def misread(text, guess):
    """Whether the recogniser's reading differs from the text by more than markup and look-alike letters."""
    plain = lambda s: "".join(ch for ch in s if ch.isalnum()).lower().translate(LOOK_ALIKE)  # capitals too
    return plain(text) != plain(guess)


def write_text(model, reference, text, seed):
    if model.clean(text) != text:
        raise ValueError(f"Unsupported handwriting characters in {text!r}: {set(text) - set(model.stoi)}")
    batch = model.write(text, reference, attempts=4, seed=seed)
    choices = [(batch, i) for i in range(len(batch["lines"]))]
    for retry in range(TEXT_RETRIES):  # more attempts while the best line is not read as its text
        best = min(choices, key=lambda pick: (pick[0]["cer"][pick[1]], -pick[0]["cos"][pick[1]]))
        if not misread(text, model.read(best[0]["lines"][best[1]])):
            break
        again = model.write(text, reference, attempts=4, seed=seed + retry + 1)
        choices.extend((again, i) for i in range(len(again["lines"])))
    batch, i = min(choices, key=lambda pick: (pick[0]["cer"][pick[1]], -pick[0]["cos"][pick[1]]))
    line = batch["lines"][i]
    height, baseline = x_height(line)
    strokes = [stroke - [0, baseline] for stroke in to_strokes(line)]
    result = make_ink(strokes, 18 * formula.X_HEIGHT_EM / height)
    guess = model.read(line)
    result.update(cer=float(batch["cer"][i]), guess=guess, misread=misread(text, guess))
    return result


def repeat_counts(pages):
    return Counter((part.kind, part.text) for page in pages for block in page
                   for row in block.rows for part in row.parts)


def cache_problem(saved):
    """What is wrong with a loaded strokes cache, or None when it can be used. A missing fingerprint is no problem:
    the cache is rebuilt then, as before."""
    listed = lambda value: isinstance(value, dict) and all(isinstance(group, list) for group in value.values())
    items = saved.get("items") if isinstance(saved, dict) else None
    if not isinstance(items, dict) or not all(listed(items.get(kind)) for kind in ("text", "math")):
        return "the strokes must be listed per fragment under items.text and items.math"
    unchecked = saved.get("unchecked", [])
    if not isinstance(unchecked, list) or not all(isinstance(char, str) for char in unchecked):
        return "unchecked must be a list of symbols"
    return None


def load_cache(path, fingerprint):
    """work/ink-cache.json -> (items by kind, whether it is rebuilt, the symbols the classifier does not check).

    A damaged file, or one of another shape, is named in an error instead of failing further on with a traceback.
    """
    empty = {"text": {}, "math": {}}
    if not path.exists():
        return empty, True, set()
    try:
        saved = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"{path.name} is damaged: not valid JSON ({exc}). Move it away to draw everything anew.") from exc
    problem = cache_problem(saved)
    if problem:
        raise ValueError(f"{path.name} is damaged or was written by another version of Scrawler ({problem}). "
                         "Move it away to draw everything anew.")
    if saved.get("fingerprint") != fingerprint:
        return empty, True, set()
    return saved["items"], False, set(saved.get("unchecked", []))


def rejected_items(work, items, fresh, pending=()):
    """work/rejected.json names fragments to draw again: [{"kind", "text", "variant"?, "note"?}].

    -> [(kind, text, variant, reroll)]. The file is only read here: apply_rejected() renames it once every
    entry has been drawn and saved, so that an interrupted run keeps the request. A rebuilt cache (fresh)
    draws everything anew, as does this run for a fragment that is not cached yet (pending): such entries
    are skipped with a line on the console.
    """
    path = work / "rejected.json"
    if not path.exists():
        return []
    try:
        entries = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"rejected.json is not valid JSON ({exc})") from exc
    if not isinstance(entries, list):
        raise ValueError(f"rejected.json must be a list of entries, not {type(entries).__name__}")
    redo = []
    for number, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            raise ValueError(f'rejected.json, entry {number}: must be an object with "kind" and "text"')
        kind, text, variant = entry.get("kind"), entry.get("text"), entry.get("variant", 0)
        if kind not in ("text", "math"):
            raise ValueError(f'rejected.json, entry {number}: kind must be "text" or "math", not {kind!r}')
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"rejected.json, entry {number}: text must be a non-empty string")
        if isinstance(variant, bool) or not isinstance(variant, int) or variant < 0:
            raise ValueError(f"rejected.json, entry {number}: variant must be a whole number, 0 or more")
        variants = items[kind].get(text)
        if fresh or (not variants and (kind, text) in pending):
            print(f"Drawn anew anyway ({'cache rebuilt' if fresh else 'not in the cache yet'}): {kind} {text[:60]!r}")
            continue
        if not variants or variant >= len(variants):
            raise ValueError(f"rejected.json: the cache has no variant {variant} of {kind} {text!r}")
        redo.append((kind, text, variant, variants[variant].get("reroll", 0) + 1))
    return redo


def apply_rejected(work):
    """work/rejected.json has been applied in full: rename it, so that every entry is applied once."""
    path = work / "rejected.json"
    if path.exists():
        path.replace(work / f"rejected-applied-{sha256(path.read_bytes()).hexdigest()[:8]}.json")


def seed_of(kind, text, variant, reroll=0):
    """The seed of a fragment. A fragment drawn again after a rejection gets a different one."""
    key = f"{kind}:{text}:{variant}" + (f":{reroll}" if reroll else "")
    return int.from_bytes(sha256(key.encode()).digest()[:4], "little")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, nargs="+")
    cli.add_argument("--ref", type=Path, required=True)
    cli.add_argument("--ref-text", type=Path, required=True)
    args = cli.parse_args()
    sources = resolve_sources(args.source)
    pages = parse_sources(sources)
    fingerprint = sha256(Path(__file__).read_bytes() + Path(__file__).with_name("legibility.py").read_bytes()
                         + args.ref.read_bytes() + args.ref_text.read_bytes()).hexdigest()
    work = sources[0].parent
    cache = work / "ink-cache.json"
    items, fresh, unchecked = load_cache(cache, fingerprint)
    counts = repeat_counts(pages)
    todo = [(kind, text, min(4, counts[kind, text] or 1)) for kind, text in dict.fromkeys(requests(pages))]
    todo = [(kind, text, count) for kind, text, count in todo if len(items[kind].get(text, [])) < count]
    redo = rejected_items(work, items, fresh, {(kind, text) for kind, text, _ in todo})
    if not todo and not redo:
        print("Using cached handwriting")
        apply_rejected(work)
        return

    # MathJax lays out every formula before any weights are loaded, and all bad ones are named at once.
    invalid = invalid_formulas([text for kind, text, *_ in (*todo, *redo) if kind == "math"])
    if invalid:
        raise ValueError("Invalid formulas, correct the LaTeX: " + "; ".join(repr(text) for text in invalid))
    sample = np.load(args.ref).astype(np.float32)
    kinds = {kind for kind, _, _ in todo} | {kind for kind, *_ in redo}
    site = SiteModel() if "text" in kinds else None
    reference = site.reference(sample, args.ref_text.read_text(encoding="utf-8-sig").strip()) if site else None
    writer = HandFormula(TextModel(), sample, style_vector(load_style_net(), sample)) if "math" in kinds else None

    def generate(kind, text, seed):
        if kind == "text":
            return write_text(site, reference, text, seed)
        result = write_formula(writer, text, seed)
        unchecked.update(writer.guard.unscored)
        return result

    def save():
        document = {"fingerprint": fingerprint, "items": items}
        if unchecked:
            document["unchecked"] = sorted(unchecked)  # the cache's own symbols and those of this run
        temp = cache.with_suffix(".tmp")
        temp.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        temp.replace(cache)

    for i, (kind, text, count) in enumerate(todo, 1):
        variants = items[kind].setdefault(text, [])
        for variant in range(len(variants), count):
            variants.append(generate(kind, text, seed_of(kind, text, variant)))
        print(f"{i}/{len(todo)} {kind}: {text[:68]}", flush=True)
        save()
    for kind, text, variant, reroll in redo:
        result = generate(kind, text, seed_of(kind, text, variant, reroll))
        result["reroll"] = reroll
        items[kind][text][variant] = result
        print(f"Drawn again {kind}: {text[:68]} (variant {variant}, reroll {reroll})", flush=True)
        save()
    apply_rejected(work)  # every fragment of the request is drawn and saved
    doubtful = sum(1 for variants in items["math"].values() for item in variants if item.get("risk"))
    misreads = sum(1 for variants in items["text"].values() for item in variants if item.get("misread"))
    print(f"Handwriting: {sum(map(len, items['math'].values()))} formulas, {sum(map(len, items['text'].values()))} text fragments; "
          f"{doubtful} formulas and {misreads} text fragments to look at on the review sheet.")
    if unchecked:
        print(f"Symbols the classifier does not check: {' '.join(sorted(unchecked))}")


if __name__ == "__main__":
    main()
