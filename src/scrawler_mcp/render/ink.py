"""Generate text and formula strokes with the local Scrawler model.

Copyright 2026 Scrawler MCP contributors.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from math import isclose
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from scrawler_mcp.domain.content import PartKind
from scrawler_mcp.domain.ink import InkVariant, Variants
from scrawler_mcp.render.cache import resume_cache, save_cache
from scrawler_mcp.runtime import ROOT, write_line
from scrawler_mcp.source import parse_sources, resolve_sources

sys.path.insert(0, str(ROOT / "model"))

from typing import TYPE_CHECKING, cast, override

from scrawler import formula
from scrawler.site_model import SiteModel, to_strokes
from scrawler.style_encoder import load_style_net, style_vector
from scrawler.text_model import TextModel
from write_pages import x_height

from scrawler_mcp.render.legibility import (
    DASH,
    FAR,
    Guard,
    cells_of,
    clearance,
    oval,
    partition,
)
from scrawler_mcp.render.upstream import bezier, polyline, smooth

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from scrawler_mcp.domain.ink import InkCache
    from scrawler_mcp.render.legibility import (
        Glyph,
        Hook,
        Marks,
        Strokes,
    )

type Composition = tuple[Strokes, list[str]]
type Vector = NDArray[np.float64]
type Shape = Vector | tuple[Vector, Vector]
type Box = Sequence[float]
type Sample = Sequence[Sequence[Sequence[float]] | Vector]
type Risk = dict[str, list[str] | bool]
type Entry = dict[str, object]
type CacheItems = dict[PartKind, dict[str, Variants]]
type Request = tuple[PartKind, str, int]
type Retry = tuple[PartKind, str, int, int]

MIN_PATH_POINTS = 5
BAR_ASPECT = 6
MIN_RISE = 0.70
MIN_SIGN_ASPECT = 0.06
MAX_SIGN_ASPECT = 0.95
SPINE_START = 0.24
SPINE_END = 0.76
ARM_LENGTH = 0.57
ARM_OFFSET = 0.35
MIN_OVAL_ASPECT = 0.62
MAX_OVAL_ASPECT = 1.55
OVAL_GAP = 0.40
BOWL_RADIUS = 0.24
MIN_G_ASPECT = 0.32
MAX_G_ASPECT = 0.80
G_TOP = 0.38
G_END = 0.52
G_TAIL = 0.78
MIN_CAPITAL_ASPECT = 0.30
MAX_CAPITAL_ASPECT = 1.15
CAPITAL_TOP = 0.10
CAPITAL_END = 0.76
CAPITAL_STEM = 0.70
CAPITAL_WIDTH = 0.60
CAPITAL_FOOT = 0.83
MIN_STEM_ASPECT = 0.15
MAX_STEM_ASPECT = 0.50
STEM_HEIGHT = 0.68
Q_POINTS = 8
MIN_Q_ASPECT = 0.38
MAX_Q_ASPECT = 0.80
Q_MIDLINE = 0.66
MIN_TAIL_POINTS = 3
TAIL_END = 0.90
MAX_SLOPE = 0.35
MAX_DRIFT = 0.34
MAX_RESIDUAL = 0.16
Q_BOWL_END = 0.55
Q_BOWL_WIDTH = 0.70
POOL_SIZE = 8
XY_DIMENSIONS = 2
SCRIPT_SCALE = 0.71
SIGNS = {
    "1": [[(0.08, 0.27), (0.64, 0.06), (0.63, 0.25), (0.44, 0.98)]],
    "\N{MINUS SIGN}": [
        [(0.02, 0.60), (0.31, 0.57), (0.68, 0.48), (0.99, 0.44)]
    ],
    "+": [
        [(0.04, 0.49), (0.48, 0.47), (0.95, 0.51)],
        [(0.53, 0.03), (0.50, 0.53), (0.49, 0.96)],
    ],
    "±": [
        [(0.04, 0.34), (0.54, 0.33), (0.95, 0.35)],
        [(0.52, 0.03), (0.50, 0.33), (0.49, 0.65)],
        [(0.05, 0.97), (0.50, 0.95), (0.95, 0.96)],
    ],
    "∓": [
        [(0.05, 0.05), (0.50, 0.03), (0.95, 0.04)],
        [(0.04, 0.65), (0.54, 0.64), (0.95, 0.67)],
        [(0.52, 0.35), (0.50, 0.65), (0.49, 0.97)],
    ],
    "=": [
        [(0.04, 0.22), (0.46, 0.16), (0.96, 0.18)],
        [(0.06, 0.80), (0.51, 0.77), (0.92, 0.79)],
    ],
    "!": [
        [(0.54, 0.02), (0.47, 0.39), (0.43, 0.70)],
        [(0.43, 0.95), (0.43, 0.99)],
    ],
}

NEURAL_SIGNS = ("∫", "√", "[", "]", DASH)
LOGARITHM_LETTERS = ("L", "l", "o", "g")
LOG_SHAPES = 6  # shapes kept for every letter of Log and log
LOG_BATCH = 48  # samples per round for a letter that still has fewer shapes
LOG_ROUNDS = 10  # rounds at most: a closed o is rare in some hands
SCREENED = {"q": 12}
SCRIPT_DIGIT = (
    1.0  # a digit in a superscript or subscript keeps MathJax's script scale
)
TEXT_RETRIES = 6
FORMULA_ATTEMPTS = 4
DOUBT = {
    "forced": 4,
    "touch": 4,
    "unmapped": 6,
    "fallback": 2,
    "no clean sample": 1,
    "weak": 1,
    "letter moved": 1,
}
HARMLESS = {
    "ε",
    "\N{PRIME}",
}

# Pen trajectories for a letter of Log or log when the model gave no
# readable sample of it.
FALLBACK_LETTERS = {
    "L": [
        [
            (0.34, 0.03),
            (0.27, 0.36),
            (0.22, 0.70),
            (0.20, 0.95),
            (0.44, 0.93),
            (0.68, 0.88),
            (0.90, 0.81),
        ]
    ],
    "o": [oval(0.5, 0.5, 0.42, 0.47)],
    "g": [
        [
            (0.78, 0.17),
            (0.62, 0.05),
            (0.42, 0.07),
            (0.29, 0.21),
            (0.26, 0.38),
            (0.35, 0.52),
            (0.54, 0.55),
            (0.72, 0.46),
            (0.79, 0.30),
            (0.78, 0.72),
            (0.75, 0.98),
            (0.65, 1.12),
            (0.49, 1.15),
            (0.37, 1.09),
        ]
    ],
    "l": [
        [
            (0.54, 0.02),
            (0.45, 0.22),
            (0.37, 0.52),
            (0.31, 0.80),
            (0.34, 0.94),
            (0.45, 1.00),
            (0.59, 0.98),
        ]
    ],
}

# What the recogniser reads instead of a letter. Apart from markup these
# are the same to the eye.
LOOK_ALIKE = str.maketrans({
    "u": "и",
    "0": "\N{CYRILLIC SMALL LETTER O}",
    "o": "\N{CYRILLIC SMALL LETTER O}",
    "a": "\N{CYRILLIC SMALL LETTER A}",
    "e": "\N{CYRILLIC SMALL LETTER IE}",
    "c": "\N{CYRILLIC SMALL LETTER ES}",
    "p": "\N{CYRILLIC SMALL LETTER ER}",
    "x": "\N{CYRILLIC SMALL LETTER HA}",
    "y": "\N{CYRILLIC SMALL LETTER U}",
    "k": "к",
    "b": "в",
    "t": "т",
    "h": "н",
    "m": "м",
    "3": "з",
    "6": "\N{CYRILLIC SMALL LETTER BE}",
})


def varied_strokes(
    char: str, glyph_index: int, box: Box, seed: int
) -> list[Vector]:
    """Vary the proportions of a hand-defined sign reproducibly.

    Returns:
        Normalized paths with the seeded tilt and curvature.

    """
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
        # Smooth, symbol-specific variation: curvature for upright signs
        # and a slight slope, bow and size change for horizontal signs
        # such as '='.
        nx = x + lean * (y - 0.5) + bow * np.sin(np.pi * y)
        ny = y + tilt * (x - 0.5) + 0.3 * bow * np.sin(np.pi * x)
        ny += top * (1 - y) ** 3 + bottom * y**3
        points[:, 0] = 0.5 + (nx - 0.5) * width_scale
        points[:, 1] = 0.5 + (ny - 0.5) * height_scale
    return strokes


def radical_parts(path: Vector) -> tuple[Vector, Vector] | None:
    """Split the model's pen stroke at the start of the overbar.

    Returns:
        The hook and rail or None if the stroke cannot be split.

    """
    x, y = path.T
    valley = int(np.argmax(y))
    height = np.ptp(y)
    if not 1 <= valley < len(path) - 5 or y[valley] - y[0] < 0.13 * height:
        return None
    rail_level = np.median(y[-max(3, len(y) // 5) :])
    joints = np.flatnonzero(y[valley + 1 : -3] <= rail_level + 0.08 * height)
    if not len(joints):
        return None
    joint = valley + 1 + joints[0]
    hook, rail = path[: joint + 1], path[joint:]
    hook_width = np.ptp(hook[:, 0])
    if (
        not x[0] < x[valley] < x[joint] < x[-1]
        or x[joint] - x[valley] < 0.30 * hook_width
        or x[:joint].max() - x[joint] > 0.02 * hook_width
    ):
        return None
    if np.ptp(rail[:, 1]) > 0.24 * height or x[-1] - x[joint] < 0.17 * np.ptp(
        x
    ):
        return None
    if np.ptp(rail[:, 1]) <= 0 or np.any(
        np.diff(rail[:, 0]) < -0.035 * np.ptp(rail[:, 0])
    ):
        return None
    # Some samples start with a small horizontal lead-in before the
    # descent.
    descent = np.flatnonzero(y[: valley + 1] >= y[0] + 0.025 * height)
    return hook[max(0, descent[0] - 1) :], rail


def neural_shape(char: str, strokes: Sample) -> Shape | None:
    """Keep Scrawler pen paths with the geometry required for this sign.

    Returns:
        A suitable path, a split radical or None.

    """
    paths = [
        np.asarray(stroke, dtype=float)[:, :2]
        for stroke in strokes
        if len(stroke) >= MIN_PATH_POINTS
    ]
    paths = [path for path in paths if np.isfinite(path).all()]
    if not paths:
        return None
    # The radical itself starts at the left. Additional strokes can be a
    # spurious radicand from the training samples and belong outside the
    # mark.
    path = (
        min(paths, key=lambda p: p[:, 0].min())
        if char == "√"
        else max(paths, key=lambda p: np.linalg.norm(np.ptp(p, axis=0)))
    )
    if char in {"√", DASH} and path[0, 0] > path[-1, 0]:
        path = path[::-1]
    if char in {"∫", "[", "]"} and path[0, 1] > path[-1, 1]:
        path = path[::-1]
    return _sign_shape(char, path)


def _sign_shape(char: str, path: Vector) -> Shape | None:
    w, h = np.ptp(path, axis=0)
    if w <= 0 or h <= 0:
        return None
    if char == "√":
        return radical_parts(path)
    if char == DASH:
        if w / h < BAR_ASPECT or path[-1, 0] - path[0, 0] < 0.94 * w:
            return None
        if np.any(np.diff(path[:, 0]) < -0.025 * w):
            return None
    else:
        return _vertical_sign(char, path, w, h)
    return path


def _vertical_sign(
    char: str, path: Vector, w: float, h: float
) -> Vector | None:
    x, y = ((path - path.min(0)) / (w, h)).T
    if (
        y[-1] - y[0] < MIN_RISE
        or not MIN_SIGN_ASPECT < w / h < MAX_SIGN_ASPECT
    ):
        return None
    spine = x[(y > SPINE_START) & (y < SPINE_END)]
    if not len(spine):
        return None
    middle = np.median(spine)
    if char in {"[", "]"}:
        direction = 1 if char == "[" else -1
        top_arm = np.max(direction * (x[0] - x[y < y[0] + 0.16]))
        bottom_arm = np.max(direction * (x[-1] - x[y > y[-1] - 0.16]))
        if min(top_arm, bottom_arm) < ARM_LENGTH:
            return None
        if (
            min(direction * (x[0] - middle), direction * (x[-1] - middle))
            < ARM_OFFSET
        ):
            return None
    elif not (
        x[0] > middle > x[-1]
        and np.argmin(y) > 0
        and np.argmax(y) < len(y) - 1
    ):
        return None
    return path


def logarithm_shape(char: str, strokes: Sample) -> Vector | None:
    """Check the proportions of a letter in a logarithm.

    Returns:
        The usable pen path or None.

    """
    if len(strokes) != 1 or len(strokes[0]) < MIN_PATH_POINTS:
        return None
    path = np.asarray(strokes[0], dtype=float)[:, :2]
    w, h = np.ptp(path, axis=0)
    if not np.isfinite(path).all() or min(w, h) <= 0:
        return None
    x, y = ((path - path.min(axis=0)) / (w, h)).T
    if not _letter_shape(char, x, y, w / h):
        return None
    return path


def _letter_shape(char: str, x: Vector, y: Vector, aspect: float) -> bool:
    if char == "o":
        # A single pen stroke can still contain two bowls. Require one
        # turn around the centre with a small opening and no stroke
        # through it.
        angle = np.unwrap(np.arctan2(y - 0.5, x - 0.5))
        closure = np.linalg.norm([x[-1] - x[0], y[-1] - y[0]])
        if not (
            MIN_OVAL_ASPECT < aspect < MAX_OVAL_ASPECT
            and closure < OVAL_GAP
            and 1.65 * np.pi < abs(angle[-1] - angle[0]) < 2.4 * np.pi
            and np.abs(np.diff(angle)).sum() < 2.6 * np.pi
            and np.hypot(x - 0.5, y - 0.5).min() > BOWL_RADIUS
        ):
            return False
    elif char == "g":
        if not (
            MIN_G_ASPECT < aspect < MAX_G_ASPECT
            and y[0] < G_TOP
            and y[-1] > G_END
            and x[y > G_TAIL].mean() < x[y < G_TOP].mean()
        ):
            return False
    elif char == "L":
        if y[0] > y[-1]:
            x, y = x[::-1], y[::-1]
        if not (
            MIN_CAPITAL_ASPECT < aspect < MAX_CAPITAL_ASPECT
            and y[0] < CAPITAL_TOP
            and y[-1] > CAPITAL_END
            and x[y < CAPITAL_STEM].max() < CAPITAL_WIDTH
            and x[-1] > CAPITAL_FOOT
        ):
            return False
    elif not (
        MIN_STEM_ASPECT < aspect < MAX_STEM_ASPECT
        and abs(y[-1] - y[0]) > STEM_HEIGHT
    ):
        return False
    return True


def logarithm_glyphs(glyphs: list[Glyph]) -> Iterator[tuple[int, str]]:
    """Locate adjacent Log/log letters on the same MathJax baseline.

    Yields:
        The starting glyph index and spelling of each operator.

    """
    for index, (first, middle_glyph, last) in enumerate(
        zip(glyphs, glyphs[1:], glyphs[2:], strict=False)
    ):
        letters = [first, middle_glyph, last]
        if any(g.get("node") != "mi" or g["c"] == "TEXT" for g in letters):
            continue
        word = "".join(formula.class_of(g["c"]) for g in letters)
        if word not in {"Log", "log"}:
            continue
        stem, body, descender = (g["bbox"] for g in letters)
        height = body[3] - body[1]
        if (
            abs(stem[3] - body[3]) < 0.15 * height
            and abs(descender[1] - body[1]) < 0.15 * height
            and descender[3] > body[3] + 0.20 * height
            and 0 <= body[0] - stem[2] < 0.25 * height
            and 0 <= descender[0] - body[2] < 0.25 * height
        ):
            yield index, word


def fit_neural_sign(path: Vector, box: Box) -> Vector:
    """Fit a sampled sign into its MathJax box.

    Returns:
        A path centered in the available width.

    """
    left, top, right, bottom = np.asarray(box) * formula.LAYOUT_SCALE
    span = np.ptp(path, axis=0)
    width = min(right - left, (bottom - top) * span[0] / span[1])
    center = (left + right) / 2
    return (path - path.min(0)) / span * [width, bottom - top] + [
        center - width / 2,
        top,
    ]


def fit_integral(path: Vector, box: Box, neighbors: list[Glyph]) -> Vector:
    """Reserve clearance for the lower integration limit.

    Returns:
        The adjusted integral path.

    """
    fitted = fit_neural_sign(path, box)
    left, top, right, bottom = np.asarray(box) * formula.LAYOUT_SCALE
    gap = 0.36 * formula.X_HEIGHT
    # MathJax tucks the lower limit underneath a slanted integral. Keep
    # that layout while making room for the sampled pen stroke, which
    # can be upright.
    for neighbor in neighbors:
        x0, y0, _, y1 = np.asarray(neighbor["bbox"]) * formula.LAYOUT_SCALE
        if not (left + gap < x0 < right + gap and y0 > (top + bottom) / 2):
            continue
        near_limit = fitted[
            (fitted[:, 1] >= y0 - gap) & (fitted[:, 1] <= y1 + gap)
        ]
        if len(near_limit) and (edge := near_limit[:, 0].max()) > x0 - gap:
            fitted[:, 0] = left + (fitted[:, 0] - left) * (
                (x0 - gap - left) / (edge - left)
            )
    return fitted


def fit_neural_bar(path: Vector, box: Box) -> Vector:
    """Stretch the bar across the fraction while preserving tilt.

    Returns:
        The fitted fraction stroke.

    """
    left, top, right, bottom = np.asarray(box) * formula.LAYOUT_SCALE
    x, y = path.T
    # Use the model's slope and small changes of direction. On a long
    # fraction or radical the height is limited by the gap between the
    # surrounding terms.
    x = left + (right - left) * np.clip((x - x[0]) / (x[-1] - x[0]), 0, 1)
    y = (y - (y.min() + y.max()) / 2) * min(
        (right - left) / np.ptp(path[:, 0]), 0.86 * (bottom - top) / np.ptp(y)
    )
    return np.column_stack((x, (top + bottom) / 2 + y))


def fit_radical(
    shape: tuple[Vector, Vector], hook_box: Box, bar_box: Box
) -> tuple[Vector, Vector]:
    """Fit the radical hook and rail to their respective boxes.

    Returns:
        The two paths in layout coordinates.

    """
    hook, rail = shape
    left, _, _, bottom = np.asarray(hook_box) * formula.LAYOUT_SCALE
    adjusted_box = list(bar_box)
    hook_width = bar_box[0] * formula.LAYOUT_SCALE - left
    # The first handwritten glyph can extend left of its MathJax box.
    # Shorten the hook inside its slot and extend the rail to meet it.
    adjusted_box[0] -= (
        min(0.38 * formula.X_HEIGHT, 0.20 * hook_width) / formula.LAYOUT_SCALE
    )
    rail = fit_neural_bar(rail, adjusted_box)
    joint_x, joint_y = rail[0]
    x, y = hook.T
    # Keep the two pen segments joined while allowing each to be
    # smoothed on its own: a wide rail should not pull the end of the
    # hook sideways.
    x = joint_x + (x - x[-1]) * (0.95 * (joint_x - left) / (x[-1] - x.min()))
    y = joint_y + (y - y[-1]) * ((bottom - joint_y) / (y.max() - y[-1]))
    return np.column_stack((x, y)), rail


def logarithm_quality(char: str, shape: Vector) -> float:
    """Rank accepted letters by their proportions and closure.

    Returns:
        A score for ordering samples of the same letter.

    """
    if char != "o":
        return 0.0
    path = np.asarray(shape, dtype=float)
    x, y = ((path - path.min(0)) / np.ptp(path, axis=0)).T
    angle = np.unwrap(np.arctan2(y - 0.5, x - 0.5))
    closure = np.hypot(x[-1] - x[0], y[-1] - y[0])
    inner = np.hypot(x - 0.5, y - 0.5).min()
    return float(
        -abs(angle[-1] - angle[0] - 2 * np.pi) / np.pi
        - 2 * closure
        - 3 * max(0.0, 0.34 - inner)
    )


def descender_shape(char: str, strokes: Sample) -> Vector | None:
    """Check the bowl and upright stem of a lowercase q.

    Returns:
        The accepted path or None.

    """
    if char != "q" or len(strokes) != 1 or len(strokes[0]) < Q_POINTS:
        return None
    path = np.asarray(strokes[0], dtype=float)[:, :2]
    w, h = np.ptp(path, axis=0)
    if (
        not np.isfinite(path).all()
        or min(w, h) <= 0
        or not MIN_Q_ASPECT < w / h < MAX_Q_ASPECT
    ):
        return None
    x, y = ((path - path.min(axis=0)) / (w, h)).T
    if y[0] > Q_MIDLINE >= y[-1]:  # drawn stem first
        x, y = x[::-1], y[::-1]
    body = np.flatnonzero(y <= Q_MIDLINE)
    tail = np.flatnonzero(y > Q_MIDLINE)
    if (
        not len(body)
        or len(tail) < MIN_TAIL_POINTS
        or tail[0] < body[-1]
        or y[-1] < TAIL_END
    ):
        return None
    tx, ty = x[tail], y[tail]
    line = np.polyfit(ty, tx, 1)
    if (
        abs(line[0]) > MAX_SLOPE
        or np.ptp(tx) > MAX_DRIFT
        or np.abs(tx - np.polyval(line, ty)).max() > MAX_RESIDUAL
    ):
        return None  # the stem leans, bows or ends in a hook
    bowl = x[y < Q_BOWL_END]
    if np.ptp(bowl) < Q_BOWL_WIDTH or np.median(
        tx
    ) < bowl.min() + 0.45 * np.ptp(bowl):
        return None  # no round bowl over the stem
    return path


@dataclass(frozen=True)
class _MarkContext:
    seed: int
    logs: dict[int, str]
    bars: set[int]
    rng: np.random.Generator


def _symbol_strokes(glyph: Glyph, cls: str, index: int, seed: int) -> Strokes:
    x0, y0, x1, y1 = np.asarray(glyph["bbox"]) * formula.LAYOUT_SCALE
    return [
        [[x0 + x * (x1 - x0), y0 + y * (y1 - y0), 0.5] for x, y in stroke]
        for stroke in varied_strokes(cls, index, glyph["bbox"], seed)
    ]


class HandFormula(formula.FormulaWriter):
    """Render supported signs and record the uncertain ones."""

    _hook: Hook | None = None
    _pen: Marks | None = None
    fallback: list[str]
    unscreened: list[str]
    touch: list[str]
    unmapped = False
    report: Risk

    def variants(
        self, classes: list[str], rng: np.random.Generator | None, groups: int
    ) -> list[Glyph]:
        """Ask the writer for extra candidate glyphs.

        Returns:
            Samples in class order.

        """
        return self._variants(classes, rng, groups)

    @cached_property
    def neural_signs(self) -> dict[str, list[Shape]]:
        """Sample signs from the handwriting model.

        Returns:
            Accepted shapes indexed by symbol.

        """
        pool = {char: [] for char in NEURAL_SIGNS}
        # Separate seed keeps the usual letter and number sampling
        # independent.
        rng = np.random.default_rng(14025)
        for _ in range(3):
            labels = [
                char
                for char, shapes in pool.items()
                if len(shapes) < POOL_SIZE
                for _ in range(32)
            ]
            if not labels:
                break
            for char, sample in zip(
                labels,
                self.glyphs.sample(labels, self.style_row, rng),
                strict=True,
            ):
                shape = neural_shape(char, sample["strokes"])
                if shape is not None:
                    pool[char].append(shape)
        return pool

    def neural_sign(self, char: str, seed: int) -> Shape:
        """Choose a reproducible sample of the requested symbol.

        Returns:
            A pen path or the two parts of a radical.

        Raises:
            ValueError: The model produced no readable sample.

        """
        variants = self.neural_signs[char]
        if not variants:
            msg = (
                f"Scrawler could not draw a readable {char!r} from this "
                "reference"
            )
            raise ValueError(msg)
        return variants[
            int(np.random.default_rng(seed).integers(len(variants)))
        ]

    @cached_property
    def logarithm_letters(self) -> dict[str, list[Vector]]:
        """Collect readable letters for Log and log.

        Returns:
            Accepted samples ranked by shape.

        """
        pool = {char: [] for char in LOGARITHM_LETTERS}
        rng = np.random.default_rng(14025)
        for _ in range(LOG_ROUNDS):
            labels = [
                char
                for char, shapes in pool.items()
                if len(shapes) < LOG_SHAPES
                for _ in range(LOG_BATCH)
            ]
            if not labels:
                break
            for char, sample in zip(
                labels,
                self.glyphs.sample(labels, self.style_row, rng),
                strict=True,
            ):
                shape = logarithm_shape(char, sample["strokes"])
                if shape is not None:
                    pool[char].append((logarithm_quality(char, shape), shape))
        for char, shapes in pool.items():
            shapes.sort(key=lambda item: -item[0])
            pool[char] = [shape for _, shape in shapes[:LOG_SHAPES]]
        return pool

    @cached_property
    def screened_letters(self) -> dict[str, list[Vector]]:
        """Collect lowercase q samples with a straight stem.

        Returns:
            Usable shapes grouped by letter.

        """
        pool = {char: [] for char in SCREENED}
        rng = np.random.default_rng(14025)
        for _ in range(LOG_ROUNDS):
            labels = [
                char
                for char in pool
                if len(pool[char]) < SCREENED[char]
                for _ in range(LOG_BATCH)
            ]
            if not labels:
                break
            for char, sample in zip(
                labels,
                self.glyphs.sample(labels, self.style_row, rng),
                strict=True,
            ):
                shape = descender_shape(char, sample["strokes"])
                if shape is not None:
                    pool[char].append(shape)
        return pool

    def _log_letter(self, char: str, box: Box, seed: int) -> Vector:
        """Fit one logarithm letter to its box.

        Returns:
            A fitted sample or a hand-defined fallback.

        """
        variants = self.logarithm_letters[char]
        if variants:
            return fit_neural_sign(
                variants[
                    int(np.random.default_rng(seed).integers(len(variants)))
                ],
                box,
            )
        self.fallback.append(char)
        return fit_neural_sign(
            np.asarray(FALLBACK_LETTERS[char][0], dtype=float), box
        )

    def _single_sign(self, char: str, seed: int) -> Vector:
        shape = self.neural_sign(char, seed)
        if isinstance(shape, tuple):
            msg = f"Expected a single path for {char!r}"
            raise TypeError(msg)
        return shape

    def _root_paths(
        self, glyph: Glyph, following: Glyph | None, seed: int
    ) -> list[Vector]:
        shape = self.neural_sign("√", seed)
        if not isinstance(shape, tuple):
            msg = "A radical requires both a hook and a bar"
            raise TypeError(msg)
        if (
            following is not None
            and following["c"] == "BAR"
            and following.get("node") in {"msqrt", "mroot"}
        ):
            return list(
                fit_radical(
                    (shape[0], shape[1]), glyph["bbox"], following["bbox"]
                )
            )
        return [fit_neural_sign(np.concatenate(shape), glyph["bbox"])]

    def _mark_paths(
        self,
        glyph: Glyph,
        index: int,
        neighbors: list[Glyph],
        context: _MarkContext,
    ) -> tuple[list[Vector] | None, str]:
        seed = context.seed + index
        code = glyph["c"]
        char = formula.class_of(code) if code not in {"BAR", "TEXT"} else code
        following = neighbors[0] if neighbors else None
        paths, cls = None, char
        if index in context.logs:
            paths = [self._log_letter(char, glyph["bbox"], seed)]
        elif char in SCREENED:
            pool = self.screened_letters[char]
            if pool:
                paths = [
                    fit_neural_sign(
                        pool[
                            int(
                                np.random.default_rng(seed).integers(len(pool))
                            )
                        ],
                        glyph["bbox"],
                    )
                ]
            else:
                self.unscreened.append(char)
        elif char == "√":
            paths = self._root_paths(glyph, following, seed)
            if len(paths) > 1:
                context.bars.add(index + 1)
        elif code == "BAR" and glyph.get("node") == "mfrac":
            paths = [
                fit_neural_bar(self._single_sign(DASH, seed), glyph["bbox"])
            ]
            cls = DASH
        elif char == "∫":
            paths = [
                fit_integral(
                    self._single_sign(char, seed),
                    glyph["bbox"],
                    neighbors,
                )
            ]
        elif char in {"[", "]"}:
            paths = [
                fit_neural_sign(self._single_sign(char, seed), glyph["bbox"])
            ]
        elif char == "/":
            # Drawn here, not by the model, so that the clearance pass
            # sees the slash as a symbol.
            x0, y0, x1, y1 = np.asarray(glyph["bbox"]) * formula.LAYOUT_SCALE
            w = max(x1 - x0, 1e-6)
            paths = [
                polyline(
                    [[x0 + 0.15 * w, y1], [x1 - 0.15 * w, y0]],
                    context.rng,
                    0.015 * formula.X_HEIGHT,
                    10,
                )
            ]
        return paths, cls

    def prepare_marks(
        self, glyphs: list[Glyph], rng: np.random.Generator
    ) -> tuple[list[Glyph], Strokes]:
        """Separate supported pen marks from ordinary glyphs.

        Returns:
            Remaining glyphs and the strokes already drawn.

        """
        ordinary = []
        pen = []
        record = getattr(self, "_pen", None)
        self.fallback = []
        self.unscreened = []
        self.own = (
            set()
        )  # the pen marks that are letters drawn from screened samples
        seed = int(rng.integers(1 << 29))
        consumed_bars = set()
        log_letters = {
            start + offset: char
            for start, word in logarithm_glyphs(glyphs)
            for offset, char in enumerate(word)
        }
        context = _MarkContext(seed, log_letters, consumed_bars, rng)
        for index, glyph in enumerate(glyphs):
            if index in consumed_bars:
                continue
            neighbors = glyphs[index + 1 : index + 4]
            paths, cls = self._mark_paths(glyph, index, neighbors, context)
            if paths is not None:
                strokes = [
                    [[x, y, 0.5] for x, y in path]
                    if len(path[0]) == XY_DIMENSIONS
                    else [list(point) for point in path]
                    for path in paths
                ]
                if record is not None:
                    record.append((len(ordinary), cls, strokes))
                    if index in log_letters or cls in SCREENED:
                        self.own.add(
                            len(record) - 1
                        )  # drawn here, past the model's own pushing
                pen.extend(strokes)
                continue
            if cls not in SIGNS:
                ordinary.append(glyph)
                continue
            strokes = _symbol_strokes(glyph, cls, index, seed)
            if record is not None:
                record.append((len(ordinary), cls, strokes))
            pen.extend(strokes)
        remaining, marks = super()._own_marks(ordinary, rng)
        return remaining, marks + pen

    @override
    def _push_right(self, strokes: list[Vector], placed: list[object]) -> None:
        super()._push_right(strokes, placed)
        if self._hook is not None:
            # Remember the final strokes of this symbol and which picker
            # decision it followed.
            self._hook.append((
                self.guard.serial,
                [t.tolist() for t in strokes],
            ))

    @override
    def _script_factor(self, g: Glyph) -> float:
        # MathJax already gives a superscript its scale of 0.71. The
        # model shrinks a digit in it once more, to half a digit: too
        # small to read on the page.
        factor = float(super()._script_factor(g))
        return SCRIPT_DIGIT if isclose(factor, SCRIPT_SCALE) else factor

    def _tidy(
        self, strokes: Strokes, glyphs: list[Glyph], pen: Marks, hook: Hook
    ) -> tuple[Strokes, Strokes]:
        """Adjust symbol clearance without changing drawing order.

        Returns:
            The composed strokes and the separate pen marks.

        """
        self.shifted = []
        try:
            cells = cells_of(
                partition(strokes, hook),
                glyphs,
                pen,
                lambda g: not isclose(self._script_factor(g), 1.0),
                self.own,
            )
            self.touch = clearance(cells, formula.X_HEIGHT)
        except LookupError:
            self.touch, self.unmapped = [], True
            return strokes, [s for _, _, group in pen for s in group]
        self.shifted = [
            f"{cell.cls} {cell.moved / formula.X_HEIGHT:.2f}"
            for cell in cells
            if cell.own and cell.moved > FAR * formula.X_HEIGHT
        ]
        return (
            [s for cell in cells if cell.seq >= 0 for s in cell.strokes],
            [
                s
                for cell in sorted(
                    (c for c in cells if c.seq < 0), key=lambda c: -c.seq
                )
                for s in cell.strokes
            ],
        )

    def _report(self) -> Risk:
        """Collect unresolved legibility issues.

        Returns:
            Warnings grouped by cause.

        """
        report: Risk = {}
        forced = [
            cls
            for cls, margin, state in self.guard.events
            if state == "forced"
        ]
        weak = [
            f"{cls} {margin:.2f}"
            for cls, margin, state in self.guard.events
            if state == "weak"
        ]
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

    def _compose_glyphs(
        self, glyphs: list[Glyph], rng: np.random.Generator
    ) -> Composition:
        return cast("Composition", self._compose_layout(glyphs, rng))

    @override
    def compose(
        self, tex: str, rng: np.random.Generator
    ) -> tuple[Strokes, list[str]]:
        """Compose a formula and record its legibility warnings.

        Returns:
            Strokes in drawing order and missing characters.

        Raises:
            RuntimeError: MathJax rejected the formula.

        """
        parsed = formula.layout([tex])[0]
        if not parsed or not parsed["ok"]:
            msg = f"Invalid formula: {tex}"
            raise RuntimeError(msg)
        if "_picker" not in vars(self):
            glyphs, marks = self.prepare_marks(parsed["glyphs"], rng)
            strokes, missing = self._compose_glyphs(glyphs, rng)
            return strokes + marks, missing
        picker = self.picker
        self.guard = Guard(picker, self, rng)
        self._picker = self.guard
        self._hook, self._pen = [], []
        try:
            glyphs, marks = self.prepare_marks(parsed["glyphs"], rng)
            strokes, missing = self._compose_glyphs(glyphs, rng)
        finally:
            self._picker = picker
        hook, pen = self._hook, self._pen
        self._hook = self._pen = None
        self.touch, self.unmapped, self.shifted = [], False, []
        if hook and not missing:
            written, drawn = self._tidy(strokes, glyphs, pen, hook)
            count = sum(len(group) for _, _, group in pen)
            strokes = written + marks[: len(marks) - count] + drawn
        else:
            strokes += marks
        self.report = self._report()
        return strokes, missing


def make_ink(strokes: list[Vector], scale: float) -> Entry:
    """Convert sampled points into a cached SVG path.

    Returns:
        Stroke dimensions, baseline and vector path.

    """
    points = np.concatenate(strokes)
    padding = 1.0 / scale
    origin = points.min(0) - padding
    width, height = (points.max(0) + padding - origin) * scale
    paths = []
    for stroke in strokes:
        coords = smooth((stroke - origin) * scale, enabled=True)

        def loc(point: Vector) -> str:
            return f"{point[0]:.3f} {point[1]:.3f}"

        path = f"M {loc(coords[0])}"
        path += "".join(
            f" C {loc(a)} {loc(b)} {loc(c)}" for _, a, b, c in bezier(coords)
        )
        paths.append(path if len(coords) > 1 else path + " l 0.05 0")
    return {
        "width": float(width),
        "height": float(height),
        "baseline": float(-origin[1] * scale),
        "path": " ".join(paths),
    }


def doubt_of(report: Risk) -> int:
    """Weight the outstanding risks of a formula sample.

    Returns:
        A penalty where zero indicates no concerns.

    """
    total = 0
    for key, value in report.items():
        if key == "weak" and isinstance(value, list):
            total += sum(
                0 if note.split(" ")[0] in HARMLESS else DOUBT["weak"]
                for note in value
            )
        else:
            total += DOUBT.get(key, 1) * (
                len(value) if isinstance(value, list) else 1
            )
    return total


def write_formula(writer: HandFormula, text: str, seed: int) -> Entry:
    """Retry uncertain formulas and keep the clearest sample.

    Returns:
        A cache entry with paths and remaining risks.

    Raises:
        ValueError: The model could not render a complete formula.

    """
    best = None
    for attempt in range(FORMULA_ATTEMPTS):
        raw, missing = writer.compose(
            text, np.random.default_rng(seed + attempt * 1_000_003)
        )
        if not raw or missing:
            msg = f"Missing mathematical symbols {missing} in {text!r}"
            raise ValueError(msg)
        report = writer.report
        doubt = doubt_of(report)
        if best is None or doubt < best[0]:
            best = (doubt, raw, report, attempt)
        if not doubt:
            break
    if best is None:
        msg = "No formula samples available"
        raise ValueError(msg)
    doubt, raw, report, attempt = best
    result = make_ink(
        [np.asarray(stroke)[:, :2] for stroke in raw],
        18 / (1000 * formula.LAYOUT_SCALE),
    )
    if report:
        result["risk"] = report
    if attempt:
        result["drawn again"] = attempt
        report = dict(report, **{"drawn again": attempt})
    if report:
        write_line(f"   risk {report}")
    return result


def misread(text: str, guess: str) -> bool:
    """Compare alphanumeric text after normalizing lookalikes.

    Returns:
        Whether the recognized text differs.

    """

    def plain(s: str) -> str:
        return (
            ""
            .join(ch for ch in s if ch.isalnum())
            .translate(LOOK_ALIKE)
            .lower()
        )

    return plain(text) != plain(guess)


@dataclass(frozen=True)
class _TextSample:
    line: NDArray[np.float32]
    error_rate: float
    similarity: float

    @property
    def rank(self) -> tuple[float, float]:
        return self.error_rate, -self.similarity


def _text_samples(
    model: SiteModel, reference: Entry, text: str, seed: int
) -> list[_TextSample]:
    batch = model.write(text, reference, attempts=4, seed=seed)
    lines, errors, similarities = batch["lines"], batch["cer"], batch["cos"]
    if not (
        isinstance(lines, list)
        and isinstance(errors, np.ndarray)
        and isinstance(similarities, np.ndarray)
    ):
        msg = "Expected handwriting lines and per-line scores"
        raise TypeError(msg)
    return [
        _TextSample(np.asarray(line), float(error), float(similarity))
        for line, error, similarity in zip(
            lines, errors, similarities, strict=True
        )
    ]


def write_text(
    model: SiteModel, reference: Entry, text: str, seed: int
) -> Entry:
    """Rank text samples by recognition and style similarity.

    Returns:
        A stroke entry including its recognized transcription.

    Raises:
        ValueError: The reference model cannot write the input text.

    """
    if model.clean(text) != text:
        msg = (
            f"Unsupported handwriting characters in {text!r}: "
            f"{set(text) - set(model.stoi)}"
        )
        raise ValueError(msg)
    choices = _text_samples(model, reference, text, seed)
    best = min(choices, key=lambda sample: sample.rank)
    for retry in range(TEXT_RETRIES):
        if not misread(text, model.read(best.line)):
            break
        choices.extend(_text_samples(model, reference, text, seed + retry + 1))
        best = min(choices, key=lambda sample: sample.rank)
    line = best.line
    height, baseline = x_height(line)
    strokes = [stroke - [0, baseline] for stroke in to_strokes(line)]
    result = make_ink(strokes, 18 * formula.X_HEIGHT_EM / height)
    guess = model.read(line)
    result.update(
        cer=best.error_rate, guess=guess, misread=misread(text, guess)
    )
    return result


def rejected_items(
    work: Path, items: CacheItems, *, fresh: bool
) -> list[Retry]:
    """Consume rejected.json and archive it for this generation.

    Returns:
        Cache keys and reroll counts to regenerate.

    Raises:
        ValueError: A rejection names an unknown variant.

    """
    path = work / "rejected.json"
    if not path.exists():
        return []
    entries = json.loads(path.read_text(encoding="utf-8-sig"))
    redo: list[Retry] = []
    for entry in entries:
        if fresh:
            write_line(
                f"Cache rebuilt, drawn anew anyway: {entry['kind']} "
                f"{entry['text'][:60]!r}"
            )
            continue
        variants = items[entry["kind"]].get(entry["text"])
        index = entry.get("variant", 0)
        if variants is None or not 0 <= index < len(variants):
            msg = (
                f"rejected.json: the cache has no variant {index} of "
                f"{entry['kind']} {entry['text']!r}"
            )
            raise ValueError(msg)
        redo.append((
            entry["kind"],
            entry["text"],
            index,
            variants[index].reroll + 1,
        ))
    path.replace(
        work
        / f"rejected-applied-{sha256(path.read_bytes()).hexdigest()[:8]}.json"
    )
    return redo


def seed_of(kind: PartKind, text: str, variant: int, reroll: int = 0) -> int:
    """Derive a stable seed from a fragment, variant and retry.

    Returns:
        A 32-bit seed for one handwriting sample.

    """
    key = f"{kind}:{text}:{variant}" + (f":{reroll}" if reroll else "")
    return int.from_bytes(sha256(key.encode()).digest()[:4], "little")


def main() -> None:
    """Generate missing variants and save the updated stroke cache."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, nargs="+")
    cli.add_argument("--ref", type=Path, required=True)
    cli.add_argument("--ref-text", type=Path, required=True)
    args = cli.parse_args()
    sources = resolve_sources(args.source)
    document = parse_sources(sources)
    fingerprint = sha256(
        Path(__file__).read_bytes()
        + Path(__file__).with_name("legibility.py").read_bytes()
        + args.ref.read_bytes()
        + args.ref_text.read_bytes()
    ).hexdigest()
    work = sources[0].parent
    cache_path = work / "ink-cache.json"
    cache, fresh = resume_cache(cache_path, fingerprint)
    items = cache.items
    todo = [
        (kind, text, count)
        for (kind, text), count in document.ink_requests().items()
        if len(items[kind].get(text, [])) < count
    ]
    redo = rejected_items(work, items, fresh=fresh)
    if not todo and not redo:
        write_line("Using cached handwriting")
        return

    _generate(args, cache_path, cache, todo, redo)


def _generate(
    args: argparse.Namespace,
    cache_path: Path,
    cache: InkCache,
    todo: list[Request],
    redo: list[Retry],
) -> None:
    items = cache.items
    sample = np.load(args.ref).astype(np.float32)
    kinds = {kind for kind, _, _ in todo} | {kind for kind, *_ in redo}
    site = SiteModel() if "text" in kinds else None
    reference = (
        site.reference(
            sample, args.ref_text.read_text(encoding="utf-8-sig").strip()
        )
        if site
        else None
    )
    writer = (
        HandFormula(
            TextModel(), sample, style_vector(load_style_net(), sample)
        )
        if "math" in kinds
        else None
    )

    unchecked = set()

    def generate(kind: PartKind, text: str, seed: int) -> Entry:
        if kind == "text" and site is not None and reference is not None:
            return write_text(site, reference, text, seed)
        if writer is None:
            msg = "Formula model was not loaded"
            raise RuntimeError(msg)
        result = write_formula(writer, text, seed)
        unchecked.update(writer.guard.unscored)
        return result

    _write_requests(cache, cache_path, todo, redo, generate)
    _summary(items, unchecked)


def _write_requests(
    cache: InkCache,
    cache_path: Path,
    todo: list[Request],
    redo: list[Retry],
    generate: Callable[[PartKind, str, int], Entry],
) -> None:
    items = cache.items
    for i, (kind, text, count) in enumerate(todo, 1):
        variants = items[kind].get(text, [])
        for variant in range(len(variants), count):
            variants.append(
                InkVariant.model_validate(
                    generate(kind, text, seed_of(kind, text, variant))
                )
            )
        items[kind][text] = variants
        write_line(f"{i}/{len(todo)} {kind}: {text[:68]}")
        save_cache(cache_path, cache)
    for kind, text, variant, reroll in redo:
        result = generate(kind, text, seed_of(kind, text, variant, reroll))
        result["reroll"] = reroll
        items[kind][text][variant] = InkVariant.model_validate(result)
        write_line(
            (
                f"Drawn again {kind}: {text[:68]} (variant {variant}, "
                f"reroll {reroll})"
            ),
        )
        save_cache(cache_path, cache)


def _summary(items: CacheItems, unchecked: set[str]) -> None:
    doubtful = sum(
        1
        for variants in items["math"].values()
        for item in variants
        if item.risk
    )
    misreads = sum(
        1
        for variants in items["text"].values()
        for item in variants
        if item.misread is True
    )
    write_line(
        f"Handwriting: {sum(map(len, items['math'].values()))} formulas, "
        f"{sum(map(len, items['text'].values()))} text fragments; "
        f"{doubtful} formulas and {misreads} text fragments to look at on "
        "the review sheet."
    )
    if unchecked:
        write_line(
            "Symbols the classifier does not check: "
            f"{' '.join(sorted(unchecked))}"
        )


if __name__ == "__main__":
    main()
