"""Check the geometry of sampled symbols.

Copyright 2026 Scrawler MCP contributors.
"""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scrawler_mcp.render.ink import (
    HandFormula,
    Vector,
    fit_integral,
    fit_neural_bar,
    fit_neural_sign,
    fit_radical,
    formula,
    logarithm_glyphs,
    logarithm_shape,
    neural_shape,
)
from tests.checks import close, equal, present, require

# Simulated model samples with pen points in their original proportions.
MIN_FORMULA_MARKS = 6
MIN_SIGN_STROKES = 4
BAR_TOP = -5
BAR_BOTTOM = 2.5
ROOT_PATH = [
    [0, 0.48],
    [0.08, 0.55],
    [0.16, 0.7],
    [0.25, 0.92],
    [0.31, 0.75],
    [0.40, 0.40],
    [0.56, 0.09],
    [0.7, 0.07],
    [0.8, 0.055],
    [0.9, 0.06],
    [1, 0.07],
]
DASH_PATH = [
    [0, 0.03],
    [0.15, 0.02],
    [0.41, 0.04],
    [0.6, 0.05],
    [0.8, 0.01],
    [1, 0.02],
]


def _path(char: str, points: list[list[float]]) -> Vector:
    path = present(neural_shape(char, [points]))
    if isinstance(path, tuple):
        msg = "Expected a single sign path"
        raise TypeError(msg)
    return path


def _radical(extra: list[list[float]]) -> tuple[Vector, Vector]:
    shape = neural_shape("√", [extra, ROOT_PATH])
    if not isinstance(shape, tuple):
        msg = "Expected a hook and a bar"
        raise TypeError(msg)
    return shape[0], shape[1]


class InkShapeTests(unittest.TestCase):
    """Exercise shape selection with synthetic pen samples."""

    @staticmethod
    def test_logarithm_o_rejects_a_single_stroke_with_two_bowls() -> None:
        """Reject a double loop as the letter o."""
        angle = np.linspace(0, 2 * np.pi, 30)
        oval = np.column_stack((np.cos(angle), np.sin(angle)))
        double = np.vstack((oval, oval[::-1] + np.array([1.8, 0])))
        np.testing.assert_array_equal(logarithm_shape("o", [oval]), oval)
        require(logarithm_shape("o", [double]) is None)

    @staticmethod
    def test_logarithms_keep_case_and_other_glyphs() -> None:
        """Preserve operator case and unrelated MathJax positions."""
        tex = (
            r"\frac{Log(z-1)+\log(z+1)}{z^2+1}+\operatorname{Log}^2 "
            r"z+\frac{Lo}{g}"
        )
        glyphs = present(formula.layout([tex])[0])["glyphs"]
        groups = list(logarithm_glyphs(glyphs))
        equal([word for _, word in groups], ["Log", "log", "Log"])
        writer = HandFormula.__new__(HandFormula)
        path = np.asarray([[0, 0], [0.25, 0.5], [0.50, 1]])
        writer.logarithm_letters = {char: [path] for char in "Llog"}
        writer.screened_letters = {
            "q": []
        }  # nothing screened: the letter goes to the glyph model
        with (
            patch.object(
                formula.FormulaWriter,
                "_own_marks",
                side_effect=lambda glyphs, _: (glyphs, []),
            ),
            patch.object(
                writer,
                "neural_sign",
                return_value=neural_shape("\N{EN DASH}", [DASH_PATH]),
            ),
            patch(
                "scrawler_mcp.render.ink.fit_neural_sign",
                wraps=fit_neural_sign,
            ) as fit,
        ):
            ordinary, marks = writer.prepare_marks(
                glyphs, np.random.default_rng(42)
            )
        replaced = {
            start + offset
            for start, word in groups
            for offset in range(len(word))
        }
        equal(
            [call.args[1] for call in fit.call_args_list],
            [glyphs[i]["bbox"] for i in sorted(replaced)],
        )
        require(all(glyphs[i] not in ordinary for i in replaced))
        require(
            all(glyph in ordinary for glyph in glyphs if glyph["c"] == "1D467")
        )
        require(len(marks) >= len(replaced))

    @staticmethod
    def test_keep_mathjax_positions_with_custom_marks() -> None:
        """Keep pen marks and model glyphs in their slots."""
        tex = r"\int_0^2\left[\frac{\sqrt{x(2-x)}}{x+3}\right]dx"
        layout = present(formula.layout([tex])[0])["glyphs"]
        integral = [
            [0.4, 0.11],
            [0.41, 0.035],
            [0.34, 0],
            [0.28, 0.17],
            [0.25, 0.54],
            [0.19, 0.87],
            [0.12, 1],
            [0.02, 0.98],
            [0, 0.92],
        ]
        bracket = np.asarray([
            [0.26, 0],
            [0.09, 0.01],
            [0.01, 0.06],
            [0, 0.55],
            [0.015, 0.96],
            [0.27, 1],
        ])
        samples = {
            "∫": integral,
            "√": ROOT_PATH,
            "[": bracket,
            "]": bracket * [-1, 1],
            "\N{EN DASH}": DASH_PATH,
        }
        writer = HandFormula.__new__(HandFormula)
        writer.neural_signs = {
            char: [present(neural_shape(char, [path]))]
            for char, path in samples.items()
        }
        with (
            patch.object(
                formula.FormulaWriter,
                "_own_marks",
                side_effect=lambda glyphs, _: (glyphs, []),
            ),
            patch.object(
                writer, "neural_sign", wraps=writer.neural_sign
            ) as sample,
            patch.object(
                writer, "_compose_layout", return_value=([], [])
            ) as compose,
        ):
            marks, missing = writer.compose(tex, np.random.default_rng(42))

        equal(missing, [])
        equal(
            Counter([call.args[0] for call in sample.call_args_list]),
            Counter(samples.keys()),
        )
        require(len(marks) >= MIN_FORMULA_MARKS)
        ordinary = compose.call_args.args[0]
        required = {"0", "2", "3", "x", "d"}
        for glyph in layout:
            if formula.class_of(glyph["c"]) in required:
                require(glyph in ordinary)
        require(
            required <= {formula.class_of(glyph["c"]) for glyph in ordinary}
        )

    def test_formula_of_drawn_signs_only_keeps_its_strokes(self) -> None:
        """Retain the strokes of a formula made entirely of signs."""
        writer = HandFormula.__new__(HandFormula)
        self.enterContext(
            patch.object(writer, "_picker", SimpleNamespace(), create=True)
        )  # never asked: no symbol goes through the glyph composer
        with patch.object(
            formula.FormulaWriter,
            "_own_marks",
            side_effect=lambda glyphs, _rng: (glyphs, []),
        ):
            strokes, missing = writer.compose(
                r"\pm1", np.random.default_rng(42)
            )  # two drawn signs, no model glyph
            equal(missing, [])
            require(len(strokes) >= MIN_SIGN_STROKES)
            equal(writer.report, {})

    @staticmethod
    def test_integral_fitting_preserves_shape_and_slot() -> None:
        """Keep the integral inside its box without distortion."""
        path = [
            [0.4, 0.11],
            [0.41, 0.035],
            [0.34, 0],
            [0.28, 0.17],
            [0.25, 0.54],
            [0.19, 0.87],
            [0.12, 1],
            [0.02, 0.98],
            [0, 0.92],
        ]
        box = [55, -1361, 944, 861]
        sample = _path("∫", path)
        fitted = fit_neural_sign(sample, box)

        def normalized(points: np.ndarray) -> np.ndarray:
            return (points - points.min(0)) / np.ptp(points, axis=0)

        np.testing.assert_allclose(normalized(fitted), normalized(sample))
        require(
            np.all(fitted.min(0) >= np.array(box[:2]) * formula.LAYOUT_SCALE)
        )
        require(
            np.all(fitted.max(0) <= np.array(box[2:]) * formula.LAYOUT_SCALE)
        )

    @staticmethod
    def test_upright_integral_leaves_clearance_at_the_lower_limit() -> None:
        """Leave room for the lower integration limit."""
        path = np.array([
            [0.4, 0.11],
            [0.41, 0.035],
            [0.34, 0],
            [0.35, 0.17],
            [0.34, 0.54],
            [0.34, 0.84],
            [0.25, 0.97],
            [0.02, 1],
            [0, 0.92],
        ])
        box = [55, -1361, 944, 861]
        limit = {"bbox": [616.6, 425.5, 914.2, 912]}
        fitted = fit_integral(path, box, [limit])
        left, top = np.asarray(limit["bbox"][:2]) * formula.LAYOUT_SCALE
        gap = 0.36 * formula.X_HEIGHT
        near_limit = fitted[fitted[:, 1] >= top - gap, 0]
        require(near_limit.max() <= left - gap + 1e-10)
        np.testing.assert_array_equal(
            fitted[:, 1], fit_neural_sign(path, box)[:, 1]
        )

    @staticmethod
    def test_exclude_spurious_radicand_from_stroke() -> None:
        """Discard training strokes inside the radical."""
        extra = [
            [0.6, 0.3],
            [0.62, 0.31],
            [0.63, 0.34],
            [0.64, 0.48],
            [0.65, 0.67],
        ]
        shape = _radical(extra)
        hook, rail = fit_radical(
            shape, [72, -830.8, 853, 169.2], [853, -830.8, 1425, -770.8]
        )
        np.testing.assert_allclose(hook[-1], rail[0])
        require(rail[0, 0] < 853 * formula.LAYOUT_SCALE)
        close(rail[-1, 0], 1425 * formula.LAYOUT_SCALE)
        equal(len(hook) + len(rail), len(ROOT_PATH) + 1)
        require(hook[:, 1].max() > hook[0, 1])
        require(hook[0, 1] > hook[-1, 1])

    @staticmethod
    def test_nested_and_indexed_roots_keep_index_and_radicand() -> None:
        """Keep the index and content of nested roots."""
        result = present(formula.layout([r"\sqrt[3]{x\sqrt{y}}"])[0])
        require(result and result["ok"])
        glyphs = result["glyphs"]
        writer = HandFormula.__new__(HandFormula)
        with (
            patch.object(
                formula.FormulaWriter,
                "_own_marks",
                side_effect=lambda glyphs, _: (glyphs, []),
            ),
            patch.object(
                writer,
                "neural_sign",
                return_value=neural_shape("√", [ROOT_PATH]),
            ),
        ):
            ordinary, marks = writer.prepare_marks(
                glyphs, np.random.default_rng(42)
            )
        equal(len(marks), 4)
        equal(ordinary, [g for g in glyphs if g["c"] not in {"221A", "BAR"}])
        require("33" in [g["c"] for g in ordinary])

    @staticmethod
    def test_bracket_requires_both_arms() -> None:
        """Require a top and bottom arm on brackets."""
        opening = [
            [0.26, 0],
            [0.09, 0.01],
            [0.01, 0.06],
            [0, 0.55],
            [0.015, 0.96],
            [0.27, 1],
        ]
        np.testing.assert_array_equal(neural_shape("[", [opening]), opening)
        require(neural_shape("[", [opening[:-1]]) is None)
        closing = np.asarray(opening) * [-1, 1]
        np.testing.assert_array_equal(neural_shape("]", [closing]), closing)

    @staticmethod
    def test_preserve_fraction_width_and_unevenness() -> None:
        """Preserve the sampled curve across the fraction width."""
        dash = _path("\N{EN DASH}", DASH_PATH)
        stroke = fit_neural_bar(dash, [0, -50, 1800, 25])
        np.testing.assert_allclose(stroke[[0, -1], 0], (0, 180))
        require(
            np.all((stroke[:, 1] >= BAR_TOP) & (stroke[:, 1] <= BAR_BOTTOM))
        )
        require(np.ptp(stroke[:, 1]) > 0)
        np.testing.assert_allclose(
            (stroke[:, 1] - stroke[:, 1].min()) / np.ptp(stroke[:, 1]),
            (dash[:, 1] - dash[:, 1].min()) / np.ptp(dash[:, 1]),
        )


if __name__ == "__main__":
    unittest.main()
