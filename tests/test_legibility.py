"""Check glyph selection, spacing and recognition.

Copyright 2026 Scrawler MCP contributors.
"""

import unittest
from unittest.mock import patch

import numpy as np

from scrawler_mcp.render.ink import (
    FALLBACK_LETTERS,
    descender_shape,
    logarithm_quality,
    misread,
)
from scrawler_mcp.render.legibility import (
    BAR_GAP,
    LETTER_CAP,
    LETTER_GAP,
    SLASH_GAP,
    TOUCH_GAP,
    WORD_GAP,
    Cell,
    Guard,
    cells_of,
    clearance,
    clusters,
    partition,
    required,
)
from tests.checks import close, equal, raises, require

XH = 45.0
type Strokes = list[list[list[float]]]


def point(x: float, y: float) -> list[float]:
    """Make a sample with fixed pressure.

    Returns:
        A three-coordinate pen point.

    """
    return [float(x), float(y), 0.5]


def word(x: float) -> Strokes:
    """Make a pair of adjacent strokes.

    Returns:
        A two-letter sample.

    """
    return [
        [point(x, 0), point(x + 6, 0)],
        [point(x + 8, 0), point(x + 14, 0)],
    ]


def glyph(
    char: str, box: tuple[int, int, int, int] = (0, 0, 500, 500)
) -> dict[str, object]:
    """Build a MathJax identifier from a letter.

    Returns:
        A glyph record with a bounding box.

    """
    return {"c": format(ord(char), "04X"), "bbox": list(box), "node": "mi"}


def cell(strokes: Strokes, cls: str, pos: float, *, own: bool = False) -> Cell:
    """Measure one formula symbol.

    Returns:
        The cell with its stroke boundaries.

    """
    return Cell(strokes, cls, pos=pos, own=own).measure(0.08 * XH)


def the_q(x: float = 12) -> Strokes:
    """Draw a q with a straight stem.

    Returns:
        A lowercase letter sample.

    """
    return [
        [
            point(x, -18),
            point(x + 8, -18),
            point(x + 8, 25),
            point(x + 4, 25),
            point(x + 4, -12),
        ]
    ]


def letter_t() -> Strokes:
    """Draw a t with a wide crossbar.

    Returns:
        Two intersecting strokes.

    """
    return [[point(0, 0), point(30, 0)], [point(15, 0), point(15, 40)]]


def slash(x: float) -> Strokes:
    """Draw a slash crossing the baseline.

    Returns:
        A single diagonal stroke.

    """
    return [[point(x, 50), point(x + 24, -10)]]


def bar(x0: float = 0, x1: float = 200) -> Strokes:
    """Draw a fraction rule.

    Returns:
        A horizontal sample at the x-height.

    """
    return [[point(x, XH) for x in np.linspace(x0, x1, 12)]]


class ClearanceTests(unittest.TestCase):
    """Measure spacing between neighboring marks."""

    @staticmethod
    def test_slash_moves_off_the_letter_before_it_with_all_its_points() -> (
        None
    ):
        """Move all slash points without changing its slope."""
        cells = [Cell(letter_t(), "t", pos=0), Cell(slash(10), "/", pos=0.75)]
        equal(clearance(cells, XH), [])
        equal(
            [p[0] for p in cells[0].strokes[0]], [0.0, 30.0]
        )  # the letter stays
        moved = [p[0] for p in cells[1].strokes[0]]
        close(moved[1] - moved[0], 24.0)  # the slash keeps its slope
        require(moved[0] > 10.0 + SLASH_GAP * XH)
        again = [
            Cell(letter_t(), "t", pos=0),
            Cell(
                [[point(x, y) for x, y, _ in s] for s in cells[1].strokes],
                "/",
                pos=0.75,
            ),
        ]
        equal(clearance(again, XH), [])  # and now there is room

    @staticmethod
    def test_slash_that_is_clear_is_left_alone() -> None:
        """Keep a slash in place when clearance is sufficient."""
        cells = [Cell(letter_t(), "t", pos=0), Cell(slash(40), "/", pos=0.75)]
        equal(clearance(cells, XH), [])
        equal(cells[1].strokes[0][0][0], 40.0)

    @staticmethod
    def test_ordinary_neighbours_are_not_spaced_out() -> None:
        """Preserve ordinary spacing chosen by the composer."""
        a = cell([[point(0, 0), point(20, 0)]], "a", pos=0)
        b = cell([[point(18, 0), point(38, 0)]], "b", pos=1)
        equal(required(a, b, XH), 0.0)
        equal(clearance([a, b], XH), [])
        equal(b.strokes[0][0][0], 18.0)

    def test_symbol_after_a_fraction_bar_gets_room_but_a_bracket_does_not(
        self,
    ) -> None:
        """Leave room after a fraction except for adjacent brackets."""
        rule = cell(bar(), "\N{EN DASH}", pos=0)
        for name, cls, strokes, expected in (
            ("dx", "d", [[point(203, 10), point(203, 44)]], BAR_GAP * XH - 3),
            ("far", "d", [[point(215, 10), point(215, 44)]], 0.0),
            ("numerator", "x", [[point(10, -10), point(10, -2)]], 0.0),
            (
                "bracket",
                ")",
                [[point(202, -30), point(206, 0), point(202, 60)]],
                0.0,
            ),
        ):
            with self.subTest(name):
                other = cell(strokes, cls, pos=1)
                close(required(rule, other, XH), expected)
                before = cell(strokes, cls, pos=0)
                equal(
                    required(
                        before, cell(bar(100, 300), "\N{EN DASH}", pos=1), XH
                    ),
                    0.0,
                )

    @staticmethod
    def test_screened_letter_clears_its_neighbour() -> None:
        """Keep screened letters clear of preceding glyphs."""
        two = cell([[point(0, 0), point(8, -20), point(16, 0)]], "2", pos=0)
        q = cell(the_q(), "q", pos=0.5, own=True)
        require(required(two, q, XH) > 0.0)
        cells = [two, q]
        equal(clearance(cells, XH), [])
        equal(required(cells[0], cells[1], XH), 0.0)  # now there is room
        close(cells[1].x0 - 16.0, LETTER_GAP * XH)
        equal(
            [p[0] for p in cells[0].strokes[0]], [0.0, 8.0, 16.0]
        )  # the digit did not

    @staticmethod
    def test_the_models_own_letters_of_the_same_kind_are_left_alone() -> None:
        """Keep spacing for letters sampled by the model itself."""
        f = cell([[point(0, -30), point(0, 20), point(10, -30)]], "f", pos=0)
        g = cell([[point(8, -18), point(16, -18), point(16, 25)]], "g", pos=1)
        equal(required(f, g, XH), 0.0)
        equal(clearance([f, g], XH), [])
        equal(g.strokes[0][0][0], 8.0)

    @staticmethod
    def test_what_follows_the_letter_in_the_list_does_not_push_it() -> None:
        """Ignore later glyphs when placing the current one."""
        stop = cell([[point(22, 20), point(23, 21)]], "", pos=0.5)
        q = cell(the_q(10), "q", pos=0.75, own=True)
        equal(clearance([stop, q], XH), [])
        equal(
            [p[0] for p in q.strokes[0]], [10.0, 18.0, 18.0, 14.0, 14.0]
        )  # the letter stays
        equal(stop.moved, 0.0)
        before = cell(
            [[point(4, 20), point(5, 21)]], "", pos=0.5
        )  # the same dot before the letter does count
        require(required(before, q, XH) > 0.0)

    @staticmethod
    def test_a_moved_letter_is_followed_by_what_it_crowds() -> None:
        """Move crowded neighbors along with the shifted letter."""
        two = cell([[point(0, 0), point(8, -20), point(16, 0)]], "2", pos=0)
        q = cell(the_q(), "q", pos=0.5, own=True)
        bracket = cell(
            [[point(21, -30), point(25, 0), point(21, 60)]], ")", pos=1
        )
        x = cell(
            [[point(27, -18), point(36, 0)], [point(36, -18), point(27, 0)]],
            "x",
            pos=2,
        )
        cells = [two, q, bracket, x]
        equal(clearance(cells, XH), [])
        close(q.x0 - 16.0, LETTER_GAP * XH)
        close(bracket.x0 - q.x1, TOUCH_GAP * XH)
        close(x.x0 - bracket.x1, LETTER_GAP * XH)
        require(all(c.pushed for c in cells[1:]))
        require(not two.pushed)

    @staticmethod
    def test_a_letter_that_keeps_its_room_leaves_its_neighbours_alone() -> (
        None
    ):
        """Preserve the neighbors of a letter with sufficient room."""
        two = cell([[point(0, 0), point(8, -20), point(16, 0)]], "2", pos=0)
        q = cell(the_q(40), "q", pos=0.5, own=True)
        bracket = cell(
            [[point(50, -30), point(54, 0), point(50, 60)]], ")", pos=1
        )  # hugs the q, as the model's brackets do
        cells = [two, q, bracket]
        equal(clearance(cells, XH), [])
        equal([c.moved for c in cells], [0.0, 0.0, 0.0])
        equal(q.strokes[0][0][0], 40.0)

    @staticmethod
    def test_allow_tight_brackets_but_clear_other_ink() -> None:
        """Allow a close bracket while protecting preceding ink."""
        bracket = cell(
            [[point(0, -30), point(4, 0), point(0, 60)]], "(", pos=0
        )
        q = cell(
            the_q(2), "q", pos=0.5, own=True
        )  # the bracket reaches into the letter
        equal(clearance([bracket, q], XH), [])
        equal(q.strokes[0][0][0], 2.0)
        wide = cell(
            [[point(0, 0), point(40, 0)]], "i", pos=0
        )  # far over the letter: more than the 0.8 of a slash
        q = cell(the_q(10), "q", pos=0.5, own=True)
        equal(clearance([wide, q], XH), [])
        close(q.x0 - 40.0, LETTER_GAP * XH)
        close(q.moved, 45.75)
        over = cell(
            [[point(0, 0), point(100, 0)]], "i", pos=0
        )  # further than the model would ever push
        q = cell(the_q(10), "q", pos=0.5, own=True)
        equal(clearance([over, q], XH), ["touch i->q"])
        close(q.moved, LETTER_CAP * XH)

    @staticmethod
    def test_a_moved_slash_does_not_push_what_follows_it() -> None:
        """Limit slash adjustment to the slash itself."""
        t = Cell(letter_t(), "t", pos=0)
        slash_cell = Cell(slash(10), "/", pos=0.75)
        two = Cell(
            [[point(41, 20), point(45, -5), point(49, 20)]], "2", pos=1
        )  # clear of the slash, within 0.35 of its end
        equal(clearance([t, slash_cell, two], XH), [])
        require(slash_cell.moved > 0.0)
        require(not slash_cell.pushed)
        equal(two.moved, 0.0)

    @staticmethod
    def test_words_and_dots_between_symbols_are_cells_of_their_own() -> None:
        """Separate words and dots from neighboring symbols."""
        equal(
            [len(c) for c in clusters(word(0) + word(100), WORD_GAP * XH)],
            [2, 2],
        )
        equal(
            [len(c) for c in clusters(word(0) + word(20), WORD_GAP * XH)], [4]
        )  # one word, written wide
        equal(clusters([[], [point(1, 0)]], WORD_GAP * XH), [[[point(1, 0)]]])

    @staticmethod
    def test_place_words_without_pushing_letters() -> None:
        """Read text by position regardless of drawing order."""
        glyph_strokes = [[point(50, 0), point(56, 0)]]
        q = the_q(80)
        groups = partition(
            word(0) + word(100) + glyph_strokes, [(3, glyph_strokes)]
        )
        cells = cells_of(
            groups, [glyph("a")], [(1, "q", q)], lambda _g: False, own={0}
        )
        equal([c.cls for c in cells], ["", "a", "", "q"])
        equal([c.pos for c in cells], [-0.5, 0, 0.5, 0.75])
        equal([c.own for c in cells], [False, False, False, True])
        equal(clearance(cells, XH), [])
        equal(cells[3].strokes[0][0][0], 80.0)
        nearby = cell(
            the_q(58), "q", pos=2.75, own=True
        )  # the word does count when it really stands before the letter
        close(
            required(cell(word(30), "", pos=1.5), nearby, XH),
            44 + LETTER_GAP * XH - 58,
        )

    @staticmethod
    def test_radical_is_never_moved_or_pushed_against() -> None:
        """Preserve the alignment of the radical and its contents."""
        root = cell(
            [
                [
                    point(0, 0),
                    point(5, 5),
                    point(10, 60),
                    point(15, 0),
                    point(120, 0),
                ]
            ],
            "√",
            pos=0,
        )
        inside = cell([[point(14, 10), point(14, 55)]], "x", pos=0.5)
        equal(clearance([root, inside], XH), [])
        equal(required(root, inside, XH), 0.0)

    @staticmethod
    def test_what_cannot_be_resolved_is_reported() -> None:
        """Report collisions exceeding the travel limit."""
        cells = [
            Cell(letter_t(), "t", pos=0),
            Cell(slash(-60), "/", pos=0.75),
        ]  # far into the letter
        equal(clearance(cells, XH), ["touch t->/"])


class PartitionTests(unittest.TestCase):
    """Recover glyphs and separate handwritten marks."""

    @staticmethod
    def test_hooked_symbols_and_what_lies_between_them() -> None:
        """Recover symbols and marks between recorded strokes."""
        a, dot, b = (
            [[point(0, 0), point(1, 1)]],
            [[point(5, 0), point(6, 1)]],
            [[point(9, 0)]],
        )
        groups = partition(
            a + dot + b, [(7, [s[:] for s in a]), (9, [s[:] for s in b])]
        )
        equal(
            [(serial, len(strokes)) for serial, strokes in groups],
            [(7, 1), (None, 1), (9, 1)],
        )
        with raises(LookupError):
            partition(a + b, [(7, a), (9, [[point(99, 99)]])])

    @staticmethod
    def test_cells_follow_the_layout_order_with_pen_marks_in_between() -> None:
        """Restore glyph order with interleaved pen marks."""
        glyphs = [glyph("a"), glyph("."), glyph("b"), glyph("c")]
        strokes = [[point(n, 0), point(n + 1, 1)] for n in (0, 5, 9, 14)]
        hook = [
            (n, [s[:]])
            for n, s in zip(
                (1, 2, 3), (strokes[0], strokes[2], strokes[3]), strict=True
            )
        ]
        cells = cells_of(
            partition(strokes, hook),
            glyphs,
            [(2, "\N{EN DASH}", bar(40, 60))],
            lambda _g: False,
        )
        equal([c.cls for c in cells], ["a", "", "\N{EN DASH}", "b", "c"])
        equal([c.seq for c in cells if c.seq >= 0], [0, 1, 2, 3])
        with raises(LookupError):
            cells_of(
                partition(strokes, hook),
                [*glyphs, glyph("d")],
                [],
                lambda _g: False,
            )


class GuardTests(unittest.TestCase):
    """Verify retries and classification thresholds."""

    class Writer:
        """Count extra glyphs requested by the guard."""

        drawn = 0

        def variants(
            self, classes: list[str], _rng: object, _k: int
        ) -> list[dict[str, Strokes]]:
            """Count requests for additional variants.

            Returns:
                Two-point sample glyphs.

            """
            self.drawn += len(classes)
            return [{"strokes": [[point(0, 0), point(1, 1)]]} for _ in classes]

    def pick(
        self, results: list[tuple[int, float]], cls: str, *, force: bool
    ) -> tuple[int | None, list[tuple[str, float, str]], int, int]:
        """Replay classifier decisions through the guard.

        Returns:
            The choice, events, pool size and number of redraws.

        """
        writer = self.Writer()
        writer.drawn = 0
        guard = Guard(None, writer, None)
        variants = [{"strokes": [[point(0, 0), point(1, 1)]]}] * 4
        with patch(
            "scrawler_mcp.render.legibility.score", side_effect=list(results)
        ):
            index = guard.pick(variants, cls, 0.7, force=force)
        return index, guard.events, len(variants), writer.drawn

    def test_retry_and_report_persistent_doubt_about_q(
        self,
    ) -> None:
        """Retry a doubtful q and flag a weak final choice."""
        equal(
            self.pick([(0, 0.35)], "q", force=False), (None, [], 4, 0)
        )  # not a first choice
        equal(
            self.pick([(0, 0.35)], "q", force=True),
            (0, [("q", 0.35, "weak")], 4, 0),
        )

    def test_more_variants_are_drawn_before_a_rejected_shape_is_used(
        self,
    ) -> None:
        """Request additional samples before using a rejected glyph."""
        index, events, length, drawn = self.pick(
            [(0, 0.05), (2, 0.40)], "q", force=True
        )
        equal(
            (index, length, drawn), (2, 36, 32)
        )  # 32 more drawn; the caller's list grew too
        equal(events, [("q", 0.40, "weak")])

    def test_other_letters_keep_the_models_own_threshold(self) -> None:
        """Keep the default threshold for ordinary letters."""
        equal(
            self.pick([(0, 0.30)], "x", force=False),
            (0, [("x", 0.30, "weak")], 4, 0),
        )
        equal(
            self.pick([(0, 0.80)], "x", force=False),
            (0, [("x", 0.80, "ok")], 4, 0),
        )

    def test_nothing_recognised_at_all_is_used_and_reported_as_forced(
        self,
    ) -> None:
        """Identify a forced choice after all retries fail."""
        equal(
            self.pick([(0, 0.05), (1, 0.10)], "z", force=True),
            (1, [("z", 0.10, "forced")], 36, 32),
        )

    def test_an_unscored_class_is_drawn_as_before_and_named_once(self) -> None:
        """Report an unknown class only once."""
        guard = Guard(None, self.Writer(), None)
        with patch(
            "scrawler_mcp.render.legibility.score", return_value=(0, None)
        ):
            index = guard.pick(
                [{"strokes": [[point(0, 0), point(1, 1)]]}],
                "∑",
                0.7,
                force=False,
            )
        equal((index, guard.events, guard.unscored), (0, [], {"∑"}))


class ShapeTests(unittest.TestCase):
    """Check handwritten samples and recognition warnings."""

    @staticmethod
    def test_q_is_kept_only_with_a_straight_upright_stem() -> None:
        """Reject a hooked or leaning descender."""

        def q(
            stem: list[tuple[float, float]],
        ) -> list[list[tuple[float, float]]]:
            bowl = [
                (50 + 38 * np.sin(a), 30 - 26 * np.cos(a))
                for a in np.linspace(
                    np.pi / 2, 2 * np.pi + np.pi / 2 - 0.15, 22
                )
            ]
            return [bowl + list(stem)]

        straight = q([(86, y) for y in np.linspace(40, 115, 7)])
        leaning = q([
            (86 + (y - 40) * 0.3, y) for y in np.linspace(40, 115, 7)
        ])
        hooked = q([(86, y) for y in np.linspace(40, 100, 5)] + [(70, 112)])
        require(descender_shape("q", straight) is not None)
        require(descender_shape("q", leaning) is None)
        require(descender_shape("q", hooked) is None)
        require(descender_shape("g", straight) is None)
        require(descender_shape("q", [straight[0], straight[0]]) is None)

    @staticmethod
    def test_letter_fallbacks_and_ranking_exist() -> None:
        """Rank rounder letters first and retain fallback shapes."""
        equal(sorted(FALLBACK_LETTERS), ["L", "g", "l", "o"])
        equal(logarithm_quality("L", np.zeros((3, 2))), 0.0)
        ring = np.array([
            (50 + 40 * np.cos(a), 50 - 45 * np.sin(a))
            for a in np.linspace(0, 2 * np.pi, 30)
        ])
        tailed = np.vstack((ring, ring[:4] + 12))
        require(logarithm_quality("o", ring) > logarithm_quality("o", tailed))

    def test_look_alike_letters_and_markup_are_not_misreadings(self) -> None:
        """Normalize lookalike letters and markup before comparison."""
        for text, guess in (
            ("и", "$u$"),
            ("Из", "$И_з$"),
            ("Ответ (\u0430):", "Ответ (a):"),
            ("Точки; разрез", "Точки, разрез"),
            ("полюс 0", "полюс \u043e"),
            ("-1.", "$1."),
        ):
            with self.subTest(text=text, guess=guess):
                require(not misread(text, guess))
        for text, guess in (
            ("и", "ни"),
            ("Пределы", "Пределы пределы"),
            ("Ответ", ""),
        ):
            with self.subTest(text=text, guess=guess):
                require(misread(text, guess))


if __name__ == "__main__":
    unittest.main()
