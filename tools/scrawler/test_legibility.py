import unittest
from unittest.mock import patch

import numpy as np

from ink import FALLBACK_LETTERS, descender_shape, logarithm_quality, misread
from legibility import (BAR_GAP, LETTER_CAP, LETTER_GAP, SLASH_GAP, TOUCH_GAP, WORD_GAP, Cell, cells_of,
                        clearance, clusters, Guard, partition, required)


XH = 45.0
POINT = lambda x, y: [float(x), float(y), 0.5]


def glyph(char, box=(0, 0, 500, 500)):
    return {"c": format(ord(char), "04X"), "bbox": list(box), "node": "mi"}


def cell(strokes, cls, pos, own=False):
    """A symbol of a composed formula, measured as the clearance pass does it."""
    return Cell(strokes, cls, pos=pos, own=own).measure(0.08 * XH)


def the_q(x=12):
    """A q whose bowl spans x .. x + 8 and whose stem runs down to y = 25."""
    return [[POINT(x, -18), POINT(x + 8, -18), POINT(x + 8, 25), POINT(x + 4, 25), POINT(x + 4, -12)]]


def letter_t():
    """A t: a crossbar from x=0 to 30 at y=0 and a stem down to y=40."""
    return [[POINT(0, 0), POINT(30, 0)], [POINT(15, 0), POINT(15, 40)]]


def slash(x):
    """A slash from (x, 50) up to (x + 24, -10); at y = 0 it is at x + 20."""
    return [[POINT(x, 50), POINT(x + 24, -10)]]


def bar(x0=0, x1=200):
    return [[POINT(x, XH) for x in np.linspace(x0, x1, 12)]]


class ClearanceTests(unittest.TestCase):
    def test_slash_moves_off_the_letter_before_it_with_all_its_points(self):
        cells = [Cell(letter_t(), "t", pos=0), Cell(slash(10), "/", pos=0.75)]
        self.assertEqual(clearance(cells, XH), [])
        self.assertEqual([p[0] for p in cells[0].strokes[0]], [0.0, 30.0])  # the letter stays
        moved = [p[0] for p in cells[1].strokes[0]]
        self.assertAlmostEqual(moved[1] - moved[0], 24.0)  # the slash keeps its slope
        self.assertGreater(moved[0], 10.0 + SLASH_GAP * XH)
        again = [Cell(letter_t(), "t", pos=0),
                 Cell([[POINT(x, y) for x, y, _ in s] for s in cells[1].strokes], "/", pos=0.75)]
        self.assertEqual(clearance(again, XH), [])  # and now there is room

    def test_slash_that_is_clear_is_left_alone(self):
        cells = [Cell(letter_t(), "t", pos=0), Cell(slash(40), "/", pos=0.75)]
        self.assertEqual(clearance(cells, XH), [])
        self.assertEqual(cells[1].strokes[0][0][0], 40.0)

    def test_ordinary_neighbours_are_not_spaced_out(self):
        """Two letters that touch are handwriting, not a defect: the page must look written."""
        a = cell([[POINT(0, 0), POINT(20, 0)]], "a", pos=0)
        b = cell([[POINT(18, 0), POINT(38, 0)]], "b", pos=1)
        self.assertEqual(required(a, b, XH), 0.0)
        self.assertEqual(clearance([a, b], XH), [])
        self.assertEqual(b.strokes[0][0][0], 18.0)

    def test_symbol_after_a_fraction_bar_gets_room_but_a_bracket_does_not(self):
        rule = cell(bar(), "–", pos=0)
        for name, cls, strokes, expected in (
            ("dx", "d", [[POINT(203, 10), POINT(203, 44)]], BAR_GAP * XH - 3),
            ("far", "d", [[POINT(215, 10), POINT(215, 44)]], 0.0),
            ("numerator", "x", [[POINT(10, -10), POINT(10, -2)]], 0.0),
            ("bracket", ")", [[POINT(202, -30), POINT(206, 0), POINT(202, 60)]], 0.0),
        ):
            with self.subTest(name):
                other = cell(strokes, cls, pos=1)
                self.assertAlmostEqual(required(rule, other, XH), expected)
                before = cell(strokes, cls, pos=0)
                self.assertEqual(required(before, cell(bar(100, 300), "–", pos=1), XH), 0.0)

    def test_letter_from_a_screened_sample_does_not_land_on_its_neighbour(self):
        """2q: the model keeps its own glyphs apart, a drawn letter has to be kept apart by the pass."""
        two = cell([[POINT(0, 0), POINT(8, -20), POINT(16, 0)]], "2", pos=0)
        q = cell(the_q(), "q", pos=0.5, own=True)
        self.assertGreater(required(two, q, XH), 0.0)
        cells = [two, q]
        self.assertEqual(clearance(cells, XH), [])
        self.assertEqual(required(cells[0], cells[1], XH), 0.0)  # now there is room
        self.assertAlmostEqual(cells[1].x0 - 16.0, LETTER_GAP * XH)
        self.assertEqual([p[0] for p in cells[0].strokes[0]], [0.0, 8.0, 16.0])  # the digit did not

    def test_the_models_own_letters_of_the_same_kind_are_left_alone(self):
        """Only a letter drawn from a screened sample stands past the model's pushing: fg stays as written."""
        f = cell([[POINT(0, -30), POINT(0, 20), POINT(10, -30)]], "f", pos=0)
        g = cell([[POINT(8, -18), POINT(16, -18), POINT(16, 25)]], "g", pos=1)
        self.assertEqual(required(f, g, XH), 0.0)
        self.assertEqual(clearance([f, g], XH), [])
        self.assertEqual(g.strokes[0][0][0], 8.0)

    def test_what_follows_the_letter_in_the_list_does_not_push_it(self):
        """The full stop of ``\\sin q.`` is written before the letter in the list of symbols, and lies after it."""
        stop = cell([[POINT(22, 20), POINT(23, 21)]], "", pos=0.5)
        q = cell(the_q(10), "q", pos=0.75, own=True)
        self.assertEqual(clearance([stop, q], XH), [])
        self.assertEqual([p[0] for p in q.strokes[0]], [10.0, 18.0, 18.0, 14.0, 14.0])  # the letter stays
        self.assertEqual(stop.moved, 0.0)
        before = cell([[POINT(4, 20), POINT(5, 21)]], "", pos=0.5)  # the same dot before the letter does count
        self.assertGreater(required(before, q, XH), 0.0)

    def test_a_moved_letter_is_followed_by_what_it_crowds(self):
        """``2q)x``: the q clears the 2, the bracket comes clear of the q, the x keeps the model's room."""
        two = cell([[POINT(0, 0), POINT(8, -20), POINT(16, 0)]], "2", pos=0)
        q = cell(the_q(), "q", pos=0.5, own=True)
        bracket = cell([[POINT(21, -30), POINT(25, 0), POINT(21, 60)]], ")", pos=1)
        x = cell([[POINT(27, -18), POINT(36, 0)], [POINT(36, -18), POINT(27, 0)]], "x", pos=2)
        cells = [two, q, bracket, x]
        self.assertEqual(clearance(cells, XH), [])
        self.assertAlmostEqual(q.x0 - 16.0, LETTER_GAP * XH)
        self.assertAlmostEqual(bracket.x0 - q.x1, TOUCH_GAP * XH)
        self.assertAlmostEqual(x.x0 - bracket.x1, LETTER_GAP * XH)
        self.assertTrue(all(c.pushed for c in cells[1:]))
        self.assertFalse(two.pushed)

    def test_a_letter_that_keeps_its_room_leaves_its_neighbours_alone(self):
        two = cell([[POINT(0, 0), POINT(8, -20), POINT(16, 0)]], "2", pos=0)
        q = cell(the_q(40), "q", pos=0.5, own=True)
        bracket = cell([[POINT(50, -30), POINT(54, 0), POINT(50, 60)]], ")", pos=1)  # hugs the q, as the model's brackets do
        cells = [two, q, bracket]
        self.assertEqual(clearance(cells, XH), [])
        self.assertEqual([c.moved for c in cells], [0.0, 0.0, 0.0])
        self.assertEqual(q.strokes[0][0][0], 40.0)

    def test_a_bracket_may_hug_a_letter_but_other_ink_before_it_is_cleared_however_far_it_takes(self):
        bracket = cell([[POINT(0, -30), POINT(4, 0), POINT(0, 60)]], "(", pos=0)
        q = cell(the_q(2), "q", pos=0.5, own=True)  # the bracket reaches into the letter
        self.assertEqual(clearance([bracket, q], XH), [])
        self.assertEqual(q.strokes[0][0][0], 2.0)
        wide = cell([[POINT(0, 0), POINT(40, 0)]], "i", pos=0)  # far over the letter: more than the 0.8 of a slash
        q = cell(the_q(10), "q", pos=0.5, own=True)
        self.assertEqual(clearance([wide, q], XH), [])
        self.assertAlmostEqual(q.x0 - 40.0, LETTER_GAP * XH)
        self.assertAlmostEqual(q.moved, 45.75)  # more than the 0.8 x-height a slash may ask for, and all of it given
        over = cell([[POINT(0, 0), POINT(100, 0)]], "i", pos=0)  # further than the model would ever push
        q = cell(the_q(10), "q", pos=0.5, own=True)
        self.assertEqual(clearance([over, q], XH), ["touch i->q"])
        self.assertAlmostEqual(q.moved, LETTER_CAP * XH)

    def test_a_moved_slash_does_not_push_what_follows_it(self):
        """Only a letter carries its neighbours along: the room of a slash is the slash's own."""
        t = Cell(letter_t(), "t", pos=0)
        slash_cell = Cell(slash(10), "/", pos=0.75)
        two = Cell([[POINT(41, 20), POINT(45, -5), POINT(49, 20)]], "2", pos=1)  # clear of the slash, within 0.35 of its end
        self.assertEqual(clearance([t, slash_cell, two], XH), [])
        self.assertGreater(slash_cell.moved, 0.0)
        self.assertFalse(slash_cell.pushed)
        self.assertEqual(two.moved, 0.0)

    def test_words_and_dots_between_symbols_are_cells_of_their_own(self):
        word = lambda x: [[POINT(x, 0), POINT(x + 6, 0)], [POINT(x + 8, 0), POINT(x + 14, 0)]]
        self.assertEqual([len(c) for c in clusters(word(0) + word(100), WORD_GAP * XH)], [2, 2])
        self.assertEqual([len(c) for c in clusters(word(0) + word(20), WORD_GAP * XH)], [4])  # one word, written wide
        self.assertEqual(clusters([[], [POINT(1, 0)]], WORD_GAP * XH), [[[POINT(1, 0)]]])

    def test_a_word_takes_the_place_it_lies_in_and_does_not_push_a_letter(self):
        """``\\text{if }q\\text{ then }x``: the composer writes both words first, the second one lies after the q."""
        word = lambda x: [[POINT(x, 0), POINT(x + 6, 0)], [POINT(x + 8, 0), POINT(x + 14, 0)]]
        glyph_strokes = [[POINT(50, 0), POINT(56, 0)]]
        q = the_q(80)
        groups = partition(word(0) + word(100) + glyph_strokes, [(3, glyph_strokes)])
        cells = cells_of(groups, [glyph("a")], [(1, "q", q)], lambda g: False, own={0})
        self.assertEqual([c.cls for c in cells], ["", "a", "", "q"])
        self.assertEqual([c.pos for c in cells], [-0.5, 0, 0.5, 0.75])
        self.assertEqual([c.own for c in cells], [False, False, False, True])
        self.assertEqual(clearance(cells, XH), [])
        self.assertEqual(cells[3].strokes[0][0][0], 80.0)
        close = cell(the_q(58), "q", pos=2.75, own=True)  # the word does count when it really stands before the letter
        self.assertAlmostEqual(required(cell(word(30), "", pos=1.5), close, XH), 44 + LETTER_GAP * XH - 58)

    def test_radical_is_never_moved_or_pushed_against(self):
        root = cell([[POINT(0, 0), POINT(5, 5), POINT(10, 60), POINT(15, 0), POINT(120, 0)]], "√", pos=0)
        inside = cell([[POINT(14, 10), POINT(14, 55)]], "x", pos=0.5)
        self.assertEqual(clearance([root, inside], XH), [])
        self.assertEqual(required(root, inside, XH), 0.0)

    def test_what_cannot_be_resolved_is_reported(self):
        cells = [Cell(letter_t(), "t", pos=0), Cell(slash(-60), "/", pos=0.75)]  # far into the letter
        self.assertEqual(clearance(cells, XH), ["touch t->/"])


class PartitionTests(unittest.TestCase):
    def test_hooked_symbols_and_what_lies_between_them(self):
        a, dot, b = [[POINT(0, 0), POINT(1, 1)]], [[POINT(5, 0), POINT(6, 1)]], [[POINT(9, 0)]]
        groups = partition(a + dot + b, [(7, [s[:] for s in a]), (9, [s[:] for s in b])])
        self.assertEqual([(serial, len(strokes)) for serial, strokes in groups], [(7, 1), (None, 1), (9, 1)])
        with self.assertRaises(LookupError):
            partition(a + b, [(7, a), (9, [[POINT(99, 99)]])])

    def test_cells_follow_the_layout_order_with_pen_marks_in_between(self):
        glyphs = [glyph("a"), glyph("."), glyph("b"), glyph("c")]
        strokes = [[POINT(n, 0), POINT(n + 1, 1)] for n in (0, 5, 9, 14)]
        hook = [(n, [s[:]]) for n, s in zip((1, 2, 3), (strokes[0], strokes[2], strokes[3]))]
        cells = cells_of(partition(strokes, hook), glyphs, [(2, "–", bar(40, 60))], lambda g: False)
        self.assertEqual([c.cls for c in cells], ["a", "", "–", "b", "c"])
        self.assertEqual([c.seq for c in cells if c.seq >= 0], [0, 1, 2, 3])
        with self.assertRaises(LookupError):
            cells_of(partition(strokes, hook), glyphs + [glyph("d")], [], lambda g: False)


class GuardTests(unittest.TestCase):
    class Writer:
        drawn = 0

        def _variants(self, classes, rng, k):
            self.drawn += len(classes)
            return [dict(strokes=[[POINT(0, 0), POINT(1, 1)]]) for _ in classes]

    def pick(self, results, cls, force):
        """Guard.pick with the classifier replaced by ``results``: what each scoring returns in turn."""
        writer = self.Writer()
        writer.drawn = 0
        guard = Guard(None, writer, None)
        variants = [dict(strokes=[[POINT(0, 0), POINT(1, 1)]])] * 4
        with patch("legibility.score", side_effect=list(results)):
            index = guard.pick(variants, cls, 0.7, force)
        return index, guard.events, len(variants), writer.drawn

    def test_a_doubtful_q_asks_for_more_attempts_and_is_reported_when_it_stays_doubtful(self):
        self.assertEqual(self.pick([(0, 0.35)], "q", force=False), (None, [], 4, 0))  # not a first choice
        self.assertEqual(self.pick([(0, 0.35)], "q", force=True), (0, [("q", 0.35, "weak")], 4, 0))

    def test_more_variants_are_drawn_before_a_rejected_shape_is_used(self):
        index, events, length, drawn = self.pick([(0, 0.05), (2, 0.40)], "q", force=True)
        self.assertEqual((index, length, drawn), (2, 36, 32))  # 32 more drawn; the caller's list grew too
        self.assertEqual(events, [("q", 0.40, "weak")])

    def test_other_letters_keep_the_models_own_threshold(self):
        self.assertEqual(self.pick([(0, 0.30)], "x", force=False), (0, [("x", 0.30, "weak")], 4, 0))
        self.assertEqual(self.pick([(0, 0.80)], "x", force=False), (0, [("x", 0.80, "ok")], 4, 0))

    def test_nothing_recognised_at_all_is_used_and_reported_as_forced(self):
        self.assertEqual(self.pick([(0, 0.05), (1, 0.10)], "z", force=True), (1, [("z", 0.10, "forced")], 36, 32))

    def test_an_unscored_class_is_drawn_as_before_and_named_once(self):
        guard = Guard(None, self.Writer(), None)
        with patch("legibility.score", return_value=(0, None)):
            index = guard.pick([dict(strokes=[[POINT(0, 0), POINT(1, 1)]])], "∑", 0.7, False)
        self.assertEqual((index, guard.events, guard.unscored), (0, [], {"∑"}))

    def test_an_unscored_class_forced_is_used_as_it_is_without_drawing_more(self):
        """score() gives no margin for a class it does not know: a forced choice must not compare None with PICK_MARGIN."""
        self.assertEqual(self.pick([(0, None)], "∑", force=True), (0, [], 4, 0))


class ShapeTests(unittest.TestCase):
    def test_q_is_kept_only_with_a_straight_upright_stem(self):
        def q(stem):
            bowl = [(50 + 38 * np.sin(a), 30 - 26 * np.cos(a)) for a in np.linspace(np.pi / 2, 2 * np.pi + np.pi / 2 - 0.15, 22)]
            return [bowl + list(stem)]

        straight = q([(86, y) for y in np.linspace(40, 115, 7)])
        leaning = q([(86 + (y - 40) * 0.3, y) for y in np.linspace(40, 115, 7)])
        hooked = q([(86, y) for y in np.linspace(40, 100, 5)] + [(70, 112)])
        self.assertIsNotNone(descender_shape("q", straight))
        self.assertIsNone(descender_shape("q", leaning))
        self.assertIsNone(descender_shape("q", hooked))
        self.assertIsNone(descender_shape("g", straight))
        self.assertIsNone(descender_shape("q", [straight[0], straight[0]]))

    def test_letter_fallbacks_and_ranking_exist(self):
        self.assertEqual(sorted(FALLBACK_LETTERS), ["L", "g", "l", "o"])
        self.assertEqual(logarithm_quality("L", np.zeros((3, 2))), 0.0)
        ring = np.array([(50 + 40 * np.cos(a), 50 - 45 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 30)])
        tailed = np.vstack((ring, ring[:4] + 12))
        self.assertGreater(logarithm_quality("o", ring), logarithm_quality("o", tailed))

    def test_look_alike_letters_and_markup_are_not_misreadings(self):
        for text, guess in (("и", "$u$"), ("Из", "$И_з$"), ("Ответ (а):", "Ответ (a):"),
                            ("Точки; разрез", "Точки, разрез"), ("полюс 0", "полюс о"), ("-1.", "$1."),
                            ("Ответ:", "Oтвет:"), ("Вектор", "Bектор")):  # Latin capitals O and B for Cyrillic ones
            with self.subTest(text=text, guess=guess):
                self.assertFalse(misread(text, guess))
        for text, guess in (("и", "ни"), ("Пределы", "Пределы пределы"), ("Ответ", "")):
            with self.subTest(text=text, guess=guess):
                self.assertTrue(misread(text, guess))


if __name__ == "__main__":
    unittest.main()
