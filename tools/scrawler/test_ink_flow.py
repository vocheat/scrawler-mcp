"""ink.main without the model: the strokes cache, rejected.json, the LaTeX check and the symbols nobody checks."""

import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ink import apply_rejected, formula, invalid_formulas, load_cache, main, rejected_items, seed_of


PAGE = "// @page id=01 format=A4\n// @block id=B01 role=calculation\nУсловие задачи.\n$x^2=1$\n// @endblock\n"
LEFT = "a_1 + a_2 + a_3 + a_4 + a_5 + a_6 + a_7 + a_8 + a_9 + a_10 + a_11"
LONG = "$" + LEFT + " = b_1 + b_2 + b_3$"  # longer than 68 characters: the row is cut before "="
UNCHECKED = "Symbols the classifier does not check: "


class FakeSite:
    def reference(self, sample, text):
        return "reference"


class FakeWriter:
    """Stands in for HandFormula: the symbols the guard did not score are given per run."""

    def __init__(self, unscored=()):
        self.guard = SimpleNamespace(unscored=set(unscored))


class Flow:
    """ink.main() on one work folder with the model replaced; what it printed and what it asked of the model."""

    def __init__(self, folder):
        self.work = Path(folder) / "work"
        self.work.mkdir()
        self.source = self.work / "page_01.txt"
        self.source.write_text(PAGE, encoding="utf-8")
        self.reference, self.transcription = self.work / "ref.npy", self.work / "ref.txt"
        np.save(self.reference, np.zeros((4, 3), np.float32))
        self.transcription.write_text("Пробная строка", encoding="utf-8")
        self.cache, self.rejected = self.work / "ink-cache.json", self.work / "rejected.json"
        self.last = None

    def request(self, *entries):
        self.rejected.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")

    def saved(self):
        return json.loads(self.cache.read_text(encoding="utf-8"))

    def run(self, unscored=(), bad=(), failing=()):
        argv = ["ink.py", str(self.source), "--ref", str(self.reference), "--ref-text", str(self.transcription)]
        out = io.StringIO()

        def generate(kind, text, seed):
            if (kind, text) in failing:
                raise ValueError(f"boom {kind} {text}")
            return dict(width=10.0, height=4.0, baseline=3.0, path="M 0 0", seed=seed)

        try:
            with (patch("sys.argv", argv),
                  patch.object(formula, "layout", side_effect=lambda texts: [{"ok": text not in bad} for text in texts]) as layout,
                  patch("ink.SiteModel", return_value=FakeSite()) as site,
                  patch("ink.TextModel") as text_model, patch("ink.load_style_net") as style_net,
                  patch("ink.style_vector", return_value=None),
                  patch("ink.HandFormula", side_effect=lambda *args: FakeWriter(unscored)) as writer,
                  patch("ink.write_text", side_effect=lambda site, ref, text, seed: dict(generate("text", text, seed), misread=False)),
                  patch("ink.write_formula", side_effect=lambda writer, text, seed: generate("math", text, seed)),
                  contextlib.redirect_stdout(out)):
                main()
        finally:
            self.last = SimpleNamespace(log=out.getvalue(), site=site, text_model=text_model, style_net=style_net,
                                        writer=writer, layout=layout)
        return self.last.log


class StrokesCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "ink-cache.json"

    def test_a_missing_cache_and_an_older_one_without_unchecked_symbols_are_read(self):
        items = {"text": {"a": [{"path": "M 0 0"}]}, "math": {}}
        empty = {"text": {}, "math": {}}
        self.assertEqual(load_cache(self.path, "a"), (empty, True, set()))
        self.path.write_text(json.dumps({"fingerprint": "a", "items": items}), encoding="utf-8-sig")
        self.assertEqual(load_cache(self.path, "a"), (items, False, set()))
        self.assertEqual(load_cache(self.path, "b"), (empty, True, set()))  # ink.py or the reference changed
        self.path.write_text(json.dumps({"fingerprint": "a", "items": items, "unchecked": ["∑"]}), encoding="utf-8")
        self.assertEqual(load_cache(self.path, "a"), (items, False, {"∑"}))
        self.path.write_text(json.dumps({"items": items}), encoding="utf-8")  # no fingerprint: rebuilt, as before
        self.assertEqual(load_cache(self.path, "a"), (empty, True, set()))

    def test_a_damaged_or_foreign_cache_is_named_in_a_clear_error(self):
        items = json.dumps({"text": {}, "math": {}})
        for content, problem in (
            ("not json", "not valid JSON"),
            ("[]", "items.text and items.math"),
            ('{"fingerprint": "a"}', "items.text and items.math"),
            ('{"fingerprint": "a", "items": []}', "items.text and items.math"),
            ('{"fingerprint": "a", "items": {"text": {}}}', "items.text and items.math"),
            ('{"fingerprint": "a", "items": {"text": {"x": {}}, "math": {}}}', "items.text and items.math"),
            (f'{{"fingerprint": "a", "items": {items}, "unchecked": "∑"}}', "unchecked must be a list"),
            (f'{{"fingerprint": "a", "items": {items}, "unchecked": [1]}}', "unchecked must be a list"),
        ):
            with self.subTest(content=content):
                self.path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, f"ink-cache.json.*{problem}.*Move it away to draw everything anew"):
                    load_cache(self.path, "a")


class RejectedItemsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.path = self.work / "rejected.json"
        self.items = {"text": {"Ответ": [{}]}, "math": {"x^2=1": [{"reroll": 2}, {}], "y": [{}]}}

    def entries(self, content):
        self.path.write_text(content, encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            return rejected_items(self.work, self.items, False), out.getvalue()

    def test_reading_leaves_the_request_in_place_and_counts_the_reroll(self):
        redo, printed = self.entries('[{"kind": "math", "text": "x^2=1", "variant": 1, "note": "redraw 1"}, '
                                     '{"kind": "text", "text": "Ответ"}]')
        self.assertEqual(redo, [("math", "x^2=1", 1, 1), ("text", "Ответ", 0, 1)])
        self.assertEqual(printed, "")
        self.assertEqual([p.name for p in self.work.iterdir()], ["rejected.json"])
        self.assertEqual(rejected_items(self.work / "missing", self.items, False), [])

    def test_bad_entries_are_reported_by_number_instead_of_a_key_error(self):
        for content, message in (
            ("[", "not valid JSON"),
            ('{"kind": "math"}', "must be a list of entries, not dict"),
            ("[{}]", 'entry 1: kind must be "text" or "math", not None'),
            ('[{"kind": "math", "text": "x^2=1"}, 5]', "entry 2: must be an object"),
            ('[{"kind": "formula", "text": "x"}]', "entry 1: kind must be \"text\" or \"math\", not 'formula'"),
            ('[{"kind": "math", "text": " "}]', "entry 1: text must be a non-empty string"),
            ('[{"kind": "math"}]', "entry 1: text must be a non-empty string"),
            ('[{"kind": "math", "text": "x", "variant": -1}]', "entry 1: variant must be a whole number, 0 or more"),
            ('[{"kind": "math", "text": "x", "variant": "0"}]', "entry 1: variant must be a whole number"),
            ('[{"kind": "math", "text": "x", "variant": 1.5}]', "entry 1: variant must be a whole number"),
            ('[{"kind": "math", "text": "x", "variant": true}]', "entry 1: variant must be a whole number"),
            ('[{"kind": "math", "text": "x^2=1", "variant": 5}]', r"the cache has no variant 5 of math 'x\^2=1'"),
            ('[{"kind": "math", "text": "nope"}]', "the cache has no variant 0 of math 'nope'"),
        ):
            with self.subTest(content=content):
                self.path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    rejected_items(self.work, self.items, False)
        self.assertEqual([p.name for p in self.work.iterdir()], ["rejected.json"])  # no failed read consumed it

    def test_entries_of_a_rebuilt_cache_or_of_a_fragment_first_drawn_in_this_run_are_skipped_with_a_line(self):
        self.path.write_text('[{"kind": "math", "text": "x^2=1"}]', encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(rejected_items(self.work, {"text": {}, "math": {}}, True), [])
        self.assertEqual(out.getvalue(), "Drawn anew anyway (cache rebuilt): math 'x^2=1'\n")
        self.items["math"]["x^2=1"] = []  # the run that rebuilt the cache stopped before this fragment
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(rejected_items(self.work, self.items, False, {("math", "x^2=1")}), [])
        self.assertEqual(out.getvalue(), "Drawn anew anyway (not in the cache yet): math 'x^2=1'\n")
        with self.assertRaisesRegex(ValueError, r"the cache has no variant 0 of math 'x\^2=1'"):
            rejected_items(self.work, self.items, False)
        self.assertTrue(self.path.is_file())

    def test_applying_renames_the_request_with_the_hash_of_its_content(self):
        content = b'[{"kind": "math", "text": "x^2=1"}]'
        self.path.write_bytes(content)
        applied = f"rejected-applied-{sha256(content).hexdigest()[:8]}.json"
        apply_rejected(self.work)
        self.assertEqual([p.name for p in self.work.iterdir()], [applied])
        self.assertEqual((self.work / applied).read_bytes(), content)
        apply_rejected(self.work)  # nothing left to apply
        self.assertEqual([p.name for p in self.work.iterdir()], [applied])


class InvalidFormulaTests(unittest.TestCase):
    def test_every_formula_mathjax_rejects_is_named_after_one_call(self):
        results = [{"ok": True}, None, {"ok": False}, {}, {"ok": True}]
        with patch.object(formula, "layout", return_value=results) as layout:
            self.assertEqual(invalid_formulas(["a", "b", "c", "d", "e"]), ["b", "c", "d"])
        layout.assert_called_once_with(["a", "b", "c", "d", "e"])
        with patch.object(formula, "layout") as layout:
            self.assertEqual(invalid_formulas([]), [])
        layout.assert_not_called()


class InkFlowTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.flow = Flow(temporary.name)

    def assertNoModel(self):
        for model in ("site", "text_model", "style_net", "writer"):
            getattr(self.flow.last, model).assert_not_called()

    def test_a_first_run_saves_the_strokes_and_the_symbols_nobody_checks(self):
        log = self.flow.run(unscored=["∑"])
        self.assertEqual(log.splitlines()[:2], ["1/2 text: Условие задачи.", "2/2 math: x^2=1"])
        saved = self.flow.saved()
        self.assertEqual(saved["unchecked"], ["∑"])
        self.assertEqual(saved["items"]["math"]["x^2=1"][0]["seed"], seed_of("math", "x^2=1", 0))
        self.assertIn(UNCHECKED + "∑", log)
        self.assertEqual(sorted(p.name for p in self.flow.work.iterdir()),
                         ["ink-cache.json", "page_01.txt", "ref.npy", "ref.txt"])

    def test_a_cache_of_a_run_without_such_symbols_has_no_key(self):
        self.assertNotIn(UNCHECKED, self.flow.run())
        self.assertNotIn("unchecked", self.flow.saved())

    def test_nothing_to_draw_uses_the_cache_and_loads_no_model(self):
        self.flow.run()
        self.assertEqual(self.flow.run(unscored=["∑"]).strip(), "Using cached handwriting")
        self.assertNotIn("unchecked", self.flow.saved())
        self.assertNoModel()
        self.flow.last.layout.assert_not_called()

    def test_a_later_run_adds_its_symbols_to_those_of_the_cache(self):
        self.flow.run(unscored=["∑"])
        self.flow.request({"kind": "math", "text": "x^2=1", "variant": 0})
        log = self.flow.run(unscored=["α"])
        self.assertEqual(self.flow.saved()["unchecked"], sorted("∑α"))
        self.assertIn(UNCHECKED + " ".join(sorted("∑α")), log)

    def test_a_rebuilt_cache_starts_the_list_of_symbols_anew(self):
        self.flow.run(unscored=["∑"])
        self.flow.cache.write_text(json.dumps(dict(self.flow.saved(), fingerprint="another ink.py")), encoding="utf-8")
        self.flow.run(unscored=["α"])
        self.assertEqual(self.flow.saved()["unchecked"], ["α"])

    def test_the_request_is_put_away_once_every_fragment_is_drawn_again_and_saved(self):
        self.flow.run()
        before = self.flow.saved()["items"]["math"]["x^2=1"][0]["seed"]
        self.flow.request({"kind": "math", "text": "x^2=1", "variant": 0, "note": "redraw 1"},
                          {"kind": "text", "text": "Условие задачи."})
        content = self.flow.rejected.read_bytes()
        log = self.flow.run()
        self.assertEqual([line for line in log.splitlines() if line.startswith("Drawn again")],
                         ["Drawn again math: x^2=1 (variant 0, reroll 1)", "Drawn again text: Условие задачи. (variant 0, reroll 1)"])
        items = self.flow.saved()["items"]
        self.assertEqual(items["math"]["x^2=1"][0]["seed"], seed_of("math", "x^2=1", 0, 1))
        self.assertNotEqual(items["math"]["x^2=1"][0]["seed"], before)
        self.assertEqual([variant["reroll"] for variant in (items["math"]["x^2=1"][0], items["text"]["Условие задачи."][0])],
                         [1, 1])
        self.assertFalse(self.flow.rejected.exists())
        applied, = self.flow.work.glob("rejected-applied-*.json")
        self.assertRegex(applied.name, r"^rejected-applied-[0-9a-f]{8}\.json$")
        self.assertEqual(applied.read_bytes(), content)

    def test_a_failed_redraw_keeps_the_request_and_what_was_drawn_before_it(self):
        self.flow.run()
        self.flow.request({"kind": "text", "text": "Условие задачи."}, {"kind": "math", "text": "x^2=1"})
        with self.assertRaisesRegex(ValueError, "boom math"):
            self.flow.run(failing={("math", "x^2=1")})
        self.assertTrue(self.flow.rejected.is_file())
        self.assertEqual(list(self.flow.work.glob("rejected-applied-*.json")), [])
        items = self.flow.saved()["items"]
        self.assertEqual(items["text"]["Условие задачи."][0]["reroll"], 1)  # saved before the failure
        self.assertNotIn("reroll", items["math"]["x^2=1"][0])  # the old strokes stay until it is drawn again
        self.flow.run()
        self.assertFalse(self.flow.rejected.exists())
        self.assertEqual(self.flow.saved()["items"]["math"]["x^2=1"][0]["reroll"], 1)

    def test_a_request_of_a_rebuilt_cache_is_moot_and_is_put_away_at_the_end(self):
        self.flow.run()
        self.flow.request({"kind": "math", "text": "x^2=1"})
        self.flow.cache.write_text(json.dumps(dict(self.flow.saved(), fingerprint="another ink.py")), encoding="utf-8")
        log = self.flow.run()
        self.assertIn("Drawn anew anyway (cache rebuilt): math 'x^2=1'", log)
        self.assertEqual(self.flow.saved()["items"]["math"]["x^2=1"][0]["seed"], seed_of("math", "x^2=1", 0))
        self.assertFalse(self.flow.rejected.exists())
        self.assertEqual(len(list(self.flow.work.glob("rejected-applied-*.json"))), 1)

    def test_a_request_for_a_fragment_this_run_draws_for_the_first_time_is_moot_too(self):
        """The run that rebuilt the cache stopped before the fragment: the next one draws it with its first seed."""
        self.flow.run()
        saved = self.flow.saved()
        del saved["items"]["math"]["x^2=1"]
        self.flow.cache.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
        self.flow.request({"kind": "math", "text": "x^2=1"})
        log = self.flow.run()
        self.assertIn("Drawn anew anyway (not in the cache yet): math 'x^2=1'", log)
        self.assertEqual(self.flow.saved()["items"]["math"]["x^2=1"][0]["seed"], seed_of("math", "x^2=1", 0))
        self.assertFalse(self.flow.rejected.exists())

    def test_an_empty_request_is_put_away_without_drawing(self):
        self.flow.run()
        self.flow.request()
        self.assertEqual(self.flow.run().strip(), "Using cached handwriting")
        self.assertFalse(self.flow.rejected.exists())
        self.assertNoModel()

    def test_invalid_formulas_are_all_reported_before_any_weights_are_loaded(self):
        self.flow.source.write_text(PAGE + "// @block id=B02 role=calculation\n$y^$\n$\\frac{1}$\n$z_1$\n// @endblock\n",
                                    encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"Invalid formulas, correct the LaTeX: 'y\^'; '\\\\frac\{1\}'"):
            self.flow.run(bad={"y^", "\\frac{1}"})
        self.flow.last.layout.assert_called_once_with(["x^2=1", "y^", "\\frac{1}", "z_1"])
        self.assertNoModel()
        self.assertFalse(self.flow.cache.exists())

    def test_the_check_covers_the_lines_a_cut_formula_is_cut_into(self):
        self.flow.source.write_text(PAGE + "// @block id=B02 role=calculation\n" + LONG + "\n// @endblock\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid formulas, correct the LaTeX: '= b_1 \\+ b_2 \\+ b_3'"):
            self.flow.run(bad={"= b_1 + b_2 + b_3"})
        self.assertEqual(self.flow.last.layout.call_args.args[0][1:], [LONG[1:-1], LEFT, "= b_1 + b_2 + b_3"])
        self.assertNoModel()


if __name__ == "__main__":
    unittest.main()
