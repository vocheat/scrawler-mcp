"""Verify cache validation and file compatibility.

Copyright 2026 Scrawler MCP contributors.
"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import override

from pydantic import ValidationError

from scrawler_mcp.domain.ink import InkCache, InkVariant
from scrawler_mcp.render.cache import load_cache, resume_cache, save_cache
from tests.checks import equal, raises, require


class InkCacheTests(unittest.TestCase):
    """Keep cache files compatible with earlier generations."""

    @override
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "ink-cache.json"
        self.sample = {
            "width": 15,
            "height": 20,
            "baseline": -2,
            "path": "M 1 1 l 4 2",
        }

    def test_existing_cache_round_trip_preserves_aliases_and_omissions(
        self,
    ) -> None:
        """Preserve existing aliases and omitted cache fields."""
        formula = {
            **self.sample,
            "drawn again": 2,
            "reroll": 3,
            "risk": {"touch": ["x"], "unmapped": True},
        }
        word = {**self.sample, "cer": 0.1, "guess": "кот", "misread": True}
        raw = {
            "fingerprint": "same",
            "items": {"math": {"x": [formula]}, "text": {"кит": [word]}},
        }
        self.path.write_text(json.dumps(raw), encoding="utf-8-sig")
        cache, fresh = resume_cache(self.path, "same")
        require(not fresh)
        equal(cache.variant("math", "x", 0).drawn_again, 2)
        equal(cache.variant("math", "x", 0).review_notes(), formula["risk"])
        equal(
            cache.variant("text", "кит", 0).review_notes(), {"misread": "кот"}
        )
        save_cache(self.path, cache)
        equal(json.loads(self.path.read_text(encoding="utf-8")), raw)
        equal(load_cache(self.path), cache)
        require(not self.path.with_suffix(".tmp").exists())

    def test_stale_cache_is_ignored_before_validation(self) -> None:
        """Skip stale data before validating its contents."""
        self.path.write_text(
            '{"fingerprint":"old","items":{ "math":{"x":[]} }}',
            encoding="utf-8",
        )
        cache, fresh = resume_cache(self.path, "new")
        require(fresh)
        equal(cache.items, {"text": {}, "math": {}})
        equal(cache.fingerprint, "new")
        with raises(ValidationError):
            load_cache(self.path)

    def test_invalid_geometry_and_empty_variants_fail_on_load(self) -> None:
        """Reject invalid geometry and empty variant lists."""
        for variants in (
            [],
            [{**self.sample, "width": 0}],
            [{**self.sample, "height": -1}],
            [{**self.sample, "baseline": float("inf")}],
        ):
            with (
                self.subTest(variants=variants),
                raises(ValidationError),
            ):
                InkCache.model_validate({"items": {"text": {"x": variants}}})

    def test_variants_cycle_in_written_order(self) -> None:
        """Cycle through samples in writing order."""
        cache = InkCache.model_validate({
            "items": {
                "text": {"x": [self.sample, {**self.sample, "width": 22}]}
            }
        })
        equal(
            [cache.variant("text", "x", i).width for i in range(3)],
            [15, 22, 15],
        )

    def test_explicit_recognition_result_takes_priority_over_legacy_error_rate(
        self,
    ) -> None:
        """Prefer explicit recognition over legacy error rates."""
        require(
            InkVariant.model_validate({
                **self.sample,
                "cer": 0.25,
            }).recognition_warning
        )
        require(
            not (
                InkVariant.model_validate({
                    **self.sample,
                    "cer": 0.25,
                    "misread": False,
                }).recognition_warning
            )
        )
