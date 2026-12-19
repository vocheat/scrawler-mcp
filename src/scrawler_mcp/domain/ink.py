"""Validate the JSON exchanged by the worker and the renderer.

Copyright 2026 Scrawler MCP contributors.
"""

from typing import Annotated

from pydantic import BaseModel, Field

from .content import Fragment, PartKind


class InkVariant(
    BaseModel, frozen=True, strict=True, extra="forbid", allow_inf_nan=False
):
    """Store one rendering of a fragment and its quality signals."""

    width: float = Field(gt=0)
    height: float = Field(gt=0)
    baseline: float
    path: Fragment | None = None
    risk: dict[str, list[str] | bool] = Field(default_factory=dict)
    drawn_again: int = Field(default=0, ge=0, alias="drawn again")
    reroll: int = Field(default=0, ge=0)
    cer: float = Field(default=0, ge=0)
    guess: str = ""
    misread: bool | None = None

    @property
    def recognition_warning(self) -> bool:
        """Fall back to the error rate in older caches."""
        return bool(self.cer) if self.misread is None else self.misread

    def review_notes(self) -> dict[str, list[str] | bool | str]:
        """Combine formula risks and text recognition mismatches.

        Returns:
            Recorded risks and any incorrect transcription.

        """
        notes: dict[str, list[str] | bool | str] = {**self.risk}
        if self.misread is True:
            notes["misread"] = self.guess
        return notes


Variants = Annotated[list[InkVariant], Field(min_length=1)]


class InkCache(BaseModel, strict=True, extra="forbid"):
    """Index variants by fragment kind and original text."""

    fingerprint: str | None = None
    items: dict[PartKind, dict[Fragment, Variants]]

    def variant(
        self, kind: PartKind, text: str, occurrence: int
    ) -> InkVariant:
        """Cycle through the saved variants of a repeated fragment.

        Returns:
            The variant at the cyclic occurrence index.

        """
        variants = self.items[kind][text]
        return variants[occurrence % len(variants)]
