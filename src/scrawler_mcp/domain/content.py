"""Immutable fragments, lines and space reserved for figures.

Copyright 2026 Scrawler MCP contributors.
"""

from typing import Annotated, Literal

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

VALUE = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
Identifier = Annotated[str, Field(pattern=r"^[^\s=]+$")]
Fragment = Annotated[str, Field(pattern=r"\S")]
PartKind = Literal["text", "math"]
FULL_WIDTH = 100.0
MIN_SIDE_WIDTH = 5
MAX_SIDE_WIDTH = 80


@dataclass(frozen=True, config=VALUE)
class Part:
    """Text or a formula drawn as a unit unless the formula wraps."""

    kind: PartKind
    text: Fragment
    space: Annotated[float, Field(gt=0)] = 1.0
    continuation: tuple[Fragment, ...] = ()

    def __post_init__(self) -> None:
        """Limit continuations to formulas split into several pieces.

        Raises:
            ValueError: A continuation is invalid for this fragment.

        """
        if self.continuation and (
            self.kind != "math" or len(self.continuation) == 1
        ):
            msg = "Only a formula can have two or more continuation fragments"
            raise ValueError(msg)


@dataclass(frozen=True, config=VALUE)
class Row:
    """Group fragments and preserve explicit line breaks."""

    parts: Annotated[tuple[Part, ...], Field(min_length=1)]
    number: bool = False
    break_before: bool = False


@dataclass(frozen=True, config=VALUE)
class Figure:
    """Reserve space beside a block or across its full width."""

    id: Identifier
    anchor: Identifier
    after: Literal["task_number", "block_start"] = "task_number"
    side: Literal["right", "left", "full"] = "right"
    width_pct: float = Field(
        default_factory=lambda data: (
            FULL_WIDTH if data.get("side") == "full" else 33.0
        )
    )
    height_mm: Annotated[float, Field(gt=0)] | None = None
    min_height_mm: Annotated[float, Field(ge=0)] = 40.0

    def __post_init__(self) -> None:
        """Check the width and height against the chosen side.

        Raises:
            ValueError: The reservation cannot fit its designated side.

        """
        if self.side == "full":
            if self.width_pct != FULL_WIDTH:
                msg = "width_pct must be 100 for side=full"
                raise ValueError(msg)
            if self.height_mm is None and not self.min_height_mm:
                msg = "a full-width figure must have a positive height"
                raise ValueError(msg)
        elif not MIN_SIDE_WIDTH <= self.width_pct <= MAX_SIDE_WIDTH:
            msg = "width_pct must be 5 to 80 for a side figure"
            raise ValueError(msg)
