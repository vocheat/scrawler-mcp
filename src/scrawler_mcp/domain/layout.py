"""Use the same scale on every page of a pagination plan.

Copyright 2026 Scrawler MCP contributors.
"""

from typing import Annotated

from pydantic import Field
from pydantic.dataclasses import dataclass

from .content import VALUE
from .document import Document, Page

MIN_SIZE_FACTOR = 0.76
MIN_DENSITY = 0.66


@dataclass(frozen=True, config=VALUE)
class LayoutScale:
    """Bind the handwriting size to the line density used to fit it."""

    size_factor: Annotated[float, Field(ge=MIN_SIZE_FACTOR, le=1)]
    density: Annotated[float, Field(ge=MIN_DENSITY, le=1)]


@dataclass(frozen=True, config=VALUE)
class PaginationPlan:
    """Keep the verified page breaks and their common scale together."""

    document: Document[Page]
    scale: LayoutScale
