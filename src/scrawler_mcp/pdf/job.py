"""Persist the information needed to resume a PDF conversion.

Copyright 2026 Scrawler MCP contributors.
"""

from typing import Literal

from pydantic import BaseModel, Field

from scrawler_mcp.domain.layout import MIN_SIZE_FACTOR


class PdfOptions(BaseModel, frozen=True, strict=True, extra="forbid"):
    """Settings shared by PDF extraction, pagination and export."""

    pages: int = Field(default=0, ge=0, le=10_000)
    min_size_factor: float | None = Field(
        default=None, ge=MIN_SIZE_FACTOR, le=1
    )
    ocr: Literal["auto", "always", "off"] = "auto"
    ocr_lang: str = "rus+eng"
    seed: int = 42
    margin_mm: float = Field(default=6.0, ge=5, le=15)
    check_seeds: int = Field(default=2, ge=0, le=20)

    def merge(self, changes: "PdfOptions") -> "PdfOptions":
        """Keep saved options unless the caller supplied a new value.

        Returns:
            A copy with the explicitly supplied options applied.

        """
        return PdfOptions.model_validate(
            self.model_dump() | changes.model_dump(exclude_unset=True)
        )


class PdfRun(BaseModel, frozen=True, strict=True, extra="forbid"):
    """Arguments for one invocation of the PDF command."""

    arguments: list[str]
    prepare_only: bool


class PdfReference(BaseModel, frozen=True, strict=True, extra="forbid"):
    """Identify a saved handwriting sample or its transcription."""

    original: str
    sha256: str


class PdfJob(BaseModel, strict=True, extra="forbid"):
    """Versioned contents of the pdf-job.json manifest."""

    version: Literal[1] = 1
    input: str
    source_sha256: str
    options: PdfOptions = Field(default_factory=PdfOptions)
    runs: list[PdfRun] = Field(default_factory=list)
    extraction_options: dict[str, str] | None = None
    reference: list[PdfReference] | None = Field(
        default=None, min_length=2, max_length=2
    )

    def manifest_json(self) -> str:
        """Keep optional stages absent until their data is available.

        Returns:
            The serialized job and its run history.

        """
        absent = {
            field
            for field in ("reference", "extraction_options")
            if getattr(self, field) is None
        }
        return self.model_dump_json(indent=2, exclude=absent) + "\n"
