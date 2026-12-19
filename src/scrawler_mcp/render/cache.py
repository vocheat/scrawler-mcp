"""Read cached strokes and publish completed updates atomically.

Copyright 2026 Scrawler MCP contributors.
"""

import json
from pathlib import Path

from scrawler_mcp.domain.ink import InkCache


def load_cache(path: Path) -> InkCache:
    """Validate a completed cache before calculating layout.

    Returns:
        The validated stroke variants.

    """
    return InkCache.model_validate_json(path.read_text(encoding="utf-8-sig"))


def resume_cache(path: Path, fingerprint: str) -> tuple[InkCache, bool]:
    """Reuse only strokes for the current model and reference.

    Returns:
        Cached variants and whether the cache was rebuilt.

    """
    saved = (
        json.loads(path.read_text(encoding="utf-8-sig"))
        if path.exists()
        else {}
    )
    if saved.get("fingerprint") == fingerprint:
        return InkCache.model_validate(saved), False
    return InkCache(
        fingerprint=fingerprint, items={"text": {}, "math": {}}
    ), True


def save_cache(path: Path, cache: InkCache) -> None:
    """Preserve legacy keys and omit absent optional fields."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        cache.model_dump_json(by_alias=True, exclude_unset=True),
        encoding="utf-8",
    )
    temporary.replace(path)
