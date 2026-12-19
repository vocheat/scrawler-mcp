"""Bind the rendering hooks required from the pinned Scrawler model.

Copyright 2026 Scrawler MCP contributors.
"""

from collections.abc import Callable
from typing import Any

from scrawler import formula, glyph_model, render


def _hook(owner: object, name: str) -> Callable[..., Any]:
    implementation = getattr(owner, name, None)
    if not callable(implementation):
        msg = (
            f"Scrawler-open lacks {name}. Check the model revision with "
            "install.py."
        )
        raise TypeError(msg)
    return implementation


smooth = _hook(render, "_smooth")
bezier = _hook(render, "_bezier")
polyline = _hook(formula, "_polyline")
raster = _hook(glyph_model, "_raster")
shape_features = _hook(glyph_model, "_shape_features")
stroke_share = _hook(glyph_model.GlyphPicker, "_stroke_share")
