"""Lucide SVG helpers for the dashboard's shared icon system."""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

ICON_DIRECTORY = Path(__file__).parent / "static" / "icons"
ICON_NAMES = frozenset(
    {
        "activity",
        "badge-check",
        "bell",
        "brain-circuit",
        "chart-no-axes-combined",
        "chart-pie",
        "clock-3",
        "credit-card",
        "file-spreadsheet",
        "gauge",
        "layers",
        "layout-dashboard",
        "scan-eye",
        "search",
        "settings",
        "target",
        "user-round",
        "users",
        "wifi",
    }
)


@lru_cache(maxsize=None)
def _icon_source(name: str) -> str:
    if name not in ICON_NAMES:
        raise ValueError(f"Unknown Lucide icon: {name}")
    return (ICON_DIRECTORY / f"{name}.svg").read_text(encoding="utf-8")


def lucide_svg(name: str, size: int = 20) -> str:
    """Return a trusted inline Lucide SVG at the requested display size."""
    if size < 1:
        raise ValueError("Icon size must be a positive integer.")
    source = _icon_source(name)
    source = source.replace('width="24"', f'width="{size}"', 1)
    source = source.replace('height="24"', f'height="{size}"', 1)
    class_name = f'class="lucide lucide-{name}"'
    source = source.replace(
        class_name,
        f'{class_name} aria-hidden="true" focusable="false"',
        1,
    )
    return source


@lru_cache(maxsize=None)
def lucide_mask_data_uri(name: str) -> str:
    """Return a base64 data URI suitable for CSS mask-image."""
    encoded = base64.b64encode(_icon_source(name).encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"
