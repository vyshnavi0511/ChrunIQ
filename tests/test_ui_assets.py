from __future__ import annotations

import base64

from app.icons import ICON_DIRECTORY, ICON_NAMES, lucide_mask_data_uri, lucide_svg


def test_all_dashboard_icons_are_local_lucide_assets() -> None:
    for name in ICON_NAMES:
        svg_path = ICON_DIRECTORY / f"{name}.svg"
        assert svg_path.is_file()
        svg = lucide_svg(name, size=22)
        assert 'width="22"' in svg
        assert 'height="22"' in svg
        assert 'stroke="currentColor"' in svg
        assert 'aria-hidden="true"' in svg


def test_css_mask_uri_contains_the_same_svg_asset() -> None:
    data_uri = lucide_mask_data_uri("layout-dashboard")
    prefix, encoded = data_uri.split(",", maxsplit=1)

    assert prefix == "data:image/svg+xml;base64"
    assert b'lucide-layout-dashboard' in base64.b64decode(encoded)
