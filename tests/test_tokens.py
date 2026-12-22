"""What frames cost in the tokens of hosted models, against the examples those vendors publish."""

from __future__ import annotations

import pytest

from motus.tokens import VENDORS


@pytest.mark.parametrize(
    ("size", "standard", "high"),
    [  # the table in Claude's vision guide
        ((200, 200), 64, 64),
        ((1000, 1000), 1296, 1296),
        ((1092, 1092), 1521, 1521),
        ((1920, 1080), 1560, 2691),
        ((2000, 1500), 1564, 3888),
        ((3840, 2160), 1560, 4784),
        ((1075, 1520), 33 * 47, 2145),  # the scanned page of its guide to coordinates
    ],
)
def test_claude(size: tuple[int, int], standard: int, high: int) -> None:
    assert VENDORS["claude-standard"].tokens(*size) == standard
    assert VENDORS["claude"].tokens(*size) == high
    assert VENDORS["claude-standard"].tokens(*size[::-1]) == standard


def test_gpt() -> None:
    assert VENDORS["gpt"].tokens(1024, 1024) == 1229
    assert VENDORS["gpt"].tokens(2048, 2048) == 3000


def test_costs_by_tile_and_by_image() -> None:
    by_tile = VENDORS["gpt-4o"]  # worked out from the published rule
    assert by_tile.tokens(320, 180) == 85 + 170
    assert by_tile.tokens(1024, 1024) == 85 + 4 * 170  # shrunk to 768 x 768
    assert by_tile.tokens(4096, 1024) == 85 + 4 * 170  # shrunk to 2048 x 512
    assert VENDORS["gemini"].tokens(320, 180) == VENDORS["gemini"].tokens(1920, 1080) == 1120
