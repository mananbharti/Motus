"""What frames cost in the tokens of hosted models, against the examples those vendors publish."""

from __future__ import annotations

import pytest

from motus.frames import fit
from motus.tokens import VENDORS, roomiest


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


def test_mistral() -> None:
    mistral = VENDORS["mistral"]
    assert mistral.tokens(1024, 1024) == 1338  # ceil(1024 * 1024 / 784)
    assert mistral.tokens(1540, 1540) == 3025  # documented maximum
    assert mistral.tokens(3080, 1540) == 1513  # downscaled to a 1540-pixel long side


def test_pixels_that_cost_nothing_are_used() -> None:
    hd = (1280, 720)
    assert roomiest(VENDORS["claude"], *hd, 320) == 336  # 12 patches of 28 pixels
    assert roomiest(VENDORS["gpt-4o"], *hd, 320) == 512  # one tile
    assert roomiest(VENDORS["gemini"], *hd, 320) == 768  # any size costs the same
    assert roomiest(VENDORS["gemini"], 640, 360, 320) == 640  # never larger than the video
    assert roomiest(VENDORS["gemini"], 320, 180, 320) == 320
    for name, cost in VENDORS.items():
        for size in (hd, (720, 1280), (1920, 804), (500, 500)):
            side = roomiest(cost, *size, 320)
            assert side >= 320 and cost.tokens(*fit(*size, side)) == cost.tokens(
                *fit(*size, 320)
            ), name


def test_costs_by_tile_and_by_image() -> None:
    by_tile = VENDORS["gpt-4o"]  # worked out from the published rule
    assert by_tile.tokens(320, 180) == 85 + 170
    assert by_tile.tokens(1024, 1024) == 85 + 4 * 170  # shrunk to 768 x 768
    assert by_tile.tokens(4096, 1024) == 85 + 4 * 170  # shrunk to 2048 x 512
    assert VENDORS["gemini"].tokens(320, 180) == VENDORS["gemini"].tokens(1920, 1080) == 1120
