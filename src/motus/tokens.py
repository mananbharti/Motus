"""Visual-token cost of frames for a target model, and fitting a frame plan to a token budget.

Many open VLMs (the Qwen-VL family among them) resize an image to multiples of a cell size and
spend one token per cell. ``GridCost`` models that resize (Qwen's ``smart_resize``: round each
side to the nearest multiple, then scale into ``[min_tokens, max_tokens]`` cells while keeping
the aspect ratio). Constants for a given model and runtime belong with whoever measured them:
the benchmark calibrates its own against the server's reported prompt tokens.

``VENDORS`` holds the rules that hosted models publish, for budgets given in a model's own
tokens. They are read from documentation, not measured; the address is with each entry.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from motus.allocator import Frame
from motus.frames import fit


@dataclass(frozen=True)
class GridCost:
    name: str
    cell: int  # pixels per token side, after any patch merging
    min_tokens: int
    max_tokens: int
    extra: int = 0  # tokens per image outside the grid (start and end markers)

    def size(self, width: int, height: int) -> tuple[int, int]:
        """The width and height the model resizes ``width x height`` to."""
        c = self.cell
        h = max(c, round(height / c) * c)
        w = max(c, round(width / c) * c)
        lo, hi = self.min_tokens * c * c, self.max_tokens * c * c
        if h * w > hi:
            beta = math.sqrt(height * width / hi)
            h = max(c, math.floor(height / beta / c) * c)
            w = max(c, math.floor(width / beta / c) * c)
        elif h * w < lo:
            beta = math.sqrt(lo / (height * width))
            h = math.ceil(height * beta / c) * c
            w = math.ceil(width * beta / c) * c
        return w, h

    def tokens(self, width: int, height: int) -> int:
        w, h = self.size(width, height)
        return (w // self.cell) * (h // self.cell) + self.extra

    def tier_cost(self, width: int, height: int) -> Callable[[int], int]:
        """Tokens for a frame of a ``width x height`` video sent at long side ``tier``."""
        return lambda tier: self.tokens(*fit(width, height, tier))


class Cost(Protocol):
    def tokens(self, width: int, height: int) -> int: ...


@dataclass(frozen=True)
class PatchCost:
    """Models that cover an image with square patches, partly filled ones included, and shrink
    it only when it is over a limit."""

    patch: int
    max_side: int
    max_patches: int
    factor: float = 1.0  # tokens billed per patch

    def _patches(self, width: int, height: int) -> tuple[int, int]:
        return math.ceil(width / self.patch), math.ceil(height / self.patch)

    def _fits(self, width: int, height: int) -> bool:
        w, h = self._patches(width, height)
        return max(w, h) * self.patch <= self.max_side and w * h <= self.max_patches

    def tokens(self, width: int, height: int) -> int:
        if not self._fits(width, height):
            long, short = max(width, height), min(width, height)
            lo, hi = 1, long  # the largest size of the same shape that fits
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                fits = self._fits(mid, max(round(mid * short / long), 1))
                lo, hi = (mid, hi) if fits else (lo, mid)
            width, height = lo, max(round(lo * short / long), 1)
        w, h = self._patches(width, height)
        return math.ceil(w * h * self.factor)


@dataclass(frozen=True)
class TileCost:
    """Models that shrink an image into a box, then count tiles of 512 pixels."""

    base: int
    tile: int

    def tokens(self, width: int, height: int) -> int:
        scale = min(1.0, 2048 / max(width, height))
        scale = min(scale, 768 / min(width, height)) if min(width, height) * scale > 768 else scale
        w, h = math.ceil(width * scale / 512 - 1e-9), math.ceil(height * scale / 512 - 1e-9)
        return self.base + self.tile * w * h


@dataclass(frozen=True)
class FlatCost:
    """Models that spend the same on every image, whatever its size."""

    each: int

    def tokens(self, width: int, height: int) -> int:
        return self.each


@dataclass(frozen=True)
class AreaCost:
    """Models that charge by image area, after limiting the longest side."""

    pixels_per_token: int
    max_side: int

    def tokens(self, width: int, height: int) -> int:
        scale = min(1.0, self.max_side / max(width, height))
        return math.ceil(width * height * scale * scale / self.pixels_per_token)


# As documented on 2026-12-23:
# https://platform.claude.com/docs/en/build-with-claude/vision
# https://developers.openai.com/api/docs/guides/images-vision
# https://ai.google.dev/gemini-api/docs/media-resolution
# https://docs.mistral.ai/inference/conversations/vision
VENDORS: dict[str, Cost] = {
    "claude": PatchCost(28, 2576, 4784),  # Claude 4.7 and later
    "claude-standard": PatchCost(28, 1568, 1568),  # earlier models
    "gpt": PatchCost(32, 2048, 2500, 1.2),  # GPT-5.2 to GPT-6 at detail "high"
    "gpt-4o": TileCost(85, 170),  # and GPT-4.1
    "gemini": FlatCost(1120),  # Gemini 3 at its default media resolution
    "gemini-low": FlatCost(280),
    "mistral": AreaCost(784, 1540),  # Mistral Large 3, Small 3.2, Medium 3 and Ministral 3
}


def roomiest(cost: Cost, width: int, height: int, side: int, most: int = 768) -> int:
    """The longest side, up to ``most``, at which a frame of a ``width x height`` video costs no
    more than at ``side``: prices go in steps, and pixels up to the next step are free."""
    price = cost.tokens(*fit(width, height, side))
    larger = range(side + 1, min(most, max(width, height)) + 1)
    free = (s for s in larger if cost.tokens(*fit(width, height, s)) <= price)
    return max(free, default=side)


def fit_tokens(
    frames: list[Frame],
    cap: int,
    cost: Callable[[int], int],
    ladder: Sequence[int],
    rank: Sequence[float] | None = None,
    fill: bool = False,
) -> list[Frame]:
    """Lower tiers, lowest ``rank`` first, until ``frames`` cost at most ``cap`` tokens.

    ``ladder`` lists the tiers a frame may take (the allocator's, already capped at the source
    size); ``rank`` defaults to each frame's novelty (pass the spatial detail when tiers follow
    it). Each step takes the lowest-ranked frame at the largest tier in use one rung down;
    frames are dropped (lowest rank first, keeping one) only once all sit on the lowest rung.

    With ``fill``, tokens left under the cap are spent too: the highest-ranked frame whose next
    rung still fits goes up one rung, again and again, so the set ends as close to the cap as
    the rungs allow without passing it.
    """
    rungs = sorted(set(ladder) | {f.tier for f in frames})
    r = [f.novelty for f in frames] if rank is None else list(rank)
    keep = sorted(range(len(frames)), key=lambda i: (r[i], frames[i].t))
    tier = {i: frames[i].tier for i in keep}
    total = sum(cost(t) for t in tier.values())
    while total > cap and tier:
        top = max(tier.values())
        if top > rungs[0]:
            i = next(i for i in keep if tier[i] == top)
            lower = max(x for x in rungs if x < top)
            total -= cost(top) - cost(lower)
            tier[i] = lower
        elif len(keep) > 1:
            i = keep.pop(0)
            total -= cost(tier.pop(i))
        else:
            break
    while fill and total <= cap:
        for i in reversed(keep):  # highest rank first
            up = [x for x in rungs if x > tier[i]]
            if up and total + cost(up[0]) - cost(tier[i]) <= cap:
                total += cost(up[0]) - cost(tier[i])
                tier[i] = up[0]
                break
        else:
            break  # no frame can go up a rung within the cap
    return [replace(frames[i], tier=tier[i]) for i in sorted(tier)]
