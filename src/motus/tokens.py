"""Visual-token cost of frames for a target model, and fitting a frame plan to a token budget.

Many open VLMs (the Qwen-VL family among them) resize an image to multiples of a cell size and
spend one token per cell. ``GridCost`` models that resize (Qwen's ``smart_resize``: round each
side to the nearest multiple, then scale into ``[min_tokens, max_tokens]`` cells while keeping
the aspect ratio). Constants for a given model and runtime belong with whoever measured them:
the benchmark calibrates its own against the server's reported prompt tokens.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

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


def fit_tokens(
    frames: list[Frame], cap: int, cost: Callable[[int], int], ladder: Sequence[int]
) -> list[Frame]:
    """Lower tiers, least novel frames first, until ``frames`` cost at most ``cap`` tokens.

    ``ladder`` lists the tiers a frame may take (the allocator's, already capped at the source
    size). Each step takes the least novel frame at the largest tier in use one rung down; frames
    are dropped (least novel first, keeping one) only once all of them sit on the lowest rung.
    """
    rungs = sorted(set(ladder) | {f.tier for f in frames})
    keep = sorted(range(len(frames)), key=lambda i: (frames[i].novelty, frames[i].t))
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
    return [replace(frames[i], tier=tier[i]) for i in sorted(tier)]
