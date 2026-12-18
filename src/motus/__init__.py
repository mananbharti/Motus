"""MOTUS: codec-domain video input allocation for AI agents.

Reads a video's compressed bitstream and audio track on CPU and decides which frames a
vision-language model should see, and at what resolution, before any model sees a pixel.
"""

from motus.branding import PROJECT_NAME, TAGLINE

__version__ = "0.1.0.dev0"

__all__ = ["PROJECT_NAME", "TAGLINE", "__version__"]
