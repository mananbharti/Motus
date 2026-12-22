"""MOTUS: video input for AI agents.

Reads a video's packet sizes and sound on the CPU, looks at a few thumbnails, and decides which
frames a model should see before any model sees the video.
"""

from motus.branding import PROJECT_NAME, TAGLINE

__version__ = "0.1.0.dev0"

__all__ = ["PROJECT_NAME", "TAGLINE", "__version__"]
