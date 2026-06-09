"""Line-art extraction: photo/render anime image -> clean black line target.

Backends (cloned separately into weights/ or a vendored repo, see README):
  - anime2sketch : Mukosame/Anime2Sketch (MIT, easy)
  - anilines     : zhenglinpan/AniLines (anime-specific, higher quality)

The optimizer (senga.core) only needs the returned grayscale target tensor,
so backends are interchangeable behind `extract_lineart`.
"""

from .extract import extract_lineart

__all__ = ["extract_lineart"]
