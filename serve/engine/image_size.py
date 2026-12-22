"""Validate and measure normalized image bytes on the CPU for deterministic token counting."""
from __future__ import annotations

import io
import warnings

from serve.engine.vision import IMAGE_MAX_PIXELS, _decodes

# Formats emitted by Vision.normalize() / accepted by stb_image.
DECODER_FORMATS = ("JPEG", "PNG", "BMP", "GIF")


def can_measure_images() -> bool:
    """Whether Pillow is available to validate and measure image dimensions on the CPU."""
    try:
        from PIL import Image  # noqa: F401
        return True
    except ImportError:
        return False


def measure_image(data: bytes) -> tuple[int, int]:
    """Validate normalized image bytes and return `(width, height)`, enforcing `IMAGE_MAX_PIXELS` and pixel decode.

    Raises `ValueError` for corrupt, truncated, unrecognized, or oversized images so token-count endpoints reject
    bad inputs with the same 400 error as the engine's decoder.
    """
    from PIL import Image, UnidentifiedImageError

    with _decodes:
        try:
            Image.init()
            formats = [f for f in DECODER_FORMATS if f in Image.OPEN]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                im = Image.open(io.BytesIO(data), formats=formats)
            with im:
                width, height = im.size
                if width <= 0 or height <= 0:
                    raise ValueError("the image could not be read: invalid dimensions")
                if width * height > IMAGE_MAX_PIXELS:
                    raise ValueError(f"the image is {width}x{height} pixels; the limit is "
                                     f"{IMAGE_MAX_PIXELS >> 20} megapixels")
                im.load()
                return int(width), int(height)
        except ValueError:
            raise
        except Image.DecompressionBombError:
            raise ValueError(f"the image is larger than {IMAGE_MAX_PIXELS >> 20} megapixels") from None
        except UnidentifiedImageError:
            raise ValueError("the image could not be read: not a format this server decodes") from None
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
