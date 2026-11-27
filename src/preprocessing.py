from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_PIXELS = 25_000_000
MAX_BYTES = 10 * 1024 * 1024


@dataclass
class ImageStages:
    original: np.ndarray
    grayscale: np.ndarray
    clean: np.ndarray
    foreground: np.ndarray
    resized: np.ndarray
    padded: np.ndarray
    normalized: np.ndarray


def load_image(source):
    if isinstance(source, (str, Path)):
        source = Path(source)
        if source.stat().st_size > MAX_BYTES:
            raise ValueError("Image is larger than 10 MB.")
    if isinstance(source, bytes):
        if len(source) > MAX_BYTES:
            raise ValueError("Image is larger than 10 MB.")
        source = BytesIO(source)
    try:
        with Image.open(source) as image:
            if image.format not in {"PNG", "JPEG"}:
                raise ValueError("Use a PNG or JPEG image.")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image exceeds 25 megapixels.")
            image = ImageOps.exif_transpose(image).convert("RGBA")
            border = Image.new("RGBA", image.size, "white")
            return np.asarray(Image.alpha_composite(border, image).convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The image could not be opened. Use a valid PNG or JPEG.") from exc


def ink_region(grayscale, denoise=False):
    clean = cv2.medianBlur(grayscale, 3) if denoise else grayscale
    edge = np.concatenate((clean[0], clean[-1], clean[:, 0], clean[:, -1]))
    ink = 255 - clean if np.median(edge) >= 128 else clean.copy()
    background = float(np.percentile(ink, 12))
    ink = np.clip(ink.astype(np.float32) - background, 0, 255).astype(np.uint8)
    peak = int(ink.max())
    threshold = max(12, round(peak * 0.16))
    y, x = np.where(ink >= threshold)
    if x.size < 5 or x.max() - x.min() < 1 or y.max() - y.min() < 1:
        raise ValueError("No clear handwriting was detected in this image.")
    return clean, ink[y.min():y.max()+1, x.min():x.max()+1]


def fit_image(image, height, width, margin=2):
    if height <= 2 * margin or width <= 2 * margin:
        raise ValueError("Image canvas is too small for its margin.")
    h, w = image.shape
    scale = min((height - 2 * margin) / h, (width - 2 * margin) / w)
    resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    padded = np.zeros((height, width), dtype=np.uint8)
    y = (height - resized.shape[0]) // 2
    padded[y:y + resized.shape[0], margin:margin + resized.shape[1]] = resized
    return resized, padded


def preprocess(source, height=64, width=256, denoise=False):
    original = source if isinstance(source, np.ndarray) else load_image(source)
    if original.dtype != np.uint8 or original.ndim not in (2, 3) or min(original.shape[:2]) < 2:
        raise ValueError("Image must be at least 2 × 2 pixels with 8-bit channels.")
    if original.ndim == 3 and original.shape[2] != 3:
        raise ValueError("An RGB image must have three channels.")
    gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY) if original.ndim == 3 else original
    clean, ink = ink_region(gray, denoise)
    resized, padded = fit_image(ink, height, width)
    normalized = padded[..., None].astype(np.float32) / 255.0
    return ImageStages(original, gray, clean, ink, resized, padded, normalized)
