from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from src.preprocessing import fit_image, load_image, preprocess


def test_preserves_aspect_and_normalizes():
    gray = np.full((30, 120), 255, dtype=np.uint8)
    gray[10:20, 20:100] = 0
    result = preprocess(gray, 64, 256)
    assert abs(result.resized.shape[1] / result.resized.shape[0] - 8) < 0.2
    assert result.normalized.shape == (64, 256, 1)
    assert result.normalized.dtype == np.float32
    assert result.normalized.min() == 0.0 and result.normalized.max() == 1.0
    assert np.array_equal(preprocess(255 - gray).normalized, result.normalized)


def test_height_limited_scaling():
    resized, padded = fit_image(np.ones((80, 20), dtype=np.uint8), 64, 256)
    assert resized.shape == (60, 15)
    assert padded.shape == (64, 256)


def test_upload_validation():
    with pytest.raises(ValueError, match="valid PNG or JPEG"):
        load_image(b"bad data")
    with pytest.raises(ValueError, match="handwriting"):
        preprocess(np.full((10, 10), 255, dtype=np.uint8))
    blob = BytesIO()
    Image.new("RGBA", (5, 5), (0, 0, 0, 0)).save(blob, format="PNG")
    assert load_image(blob.getvalue())[0, 0].tolist() == [255, 255, 255]
