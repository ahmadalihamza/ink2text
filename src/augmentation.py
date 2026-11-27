import cv2
import numpy as np


def augment(image, rng):
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-3, 3),
                                    rng.uniform(0.93, 1.03))
    matrix[0, 1] += rng.uniform(-0.04, 0.04)
    matrix[:, 2] += rng.uniform(-1.7, 1.7, size=2)
    transformed = cv2.warpAffine(image[..., 0], matrix, (width, height))
    if rng.random() < 0.30:
        y, x = np.indices((height, width), dtype=np.float32)
        y += np.sin(x / 13 + rng.uniform(0, 6)) * rng.uniform(0, 0.8)
        transformed = cv2.remap(transformed, x, y, cv2.INTER_LINEAR)
    transformed = transformed * rng.uniform(0.83, 1.12)
    transformed += rng.normal(0, 0.014, size=transformed.shape).astype(np.float32)
    return np.clip(transformed, 0.0, 1.0)[..., None]
