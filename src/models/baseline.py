import random

import cv2
import numpy as np
from sklearn.svm import LinearSVC
from skimage.feature import hog

from ..preprocessing import fit_image, ink_region, preprocess
from ..synthetic import font_paths, render


def segment(ink):
    """Find runs of occupied columns, then trim each segment's vertical bounds."""
    foreground = ink >= max(12, round(int(ink.max()) * 0.20))
    occupied = foreground.any(axis=0)
    offsets = np.flatnonzero(np.diff(np.pad(occupied.astype(np.int8), 1)))
    regions = []
    for start, end in offsets.reshape(-1, 2):
        rows = np.flatnonzero(foreground[:, start:end].any(axis=1))
        if rows.size and foreground[:, start:end].sum() >= 4:
            regions.append(ink[rows[0]:rows[-1] + 1, start:end])
    return regions


def features(glyph):
    _, fitted = fit_image(glyph, 32, 32)
    shift = (32 - np.flatnonzero(fitted.any(axis=0))[-1] - 3) // 2
    centered = np.roll(fitted, max(0, shift), axis=1)
    return hog(centered, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))


def train_baseline(vocabulary, manifest, training_samples, seed):
    fonts = font_paths()
    if manifest["kind"] == "synthetic":
        train_groups = {word.writer for word in training_samples}
        fonts = [font for font in fonts if font.parent.name in train_groups]
    rng = random.Random(seed)
    rows, labels, skipped = [], [], []
    for char in vocabulary.characters:
        examples = []
        for font in fonts:
            for _ in range(14):
                try:
                    _, glyph = ink_region(np.asarray(render(char, font, rng)))
                except ValueError:
                    continue
                examples.append(features(glyph))
        if not examples:
            skipped.append(char)
        rows.extend(examples)
        labels.extend([char] * len(examples))
    if len(set(labels)) < 2:
        raise ValueError("The baseline needs glyph examples from at least two classes.")
    estimator = LinearSVC(C=1.0, max_iter=5000, random_state=seed)
    estimator.fit(np.asarray(rows), labels)
    return estimator, {
        "isolated_glyphs": len(rows), "unrenderable_characters": skipped,
        "fonts": [font.parent.name for font in fonts],
        "parameter_count": int(estimator.coef_.size + estimator.intercept_.size),
    }


def predict_baseline(estimator, source, cfg):
    ink = preprocess(source, cfg["height"], cfg["width"]).foreground
    height, width = ink.shape
    if max(height, width) > 512:
        scale = 512 / max(height, width)
        ink = cv2.resize(ink, (max(1, round(width * scale)), max(1, round(height * scale))))
    regions = segment(ink)
    return "".join(estimator.predict(np.asarray([features(glyph) for glyph in regions]))) if regions else ""
