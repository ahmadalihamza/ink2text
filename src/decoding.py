from itertools import groupby

import numpy as np


def greedy_ids(indices):
    """Merge adjacent repeats before removing blank index zero."""
    return [i for i, _ in groupby(indices) if i != 0]


def decode_logits(logits, vocabulary):
    return [vocabulary.decode(greedy_ids(row)) for row in np.argmax(logits, axis=-1)]
