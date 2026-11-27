from collections import Counter


def align(reference, prediction):
    """Return optimal edit pairs, with None representing a gap."""
    m, n = len(reference), len(prediction)
    costs = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        costs[i][0] = i
    for j in range(n + 1):
        costs[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            costs[i][j] = min(costs[i - 1][j] + 1, costs[i][j - 1] + 1,
                              costs[i - 1][j - 1] + (reference[i - 1] != prediction[j - 1]))
    pairs = []
    i, j = m, n
    while i or j:
        if i and j and costs[i][j] == (
            costs[i - 1][j - 1] + (reference[i - 1] != prediction[j - 1])
        ):
            pairs.append((reference[i - 1], prediction[j - 1]))
            i -= 1
            j -= 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            pairs.append((reference[i - 1], None))
            i -= 1
        else:
            pairs.append((None, prediction[j - 1]))
            j -= 1
    return list(reversed(pairs))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def prf(tp, fp, fn):
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    return {"precision": precision, "recall": recall,
            "f1": ratio(2 * precision * recall, precision + recall)}


def score(rows):
    pairs = Counter()
    truth_chars = word_edits = truth_words = exact = 0
    for row in rows:
        truth, prediction = row["reference"], row["prediction"]
        pairs.update(align(truth, prediction))
        word_reference = truth.split()
        truth_words += len(word_reference)
        word_edits += sum(a != b for a, b in align(word_reference, prediction.split()))
        truth_chars += len(truth)
        exact += truth == prediction
    correct = sum(count for (a, b), count in pairs.items() if a == b)
    substitutions = sum(count for (a, b), count in pairs.items() if a != b and a and b)
    insertions = sum(count for (a, _), count in pairs.items() if a is None)
    deletions = sum(count for (_, b), count in pairs.items() if b is None)
    chars = sorted({char for pair in pairs for char in pair if char is not None})
    per_char = {}
    references, predictions = Counter(), Counter()
    for (a, b), count in pairs.items():
        references[a] += count
        predictions[b] += count
    for char in chars:
        tp = pairs[char, char]
        per_char[char] = {**prf(tp, predictions[char] - tp, references[char] - tp),
                          "support": references[char]}
    return {
        "samples": len(rows), "exact_matches": exact, "accuracy": ratio(exact, len(rows)),
        "cer": ratio(substitutions + insertions + deletions, truth_chars),
        "wer": ratio(word_edits, truth_words),
        "substitutions": substitutions, "insertions": insertions, "deletions": deletions,
        **prf(correct, substitutions + insertions, substitutions + deletions),
        "per_character": per_char,
        "confusion": [{"reference": a, "prediction": b, "count": count}
                      for (a, b), count in pairs.most_common()],
    }
