"""Метрики OCR по фиксированным карточкам. Эталон используется только здесь."""

from collections import Counter

import numpy as np

from aerovision.recognition import normalized


def edits(expected: str, actual: str) -> list[tuple[str, str]]:
    distance = [list(range(len(actual)+1))]
    for row, left in enumerate(expected, 1):
        previous = distance[-1]
        current = [row]
        for col, right in enumerate(actual, 1):
            current.append(min(current[-1]+1, previous[col]+1, previous[col-1]+(left != right)))
        distance.append(current)

    row, col = len(expected), len(actual)
    errors = []
    while row or col:
        value = distance[row][col]
        if row and col and value == distance[row-1][col-1] + (expected[row-1] != actual[col-1]):
            if expected[row-1] != actual[col-1]:
                errors.append((expected[row-1], actual[col-1]))
            row, col = row-1, col-1
        elif row and value == distance[row-1][col]+1:
            errors.append((expected[row-1], "∅"))
            row -= 1
        else:
            errors.append(("∅", actual[col-1]))
            col -= 1
    return errors


def summarize(results: list[dict]) -> tuple[dict, Counter]:
    counts = Counter()
    confusions = Counter()
    for item in results:
        expected = item["reference"]
        raw = normalized(item["raw"])
        accepted = item["accepted"]
        if expected is None:
            counts["negative"] += 1
            counts["negative_raw"] += bool(raw)
            counts["false_read"] += accepted is not None
            continue

        counts.update(positive=1, characters=len(expected))
        counts["raw_exact"] += raw == expected
        counts["exact"] += accepted == expected
        counts["wrong"] += accepted is not None and accepted != expected
        counts["refused"] += accepted is None
        differences = edits(expected, raw)
        counts["raw_errors"] += len(differences)
        counts["accepted_errors"] += len(edits(expected, accepted or ""))
        confusions.update(differences)

    def rate(a, b):
        return counts[a] / counts[b] if counts[b] else None

    names = ("positive", "negative", "characters", "raw_exact", "exact", "wrong", "refused",
             "negative_raw", "false_read", "raw_errors", "accepted_errors")
    return ({name: counts[name] for name in names} | {
        "raw_exact_rate": rate("raw_exact", "positive"),
        "exact_rate": rate("exact", "positive"),
        "wrong_rate": rate("wrong", "positive"),
        "refused_rate": rate("refused", "positive"),
        "false_read_rate": rate("false_read", "negative"),
        "raw_cer": rate("raw_errors", "characters"),
        "accepted_cer": rate("accepted_errors", "characters"),
    }), confusions


def paired(reference: list[dict], variant: list[dict], seed: int, resamples: int) -> dict:
    by_id = {item["id"]: item for item in reference if item["reference"] is not None}
    pairs = [(old["accepted"] == old["reference"], item["accepted"] == old["reference"])
             for item in variant if (old := by_id.get(item["id"])) is not None]
    prior, subsequent = np.asarray(pairs, dtype=np.int8).T
    difference = subsequent-prior
    choices = np.random.default_rng(seed).integers(0, len(difference), size=(resamples, len(difference)))
    lower, upper = np.percentile(difference[choices].mean(axis=1), [2.5, 97.5])
    return {"gained": int(np.count_nonzero(difference == 1)), "lost": int(np.count_nonzero(difference == -1)),
            "delta_exact": float(difference.mean()), "ci_low": float(lower), "ci_high": float(upper)}
