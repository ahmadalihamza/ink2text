import pytest

from src.metrics import align, score


def test_align_insert_substitute_delete():
    assert align("cat", "cart") == [("c", "c"), ("a", "a"), (None, "r"), ("t", "t")]
    assert align("cat", "bat")[0] == ("c", "b")
    assert align("cat", "") == [("c", None), ("a", None), ("t", None)]


def test_cer_wer_accuracy_and_confusion():
    result = score([{"reference": "cat", "prediction": "cart"},
                    {"reference": "dog", "prediction": "dog"},
                    {"reference": "up", "prediction": ""}])
    assert result["cer"] == pytest.approx(3 / 8)
    assert result["wer"] == pytest.approx(2 / 3)
    assert result["accuracy"] == pytest.approx(1 / 3)
    assert result["insertions"] == 1 and result["deletions"] == 2
    assert result["precision"] == pytest.approx(6 / 7)
    assert result["recall"] == pytest.approx(6 / 8)
    assert {"reference": None, "prediction": "r", "count": 1} in result["confusion"]
    assert result["per_character"]["r"]["precision"] == 0
