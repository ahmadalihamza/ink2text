from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
import pytest
import tensorflow as tf

from src.config import config
from src.dataset import Sample, write_json
from src.decoding import decode_logits, greedy_ids
from src.inference import Recognizer
from src.models.crnn import build_model
from src.models.ctc import CTCLoss
from src.training import ctc_subset
from src.vocabulary import Vocabulary, required_steps


def test_vocabulary_ctc_and_repeats():
    vocab = Vocabulary.from_labels(["bee", "bob"])
    assert vocab.characters == "beo"
    assert vocab.decode(vocab.encode("bee")) == "bee"
    assert greedy_ids([1, 1, 2, 0, 2, 2]) == [1, 2, 2]
    assert decode_logits(np.eye(4)[[[1, 1, 2, 0, 2]]], vocab) == ["bee"]
    assert required_steps("bee") == 4
    with pytest.raises(ValueError, match="Unsupported"):
        vocab.encode("z")
    rows = [Sample("1", "1", "bee", "1"), Sample("2", "2", "z", "1")]
    assert ctc_subset(rows, vocab, 3)[1] == {"unknown_character": 1, "too_long": 1}


@pytest.mark.parametrize("name", ["cnn_lstm", "cnn_bilstm", "cnn_bilstm_dropout"])
def test_neural_output_shape(name):
    model = build_model(name, config("smoke"), 9)
    assert model.input_shape == (None, 32, 128, 1)
    assert model.output_shape == (None, 32, 9)


def test_ctc_validates_targets():
    loss = CTCLoss()
    good = loss(tf.constant([[1, 2, 2, 0]]), tf.zeros((1, 4, 3)))
    assert np.isfinite(good.numpy())
    with pytest.raises(tf.errors.InvalidArgumentError, match="Insufficient"):
        loss(tf.constant([[1, 2, 2]]), tf.zeros((1, 3, 3)))
    with pytest.raises(tf.errors.InvalidArgumentError, match="trailing"):
        loss(tf.constant([[1, 0, 2]]), tf.zeros((1, 4, 3)))
    with pytest.raises(tf.errors.InvalidArgumentError, match="out of range"):
        loss(tf.constant([[1, 3]]), tf.zeros((1, 4, 3)))


def test_save_load_trace_and_prediction(tmp_path):
    with pytest.raises(FileNotFoundError, match="metadata"):
        Recognizer(tmp_path)
    cfg = config("smoke")
    write_json(tmp_path / "bundle.json", {
        "checkpoint": "word.keras", "vocabulary": "ab", "model": "cnn_bilstm", "config": cfg})
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        Recognizer(tmp_path)
    model = build_model("cnn_bilstm", cfg, 3)
    model.save(tmp_path / "word.keras")
    recognizer = Recognizer(tmp_path)
    blob = BytesIO()
    word = Image.new("RGB", (100, 32), "white")
    ImageDraw.Draw(word).text((6, 5), "ABBA", fill="black")
    word.save(blob, format="PNG")
    pred = recognizer.predict(blob.getvalue())
    assert set(pred.text) <= {"a", "b"} and pred.milliseconds > 0
    stages, maps, sequence, states, scores, text = recognizer.trace(blob.getvalue())
    assert stages.normalized.shape == (32, 128, 1)
    assert maps.shape[-1] == cfg["filters"][0]
    assert sequence.shape == (32, cfg["projection"])
    assert states.shape == (32, cfg["units"] * 2)
    assert np.allclose(scores.sum(axis=1), 1)
    assert text == pred.text
