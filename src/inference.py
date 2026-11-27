from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .decoding import decode_logits
from .preprocessing import preprocess
from .vocabulary import Vocabulary


def read_bundle(folder):
    path = Path(folder) / "bundle.json"
    if not path.is_file():
        raise FileNotFoundError(f"Model metadata is missing at {path}. Train the model first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not (path.parent / data["checkpoint"]).is_file():
        raise FileNotFoundError(f"Model checkpoint is missing in {path.parent}.")
    return data


def discover_models(root):
    root = Path(root)
    bundles = []
    for path in sorted(root.glob("*/*/*/bundle.json")):
        try:
            bundles.append((path.parent, read_bundle(path.parent)))
        except (OSError, ValueError, KeyError):
            continue
    return bundles


@dataclass
class Prediction:
    text: str
    milliseconds: float


class Recognizer:
    def __init__(self, folder):
        self.info = read_bundle(folder)
        path = Path(folder) / self.info["checkpoint"]
        self.config = self.info["config"]
        self.vocab = Vocabulary(self.info["vocabulary"])
        self.baseline = self.info["model"] == "baseline"
        if self.baseline:
            import joblib

            self.model = joblib.load(path)
        else:
            import tensorflow as tf

            self.model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
            tensor_shape = (None, *self.model.input_shape[1:])

            @tf.function(input_signature=[tf.TensorSpec(tensor_shape, tf.float32)])
            def infer(batch):
                return self.model(batch, training=False)

            self._infer = infer

    def stages(self, source, denoise=False):
        return preprocess(source, self.config["height"], self.config["width"], denoise=denoise)

    def predict(self, source):
        start = perf_counter()
        if self.baseline:
            from .models.baseline import predict_baseline

            text = predict_baseline(self.model, source, self.config)
        else:
            batch = self.stages(source).normalized[None]
            logits = self._infer(batch).numpy()
            text = decode_logits(logits, self.vocab)[0]
        return Prediction(text, (perf_counter() - start) * 1000)

    def trace(self, source, denoise=False):
        if self.baseline:
            raise ValueError("CNN activations require a neural checkpoint.")
        import tensorflow as tf

        stages = self.stages(source, denoise)
        recurrent = "lstm" if self.info["model"] == "cnn_lstm" else "bilstm"
        recurrent += f"_{self.config['recurrent_layers']}"
        names = ("relu_1", "projection", recurrent, "character_logits")
        inspector = tf.keras.Model(self.model.inputs, [self.model.get_layer(n).output for n in names])
        maps, sequence, states, logits = [arr.numpy()[0] for arr in
                                         inspector([stages.normalized[None]], training=False)]
        probabilities = tf.nn.softmax(logits, axis=-1).numpy()
        return stages, maps, sequence, states, probabilities, decode_logits(logits[None], self.vocab)[0]
