from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "baseline": "HOG + SVM",
    "cnn_lstm": "CNN + LSTM + CTC",
    "cnn_bilstm": "CNN + BiLSTM + CTC",
    "cnn_bilstm_dropout": "CNN + BiLSTM + Dropout + CTC",
}
PROFILES = ("smoke", "quick", "full", "development")
SPLITS = ("train", "validation", "test")


def config(profile):
    with (ROOT / "configs/default.yaml").open() as stream:
        settings = yaml.safe_load(stream)
    if profile != "smoke":
        with (ROOT / "configs" / f"{profile}.yaml").open() as stream:
            settings.update(yaml.safe_load(stream))
    return settings
