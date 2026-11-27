import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config import MODELS, config
from src.dataset import load_manifest
from src.evaluation import evaluate_model
from src.inference import Recognizer
from src.synthetic import prepare_synthetic
from src.training import train_model


def smoke(workspace):
    dataset = workspace / "synthetic"
    prepare_synthetic(dataset, variants=1, word_limit=24)
    manifest, splits = load_manifest(dataset)
    for name in MODELS:
        folder = train_model(name, "smoke", config("smoke"), manifest, splits, workspace / "checkpoints")
        recognizer = Recognizer(folder)
        prediction = recognizer.predict(dataset / splits["test"][0].path)
        _, result = evaluate_model(folder, manifest, splits, workspace / "results")
        assert isinstance(prediction.text, str) and result["samples"] == len(splits["test"])
        print(f"{name}: save, reload, predict, evaluate OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run a four-model end-to-end synthetic smoke test.")
    parser.add_argument("--keep-at", type=Path, help="Save generated data and models at this directory.")
    args = parser.parse_args()
    if args.keep_at:
        smoke(args.keep_at)
    else:
        with TemporaryDirectory(prefix="ink2text-smoke-") as temporary:
            smoke(Path(temporary))


if __name__ == "__main__":
    main()
