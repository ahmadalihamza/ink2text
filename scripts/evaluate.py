import argparse
from pathlib import Path

from src.config import MODELS, PROFILES, ROOT
from src.dataset import load_manifest
from src.evaluation import comparison, evaluate_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate on the same immutable held-out partition.")
    parser.add_argument("--model", choices=(*MODELS, "all"), default="cnn_bilstm")
    parser.add_argument("--profile", choices=PROFILES, default="quick")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/iam")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        manifest, splits = load_manifest(args.dataset)
        kind = manifest["kind"]
        output = args.output or ROOT / "experiments" / ("private" if kind == "iam" else "public")
        for name in MODELS if args.model == "all" else (args.model,):
            folder = args.checkpoints / kind / args.profile / name
            destination, metrics = evaluate_model(folder, manifest, splits, output)
            print(f"{name} [{kind}/{args.profile}] n={metrics['samples']} | "
                  f"accuracy={metrics['accuracy']:.2%} CER={metrics['cer']:.2%} "
                  f"WER={metrics['wer']:.2%} | {destination}", flush=True)
        comparison(output, kind, args.profile)
    except (FileNotFoundError, ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
