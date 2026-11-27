import argparse
from pathlib import Path

from src.config import MODELS, PROFILES, ROOT, config
from src.dataset import load_manifest
from src.training import train_model


def main():
    parser = argparse.ArgumentParser(description="Train Ink2Text models locally.")
    parser.add_argument("--model", choices=(*MODELS, "all"), default="cnn_bilstm")
    parser.add_argument("--profile", choices=PROFILES, default="quick")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/iam")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--samples-per-split", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = config(args.profile)
    for key in ("epochs", "samples_per_split"):
        value = getattr(args, key)
        if value is not None:
            if value < 1:
                parser.error(f"{key} must be positive.")
            cfg[key] = value
    if args.resume and args.model in {"all", "baseline"}:
        parser.error("Resume a single neural model.")
    if args.profile == "development" and args.dataset.resolve() == (ROOT / "data/iam").resolve():
        parser.error("The development profile is intended for the synthetic experiment.")
    try:
        manifest, splits = load_manifest(args.dataset)
        if args.profile == "development" and manifest["kind"] != "synthetic":
            raise ValueError("The development profile requires a synthetic dataset.")
        for name in MODELS if args.model == "all" else (args.model,):
            folder = train_model(name, args.profile, cfg, manifest, splits, args.checkpoints, args.resume)
            print(f"Saved {name}: {folder}", flush=True)
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
