import argparse
import json
from pathlib import Path

from src.config import ROOT
from src.dataset import load_manifest, statistics, write_json


def main():
    parser = argparse.ArgumentParser(description="Inspect a prepared dataset manifest.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/iam")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        summary = statistics(*load_manifest(args.dataset))
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    if args.output:
        write_json(args.output, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
