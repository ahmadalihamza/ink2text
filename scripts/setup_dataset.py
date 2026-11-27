import argparse
from pathlib import Path

from src.config import ROOT
from src.dataset import discover_iam, extract_iam_archive, prepare_manifest
from src.synthetic import prepare_synthetic


def main():
    parser = argparse.ArgumentParser(description="Prepare legally obtained IAM files or synthetic data.")
    parser.add_argument("--source", choices=("iam", "synthetic"), default="iam")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--archive", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, default=342)
    parser.add_argument("--variants", type=int, default=2)
    parser.add_argument("--words", type=int)
    args = parser.parse_args()
    root = args.directory or ROOT / "data" / args.source
    try:
        if args.source == "synthetic":
            if args.archive or args.variants < 1 or (args.words is not None and args.words < 1):
                parser.error("Synthetic mode accepts positive --variants/--words and no archive.")
            manifest = prepare_synthetic(root, args.variants, args.seed, args.words)
        else:
            for archive in args.archive:
                extract_iam_archive(archive, root)
            samples, invalid = discover_iam(root)
            manifest = prepare_manifest(root, samples, invalid, "iam", args.seed)
    except (FileNotFoundError, ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(f"{root / 'manifest.json'} ({manifest['kind']})")
    for split, rows in manifest["splits"].items():
        print(f"{split}: {len(rows):,} words, {len({row['writer'] for row in rows})} groups")
    print(f"Excluded records: {manifest['invalid']}")


if __name__ == "__main__":
    main()
