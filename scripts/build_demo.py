import csv
import json
from pathlib import Path
import re
import shutil

from src.config import ROOT
from src.dataset import load_manifest, write_json

EXPERIMENT = ROOT / "experiments/public/synthetic/development"
MODEL = "cnn_bilstm"


def main():
    dataset, _ = load_manifest(ROOT / "data/synthetic")
    metrics = json.loads((EXPERIMENT / MODEL / "metrics.json").read_text(encoding="utf-8"))
    if metrics["dataset_signature"] != dataset["signature"]:
        raise ValueError("Prepare the original synthetic dataset before exporting demo crops.")
    with (EXPERIMENT / MODEL / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        predictions = [row for row in csv.DictReader(stream) if re.fullmatch("[a-z]+", row["reference"])]
    chosen = []
    for exact, limit in (("True", 3), ("False", 2)):
        group = {}
        for row in predictions:
            if (row["exact"] == exact and row["prediction"] and row["reference"] not in group
                    and all(item["reference"] != row["reference"] for item in chosen)):
                group[row["reference"]] = row
        chosen.extend(list(group.values())[:limit])
    if not chosen:
        raise ValueError("The selected checkpoint has no usable examples.")
    gallery = ROOT / "assets/samples"
    gallery.mkdir(exist_ok=True)
    examples = []
    for row in chosen:
        filename = f"{row['reference']}.png"
        shutil.copyfile(Path(dataset["root"]) / row["path"], gallery / filename)
        fields = ("id", "writer", "reference", "prediction", "exact")
        examples.append({**{field: row[field] for field in fields}, "image": filename})
    write_json(gallery / "demo.json", {"dataset": "synthetic", "model": MODEL,
                                     "checkpoint": metrics["checkpoint"], "examples": examples})
    lines = [
        "# Backup Demonstration", "",
        "These saved BiLSTM predictions come from a held-out font in the synthetic development run.",
        f"Checkpoint file `{metrics['checkpoint']}`. The evaluation used {metrics['samples']} images.",
        "", "| Input | Test sample | Reference | Saved prediction |", "| --- | --- | --- | --- |",
        *[f"| [Crop](../assets/samples/{row['image']}) | `{row['id']}` | "
          f"`{row['reference']}` | `{row['prediction']}` |" for row in examples],
        "", "Open a crop, read its saved prediction, and show how a user could correct the text.",
        "Use the results slide to connect the sample errors to CER and WER.",
        "", "[Source prediction CSV](../experiments/public/synthetic/development/cnn_bilstm/predictions.csv)",
    ]
    (ROOT / "docs/backup-demo.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
