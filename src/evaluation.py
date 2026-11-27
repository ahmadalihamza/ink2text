import csv
import hashlib
import json
from pathlib import Path
import statistics

from .dataset import select_split, write_json
from .inference import Recognizer
from .metrics import score


def read_result(folder, metadata, output_root):
    path = Path(output_root) / metadata["dataset"] / metadata["profile"] / metadata["model"]
    file = path / "metrics.json"
    if file.is_file():
        result = json.loads(file.read_text(encoding="utf-8"))
        if result.get("checkpoint") == metadata["checkpoint"] and result.get("run") == metadata["run"]:
            return path, result
    return path, None


def evaluate_model(folder, manifest, splits, output_root):
    recognizer = Recognizer(folder)
    info = recognizer.info
    if manifest["signature"] != info["dataset_signature"]:
        raise ValueError("The checkpoint and evaluation dataset have different manifests.")
    cfg = info["config"]
    test = select_split(splits["test"], cfg["samples_per_split"], cfg["seed"])
    if not test:
        raise ValueError("The held-out test set is empty.")
    root = Path(manifest["root"])
    recognizer.predict(root / test[0].path)  # Warm up the model before timing.
    rows = []
    for sample in test:
        result = recognizer.predict(root / sample.path)
        rows.append({
            "id": sample.id, "path": sample.path, "writer": sample.writer, "reference": sample.label,
            "prediction": result.text, "milliseconds": result.milliseconds,
            "exact": sample.label == result.text,
        })
    fields = ("model", "dataset", "profile", "run", "checkpoint", "parameter_count", "model_bytes",
              "training_seconds", "training_loss", "validation_loss")
    metrics = {field: info.get(field) for field in fields}
    metrics.update(score(rows))
    metrics.update({
        "mean_latency_ms": statistics.mean(row["milliseconds"] for row in rows),
        "median_latency_ms": statistics.median(row["milliseconds"] for row in rows),
        "dataset_signature": manifest["signature"],
        "test_signature": hashlib.sha256("\n".join(r["id"] for r in rows).encode("utf-8")).hexdigest(),
        "writers": len({row["writer"] for row in rows}),
    })
    destination = Path(output_root) / info["dataset"] / info["profile"] / info["model"]
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    scalars = {key: value for key, value in metrics.items() if not isinstance(value, (list, dict))}
    with (destination / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(scalars))
        writer.writeheader()
        writer.writerow(scalars)
    write_json(destination / "metrics.json", metrics)
    return destination, metrics


def comparison(output_root, dataset, profile):
    root = Path(output_root) / dataset / profile
    items = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(root.glob("*/metrics.json"))]
    if not items:
        return None
    if len({(row["dataset_signature"], row["test_signature"]) for row in items}) != 1:
        return None
    fields = ["model", "samples", "accuracy", "cer", "wer", "f1", "mean_latency_ms",
              "training_seconds", "parameter_count", "model_bytes"]
    records = [{field: item[field] for field in fields} for item in items]
    with (root / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(records)
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
    labels = [row["model"].replace("cnn_", "").replace("_", " ") for row in records]
    for axes_, field, label in zip(axes, ("accuracy", "cer", "wer"),
                                  ("Exact word accuracy", "Character error rate", "Word error rate")):
        axes_.barh(labels, [row[field] * 100 for row in records], color="#166B86")
        axes_.invert_yaxis()
        axes_.set_title(label)
        axes_.set_xlabel("%")
    fig.suptitle(f"{dataset.capitalize()} · {profile} · same held-out words")
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)
    return root / "comparison.csv"
