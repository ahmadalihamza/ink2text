import json
import math
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np

from .augmentation import augment
from .config import MODELS
from .dataset import select_split, write_json
from .preprocessing import preprocess
from .vocabulary import Vocabulary, required_steps


def ctc_subset(samples, vocabulary, time_steps):
    kept, removed = [], {"unknown_character": 0, "too_long": 0}
    for sample in samples:
        if not set(sample.label).issubset(vocabulary.characters):
            removed["unknown_character"] += 1
        elif required_steps(sample.label) > time_steps:
            removed["too_long"] += 1
        else:
            kept.append(sample)
    return kept, removed


def batches(root, samples, vocabulary, cfg, training, batch_size):
    import tensorflow as tf

    height, width = cfg["height"], cfg["width"]
    encoded = [vocabulary.encode(sample.label) for sample in samples]
    max_length = max(map(len, encoded))
    labels = np.zeros((len(encoded), max_length), np.int32)
    for index, label in enumerate(encoded):
        labels[index, :len(label)] = label
    rng = np.random.default_rng(cfg["seed"])
    # Cache small runs in memory. Full IAM runs stream images in batches.
    cache = None
    if len(samples) * height * width * 4 <= 100_000_000:
        cache = np.stack([preprocess(root / row.path, height, width).normalized for row in samples])

    def iterator():
        order = rng.permutation(len(samples)) if training else np.arange(len(samples))
        for offset in range(0, len(order), batch_size):
            indices = order[offset:offset + batch_size]
            if cache is None:
                images = np.stack([preprocess(root / samples[i].path, height, width).normalized
                                   for i in indices])
            else:
                images = cache[indices]
            if training and cfg["augment"]:
                images = np.stack([augment(image, rng) for image in images])
            yield images, labels[indices]

    dataset = tf.data.Dataset.from_generator(iterator, output_signature=(
        tf.TensorSpec((None, height, width, 1), tf.float32),
        tf.TensorSpec((None, max_length), tf.int32),
    ))
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(math.ceil(len(samples) / batch_size)))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return dataset.with_options(options).prefetch(1)


def train_model(name, profile, cfg, manifest, splits, checkpoint_root, resume=False):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name}.")
    output = Path(checkpoint_root) / manifest["kind"] / profile / name
    output.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex[:12]
    root = Path(manifest["root"])
    selected = {split: select_split(partition, cfg["samples_per_split"], cfg["seed"])
                for split, partition in splits.items()}
    vocab = Vocabulary.from_labels(sample.label for sample in selected["train"])
    metadata = {
        "model": name, "profile": profile, "dataset": manifest["kind"],
        "dataset_signature": manifest["signature"], "config": cfg,
        "vocabulary": vocab.characters, "run": suffix,
        "selected_counts": {split: len(rows) for split, rows in selected.items()},
    }
    started = perf_counter()
    if name == "baseline":
        from .models.baseline import train_baseline

        if resume:
            raise ValueError("The SVM baseline trains in one fit and does not support resume.")
        estimator, details = train_baseline(vocab, manifest, selected["train"], cfg["seed"])
        filename = f"model-{suffix}.joblib"
        joblib.dump(estimator, output / filename)
        metadata.update(details, device="CPU")
    else:
        import tensorflow as tf

        from .models.crnn import build_model, configure_tensorflow
        from .models.ctc import CTCLoss

        device = configure_tensorflow(cfg["seed"])
        batch_size = min(cfg["batch_size"], 16) if device == "CPU" else cfg["batch_size"]
        filename = f"model-{suffix}.keras"
        file_path = output / filename
        history_file = f"history-{suffix}.json"
        architecture_file = f"architecture-{suffix}.txt"
        initial_epoch = 0
        previous_history = []
        if resume:
            bundle = output / "bundle.json"
            if not bundle.is_file():
                raise FileNotFoundError(f"No previous checkpoint in {output}.")
            previous = json.loads(bundle.read_text(encoding="utf-8"))
            same_cfg = {key: value for key, value in cfg.items() if key != "epochs"} == {
                key: value for key, value in previous["config"].items() if key != "epochs"}
            if not same_cfg or previous["dataset_signature"] != manifest["signature"]:
                raise ValueError("Resume requires the previous model settings and dataset.")
            model = tf.keras.models.load_model(output / previous["checkpoint"])
            initial_epoch = previous["best_epoch"]
            if initial_epoch >= cfg["epochs"]:
                raise ValueError("Increase --epochs beyond the best checkpoint epoch.")
            previous_history = json.loads((output / previous["history"]).read_text(encoding="utf-8"))
            previous_history = previous_history[:initial_epoch]
            started -= previous["training_seconds"]
        else:
            model = build_model(name, cfg, vocab.classes)
            model.compile(optimizer=tf.keras.optimizers.Adam(cfg["learning_rate"]), loss=CTCLoss())
        time_steps = model.output_shape[1]
        train, dropped_train = ctc_subset(selected["train"], vocab, time_steps)
        validation, dropped_val = ctc_subset(selected["validation"], vocab, time_steps)
        if not train or not validation:
            raise ValueError("No usable training or validation samples. Check width and vocabulary.")
        summary = []
        model.summary(print_fn=summary.append)
        (output / architecture_file).write_text("\n".join(summary), encoding="utf-8")
        best_previous = previous_history[-1]["val_loss"] if previous_history else None
        callbacks = [
            tf.keras.callbacks.TerminateOnNaN(raise_error=True),
            tf.keras.callbacks.ModelCheckpoint(str(file_path), monitor="val_loss",
                                               save_best_only=True, initial_value_threshold=best_previous),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2,
                                                min_lr=0.00001),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg["patience"]),
            tf.keras.callbacks.CSVLogger(str(output / f"training-{suffix}.csv")),
        ]
        history = model.fit(
            batches(root, train, vocab, cfg, True, batch_size),
            validation_data=batches(root, validation, vocab, cfg, False, batch_size),
            epochs=cfg["epochs"], initial_epoch=initial_epoch, callbacks=callbacks, verbose=2,
            shuffle=False,
        )
        rows = previous_history + [
            {"epoch": epoch + 1, **{key: float(values[index]) for key, values in history.history.items()}}
            for index, epoch in enumerate(history.epoch)
        ]
        if not all(np.isfinite(row["val_loss"]) for row in rows):
            raise ValueError("Non-finite validation loss. Check preprocessing and training settings.")
        write_json(output / history_file, rows)
        best = min(rows, key=lambda row: row["val_loss"])
        if not file_path.exists() and resume:
            filename = previous["checkpoint"]
        elif not file_path.exists():
            raise RuntimeError("Training did not produce a checkpoint.")
        metadata.update(
            history=history_file, architecture=architecture_file, device=device,
            parameter_count=model.count_params(), time_steps=time_steps, batch_size=batch_size,
            ctc_excluded={"train": dropped_train, "validation": dropped_val},
            ctc_samples={"train": len(train), "validation": len(validation)},
            best_epoch=best["epoch"], epochs_completed=rows[-1]["epoch"],
            training_loss=best["loss"], validation_loss=best["val_loss"],
        )
    metadata.update(checkpoint=filename, training_seconds=perf_counter() - started,
                    model_bytes=(output / filename).stat().st_size)
    write_json(output / "bundle.json", metadata)
    return output
