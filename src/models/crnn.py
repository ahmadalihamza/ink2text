import tensorflow as tf


def build_model(name, cfg, classes):
    if name not in {"cnn_lstm", "cnn_bilstm", "cnn_bilstm_dropout"}:
        raise ValueError(f"Unknown neural model: {name}")
    layers = tf.keras.layers
    image = layers.Input((cfg["height"], cfg["width"], 1), name="word_image")
    features = image
    for index, filters in enumerate(cfg["filters"], 1):
        features = layers.Conv2D(filters, 3, padding="same", name=f"conv_{index}")(features)
        if index == 3:
            features = layers.BatchNormalization(name="batch_norm")(features)
        features = layers.ReLU(name=f"relu_{index}")(features)
        features = layers.MaxPooling2D((2, 2 if index < 3 else 1),
                                       name=f"pool_{index}")(features)
    # Permute (height, width, channels) into (width, height, channels).
    sequence = layers.Permute((2, 1, 3), name="width_as_time")(features)
    sequence = layers.Reshape((int(sequence.shape[1]), -1), name="scan_columns")(sequence)
    sequence = layers.Dense(cfg["projection"], activation="relu", name="projection")(sequence)
    for index in range(cfg["recurrent_layers"]):
        recurrent = layers.LSTM(cfg["units"], return_sequences=True, name=f"lstm_{index + 1}")
        if name != "cnn_lstm":
            recurrent = layers.Bidirectional(recurrent, name=f"bilstm_{index + 1}")
        sequence = recurrent(sequence)
    if name.endswith("_dropout"):
        sequence = layers.Dropout(cfg["dropout"], name="regularization")(sequence)
    logits = layers.Dense(classes, name="character_logits")(sequence)
    return tf.keras.Model(image, logits, name=name)


def configure_tensorflow(seed):
    tf.keras.utils.set_random_seed(seed)
    devices = tf.config.list_physical_devices("GPU")
    if devices:
        for device in devices:
            try:
                tf.config.experimental.set_memory_growth(device, True)
            except RuntimeError:
                pass
    else:
        try:
            tf.config.threading.set_intra_op_parallelism_threads(2)
            tf.config.threading.set_inter_op_parallelism_threads(2)
        except RuntimeError:
            pass
    return "GPU" if devices else "CPU"
