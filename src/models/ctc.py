import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="Ink2Text")
class CTCLoss(tf.keras.losses.Loss):
    """Class 0 is blank. Zeros at the end of each label are padding."""

    def call(self, y_true, y_pred):
        targets = tf.cast(y_true, tf.int32)
        lengths = tf.math.count_nonzero(targets, axis=1, dtype=tf.int32)
        valid = tf.sequence_mask(lengths, tf.shape(targets)[1])
        repeats = tf.logical_and(valid[:, 1:], targets[:, 1:] == targets[:, :-1])
        minimum_steps = lengths + tf.reduce_sum(tf.cast(repeats, tf.int32), axis=1)
        time = tf.shape(y_pred)[1]
        tf.debugging.assert_equal(targets > 0, valid, message="Label padding must be trailing.")
        tf.debugging.assert_positive(lengths, message="CTC targets cannot be empty.")
        tf.debugging.assert_less(targets, tf.shape(y_pred)[2], message="Target class is out of range.")
        tf.debugging.assert_less_equal(minimum_steps, time, message="Insufficient CTC time steps.")
        return tf.nn.ctc_loss(
            labels=targets, logits=tf.cast(y_pred, tf.float32), label_length=lengths,
            logit_length=tf.fill(tf.shape(lengths), time), logits_time_major=False,
            blank_index=0,
        )
