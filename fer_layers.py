"""Serializable input preparation for saved emotion models.

Every network in this project accepts raw image pixels in the 0–255 range.
The layer below is the step that differs by architecture:

- rescale: divide by 255 for networks trained from scratch
- vgg: convert RGB to BGR and subtract the ImageNet channel means
- torch: scale to [-1, 1], which is what ResNet v2 expects
- efficientnet: cast to float only. EfficientNet already rescales internally,
  and its public preprocess_input function is intentionally a no-op.

Geometric augmentation is a separate stack of layers. This layer runs the
same way in training and in the web app, so inference cannot forget a step.
"""

import keras
import tensorflow as tf


@keras.saving.register_keras_serializable(package="affect", name="InputPrep")
class InputPrep(keras.layers.Layer):
    def __init__(self, kind="rescale", **kwargs):
        super().__init__(**kwargs)
        if kind not in {"rescale", "vgg", "torch", "efficientnet"}:
            raise ValueError(f"Unknown preprocessing kind: {kind}")
        self.kind = kind

    def call(self, images):
        x = tf.cast(images, tf.float32)
        if self.kind == "rescale":
            return x / 255.0
        if self.kind == "vgg":
            # Keras VGG preprocess uses caffe mode: RGB -> BGR, then mean subtraction.
            channels = tf.shape(x)[-1]
            x = tf.cond(
                tf.equal(channels, 3),
                lambda: x[..., ::-1],
                lambda: x,
            )
            mean = tf.constant([103.939, 116.779, 123.68], dtype=tf.float32)
            return x - mean
        if self.kind == "torch":
            return (x / 127.5) - 1.0
        return x

    def get_config(self):
        config = super().get_config()
        config.update({"kind": self.kind})
        return config
