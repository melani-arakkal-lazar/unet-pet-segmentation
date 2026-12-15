"""U-Net for binary pet / background segmentation (Ronneberger et al., 2015)."""
import tensorflow as tf
from tensorflow.keras import layers


def conv_block(x, filters):
    """Two 3x3 convolutions with batch norm and ReLU."""
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    return x


def build_unet(input_shape=(128, 128, 3), base_filters=32, depth=4):
    """Encoder-decoder with skip connections.

    Contracting path: conv_block + max pooling, filters double each level.
    Expanding path: transposed conv upsampling, concatenation with the
    matching encoder feature map (skip connection), then conv_block.
    Output: one sigmoid channel = probability that a pixel belongs to the pet.
    """
    inputs = layers.Input(shape=input_shape)
    skips, x = [], inputs

    for level in range(depth):
        x = conv_block(x, base_filters * 2 ** level)
        skips.append(x)
        x = layers.MaxPooling2D()(x)

    x = conv_block(x, base_filters * 2 ** depth)  # bottleneck
    x = layers.Dropout(0.3)(x)

    for level in reversed(range(depth)):
        x = layers.Conv2DTranspose(base_filters * 2 ** level, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, skips[level]])
        x = conv_block(x, base_filters * 2 ** level)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs, name="unet")
