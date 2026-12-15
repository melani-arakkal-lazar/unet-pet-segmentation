"""Oxford-IIIT Pet input pipeline.

The dataset's trimaps label each pixel 1 = pet, 2 = background, 3 = border.
They are turned into a binary mask: pet and border -> 1, background -> 0.
"""
import tensorflow as tf

IMG_SIZE = 128


def to_binary_mask(trimap):
    return tf.cast(tf.not_equal(trimap, 2), tf.float32)


def preprocess(sample, img_size=IMG_SIZE):
    image = tf.image.resize(sample["image"], (img_size, img_size)) / 255.0
    mask = tf.image.resize(sample["segmentation_mask"], (img_size, img_size), method="nearest")
    return image, to_binary_mask(mask)


def augment(image, mask):
    """Random flip, rotation by 90 degree steps, and scale (zoom-in crop)."""
    if tf.random.uniform(()) > 0.5:
        image, mask = tf.image.flip_left_right(image), tf.image.flip_left_right(mask)
    k = tf.random.uniform((), 0, 4, dtype=tf.int32)
    image, mask = tf.image.rot90(image, k), tf.image.rot90(mask, k)
    scale = tf.random.uniform((), 1.0, 1.25)
    size = tf.cast(tf.cast(tf.shape(image)[0], tf.float32) * scale, tf.int32)
    stacked = tf.concat([image, mask], axis=-1)
    stacked = tf.image.resize(stacked, (size, size), method="nearest")
    stacked = tf.image.random_crop(stacked, (IMG_SIZE, IMG_SIZE, 4))
    return stacked[..., :3], stacked[..., 3:]


def load_datasets(batch_size=32, img_size=IMG_SIZE, data_dir=None):
    import tensorflow_datasets as tfds  # imported here so the model/tests run without it

    (train, test), info = tfds.load(
        "oxford_iiit_pet", split=["train", "test"], with_info=True, data_dir=data_dir
    )
    autotune = tf.data.AUTOTUNE
    train = (
        train.map(lambda s: preprocess(s, img_size), num_parallel_calls=autotune)
        .cache()
        .shuffle(1000)
        .map(augment, num_parallel_calls=autotune)
        .batch(batch_size)
        .prefetch(autotune)
    )
    test = (
        test.map(lambda s: preprocess(s, img_size), num_parallel_calls=autotune)
        .batch(batch_size)
        .prefetch(autotune)
    )
    return train, test, info
