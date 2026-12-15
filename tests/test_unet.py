import numpy as np
import tensorflow as tf

from unet.data import augment, to_binary_mask
from unet.losses import iou_score
from unet.model import build_unet


def test_output_shape():
    model = build_unet((64, 64, 3), base_filters=8, depth=3)
    out = model(np.zeros((2, 64, 64, 3), np.float32))
    assert out.shape == (2, 64, 64, 1)


def test_binary_mask_from_trimap():
    trimap = tf.constant([[[1], [2], [3]]], tf.uint8)
    assert to_binary_mask(trimap).numpy().ravel().tolist() == [1.0, 0.0, 1.0]


def test_iou_perfect_and_empty_overlap():
    m = tf.ones((1, 4, 4, 1))
    assert abs(float(iou_score(m, m)) - 1.0) < 1e-5
    assert float(iou_score(m, tf.zeros_like(m))) < 1e-5


def test_augment_keeps_shapes():
    img, mask = augment(tf.random.uniform((128, 128, 3)), tf.ones((128, 128, 1)))
    assert img.shape == (128, 128, 3) and mask.shape == (128, 128, 1)
