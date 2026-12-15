"""Train the U-Net on Oxford-IIIT Pet.

    python train.py --epochs 20 --batch-size 32
"""
import argparse

import tensorflow as tf

from unet.data import load_datasets
from unet.losses import bce_dice_loss, iou_score
from unet.model import build_unet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--out", default="unet_pets.keras")
    args = p.parse_args()

    train, test, _ = load_datasets(args.batch_size, args.img_size)
    model = build_unet((args.img_size, args.img_size, 3))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=bce_dice_loss,
        metrics=["binary_accuracy", iou_score],
    )
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(args.out, monitor="val_iou_score", mode="max", save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        tf.keras.callbacks.EarlyStopping(monitor="val_iou_score", mode="max", patience=6, restore_best_weights=True),
    ]
    model.fit(train, validation_data=test, epochs=args.epochs, callbacks=callbacks)
    loss, acc, iou = model.evaluate(test)
    print(f"Test pixel accuracy: {acc:.4f}  Test IoU: {iou:.4f}")


if __name__ == "__main__":
    main()
