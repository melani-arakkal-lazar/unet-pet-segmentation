"""Show image, ground truth and predicted mask overlay for test samples.

    python predict.py --model unet_pets.keras --n 4 --out predictions.png
"""
import argparse

import matplotlib.pyplot as plt
import tensorflow as tf

from unet.data import load_datasets
from unet.losses import bce_dice_loss, iou_score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unet_pets.keras")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--out", default="predictions.png")
    args = p.parse_args()

    model = tf.keras.models.load_model(
        args.model, custom_objects={"bce_dice_loss": bce_dice_loss, "iou_score": iou_score}
    )
    _, test, _ = load_datasets(batch_size=args.n, img_size=model.input_shape[1])
    images, masks = next(iter(test))
    preds = model.predict(images) > 0.5

    fig, axes = plt.subplots(args.n, 3, figsize=(9, 3 * args.n))
    for i in range(args.n):
        axes[i, 0].imshow(images[i]); axes[i, 0].set_title("Image")
        axes[i, 1].imshow(masks[i, ..., 0], cmap="gray"); axes[i, 1].set_title("Ground truth")
        axes[i, 2].imshow(images[i]); axes[i, 2].imshow(preds[i, ..., 0], alpha=0.5, cmap="jet")
        axes[i, 2].set_title("Prediction overlay")
        for ax in axes[i]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(args.out, dpi=120)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
