<p align="center"><img src="assets/banner.svg" alt="U-Net pet segmentation" width="100%"></p>

> Pixel-wise segmentation of cats and dogs from their background with a U-Net trained on the Oxford-IIIT Pet Dataset.

## 🐾 The problem
Separate the pet from the background accurately despite variations in pose, lighting, fur texture and background clutter, using limited labelled data.

## 🧬 Method

```mermaid
flowchart LR
    I[Image 128×128×3] --> E1[Encoder 32] --> E2[64] --> E3[128] --> E4[256] --> B[Bottleneck 512]
    B --> D4[Decoder 256] --> D3[128] --> D2[64] --> D1[32] --> M[Pet mask]
    E1 -. skip .-> D1
    E2 -. skip .-> D2
    E3 -. skip .-> D3
    E4 -. skip .-> D4
```

- U-Net encoder-decoder: contracting path for feature extraction, expanding path for localisation, skip connections for fine boundary detail
- Image preprocessing and mask generation
- Data augmentation: rotation, flipping, scaling
- Evaluation with Intersection over Union (IoU) and pixel accuracy
- Visualisation of predicted masks as overlays against ground truth

## 🧰 Stack
Python · TensorFlow / Keras · NumPy · OpenCV · Matplotlib

## 🗂️ Data
[Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/): 37 cat and dog breeds with pixel-level trimap annotations.

## 💻 Code
A clean reimplementation (2026) of the coursework method, written with AI assistance. It is not the originally submitted code, and no accuracy numbers are claimed for it until it has been trained.

```
unet/model.py     U-Net: 4 encoder levels, bottleneck, 4 decoder levels with skip connections
unet/data.py      Oxford-IIIT Pet loading, trimap -> binary mask, augmentation
unet/losses.py    BCE + Dice loss, IoU metric
train.py          training with checkpointing, LR scheduling, early stopping
predict.py        image / ground truth / prediction overlay figure
tests/            unit tests (model shapes, mask conversion, IoU, augmentation)
```

### How it works
1. Each trimap (pet / background / border) becomes a binary mask: pet and border = 1, background = 0.
2. Images are resized to 128×128, normalised, and augmented with flips, 90° rotations and zoom.
3. The encoder halves the resolution and doubles the filters at each level; the decoder upsamples and concatenates the matching encoder features (skip connections) to recover sharp boundaries.
4. A sigmoid output gives a per-pixel pet probability, trained with binary cross-entropy + Dice loss.
5. Evaluation reports pixel accuracy and IoU on the test split.

### Run
```bash
pip install -r requirements.txt
python train.py --epochs 20          # downloads the dataset on first run
python predict.py --model unet_pets.keras
pytest tests
```
A free Google Colab GPU trains this in about 15 minutes.

## Documents
- [Project proposal](docs/project-proposal.pdf)
- [Scientific poster](docs/poster.pdf)

## Next steps
Attention U-Net, deeper encoders and transfer learning to improve accuracy on fine fur boundaries.

## Reference
Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.

*M.Sc. Intelligent Robotics, Deggendorf Institute of Technology, 2025*
