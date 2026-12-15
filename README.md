# Pet (Cat & Dog) Segmentation with U-Net

Pixel-wise segmentation of cats and dogs from their background with a U-Net trained on the Oxford-IIIT Pet Dataset.

## Goal
Separate the pet from the background accurately despite variations in pose, lighting, fur texture and background clutter, using limited labelled data.

## Methods
- U-Net encoder-decoder: contracting path for feature extraction, expanding path for localisation, skip connections for fine boundary detail
- Image preprocessing and mask generation
- Data augmentation: rotation, flipping, scaling
- Evaluation with Intersection over Union (IoU) and pixel accuracy
- Visualisation of predicted masks as overlays against ground truth

## Tools
Python · TensorFlow / Keras · NumPy · OpenCV · Matplotlib

## Data
[Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/): 37 cat and dog breeds with pixel-level trimap annotations.

## Documents
- [Project proposal](docs/project-proposal.pdf)
- [Scientific poster](docs/poster.pdf)

## Next steps
Attention U-Net, deeper encoders and transfer learning to improve accuracy on fine fur boundaries.

## Reference
Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.

*M.Sc. Intelligent Robotics, Deggendorf Institute of Technology, 2025*
