# Medical Imaging Self-Supervised Learning with SimSiam

## Project Description
This project aims to develop a self-supervised learning (SSL) application for medical image analysis using the SimSiam framework. The goal is to train an agent with thousands of medical scans (X-ray, MRI, CT scans) to detect issues like cancer, tumors, and rare diseases, even with limited labeled data. The entire process is designed to be runnable on a consumer-grade GPU like an NVIDIA RTX 3050.

## Features
-   **Self-Supervised Learning**: Leverages the SimSiam architecture to learn robust representations from unlabeled medical images.
-   **Medical Image Handling**: Includes utilities for processing DICOM, NIfTI, and other common medical image formats.
-   **Optimized for Consumer GPUs**: Strategies implemented for efficient training on resource-constrained hardware (e.g., RTX 3050).
-   **Modular Design**: Clear separation of concerns for models, datasets, augmentations, and training/evaluation scripts.
-   **Linear Probing Evaluation**: A method to evaluate the quality of learned representations using a small labeled dataset.

## Project Structure
```
medical_imaging_ssl/
├── data/
│   ├── raw/                  # Original, unprocessed medical images
│   ├── processed/            # Preprocessed images (e.g., .npy files)
├── src/
│   ├── models/
│   │   ├── simsiam.py        # Implementation of the SimSiam model
│   │   └── backbone.py       # ResNet backbone for feature extraction
│   ├── datasets/
│   │   └── medical_dataset.py# Custom PyTorch Dataset for medical images
│   ├── utils/
│   │   ├── transforms.py     # Standard image transformations
│   │   └── augmentation.py   # SimSiam-specific data augmentations
│   ├── train_simsiam.py      # Main script for training the SimSiam model
│   └── evaluate.py           # Script for linear probing evaluation
├── notebooks/                # For exploratory data analysis and prototyping
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
```

## Setup

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd medical_imaging_ssl
```

### 2. Create a virtual environment and install dependencies
It's recommended to use a virtual environment to manage dependencies.
```bash
python -m venv venv
.\venv\Scripts\activate   # On Windows
source venv/bin/activate  # On macOS/Linux

pip install -r requirements.txt
```

## Data Preparation

1.  **Place Raw Data**: Put your raw medical images (e.g., `.dcm`, `.nii.gz`) into the `data/raw/` directory.
2.  **Preprocess Data**: You will need to write a script (e.g., in a `notebooks/` folder or a separate `data_preprocessing.py` script) to:
    *   Read medical image formats (e.g., using `pydicom`, `nibabel`).
    *   Apply necessary preprocessing steps (rescaling, windowing, normalization, resizing).
    *   Save the processed images as `.npy` files (or another efficient format) into the `data/processed/` directory. Each `.npy` file should typically represent a single 2D image (e.g., a slice from a 3D scan).

    *Example preprocessing steps would involve converting DICOM pixel data to Hounsfield units (for CT), applying windowing, and then normalizing pixel intensities to a [0, 1] or [-1, 1] range.* Make sure the images are single-channel and Float32.

## Training SimSiam Model
To train the SimSiam model, run the `train_simsiam.py` script. Ensure your processed data is in `data/processed/`.

```bash
python src/train_simsiam.py \
    --data_dir data/processed/ \
    --image_size 224 \
    --num_channels 1 \
    --backbone resnet18 \
    --batch_size 32 \
    --epochs 100 \
    --learning_rate 0.05 \
    --num_workers 4 \
    --use_amp \
    --save_interval 10 \
    --mean 0.5 \
    --std 0.5
```

**Key arguments to consider for optimization on RTX 3050:**
-   `--batch_size`: Start small (e.g., 16-32) and increase if memory allows.
-   `--image_size`: Start with 128 or 224. Larger images consume more VRAM.
-   `--use_amp`: **Highly recommended** to enable Automatic Mixed Precision for significant memory and speed benefits.
-   `--backbone`: `resnet18` is a good starting point for memory efficiency.

## Evaluation (Linear Probing)
After training SimSiam, you can evaluate the learned representations by training a linear classifier on top of the frozen backbone. You will need a small dataset with labels for this step.

```bash
python src/evaluate.py \
    --pretrained_path simsiam_checkpoint_epoch_100.pth \
    --train_data_dir data/processed_labeled_train/ \
    --val_data_dir data/processed_labeled_val/ \
    --image_size 224 \
    --num_channels 1 \
    --backbone resnet18 \
    --batch_size 32 \
    --linear_probe_epochs 50 \
    --learning_rate 0.1 \
    --num_workers 4 \
    --num_classes 2 \
    --mean 0.5 \
    --std 0.5
```

**Note**: You will need to create `data/processed_labeled_train/` and `data/processed_labeled_val/` directories containing preprocessed *labeled* images (e.g., `.npy` files) and ensure `LabeledMedicalDataset` (or a similar custom dataset) is set up to load both images and their corresponding labels.

## Future Work
-   Implement more advanced medical image-specific data augmentations (e.g., elastic deformations).
-   Explore different backbone architectures (e.g., EfficientNet, specialized medical image backbones).
-   Integrate with MLOps tools for experiment tracking and model management.
-   Develop specific preprocessing scripts for DICOM/NIfTI to streamline data ingestion.
