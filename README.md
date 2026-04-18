# Detecting Fake and Real Images Using Convolutional Neural Networks (CNNs)

> **Department of Computer Science — Princess Nourah Bint Abdulrahman University**
> Introduction to Deep Learning CAI 421 — Group 3

---

## Project Overview

This project builds and evaluates a CNN-based image classifier to distinguish between real (camera-captured) photographs and AI-generated fake images. Using transfer learning with a pretrained ResNet-18 architecture on the CIFAKE dataset, the model achieved **98% accuracy** on the test set with balanced performance across both classes.

---

## Project Files

| File | Description |
|------|-------------|
| `fakeReal2.ipynb` | Main Jupyter notebook containing all code |
| `DL_project_paper.pdf` | Project report |

---

## Dataset

- **Name:** CIFAKE — Real and AI-Generated Synthetic Images
- **Source:** [Kaggle — birdy654/cifake-real-and-ai-generated-synthetic-images](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
- **Classes:** `FAKE` (AI-generated), `REAL` (authentic photographs)
- **Size:** 100,000 training images + 20,000 test images

The dataset is automatically downloaded in the notebook using `kagglehub`.

---

## Requirements

```bash
pip install kagglehub tqdm torch torchvision scikit-learn matplotlib numpy
```

> The notebook is designed to run on **Google Colab** with GPU support.

---

## How to Run

Run the notebook cells in the following order:

| Step | Cell | Description |
|------|------|-------------|
| 1 | Cell 0 | Install `kagglehub` and `tqdm` |
| 2 | Cell 1 | Import libraries, set random seed, detect device (CPU/GPU) |
| 3 | Cell 2 | Download CIFAKE dataset via `kagglehub` |
| 4 | Cell 3 | Define image transforms — resize to 224×224, normalize with ImageNet stats |
| 5 | Cell 4 | Load base train and test datasets using `ImageFolder` |
| 6 | Cell 5 | Stratified train/validation split (80% train, 20% val) |
| 7 | Cell 6 | Build DataLoaders (batch size 64, num_workers 2) |
| 8 | Cell 7 | Load pretrained ResNet-18, replace final FC layer with 2-class output |
| 9 | Cell 8 | Define evaluation helper (loss, accuracy, precision, recall, F1) |
| 10 | Cell 9 | Train for 10 epochs with Adam optimizer and CrossEntropy loss |
| 11 | — | Plot accuracy and loss curves (train vs. validation) |
| 12 | — | Evaluate on test set — classification report + confusion matrix |
| 13 | — | Save model weights to `resnet18_cifake.pth` |

---

## Model Architecture

- **Base model:** ResNet-18 pretrained on ImageNet
- **Modification:** Final fully connected layer replaced with `Linear(512, 2)`
- **Loss function:** CrossEntropyLoss
- **Optimizer:** Adam (lr = 1e-4)
- **Epochs:** 10
- **Image size:** 224 × 224

---

## Results

| Metric | Score |
|--------|-------|
| Test Accuracy | 98% |
| Precision (macro) | 0.98 |
| Recall (macro) | 0.98 |
| F1-Score (macro) | 0.98 |

Performance is balanced between the FAKE and REAL classes, with stable training and validation curves indicating no overfitting.

---

## Important Notes

- **GPU recommended:** Training on CPU is significantly slower.
- **No data augmentation:** The current pipeline uses basic preprocessing only. Adding augmentation (flips, rotations) may further improve generalization.
- **No early stopping:** The model trains for the full 10 epochs regardless of validation performance.
- **Saved model:** After training, weights are saved to `resnet18_cifake.pth` for reuse without retraining.

---

## Authors

| Name | Email |
|------|-------|
| Deem Alrashoud | 445008860@pnu.edu.sa |
| Jumana Majid Assweed | 445008859@pnu.edu.sa |
| Latifah Altuririy | 445008857@pnu.edu.sa |
| Layan Alfaris | 445008911@pnu.edu.sa |
