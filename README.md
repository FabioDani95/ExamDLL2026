# ☕ Coffee Machine Component Inspector

An automated component detection system for coffee machines using **Deep Learning** and **Multi-Label Classification**.

> **Project for Deep Learning Lab**  
> **Author:** Fabio (PhD Student, USI)

---

## 📋 Project Overview

This project automatically inspects coffee machine images to identify which components are present or missing. Unlike traditional classification that assigns a single label (e.g., "Cat" or "Dog"), this system performs a **Multi-Label Classification**, acting as an automated checklist.

For each image, the model outputs **5 independent binary predictions** corresponding to the presence of critical components:

1. **Plastic Body** (Main housing)
2. **Lever** (Operating mechanism)
3. **Water Tank** (Reservoir)
4. **Drip Tray** (Collection tray)
5. **Capsule Container** (Pod storage)

### ❓ Why Is This Useful?

In the **remanufacturing** sector (restoring end-of-life products), the initial assessment is critical. A single coffee machine may be missing multiple parts simultaneously (e.g., *no water tank* AND *no drip tray*).

* **Standard Classification (Multi-Class):** Can only say "This is a Water Tank". Ineffective for complete machines.
* **Our Approach (Multi-Label):** "This image contains: Body (Yes), Lever (Yes), Tank (No), Tray (No), Container (Yes)".

This enables automated cost estimation for refurbishment and quality control.

---

## 📂 Dataset Structure

We do **not** use the standard folder-based structure (one folder per class) because one image belongs to multiple categories simultaneously. We use a CSV-based metadata approach.

### Directory Layout
```text
project_root/
├── data/
│   ├── images/          # All 3,000 images mixed together
│   │   ├── img_0001.jpg
│   │   ├── img_0002.jpg
│   │   └── ...
│   ├── train.csv        # 70% of data (Training)
│   ├── val.csv          # 15% of data (Validation)
│   └── test.csv         # 15% of data (Final Test)
```

### CSV Format (The "Bridge")

The CSV files map filenames to binary vectors (One-Hot encoded style):
```csv
filename,plastic_body,lever,water_tank,drip_tray,capsule_container
img_001.jpg,1,1,1,1,1
img_002.jpg,1,1,0,1,1
img_003.jpg,1,0,1,0,1
```

(1 = Present, 0 = Absent/Missing)

---

## 🧠 Model Architecture & Technical Details

The model is a Convolutional Neural Network (CNN) built from scratch using PyTorch, specifically designed for multi-label tasks.

### The Architecture (`src/model.py`)

- **Input:** Image resized to 224x224 (RGB).
- **Feature Extractor:** 3 Blocks of Conv2d → BatchNorm → ReLU → MaxPool.
- **Classifier:** Flatten → Linear (512) → Dropout → Linear (5).

### ⚠️ Critical Design Choice: BCEWithLogitsLoss

- The model output layer has **5 neurons** with **no activation function** (Raw Logits).
- **Training:** We use `nn.BCEWithLogitsLoss`. This function applies the Sigmoid activation internally combined with Binary Cross Entropy. This is numerically more stable than applying `sigmoid()` manually.
- **Inference:** We manually apply `torch.sigmoid(output)` to convert logits into probabilities $[0, 1]$.

---

## 🛠️ Installation & Setup

### 1. Dependencies

Create a virtual environment and install the required packages:
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

`requirements.txt` includes:
- `torch`, `torchvision` (Deep Learning)
- `numpy`, `pandas` (Data handling)
- `scikit-learn` (Advanced metrics)
- `Pillow` (Image processing)

### 2. Hardware Acceleration

The `config.py` file automatically detects and uses the best available hardware:

- **Apple Silicon (M1/M2/M3):** Uses `mps` (Metal Performance Shaders) for GPU acceleration.
- **NVIDIA GPUs:** Uses `cuda`.
- **CPU:** Fallback if no accelerator is found.

---

## 🚀 How to Run

### Step 1: Generate Dummy Data (Optional)

If you don't have the real dataset yet, use this script to generate black images and random CSV labels to test the pipeline.
```bash
python generate_dummy_data.py
```

### Step 2: Training

Starts the training loop. It automatically saves the model with the lowest validation loss.
```bash
python train.py
```

- **Output:** Saves `checkpoints/best_model.pth`.
- **Monitoring:** Prints Train/Val Loss at every epoch.

### Step 3: Evaluation

Runs the model on the Test Set (unseen data) and produces a detailed classification report.
```bash
python evaluate.py
```

### Step 4: Single Prediction (Demo)

To test the model on a single new image:
```bash
python predict.py --image data/images/img_0045.jpg
```

---

## 📊 Evaluation Metrics

Accuracy is misleading in Multi-Label tasks. We use the following metrics to evaluate performance:

### Precision & Recall (Per-Component):
- **Precision:** Avoids false alarms (e.g., saying "Lever is there" when it's missing).
- **Recall:** Avoids missing defects (e.g., failing to detect a missing tank).

### Hamming Loss:
The fraction of incorrect labels to the total number of labels. (Target: $< 0.05$).

### Exact Match Ratio (Subset Accuracy):
The percentage of images where ALL 5 components are predicted correctly. This is the strictest metric.

---

## ⚙️ Configuration & Hyperparameters

All settings are centralized in `config.py`.

- **Seed:** 42 (For reproducibility)
- **Batch Size:** 32
- **Learning Rate:** 0.001 (Adam Optimizer)
- **Epochs:** 20 (With early stopping logic)
- **Image Size:** 224 x 224
- **Threshold:** 0.5 (Probability threshold for "Present")

---

## 👨‍💻 Author

**Fabio**  
PhD Student in Data Science at USI  
Research Focus: Neurosymbolic AI for remanufacturing assessment.  
Co-Founder: Snaption (Industrial Digitalization Startup).

---

This project follows the Deep Learning Lab course guidelines, implementing a full MLOps pipeline with **Reproducibility**, **Validation Splits**, and **Checkpointing**.