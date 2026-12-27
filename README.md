# LeafShield — Plant Disease Detector

A deep learning web application built with **TensorFlow/Keras** and **Streamlit** that detects plant diseases from leaf images across **23 classes** (Apple, Corn, Bell Pepper, Potato, and Tomato).

## Project Structure

```text
leafshield-plant-disease-detector/
├── app.py                        # Streamlit web application (LeafShield UI)
├── project.py                    # Main CNN training script (40 epochs)
├── split_data.py                 # Splits Dataset/ into 70/15/15 train/validate/test
├── chan.py                       # Alternate CNN training script (Windows paths)
├── merge_model.py                # Reassembles plant_classifier.keras from part1 & part2
├── accuracy.png                  # Training vs. validation accuracy curve
├── loss.png                      # Training vs. validation loss curve
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore rules
└── README.md                     # Project documentation
```

And attached to the **[v1.0.0 GitHub Release](https://github.com/Vanshhk/leafshield-plant-disease-detector/releases/tag/v1.0.0)**:

- `plant_classifier.keras.part1` — Trained CNN model, Part 1 (74.97 MiB)
- `plant_classifier.keras.part2` — Trained CNN model, Part 2 (74.97 MiB)

> **Why is the model split into two parts?**  
> `plant_classifier.keras` is ~150 MiB, which exceeds GitHub's 100 MB per-file limit for git commits. Both parts are hosted as binary assets on [Release v1.0.0](https://github.com/Vanshhk/leafshield-plant-disease-detector/releases/tag/v1.0.0). Run `python merge_model.py` after downloading both files to reconstruct and SHA-256 verify the original model.

## Supported Classes (23)

- **Apple:** Apple Scab, Black Rot, Cedar Apple Rust, Healthy
- **Corn:** Cercospora Leaf Spot (Gray Leaf Spot), Common Rust, Northern Leaf Blight, Healthy
- **Pepper Bell:** Bacterial Spot, Healthy
- **Potato:** Early Blight, Late Blight, Healthy
- **Tomato:** Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites (Two-spotted Spider Mite), Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy

## Training Results

The CNN model was trained for **40 epochs** on 256×256 RGB leaf images with data augmentation (rotation, zoom, shear, horizontal flip), reaching **~97–98% validation accuracy**.

| Accuracy | Loss |
| :---: | :---: |
| ![Model Accuracy](accuracy.png) | ![Model Loss](loss.png) |

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download and reassemble the trained model

Download both model parts from [Release v1.0.0](https://github.com/Vanshhk/leafshield-plant-disease-detector/releases/tag/v1.0.0) into the project root (or use the GitHub CLI):

```bash
gh release download v1.0.0 -R Vanshhk/leafshield-plant-disease-detector
python merge_model.py
```

This combines `plant_classifier.keras.part1` and `plant_classifier.keras.part2` into `plant_classifier.keras` and verifies its SHA-256 checksum (`f9234f2324d4e387d632fd6cf6c69125244eaf92a04aec45f8e2aafdcd9e7b78`).

### 3. Run the Streamlit app

```bash
streamlit run app.py
```

## Retraining from Scratch

The raw image dataset (`Dataset/` — ~601 MB, 35,726 images across 23 classes) and split dataset (`split_dataset/`) are excluded via `.gitignore`.

1. Place your class-organized image folders inside `Dataset/`.
2. Split into 70% train / 15% validate / 15% test:
   ```bash
   python split_data.py
   ```
3. Train the CNN model:
   ```bash
   python project.py
   ```
   This saves `plant_classifier.keras`, `accuracy.png`, and `loss.png`.
