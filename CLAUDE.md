# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A garbage classification system using **YOLOv8n-cls** (Ultralytics, pretrained ImageNet) to classify images into 12 categories. Includes a full ML pipeline (data prep → training → inference) and a Tkinter desktop GUI with image, video, and webcam support. The UI is in Vietnamese.

**Hardware target:** Intel i5-12450H, 8GB RAM, NVIDIA RTX 3050 Laptop 4GB VRAM.

## Commands

### Run the Application
```bash
python app1.py
```

### Retrain the Model
```bash
# Step 1: Split raw dataset into train/val (only needed once)
python a.py

# Step 2: Train YOLOv8n-cls (20 epochs, EarlyStopping patience=5)
python model.py
# Model saves to: runs/classify/garbage_yolo/weights/best.pt
```

### Interactive Exploration & Evaluation
```bash
jupyter notebook bt.ipynb
```

### Install Dependencies
```bash
pip install ultralytics pillow opencv-python numpy
```

## Architecture

### ML Pipeline
```
garbage_classification/ (raw, 12 class folders)
    → a.py (splitfolders, 80/20 split, seed=1337)
    → dataset/train/ and dataset/val/
    → model.py (YOLOv8n-cls training)
    → runs/classify/garbage_yolo/weights/best.pt
    → app1.py (Tkinter inference GUI)
```

### Model (`model.py`)
- Base: `yolov8n-cls.pt` (pretrained ImageNet, ~3.2M params)
- Input: 224×224 RGB images
- Training: `batch=16`, `epochs=20`, `patience=5`, `device=0` (GPU)
- Output: 12-class softmax probabilities
- VRAM usage: ~1–1.5GB during training

### GUI Application (`app1.py`)
Loads `runs/classify/garbage_yolo/weights/best.pt` at startup. Runs inference in a background thread (every 3 frames for webcam/video to reduce CPU load).

- **Image mode:** File dialog → predict → show result
- **Webcam mode:** OpenCV DirectShow (`CAP_DSHOW`), ~50fps display, predict every 3 frames
- **Video mode:** File playback at ~30fps, predict every 3 frames
- **Top-3 confidence bars:** Shows top 3 predicted classes with color-coded progress bars
- **CSV export:** Button to save all session predictions to a `.csv` file

### Prediction Flow
1. Image/frame passed to `model.predict(pil_img, imgsz=224)`
2. `results[0].probs.top5` → top-3 `(class_en, confidence)` pairs
3. `VI_NAMES` dict maps English class → Vietnamese display name
4. Result shown in UI; every prediction appended to in-memory `log_entries`

### Class Mapping
Raw dataset folders (English, alphabetical = model output index order):
`battery, biological, brown-glass, cardboard, clothes, green-glass, metal, paper, plastic, shoes, trash, white-glass`

Mapped via `VI_NAMES`, `BIN_MAP`, `RECYCLE_TIPS` dicts in `app1.py`.

### Notebook (`bt.ipynb`)
5 sections:
1. **EDA** — class distribution bar chart, sample images grid
2. **Training** — YOLOv8n-cls train cell
3. **Learning curves** — accuracy & loss from `runs/classify/garbage_yolo/results.csv`
4. **Evaluation** — confusion matrix (%), classification report (precision/recall/F1)
5. **Summary** — final metrics printout

## Dependencies

```
ultralytics      # YOLOv8 (replaces tensorflow)
opencv-python    # webcam & video
pillow           # image handling
numpy
seaborn          # confusion matrix plot (notebook only)
scikit-learn     # classification_report (notebook only)
splitfolders     # only for a.py
```

## Notes

- `app1.py` expects the trained model at `runs/classify/garbage_yolo/weights/best.pt`. Run `model.py` before launching the app.
- `video1.mp4` and `video2.mp4` are kept for demo purposes.
- CSV export: user is prompted with a save-as dialog when clicking "Xuất CSV". The `LOG_FILE = "classification_log.csv"` constant in `app1.py` is unused dead code.
- Webcam mode uses `cv2.CAP_DSHOW` (DirectShow) — Windows-only. Would need `cv2.VideoCapture(0)` on Linux/macOS.
- Windows console encoding is forced to UTF-8 for Vietnamese text display in `model.py`.
