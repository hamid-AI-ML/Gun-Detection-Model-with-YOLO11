# Custom Object Detection with YOLOv11

This repository contains an end-to-end computer vision solution for custom object detection using the [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics) framework. Designed for scalable and intelligent software solutions, this pipeline handles everything from model fine-tuning to deployment-ready export.

## Overview
The project is built around a Jupyter Notebook that performs the following tasks:
*   **Environment Setup:** Validates local dataset paths and configurations.
*   **Training:** Fine-tunes a pre-trained YOLOv11 Nano (`yolo11n.pt`) model on a custom dataset.
*   **Validation:** Calculates mAP (Mean Average Precision) metrics on the validation split.
*   **Inference:** Runs the trained model on test images to verify performance visually.
*   **Export:** Converts the best-performing PyTorch weights into ONNX format for deployment.

## Prerequisites

Make sure you have Python 3.8+ installed. Install the required dependencies using pip:

```bash
pip install ultralytics opencv-python pandas matplotlib seaborn numpy pillow
```

## Dataset Structure

The code expects your dataset to be structured in standard YOLO format. Ensure your directory looks like this:

```text
dataset/
├── data.yaml            # Dataset configuration file (classes, paths)
├── images/
│   ├── train/           # Training images
│   ├── val/             # Validation images
│   └── test/            # Testing images
└── labels/
    ├── train/           # YOLO format txt labels for training
    └── val/             # YOLO format txt labels for validation
```

Your `data.yaml` should point to the `images/train` and `images/val` directories.

## Usage

You can run the cells sequentially in the provided Jupyter Notebook. Here is a breakdown of the core workflow:

### 1. Training
The model uses `yolo11n.pt` as the base model and trains for 10 epochs. Results, including loss graphs and weight files, are automatically saved to `runs/detect/trainX/`.

```python
from ultralytics import YOLO

# Load base model
model = YOLO("yolo11n.pt")

# Train on custom dataset
results = model.train(data="dataset/data.yaml", epochs=10, batch=8)
```

### 2. Validation
After training, evaluate the model to ensure it is learning correctly. The current model achieves an impressive **mAP50 of ~0.86**.

```python
metrics = model.val()
print("mAP50-95:", metrics.box.map)
```

### 3. Testing / Inference
Run predictions on unseen data from the `test` directory. The results (images with drawn bounding boxes) will be saved to `runs/detect/predict/`.

```python
# Pass the test directory directly
results = model.predict(source="dataset/images/test", save=True, imgsz=640, conf=0.5)
```

### 4. Exporting to ONNX
For deployment to production (e.g., using ONNX Runtime, TensorRT, or mobile environments), the model is exported to the `.onnx` format with dynamic axes enabled.

```python
# Load the best weights from the training run
model_best = YOLO("runs/detect/train7/weights/best.pt")

# Export to ONNX
model_best.export(format="onnx", dynamic=True)
```
*(Note: Ensure you update the `train7` path to match your latest training run folder).*

## Troubleshooting

*   **ValueError: need at least one array to stack:** This happens during testing if the path provided to `model.predict()` contains no images. Pass the directory path directly (`source="dataset/images/test"`) instead of a globbed list.
*   **FileNotFoundError for `best.pt`:** Ultralytics automatically increments the output folder name with every training run (e.g., `train`, `train2`, `train3`). Check your `runs/detect/` folder to ensure you are loading from the correct directory before exporting.
