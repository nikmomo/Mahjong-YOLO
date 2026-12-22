# Mahjong Tile Recognition with YOLO

A computer vision project that uses YOLO (You Only Look Once) models to detect and recognize mahjong tiles from real-world photographs. The published models are nano-sized, small enough for mobile and edge devices.

Dataset: https://www.kaggle.com/datasets/shinz114514/mahjong-hand-photos-taken-with-mobile-camera/data

## 🎯 Project Overview

This project implements mahjong tile recognition using YOLO, capable of:
- Detecting mahjong tiles in real-world photographs
- Recognizing different tile types and suits
- Processing images with various lighting conditions and backgrounds
- Providing both PyTorch (.pt) and ONNX model formats for deployment

## 📁 Project Structure

```
├── models/                          # Trained models organized by size
│   └── nano/                        # YOLO26n (new) and YOLOv11n models, .pt and .onnx
├── scripts/                         # Utility scripts
│   ├── convert_yolo_to_onnx.py      # Convert PyTorch models to ONNX
│   └── convert_yolo_to_coreml.py    # Convert PyTorch models to CoreML
├── notebooks/                       # Jupyter notebooks for training and analysis
│   ├── data_labeling/               # Data annotation and labeling notebooks
│   ├── data_processing/             # Data preprocessing notebooks
│   ├── yolo.ipynb                   # YOLO training notebook
│   └── yolo_predict.ipynb           # Prediction and evaluation notebook
├── results/                         # Training and evaluation results
│   ├── training/                    # Training logs, metrics, and model checkpoints
│   ├── validation/                  # Validation results
│   └── predictions/                 # Prediction outputs and visualizations
├── data/                            # Dataset organization
│   ├── raw/                         # Original images
│   ├── processed/                   # Preprocessed images
│   └── annotations/                 # Label files
├── docs/                            # Documentation
├── examples/                        # Usage examples
└── README.md                        # This file
```

## 🚀 Models

### YOLO26n (December 2026)

`models/nano/mahjong-yolo26n.pt` / `models/nano/mahjong-yolo26n.onnx` is a new nano model, retrained on a larger, reviewed dataset. It keeps the same 38 classes and class order as `trained_models_v2/`.

Both nano models scored on the same held-out test split (80 photos, 640x640):

| Model | mAP50 | mAP50-95 | Precision | Recall | Size (MB) |
|-------|-------|----------|-----------|--------|-----------|
| **YOLO26n** (`models/nano/mahjong-yolo26n.pt`) | **0.910** | **0.710** | **0.935** | **0.817** | 5.5 |
| YOLOv11n (`trained_models_v2/yolo11n_best.pt`) | 0.794 | 0.593 | 0.907 | 0.709 | 5.5 |

- The `.pt` file needs a recent `ultralytics` release with YOLO26 support (trained with 8.4.225).
- The ONNX file takes `[1, 3, 640, 640]` RGB input scaled to 0-1 (letterbox the photo, do not stretch it) and returns `[1, 42, 8400]`: 4 box values (cx, cy, w, h) + 38 class scores. NMS is not included.
- Works best on photos of a hand. Small tiles in full-table photos, photos of a screen, and unusual tile fonts are weaker.
- The model was trained with Ultralytics, and its metadata carries Ultralytics' AGPL-3.0 license notice.

## 🛠️ Installation

### Prerequisites

```bash
pip install ultralytics opencv-python matplotlib torch torchvision
```

### Additional Dependencies for Development

```bash
pip install jupyter notebook albumentations numpy
```

## 💻 Usage

### Quick Start - Inference

```python
from ultralytics import YOLO

# Load a trained model
model = YOLO('models/nano/mahjong-yolo26n.pt')

# Run inference on an image
results = model.predict('path/to/mahjong/image.jpg')

# Display results
results[0].show()
```

### Using ONNX Models

```python
import onnxruntime as ort
import cv2
import numpy as np

# Load ONNX model
session = ort.InferenceSession('models/nano/mahjong-yolo26n.onnx')

# Letterbox to 640x640, BGR -> RGB, scale to 0-1
img = cv2.imread('path/to/image.jpg')
h, w = img.shape[:2]
scale = 640 / max(h, w)
nh, nw = round(h * scale), round(w * scale)
top, left = (640 - nh) // 2, (640 - nw) // 2
canvas = np.full((640, 640, 3), 114, np.uint8)
canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
batch = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0

# Run inference: 4 box values + 38 class scores per candidate, NMS still to be applied
outputs = session.run(None, {'images': batch})
```

### Model Conversion

Convert PyTorch models to ONNX format:

```bash
python scripts/convert_yolo_to_onnx.py models/nano/mahjong-yolo26n.pt
```

Convert PyTorch models to CoreML format:

```bash
python scripts/convert_yolo_to_coreml.py models/nano/mahjong-yolo26n.pt
```

Batch conversion (all models):

```bash
python scripts/convert_yolo_to_onnx.py models/ --batch
python scripts/convert_yolo_to_coreml.py models/ --batch
```

## 🎓 Training

### Data Preparation

1. Organize your dataset in YOLO format:
   ```
   dataset/
   ├── images/
   │   ├── train/
   │   ├── val/
   │   └── test/
   └── labels/
       ├── train/
       ├── val/
       └── test/
   ```

2. Create a data configuration file (`data.yaml`):
   ```yaml
   train: path/to/train/images
   val: path/to/val/images
   test: path/to/test/images
   
   nc: 34  # number of classes (mahjong tile types)
   names: ['1m', '2m', '3m', ..., 'red', 'green', 'white']
   ```

### Training a Model

```python
from ultralytics import YOLO

# Train nano model
model = YOLO('models/nano/yolo11n.pt')
model.train(data='data.yaml', epochs=500, batch=24, name='mahjong-yolon')
```

## 📊 Evaluation

### Model Validation

```python
# Validate trained model
model = YOLO('models/nano/mahjong-yolo26n.pt')
metrics = model.val()

print(f"mAP50: {metrics.box.map50}")
print(f"mAP50-95: {metrics.box.map}")
```

### Performance Metrics

Training results include:
- Precision/Recall curves
- F1 score curves
- Confusion matrices
- Training loss graphs
- Validation metrics

## 🎯 Mahjong Tile Classes

The model recognizes 38 different mahjong tile types:

### Number Tiles (Man/Wan - Characters)
- 1m through 9m, 0m (red five)

### Number Tiles (Pin/Bing - Circles)
- 1p through 9p, 0p (red five)

### Number Tiles (Sou/Tiao - Bamboos)
- 1s through 9s, 0s (red five)

### Honor Tiles (Winds - Z tiles)
- 1z (East), 2z (South), 3z (West), 4z (North)

### Honor Tiles (Dragons - Z tiles)
- 5z (White Dragon), 6z (Green Dragon), 7z (Red Dragon)

### Special Recognition
- UNKNOWN class for unclear or damaged tiles

**Total Classes**: 38 (including red fives and unknown category)

## 🔧 Customization

### Adding New Tile Types

1. Update the data configuration file with new classes
2. Retrain the model with expanded dataset
3. Update the class names in prediction scripts

### Hyperparameter Tuning

Key training parameters to adjust:
- `batch`: Batch size (adjust based on GPU memory)
- `lr0`: Initial learning rate
- `epochs`: Training epochs
- `patience`: Early stopping patience
- `conf`: Confidence threshold for predictions
- `iou`: IoU threshold for NMS

## 📈 Performance Tips

### For Speed
- Convert to ONNX format
- Use TensorRT for NVIDIA GPUs
- Optimize input image size

### For Accuracy
- Increase training epochs
- Use data augmentation
- Ensemble multiple models

### For Deployment
- Use ONNX models for cross-platform compatibility
- Use CoreML models for iOS/macOS deployment
- Implement batch processing for multiple images
- Use GPU acceleration when available

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests and documentation
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- **Zhen Zhang** - zhenz@vt.edu
- **Yiyun Huang** - yiyunh@vt.edu

## 🙏 Acknowledgments

- [Ultralytics](https://ultralytics.com/) for the YOLO implementation
- The computer vision community for datasets and techniques
- Contributors to the mahjong recognition research

## 📞 Support

For questions and support:
- Open an issue on GitHub
- Check the documentation in the `docs/` folder
- Review the example notebooks in `notebooks/`

---

*Built with ❤️ for the mahjong and computer vision communities*
