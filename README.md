# Crack Detection with MIT-YOLO v9

A complete training and deployment pipeline for crack detection using MIT-YOLO v9. This project has been cleaned and streamlined to contain only the essential files needed for training and producing the `crack_detector_640x640_nms.onnx` model.

## Overview

This project uses YOLOv9 (MIT implementation) to detect cracks in concrete/wall surfaces. The trained model is exported to ONNX format with integrated Non-Maximum Suppression (NMS) for easy deployment.

**Key Features:**
- Clean, minimal codebase - only essential files
- Hydra-based configuration management
- PyTorch Lightning training framework
- ONNX export with integrated NMS
- Pre-trained model ready for deployment
- Transfer learning support

## Directory Structure

```
ML V2 robo/
├── MIT-YOLO-CLEAN/                          # Core training framework
│   ├── training/                            # Training & export scripts
│   │   ├── train_yolov9.py                  # Main training script
│   │   ├── export_onnx_nms.py               # ONNX export with NMS
│   │   ├── inference_onnx.py                # ONNX inference script
│   │   ├── requirements.txt                 # Training dependencies
│   │   └── requirements_export.txt          # Export dependencies
│   ├── yolo/                                # Core YOLO implementation
│   │   ├── config/                          # Configuration files
│   │   │   ├── config.yaml                  # Main config
│   │   │   ├── dataset/                     # Dataset configs
│   │   │   │   └── crack-detection.yaml     # Crack detection dataset
│   │   │   ├── model/                       # Model architecture configs
│   │   │   │   ├── v9-s.yaml               # YOLOv9 Small
│   │   │   │   ├── v9-c.yaml               # YOLOv9 Compact (default)
│   │   │   │   └── v9-m.yaml               # YOLOv9 Medium
│   │   │   └── task/                        # Task configs
│   │   │       ├── train.yaml              # Training settings
│   │   │       └── inference.yaml          # Inference settings
│   │   ├── model/                           # Model architecture code
│   │   ├── tools/                           # Data loading & augmentation
│   │   └── utils/                           # Utilities
│   ├── models/                              # Trained models
│   │   ├── crack_detector_640x640_nms.onnx  # Final ONNX model (28MB) ⭐
│   │   ├── crack_detector_final.ckpt        # PyTorch checkpoint (114MB)
│   │   └── yolov9-s-pretrained.pt           # Pretrained weights for transfer learning
│   ├── docs/                                # Documentation
│   │   ├── README.md
│   │   ├── QUICKSTART.md
│   │   ├── README_TRAINING.md               # Comprehensive training guide
│   │   ├── EXAMPLES.md
│   │   └── LICENSE
│   └── examples/                            # Example scripts
│       ├── sample_train.py
│       └── sample_inference.py
│
├── crack-detection-dataset/                 # Dataset wrapper (3.3 MB)
│   ├── images/                              # Symlinks to wall-crack--1
│   │   ├── train -> ../wall-crack--1/train/images
│   │   ├── val -> ../wall-crack--1/valid/images
│   │   └── test -> ../wall-crack--1/test/images
│   ├── labels/                              # Symlinks to wall-crack--1
│   │   ├── train -> ../wall-crack--1/train/labels
│   │   ├── val -> ../wall-crack--1/valid/labels
│   │   └── test -> ../wall-crack--1/test/labels
│   ├── train.pache                          # Training data cache
│   └── val.pache                            # Validation data cache
│
└── wall-crack--1/                           # Raw dataset (371 MB)
    ├── train/                               # Training split
    │   ├── images/                          # Training images
    │   └── labels/                          # YOLO format labels
    ├── valid/                               # Validation split
    │   ├── images/
    │   └── labels/
    ├── test/                                # Test split
    │   ├── images/
    │   └── labels/
    ├── data.yaml                            # Dataset metadata
    ├── README.dataset.txt
    └── README.roboflow.txt
```

## Dataset Information

**Dataset:** Wall Crack Detection (Roboflow)
- **Source:** https://universe.roboflow.com/tester-senx2/wall-crack-yccht-7dgxr/dataset/1
- **License:** CC BY 4.0
- **Classes:** 1 (crack)
- **Total Size:** 371 MB
- **Format:** YOLO format (class_id x_center y_center width height, normalized)

**Dataset Splits:**
- Training set: `wall-crack--1/train/`
- Validation set: `wall-crack--1/valid/`
- Test set: `wall-crack--1/test/`

## Quick Start

### 1. Install Dependencies

```bash
cd MIT-YOLO-CLEAN/training
pip install -r requirements.txt
```

**Core Dependencies:**
- torch, torchvision
- lightning (PyTorch Lightning)
- hydra-core, omegaconf (configuration management)
- opencv-python, Pillow
- numpy, einops
- onnx, onnxruntime (for export/inference)

### 2. Train the Model

```bash
# Basic training with default settings
cd MIT-YOLO-CLEAN/training
python train_yolov9.py dataset=crack-detection

# Train with specific model size
python train_yolov9.py model=v9-s dataset=crack-detection

# Custom training parameters
python train_yolov9.py \
    model=v9-c \
    dataset=crack-detection \
    task.epoch=100 \
    task.data.batch_size=16 \
    image_size=[640,640] \
    device=0
```

**Model Options:**
- `v9-s` - Small (fastest, good for real-time)
- `v9-c` - Compact (default, balanced)
- `v9-m` - Medium (most accurate)

**Training Output:**
- Weights saved to: `runs/train/[experiment_name]/`
- Best model: `runs/train/[experiment_name]/best.pt`
- Last checkpoint: `runs/train/[experiment_name]/last.pt`

### 3. Export to ONNX

After training, export your model to ONNX with integrated NMS:

```bash
cd MIT-YOLO-CLEAN/training

# Export with default settings
python export_onnx_nms.py \
    --weights runs/train/[experiment_name]/best.pt \
    --output crack_detector_640x640_nms.onnx

# Export with custom settings
python export_onnx_nms.py \
    --weights runs/train/v9-dev/best.pt \
    --output my_crack_detector.onnx \
    --img-height 640 \
    --img-width 640 \
    --conf-thres 0.25 \
    --iou-thres 0.45 \
    --max-det 300
```

**Export Options:**
- `--config` - Path to config directory (default: `yolo/config`)
- `--weights` - Path to trained weights (.pt file) **[REQUIRED]**
- `--output` - Output ONNX file path
- `--img-height` - Input image height (default: 480)
- `--img-width` - Input image width (default: 640)
- `--conf-thres` - Confidence threshold for NMS (default: 0.25)
- `--iou-thres` - IoU threshold for NMS (default: 0.45)
- `--max-det` - Maximum detections per image (default: 300)
- `--opset` - ONNX opset version (default: 12)
- `--no-simplify` - Don't simplify ONNX model

### 4. Run Inference

```bash
cd MIT-YOLO-CLEAN/training

# Run inference with ONNX model
python inference_onnx.py \
    --model ../models/crack_detector_640x640_nms.onnx \
    --source /path/to/images \
    --output results/
```

## Pre-trained Model

The repository includes a pre-trained crack detection model:

**File:** `MIT-YOLO-CLEAN/models/crack_detector_640x640_nms.onnx` (28 MB)

**Specifications:**
- **Input:**
  - Name: `images`
  - Shape: `[1, 3, 640, 640]`
  - Type: `float32`
  - Format: RGB, normalized [0.0, 1.0]
  - Channels: First (CHW format)

- **Output:**
  - Name: `detections`
  - Shape: `[N, 6]` where N = number of detections
  - Type: `float32`
  - Format: `[x1, y1, x2, y2, confidence, class_id]`
    - `x1, y1` - Top-left corner (pixels)
    - `x2, y2` - Bottom-right corner (pixels)
    - `confidence` - Detection confidence [0.0-1.0]
    - `class_id` - Class ID (0 = crack)

- **NMS Settings:**
  - Confidence threshold: 0.25
  - IoU threshold: 0.45
  - Max detections: 300

## Using the ONNX Model

### Python Example with ONNX Runtime

```python
import onnxruntime as ort
import numpy as np
import cv2

# Load model
session = ort.InferenceSession('MIT-YOLO-CLEAN/models/crack_detector_640x640_nms.onnx')

# Load and preprocess image
image = cv2.imread('image.jpg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image_resized = cv2.resize(image_rgb, (640, 640))

# Normalize to [0, 1]
image_normalized = image_resized.astype(np.float32) / 255.0

# Convert to CHW format
image_chw = np.transpose(image_normalized, (2, 0, 1))

# Add batch dimension
image_input = np.expand_dims(image_chw, 0)  # [1, 3, 640, 640]

# Run inference
input_name = session.get_inputs()[0].name
outputs = session.run(None, {input_name: image_input})

# Get detections
detections = outputs[0]  # Shape: [N, 6]

# Process detections
for det in detections:
    x1, y1, x2, y2, conf, class_id = det
    print(f"Crack detected at [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}] "
          f"with confidence {conf:.2f}")

    # Draw bounding box on original image
    cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
    cv2.putText(image, f'{conf:.2f}', (int(x1), int(y1)-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# Save result
cv2.imwrite('result.jpg', image)
```

## Configuration

### Dataset Configuration

Edit `MIT-YOLO-CLEAN/yolo/config/dataset/crack-detection.yaml`:

```yaml
path: /home/adrian/Projects/ML V2 robo/crack-detection-dataset
train: train
validation: val
test: test

class_num: 1
class_list: ['crack']
```

### Training Configuration

Training parameters can be overridden via command line:

```bash
python train_yolov9.py \
    model=v9-c \
    dataset=crack-detection \
    task.epoch=100 \
    task.data.batch_size=16 \
    task.optimizer.args.lr=0.01 \
    device=0 \
    name=my_experiment
```

Common parameters:
- `model` - Model size (v9-s, v9-c, v9-m)
- `dataset` - Dataset name (crack-detection)
- `task.epoch` - Number of training epochs
- `task.data.batch_size` - Batch size
- `image_size` - Input image size [H, W]
- `task.optimizer.args.lr` - Learning rate
- `device` - GPU device (0, 1, ...) or 'cpu'
- `name` - Experiment name

## Additional Resources

**Documentation:**
- `MIT-YOLO-CLEAN/docs/README_TRAINING.md` - Comprehensive training guide
- `MIT-YOLO-CLEAN/docs/QUICKSTART.md` - Quick start guide
- `MIT-YOLO-CLEAN/docs/EXAMPLES.md` - Usage examples

**Training Checkpoint:**
- `MIT-YOLO-CLEAN/models/crack_detector_final.ckpt` (114 MB)
  - PyTorch Lightning checkpoint from epoch 99
  - Can be used for continued training or fine-tuning
  - Can be exported to ONNX using `export_onnx_nms.py`

**Pretrained Weights:**
- `MIT-YOLO-CLEAN/models/yolov9-s-pretrained.pt`
  - YOLOv9 Small pretrained on COCO
  - Use for transfer learning on new datasets

## Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size
python train_yolov9.py task.data.batch_size=8

# Use smaller model
python train_yolov9.py model=v9-s

# Reduce image size
python train_yolov9.py image_size=[416,416]
```

### Training Not Converging
```bash
# Reduce learning rate
python train_yolov9.py task.optimizer.args.lr=0.001

# Increase warmup
python train_yolov9.py task.scheduler.warmup.epochs=5
```

### ONNX Export Fails
```bash
# Try without simplification
python export_onnx_nms.py --weights best.pt --no-simplify

# Check dependencies
pip install onnx onnxruntime onnxsim
```

## System Requirements

**Minimum:**
- Python 3.8+
- 8 GB RAM
- CPU training possible but slow

**Recommended:**
- Python 3.9+
- 16 GB RAM
- NVIDIA GPU with 8+ GB VRAM
- CUDA 11.8+

## License

See `MIT-YOLO-CLEAN/docs/LICENSE` for details.

## Notes

- This is a cleaned version containing only essential files for training and deployment
- The ONNX model is production-ready and includes integrated NMS
- For retraining, simply update the dataset config with your data path
- Training outputs will be saved to `runs/train/[experiment_name]/`

## Project Status

**Project Size:** 640 MB (down from 1.3 GB after cleanup)
- MIT-YOLO-CLEAN framework: ~200 MB
- Dataset: 371 MB
- Pre-trained models: ~150 MB
- Documentation and cache: ~20 MB

**Cleaned from original project:**
- Removed 17 old conversion/export scripts
- Removed 5 old ONNX model files
- Removed 8 directories of old experiments (630 MB)
- Removed duplicate pretrained models (68 MB)
- 51% disk space reduction

---

For detailed training instructions, see `MIT-YOLO-CLEAN/docs/README_TRAINING.md`
