# MIT-YOLO v9 Training and ONNX Export Guide

This guide covers training MIT-YOLO v9 and exporting to ONNX with integrated NMS.

## Prerequisites

```bash
# Install required packages
pip install torch torchvision onnx
pip install onnxsim  # Optional, for model simplification
pip install hydra-core omegaconf einops torchmetrics
```

## Quick Start

### 1. Prepare Your Dataset

Your dataset should be in YOLO format with the following structure:

```
data/
├── your_dataset/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   └── val/
│       ├── images/
│       └── labels/
```

Label format: Each `.txt` file contains one line per object:
```
class_id x_center y_center width height
```
(All values normalized to [0, 1])

### 2. Create Dataset Configuration

Create a config file at `yolo/config/dataset/your_dataset.yaml`:

```yaml
name: your_dataset
path: data/your_dataset
train: train
validation: val

class_num: 1  # Number of classes
class_list: ['crack']  # List of class names

# Optional: auto-download config
# auto_download:
#   images:
#     base_url: https://...
#   annotations:
#     base_url: https://...
```

### 3. Train the Model

#### Option A: Using the training script

```bash
# Train with default config (v9-c model, COCO dataset)
python train_yolov9.py

# Train with custom dataset
python train_yolov9.py dataset=your_dataset

# Train with custom model size
python train_yolov9.py model=v9-t dataset=your_dataset  # Tiny
python train_yolov9.py model=v9-s dataset=your_dataset  # Small
python train_yolov9.py model=v9-m dataset=your_dataset  # Medium
python train_yolov9.py model=v9-c dataset=your_dataset  # Compact (default)

# Custom image size
python train_yolov9.py dataset=your_dataset image_size=[640,640]

# Custom batch size and epochs
python train_yolov9.py dataset=your_dataset task.data.batch_size=32 task.epoch=300

# Custom experiment name
python train_yolov9.py dataset=your_dataset name=my_experiment

# Train on specific GPU
python train_yolov9.py dataset=your_dataset device=0

# Train on CPU
python train_yolov9.py dataset=your_dataset device=cpu
```

#### Option B: Using Hydra config overrides

You can create a custom config by modifying `yolo/config/config.yaml` or override via command line.

### 4. Monitor Training

Training progress is logged to:
- Console output
- `runs/train/[experiment_name]/`
- TensorBoard (if enabled): `tensorboard --logdir runs/train/[experiment_name]/`
- Weights & Biases (if enabled and configured)

### 5. Export to ONNX with NMS

After training, export your model to ONNX format with integrated NMS:

```bash
# Basic export
python export_onnx_nms.py \
    --weights runs/train/v9-dev/best.pt \
    --output yolov9_nms.onnx

# Export with custom image size (e.g., for crack detection)
python export_onnx_nms.py \
    --weights runs/train/v9-dev/best.pt \
    --output yolov9_crack_detector.onnx \
    --img-height 640 \
    --img-width 640 \
    --conf-thres 0.25 \
    --iou-thres 0.45 \
    --max-det 300

# Export with custom NMS thresholds
python export_onnx_nms.py \
    --weights runs/train/v9-dev/best.pt \
    --output yolov9_nms.onnx \
    --img-height 480 \
    --img-width 640 \
    --conf-thres 0.3 \
    --iou-thres 0.5 \
    --max-det 100

# Export without simplification
python export_onnx_nms.py \
    --weights runs/train/v9-dev/best.pt \
    --output yolov9_nms.onnx \
    --no-simplify
```

### Export Arguments

- `--config`: Path to config directory or config.yaml (default: `yolo/config`)
- `--weights`: Path to trained weights (.pt file) **[REQUIRED]**
- `--output`: Output ONNX file path (default: `yolov9_nms.onnx`)
- `--img-height`: Input image height (default: 480)
- `--img-width`: Input image width (default: 640)
- `--conf-thres`: Confidence threshold for NMS (default: 0.25)
- `--iou-thres`: IoU threshold for NMS (default: 0.45)
- `--max-det`: Maximum detections per image (default: 300)
- `--opset`: ONNX opset version (default: 12)
- `--no-simplify`: Don't simplify ONNX model

## ONNX Model Specifications

### Input
- **Name**: `images`
- **Shape**: `[1, 3, H, W]`
- **Type**: `float32`
- **Range**: `[0.0, 1.0]` (normalized pixel values)
- **Format**: RGB, channels-first (CHW)

### Output
- **Name**: `detections`
- **Shape**: `[N, 6]` where N is number of detections
- **Type**: `float32`
- **Format**: Each detection is `[x1, y1, x2, y2, confidence, class_id]`
  - `x1, y1`: Top-left corner (pixels)
  - `x2, y2`: Bottom-right corner (pixels)
  - `confidence`: Detection confidence [0.0-1.0]
  - `class_id`: Integer class ID

### Example Output

```python
# If model detects 3 objects:
output_shape = (3, 6)  # 3 detections, 6 values each

output_data = [
    [125.5, 230.1, 340.2, 456.8, 0.89, 0],  # Detection 1
    [450.3, 120.5, 580.9, 290.3, 0.76, 0],  # Detection 2
    [200.1, 350.2, 320.5, 480.9, 0.65, 0],  # Detection 3
]
```

## Using the ONNX Model

```python
import onnxruntime as ort
import numpy as np
import cv2

# Load model
session = ort.InferenceSession('yolov9_nms.onnx')

# Prepare input (example with 640x640 image)
image = cv2.imread('image.jpg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (640, 640))
image = image.astype(np.float32) / 255.0  # Normalize to [0, 1]
image = np.transpose(image, (2, 0, 1))  # HWC -> CHW
image = np.expand_dims(image, 0)  # Add batch dimension -> [1, 3, 640, 640]

# Run inference
input_name = session.get_inputs()[0].name
outputs = session.run(None, {input_name: image})

# Get detections
detections = outputs[0]  # Shape: [N, 6]

# Process detections
for det in detections:
    x1, y1, x2, y2, conf, class_id = det
    print(f"Class {int(class_id)}: {conf:.2f} at [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")
```

## Model Variants

Available model configurations:

- **v9-t** (Tiny): Fastest, lowest accuracy
- **v9-s** (Small): Fast, good accuracy
- **v9-m** (Medium): Balanced speed/accuracy
- **v9-c** (Compact): Best accuracy (default)

## Troubleshooting

### CUDA Out of Memory
- Reduce batch size: `task.data.batch_size=8`
- Use smaller model: `model=v9-s`
- Reduce image size: `image_size=[416,416]`

### Training Not Converging
- Check dataset labels are correct
- Reduce learning rate: `task.optimizer.args.lr=0.001`
- Increase warmup: `task.scheduler.warmup.epochs=5`

### ONNX Export Fails
- Make sure ONNX is installed: `pip install onnx`
- Try without simplification: `--no-simplify`
- Check PyTorch version compatibility

## Advanced Configuration

### Custom Training Configuration

Create `yolo/config/task/custom_train.yaml`:

```yaml
task: train

epoch: 300
data:
  batch_size: 16
  image_size: ${image_size}
  shuffle: True
  pin_memory: True
  data_augment:
    Mosaic: 1
    RandomCrop: 1
    RemoveOutliers: 1e-8

optimizer:
  type: SGD
  args:
    lr: 0.01
    weight_decay: 0.0005
    momentum: 0.937

loss:
  objective:
    BCELoss: 0.5
    BoxLoss: 7.5
    DFLoss: 1.5
```

Then train with:
```bash
python train_yolov9.py task=custom_train dataset=your_dataset
```

## Directory Structure After Training

```
runs/
└── train/
    └── your_experiment/
        ├── best.pt          # Best model weights
        ├── last.pt          # Last epoch weights
        ├── config.yaml      # Training configuration
        └── logs/            # Training logs
```

## Next Steps

1. Train your model with your dataset
2. Evaluate on validation set
3. Export to ONNX with appropriate NMS thresholds
4. Test ONNX model with ONNX Runtime
5. Deploy to your target platform

For more information, see the [MIT-YOLO documentation](https://github.com/...)
