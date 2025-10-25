# Quick Start Guide: Train MIT-YOLO v9 and Export to ONNX with NMS

This is a condensed guide to get you started quickly.

## Step 1: Prepare Dataset

Create your dataset configuration at `yolo/config/dataset/my_dataset.yaml`:

```yaml
name: my_dataset
path: data/my_dataset  # Your data path
train: train
validation: val

class_num: 1
class_list: ['object']
```

## Step 2: Train Model

```bash
# Train YOLOv9-c on your dataset
python train_yolov9.py \
    model=v9-c \
    dataset=my_dataset \
    task.data.batch_size=16 \
    task.epoch=300 \
    image_size=[640,640] \
    name=my_experiment

# For crack detection specifically:
python train_yolov9.py \
    model=v9-c \
    dataset=crack-detection \
    task.data.batch_size=16 \
    task.epoch=300 \
    image_size=[640,640] \
    name=crack_detector_v1
```

Training results will be saved to: `runs/train/my_experiment/`

## Step 3: Export to ONNX with NMS

```bash
# Export with NMS integrated
python export_onnx_nms.py \
    --weights runs/train/my_experiment/best.pt \
    --output my_model_nms.onnx \
    --img-height 640 \
    --img-width 640 \
    --conf-thres 0.25 \
    --iou-thres 0.45

# For 480x640 input (as per your spec):
python export_onnx_nms.py \
    --weights runs/train/my_experiment/best.pt \
    --output yolov9_480x640_nms.onnx \
    --img-height 480 \
    --img-width 640 \
    --conf-thres 0.25 \
    --iou-thres 0.45
```

## Step 4: Test ONNX Model

```bash
# Test with random input
python test_onnx_export.py --model my_model_nms.onnx

# Test with actual image
python test_onnx_export.py --model my_model_nms.onnx --image test_image.jpg
```

## Expected Output Format

**Input:**
- Shape: `[1, 3, H, W]`
- Type: `float32`
- Range: `[0.0, 1.0]` (normalized)

**Output:**
- Shape: `[N, 6]` where N = number of detections
- Type: `float32`
- Format: `[x1, y1, x2, y2, confidence, class_id]`

## Use Exported Model

```python
import onnxruntime as ort
import numpy as np
import cv2

# Load model
session = ort.InferenceSession('my_model_nms.onnx')

# Preprocess image
image = cv2.imread('image.jpg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (640, 480))  # (W, H)
image = image.astype(np.float32) / 255.0
image = np.transpose(image, (2, 0, 1))
image = np.expand_dims(image, 0)  # [1, 3, 480, 640]

# Inference
input_name = session.get_inputs()[0].name
detections = session.run(None, {input_name: image})[0]

# Process results
for det in detections:
    x1, y1, x2, y2, conf, class_id = det
    print(f"Detected class {int(class_id)} with {conf:.2%} confidence at ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")
```

## Common Issues

**Out of Memory:**
```bash
python train_yolov9.py dataset=my_dataset task.data.batch_size=8
```

**Change Model Size:**
```bash
# Smaller/faster models:
python train_yolov9.py model=v9-t dataset=my_dataset  # Tiny
python train_yolov9.py model=v9-s dataset=my_dataset  # Small

# Larger/more accurate:
python train_yolov9.py model=v9-c dataset=my_dataset  # Compact (recommended)
```

**Different GPU:**
```bash
python train_yolov9.py dataset=my_dataset device=0  # GPU 0
python train_yolov9.py dataset=my_dataset device=1  # GPU 1
python train_yolov9.py dataset=my_dataset device=cpu  # CPU only
```

## File Locations

- **Configs**: `yolo/config/`
- **Training output**: `runs/train/[experiment_name]/`
- **Best weights**: `runs/train/[experiment_name]/best.pt`
- **ONNX model**: `[output_name].onnx` (wherever you specified)

For detailed documentation, see `README_TRAINING.md`
