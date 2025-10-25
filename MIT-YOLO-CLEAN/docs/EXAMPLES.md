# MIT-YOLO v9 Usage Examples

## Training Examples

### Example 1: Train on Crack Detection Dataset

```bash
# Basic training
python train_yolov9.py \
    model=v9-c \
    dataset=crack-detection \
    name=crack_detector_exp1

# With custom settings
python train_yolov9.py \
    model=v9-c \
    dataset=crack-detection \
    name=crack_detector_exp2 \
    task.data.batch_size=16 \
    task.epoch=300 \
    image_size=[640,640] \
    device=0
```

### Example 2: Train on COCO Dataset

```bash
python train_yolov9.py \
    model=v9-c \
    dataset=coco \
    name=coco_yolov9 \
    task.data.batch_size=32 \
    task.epoch=500 \
    image_size=[640,640]
```

### Example 3: Train with Different Model Sizes

```bash
# Tiny model (fastest)
python train_yolov9.py model=v9-t dataset=crack-detection name=yolov9t_crack

# Small model
python train_yolov9.py model=v9-s dataset=crack-detection name=yolov9s_crack

# Medium model
python train_yolov9.py model=v9-m dataset=crack-detection name=yolov9m_crack

# Compact model (best accuracy)
python train_yolov9.py model=v9-c dataset=crack-detection name=yolov9c_crack
```

### Example 4: Resume Training

```bash
python train_yolov9.py \
    model=v9-c \
    dataset=crack-detection \
    name=crack_detector_resume \
    weight=runs/train/crack_detector_exp1/last.pt
```

## ONNX Export Examples

### Example 1: Basic Export for Crack Detection (640x640)

```bash
python export_onnx_nms.py \
    --weights runs/train/crack_detector_exp1/best.pt \
    --output crack_detector_640x640.onnx \
    --img-height 640 \
    --img-width 640 \
    --conf-thres 0.25 \
    --iou-thres 0.45
```

### Example 2: Export for Different Input Size (480x640)

```bash
python export_onnx_nms.py \
    --weights runs/train/crack_detector_exp1/best.pt \
    --output crack_detector_480x640.onnx \
    --img-height 480 \
    --img-width 640 \
    --conf-thres 0.25 \
    --iou-thres 0.45
```

### Example 3: Export with Custom NMS Thresholds

```bash
# Stricter NMS (fewer but higher quality detections)
python export_onnx_nms.py \
    --weights runs/train/crack_detector_exp1/best.pt \
    --output crack_detector_strict.onnx \
    --img-height 640 \
    --img-width 640 \
    --conf-thres 0.5 \
    --iou-thres 0.3 \
    --max-det 100

# More permissive NMS (more detections)
python export_onnx_nms.py \
    --weights runs/train/crack_detector_exp1/best.pt \
    --output crack_detector_permissive.onnx \
    --img-height 640 \
    --img-width 640 \
    --conf-thres 0.1 \
    --iou-thres 0.6 \
    --max-det 500
```

### Example 4: Export without Simplification

```bash
python export_onnx_nms.py \
    --weights runs/train/crack_detector_exp1/best.pt \
    --output crack_detector_nosimplify.onnx \
    --img-height 640 \
    --img-width 640 \
    --no-simplify
```

## Testing ONNX Model

### Example 1: Test with Random Input

```bash
python test_onnx_export.py --model crack_detector_640x640.onnx
```

### Example 2: Test with Real Image

```bash
python test_onnx_export.py \
    --model crack_detector_640x640.onnx \
    --image path/to/test_image.jpg
```

### Example 3: Quiet Mode

```bash
python test_onnx_export.py \
    --model crack_detector_640x640.onnx \
    --image path/to/test_image.jpg \
    --quiet
```

## Inference Examples

### Example 1: Inference on Single Image

```bash
python inference_onnx.py \
    --model crack_detector_640x640.onnx \
    --input test_image.jpg \
    --output result.jpg
```

### Example 2: Inference on Image (No Display)

```bash
python inference_onnx.py \
    --model crack_detector_640x640.onnx \
    --input test_image.jpg \
    --output result.jpg \
    --no-show
```

### Example 3: Inference on Video

```bash
python inference_onnx.py \
    --model crack_detector_640x640.onnx \
    --input video.mp4 \
    --output result.mp4
```

### Example 4: Webcam Inference

```bash
# Use webcam 0
python inference_onnx.py \
    --model crack_detector_640x640.onnx \
    --input 0

# Use webcam 1
python inference_onnx.py \
    --model crack_detector_640x640.onnx \
    --input 1
```

### Example 5: Custom Class Names and Confidence Threshold

```bash
python inference_onnx.py \
    --model crack_detector_640x640.onnx \
    --input test_image.jpg \
    --classes crack surface_defect \
    --conf-threshold 0.5
```

## Complete Workflow Example

### Bash Script

```bash
#!/bin/bash
# Complete workflow from training to deployment

# 1. Train model
python train_yolov9.py \
    model=v9-c \
    dataset=crack-detection \
    name=production_model \
    task.data.batch_size=16 \
    task.epoch=300

# 2. Export to ONNX
python export_onnx_nms.py \
    --weights runs/train/production_model/best.pt \
    --output crack_detector_v1.onnx \
    --img-height 640 \
    --img-width 640

# 3. Test ONNX
python test_onnx_export.py \
    --model crack_detector_v1.onnx

# 4. Run inference on test images
python inference_onnx.py \
    --model crack_detector_v1.onnx \
    --input test_images/sample1.jpg \
    --output results/sample1_result.jpg

echo "Workflow complete!"
```

Or use the provided script:

```bash
./run_complete_workflow.sh
```

## Python API Examples

### Example 1: Programmatic Inference

```python
from inference_onnx import YOLOv9ONNXInference
import cv2

# Initialize model
model = YOLOv9ONNXInference(
    onnx_path='crack_detector_640x640.onnx',
    class_names=['crack']
)

# Load image
image = cv2.imread('test_image.jpg')

# Run inference
detections, annotated = model.predict(image, draw=True)

# Process results
for det in detections:
    x1, y1, x2, y2, conf, class_id = det
    print(f"Detected at ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}) "
          f"with confidence {conf:.2f}")

# Save result
cv2.imwrite('result.jpg', annotated)
```

### Example 2: Batch Processing

```python
from inference_onnx import YOLOv9ONNXInference
import cv2
from pathlib import Path

# Initialize model
model = YOLOv9ONNXInference('crack_detector_640x640.onnx')

# Process directory
input_dir = Path('test_images')
output_dir = Path('results')
output_dir.mkdir(exist_ok=True)

for image_path in input_dir.glob('*.jpg'):
    image = cv2.imread(str(image_path))
    detections, annotated = model.predict(image)

    # Save result
    output_path = output_dir / f"{image_path.stem}_result.jpg"
    cv2.imwrite(str(output_path), annotated)

    print(f"Processed {image_path.name}: {len(detections)} detections")
```

### Example 3: ONNX Runtime Direct Usage

```python
import onnxruntime as ort
import numpy as np
import cv2

# Load model
session = ort.InferenceSession('crack_detector_640x640.onnx')
input_name = session.get_inputs()[0].name

# Preprocess image
image = cv2.imread('test_image.jpg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (640, 640))
image = image.astype(np.float32) / 255.0
image = np.transpose(image, (2, 0, 1))
image = np.expand_dims(image, 0)  # [1, 3, 640, 640]

# Run inference
detections = session.run(None, {input_name: image})[0]

# Process detections (format: [x1, y1, x2, y2, confidence, class_id])
for det in detections:
    x1, y1, x2, y2, conf, class_id = det
    print(f"Detection: class={int(class_id)}, conf={conf:.3f}, "
          f"bbox=[{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")
```

## Common Scenarios

### Scenario 1: Quick Prototyping

```bash
# Use smaller model and fewer epochs for quick testing
python train_yolov9.py \
    model=v9-t \
    dataset=crack-detection \
    name=quick_test \
    task.epoch=50 \
    task.data.batch_size=8

python export_onnx_nms.py \
    --weights runs/train/quick_test/best.pt \
    --output quick_test.onnx

python test_onnx_export.py --model quick_test.onnx
```

### Scenario 2: Production Deployment

```bash
# Use best model with extensive training
python train_yolov9.py \
    model=v9-c \
    dataset=crack-detection \
    name=production_v1 \
    task.epoch=500 \
    task.data.batch_size=32 \
    image_size=[640,640]

# Export with optimized settings
python export_onnx_nms.py \
    --weights runs/train/production_v1/best.pt \
    --output production_crack_detector.onnx \
    --img-height 640 \
    --img-width 640 \
    --conf-thres 0.3 \
    --iou-thres 0.45 \
    --max-det 300

# Validate
python test_onnx_export.py \
    --model production_crack_detector.onnx \
    --image validation_images/test1.jpg
```

### Scenario 3: Edge Device Deployment (Smaller Model)

```bash
# Train compact model
python train_yolov9.py \
    model=v9-s \
    dataset=crack-detection \
    name=edge_model \
    task.epoch=300 \
    image_size=[416,416]

# Export with smaller input size
python export_onnx_nms.py \
    --weights runs/train/edge_model/best.pt \
    --output edge_crack_detector.onnx \
    --img-height 416 \
    --img-width 416 \
    --conf-thres 0.25 \
    --iou-thres 0.45
```
