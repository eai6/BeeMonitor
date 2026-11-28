# Nest detector (YOLOv12m)

Finds the bee hotel and each nest tube's entrance in a frame. The pipeline runs it once per clip to
number the tubes (`reference` in the tables).

| | |
|---|---|
| Architecture | YOLOv12m (Ultralytics 8.3.225) |
| Classes | `hotel`, `nest` |
| Trained | 2025-11-06, 150 epochs, on Google Colab |
| Training data | Roboflow project `Osmia-cornifrons-Monitoring`, version 22: 190 images (176 train, 11 validation, 3 test), resized to 640×640, with Roboflow's crop and rotation augmentation (`training_data/nest_detector_yolo12m.zip`, YOLO format) |
| File | `nest_detection.pt` (the same file as `models/nest_detection.pt` in the code) |
| Licence | AGPL-3.0 |

```python
from ultralytics import YOLO
YOLO("nest_detection.pt").predict("frame.jpg")
```
