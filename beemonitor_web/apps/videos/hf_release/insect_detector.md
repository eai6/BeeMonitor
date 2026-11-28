# Insect detector (YOLO26m)

The detector behind the paper's events and trips: it finds insects at the nest entrances in every
frame, and the tracker links its detections into exits and entries.

| | |
|---|---|
| Architecture | {{BASE_MODEL}}, fine-tuned on the BeeMonitor platform |
| Classes | {{CLASSES}} |
| Trained | {{TRAINED}}, {{EPOCHS_RUN}} of {{EPOCHS}} epochs (best at epoch {{BEST_EPOCH}}), image size {{IMGSZ}}, batch {{BATCH}} |
| Training data | {{FRAMES}} human-reviewed frames from {{CLIPS}} clips: {{N_TRAIN}} train, {{N_VAL}} validation (`training_data/insect_detector_yolo26m.zip`) |
| Validation | mAP50 {{MAP50}}, mAP50-95 {{MAP5095}}, precision {{PRECISION}}, recall {{RECALL}} |
| Licence | AGPL-3.0 |

Files:

- `best.pt`: the weights.
- `training.json`: every training setting and the final metrics.
- `results.csv`: the metrics of each epoch.

```python
from ultralytics import YOLO
YOLO("best.pt").predict("clip.mp4", save=True)
```
