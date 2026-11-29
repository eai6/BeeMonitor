# Reproducing the paper from this dataset

Two levels. The first needs only the tables and takes a minute; the second runs the models on the
clips.

## 1. The figures and the CV evaluation numbers (tables only)

Every figure and the precision and recall of the CV evaluation are computed from the tables, so they
reproduce exactly.

```bash
pip install "huggingface_hub>=1.0" "numpy>=2.0" "pandas>=2.2" "scipy>=1.13" "matplotlib>=3.9" jupyterlab
hf download {{REPO}} --repo-type dataset --include "tables/*" "metadata.csv" "beemonitor_figures.ipynb" --local-dir beemonitor-2024
cd beemonitor-2024 && jupyter lab beemonitor_figures.ipynb    # then Run All (about 30 s)
```

`beemonitor_figures.ipynb` holds the code behind every figure and table of the paper, one section per
figure. Beside `tables/` and `metadata.csv` it reads them as they are, and it writes each figure (PNG
and PDF) and table to `output/`. It is saved with its outputs, so it can also be read without running.
The same notebook is `research/beemonitor_figures.ipynb` in the code.

One Site 2 clip (2024-05-21 13:50) has no stored video, so it is not in `metadata.csv`: the recorded
video figure counts 2,592 usable Site 2 clips where the paper's data has 2,593. The hours, the trips and
every other result are the same.

CV scoring: in `tables/review_events.csv` an event the reviewer `accepted` is a true positive,
`rejected` is a false positive, and an event the reviewer added is a false negative. Trips in
`tables/review_trips.csv` are scored the same way, with `source = reviewer` for the trips a reviewer
created. This archive holds the {{N_CV}} reviewed clips from Site 1 and Site 2.

## 2. Running the models on the clips

```bash
hf download {{REPO}} --repo-type dataset --include "models/*" --local-dir beemonitor-2024
# the CV clips (about {{CV_GB}} GB); drop the filter for every clip
python - <<'EOF'
import csv
from huggingface_hub import hf_hub_download
for r in csv.DictReader(open("beemonitor-2024/metadata.csv")):
    if r["in_cv_evaluation"] == "true":
        hf_hub_download("{{REPO}}", r["file_name"], repo_type="dataset", local_dir="beemonitor-2024")
EOF
```

**The detectors on their own** (any computer; a GPU is faster):

```python
from ultralytics import YOLO

insects = YOLO("beemonitor-2024/models/insect_detector_yolo26m/best.pt")
nests = YOLO("beemonitor-2024/models/nest_detector_yolo12m/nest_detection.pt")
insects.predict("beemonitor-2024/videos/site_1/<date>/<clip>.mp4", save=True)
```

**The offline analysis engine** in the code (`src/beemonitor`) finds the nests, tracks insects and
writes one row per exit or entry:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e .        # in the code's folder
```

```python
from beemonitor import BeeMonitor
from beemonitor.core.config import Config

config = Config.default()
config.models.tracking = "beemonitor-2024/models/insect_detector_yolo26m/best.pt"
config.models.nest_detection = "beemonitor-2024/models/nest_detector_yolo12m/nest_detection.pt"
results = BeeMonitor(config=config).analyze_video("beemonitor-2024/videos/site_1/<date>/<clip>.mp4",
                                                  output_folder="output/")
print(results.events)
```

The paper's events came from the BeeMonitor platform, which runs the same detector with its own
tracker on a GPU server (`sagemaker_backend/` in the code). The offline engine is close to it but
not identical, so a re-run gives similar events, not the very same rows. The exact figures come from
level 1.

## The training sets

`training_data/insect_detector_yolo26m.zip` holds `images/`, `labels/` and `data.yaml` with the split
the model was trained on. To train again:

```python
from ultralytics import YOLO
YOLO("yolo26m.pt").train(data="insect_detector_yolo26m/data.yaml", **settings)
```

The settings are in `models/insect_detector_yolo26m/training.json`.
