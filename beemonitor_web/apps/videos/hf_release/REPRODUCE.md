# Reproducing the paper from this dataset

Two levels. The first needs only the tables and takes a minute; the second runs the models on the
clips.

## 1. The figures and the CV evaluation numbers (tables only)

Every figure and the precision and recall of the CV evaluation are computed from the tables, so they
reproduce exactly.

```bash
pip install "huggingface_hub>=1.0"
hf download {{REPO}} --repo-type dataset --include "tables/*" "metadata.csv" "code/*" --local-dir beemonitor-2024
unzip beemonitor-2024/code/*.zip    # or: git clone https://github.com/eai6/BeeMonitor && git checkout {{CODE_TAG}}
```

The figures notebook is `research/beemonitor_figures.ipynb` in the code. It reads
`research/data/*.csv`: copy `beemonitor-2024/tables/*.csv` there, and `metadata.csv` as `files.csv`.
Its column names match these tables. Sites are `Site 1` / `Site 2` here, where the notebook's copy says
`mendels` / `natalies`.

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
