---
license: cc-by-4.0
pretty_name: BeeMonitor 2024 — solitary bee nest video
task_categories:
- object-detection
- video-classification
tags:
- biology
- ecology
- pollinators
- bees
- video
size_categories:
- 1K<n<10K
configs:
- config_name: clips
  data_files: metadata.csv
  default: true
- config_name: trips
  data_files: tables/trips.csv
- config_name: review_events
  data_files: tables/review_events.csv
- config_name: review_trips
  data_files: tables/review_trips.csv
- config_name: review_clips
  data_files: tables/review_clips.csv
- config_name: nesting
  data_files: tables/nesting.csv
---

# BeeMonitor 2024: solitary bee nest video

Everything behind *BeeMonitor: Automated IoT video surveillance and an AI-powered video processing
system for monitoring the foraging and nesting behavior of cavity-nesting solitary bees*
([bioRxiv](https://www.biorxiv.org/content/10.64898/2026.07.10.737879v1)): the video of the 2024 field
season, the tables behind every figure, the two detection models with the frames they were trained on,
the hardware to build the camera unit, and the source code at the paper's release.

{{N_CLIPS}} clips (about 10 minutes each, {{TB}} TB) recorded by BeeMonitor units at bee hotels at two
sites in State College, Pennsylvania, from {{FIRST_DAY}} to {{LAST_DAY}}. {{N_CV}} of them form the
computer-vision evaluation: a reviewer checked every exit and entry in them (`in_cv_evaluation = true`).

The videos and tables are CC BY 4.0; the models, code and hardware files are AGPL-3.0 (see Licence).

## Evaluation

The pipeline against the reviewers, on the {{N_CV}} reviewed clips (24.4 h) from Site 1 and Site 2, as in the
paper:

| Measure | Precision | Recall | n |
|---|---|---|---|
| Exits | 0.91 | 0.98 | 1,196 |
| Entries | 0.91 | 0.97 | 1,189 |
| Foraging trips | 0.83 | 0.95 | 825 |

n is the number of exits, entries or trips in the reviewed clips (true positives plus false negatives).
They are computed from `tables/review_events.csv` and `tables/review_trips.csv` (see `REPRODUCE.md`).
The insect detector scores mAP50 0.978 and mAP50-95 0.717 on its validation frames.

## Layout

| Path | What it is |
|---|---|
| `metadata.csv` | One row per clip: `file_name` (the video's path), site, date, start and end time, frame rate, whether the pipeline completed, its event counts, `in_cv_evaluation` |
| `videos/<site>/<date>/<clip>.mp4` | The clips as recorded |
| `tables/trips.csv` | Every foraging trip the pipeline detected: tube (`reference`), exit and entry time, duration |
| `tables/review_events.csv` | Exits and entries in the reviewed clips, with the reviewer's call (`review`) |
| `tables/review_trips.csv` | Trips in the reviewed clips, with the reviewer's call and `source` (pipeline or reviewer) |
| `tables/review_clips.csv` | The reviewed clips |
| `tables/nesting.csv` | One row per nest cell at collection |
| `models/insect_detector_yolo26m/` | The insect detector the paper used (YOLO26m): weights, training settings, per-epoch metrics |
| `models/nest_detector_yolo12m/` | The nest and hotel detector (YOLOv12m) |
| `training_data/*.zip` | Each model's training frames and labels in YOLO format, with its train/validation split |
| `hardware/` | The field unit in two versions: the 2024 unit that recorded these videos (bill of parts, case STL files) and the current one (assembly manual, case STL files) |
| `code/` | The source code at the paper's release ({{CODE_TAG}}) |
| `beemonitor_figures.ipynb` | The code behind every figure and table of the paper; it runs beside `tables/` and `metadata.csv` |
| `REPRODUCE.md` | How to reproduce the figures and the CV evaluation |

Sites are Site 1 and Site 2, as in the paper. Reviewers are `reviewer_1`, `reviewer_2`, …

## Use

```python
from datasets import load_dataset

clips = load_dataset("{{REPO}}", "clips", split="train")      # the clip table
cv = clips.filter(lambda r: r["in_cv_evaluation"])
trips = load_dataset("{{REPO}}", "trips", split="train")
```

Download clips, a model or a whole folder with `huggingface_hub`:

```python
from huggingface_hub import hf_hub_download, snapshot_download

clip = hf_hub_download("{{REPO}}", cv[0]["file_name"], repo_type="dataset")
snapshot_download("{{REPO}}", repo_type="dataset", allow_patterns=["models/*", "tables/*"])
```

## Definitions

Trip windows, nest rounds and how events and trips were scored (accepted = true positive, rejected =
false positive, added by a reviewer = false negative) are in the paper and in `research/README.md` of
the code.

## Models not included

The pipeline also uses two models that are not ours to republish:
BeeMachine (Spiesman et al. 2021) for species, and
[SAM 3](https://huggingface.co/facebook/sam3) (Meta's licence) for tracking on the platform.

## People in the footage

The cameras face the bee hotels. People may appear briefly when a unit or a nest was serviced. If you
appear in a clip and want it removed, open a discussion on this dataset.

## Licence

Videos and tables: CC BY 4.0. Models, code and hardware files: AGPL-3.0 (the models were trained with
Ultralytics, which is AGPL-3.0).

## Citation

The paper: see the bioRxiv link above. This dataset: the DOI on this page.
