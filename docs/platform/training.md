# Training

Train a detector on one of your [annotation projects](annotations.md), or upload one you trained elsewhere.
Your models then appear in a pipeline's **Detect** step.

## Train a model

**Training → New Training Job**:

| Setting | What it means |
|---|---|
| **Annotation project** | The labelled frames to learn from |
| **Classes to train** | All classes for a full model, or only some: boxes of unchecked classes are dropped |
| **Training frames** | All frames, or **Human-reviewed only**: just the frames you checked, so the labels are better but there are fewer of them. You can also skip frames that contain none of the chosen classes |
| **Base model** | Fine-tune an existing model (recommended, best for new footage), or train from scratch |
| **Val split** | The share of frames held back to watch the model while it trains (default 20%) |
| **Test split** | The share of frames kept out of training altogether and scored once with the finished model (default 10%; 0 for none) |

Frames are split by clip: every frame of a clip goes to the same set, so near-identical neighbouring frames
can't end up in both training and test. With large clips the shares come out close to the settings, not
exactly; the job page shows the real counts. To test on whole days instead, list them under the project's
**Leave out these days** setting.

Training runs on an A10G GPU and typically takes 500 to 5,000 GPU seconds, depending on the number of
frames and epochs.

<figure markdown>
  ![The New Training Job form: annotation project, job name, base model, training frames, classes, epochs, image size, batch size, and validation split](../assets/platform/training-new.png)
  <figcaption>New training job.</figcaption>
</figure>

## A training job

The job page shows its configuration and status, and, when it finishes:

- **Training metrics** on the validation frames: mAP50, mAP50-95, precision and recall, and how they changed
  over the epochs;
- **Test set** metrics, the same four, on the test frames the model never saw;
- **Validation predictions**: the model's boxes on held-back frames, to check by eye;
- the **resulting model**, ready to choose in a pipeline.

<figure markdown>
  ![A finished training job: configuration, status, metrics (mAP50 0.803, precision 0.815, recall 0.825) and the resulting model](../assets/platform/training-job.png)
  <figcaption>A finished training job.</figcaption>
</figure>


## Custom models

**Custom Models** lists every model you own. **Upload Model** adds a YOLO model you trained elsewhere
(`.pt` or `.onnx`). Choose what it detects, which decides where it is offered in a pipeline.

On a model's page, **Publish** makes it public: anyone can choose it in a pipeline, under [Browse](browse.md).
**Make private** undoes it.
