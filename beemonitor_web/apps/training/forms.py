from django import forms
from django.conf import settings

from apps.annotations.models import AnnotationProject

from . import hyperparams as hp
from .models import CustomModel, TrainingJob

_SELECT_CSS = "w-full border border-gray-300 rounded px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-amber-500 focus:border-amber-500"

# S3 key (models bucket) of the production bee-tracking model the inference
# pipeline uses (cloud/wrapper/model_manager.py: MODEL_VERSION/bee_tracking.pt).
DEFAULT_BEE_MODEL_KEY = getattr(
    settings, "BEEMONITOR_DEFAULT_BEE_MODEL_KEY", "v1/bee_tracking.pt")
DEFAULT_BEE_MODEL_LABEL = "BeeMonitor current bee-tracking model"


class TrainingCreateForm(forms.ModelForm):
    project = forms.ModelChoiceField(
        queryset=AnnotationProject.objects.none(),
        widget=forms.Select(attrs={"class": _SELECT_CSS}),
    )
    # One select for both fine-tune sources ("default", "cm:<pk>") and
    # from-scratch architectures (yolov8n, ...); clean() maps fine-tune
    # picks onto init_weights_key + a plain base_model value.
    base_model = forms.ChoiceField(
        label="Base Model",
        widget=forms.Select(attrs={"class": _SELECT_CSS}),
    )

    class Meta:
        model = TrainingJob
        fields = ["project", "name", "task", "base_model", "frame_filter",
                  "frames_with_class",
                  "epochs", "image_size", "batch_size", "val_percent", "test_percent"]
        widgets = {
            "task": forms.RadioSelect,
            "name": forms.TextInput(attrs={
                "class": "w-full border border-gray-300 rounded px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-amber-500 focus:border-amber-500",
                "placeholder": "My Training Job",
            }),
            "frames_with_class": forms.CheckboxInput(attrs={
                "class": "rounded border-gray-300 text-amber-600 focus:ring-amber-500",
            }),
            "frame_filter": forms.Select(attrs={
                "class": "w-full border border-gray-300 rounded px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-amber-500 focus:border-amber-500",
            }),
            "epochs": forms.NumberInput(attrs={
                "class": "w-full border border-gray-300 rounded px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-amber-500 focus:border-amber-500",
                "min": 1,
                "max": 500,
            }),
            "image_size": forms.NumberInput(attrs={
                "class": "w-full border border-gray-300 rounded px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-amber-500 focus:border-amber-500",
                "min": 320,
                "max": 1280,
                "step": 32,
            }),
            "batch_size": forms.NumberInput(attrs={
                "class": "w-full border border-gray-300 rounded px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-amber-500 focus:border-amber-500",
                "min": 1,
                "max": 128,
            }),
            "val_percent": forms.NumberInput(attrs={
                "class": "w-full border border-gray-300 rounded px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-amber-500 focus:border-amber-500",
                "min": 5,
                "max": 50,
            }),
            "test_percent": forms.NumberInput(attrs={
                "class": "w-full border border-gray-300 rounded px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-amber-500 focus:border-amber-500",
                "min": 0,
                "max": 40,
            }),
        }

    # No GPU choice: every training job runs on the A10G (ml.g5.xlarge), the
    # model's default gpu_tier. Picking a GPU was a setting nobody needed.

    def __init__(self, *args, user=None, **kwargs):
        super().__init__(*args, **kwargs)
        # Blank = the default 10% (clean_test_percent); 0 = no test set.
        self.fields["test_percent"].required = False
        # No task sent (an older form or a script) = Detect, as before.
        self.fields["task"].required = False
        if user:
            # Shared projects can be trained on: reading the dataset is a
            # viewer capability, and the training run spends the trainer's own
            # GPU budget rather than the project owner's.
            self.fields["project"].queryset = AnnotationProject.accessible(user)

        # Fine-tune sources (the production bee model + the user's ready
        # custom/trained models) and from-scratch architectures share the
        # Base Model select, as optgroups.
        finetune_choices = [("default", f"{DEFAULT_BEE_MODEL_LABEL} (fine-tune)")]
        self._custom_models = {}
        # Which task each fine-tune source learned: a Segment job can only
        # start from a Segment model, a Detect job from a Detect one.
        self.source_tasks = {"default": TrainingJob.Task.DETECT}
        if user:
            for cm in CustomModel.objects.filter(
                user=user, status=CustomModel.Status.READY, is_active=True,
            ).exclude(storage_key=""):
                self._custom_models[cm.pk] = cm
                self.source_tasks[f"cm:{cm.pk}"] = cm.task
                map50 = (cm.metrics or {}).get("mAP50")
                suffix = f" — mAP50 {map50}" if map50 else ""
                kind = " · Segment" if cm.task == TrainingJob.Task.SEGMENT else ""
                finetune_choices.append((f"cm:{cm.pk}", f"{cm.name}{kind}{suffix} (fine-tune)"))
        self.fields["base_model"].choices = [
            ("Fine-tune an existing model", finetune_choices),
            ("Train from scratch (COCO-pretrained)", list(TrainingJob.BaseModel.choices)),
        ]
        if not self.initial.get("base_model"):
            self.initial["base_model"] = "default"

        # Advanced settings, all optional: blank means Ultralytics' default.
        small = _SELECT_CSS.replace("px-3 py-2", "px-2 py-1.5")
        for name, label, kind, lo, hi, default, help_text in hp.FIELDS.values():
            if kind == "choice":
                field = forms.ChoiceField(choices=[(c, c) for c in lo], initial=default,
                                          widget=forms.Select(attrs={"class": small}))
            elif kind == "bool":
                field = forms.BooleanField(widget=forms.CheckboxInput(attrs={
                    "class": "rounded border-gray-300 text-amber-600 focus:ring-amber-500"}))
            else:
                cls = forms.IntegerField if kind == "int" else forms.FloatField
                field = cls(min_value=lo, max_value=hi, widget=forms.NumberInput(attrs={
                    "class": small, "placeholder": default,
                    "step": "1" if kind == "int" else "any"}))
            field.required = False
            field.label = label
            field.help_text = help_text
            self.fields["hp_" + name] = field

    def advanced_fields(self):
        """The advanced settings as ``[(group title, [bound fields])]``."""
        return [(title, [self["hp_" + f[0]] for f in group]) for title, group in hp.SPEC]

    def _clean_hyperparams(self, cleaned):
        """Keep only what was set. A number typed equal to its default is
        still kept, so the job records what the user asked for."""
        values = {}
        for name, _label, kind, _lo, _hi, default, _help in hp.FIELDS.values():
            v = cleaned.get("hp_" + name)
            if kind == "choice":
                if v and v != default:
                    values[name] = v
            elif kind == "bool":
                if v:
                    values[name] = True
            elif v is not None:
                values[name] = v
        if values.get("optimizer", "auto") == "auto":
            for name in hp.NEEDS_OPTIMIZER:
                if name in values:
                    self.add_error("hp_" + name, "Auto chooses its own — pick an optimizer "
                                                 "to set this.")
        self.instance.hyperparams = values

    def clean_val_percent(self):
        v = self.cleaned_data.get("val_percent")
        if v is None:
            return 20
        if not 5 <= v <= 50:
            raise forms.ValidationError("Validation split must be between 5% and 50%.")
        return v

    def clean_task(self):
        return self.cleaned_data.get("task") or TrainingJob.Task.DETECT

    def clean_test_percent(self):
        v = self.cleaned_data.get("test_percent")
        if v is None:
            return 10
        if not 0 <= v <= 40:
            raise forms.ValidationError("Test split must be between 0% and 40%.")
        return v

    def clean(self):
        cleaned = super().clean()
        self._clean_hyperparams(cleaned)
        if (cleaned.get("val_percent") or 0) + (cleaned.get("test_percent") or 0) > 60:
            self.add_error("test_percent", "Validation and test together can hold at most 60% of the frames.")

        # Class subset — checkboxes named "class_subset" (dynamic per project,
        # so validated here rather than as a ChoiceField). Empty stored subset
        # means "all classes"; unchecking everything is an error.
        project = cleaned.get("project")
        if project is not None:
            proj_classes = project.classes or []
            selected = set(self.data.getlist("class_subset"))
            subset = [c for c in proj_classes if c in selected]  # keep project order
            if not subset:
                raise forms.ValidationError("Select at least one class to train on.")
            # All classes selected → store empty (= train on everything).
            self.instance.class_subset = [] if len(subset) == len(proj_classes) else subset

        choice = cleaned.get("base_model") or ""
        valid_archs = {v for v, _ in TrainingJob.BaseModel.choices}
        task = cleaned.get("task") or TrainingJob.Task.DETECT
        source_task = self.source_tasks.get(choice)
        if source_task and source_task != task:
            self.add_error("base_model", (
                "A Segment job starts from a Segment model or from scratch: this model "
                "only learned boxes." if task == TrainingJob.Task.SEGMENT else
                "This is a Segment model: pick Segment, or a Detect model to fine-tune."))
            return cleaned
        if choice == "default":
            self.instance.init_weights_key = DEFAULT_BEE_MODEL_KEY
            self.instance.init_from_label = DEFAULT_BEE_MODEL_LABEL
            cleaned["base_model"] = TrainingJob.BaseModel.YOLOV8N
        elif choice.startswith("cm:"):
            cm = self._custom_models.get(int(choice[3:]))
            if cm is None:
                raise forms.ValidationError("Selected fine-tune model is unavailable.")
            self.instance.init_weights_key = cm.storage_key
            self.instance.init_from_label = cm.name
            cleaned["base_model"] = (
                cm.base_model if cm.base_model in valid_archs else TrainingJob.BaseModel.YOLOV8N)
        return cleaned


class ModelUploadForm(forms.Form):
    name = forms.CharField(max_length=200, widget=forms.TextInput(attrs={
        "class": "w-full border border-gray-300 rounded px-3 py-2 text-sm",
        "placeholder": "My Custom Nest Model",
    }))
    model_type = forms.ChoiceField(choices=[
        ("nest_detection", "Nest Detection"),
        ("bee_tracking", "Bee/Species Tracking"),
        ("custom", "Other / Custom"),
    ], widget=forms.Select(attrs={
        "class": "w-full border border-gray-300 rounded px-3 py-2 text-sm",
    }))
    model_file = forms.FileField(
        help_text="Upload a .pt YOLO model file",
        widget=forms.ClearableFileInput(attrs={"accept": ".pt,.pth,.onnx"}),
    )
    classes = forms.CharField(
        required=False,
        help_text="Comma-separated class names (e.g., bee, wasp, hover_fly)",
        widget=forms.TextInput(attrs={
            "class": "w-full border border-gray-300 rounded px-3 py-2 text-sm",
            "placeholder": "bee, wasp, hover_fly",
        }),
    )
