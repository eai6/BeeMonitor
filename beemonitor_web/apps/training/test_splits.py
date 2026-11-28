"""Train / val / test by clip (apps/training/splits.py)."""

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase

from apps.annotations.models import AnnotationProject
from apps.training.forms import TrainingCreateForm
from apps.training.models import TrainingJob
from apps.training.splits import assign_splits


def _clips(sizes):
    return [{"video_blob_path": f"1/c{i:03d}.mp4", "video_title": f"c{i:03d}",
             "frames": [{"filename": f"c{i:03d}_f{j:06d}.jpg"} for j in range(n)]}
            for i, n in enumerate(sizes)]


class AssignSplitsTests(SimpleTestCase):
    def test_shares_of_frames_land_near_the_targets(self):
        clips = _clips([10] * 50)                       # 500 frames
        out = assign_splits(clips, 20, 10, seed=7)
        self.assertEqual(out["frames"], {"train": 350, "val": 100, "test": 50})
        self.assertEqual(sum(out["clips"].values()), 50)

    def test_a_clip_is_never_split(self):
        clips = _clips([3, 9, 1, 14, 6, 2, 8, 5])
        assign_splits(clips, 20, 10, seed=1)
        self.assertTrue(all(va["split"] in ("train", "val", "test") for va in clips))

    def test_the_same_job_gets_the_same_split(self):
        a, b = _clips([4] * 30), _clips([4] * 30)
        assign_splits(a, 20, 10, seed=42)
        assign_splits(list(reversed(b)), 20, 10, seed=42)
        self.assertEqual({va["video_title"]: va["split"] for va in a},
                         {va["video_title"]: va["split"] for va in b})

    def test_no_test_set_at_zero_percent(self):
        out = assign_splits(_clips([5] * 20), 20, 0, seed=3)
        self.assertEqual(out["frames"]["test"], 0)

    def test_too_few_clips_keep_the_old_rule(self):
        clips = _clips([12])
        out = assign_splits(clips, 20, 10, seed=3)
        self.assertNotIn("split", clips[0])
        self.assertEqual(sum(out["frames"].values()), 0)

    def test_training_is_never_left_empty(self):
        clips = _clips([100, 1, 1])
        out = assign_splits(clips, 50, 40, seed=0)
        self.assertGreater(out["frames"]["train"], 0)


class RecordAndFormTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user("t", email="t@x.org")
        self.project = AnnotationProject.objects.create(user=self.user, name="p", classes=["insect"])

    def test_the_job_keeps_which_clip_went_where(self):
        from apps.training.views import _record_splits

        job = TrainingJob.objects.create(user=self.user, project=self.project, name="j",
                                         base_model="yolo26m", val_percent=20, test_percent=10)
        clips = _clips([10] * 20)
        _record_splits(job, clips)
        job.refresh_from_db()
        d = job.metrics["dataset"]
        self.assertEqual(d["split_by"], "clip")
        self.assertEqual(sum(d["split_frames"].values()), 200)
        self.assertEqual(sorted(sum(d["splits"].values(), [])), [va["video_title"] for va in clips])
        self.assertEqual(len(d["splits"]["test"]), d["split_clips"]["test"])

    def test_form_defaults_to_ten_and_caps_the_held_out_share(self):
        self.assertEqual(TrainingJob._meta.get_field("test_percent").default, 10)
        from django.http import QueryDict

        def form(**extra):
            qd = QueryDict(mutable=True)
            for k, v in {"project": self.project.pk, "name": "j", "base_model": "default",
                         "frame_filter": "all", "epochs": 10, "image_size": 640,
                         "batch_size": 16, "val_percent": 40, "class_subset": "insect",
                         **extra}.items():
                qd.setlist(k, [str(v)])
            return TrainingCreateForm(qd, user=self.user)

        ok = form()
        self.assertTrue(ok.is_valid(), ok.errors)
        self.assertEqual(ok.cleaned_data["test_percent"], 10)
        form = form(test_percent=30)
        self.assertFalse(form.is_valid())
        self.assertIn("test_percent", form.errors)


class LateFailureTests(TestCase):
    """SageMaker can fail a job after its weights were saved (job 11 ran out
    of memory rendering previews); the model must not be thrown away."""

    def setUp(self):
        self.user = get_user_model().objects.create_user("p", email="p@x.org")
        self.project = AnnotationProject.objects.create(user=self.user, name="p", classes=["insect"])
        self.job = TrainingJob.objects.create(
            user=self.user, project=self.project, name="j", base_model="yolo26m",
            status=TrainingJob.Status.TRAINING, modal_call_id="bm-train-x")

    def poll(self, result):
        import io
        import json
        from unittest import mock

        from apps.training.views import poll_training_jobs

        sm, s3 = mock.MagicMock(), mock.MagicMock()
        sm.describe_training_job.return_value = {
            "TrainingJobStatus": "Failed", "FailureReason": "ClientError: more memory"}
        if result is None:
            s3.get_object.side_effect = Exception("NoSuchKey")
        else:
            s3.get_object.return_value = {"Body": io.BytesIO(json.dumps(result).encode())}
        with mock.patch("apps.training.views._boto3", side_effect=lambda n: sm if n == "sagemaker" else s3):
            poll_training_jobs()
        self.job.refresh_from_db()

    def test_a_saved_model_survives_a_later_crash(self):
        from apps.training.models import CustomModel

        self.poll({"status": "completed", "storage_key": "custom/1/9/best.pt",
                   "metrics": {"mAP50": 0.86}, "train_count": 8, "val_count": 2, "test_count": 1})
        self.assertEqual(self.job.status, TrainingJob.Status.COMPLETED)
        self.assertIn("model was saved", self.job.error_message)
        self.assertEqual(self.job.metrics["test_count"], 1)
        self.assertTrue(CustomModel.objects.filter(training_job=self.job,
                                                   storage_key="custom/1/9/best.pt").exists())

    def test_a_crash_before_the_model_is_a_failure(self):
        self.poll(None)
        self.assertEqual(self.job.status, TrainingJob.Status.FAILED)
        self.assertIn("more memory", self.job.error_message)
