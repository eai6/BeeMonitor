"""Segment training (memory/93): outlines in, a -seg model out.

A polygon label trains as its outline and a box label as its rectangle; the
job asks for the base model's -seg weights, and a fine-tune source must have
learned the same task.
"""

from types import SimpleNamespace

from django.contrib.auth import get_user_model
from django.http import QueryDict
from django.test import SimpleTestCase, TestCase

from apps.annotations.models import Annotation, AnnotationProject
from apps.training.forms import TrainingCreateForm
from apps.training.labels import label_lines
from apps.training.models import CustomModel, TrainingJob
from apps.training.views import _build_training_payload, ultralytics_weights
from apps.videos.models import Video

User = get_user_model()

FLOWER = {"class": "flower", "class_id": 0, "x": 100, "y": 50, "w": 100, "h": 100,
          "points": [[100, 50], [200, 100], [150, 150]]}
BEE = {"class": "bee", "class_id": 1, "x": 0, "y": 0, "w": 50, "h": 25}


def frame(*boxes):
    return SimpleNamespace(image_width=200, image_height=100, boxes=list(boxes))


class LabelLineTests(SimpleTestCase):
    def test_detect_writes_every_label_as_its_box(self):
        lines = label_lines(frame(FLOWER, BEE)).splitlines()
        self.assertEqual(lines, ["0 0.750000 1.000000 0.500000 1.000000",
                                 "1 0.125000 0.125000 0.250000 0.250000"])

    def test_segment_writes_a_polygon_as_its_outline(self):
        line = label_lines(frame(FLOWER), task="segment")
        self.assertEqual(line, "0 0.500000 0.500000 1.000000 1.000000 0.750000 1.000000")

    def test_segment_writes_a_box_as_a_rectangle(self):
        line = label_lines(frame(BEE), task="segment")
        self.assertEqual(line, "1 0.000000 0.000000 0.250000 0.000000 "
                               "0.250000 0.250000 0.000000 0.250000")

    def test_a_class_subset_drops_and_renumbers(self):
        self.assertEqual(label_lines(frame(FLOWER, BEE), {"bee": 0}, "segment"),
                         "0 0.000000 0.000000 0.250000 0.000000 "
                         "0.250000 0.250000 0.000000 0.250000")
        self.assertEqual(label_lines(frame(BEE), {"flower": 0}, "segment"), "")

    def test_points_off_the_frame_are_kept_on_it(self):
        off = dict(FLOWER, points=[[-10, 50], [250, 100], [150, 150]])
        self.assertTrue(label_lines(frame(off), task="segment").startswith(
            "0 0.000000 0.500000 1.000000 1.000000"))


class WeightsTests(SimpleTestCase):
    def test_segment_asks_for_the_seg_weights(self):
        self.assertEqual(ultralytics_weights("yolov11s", "segment"), "yolo11s-seg")
        self.assertEqual(ultralytics_weights("yolo26n", "segment"), "yolo26n-seg")
        self.assertEqual(ultralytics_weights("yolo26n"), "yolo26n")


class SegmentJobTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("seg", password="x")
        self.project = AnnotationProject.objects.create(
            user=self.user, name="Flowers", classes=["flower", "bee"])
        v = Video.objects.create(user=self.user, title="c1", storage_key="s/c1.mp4",
                                 file_size_bytes=1, status=Video.Status.READY)
        self.project.videos.add(v)
        Annotation.objects.create(project=self.project, video=v, frame_number=0,
                                  image_width=200, image_height=100, boxes=[FLOWER, BEE])
        Annotation.objects.create(project=self.project, video=v, frame_number=1,
                                  image_width=200, image_height=100, boxes=[BEE])

    def form(self, **data):
        q = QueryDict(mutable=True)
        q.update({"project": self.project.pk, "name": "f", "task": "segment",
                  "base_model": "yolo26s", "frame_filter": "all", "epochs": 10,
                  "image_size": 640, "batch_size": 8, "val_percent": 20, **data})
        q.setlist("class_subset", ["flower", "bee"])
        return TrainingCreateForm(data=q, user=self.user)

    def test_a_segment_job_trains_outlines_and_rectangles(self):
        job = TrainingJob.objects.create(user=self.user, project=self.project, name="f",
                                         base_model="yolo26s", task="segment",
                                         class_subset=["flower"], frames_with_class=True)
        classes, videos = _build_training_payload(job)
        self.assertEqual(classes, ["flower"])
        frames = videos[0]["frames"]
        self.assertEqual(len(frames), 1)   # only the frame with a flower
        self.assertEqual(len(frames[0]["label"].split()), 7)   # class + 3 points
        job.refresh_from_db()
        self.assertEqual((job.metrics["dataset"]["task"], job.metrics["dataset"]["outline_labels"],
                          job.metrics["dataset"]["box_labels"]), ("segment", 1, 0))

    def test_segment_from_scratch_is_fine(self):
        form = self.form()
        self.assertTrue(form.is_valid(), form.errors)
        self.assertEqual(form.cleaned_data["task"], "segment")

    def test_segment_cannot_fine_tune_a_box_model(self):
        form = self.form(base_model="default")
        self.assertFalse(form.is_valid())
        self.assertIn("base_model", form.errors)

    def test_a_segment_model_fine_tunes_a_segment_job_only(self):
        cm = CustomModel.objects.create(user=self.user, name="outlines", base_model="yolo26s",
                                        task="segment", storage_key="custom/1/9/best.pt")
        self.assertTrue(self.form(base_model=f"cm:{cm.pk}").is_valid())
        self.assertFalse(self.form(base_model=f"cm:{cm.pk}", task="detect").is_valid())


class PagesTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("segp", password="x")
        self.client.force_login(self.user)
        self.project = AnnotationProject.objects.create(user=self.user, name="P",
                                                        classes=["flower"])

    def test_the_form_offers_detect_and_segment(self):
        from django.urls import reverse
        page = self.client.get(reverse("training:create")).content.decode()
        self.assertIn('value="segment"', page)
        self.assertIn('value="detect"', page)

    def test_a_segment_job_page_shows_its_outlines_and_mask_scores(self):
        from django.urls import reverse
        job = TrainingJob.objects.create(
            user=self.user, project=self.project, name="f", base_model="yolo26s",
            task="segment", status=TrainingJob.Status.COMPLETED,
            metrics={"mAP50": 0.8, "mask_mAP50": 0.71, "mask_mAP50_95": 0.4,
                     "mask_precision": 0.7, "mask_recall": 0.6,
                     "dataset": {"frames": 3, "videos": 1, "task": "segment",
                                 "outline_labels": 5, "box_labels": 2}})
        page = self.client.get(reverse("training:detail", args=[job.pk])).content.decode()
        self.assertIn("Mask mAP50", page)
        self.assertIn("0.710", page)
        self.assertIn("5 outlines · 2 boxes as rectangles", page)
