"""Polygon labels (memory/93): an outline is saved with its box as its bounds."""

import json

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from apps.annotations.models import Annotation, AnnotationProject
from apps.annotations.shapes import clean_label
from apps.videos.models import Video

User = get_user_model()

FLOWER = [[100, 50], [160, 70], [150, 130], [90, 120]]


class CleanLabelTests(SimpleTestCase):
    def test_a_polygon_sets_its_box_to_its_bounds(self):
        b = clean_label({"x": 0, "y": 0, "w": 1, "h": 1, "class": "flower", "class_id": 0,
                         "points": FLOWER})
        self.assertEqual((b["x"], b["y"], b["w"], b["h"]), (90, 50, 70, 80))
        self.assertEqual(len(b["points"]), 4)

    def test_a_box_stays_a_box(self):
        box = {"x": 1, "y": 2, "w": 3, "h": 4, "class": "bee", "class_id": 0}
        self.assertEqual(clean_label(box), box)

    def test_an_outline_that_isnt_one_is_dropped(self):
        for bad in ([[1, 2], [3, 4]], "x", [[1, 2], [3], [5, 6]], [[1, 2], [3, "a"], [5, 6]],
                    [[True, 2], [3, 4], [5, 6]]):
            b = clean_label({"x": 1, "y": 2, "w": 3, "h": 4, "class": "bee", "points": bad})
            self.assertNotIn("points", b, bad)
            self.assertEqual((b["x"], b["w"]), (1, 3))


class SavePolygonTests(TestCase):
    def setUp(self):
        self.owner = User.objects.create_user("owner", password="x")
        self.project = AnnotationProject.objects.create(user=self.owner, name="P",
                                                        classes=["flower", "bee"])
        self.video = Video.objects.create(user=self.owner, title="c", storage_key="s/c.mp4",
                                          file_size_bytes=1, status=Video.Status.READY)
        self.project.videos.add(self.video)
        self.client.force_login(self.owner)

    def save(self, boxes):
        return self.client.post(reverse("annotations:save", args=[self.project.pk]),
                                json.dumps({"video_id": self.video.pk, "frame_number": 3,
                                            "boxes": boxes}),
                                content_type="application/json")

    def test_the_editor_saves_a_polygon_and_a_box_together(self):
        r = self.save([{"class": "flower", "class_id": 0, "x": 0, "y": 0, "w": 0, "h": 0,
                        "points": FLOWER},
                       {"class": "bee", "class_id": 1, "x": 5, "y": 6, "w": 7, "h": 8}])
        self.assertEqual(r.status_code, 200)
        flower, bee = Annotation.objects.get(frame_number=3).boxes
        self.assertEqual(flower["points"], [[float(x), float(y)] for x, y in FLOWER])
        self.assertEqual((flower["x"], flower["w"]), (90, 70))
        self.assertNotIn("points", bee)

    def test_boxes_must_be_a_list(self):
        self.assertEqual(self.save({"x": 1}).status_code, 400)

    def test_a_polygon_trains_a_detector_as_its_box(self):
        self.save([{"class": "flower", "class_id": 0, "points": FLOWER}])
        a = Annotation.objects.get(frame_number=3)
        cls, cx, cy, w, h = a.to_yolo_format().split()
        self.assertEqual(cls, "0")
        self.assertAlmostEqual(float(w), 70 / a.image_width, places=5)
