"""A Segment model's outlines as references (memory/93, step 2b).

A sampled Detect node wired into a reference input makes one reference per
distinct object. With a Segment model each detection carries its outline,
so the reference is the flower, not the board around it.
"""

from types import SimpleNamespace

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase

from apps.pipelines import executors, ops
from apps.videos.models import Video

User = get_user_model()

# A triangle in a 100 x 100 box at (100, 100), on a 400 x 200 frame.
TRIANGLE = [[100, 100], [200, 100], [100, 200]]


def flower(conf=0.9, points=TRIANGLE, dx=0):
    b = {"x": 100 + dx, "y": 100, "w": 100, "h": 100, "class": "flower", "confidence": conf}
    if points:
        b["points"] = [[x + dx, y] for x, y in points]
    return b


class ClusteringTests(SimpleTestCase):
    def test_a_flower_seen_on_three_frames_keeps_its_best_outline(self):
        frames = [{"frame_number": 0, "boxes": [flower(0.6, dx=2)]},
                  {"frame_number": 10, "boxes": [flower(0.9)]},
                  {"frame_number": 20, "boxes": [flower(0.7, points=None)]}]
        rows = ops.count_distinct_objects(frames, "flower")["rows"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["points"], [[100.0, 100.0], [200.0, 100.0], [100.0, 200.0]])

    def test_a_cluster_whose_best_box_has_no_outline_borrows_one(self):
        frames = [{"frame_number": 0, "boxes": [flower(0.9, points=None)]},
                  {"frame_number": 10, "boxes": [flower(0.5)]}]
        self.assertIn("points", ops.count_distinct_objects(frames)["rows"][0])

    def test_boxes_only_rows_are_as_before(self):
        rows = ops.count_distinct_objects([{"frame_number": 0, "boxes": [flower(points=None)]}])["rows"]
        self.assertNotIn("points", rows[0])
        self.assertEqual(ops.sampled_boxes([{"frame_number": 0, "boxes": [flower()]}]),
                         [(0, (100.0, 100.0, 200.0, 200.0), 0.9)])


class ReferenceTests(TestCase):
    def setUp(self):
        user = User.objects.create_user("segref", password="x")
        self.video = Video.objects.create(user=user, title="board", storage_key="s/b.mp4",
                                          file_size_bytes=1, status=Video.Status.READY,
                                          width=400, height=200)

    def references(self, frames):
        steps = [{"id": "v", "block_type": "input.video"}, {"id": "d", "block_type": "detect.objects"}]
        context = {"v": {"artifact": "video", "video_id": self.video.pk}}
        run = SimpleNamespace(steps=steps)
        return executors._sampled_references(frames, "flower", run, 1, context)

    def test_the_reference_is_the_outline_scaled_to_the_frame(self):
        refs = self.references([{"frame_number": 0, "boxes": [flower()]}])
        self.assertEqual(refs, [{"id": 1, "box": [0.25, 0.5, 0.5, 1.0],
                                 "points": [[0.25, 0.5], [0.5, 0.5], [0.25, 1.0]]}])

    def test_a_visit_counts_inside_the_flower_not_its_box(self):
        roi = {"artifact": "roi", "nest_layout": self.references(
            [{"frame_number": 0, "boxes": [flower()]}])}
        ref = ops.roi_references(roi)[0]
        self.assertTrue(ops._inside(0.3, 0.6, ref))     # on the petals
        self.assertFalse(ops._inside(0.45, 0.95, ref))  # in the box, on the board



class PickerTests(TestCase):
    def test_a_segment_model_says_so_in_the_detect_nodes_picker(self):
        from apps.training.model_classes import yolo_models
        from apps.training.models import CustomModel

        user = User.objects.create_user("segpick", password="x")
        CustomModel.objects.create(user=user, name="Flowers", base_model="yolo26s",
                                   task="segment", storage_key="custom/1/2/best.pt",
                                   classes=["flower"])
        names = [m["name"] for m in yolo_models(user)]
        self.assertIn("Flowers · Segment (outlines)", names)
