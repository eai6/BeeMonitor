"""Tests for chunked tracking of long videos (spawn ranges + result merge)."""

import io
import os
from types import SimpleNamespace
from unittest import mock

from django.contrib.auth.models import User
from django.test import TestCase

from apps.analysis import views
from apps.analysis.models import Job
from apps.videos.models import Video


def _video(duration, fps=25.0):
    return SimpleNamespace(duration_seconds=duration, fps=fps)


class ChunkRangesTest(TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"BEEMONITOR_CHUNK_TRACKING": "1"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_gated_off_by_default(self):
        with mock.patch.dict(os.environ, {"BEEMONITOR_CHUNK_TRACKING": ""}):
            self.assertIsNone(views._chunk_ranges(_video(9999), "yolo"))

    def test_short_and_unknown_duration_stay_single(self):
        self.assertIsNone(views._chunk_ranges(_video(600), "yolo"))     # < 1200s
        self.assertIsNone(views._chunk_ranges(_video(None), "sam3"))    # unknown
        self.assertIsNone(views._chunk_ranges(_video(0), "sam3"))

    def test_yolo_long_video_contiguous_chunks(self):
        ranges = views._chunk_ranges(_video(3600, fps=25), "yolo")  # 1h @25fps
        self.assertEqual(len(ranges), 3)
        self.assertEqual(ranges[0][0], 0)
        for (s1, e1), (s2, _e2) in zip(ranges, ranges[1:]):
            self.assertEqual(e1, s2)  # shared boundaries: no gap, no overlap
        self.assertIsNone(ranges[-1][1])  # last chunk runs to EOF

    def test_sam3_uses_tiny_chunks(self):
        ranges = views._chunk_ranges(_video(600, fps=25), "sam3")  # 10 min
        self.assertEqual(len(ranges), 10)  # 60s chunks
        # a 10-min video is a single invocation for YOLO
        self.assertIsNone(views._chunk_ranges(_video(600, fps=25), "yolo"))

    def test_track_id_remap(self):
        self.assertEqual(views._remap_chunk_track_id("7", 0), "7")
        self.assertEqual(views._remap_chunk_track_id("7", 2), "2000007")
        self.assertEqual(views._remap_chunk_track_id("x9", 1), "1_x9")
        # No collisions across chunks for realistic id ranges
        self.assertNotEqual(views._remap_chunk_track_id("1", 1),
                            views._remap_chunk_track_id("1000001", 0))


class _FakeS3:
    """Blob-path -> bytes store standing in for the processed bucket."""

    def __init__(self, blobs):
        self.blobs = dict(blobs)
        self.uploaded = {}

    def download_to_stream(self, container, path, buf):
        buf.write(self.blobs[path])

    def upload_stream(self, container, path, stream, content_type=""):
        self.uploaded[path] = stream.read()


EVENTS_CSV_0 = b"frame_number,track_id,nest,action\n100,1,3,Exit\n250,2,3,Entry\n"
EVENTS_CSV_1 = b"frame_number,track_id,nest,action\n1600,1,4,Exit\n"


class MergeChunkResultsTest(TestCase):
    def test_merge_concats_namespaces_and_sums(self):
        user = User.objects.create_user("ed", password="x")
        video = Video.objects.create(user=user, title="v", storage_key="k",
                                     file_size_bytes=0)
        job = Job.objects.create(user=user, video=video, modal_job_id="mid123")

        chunks = [
            {"i": 0, "result": {
                "events_csv_path": "u/c0/events.csv", "tracking_csv_path": "",
                "total_events": 2, "entry_count": 1, "exit_count": 1,
                "unique_tracks": 2, "nest_count": 3, "foraging_trip_count": 1,
                "interaction_count": 0, "execution_seconds": 100.5,
                "summary_stats": {"video_fps": 25.0}}},
            {"i": 1, "result": {
                "events_csv_path": "u/c1/events.csv", "tracking_csv_path": "",
                "total_events": 1, "entry_count": 0, "exit_count": 1,
                "unique_tracks": 1, "nest_count": 4, "foraging_trip_count": 0,
                "interaction_count": 0, "execution_seconds": 50.0,
                "summary_stats": {"video_fps": 25.0}}},
        ]
        fake = _FakeS3({"u/c0/events.csv": EVENTS_CSV_0,
                        "u/c1/events.csv": EVENTS_CSV_1})
        with mock.patch("config.storage.get_s3_client", return_value=fake):
            merged = views._merge_chunk_results(job, chunks)

        key = f"{user.pk}/mid123/events.csv"
        self.assertEqual(merged["events_csv_path"], key)
        body = fake.uploaded[key].decode()
        lines = body.strip().splitlines()
        self.assertEqual(len(lines), 4)  # header + 3 rows
        # Frame numbers untouched (already absolute); chunk-1 track ids namespaced.
        self.assertIn("100,1,3,Exit", lines[1])
        self.assertIn("1600,1000001,4,Exit", lines[3])

        self.assertEqual(merged["total_events"], 3)
        self.assertEqual(merged["exit_count"], 2)
        self.assertEqual(merged["unique_tracks"], 3)
        self.assertEqual(merged["nest_count"], 4)
        self.assertEqual(merged["execution_seconds"], 150.5)
        self.assertEqual(merged["summary_stats"]["chunked"], 2)
        self.assertEqual(merged["annotated_video_path"], "")
        self.assertEqual(merged["tracking_csv_path"], "")


TRACKING_CSV_0 = (b"frame,track_id,x1,y1,x2,y2\n"
                  b"100,1,0,0,10,10\n101,1,1,0,11,10\n"
                  b"298,2,500,500,540,540\n299,2,502,500,542,540\n")
TRACKING_CSV_1 = (b"frame,track_id,x1,y1,x2,y2\n"
                  b"300,1,504,501,544,541\n301,1,506,501,546,541\n"
                  b"1600,2,90,90,120,120\n")
EVENTS_CSV_1B = b"frame_number,track_id,nest,action\n301,1,4,Exit\n1600,2,4,Exit\n"


class ChunkedTrackNumbersTest(TestCase):
    """A chunked clip's tracks are numbered 1, 2, 3 … across the clip, with a
    chunk column, not chunk i × 1,000,000 + n (memory/90)."""

    def test_tracks_continue_across_chunks_and_events_follow(self):
        user = User.objects.create_user("ed", password="x")
        video = Video.objects.create(user=user, title="v", storage_key="k", file_size_bytes=0)
        job = Job.objects.create(user=user, video=video, modal_job_id="mid9")
        result = {"total_events": 0, "unique_tracks": 2, "execution_seconds": 1,
                  "summary_stats": {"video_fps": 25.0}}
        chunks = [
            {"i": 0, "start_frame": 0, "result": {**result, "events_csv_path": "",
                                                  "tracking_csv_path": "u/c0/t.csv"}},
            {"i": 1, "start_frame": 300, "result": {**result, "events_csv_path": "u/c1/e.csv",
                                                    "tracking_csv_path": "u/c1/t.csv"}},
        ]
        fake = _FakeS3({"u/c0/t.csv": TRACKING_CSV_0, "u/c1/t.csv": TRACKING_CSV_1,
                        "u/c1/e.csv": EVENTS_CSV_1B})
        with mock.patch("config.storage.get_s3_client", return_value=fake):
            merged = views._merge_chunk_results(job, chunks)

        import csv as _csv
        tracking = list(_csv.DictReader(io.StringIO(
            fake.uploaded[f"{user.pk}/mid9/tracking.csv"].decode())))
        by_track = {}
        for r in tracking:
            by_track.setdefault(r["track_id"], set()).add(r["chunk"])
        # Chunk 1's tracks 1 and 2; track 2 crossed the seam and stays track 2
        # in chunk 1; chunk 2's own track 2 carries on as track 3.
        self.assertEqual(by_track, {"1": {"1"}, "2": {"1"}, "3": {"2"}})
        self.assertEqual(merged["unique_tracks"], 3)
        events = fake.uploaded[f"{user.pk}/mid9/events.csv"].decode().strip().splitlines()
        self.assertEqual([line.split(",")[1] for line in events[1:]], ["2", "3"])
