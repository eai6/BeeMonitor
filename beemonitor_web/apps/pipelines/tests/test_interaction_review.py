"""Reviewers' calls on interactions (memory/88).

A call says real or not and, for a real one, the true start and end; it sits
beside the interaction and never changes it. The Interactions CSV gains the
call and the true times; only the launcher and invited reviewers may call; a
recount keeps the call; the review page's metrics read the calls.
"""

import csv
import io
import json
import uuid

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from apps.analysis.models import Job, JobResult
from apps.analysis.test_job_primitives import _csv
from apps.devices.models import Device
from apps.pipelines import aggregate, interaction_review
from apps.pipelines.models import BatchMember, InteractionReview, Pipeline, PipelineRun
from apps.pipelines.recount import recount_run
from apps.videos.models import Video

User = get_user_model()

# One insect in tube 1 for frames 5-24 of a 40-frame clip.
TRACKING = [{"frame": f, "track_id": 3, "cx": 0.2 if 5 <= f < 25 else 0.5, "cy": 0.2 if 5 <= f < 25 else 0.5}
            for f in range(40)]


class _Clip(TestCase):
    """One clip with one in-tube interaction, frames 5-24."""

    def setUp(self):
        self.owner = User.objects.create_user("owner", password="x")
        self.maria = User.objects.create_user("maria", password="x")
        self.stranger = User.objects.create_user("stranger", password="x")
        device = Device.objects.create(owner=self.owner, name="Hotel", key_hash="hirv",
                                       prefix="bmk_irv", roi_override=[0.0, 0.0, 0.6, 0.6],
                                       nest_layout=[{"id": 1, "box": [0.1, 0.1, 0.3, 0.3]}])
        self.video = Video.objects.create(
            user=self.owner, device=device, title="clip", storage_key="irv/c.mp4",
            file_size_bytes=1, status=Video.Status.READY, recorded_at=timezone.now(),
            fps=25.0, width=1920, height=1080, duration_seconds=1.6)
        self.job = Job.objects.create(user=self.owner, video=self.video,
                                      status="completed", modal_job_id="irv-1")
        path = _csv(TRACKING, "irv.csv")
        JobResult.objects.create(job=self.job, tracking_csv_path=path,
                                 summary_stats={"video_fps": 25.0})
        self.batch = uuid.uuid4()
        self.run = PipelineRun.objects.create(
            pipeline=Pipeline.objects.create(user=self.owner, title="P"), user=self.owner,
            status="completed", batch_id=self.batch, started_at=self.job.created_at,
            steps=[{"id": "v", "block_type": "input.video",
                    "config": {"video_id": str(self.video.pk)}},
                   {"id": "r", "block_type": "reference.layout",
                    "config": {"source": "device_layout"}, "inputs": {"video": "v"}},
                   {"id": "a", "block_type": "analyze.interactions", "config": {},
                    "inputs": {"tracks": "m", "rois": "r"}}],
            context={"v": {"artifact": "video", "video_id": self.video.pk},
                     "m": {"artifact": "tracks", "job_id": self.job.pk,
                           "result": {"tracking_csv_path": path,
                                      "summary_stats": {"video_fps": 25.0}}}})
        recount_run(self.run)
        self.run.refresh_from_db()
        self.rows = interaction_review.interaction_rows(self.run)
        self.row = self.rows[0]
        self.key = interaction_review.interaction_key(self.row)
        self.url = reverse("analysis:interaction_review", args=[self.job.pk])

    def call(self, user, verdict, **extra):
        self.client.force_login(user)
        body = {"interaction_key": self.key, "verdict": verdict, **extra}
        return self.client.post(self.url, json.dumps(body), content_type="application/json")

    def csv_rows(self):
        self.client.force_login(self.owner)
        body = self.client.get(reverse("analysis:results_csv",
                                       kwargs={"pk": self.job.pk, "kind": "interactions"})).content
        return list(csv.DictReader(io.StringIO(body.decode())))



class InteractionReviewTests(_Clip):
    def test_there_is_an_interaction_to_call(self):
        self.assertEqual(len(self.rows), 1)
        self.assertEqual(self.row["relation"], "in_reference")
        self.assertEqual((self.row["start_frame"], self.row["end_frame"]), (5, 24))

    def test_yes_then_fixed_ends_then_taken_back(self):
        r = self.call(self.owner, "accepted").json()
        self.assertEqual(r["call"]["verdict"], "accepted")
        self.assertIsNone(r["call"]["true_start"])
        r = self.call(self.owner, "accepted", true_start_frame=3, true_end_frame=24).json()
        # The detected end again means Right: nothing stored for it.
        self.assertEqual((r["call"]["true_start"], r["call"]["true_end"]), (3, None))
        self.assertEqual(r["counts"]["start_fixed"], 1)
        v = InteractionReview.objects.get()
        self.assertEqual((v.start_frame, v.end_frame, v.fps), (5, 24, 25.0))
        self.assertIsNone(self.call(self.owner, None).json()["call"])
        self.assertFalse(InteractionReview.objects.exists())

    def test_no_takes_a_reason_and_drops_true_ends(self):
        r = self.call(self.owner, "rejected", reason="wrong track", true_start_frame=1).json()
        self.assertEqual((r["call"]["reason"], r["call"]["true_start"]), ("wrong track", None))
        self.assertEqual(self.call(self.owner, "rejected", reason="nope").status_code, 400)

    def test_the_start_must_come_before_the_end(self):
        self.assertEqual(self.call(self.owner, "accepted", true_start_frame=30).status_code, 400)

    def test_the_csv_carries_the_call_and_the_detected_columns_never_change(self):
        before = self.csv_rows()[0]
        self.assertEqual((before["review"], before["true_start_clip_sec"]), ("", ""))
        self.call(self.owner, "accepted", true_start_frame=3)
        row = self.csv_rows()[0]
        self.assertEqual((row["review"], row["reviewed_by"]), ("accepted", "owner"))
        self.assertEqual(float(row["true_start_clip_sec"]), 0.12)
        self.assertEqual(row["true_end_clip_sec"], row["end_clip_sec"])
        for k in ("start_clip_sec", "end_clip_sec", "duration_sec"):
            self.assertEqual(row[k], before[k])
        _f, batch = aggregate.primitive_csv([self.run], "interactions")
        self.assertEqual(batch[0]["review"], "accepted")

    def test_who_may_call(self):
        self.assertEqual(self.call(self.stranger, "accepted").status_code, 404)
        BatchMember.objects.create(batch_id=self.batch, user=self.maria,
                                   role=BatchMember.Role.REVIEWER, created_by=self.owner)
        self.call(self.owner, "accepted")
        # One call per interaction: Maria's replaces the owner's.
        self.assertEqual(self.call(self.maria, "rejected", reason="can't tell").status_code, 200)
        self.assertEqual(list(InteractionReview.objects.values_list("user__username", "verdict")),
                         [("maria", "rejected")])

    def test_the_player_gets_the_key_and_call(self):
        self.call(self.owner, "accepted", true_end_frame=26)
        self.client.force_login(self.owner)
        live = self.client.get(reverse("analysis:track_overlay", args=[self.job.pk]) + "?part=events").json()
        r = live["interactions"][0]
        self.assertEqual(r[6], self.key)
        self.assertEqual((r[7]["verdict"], r[7]["true_end"], r[7]["by"]), ("accepted", 26, "you"))

    def test_the_rendered_video_spec_keeps_six_fields(self):
        """The GPU renderer unpacks six fields per interaction."""
        import gzip
        from unittest import mock

        from apps.analysis.views import render_spec
        with mock.patch("apps.analysis.views.stored_overlay", return_value=gzip.compress(b"{}")):
            rows = render_spec(self.job, {})["interactions"]
        self.assertTrue(rows)
        self.assertTrue(all(len(r) == 6 for r in rows))

    def test_the_rendered_video_spec_keeps_six_fields_per_event(self):
        """Events carry their review beside them for the player; the GPU
        renderer unpacks six, and a longer row failed every render."""
        import gzip
        from unittest import mock

        from apps.analysis.views import render_spec
        row = [10, 3, "exit", "reference_1", None, False, "key", None, 0, 0, None]
        with mock.patch("apps.analysis.views.stored_overlay", return_value=gzip.compress(b"{}")), \
                mock.patch("apps.analysis.views.overlay_live", return_value={"events": [row]}):
            events = render_spec(self.job, {})["events"]
        self.assertEqual(events, [row[:6]])

    def test_a_recount_keeps_the_call(self):
        self.call(self.owner, "accepted", true_start_frame=4)
        recount_run(self.run)
        self.run.refresh_from_db()
        self.assertEqual(interaction_review.current_calls(self.run)[self.key]["true_start"], 4)

    def test_a_call_moves_to_the_overlapping_interaction(self):
        self.call(self.owner, "accepted")
        InteractionReview.objects.update(interaction_key="in_reference|reference_1|9|6|23",
                                         track_id="9", start_frame=6, end_frame=23)
        self.assertEqual(interaction_review.move_votes(self.run), {"moved": 1, "gone": 0})
        self.assertEqual(InteractionReview.objects.get().interaction_key, self.key)

    def test_metrics(self):
        self.call(self.owner, "accepted", true_start_frame=3, true_end_frame=29)
        m = interaction_review.batch_metrics(self.batch)
        a = m["all"]
        self.assertEqual((a["called"], a["precision"], a["start_right"], a["both_right"]),
                         (1, 100.0, 0.0, 0.0))
        self.assertEqual((a["start_median"], a["end_median"], a["duration_median"]), (0.08, 0.2, 0.28))
        self.assertEqual(m["near"]["called"], 0)

    def test_the_review_page_gets_each_clips_interactions(self):
        from datetime import datetime, timezone as tz

        from apps.pipelines import period

        self.call(self.owner, "rejected", reason="wrong track")
        clip = {"run": self.run, "fps": 25.0, "offset": 100.0,
                "start": datetime(2026, 8, 1, 14, 0, tzinfo=tz.utc)}
        [x] = period.clip_interactions(clip, self.maria)
        self.assertEqual((x["key"], x["start"], x["end"], x["t"]), (self.key, 5, 24, 100.2))
        self.assertEqual((x["call"]["verdict"], x["call"]["by"]), ("rejected", "owner"))


class MissedInteractionTests(_Clip):
    """Interactions the system missed, from the Add missed dialog (memory/88)."""

    def add(self, user, **body):
        self.client.force_login(user)
        return self.client.post(reverse("analysis:add_missed_event", args=[self.job.pk]),
                                json.dumps({"kind": "interaction", **body}),
                                content_type="application/json")

    def test_add_list_export_and_remove(self):
        from apps.pipelines.models import AddedEvent, AddedInteraction

        r = self.add(self.owner, start_frame=30, end_frame=35, relation="in_reference",
                     **{"with": "2"}, track_id="3", note="behind the leaf")
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(r.json()["counts"]["added"], 1)
        a = AddedInteraction.objects.get()
        self.assertEqual((a.partner, a.fps), ("reference_2", 25.0))
        # Never an added event: event metrics don't see it.
        self.assertFalse(AddedEvent.objects.exists())

        live = self.client.get(reverse("analysis:track_overlay", args=[self.job.pk]) + "?part=events").json()
        self.assertEqual(live["added_interactions"][0][:5], [30, 35, 3, "reference_2", "in_reference"])

        rows = self.csv_rows()
        added = [x for x in rows if x["review"] == "added"]
        self.assertEqual(len(rows), 2)
        self.assertEqual((added[0]["start_clip_sec"], added[0]["with"], added[0]["review_notes"]),
                         ("1.2", "reference_2", "behind the leaf"))
        _f, batch = aggregate.primitive_csv([self.run], "interactions")
        self.assertEqual([x["review"] for x in batch].count("added"), 1)

        r = self.add(self.maria, remove=a.pk)
        self.assertEqual(r.status_code, 404)  # not a reviewer of this batch
        r = self.add(self.owner, remove=a.pk)
        self.assertTrue(r.json()["removed"])

    def test_overlapping_a_detected_one_asks_first(self):
        r = self.add(self.owner, start_frame=20, end_frame=30, relation="in_reference", **{"with": "1"})
        self.assertEqual((r.status_code, r.json()["near"]["frame"]), (409, 5))
        r = self.add(self.owner, start_frame=20, end_frame=30, relation="in_reference",
                     **{"with": "1"}, force=True)
        self.assertEqual(r.status_code, 200)

    def test_bad_requests(self):
        self.assertEqual(self.add(self.owner, start_frame=30, end_frame=20, relation="in_reference",
                                  **{"with": "2"}).status_code, 400)
        self.assertEqual(self.add(self.owner, start_frame=30, end_frame=32, relation="near",
                                  **{"with": "3"}, track_id="3").status_code, 400)
        self.assertEqual(self.add(self.owner, start_frame=30, end_frame=32,
                                  relation="near").status_code, 400)

    def test_recall_counts_the_added(self):
        self.call(self.owner, "accepted")
        self.add(self.owner, start_frame=30, end_frame=35, relation="near", **{"with": "4"}, track_id="3")
        m = interaction_review.batch_metrics(self.batch)
        self.assertEqual((m["all"]["recall"], m["all"]["added"]), (50.0, 1))
        self.assertEqual((m["in_reference"]["recall"], m["near"]["recall"], m["near"]["added"]),
                         (100.0, 0.0, 1))


class InteractionsOnlyPipelineTests(_Clip):
    """A pipeline with an Interactions step and no Events step (this clip's)
    still gets its interactions reviewed: on the clip page and the review page."""

    def test_the_clip_page_offers_interaction_review(self):
        self.client.force_login(self.owner)
        r = self.client.get(reverse("analysis:results", args=[self.job.pk]))
        self.assertFalse(r.context["can_review"])
        self.assertTrue(r.context["can_review_interactions"])
        html = r.content.decode()
        self.assertIn("data-ireview-url=", html)
        self.assertIn('data-add-kinds="interactions"', html)
        self.assertNotIn("data-review-url=", html)
        self.assertNotIn("<button type=\"button\" data-rv-done", html)

    def test_the_interactions_tile_counts_the_calls(self):
        self.call(self.owner, "rejected", reason="wrong track")
        self.client.force_login(self.owner)
        r = self.client.get(reverse("analysis:results", args=[self.job.pk]))
        tile = next(t for t in r.context["stat_tiles"] if t["label"] == "Interactions")
        self.assertEqual((tile["review"]["reviewed"], tile["review"]["rejected"]), (1, 1))
        self.assertContains(r, "1 reviewed")

    def test_not_for_someone_who_cannot_review(self):
        BatchMember.objects.create(batch_id=self.batch, user=self.maria,
                                   role=BatchMember.Role.VIEWER, created_by=self.owner)
        self.client.force_login(self.maria)
        r = self.client.get(reverse("analysis:results", args=[self.job.pk]))
        if r.status_code == 200:
            self.assertFalse(r.context["can_review_interactions"])
            self.assertNotIn("data-ireview-url=", r.content.decode())

    def test_the_review_page_takes_its_clips(self):
        from apps.pipelines import period

        self.assertIn(self.video.pk, period.batch_runs(self.batch))


class InteractionsAddedLaterTests(_Clip):
    """A batch run with Events only, then Interactions added to its pipeline:
    Update this batch gives the clips the new step, counted from their tracks."""

    def setUp(self):
        super().setUp()
        events = {"id": "e", "block_type": "analyze.events", "config": {},
                  "inputs": {"tracks": "m", "rois": "r"}}
        mot = {"id": "m", "block_type": "track.mot", "config": {"tracker": "bytetrack"},
               "inputs": {"video": "v"}}
        self.run.steps = self.run.steps[:2] + [mot, events]
        self.run.context = {k: v for k, v in self.run.context.items() if k != "a"}
        self.run.save()
        recount_run(self.run)
        self.run.refresh_from_db()
        pipeline = self.run.pipeline
        pipeline.steps = self.run.steps[:3] + [events, {
            "id": "a", "block_type": "analyze.interactions", "config": {},
            "inputs": {"tracks": "m", "rois": "r"}}]
        pipeline.save()

    def test_update_this_batch_adds_the_step(self):
        from apps.pipelines import executors, regroup

        self.assertEqual(executors.measured_kinds(self.job), {"events"})
        self.assertEqual(regroup.apply_pipeline(self.batch, self.owner)["recounted"], 1)
        self.run.refresh_from_db()
        self.assertEqual([s["id"] for s in self.run.steps], ["v", "r", "m", "e", "a"])
        job = Job.objects.get(pk=self.job.pk)
        self.assertEqual(executors.measured_kinds(job), {"events", "interactions"})
        self.assertEqual(len(interaction_review.interaction_rows(self.run)), 1)

    def test_not_when_its_inputs_are_missing(self):
        from apps.pipelines import regroup

        pipeline = self.run.pipeline
        pipeline.steps[-1]["inputs"] = {"tracks": "species", "rois": "r"}
        steps, _grouped = regroup.applied_steps(self.run.steps, pipeline)
        self.assertNotIn("a", [s["id"] for s in steps])
