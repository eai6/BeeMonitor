"""Period review and trip review (memory/62 §4, §4b).

Two clips an hour apart on one unit: a bee leaves tube 1 in the first and
comes back in the second. The period puts both on one axis, suggests the trip
across clips (the same marker first), and reviewers call it.
"""

import csv
import io
import json
import uuid
from datetime import datetime, timedelta, timezone as dt_timezone
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from apps.analysis.models import Job, JobResult
from apps.analysis.test_job_primitives import _csv
from apps.devices.models import Device
from apps.pipelines import period
from apps.pipelines.models import (AddedEvent, BatchMember, ClipReview, EventReview, Pipeline, PipelineRun,
                                   TripReview)
from apps.pipelines.recount import recount_run
from apps.videos.models import Video

User = get_user_model()

# Clip A: track 3 starts in tube 1 (0.1–0.3) and flies off — an exit at frame 0.
EXIT_ROWS = [{"frame": f, "track_id": 3, "cx": 0.2 if f < 10 else 0.8,
              "cy": 0.2 if f < 10 else 0.8, "detected": 1} for f in range(20)]
# Clip B: track 4 comes in and ends in tube 1 (frame 39); track 6 later (frame 79).
ENTER_ROWS = (
    [{"frame": f, "track_id": 4, "cx": 0.8 if f < 30 else 0.2, "cy": 0.8 if f < 30 else 0.2,
      "detected": 1} for f in range(20, 40)]
    + [{"frame": f, "track_id": 6, "cx": 0.8 if f < 70 else 0.2, "cy": 0.8 if f < 70 else 0.2,
        "detected": 1} for f in range(60, 80)])


class PeriodBase(TestCase):
    def setUp(self):
        self.owner = User.objects.create_user("owner", password="x")
        self.maria = User.objects.create_user("maria", password="x")
        self.stranger = User.objects.create_user("stranger", password="x")
        self.device = Device.objects.create(owner=self.owner, name="Hotel", key_hash="hpr",
                                            prefix="bmk_pr",
                                            nest_layout=[{"id": 1, "box": [0.1, 0.1, 0.3, 0.3]}])
        self.pipeline = Pipeline.objects.create(user=self.owner, title="P")
        self.batch = uuid.uuid4()
        t0 = datetime(2024, 5, 8, 10, 0, tzinfo=dt_timezone.utc)
        self.a = self.clip("a", t0, EXIT_ROWS, {"3": {"marker": "red"}})
        self.b = self.clip("b", t0 + timedelta(hours=1), ENTER_ROWS,
                           {"4": {"marker": "blue"}, "6": {"marker": "red"}})

    def call_every_event(self, run, verdict="accepted"):
        """Call the clip's events nobody called: a clip is reviewed only when
        marked with every event called."""
        from apps.pipelines import review

        for key in review._event_keys(run) - set(review.review_votes([run]).get(run.pk, {})):
            EventReview.objects.create(run=run, user=self.maria, event_key=key, verdict=verdict)

    def clip(self, name, when, rows, by_track):
        video = Video.objects.create(
            user=self.owner, device=self.device, title=name, storage_key=f"pr/{name}.mp4",
            file_size_bytes=1, status=Video.Status.READY, recorded_at=when,
            fps=25.0, width=1920, height=1080, duration_seconds=4.0)
        job = Job.objects.create(user=self.owner, video=video, status="completed",
                                 modal_job_id=f"pr-{name}")
        path = _csv(rows, f"{name}.csv")
        JobResult.objects.create(job=job, tracking_csv_path=path, summary_stats={
            "video_fps": 25.0, "identification": {"by_track": by_track}})
        run = PipelineRun.objects.create(
            pipeline=self.pipeline, user=self.owner, status="completed", batch_id=self.batch,
            started_at=job.created_at,
            steps=[{"id": "v", "block_type": "input.video", "config": {"video_id": str(video.pk)}},
                   {"id": "r", "block_type": "reference.layout",
                    "config": {"source": "device_layout"}, "inputs": {"video": "v"}},
                   {"id": "e", "block_type": "analyze.events", "config": {},
                    "inputs": {"tracks": "m", "rois": "r"}}],
            context={"v": {"artifact": "video", "video_id": video.pk},
                     "m": {"artifact": "tracks", "job_id": job.pk,
                           "result": {"tracking_csv_path": path,
                                      "summary_stats": {"video_fps": 25.0}}}})
        recount_run(run)
        run.refresh_from_db()
        return {"video": video, "job": job, "run": run}

    def page(self, user=None, **params):
        self.client.force_login(user or self.owner)
        q = {"device": self.device.pk, "from": "2024-05-08T09:00", "to": "2024-05-08T13:00"}
        q.update(params)
        return self.client.get(reverse("analysis:period_review"), q)

    def payload(self, resp):
        return resp.context["payload"]


class GatherTests(PeriodBase):
    def test_the_period_holds_both_clips_in_order_on_one_axis(self):
        p = self.payload(self.page())
        self.assertEqual([c["title"] for c in p["clips"]], ["a", "b"])
        self.assertEqual([c["offset"] for c in p["clips"]], [3600.0, 7200.0])
        enter = [e for e in p["clips"][1]["events"] if e["action"] == "enter"][0]
        self.assertAlmostEqual(enter["t"], 7200 + 39 / 25, places=2)
        self.assertTrue(enter["clock"].startswith("2024-05-08T11:00:01"))

    def test_clips_it_cannot_place_are_listed_apart(self):
        Video.objects.create(user=self.owner, device=self.device, title="no time",
                             storage_key="pr/n.mp4", file_size_bytes=1,
                             recorded_at=datetime(2024, 5, 8, 10, 30, tzinfo=dt_timezone.utc),
                             metadata={"recorded_at_source": "upload_time"})
        Video.objects.create(user=self.owner, device=self.device, title="not analysed",
                             storage_key="pr/u.mp4", file_size_bytes=1,
                             recorded_at=datetime(2024, 5, 8, 12, 0, tzinfo=dt_timezone.utc))
        skipped = {s["title"]: s["reason"] for s in self.page().context["data"]["skipped"]}
        self.assertEqual(skipped["no time"], "recording time unknown")
        self.assertEqual(skipped["not analysed"], "no finished run with an Events step")

    def test_a_period_is_capped_at_seven_days_and_says_so(self):
        data = self.page(to="2024-05-20T00:00").context["data"]
        self.assertEqual(data["end"] - data["start"], timedelta(days=7))
        self.assertTrue(any("7 days" in n for n in data["notes"]))

    def test_and_at_a_number_of_clips(self):
        with mock.patch.object(period, "MAX_CLIPS", 1):
            data = self.page().context["data"]
        self.assertEqual(len(data["clips"]), 1)
        self.assertTrue(any("at most 1 clips" in n for n in data["notes"]))

    def test_a_batch_fills_in_its_device_and_range(self):
        self.client.force_login(self.owner)
        r = self.client.get(reverse("analysis:period_review"), {"batch": str(self.batch)})
        self.assertEqual([c["title"] for c in r.context["payload"]["clips"]], ["a", "b"])

    def test_a_place_in_a_batch_opens_on_its_own_clips_dates(self):
        # A unit recorded two years after the batch's first clips: its link
        # must not open on the batch's first week, where it has nothing.
        other = Device.objects.create(owner=self.owner, name="Later", key_hash="hpr3",
                                      prefix="bmk_pr3")
        Video.objects.filter(pk=self.b["video"].pk).update(
            device=other, recorded_at=datetime(2026, 7, 15, 11, 0, tzinfo=dt_timezone.utc))
        self.client.force_login(self.owner)
        r = self.client.get(reverse("analysis:period_review"),
                            {"batch": str(self.batch), "device": other.pk})
        self.assertEqual([c["title"] for c in r.context["payload"]["clips"]], ["b"])

    def test_the_batch_and_device_pages_link_to_it(self):
        self.client.force_login(self.owner)
        batch = self.client.get(reverse("pipelines:batch_detail", args=[self.batch]))
        reviews = batch.context["period_reviews"]
        self.assertEqual(len(reviews), 1)
        self.assertIn("?batch=", reviews[0]["url"])

    def test_a_batch_from_two_places_gets_a_review_per_place(self):
        # A clip added from a second unit: a period is one place, so the batch
        # offers one review per place instead of none.
        other = Device.objects.create(owner=self.owner, name="Second", key_hash="hpr2",
                                      prefix="bmk_pr2")
        Video.objects.filter(pk=self.b["video"].pk).update(device=other)
        self.client.force_login(self.owner)
        batch = self.client.get(reverse("pipelines:batch_detail", args=[self.batch]))
        reviews = batch.context["period_reviews"]
        self.assertEqual({r["label"] for r in reviews}, {"Hotel", "Second"})
        self.assertContains(batch, "places; pick one")
        hotel = next(r for r in reviews if r["label"] == "Hotel")
        page = self.client.get(hotel["url"])
        self.assertEqual([c["title"] for c in page.context["payload"]["clips"]], ["a"])

    def test_a_batch_with_no_unit_or_site_still_gets_a_review(self):
        # Clips uploaded with no unit and no site: the review is the batch's own.
        Video.objects.filter(pk__in=[self.a["video"].pk, self.b["video"].pk]).update(
            device=None, site=None)
        self.client.force_login(self.owner)
        batch = self.client.get(reverse("pipelines:batch_detail", args=[self.batch]))
        reviews = batch.context["period_reviews"]
        self.assertEqual(len(reviews), 1)
        page = self.client.get(reviews[0]["url"])
        self.assertEqual(page.status_code, 200)
        self.assertEqual([c["title"] for c in page.context["payload"]["clips"]], ["a", "b"])
        # A bare batch link opens them too.
        page = self.client.get(reverse("analysis:period_review"), {"batch": str(self.batch)})
        self.assertEqual([c["title"] for c in page.context["payload"]["clips"]], ["a", "b"])
        self.client.force_login(self.stranger)
        self.assertEqual(self.client.get(reviews[0]["url"]).status_code, 404)

    def test_a_batchs_unplaced_clips_are_a_place_of_their_own(self):
        Video.objects.filter(pk=self.b["video"].pk).update(device=None, site=None)
        self.client.force_login(self.owner)
        batch = self.client.get(reverse("pipelines:batch_detail", args=[self.batch]))
        reviews = {r["label"]: r for r in batch.context["period_reviews"]}
        self.assertEqual(set(reviews), {"Hotel", "No unit or site"})
        page = self.client.get(reviews["No unit or site"]["url"])
        self.assertEqual([c["title"] for c in page.context["payload"]["clips"]], ["b"])
        page = self.client.get(reviews["Hotel"]["url"])
        self.assertEqual([c["title"] for c in page.context["payload"]["clips"]], ["a"])


class AccessTests(PeriodBase):
    def test_a_stranger_gets_nothing(self):
        self.assertEqual(self.page(self.stranger).status_code, 404)

    def test_an_invited_member_sees_the_batchs_clips(self):
        BatchMember.objects.create(batch_id=self.batch, user=self.maria,
                                   role=BatchMember.Role.VIEWER)
        p = self.payload(self.page(self.maria))
        self.assertEqual([c["title"] for c in p["clips"]], ["a", "b"])
        self.assertFalse(any(c["can_review"] for c in p["clips"]))

    def test_the_stream_admits_members_too(self):
        BatchMember.objects.create(batch_id=self.batch, user=self.maria)
        self.client.force_login(self.maria)
        with mock.patch("apps.videos.views.stream_redirect",
                        return_value=__import__("django.http").http.HttpResponse("ok")):
            r = self.client.get(reverse("analysis:period_stream", args=[self.a["job"].pk]))
        self.assertEqual(r.status_code, 200)
        self.client.force_login(self.stranger)
        self.assertEqual(self.client.get(reverse("analysis:period_stream",
                                                 args=[self.a["job"].pk])).status_code, 404)


class SuggestionTests(PeriodBase):
    def test_the_trip_spans_clips_and_prefers_the_same_marker(self):
        trips = self.payload(self.page())["trips"]
        self.assertEqual(len(trips), 1)
        t = trips[0]
        self.assertEqual((t["exit"]["clip"], t["entry"]["clip"]), (0, 1))
        self.assertTrue(t["entry"]["key"].startswith("enter|reference_1|6|"))
        self.assertTrue(t["same_marker"])

    def test_without_markers_the_next_entry_wins_and_never_an_earlier_one(self):
        ev = lambda a, t, track, marker="": {"action": a, "t": t, "reference": "reference_1",
                                             "key": f"{a}|{track}", "marker": marker}
        trips = period.suggest_trips([(0, ev("enter", 5, 1)), (0, ev("exit", 10, 2)),
                                      (1, ev("enter", 50, 3)), (1, ev("enter", 90, 4))])
        self.assertEqual(len(trips), 1)
        self.assertEqual(trips[0]["entry"][1]["key"], "enter|3")

    def test_events_from_period_review_land_on_their_own_clip(self):
        p = self.payload(self.page())
        self.assertEqual(p["clips"][1]["review_url"],
                         reverse("analysis:event_review", args=[self.b["job"].pk])
                         + f"?run={self.b['run'].pk}")
        key = p["clips"][1]["events"][0]["key"]
        self.client.post(p["clips"][1]["review_url"], json.dumps(
            {"event_key": key, "verdict": "accepted"}), content_type="application/json")
        self.assertEqual(EventReview.objects.get().run, self.b["run"])


class TripVoteTests(PeriodBase):
    def setUp(self):
        super().setUp()
        self.trip = self.payload(self.page())["trips"][0]
        self.clips = self.payload(self.page())["clips"]

    def vote(self, verdict, entry=True, user=None, **extra):
        self.client.force_login(user or self.owner)
        body = {"exit_job": self.clips[0]["job"], "exit_key": self.trip["exit"]["key"],
                "entry_job": self.clips[1]["job"] if entry else None,
                "entry_key": self.trip["entry"]["key"] if entry else "", "verdict": verdict}
        body.update(extra)
        return self.client.post(reverse("analysis:trip_review"), json.dumps(body),
                                content_type="application/json")

    def test_relink_and_didnt_come_back_and_taking_it_back(self):
        other = [e for e in self.clips[1]["events"] if "|4|" in e["key"]][0]
        self.vote("accepted", entry_key=other["key"], relinked=True)
        t = TripReview.objects.get()
        self.assertTrue(t.relinked)
        self.assertEqual((t.entry_track, t.reason), ("4", "relinked"))
        # A call is on a pair: another entry for this exit is another call.
        self.vote("rejected", entry=False, reason="didn't come back")
        self.assertEqual(TripReview.objects.count(), 2)
        t = TripReview.objects.get(entry_key="")
        self.assertEqual((t.verdict, t.reason), ("rejected", "didn't come back"))
        self.vote(None, entry=False)
        self.assertEqual(TripReview.objects.get().entry_key, other["key"])

    def test_a_reviewer_changes_someone_elses_trip_call(self):
        # memory/74: one call per trip; any reviewer may change or take it back.
        BatchMember.objects.create(batch_id=self.batch, user=self.maria)
        self.vote("accepted")
        self.assertEqual(self.vote("rejected", user=self.maria, reason="can't tell").status_code, 200)
        t = TripReview.objects.get()
        self.assertEqual((t.verdict, t.user), ("rejected", self.maria))
        self.vote(None)
        self.assertFalse(TripReview.objects.exists())

    def test_viewers_and_strangers_cannot_vote(self):
        BatchMember.objects.create(batch_id=self.batch, user=self.maria,
                                   role=BatchMember.Role.VIEWER)
        self.assertEqual(self.vote("accepted", user=self.maria).status_code, 404)
        self.assertEqual(self.vote("accepted", user=self.stranger).status_code, 404)
        self.assertEqual(self.vote("maybe").status_code, 400)
        self.assertFalse(TripReview.objects.exists())


class SharedJobTests(PeriodBase):
    """A later batch re-uses the clips' GPU jobs, so each job has two runs. A
    period opened from the first batch shows its runs, and votes made there
    land on them, so the first batch's metrics count them."""

    def setUp(self):
        PeriodBase.setUp(self)
        self.later = uuid.uuid4()
        self.later_runs = []
        for c in (self.a, self.b):
            run = PipelineRun.objects.create(
                pipeline=self.pipeline, user=self.owner, status="completed",
                batch_id=self.later, started_at=c["run"].started_at + timedelta(minutes=5),
                steps=c["run"].steps, context=c["run"].context)
            recount_run(run)
            self.later_runs.append(run)
        BatchMember.objects.create(batch_id=self.batch, user=self.maria)
        payload = self.payload(self.page(batch=str(self.batch)))
        self.trip, self.clips = payload["trips"][0], payload["clips"]

    vote = TripVoteTests.vote

    def test_the_period_shows_the_batchs_runs_and_names_them(self):
        self.assertEqual([c["run"] for c in self.clips], [str(self.a["run"].pk), str(self.b["run"].pk)])
        self.assertTrue(self.clips[0]["review_url"].endswith(f"?run={self.a['run'].pk}"))

    def test_a_trip_vote_lands_on_the_batch_shown_and_counts_there(self):
        resp = self.vote("accepted", user=self.maria, exit_run=self.clips[0]["run"],
                         entry_run=self.clips[1]["run"])
        self.assertEqual(resp.status_code, 200)
        t = TripReview.objects.get()
        self.assertEqual((t.exit_run_id, t.entry_run_id), (self.a["run"].pk, self.b["run"].pk))
        self.client.force_login(self.owner)
        page = self.client.get(reverse("pipelines:batch_detail", args=[self.batch]))
        self.assertEqual(page.context["review_summary"]["trips"]["reviewed"], 1)

    def test_an_event_vote_lands_on_the_batch_shown(self):
        self.client.force_login(self.maria)
        e = self.clips[0]["events"][0]
        resp = self.client.post(self.clips[0]["review_url"], json.dumps(
            {"event_key": e["key"], "verdict": "accepted"}), content_type="application/json")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(EventReview.objects.get().run_id, self.a["run"].pk)

    def test_a_run_of_another_job_is_ignored(self):
        self.vote("accepted", exit_run=str(self.b["run"].pk))
        self.assertEqual(TripReview.objects.get().exit_run_id, self.later_runs[0].pk)

    def test_the_results_page_opened_from_a_batch_votes_on_its_run(self):
        self.client.force_login(self.owner)
        page = self.client.get(reverse("analysis:results", args=[self.a["job"].pk]),
                               {"run": str(self.a["run"].pk)})
        q = f"?run={self.a['run'].pk}"
        self.assertEqual(page.context["run_q"], q)
        self.assertContains(page, reverse("analysis:event_review", args=[self.a["job"].pk]) + q)
        self.client.force_login(self.maria)
        e = self.clips[0]["events"][0]
        resp = self.client.post(reverse("analysis:event_review", args=[self.a["job"].pk]) + q,
                                json.dumps({"event_key": e["key"], "verdict": "accepted"}),
                                content_type="application/json")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(EventReview.objects.get().run_id, self.a["run"].pk)
        events = self.client.get(reverse("analysis:track_overlay", args=[self.a["job"].pk])
                                 + q + "&part=events").json()["events"]
        mine = [x for x in events if x[6] == e["key"]][0]
        self.assertEqual((mine[7], mine[8]), ("accepted", 1))

    def test_the_batch_links_name_its_runs(self):
        self.client.force_login(self.owner)
        page = self.client.get(reverse("pipelines:batch_detail", args=[self.batch]))
        self.assertContains(page, reverse("analysis:results", args=[self.a["job"].pk])
                            + f"?run={self.a['run'].pk}")

    def test_votes_saved_on_another_batchs_run_dont_count_here(self):
        """memory/84: a batch counts its own reviews."""
        # Period opened from the unit (no batch): votes land on the later runs.
        p = self.payload(self.page())
        self.assertEqual(p["clips"][0]["run"], str(self.later_runs[0].pk))
        self.trip, self.clips = p["trips"][0], p["clips"]
        self.vote("accepted", exit_run=self.clips[0]["run"], entry_run=self.clips[1]["run"])
        self.client.force_login(self.owner)
        e = self.clips[0]["events"][0]
        self.client.post(self.clips[0]["review_url"], json.dumps(
            {"event_key": e["key"], "verdict": "accepted"}), content_type="application/json")
        self.assertEqual(TripReview.objects.get().exit_run_id, self.later_runs[0].pk)
        self.pipeline.steps = [{"id": "t", "block_type": "analyze.trips", "config": {}}]
        self.pipeline.save()
        page = self.client.get(reverse("analysis:period_review"), {"batch": str(self.batch)})
        self.assertIsNone(page.context["metrics"]["summary"])

    def test_a_reviewers_latest_call_wins_across_runs(self):
        self.vote("accepted", exit_run=self.clips[0]["run"])
        self.vote("rejected", reason="didn't come back", exit_run=str(self.later_runs[0].pk))
        self.client.force_login(self.owner)
        trips = self.client.get(reverse("pipelines:batch_detail", args=[self.batch])
                                ).context["review_summary"]["trips"]
        self.assertEqual(trips["reviewed"], 1)
        self.assertEqual(TripReview.objects.filter(verdict="rejected").count(), 1)


class ClipNavigationTests(PeriodBase):
    """Previous / next clip on a batch clip's results page."""

    def test_the_results_page_links_the_batchs_neighbouring_clips(self):
        self.client.force_login(self.owner)
        a, b = self.a, self.b
        page = self.client.get(reverse("analysis:results", args=[a["job"].pk]) + f"?run={a['run'].pk}")
        nav = page.context["batch_nav"]
        self.assertEqual((nav["position"], nav["total"]), (1, 2))
        self.assertIsNone(nav["prev"])
        self.assertIn(f"?run={b['run'].pk}", nav["next"]["url"])
        self.assertContains(page, "Next clip →")
        page = self.client.get(nav["next"]["url"])
        self.assertEqual(page.context["batch_nav"]["position"], 2)
        self.assertIsNone(page.context["batch_nav"]["next"])


class TripsOnlyPageTests(PeriodBase):
    """Events are reviewed on each clip's page; this page is for trips."""

    def test_it_offers_events_and_trips_and_a_speed_control(self):
        """memory/84: one review page for both."""
        self.client.force_login(self.owner)
        r = self.client.get(reverse("analysis:period_review"), {"batch": str(self.batch)})
        self.assertContains(r, "data-pr-trip-next")
        self.assertContains(r, "data-pr-event-yes")
        self.assertContains(r, 'data-pr-mode="events"')
        self.assertContains(r, "data-pr-speeds")
        clip = r.context["payload"]["clips"][0]
        self.assertIn(reverse("analysis:clip_reviewed", args=[clip["job"]]), clip["reviewed_url"])
        self.assertFalse(clip["reviewed"])
        self.assertNotContains(r, 'data-pr-list')
        for gone in ("data-pr-review-events", "data-pr-review-trips", "data-am-open", "data-pr-card",
                     "add_missed.js"):
            self.assertNotContains(r, gone)


class TripPairingTests(TestCase):
    def ev(self, action, t, day="2024-05-08", tube="1"):
        return (0, {"action": action, "t": t, "reference": tube, "key": f"{action}{t}",
                    "clock": f"{day}T10:00:00", "marker": ""})

    def keys(self, trips):
        return [(t["exit"][1]["key"], t["entry"][1]["key"]) for t in trips]

    def test_an_entry_ends_one_trip_and_a_second_exit_breaks_the_pair(self):
        trips = period.suggest_trips([self.ev("exit", 1), self.ev("exit", 2), self.ev("enter", 3),
                                      self.ev("enter", 4)])
        self.assertEqual(self.keys(trips), [("exit2", "enter3")])

    def test_a_trip_stays_within_its_day(self):
        self.assertEqual(period.suggest_trips([self.ev("exit", 1, "2024-05-08"),
                                               self.ev("enter", 2, "2024-05-09")]), [])

    def test_the_trips_node_sets_the_shortest_and_longest(self):
        events = [self.ev("exit", 0), self.ev("enter", 5), self.ev("exit", 10), self.ev("enter", 100),
                  self.ev("exit", 200), self.ev("enter", 1000)]
        pipeline = Pipeline(steps=[{"block_type": "analyze.trips", "config": {
            "min_trip_seconds": 10, "max_trip_minutes": 2}}])
        rules = period.trip_rules(pipeline)
        self.assertEqual(rules, {"min_seconds": 10.0, "max_seconds": 120.0})
        self.assertEqual(self.keys(period.suggest_trips(events, rules)), [("exit10", "enter100")])
        self.assertEqual(period.trip_rules(Pipeline(steps=[])), {"min_seconds": None, "max_seconds": None})


class TripNoteTests(PeriodBase):
    def test_not_this_pair_keeps_the_reviewers_own_words(self):
        trip_review = period.set_trip_vote(self.owner, self.a["run"], "exit|reference_1|1|10",
                                           self.a["run"], "enter|reference_1|2|20", "rejected",
                                           "  Different bee, it had pollen  ")
        self.assertEqual(trip_review, "rejected")
        self.assertEqual(TripReview.objects.get().reason, "Different bee, it had pollen")

    def test_the_note_comes_back_to_the_page(self):
        from apps.analysis.period_views import _trip_votes

        period.set_trip_vote(self.owner, self.a["run"], "exit|reference_1|1|10", self.a["run"],
                             "enter|reference_1|2|20", "rejected", "Different bee")
        votes = _trip_votes([self.a["run"]], self.owner)
        mine = votes[(self.a["run"].pk, "exit|reference_1|1|10", "enter|reference_1|2|20")]["mine"]
        self.assertEqual(mine["reason"], "Different bee")


class TripTypeTests(PeriodBase):
    def run_with(self, rows):
        run = self.a["run"]
        run.context = {"e": {"table_kind": "events", "rows": rows}}
        return run

    def ev(self, action, frame, tube="reference_1", track=7):
        return {"action": action, "frame": frame, "reference": tube, "track_id": track}

    def test_a_hop_is_an_exit_and_entry_on_one_track(self):
        hops = period.hops_of(self.run_with([self.ev("enter", 90, "reference_2"), self.ev("exit", 10)]))
        self.assertEqual(sorted(hops), ["enter|reference_2|7|90", "exit|reference_1|7|10"])
        self.assertEqual(hops["exit|reference_1|7|10"],
                         {"track": "7", "from": "reference_1", "to": "reference_2"})

    def test_returning_to_the_same_tube_on_one_track_is_a_hop(self):
        self.assertEqual(len(period.hops_of(self.run_with([self.ev("exit", 10), self.ev("enter", 90)]))), 2)

    def test_two_tracks_blank_tracks_and_lone_ends_are_not(self):
        self.assertEqual(period.hops_of(self.run_with([
            self.ev("exit", 10, track=1), self.ev("enter", 20, track=2),
            self.ev("exit", 30, track=""), self.ev("enter", 40, track=""),
            self.ev("enter", 50, track=3), self.ev("exit", 60, track=3)])), {})

    def test_either_end_makes_a_trip_a_tube_hop(self):
        hop = {"track": "7", "from": "reference_1", "to": "reference_2"}
        self.assertEqual(period.auto_trip_type("a", "b", {"a": hop}, {}), "tube_hop")
        self.assertEqual(period.auto_trip_type("a", "b", {}, {"b": hop}), "tube_hop")
        self.assertEqual(period.auto_trip_type("a", "b", {}, {}), "direct")
        self.assertEqual(period.hop_text("a", "b", {"a": hop}, {}),
                         "Track 7 left tube 1 and went into tube 2.")

    def test_a_reviewers_type_is_kept_and_wins_everywhere(self):
        from apps.pipelines import review

        trip = self.payload(self.page())["trips"][0]
        self.assertEqual((trip["auto_type"], trip["type_set"]), ("direct", ""))
        keys = (trip["exit"]["key"], trip["entry"]["key"])
        run_a, run_b = self.a["run"], self.b["run"]
        period.set_trip_vote(self.owner, run_a, keys[0], run_b, keys[1], "accepted", trip_type="tube_hop")
        # Voting again without a type keeps it.
        period.set_trip_vote(self.owner, run_a, keys[0], run_b, keys[1], "accepted")
        self.assertEqual(self.payload(self.page())["trips"][0]["type_set"], "tube_hop")
        period.set_trip_type(run_a, keys[0], keys[1], "")

    def test_an_unknown_type_is_refused(self):
        with self.assertRaises(ValueError):
            period.set_trip_type(self.a["run"], "x", "y", "bad")


class TripScoreTests(PeriodBase):
    """The pipeline's trips against the Yes answers (memory/79). Scoring has no
    markers, so the pipeline's trip here is the exit and the next entry."""

    def setUp(self):
        super().setUp()
        self.exit = "exit|reference_1|3|0"
        self.first, self.second = "enter|reference_1|4|39", "enter|reference_1|6|79"
        for clip in (self.a, self.b):
            self.call_every_event(clip["run"])
            ClipReview.objects.create(run=clip["run"], user=self.owner)

    def answer(self, entry, verdict, **extra):
        period.set_trip_vote(self.owner, self.a["run"], self.exit, self.b["run"], entry, verdict, **extra)

    def scores(self):
        from apps.pipelines import review

        return review.batch_review_summary([self.a["run"], self.b["run"]])["trips"]

    def test_a_trip_with_no_answer_waits(self):
        t = self.scores()
        self.assertEqual((t["right"], t["wrong"], t["missed"], t["waiting"], t["clips"]), (0, 0, 0, 1, 2))
        self.assertIsNone(t["precision"])

    def test_yes_is_right_and_no_is_wrong(self):
        self.answer(self.first, "accepted")
        t = self.scores()
        self.assertEqual((t["right"], t["wrong"], t["precision"], t["recall"]), (1, 0, 100, 100))
        self.answer(self.first, "rejected")
        t = self.scores()
        self.assertEqual((t["right"], t["wrong"], t["precision"]), (0, 1, 0))

    def test_a_trip_on_a_rejected_event_is_wrong_with_no_vote_and_the_real_one_missed(self):
        EventReview.objects.create(run=self.b["run"], user=self.owner, verdict="rejected",
                                   event_key=self.first)
        t = self.scores()
        self.assertEqual((t["wrong"], t["waiting"]), (1, 1))
        self.answer(self.second, "accepted")
        t = self.scores()
        self.assertEqual((t["right"], t["wrong"], t["missed"], t["precision"], t["recall"]),
                         (0, 1, 1, 0, 0))

    def test_a_yes_on_a_rejected_event_is_not_a_true_trip(self):
        EventReview.objects.create(run=self.b["run"], user=self.owner, verdict="rejected",
                                   event_key=self.first)
        self.answer(self.first, "accepted")
        self.assertEqual((self.scores()["right"], self.scores()["wrong"]), (0, 1))

    def test_a_trip_counts_only_with_both_clips_marked_reviewed(self):
        self.answer(self.first, "accepted")
        ClipReview.objects.filter(run=self.b["run"]).delete()
        t = self.scores()
        self.assertEqual((t["right"], t["wrong"], t["missed"], t["clips"]), (0, 0, 0, 1))

    def test_cant_tell_counts_for_nothing(self):
        self.answer(self.first, "rejected", reason="can't tell")
        t = self.scores()
        self.assertEqual((t["wrong"], t["waiting"]), (0, 1))

    def test_the_types_add_up_to_all_trips_and_a_reviewers_type_counts(self):
        self.answer(self.first, "accepted", trip_type="tube_hop")
        t = self.scores()
        by_type = {x["label"]: x for x in t["by_type"]}
        self.assertEqual((by_type["Tube hop"]["right"], by_type["Direct"]["right"]), (1, 0))
        for field in ("right", "wrong", "missed", "waiting"):
            self.assertEqual(sum(x[field] for x in t["by_type"]), t[field])


class TripCommentTests(PeriodBase):
    def setUp(self):
        super().setUp()
        p = self.payload(self.page())
        self.trip, self.clips = p["trips"][0], p["clips"]

    def post(self, **body):
        self.client.force_login(self.owner)
        body = {"exit_job": self.clips[0]["job"], "exit_key": self.trip["exit"]["key"],
                "entry_key": self.trip["entry"]["key"], **body}
        return self.client.post(reverse("analysis:trip_review"), json.dumps(body),
                                content_type="application/json")

    def vote(self, verdict, user=None, **extra):
        period.set_trip_vote(user or self.owner, self.a["run"], self.trip["exit"]["key"], self.b["run"],
                             self.trip["entry"]["key"], verdict, **extra)

    def test_a_yes_can_carry_a_note(self):
        self.vote("accepted", reason="big bee")
        self.assertEqual(self.payload(self.page())["trips"][0]["mine"]["reason"], "big bee")

    def test_a_note_on_a_called_trip_keeps_who_called_it(self):
        self.vote("accepted", user=self.maria)
        self.assertEqual(self.post(note=" same wing tear ").status_code, 200)
        t = TripReview.objects.get()
        self.assertEqual((t.reason, t.user, t.verdict), ("same wing tear", self.maria, "accepted"))

    def test_a_type_change_saves_its_note(self):
        self.vote("accepted")
        self.assertEqual(self.post(set_type=True, trip_type="tube_hop", note="went into tube 9").status_code, 200)
        t = TripReview.objects.get()
        self.assertEqual((t.trip_type, t.reason), ("tube_hop", "went into tube 9"))


class SameTrackTests(TestCase):
    def event(self, action, t, track, tube="reference_1"):
        return {"action": action, "reference": tube, "t": t, "clock": "2024-05-08T10:00:00",
                "key": f"{action}|{tube}|{track}|{t}"}

    def trips(self, *events):
        return [(t["exit"][1]["key"], t["entry"][1]["key"]) for t in period.suggest_trips(list(events))]

    def test_one_track_out_of_a_tube_and_back_in_is_no_trip(self):
        self.assertEqual(self.trips((0, self.event("exit", 1, 7)), (0, self.event("enter", 9, 7))), [])

    def test_the_same_number_in_another_clip_is_another_track(self):
        self.assertEqual(len(self.trips((0, self.event("exit", 1, 7)), (1, self.event("enter", 9, 7)))), 1)

    def test_two_tracks_are_a_trip_and_an_added_event_has_no_track(self):
        self.assertEqual(len(self.trips((0, self.event("exit", 1, 7)), (0, self.event("enter", 9, 8)))), 1)
        self.assertEqual(len(self.trips((0, self.event("exit", 1, "")), (0, self.event("enter", 9, "")))), 1)

    def test_the_next_exit_still_pairs(self):
        self.assertEqual(self.trips((0, self.event("exit", 1, 7)), (0, self.event("enter", 2, 7)),
                                    (0, self.event("exit", 3, 8)), (0, self.event("enter", 9, 9))),
                         [("exit|reference_1|8|3", "enter|reference_1|9|9")])


class TripCsvTests(PeriodBase):
    """The Trips CSV: every trip with its review, as the events CSV. Like the
    scores it has no markers, so the trip here is the exit and the next entry."""

    def setUp(self):
        super().setUp()
        self.pipeline.steps = [{"id": "t", "block_type": "analyze.trips", "config": {}}]
        self.pipeline.save()
        self.runs = [self.a["run"], self.b["run"]]
        self.exit = "exit|reference_1|3|0"
        self.first, self.second = "enter|reference_1|4|39", "enter|reference_1|6|79"
        for clip in (self.a, self.b):
            self.call_every_event(clip["run"])
            ClipReview.objects.create(run=clip["run"], user=self.owner)

    def rows(self):
        from apps.pipelines import review

        return period.trip_rows(self.runs, review.reviewed_runs(self.runs), review.trip_calls(self.runs))

    def answer(self, entry, verdict, **extra):
        period.set_trip_vote(self.owner, self.a["run"], self.exit, self.b["run"], entry, verdict, **extra)

    def reject(self, key):
        EventReview.objects.create(run=self.b["run"], user=self.owner, verdict="rejected", event_key=key)

    def download(self, kind):
        self.client.force_login(self.owner)
        body = self.client.get(reverse("pipelines:batch_combined_csv",
                                       kwargs={"batch_id": self.batch, "kind": kind})).getvalue().decode()
        return list(csv.DictReader(io.StringIO(body)))

    def test_a_trip_nobody_answered_is_a_row_with_a_blank_review(self):
        row = self.rows()[0]
        self.assertEqual((row["source"], row["review"], row["reviewed_by"], row["clip_reviewed"]),
                         ("pipeline", "", "", "true"))
        self.assertEqual((row["reference"], row["exit_track"], row["entry_track"]), ("reference_1", "3", "4"))
        self.assertEqual((row["exit_clip"], row["entry_clip"], row["marker_id"]), ("a", "b", "red"))
        self.assertTrue(row["exit_time"].startswith("2024-05-08T10:00:00"))
        self.assertAlmostEqual(row["duration_sec"], 3600 + 39 / 25, places=1)

    def test_a_call_shows_with_who_made_it_and_the_note(self):
        self.answer(self.first, "rejected", reason="not a bee")
        row = self.rows()[0]
        self.assertEqual((row["review"], row["reviewed_by"], row["review_notes"]),
                         ("rejected", "owner", "not a bee"))

    def test_cant_tell_is_a_blank_review_with_the_words_kept(self):
        self.answer(self.first, "rejected", reason="can't tell")
        row = self.rows()[0]
        self.assertEqual((row["review"], row["review_notes"]), ("", "can't tell"))

    def test_a_reviewers_type_wins(self):
        self.answer(self.first, "accepted", trip_type="tube_hop")
        row = self.rows()[0]
        self.assertEqual((row["trip_type"], row["trip_type_set_by"]), ("tube_hop", "reviewer"))

    def test_a_trip_on_a_rejected_event_and_the_one_review_makes(self):
        self.reject(self.first)
        rows = {r["entry_track"]: r for r in self.rows()}
        self.assertEqual((rows["4"]["source"], rows["4"]["review"]), ("pipeline", "event_rejected"))
        self.assertEqual((rows["6"]["source"], rows["6"]["review"]), ("review", ""))

    def test_an_added_event_changes_the_pairing(self):
        AddedEvent.objects.create(run=self.a["run"], user=self.owner, frame=10, action="enter",
                                  reference="reference_1", track_id="")
        rows = {r["entry_track"]: r for r in self.rows()}
        self.assertEqual((rows["4"]["source"], rows["4"]["review"]), ("pipeline", "pairing_changed"))
        self.assertEqual((rows[""]["source"], rows[""]["entry_clip"]), ("review", "a"))

    def test_a_clip_not_marked_reviewed_says_so(self):
        ClipReview.objects.filter(run=self.b["run"]).delete()
        self.assertEqual(self.rows()[0]["clip_reviewed"], "false")

    def test_the_file_gives_the_metrics(self):
        from apps.pipelines import review

        self.reject(self.first)
        self.answer(self.second, "accepted")
        kept = [r for r in self.rows() if r["clip_reviewed"] == "true"]

        def count(source, *calls):
            return sum(r["source"] == source and r["review"] in calls for r in kept)

        t = review.batch_review_summary(self.runs)["trips"]
        self.assertEqual((count("pipeline", "accepted"),
                          count("pipeline", "rejected", "event_rejected", "pairing_changed"),
                          count("review", "accepted")),
                         (t["right"], t["wrong"], t["missed"]))
        self.assertEqual((t["wrong"], t["missed"]), (1, 1))

    def test_the_batch_offers_trips_only_with_a_trips_node(self):
        self.client.force_login(self.owner)
        url = reverse("pipelines:batch_detail", args=[self.batch])
        offered = {d["kind"]: d["label"] for d in self.client.get(url).context["downloads"]}
        self.assertEqual(offered["trips"], "Trips")
        self.assertEqual(self.download("trips")[0]["device_name"], "Hotel")
        self.pipeline.steps = []
        self.pipeline.save()
        self.assertNotIn("trips", [d["kind"] for d in self.client.get(url).context["downloads"]])

    def test_a_clips_file_has_only_trips_inside_it(self):
        from apps.pipelines import review

        run = self.a["run"]
        self.assertEqual(period.trip_rows([run], review.reviewed_runs([run]), review.trip_calls([run])), [])
        self.client.force_login(self.owner)
        url = reverse("analysis:results_csv", args=[self.a["job"].pk, "trips"])
        self.assertEqual(self.client.get(url).status_code, 200)
        self.pipeline.steps = []
        self.pipeline.save()
        self.assertEqual(self.client.get(url).status_code, 404)

    def test_the_events_files_say_whether_the_clip_is_reviewed(self):
        ClipReview.objects.filter(run=self.b["run"]).delete()
        by_clip = {r["video_title"]: r["clip_reviewed"] for r in self.download("events")}
        self.assertEqual(by_clip, {"a": "true", "b": "false"})
        self.client.force_login(self.owner)
        body = self.client.get(reverse("analysis:results_csv", args=[self.a["job"].pk, "events"])).content.decode()
        self.assertEqual(next(csv.DictReader(io.StringIO(body)))["clip_reviewed"], "true")

    def test_the_review_page_has_no_csv(self):
        self.assertNotContains(self.page(), "Reviewed trips CSV")


class TripsOverReviewedEventsTests(PeriodBase):
    def test_a_trip_ends_on_an_added_entry_and_not_on_a_rejected_one(self):
        from apps.pipelines import review
        from apps.pipelines.models import AddedEvent

        p = self.payload(self.page())
        trip = p["trips"][0]
        reference = trip["reference"]
        for e in p["clips"][1]["events"]:
            if e["action"] == "enter":
                EventReview.objects.create(run=self.b["run"], user=self.owner, verdict="rejected",
                                           event_key=e["key"])
        added = AddedEvent.objects.create(run=self.b["run"], user=self.owner, frame=500,
                                          action="enter", reference=reference)
        p = self.payload(self.page())
        ended = [t for t in p["trips"] if t["exit"]["key"] == trip["exit"]["key"]]
        self.assertEqual(len(ended), 1)
        key = review.event_key({"action": "enter", "reference": reference, "track_id": "",
                                "frame": 500})
        self.assertEqual(ended[0]["entry"]["key"], key)
        self.assertEqual(p["clips"][1]["added"][0]["id"], added.pk)
        self.assertEqual(p["clips"][1]["added"][0]["key"], key)


class WholePlaceTests(PeriodBase):
    """Opened from a batch: every trip of a unit or site, whatever the dates."""

    def open(self, **params):
        self.client.force_login(self.owner)
        return self.client.get(reverse("analysis:period_review"),
                               {"batch": str(self.batch), **params})

    def test_one_day_at_a_time(self):
        """memory/84: a whole place at once ran the web out of memory."""
        Video.objects.filter(pk=self.b["video"].pk).update(
            recorded_at=datetime(2026, 7, 15, 11, 0, tzinfo=dt_timezone.utc))
        with mock.patch("apps.pipelines.period.MAX_CLIPS", 1):
            r = self.open()
        p = r.context["payload"]
        self.assertEqual([c["title"] for c in p["clips"]], ["a"])
        self.assertEqual([d["clips"] for d in r.context["days"]], [1, 1])
        self.assertFalse(r.context["data"]["notes"])
        self.assertEqual(p["clips"][0]["fps"], self.payload(self.page())["clips"][0]["fps"])
        self.assertIsNone(r.context["previous_day"])
        later = self.client.get(r.context["next_day"]["url"].replace("?", reverse("analysis:period_review") + "?"))
        self.assertEqual([c["title"] for c in later.context["payload"]["clips"]], ["b"])
        self.assertContains(later, "data-pr-day")

    def test_it_opens_on_the_first_day_with_a_clip_to_review(self):
        from apps.pipelines.models import ClipReview
        Video.objects.filter(pk=self.b["video"].pk).update(
            recorded_at=datetime(2026, 7, 15, 11, 0, tzinfo=dt_timezone.utc))
        self.call_every_event(self.a["run"])
        ClipReview.objects.create(run=self.a["run"], user=self.owner)
        r = self.open()
        self.assertEqual([c["title"] for c in r.context["payload"]["clips"]], ["b"])
        self.assertEqual([d["reviewed"] for d in r.context["days"]], [1, 0])

    def test_clips_of_other_places_are_left_out_and_offered(self):
        other = Device.objects.create(owner=self.owner, name="Second", key_hash="hpr4",
                                      prefix="bmk_pr4")
        Video.objects.filter(pk=self.b["video"].pk).update(device=other)
        r = self.open(device=other.pk)
        self.assertEqual([c["title"] for c in r.context["payload"]["clips"]], ["b"])
        self.assertContains(r, "data-pr-place")
        self.assertEqual({(p["label"], p["on"]) for p in r.context["places"]},
                         {("Hotel", False), ("Second", True)})

    def test_it_has_the_clip_pages_layers_and_no_timeline_or_dates(self):
        r = self.open()
        for opt in ("boxes", "species", "trails", "lost", "regions", "events", "interactions"):
            self.assertContains(r, f'data-pr-opt="{opt}"')
        for gone in ("data-pr-lanes", "data-pr-strip", 'name="from"', "data-pr-side-title"):
            self.assertNotContains(r, gone)


class TubeSeasonTests(PeriodBase):
    """memory/91: one nest tube over the season, day by day."""

    def setUp(self):
        super().setUp()
        Device.objects.filter(pk=self.device.pk).update(nest_layout=[
            {"id": 1, "box": [0.1, 0.1, 0.3, 0.3]}, {"id": 2, "box": [0.0, 0.6, 0.1, 0.7]}])
        # Clip C, two days later: track 7 leaves tube 2.
        rows = [{"frame": f, "track_id": 7, "cx": 0.05 if f < 10 else 0.5,
                 "cy": 0.65 if f < 10 else 0.5, "detected": 1} for f in range(20)]
        self.c = self.clip("c", datetime(2024, 5, 10, 10, 0, tzinfo=dt_timezone.utc), rows,
                           {"7": {"marker": ""}})

    def open(self, **params):
        self.client.force_login(self.owner)
        return self.client.get(reverse("analysis:period_review"),
                               {"batch": str(self.batch), **params})

    def tubes(self):
        return {t["label"]: t for t in self.open().context["tubes"]}

    def test_the_place_offers_its_tubes(self):
        tubes = self.tubes()
        self.assertEqual(list(tubes), ["Tube 1", "Tube 2"])
        self.assertEqual(tubes["Tube 2"]["events"], 1)
        self.assertGreater(tubes["Tube 1"]["events"], 1)

    def test_a_tube_shows_only_its_days_clips_and_events(self):
        ref = self.tubes()["Tube 2"]["reference"]
        r = self.open(tube=ref)
        p = r.context["payload"]
        self.assertEqual([c["title"] for c in p["clips"]], ["c"])
        self.assertEqual({e["reference"] for c in p["clips"] for e in c["events"]}, {ref})
        self.assertEqual([c["interactions"] for c in p["clips"]], [[]])
        self.assertEqual(p["tube_label"], "Tube 2")
        self.assertEqual([str(d["date"]) for d in r.context["days"]], ["2024-05-10"])
        self.assertIn(f"tube={ref}", r.context["days"][0]["url"])
        # The season: every recorded day, the tube's events on each.
        bars = r.context["season"]["bars"]
        self.assertEqual([(str(b["date"]), b["events"]) for b in bars],
                         [("2024-05-08", 0), ("2024-05-10", 1)])
        self.assertEqual(bars[0]["url"], "")
        self.assertContains(r, "Tube 2 over the season")

    def test_a_tubes_trips_are_its_own(self):
        ref = self.tubes()["Tube 1"]["reference"]
        p = self.open(tube=ref).context["payload"]
        self.assertEqual([c["title"] for c in p["clips"]], ["a", "b"])
        self.assertEqual(len(p["trips"]), 1)
        self.assertEqual(p["trips"][0]["reference"], ref)

    def test_next_unreviewed_goes_on_to_the_next_day_with_one_open(self):
        Video.objects.filter(pk=self.b["video"].pk).update(
            recorded_at=datetime(2024, 5, 9, 11, 0, tzinfo=dt_timezone.utc))
        ref = self.tubes()["Tube 1"]["reference"]
        r = self.open(tube=ref, day="2024-05-08")
        self.assertEqual([str(d["date"]) for d in r.context["days"]], ["2024-05-08", "2024-05-09"])
        self.assertIn("day=2024-05-09", r.context["payload"]["next_open_url"])
        # Every event of the first day called: it opens on the second.
        self.call_every_event(self.a["run"])
        r = self.open(tube=ref)
        self.assertEqual([c["title"] for c in r.context["payload"]["clips"]], ["b"])
        self.assertEqual(r.context["season"]["bars"][0]["called_pct"], 100)
        self.assertEqual(r.context["payload"]["next_open_url"], "")

    def test_an_unknown_tube_is_every_tube(self):
        r = self.open(tube="99")
        self.assertIsNone(r.context["tube"])
        self.assertIsNone(r.context["season"])
        self.assertEqual([c["title"] for c in r.context["payload"]["clips"]], ["a", "b"])
