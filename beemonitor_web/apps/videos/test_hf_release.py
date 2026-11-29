"""The 2024 archive: what goes in, and that no name gets out (memory/85)."""

import tempfile
from pathlib import Path

from django.test import SimpleTestCase, TestCase

from apps.videos import hf_release as rel

FIELDS = ["video_title", "site_name", "device_name", "date", "reviewed_by", "run_id", "video_id"]


def _clip(title, site, vid, reviewed_by=""):
    return {"video_title": title, "site_name": site, "device_name": "pi-7", "date": title[-19:-9],
            "reviewed_by": reviewed_by, "run_id": "9", "video_id": str(vid)}


class AnonymiseTests(SimpleTestCase):
    def test_sites_titles_and_reviewers_are_renamed_and_ids_dropped(self):
        anon = rel.Anonymiser()
        row = anon.row(_clip("mendels_2024-05-08_15_57_03", "mendels", 4, "eai6;pdl.dev"))
        self.assertEqual(row["site_name"], "Site 1")
        self.assertEqual(row["video_title"], "site_1_2024-05-08_15_57_03")
        self.assertEqual(row["reviewed_by"], "reviewer_1;reviewer_2")
        for col in ("device_name", "run_id", "video_id"):
            self.assertNotIn(col, row)

    def test_nesting_spells_the_sites_as_names(self):
        anon = rel.Anonymiser()
        self.assertEqual(anon.row({"site": "Natalie"})["site"], "Site 2")
        self.assertEqual(anon.row({"site": "Mendels"})["site"], "Site 1")

    def test_a_reviewer_keeps_one_number(self):
        anon = rel.Anonymiser()
        anon.reviewer("a")
        anon.reviewer("b")
        self.assertEqual(anon.reviewer("a"), "reviewer_1")


    def test_a_jobs_record_is_renamed_keys_and_all(self):
        record = {"left_out_days": {"mendels": ["2024-05-08"], "natalies": []},
                  "training_clips": ["natalies_2024-05-09_10_00_00"], "frames": 3}
        self.assertEqual(rel.rename_sites(record),
                         {"left_out_days": {"Site 1": ["2024-05-08"], "Site 2": []},
                          "training_clips": ["site_2_2024-05-09_10_00_00"], "frames": 3})


class MetadataTests(SimpleTestCase):
    def test_only_the_two_sites_and_the_cv_flag(self):
        files = [_clip("mendels_2024-05-08_15_57_03", "mendels", 1),
                 _clip("natalies_2024-05-09_10_00_00", "natalies", 2),
                 _clip("Location1_2026-07-15_05_58_58", "Location1", 3)]
        videos = {str(i): {"storage_key": f"users/1/{i}.mp4", "file_size_bytes": 10 * i}
                  for i in (1, 2, 3)}
        rows, plan, skipped = rel.build_metadata(
            files, {"natalies_2024-05-09_10_00_00"}, videos, rel.Anonymiser())
        self.assertEqual([r["file_name"] for r in rows],
                         ["videos/site_1/2024-05-08/site_1_2024-05-08_15_57_03.mp4",
                          "videos/site_2/2024-05-09/site_2_2024-05-09_10_00_00.mp4"])
        self.assertEqual([r["in_cv_evaluation"] for r in rows], ["false", "true"])
        self.assertEqual(plan[1], {"path": rows[1]["file_name"], "key": "users/1/2.mp4", "size": 20})
        self.assertEqual(skipped, {})

    def test_a_clip_with_no_file_or_in_someone_elses_bucket_is_left_out(self):
        files = [_clip("mendels_2024-05-08_15_57_03", "mendels", 1),
                 _clip("mendels_2024-05-08_16_07_03", "mendels", 2)]
        files.append(_clip("mendels_2024-05-08_16_17_03", "mendels", 3))
        videos = {"2": {"storage_key": "s3://their-bucket/k.mp4", "source_id": 5},
                  # copied in from a connected source: in our bucket, so it goes in
                  "3": {"storage_key": "users/1/k.mp4", "source_id": 5}}
        rows, _, skipped = rel.build_metadata(files, set(), videos, rel.Anonymiser())
        self.assertEqual([r["video_title"] for r in rows], ["site_1_2024-05-08_16_17_03"])
        self.assertEqual(sum(skipped.values()), 2)

    def test_clips_are_grouped_by_site_day(self):
        plan = [{"path": "videos/site_1/2024-05-08/a.mp4"}, {"path": "videos/site_2/2024-05-08/b.mp4"},
                {"path": "videos/site_1/2024-05-08/c.mp4"}]
        groups = rel.site_day_groups(plan)
        self.assertEqual(list(groups), ["videos/site_1/2024-05-08", "videos/site_2/2024-05-08"])
        self.assertEqual(len(groups["videos/site_1/2024-05-08"]), 2)


class ScanTests(SimpleTestCase):
    def test_a_name_left_in_a_table_or_a_path_is_found(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "tables").mkdir()
            (root / "tables" / "ok.csv").write_text("site_name\nSite 1\n")
            (root / "tables" / "bad.csv").write_text("note\nask maria@example.org at Mendels\n")
            (root / "natalies_x.jpg").write_bytes(b"")
            (root / "README.md").write_text("github.com/eai6/BeeMonitor")    # our own text
            found = rel.scan_folder(root, rel.forbidden_terms(["eai6"]))
        self.assertEqual(set(found), {"tables/bad.csv", "natalies_x.jpg"})
        self.assertIn("maria@example.org", found["tables/bad.csv"])

    def test_a_notebook_is_scanned_without_its_images(self):
        import json

        nb = {"cells": [
            {"cell_type": "code", "source": ["x = 1\n"], "outputs": [
                {"output_type": "display_data", "data": {"image/png": "QmariaQ", "text/plain": ["<Figure>"]}}]},
            {"cell_type": "markdown", "source": ["Site 1 and Site 2"]}]}
        terms = rel.forbidden_terms(["maria"])
        self.assertEqual(rel.scan_text(rel.notebook_text(json.dumps(nb)), terms), [])
        nb["cells"][1]["source"] = ["Site 1 (mendels)"]
        nb["cells"][0]["outputs"].append({"output_type": "stream", "text": ["reviewed by maria\n"]})
        self.assertEqual(sorted(rel.scan_text(rel.notebook_text(json.dumps(nb)), terms)), ["maria", "mendel"])

    def test_the_split_is_the_trainers(self):
        names = [f"c_f{i:06d}.jpg" for i in range(10)]
        self.assertEqual(rel.yolo_split(names, 20), {"c_f000008.jpg", "c_f000009.jpg"})


class TablesStepTests(TestCase):
    """The ``tables`` step on a small copy of the paper's CSVs, Hub stubbed."""

    def test_it_uploads_anonymised_tables_and_keeps_the_key_private(self):
        import csv as _csv
        from unittest import mock

        from django.contrib.auth import get_user_model
        from django.core.management import call_command

        from apps.videos.models import Video

        user = get_user_model().objects.create_user("u", email="u@x.org")
        v = Video.objects.create(user=user, title="mendels_2024-05-08_15_57_03",
                                 storage_key="users/1/abc.mp4", file_size_bytes=123)
        with tempfile.TemporaryDirectory() as d:
            data, work = Path(d) / "data", Path(d) / "work"
            data.mkdir()

            def write(name, rows):
                with open(data / name, "w", newline="") as f:
                    w = _csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)

            clip = _clip("mendels_2024-05-08_15_57_03", "mendels", v.pk, "maria")
            write("files.csv", [clip])
            write("review_clips.csv", [clip, _clip("Location1_2026-07-15_05_58_58", "Location1", 99, "joe")])
            write("nesting.csv", [{"site": "Natalie", "Remarks": ""}])
            uploaded = {}

            def upload_folder(folder_path, **kw):
                root = Path(folder_path)
                uploaded.update({str(p.relative_to(root)): p.read_text()
                                 for p in root.rglob("*") if p.is_file()})

            api = mock.MagicMock()
            api.upload_folder.side_effect = upload_folder
            with mock.patch("huggingface_hub.HfApi", return_value=api), \
                    self.settings(AWS_S3_BUCKET_MODELS=""):
                call_command("export_hf_release", "tables", "--repo", "me/test",
                             "--data", str(data), "--work", str(work), stdout=mock.MagicMock())
            key = (work / "private" / "reviewer_key.csv").read_text()

        self.assertEqual(set(uploaded), {"metadata.csv", "README.md", "REPRODUCE.md",
                                         "tables/review_clips.csv", "tables/nesting.csv"})
        self.assertIn("videos/site_1/2024-05-08/site_1_2024-05-08_15_57_03.mp4", uploaded["metadata.csv"])
        self.assertNotIn("Location1", uploaded["tables/review_clips.csv"])
        self.assertIn("Site 2", uploaded["tables/nesting.csv"])
        self.assertIn("1 clips", uploaded["README.md"].replace(",", ""))
        for text in uploaded.values():
            self.assertNotIn("maria", text)
        self.assertEqual(key, "username,published_as\nmaria,reviewer_1\n")
