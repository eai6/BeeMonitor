"""Adding another account's clips to a project.

The add-clips rail could only narrow by unit and by your own sites, so clips
someone else uploaded (a site of theirs, no unit) had no row to pick them by.
The Account menu and the site rows of that account's clips fix it.
"""

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from apps.annotations.models import AnnotationProject
from apps.videos.models import Site, Video

User = get_user_model()


class AddFromOtherAccountsTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_superuser("admin", password="x")
        self.jdoe = User.objects.create_user("jdoe", password="x")
        self.project = AnnotationProject.objects.create(user=self.admin, name="P")
        self.mine = Site.objects.create(user=self.admin, name="Home plot")
        self.orchard = Site.objects.create(user=self.jdoe, name="Orchard")
        self.clip(self.admin, self.mine, "a1")
        for i in range(2):
            self.clip(self.jdoe, self.orchard, f"j{i}")
        self.client.force_login(self.admin)

    def clip(self, user, site, title):
        return Video.objects.create(user=user, site=site, site_name=site.name, title=title,
                                    storage_key=f"o/{title}.mp4", file_size_bytes=1,
                                    status=Video.Status.READY)

    def page(self, **params):
        return self.client.get(reverse("annotations:add_videos_page", args=[self.project.pk]),
                               params)

    def test_the_account_menu_lists_whose_clips_you_can_see(self):
        accounts = self.page().context["accounts"]
        self.assertEqual([(a["name"], a["count"], a["is_you"]) for a in accounts],
                         [("admin", 1, True), ("jdoe", 2, False)])
        self.assertContains(self.page(), 'name="owner"')

    def test_choosing_an_account_shows_its_clips_and_sites(self):
        page = self.page(owner=self.jdoe.pk)
        self.assertEqual(page.context["video_count"], 2)
        rows = page.context["site_rows"]
        self.assertEqual([(r["obj"].name, r["owner"], r["count"]) for r in rows],
                         [("Orchard", "jdoe", 2)])
        self.assertTrue(page.context["accounts"][1]["selected"])

    def test_their_site_narrows_to_its_clips(self):
        page = self.page(owner=self.jdoe.pk, site_id=self.orchard.pk)
        self.assertEqual(page.context["video_count"], 2)

    def test_adding_all_matching_takes_only_that_accounts_clips(self):
        self.client.post(reverse("annotations:add_videos", args=[self.project.pk]),
                         {"mode": "filter", "owner": self.jdoe.pk})
        self.assertEqual(sorted(self.project.videos.values_list("title", flat=True)),
                         ["j0", "j1"])

    def test_someone_with_only_their_own_clips_gets_no_menu(self):
        self.client.force_login(self.jdoe)
        project = AnnotationProject.objects.create(user=self.jdoe, name="Q")
        page = self.client.get(reverse("annotations:add_videos_page", args=[project.pk]))
        self.assertEqual(page.context["accounts"], [])
        self.assertEqual([r["obj"].name for r in page.context["site_rows"]], ["Orchard"])
