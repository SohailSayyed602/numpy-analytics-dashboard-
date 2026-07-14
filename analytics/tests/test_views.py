import io

from django.test import TestCase
from django.urls import reverse
from django.core.files.uploadedfile import SimpleUploadedFile

from analytics.models import AnalysisRun


VALID_CSV = b"x,y\n1,10\n2,20\n3,30\n4,40\n5,50\n"
NON_NUMERIC_CSV = b"name,note\nalice,hi\nbob,yo\n"
EMPTY_CSV = b""


class IndexViewTests(TestCase):
    def test_get_shows_empty_form(self):
        response = self.client.get(reverse("analytics:index"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Load dataset")
        # "correlation matrix" also appears in the intro copy, so check for
        # the results-only CSS class instead of that phrase.
        self.assertNotContains(response, "corr-grid")

    def test_post_valid_csv_shows_results(self):
        upload = SimpleUploadedFile("data.csv", VALID_CSV, content_type="text/csv")
        response = self.client.post(
            reverse("analytics:index"),
            {"csv_file": upload, "kmeans_clusters": 2},
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "correlation matrix")
        self.assertContains(response, "linear regression")
        self.assertEqual(AnalysisRun.objects.count(), 1)
        run = AnalysisRun.objects.first()
        self.assertEqual(run.n_rows, 5)
        self.assertEqual(run.n_columns, 2)

    def test_post_non_numeric_csv_reports_no_numeric_columns(self):
        upload = SimpleUploadedFile("names.csv", NON_NUMERIC_CSV, content_type="text/csv")
        response = self.client.post(reverse("analytics:index"), {"csv_file": upload})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Couldn't parse that file")
        self.assertEqual(AnalysisRun.objects.count(), 0)

    def test_post_empty_csv_reports_error(self):
        upload = SimpleUploadedFile("empty.csv", EMPTY_CSV, content_type="text/csv")
        response = self.client.post(reverse("analytics:index"), {"csv_file": upload})
        self.assertEqual(response.status_code, 200)
        # Django's FileField itself rejects a 0-byte upload before our
        # custom CSV parser ever runs.
        self.assertContains(response, "The submitted file is empty.")

    def test_post_non_csv_extension_rejected_by_form(self):
        upload = SimpleUploadedFile("data.txt", VALID_CSV, content_type="text/plain")
        response = self.client.post(reverse("analytics:index"), {"csv_file": upload})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Please upload a .csv file.")


class AboutViewTests(TestCase):
    def test_about_page_loads(self):
        response = self.client.get(reverse("analytics:about"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "the engine")