from django import forms
from django.conf import settings


class CSVUploadForm(forms.Form):
    csv_file = forms.FileField(
        label="Upload a CSV file",
        help_text="Numeric columns only get analyzed; the first row must be a header.",
    )
    kmeans_clusters = forms.IntegerField(
        label="K-means clusters (k)",
        min_value=1,
        max_value=10,
        initial=3,
        required=False,
    )

    def clean_csv_file(self):
        f = self.cleaned_data["csv_file"]
        if not f.name.lower().endswith(".csv"):
            raise forms.ValidationError("Please upload a .csv file.")
        if f.size > settings.MAX_UPLOAD_SIZE_BYTES:
            max_mb = settings.MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
            raise forms.ValidationError(f"File too large. Max size is {max_mb:.0f} MB.")
        return f
