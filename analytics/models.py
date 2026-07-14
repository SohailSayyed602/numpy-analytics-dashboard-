from django.db import models


class AnalysisRun(models.Model):
    """
    A lightweight audit record of each CSV a visitor analyzed. Storing
    only the summary (not the raw data) keeps this useful as a history
    log without turning the demo into a data-retention concern.
    """

    dataset_name = models.CharField(max_length=255)
    n_rows = models.PositiveIntegerField()
    n_columns = models.PositiveIntegerField()
    columns = models.JSONField(default=list)
    summary = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.dataset_name} ({self.n_rows}x{self.n_columns}) @ {self.created_at:%Y-%m-%d %H:%M}"
