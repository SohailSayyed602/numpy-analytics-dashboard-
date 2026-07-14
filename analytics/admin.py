from django.contrib import admin

from .models import AnalysisRun


@admin.register(AnalysisRun)
class AnalysisRunAdmin(admin.ModelAdmin):
    list_display = ("dataset_name", "n_rows", "n_columns", "created_at")
    readonly_fields = ("created_at",)
    ordering = ("-created_at",)
