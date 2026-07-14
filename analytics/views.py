from django.conf import settings
from django.shortcuts import render

from .csv_utils import parse_numeric_csv, CSVParseError
from .engine import StatsEngine, EngineError
from .forms import CSVUploadForm
from .models import AnalysisRun


def index(request):
    """
    GET  -> show the upload form
    POST -> parse the CSV, run the numpy engine, render results
    """
    context = {"form": CSVUploadForm()}

    if request.method == "POST":
        form = CSVUploadForm(request.POST, request.FILES)
        context["form"] = form

        if form.is_valid():
            try:
                data, numeric_cols, skipped_cols = parse_numeric_csv(
                    form.cleaned_data["csv_file"],
                    max_rows=settings.MAX_UPLOAD_ROWS,
                )
                engine = StatsEngine(data, columns=numeric_cols)
                k = form.cleaned_data.get("kmeans_clusters") or 3
                k = min(k, engine.n_samples)

                describe = engine.describe()
                corr = engine.correlation_matrix()
                outliers_mask = engine.detect_outliers(threshold=3.0)
                outlier_count = int(outliers_mask.any(axis=1).sum())

                regression = None
                if engine.n_features >= 2:
                    regression = engine.linear_regression(0, 1)

                clustering = None
                if engine.n_samples >= k >= 1 and engine.n_features >= 2:
                    clustering = engine.kmeans(k=k)

                AnalysisRun.objects.create(
                    dataset_name=form.cleaned_data["csv_file"].name,
                    n_rows=engine.n_samples,
                    n_columns=engine.n_features,
                    columns=numeric_cols,
                    summary={col: {k2: v2 for k2, v2 in stat.items()} for col, stat in describe.items()},
                )

                corr_rows = list(zip(numeric_cols, corr.tolist()))

                context.update({
                    "dataset_name": form.cleaned_data["csv_file"].name,
                    "n_rows": engine.n_samples,
                    "n_features": engine.n_features,
                    "columns": numeric_cols,
                    "skipped_columns": skipped_cols,
                    "describe": describe,
                    "correlation_rows": corr_rows,
                    "outlier_count": outlier_count,
                    "regression": regression,
                    "clustering": clustering,
                    "cluster_k": k,
                })
            except (CSVParseError, EngineError) as exc:
                context["error"] = str(exc)

    context["recent_runs"] = AnalysisRun.objects.all()[:5]
    return render(request, "analytics/index.html", context)


def about(request):
    return render(request, "analytics/about.html")
