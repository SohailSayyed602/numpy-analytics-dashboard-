# ndarray.lab — NumPy Analytics Dashboard

A small, honest portfolio project: upload a CSV, get real vectorized
statistics back — descriptive stats, a Pearson correlation matrix,
closed-form linear regression, and a **from-scratch k-means implementation**
— all computed with raw NumPy and served through a minimal Django app.

No scikit-learn. No pandas in the math path. Just arrays.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Django](https://img.shields.io/badge/django-5.x-092e20)
![NumPy](https://img.shields.io/badge/numpy-1.26%2B-013243)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen)

## Why this exists

Most "data dashboard" demos import `sklearn.linear_model` and call it a
day. This one doesn't — the point is to show the underlying math:
broadcasting, `np.linalg.lstsq`, vectorized z-scores, and a hand-rolled
k-means with k-means++ seeding, all written and tested independently of
any web framework.

## Architecture

```
numpy-analytics-dashboard/
├── analytics/
│   ├── engine.py        # StatsEngine — the actual math, pure NumPy
│   ├── csv_utils.py      # CSV -> numpy array, no pandas dependency
│   ├── forms.py           # Upload validation
│   ├── views.py            # Wires engine output to templates
│   ├── models.py            # AnalysisRun — lightweight history log
│   └── tests/
│       ├── test_engine.py   # Engine unit tests (framework-agnostic)
│       └── test_views.py     # Django view/integration tests
├── config/                    # Django project settings
├── sample_data/sample.csv      # Synthetic sensor data to try immediately
└── .github/workflows/ci.yml     # Runs the test suite on every push
```

The engine is deliberately decoupled from Django — `StatsEngine` takes a
NumPy array and column names, nothing more. That's what makes
`test_engine.py` runnable with plain `pytest`, no Django test runner
required, and what would make the engine trivial to reuse in a CLI or
notebook.

## What the engine actually does

```python
from analytics.engine import StatsEngine
import numpy as np

data = np.array([[1, 10], [2, 20], [3, 30], [4, 40], [5, 50]])
engine = StatsEngine(data, columns=["x", "y"])

engine.describe()                    # mean/std/quartiles per column, vectorized
engine.correlation_matrix()          # np.corrcoef under the hood
engine.detect_outliers(threshold=3)  # boolean mask via z-scores
engine.linear_regression("x", "y")   # closed-form fit via np.linalg.lstsq
engine.kmeans(k=3)                   # from-scratch, k-means++ seeded
```

Every method is covered in `analytics/tests/test_engine.py`, including a
regression test that recovers a known line (`y = 2x + 1`) exactly, and a
clustering test that checks k-means correctly separates two obviously
distinct blobs.

## Getting started

```bash
git clone <your-repo-url>
cd numpy-analytics-dashboard
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

python manage.py migrate
python manage.py runserver
```

Then open `http://127.0.0.1:8000/` and upload `sample_data/sample.csv`,
or any CSV of your own with at least one numeric column.

## Running tests

```bash
pytest -v
```

This runs both the framework-agnostic engine tests and the Django
integration tests (upload flow, malformed-CSV handling, form validation).
CI runs the same suite on Python 3.11 and 3.12 via GitHub Actions.

## Design notes

- **No hidden magic in the math.** `engine.py` has no imports beyond
  `numpy` and the standard library — every statistic is traceable to a
  specific vectorized NumPy call.
- **Graceful CSV handling.** Non-numeric columns are reported and
  skipped rather than silently dropped or crashing the request.
- **History without data retention.** `AnalysisRun` logs summary stats
  only, never the raw uploaded data.

## License

MIT — see [LICENSE](LICENSE).
