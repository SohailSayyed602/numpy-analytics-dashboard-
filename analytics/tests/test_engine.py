import numpy as np
import pytest

from analytics.engine import StatsEngine, EngineError


@pytest.fixture
def simple_engine():
    data = np.array([
        [1, 10],
        [2, 20],
        [3, 30],
        [4, 40],
        [5, 50],
    ], dtype=float)
    return StatsEngine(data, columns=["x", "y"])


def test_describe_matches_numpy(simple_engine):
    desc = simple_engine.describe()
    assert desc["x"]["mean"] == pytest.approx(3.0)
    assert desc["x"]["min"] == pytest.approx(1.0)
    assert desc["x"]["max"] == pytest.approx(5.0)
    assert desc["y"]["mean"] == pytest.approx(30.0)
    assert desc["x"]["count"] == 5


def test_correlation_perfect_positive(simple_engine):
    corr = simple_engine.correlation_matrix()
    assert corr[0, 1] == pytest.approx(1.0, abs=1e-9)


def test_zscore_mean_zero_std_one(simple_engine):
    z = simple_engine.zscores()
    assert np.allclose(z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(z.std(axis=0), 1, atol=1e-9)


def test_outlier_detection_flags_extreme_point():
    data = np.array([[1], [2], [2], [3], [1000]], dtype=float)
    engine = StatsEngine(data, columns=["v"])
    mask = engine.detect_outliers(threshold=1.5)
    assert mask[-1, 0] == True  # noqa: E712
    assert mask[0, 0] == False  # noqa: E712


def test_moving_average_basic():
    data = np.array([[1], [2], [3], [4], [5]], dtype=float)
    engine = StatsEngine(data, columns=["v"])
    ma = engine.moving_average("v", window=2)
    assert np.allclose(ma, [1.5, 2.5, 3.5, 4.5])


def test_linear_regression_recovers_known_line():
    # y = 2x + 1 exactly
    x = np.arange(10, dtype=float)
    y = 2 * x + 1
    engine = StatsEngine(np.column_stack([x, y]), columns=["x", "y"])
    result = engine.linear_regression("x", "y")
    assert result.slope == pytest.approx(2.0, abs=1e-9)
    assert result.intercept == pytest.approx(1.0, abs=1e-9)
    assert result.r_squared == pytest.approx(1.0, abs=1e-9)
    assert result.predict(np.array([10.0]))[0] == pytest.approx(21.0)


def test_kmeans_finds_two_obvious_clusters():
    rng = np.random.default_rng(0)
    cluster_a = rng.normal(loc=[0, 0], scale=0.1, size=(30, 2))
    cluster_b = rng.normal(loc=[10, 10], scale=0.1, size=(30, 2))
    data = np.vstack([cluster_a, cluster_b])
    engine = StatsEngine(data, columns=["x", "y"])

    result = engine.kmeans(k=2, seed=1)
    # Every point in the first 30 rows should share one label,
    # every point in the last 30 rows should share the other label.
    assert len(set(result.labels[:30])) == 1
    assert len(set(result.labels[30:])) == 1
    assert result.labels[0] != result.labels[-1]
    assert result.inertia < 5.0


def test_invalid_column_raises():
    data = np.array([[1, 2], [3, 4]], dtype=float)
    engine = StatsEngine(data, columns=["a", "b"])
    with pytest.raises(EngineError):
        engine.linear_regression("a", "nonexistent")


def test_empty_data_raises():
    with pytest.raises(EngineError):
        StatsEngine(np.array([]))
