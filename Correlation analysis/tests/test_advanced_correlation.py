import numpy as np
import pandas as pd
import pytest
from scipy import stats
from src import advanced_correlation as ac

@pytest.fixture
def sample_time_series():
    np.random.seed(42)
    days = 100
    x = pd.Series(np.random.normal(0, 1, days))
    y = pd.Series(np.random.normal(0, 1, days))
    return x, y

def test_rolling_correlation(sample_time_series):
    x, y = sample_time_series
    window = 10
    rolling_corr = ac.rolling_correlation(x, y, window=window)
    assert isinstance(rolling_corr, pd.Series)
    assert len(rolling_corr) == len(x)
    # The first `window - 1` elements should be NaN
    assert rolling_corr.iloc[:window - 1].isna().all()
    assert not rolling_corr.iloc[window - 1:].isna().any()

def test_cross_correlation():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    # y is x shifted by 1 (y leads x)
    y = pd.Series([0.0, 1.0, 2.0, 3.0, 4.0])
    
    # At lag=-1, y.shift(-1) matches x perfectly: [1.0, 2.0, 3.0, 4.0, NaN]
    corr_perfect = ac.cross_correlation(x, y, lag=-1)
    assert np.isclose(corr_perfect, 1.0)

def test_partial_correlation():
    np.random.seed(42)
    n = 100
    z = np.random.normal(0, 1, n)
    # x and y both heavily depend on z, making standard correlation high
    x = z + np.random.normal(0, 0.1, n)
    y = z + np.random.normal(0, 0.1, n)
    df = pd.DataFrame({"x": x, "y": y, "z": z})

    std_corr = df["x"].corr(df["y"])
    p_corr = ac.partial_correlation(df, "x", "y", "z")

    # Standard correlation is very high because of the confounder
    assert std_corr > 0.8
    # Partial correlation controlling for z should be close to 0
    assert abs(p_corr) < 0.2

def test_autocorrelation():
    # Highly persistent series
    np.random.seed(42)
    n = 100
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.8 * x[i-1] + np.random.normal(0, 0.1)
    series = pd.Series(x)

    acf_dict = ac.autocorrelation(series, max_lag=5)
    assert isinstance(acf_dict, dict)
    assert len(acf_dict) == 6  # Lags 0 to 5
    assert np.isclose(acf_dict[0], 1.0)
    assert acf_dict[1] > 0.5   # High autocorrelation at lag 1

def test_mutual_information():
    # Non-linear quadratic relationship where Pearson is 0 but MI is positive
    np.random.seed(42)
    x = np.random.uniform(-2, 2, 300)
    y = x**2 + np.random.normal(0, 0.1, 300)

    # Pearson correlation should be close to 0 due to symmetry
    r_val, _ = stats.pearsonr(x, y)
    assert abs(r_val) < 0.15

    # MI should detect the dependency
    mi = ac.mutual_information(x, y)
    assert mi > 0.3

def test_tail_dependency_correlation():
    # Let's generate data that only correlates in the lower tail
    np.random.seed(42)
    n = 1000
    x = np.random.normal(0, 1, n)
    y = np.random.normal(0, 1, n)

    # Force lower tail correlation
    crash_indices = (x < -1.5) | (y < -1.5)
    y[crash_indices] = x[crash_indices] + np.random.normal(0, 0.1, sum(crash_indices))

    x_series = pd.Series(x)
    y_series = pd.Series(y)

    overall = x_series.corr(y_series)
    tail = ac.tail_dependency_correlation(x_series, y_series, quantile=0.15, lower=True)

    assert overall < 0.5
    assert tail > 0.6
