"""Unit tests for tsxtract.extractors.autocorrelation."""

import jax.numpy as jnp
import numpy as np
import pytest

import tsxtract.extractors as tsx


def test_known_value() -> None:
    """tsx.autocorrelation should return 1/3 at lag 1 for [1, 2, 3, 4]."""
    # mean 2.5, variance 1.25; sum of products 0.75 - 0.25 + 0.75 = 1.25;
    # 1.25 / (3 * 1.25) = 1/3
    signal = jnp.array([1.0, 2.0, 3.0, 4.0])
    assert tsx.autocorrelation(signal, 1) == pytest.approx(1 / 3, rel=1e-9)


def test_known_value_lag_2() -> None:
    """tsx.autocorrelation should return -0.6 at lag 2 for [1, 2, 3, 4]."""
    # sum of products -0.75 - 0.75 = -1.5; -1.5 / (2 * 1.25) = -0.6
    signal = jnp.array([1.0, 2.0, 3.0, 4.0])
    assert tsx.autocorrelation(signal, 2) == pytest.approx(-0.6, rel=1e-9)


@pytest.mark.parametrize("lag", [1, 10])
def test_numpy_reference(normal_array, lag) -> None:
    """tsx.autocorrelation should match the same formula computed with NumPy."""
    x = np.asarray(normal_array)
    centered = x - x.mean()
    expected = np.sum(centered[:-lag] * centered[lag:]) / ((len(x) - lag) * x.var())
    assert tsx.autocorrelation(normal_array, lag) == pytest.approx(expected, rel=1e-9)


def test_alternating() -> None:
    """tsx.autocorrelation should return -1 at lag 1 and 1 at lag 2 for an alternating series."""
    signal = jnp.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    assert tsx.autocorrelation(signal, 1) == pytest.approx(-1.0, rel=1e-9)
    assert tsx.autocorrelation(signal, 2) == pytest.approx(1.0, rel=1e-9)


def test_ones(ones_array) -> None:
    """tsx.autocorrelation should return nan for a constant series."""
    assert jnp.isnan(tsx.autocorrelation(ones_array, 1))


def test_lag_too_large(array_20_80) -> None:
    """tsx.autocorrelation should return nan if the lag is not smaller than the length."""
    assert jnp.isnan(tsx.autocorrelation(array_20_80, 5))


def test_empty(empty_array) -> None:
    """tsx.autocorrelation should return nan for an empty array."""
    assert jnp.isnan(tsx.autocorrelation(empty_array, 1))


def test_array_with_nan_values(array_with_nan) -> None:
    """tsx.autocorrelation should return nan for an array with a nan value."""
    assert jnp.isnan(tsx.autocorrelation(array_with_nan, 1))