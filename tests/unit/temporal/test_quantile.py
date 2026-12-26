"""Unit tests for tsxtract.extractors.quantile."""

import jax.numpy as jnp

import tsxtract.extractors as tsx


def test_matches_jnp_quantile() -> None:
    """tsx.quantile should match jnp.quantile (linear interpolation)."""
    time_series = jnp.array([5.0, 1.0, 4.0, 2.0, 3.0, 9.0])
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert jnp.isclose(tsx.quantile(time_series, q), jnp.quantile(time_series, q))


def test_median_consistency() -> None:
    """tsx.quantile with q=0.5 should equal tsx.median."""
    time_series = jnp.array([5.0, 1.0, 4.0, 2.0])
    assert jnp.isclose(tsx.quantile(time_series, 0.5), tsx.median(time_series))


def test_empty(empty_array) -> None:
    """tsx.quantile should return NaN for an empty time series."""
    assert jnp.isnan(tsx.quantile(empty_array, 0.5))


def test_array_with_nan_values(array_with_nan) -> None:
    """tsx.quantile should return NaN if the time series contains NaN."""
    assert jnp.isnan(tsx.quantile(array_with_nan, 0.25))

def test_known_values() -> None:
    """tsx.quantile should return the values derived by hand."""
    # 5 values: q = 0.25 is at position 1 (value 2), q = 0.75 at position 3 (value 4)
    time_series = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert jnp.isclose(tsx.quantile(time_series, 0.25), 2.0)
    assert jnp.isclose(tsx.quantile(time_series, 0.75), 4.0)
    # 4 values: q = 0.5 is halfway between 1 and 2
    assert jnp.isclose(tsx.quantile(jnp.array([0.0, 1.0, 2.0, 3.0]), 0.5), 1.5)