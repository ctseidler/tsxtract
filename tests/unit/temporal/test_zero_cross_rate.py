"""Unit tests for tsxtract.extractors.zero_cross_rate."""

import jax.numpy as jnp

import tsxtract.extractors as tsx

import pytest


@pytest.mark.parametrize(
    argnames=("array", "expected"),
    argvalues=[
        ([1.0, -1.0, 1.0, -1.0], 3),
        ([1.0, 2.0, 3.0, 4.0, 5.0], 0),
        ([-1.0, -2.0, -3.0], 0),
        ([2.0, 1.0, -1.0, -3.0, 4.0], 2),
        # a value of exactly 0 counts as two sign changes (-1 -> 0 -> +1)
        ([-1.0, 0.0, 1.0, 2.0, 3.0], 2),
        ([0.0, 1.0, 2.0, 3.0], 1),
    ],
)
def test_known_values(array, expected) -> None:
    """tsx.zero_cross_rate should return the number of sign changes."""
    assert tsx.zero_cross_rate(jnp.array(array)) == expected


def test_single_point(single_point) -> None:
    """tsx.zero_cross_rate should return 0 for a single datapoint."""
    assert tsx.zero_cross_rate(single_point) == 0


def test_empty(empty_array) -> None:
    """tsx.zero_cross_rate should return 0 for an empty array."""
    assert tsx.zero_cross_rate(empty_array) == 0


@pytest.mark.parametrize(
    argnames=("array", "expected"),
    argvalues=[
        ([jnp.inf, jnp.inf], 0),
        ([jnp.inf, -jnp.inf], 1),
        # nan is unequal to every value, so each pair containing nan is counted
        ([jnp.nan, jnp.nan], 1),
        ([0.0, jnp.nan, 1.0], 2),
    ],
)
def test_nan_and_inf_values(array, expected) -> None:
    """tsx.zero_cross_rate counts sign changes, so nan and inf do not propagate."""
    assert tsx.zero_cross_rate(jnp.array(array)) == expected