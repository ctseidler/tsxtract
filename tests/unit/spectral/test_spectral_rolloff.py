"""Tests for the spectral_rolloff feature."""

import jax.numpy as jnp
import pytest

import tsxtract.extractors as tsx


def test_single_tone(single_tone, sampling_rate) -> None:
    """tsx.spectral_rolloff should return the tone frequency for a pure sine wave."""
    assert tsx.spectral_rolloff(single_tone, sampling_rate) == pytest.approx(7.0, rel=1e-9)


def test_single_tone_with_offset(single_tone_with_offset, sampling_rate) -> None:
    """tsx.spectral_rolloff should ignore the DC offset."""
    assert tsx.spectral_rolloff(single_tone_with_offset, sampling_rate) == pytest.approx(
        7.0, rel=1e-9
    )


def test_two_tones(two_tones, sampling_rate) -> None:
    """tsx.spectral_rolloff should return the upper tone when the lower one holds only 50 %."""
    assert tsx.spectral_rolloff(two_tones, sampling_rate) == pytest.approx(15.0, rel=1e-9)


def test_loud_and_quiet_tone(loud_and_quiet_tone, sampling_rate) -> None:
    """tsx.spectral_rolloff should use magnitude weights (power weighting would give 5 Hz)."""
    assert tsx.spectral_rolloff(loud_and_quiet_tone, sampling_rate) == pytest.approx(
        15.0, rel=1e-9
    )


def test_roll_percent(loud_and_quiet_tone, sampling_rate) -> None:
    """tsx.spectral_rolloff should move down to the louder tone for a lower roll_percent."""
    assert tsx.spectral_rolloff(
        loud_and_quiet_tone, sampling_rate, roll_percent=0.5
    ) == pytest.approx(5.0, rel=1e-9)


def test_ones(ones_array, sampling_rate) -> None:
    """tsx.spectral_rolloff should return nan for a constant signal."""
    assert jnp.isnan(tsx.spectral_rolloff(ones_array, sampling_rate))


def test_empty(empty_array, sampling_rate) -> None:
    """tsx.spectral_rolloff should return nan for an empty array."""
    assert jnp.isnan(tsx.spectral_rolloff(empty_array, sampling_rate))


def test_array_with_nan_values(array_with_nan, sampling_rate) -> None:
    """tsx.spectral_rolloff should return nan for an array with a nan value."""
    assert jnp.isnan(tsx.spectral_rolloff(array_with_nan, sampling_rate))


def test_array_with_inf_values(array_with_inf, sampling_rate) -> None:
    """tsx.spectral_rolloff should return nan for an array with an inf value."""
    assert jnp.isnan(tsx.spectral_rolloff(array_with_inf, sampling_rate))