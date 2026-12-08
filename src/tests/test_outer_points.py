"""Tests for ``exclude_outer_points`` in the branch-seeding helpers."""

import numpy as np
import pandas as pd

from blowing_bubbles.classes.circuit_classes import CircuitParameters
from blowing_bubbles.classes.data_classes import EISData
from blowing_bubbles.scripts.fit_circuit import (
    argmax_residual_in_largest_area_segment,
    fit_circuit,
    segment_magnitude_integrals,
)

FREQ = np.logspace(-2, 5, 60)
TWO_ARC = CircuitParameters(
    10.0,
    0.0,
    1.0,
    np.array([20.0, 50.0]),
    np.array([1e-5, 1e-2]),
    np.array([0.9, 0.85]),
)


def _data(params, freq):
    z = params.get_impedance(freq)
    return EISData(pd.DataFrame({"freq": freq, "real": z.real, "imag": z.imag}))


def _segments(magnitude):
    log_freq = np.log10(np.arange(1, len(magnitude) + 1, dtype=float))
    return segment_magnitude_integrals(magnitude, log_freq)


def test_outer_points_excluded_when_max_at_first_point():
    magnitude = np.array([10.0, 1.0, 2.0, 3.0, 1.0, 0.5])
    segment_ranges, integrated_areas = _segments(magnitude)
    index, _ = argmax_residual_in_largest_area_segment(
        magnitude, segment_ranges, integrated_areas, exclude_outer_points=True
    )
    assert index == 3
    assert index not in (0, len(magnitude) - 1)


def test_outer_points_excluded_when_max_at_last_point():
    magnitude = np.array([0.5, 1.0, 2.0, 3.0, 1.0, 10.0])
    segment_ranges, integrated_areas = _segments(magnitude)
    index, _ = argmax_residual_in_largest_area_segment(
        magnitude, segment_ranges, integrated_areas, exclude_outer_points=True
    )
    assert index == 3
    assert index not in (0, len(magnitude) - 1)


def test_outer_points_excluded_without_segments():
    magnitude = np.array([10.0, 1.0, 2.0, 3.0])
    index, segment = argmax_residual_in_largest_area_segment(
        magnitude, [], [], exclude_outer_points=True
    )
    assert index == 2
    assert segment is None


def test_default_keeps_outer_points():
    magnitude = np.array([10.0, 9.0, 8.0, 0.5, 1.0])
    segment_ranges, integrated_areas = _segments(magnitude)
    index, _ = argmax_residual_in_largest_area_segment(
        magnitude, segment_ranges, integrated_areas
    )
    assert index == 0
    index, segment = argmax_residual_in_largest_area_segment(magnitude, [], [])
    assert index == 0
    assert segment is None


def test_outer_points_ignored_for_tiny_arrays():
    magnitude = np.array([10.0, 1.0])
    index, _ = argmax_residual_in_largest_area_segment(
        magnitude, [], [], exclude_outer_points=True
    )
    assert index == 0


def test_fit_circuit_runs_with_exclude_outer_points():
    data = _data(TWO_ARC, FREQ)
    res = fit_circuit(
        data, 2, rc_groups=3, initial_peaks=1, seed=0, exclude_outer_points=True
    )
    assert res.n_groups >= 1
    assert res.history[0]["accepted"]
