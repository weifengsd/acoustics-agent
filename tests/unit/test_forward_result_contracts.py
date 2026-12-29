from dataclasses import replace

import numpy as np
import pytest

from pyacoustics.forward import ForwardCapabilityError, ForwardOutput, ForwardRequest, ForwardResult


def result():
    return ForwardResult(
        model_id="contract-test", frequency_hz=100.,
        source_depths_m=np.array([20.]), receiver_depths_m=np.array([50., 50.]),
        ranges_m=np.array([1000., 500.]),
        pressure=np.ones((1, 2, 2), dtype=complex),
    )


def test_historical_layout_preserves_duplicate_and_reversed_coordinates():
    field = result()
    assert field.validate() is field
    np.testing.assert_array_equal(field.receiver_depths_m, [50., 50.])
    np.testing.assert_array_equal(field.ranges_m, [1000., 500.])


def test_four_and_seven_axis_layouts():
    field = result()
    axes = ("frequency", "source_depth", "receiver_depth", "range")
    multi = replace(field, frequencies_hz=np.array([100., 200.]),
                    field_axes=axes, pressure=np.ones((2, 1, 2, 2), dtype=complex))
    multi.validate()
    replace(multi, source_x_m=np.array([0.]), source_y_m=np.array([0.]),
            bearings_deg=np.array([0., 90.]),
            field_axes=("frequency", "source_x", "source_y", "source_depth", "bearing", "receiver_depth", "range"),
            pressure=np.ones((2, 1, 1, 1, 2, 2, 2), dtype=complex)).validate()


@pytest.mark.parametrize("changes", [
    {"pressure": np.ones((2, 2), dtype=complex)},
    {"pressure": np.full((1, 2, 2), np.nan, dtype=complex)},
    {"receiver_depths_m": np.array([np.inf, 50.])},
    {"ranges_m": np.array([[1000., 500.]])},
    {"source_depths_m": np.array([])},
    {"frequency_hz": 0.},
    {"frequencies_hz": np.array([200.])},
    {"frequencies_hz": np.array([100., 200.])},
    {"field_axes": ("source_depth", "range", "range")},
    {"field_axes": ("source_depth", "receiver_depth", "unknown")},
    {"source_x_m": np.array([0.])},
    {"transmission_loss_db": np.full((1, 2, 2), np.inf)},
    {"pressure": None, "intensity": np.full((1, 2, 2), -1.)},
])
def test_invalid_structure_is_rejected_on_construction(changes):
    with pytest.raises(ValueError):
        replace(result(), **changes)


@pytest.mark.parametrize("changes", [
    {"pressure": np.ones((1, 2, 2))},
    {"transfer_function": np.ones((1, 2, 2))},
    {"transmission_loss_db": np.ones((1, 2, 2), dtype=complex)},
    {"pressure": None, "intensity": np.ones((1, 2, 2), dtype=complex)},
])
def test_field_categories_do_not_infer_or_discard_phase(changes):
    with pytest.raises(TypeError):
        replace(result(), **changes)


def test_intensity_and_coherent_field_require_explicit_semantics():
    with pytest.raises(ValueError, match="coherent-magnitude-squared"):
        replace(result(), intensity=np.ones((1, 2, 2)))
    replace(result(), intensity=np.ones((1, 2, 2)),
            diagnostics={"intensity_definition": "coherent-magnitude-squared"}).validate()


def test_delivery_checks_missing_outputs_but_accepts_empty_diagnostics():
    with pytest.raises(ForwardCapabilityError, match="transfer_function"):
        result().validate(ForwardRequest.coherent_field())
    field = replace(result(), rays=[])
    field.validate(ForwardRequest(frozenset({ForwardOutput.RAYS})))


def test_revalidation_detects_mutable_array_corruption():
    field = result()
    field.pressure[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite numeric"):
        field.validate()
