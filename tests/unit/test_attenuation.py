import pytest

from pyacoustics.schema import BoundaryCondition, EnvironmentModel, SSPLayer, SSPModel
from pyacoustics.solvers.attenuation import (
    attenuation_array_to_db_per_wavelength,
    attenuation_to_db_per_wavelength,
    francois_garrison_db_per_km,
    grain_size_array_to_geoacoustic,
    grain_size_to_geoacoustic,
    thorp_db_per_km,
    volume_attenuation_db_per_km,
)


def test_volume_absorption_models_match_reference_rates():
    assert thorp_db_per_km(1000.0) == pytest.approx(0.06932909046574005)
    assert francois_garrison_db_per_km(
        1000.0,
        temperature_c=15.0,
        salinity_psu=34.0,
        ph=8.1,
        depth_m=50.0,
    ) == pytest.approx(0.06600443232306433)


def test_volume_absorption_resolves_environment_parameters():
    environment = EnvironmentModel(
        ssp=SSPModel(data=[SSPLayer(0.0, 1500.0), SSPLayer(100.0, 1500.0)]),
        bottom=BoundaryCondition(type="rigid", depth=100.0),
        absorption_model="francois-garrison",
        absorption_temperature_c=15.0,
        absorption_salinity_psu=34.0,
        absorption_ph=8.1,
        absorption_depth_m=50.0,
    )

    assert volume_attenuation_db_per_km(environment, 1000.0) == pytest.approx(0.06600443232306433)


def test_attenuation_units_convert_to_native_db_per_wavelength():
    c = 1600.0
    frequency = 1000.0
    assert attenuation_to_db_per_wavelength(0.5, c, frequency, "W") == pytest.approx(0.5)
    assert attenuation_to_db_per_wavelength(0.5, c, frequency, "M") == pytest.approx(0.8)
    assert attenuation_to_db_per_wavelength(0.5, c, frequency, "F") == pytest.approx(0.8)
    assert attenuation_to_db_per_wavelength(0.5, c, frequency, "N") == pytest.approx(6.94871168)
    assert attenuation_to_db_per_wavelength(100.0, c, frequency, "Q") == pytest.approx(0.2728752695725199)

    assert attenuation_to_db_per_wavelength(0.01, c, frequency, "L") == pytest.approx(0.5457505391450398)


def test_profile_attenuation_conversion_uses_each_medium_sound_speed():
    converted = attenuation_array_to_db_per_wavelength(
        [0.5, 0.5], [1500.0, 1800.0], 1000.0, "M"
    )

    assert converted == pytest.approx([0.75, 0.9])
    with pytest.raises(ValueError, match="same shape"):
        attenuation_array_to_db_per_wavelength([0.5], [1500.0, 1800.0], 1000.0, "M")


def test_grain_size_conversion_matches_at_halfspace_parameters():
    speed_ratio, density_ratio, loss_parameter = grain_size_to_geoacoustic(3.0)

    assert speed_ratio == pytest.approx(1.0800252)
    assert density_ratio == pytest.approx(1.3393754)
    assert loss_parameter == pytest.approx(0.016958803055584316)

    speed_ratios, density_ratios, loss_parameters = grain_size_array_to_geoacoustic([0.0, 3.0])
    assert speed_ratios == pytest.approx([1.2778, speed_ratio])
    assert density_ratios == pytest.approx([2.3139, density_ratio])
    assert loss_parameters[1] == pytest.approx(loss_parameter)


@pytest.mark.parametrize("grain", [-1.01, 9.01, 12., float("nan"), float("inf")])
def test_at_2026_grain_size_domain_is_explicit(grain):
    with pytest.raises(ValueError, match=r"\[-1, 9\]"):
        grain_size_to_geoacoustic(grain)
