"""Volume-absorption models shared by native solvers and AT adapters."""

from __future__ import annotations

import math

import numpy as np


def thorp_db_per_km(frequency_hz: float) -> float:
    """Return the standard Thorp volume attenuation in dB/km."""

    frequency_khz = float(frequency_hz) / 1000.0
    frequency_squared = frequency_khz * frequency_khz
    return (
        0.0033
        + 0.11 * frequency_squared / (1.0 + frequency_squared)
        + 44.0 * frequency_squared / (4100.0 + frequency_squared)
        + 0.0003 * frequency_squared
    )


def francois_garrison_db_per_km(
    frequency_hz: float,
    *,
    temperature_c: float = 20.0,
    salinity_psu: float = 35.0,
    ph: float = 8.0,
    depth_m: float = 0.0,
) -> float:
    """Return Francois-Garrison seawater absorption in dB/km."""

    frequency_khz = float(frequency_hz) / 1000.0
    frequency_squared = frequency_khz * frequency_khz
    temperature = float(temperature_c)
    salinity = float(salinity_psu)
    depth = float(depth_m)

    sound_speed = 1412.0 + 3.21 * temperature + 1.19 * salinity + 0.0167 * depth
    a1 = 8.86 / sound_speed * 10.0 ** (0.78 * float(ph) - 5.0)
    f1 = 2.8 * math.sqrt(salinity / 35.0) * 10.0 ** (4.0 - 1245.0 / (temperature + 273.0))
    a2 = 21.44 * salinity / sound_speed * (1.0 + 0.025 * temperature)
    p2 = 1.0 - 1.37e-4 * depth + 6.2e-9 * depth * depth
    f2 = 8.17 * 10.0 ** (8.0 - 1990.0 / (temperature + 273.0)) / (1.0 + 0.0018 * (salinity - 35.0))
    p3 = 1.0 - 3.83e-5 * depth + 4.9e-10 * depth * depth
    if temperature < 20.0:
        a3 = 4.937e-4 - 2.59e-5 * temperature + 9.11e-7 * temperature**2 - 1.5e-8 * temperature**3
    else:
        a3 = 3.964e-4 - 1.146e-5 * temperature + 1.45e-7 * temperature**2 - 6.5e-10 * temperature**3
    return (
        a1 * f1 * frequency_squared / (f1 * f1 + frequency_squared)
        + a2 * p2 * f2 * frequency_squared / (f2 * f2 + frequency_squared)
        + a3 * p3 * frequency_squared
    )


def volume_attenuation_db_per_km(environment, frequency_hz: float) -> float:
    """Resolve the configured volume-absorption model to a scalar rate."""

    model = getattr(environment, "absorption_model", None)
    if model is None:
        return 0.0
    if model == "thorp":
        return thorp_db_per_km(frequency_hz)
    if model == "francois-garrison":
        return francois_garrison_db_per_km(
            frequency_hz,
            temperature_c=getattr(environment, "absorption_temperature_c", 20.0),
            salinity_psu=getattr(environment, "absorption_salinity_psu", 35.0),
            ph=getattr(environment, "absorption_ph", 8.0),
            depth_m=getattr(environment, "absorption_depth_m", 0.0),
        )
    raise ValueError(f"Unsupported absorption model: {model}")


def validate_volume_absorption_settings(environment) -> None:
    """Validate the parameters consumed by AT-compatible volume laws."""
    model=getattr(environment,"absorption_model",None)
    if model not in {None,"thorp","francois-garrison"}:
        raise ValueError(f"Unsupported absorption model: {model}")
    if model=="francois-garrison":
        values=np.asarray([environment.absorption_temperature_c,environment.absorption_salinity_psu,
            environment.absorption_ph,environment.absorption_depth_m],dtype=float)
        if not np.isfinite(values).all() or values[0]<=-273.0 or values[1]<0 or values[3]<0:
            raise ValueError("Francois-Garrison requires finite parameters, temperature>-273 C, salinity>=0 and depth>=0")


def attenuation_to_db_per_wavelength(
    value: float,
    sound_speed_mps: float,
    frequency_hz: float,
    unit: str,
) -> float:
    """Convert an AT attenuation input to the native reflection convention."""

    attenuation = float(value)
    sound_speed = float(sound_speed_mps)
    frequency = float(frequency_hz)
    if attenuation == 0.0 or sound_speed <= 0.0 or frequency <= 0.0:
        return 0.0
    unit = str(unit).upper()
    if unit == "W":
        return attenuation
    if unit == "N":
        return attenuation * 8.6858896 * sound_speed / frequency
    if unit == "M":
        return attenuation * sound_speed / frequency
    if unit == "F":
        return attenuation * sound_speed / 1000.0
    if unit == "Q":
        return attenuation_to_db_per_wavelength(
            2.0 * math.pi * frequency / (2.0 * sound_speed * attenuation), sound_speed, frequency, "N"
        )
    if unit == "L":
        # AT's ``L`` input is already the ratio of imaginary to real sound
        # speed. Convert it to the dB/wavelength representation used by the
        # native reflection kernels: c * (1 + i * L).
        return attenuation * 8.6858896 * 2.0 * math.pi
    raise ValueError(f"Unsupported attenuation unit: {unit}")


def attenuation_array_to_db_per_wavelength(
    values,
    sound_speeds_mps,
    frequency_hz: float,
    unit: str,
) -> np.ndarray:
    """Convert paired AT attenuation/sound-speed profile values for native kernels."""

    attenuation_values = np.asarray(values, dtype=np.float64)
    sound_speeds = np.asarray(sound_speeds_mps, dtype=np.float64)
    if attenuation_values.shape != sound_speeds.shape:
        raise ValueError("attenuation and sound-speed profile arrays must have the same shape")
    return np.array(
        [
            attenuation_to_db_per_wavelength(value, sound_speed, frequency_hz, unit)
            for value, sound_speed in zip(attenuation_values, sound_speeds)
        ],
        dtype=np.float64,
    )


def grain_size_to_geoacoustic(grain_size_phi: float) -> tuple[float, float, float]:
    """Map AT grain-size input to its fluid half-space reflection parameters.

    The return values are the compressional speed ratio, density ratio, and
    dimensionless loss parameter referenced to 1500 m/s. AT 2026 reflections
    scale this loss by the local incident sound speed divided by 1500 m/s.
    """

    grain = float(grain_size_phi)
    if not math.isfinite(grain) or not -1.0 <= grain <= 9.0:
        raise ValueError("AT 2026 grain size must be finite and within [-1, 9] phi")
    if -1.0 <= grain < 1.0:
        speed_ratio = 0.002709 * grain**2 - 0.056452 * grain + 1.2778
        density_ratio = 0.007797 * grain**2 - 0.17057 * grain + 2.3139
    elif 1.0 <= grain < 5.3:
        speed_ratio = -0.0014881 * grain**3 + 0.0213937 * grain**2 - 0.1382798 * grain + 1.3425
        density_ratio = -0.0165406 * grain**3 + 0.2290201 * grain**2 - 1.1069031 * grain + 3.0455
    else:
        speed_ratio = -0.0024324 * grain + 1.0019
        density_ratio = -0.0012973 * grain + 1.1565

    if -1.0 <= grain < 0.0:
        alpha2_f = 0.4556
    elif grain < 2.6:
        alpha2_f = 0.4556 + 0.0245 * grain
    elif grain < 4.5:
        alpha2_f = 0.1978 + 0.1245 * grain
    elif grain < 6.0:
        alpha2_f = 8.0399 - 2.5228 * grain + 0.20098 * grain**2
    elif grain < 9.5:
        alpha2_f = 0.9431 - 0.2041 * grain + 0.0117 * grain**2
    else:
        alpha2_f = 0.0601

    loss_parameter = alpha2_f * (speed_ratio / 1000.0) * 1500.0 * math.log(10.0) / (40.0 * math.pi)
    return speed_ratio, density_ratio, loss_parameter


def grain_size_array_to_geoacoustic(grain_sizes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized grain-size conversion for Bellhop3D province arrays."""

    values = np.asarray(grain_sizes, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Bellhop grain-size province values must be one-dimensional")
    parameters = [grain_size_to_geoacoustic(value) for value in values]
    if not parameters:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    return tuple(np.asarray(column, dtype=np.float64) for column in zip(*parameters))
