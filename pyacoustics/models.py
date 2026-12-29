"""Model registry and explicit compilation of common fluid ocean scenarios.

The restricted domain is intentional: unsupported physical detail is rejected
before a solver runs. Legacy cases retain their separate, richer input API.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from time import perf_counter
from typing import Any

import numpy as np

from .forward import (ForwardCapabilityError, ForwardModel, ForwardOutput,
                      ForwardRequest, ForwardResult, ForwardScenario,
                      NativeBellhopForwardModel, bellhop_field_capabilities, field_addition)
from .schema import BellhopConfig, GeometryModel, KrakenConfig, ReceiverModel, SimulationConfig


MODEL_CATALOG = {
    "bellhop": ("ray/beam", "PyBellhop", "common fluid scene"),
    "kraken": ("normal modes", "PyKraken + Field", "common fluid scene"),
    "snap": ("normal modes", "SNAP continued fluid bound poles", "common fluid scene; no continuum"),
    "snaprd": ("adiabatic modes", "SNAP sector modes + SNAPRD", "common RI bound-pole scene"),
    "prosim": ("adiabatic modes", "SNAPRD fallback", "common fluid scene"),
    "ramgeo": ("parabolic equation", "RAMGeo Pade PE", "common fluid scene"),
    "oast": ("wavenumber integration", "OAST fluid Green function", "common c-linear midpoint mesh; exact Bessel pressure"),
    "gama": ("ray/modal hybrid", "GAMA regular/direct-turn/mixed-turn rays", "common fluid ray families; legacy modal fallback remains separate"),
    "orca": ("complex normal modes", "ORCA complex-fluid compatibility / shared OAST spectrum", "common fluid spectral branch; legacy elastic/modal paths separate"),
    "oasr": ("reflection", "OASES reflectivity", "reflection loss in dB, not propagation TL"),
    "popp": ("reverberation", "POPP", "reverberation level in dB, not propagation TL"),
    "tpem": ("electromagnetic PE", "TPEM", "EM field, negative path loss or clutter; not acoustic TL"),
    "bellhop3d": ("3D ray/beam", "PyBellhop3D", "canonical C/I/S 7-axis native adapter"),
    "field3d": ("3D modal synthesis", "external AT", "external only"),
}


@dataclass(frozen=True)
class RayControls:
    beams: int = 1001
    step_m: float = 50.0
    angle_min_deg: float = -80.0
    angle_max_deg: float = 80.0
    max_beam_state_mib: float = 4096.0
    beam_batch_size: int = 0
    mode_addition: str = "coherent"


@dataclass(frozen=True)
class ModeControls:
    depth_step_m: float = 10.0
    max_modes: int = 1000
    scan_points: int = 2000
    mode_policy: str = "physical"


@dataclass(frozen=True)
class KrakenControls:
    depth_step_m: float = 10.0
    max_modes: int = 1000
    radial_transform: str = "asymptotic"
    # Numerical search band, in m/s. None preserves the common AT-compatible
    # water-to-bottom band; max_modes alone cannot recover poles outside it.
    phase_speed_limits: tuple[float, float] | None = None


@dataclass(frozen=True)
class PEControls:
    depth_step_m: float = 5.0
    range_step_m: float = 100.0
    pade_terms: int = 8
    bottom_padding_m: float = 1000.0
    interface_scheme: str = "nodal-fluid"
    startup_range_step_m: float | None = None
    startup_range_m: float | None = None
    pade_precision: str = "extended"
    max_cached_march_matrices: int = 4
    max_matrix_state_mib: float = 256.


@dataclass(frozen=True)
class IntegrationControls:
    samples: int = 32768
    minimum_phase_speed_mps: float = 1000.0
    maximum_phase_speed_mps: float = 1.0e6
    depth_step_m: float = 10.0
    contour_offset_per_m: float | None = None
    taper_fraction: float = .1
    radial_transform: str = "bessel"
    max_spectral_state_mib: float = 4096.
    vertical_root_storage: str = "cached"
    max_fluid_cells: int = 100_000
    reuse_depth_states: bool = False
    max_depth_state_cache_mib: float = 256.
    profile_discretization: str = "midpoint"
    depth_kernel: str = "numpy"
    depth_kernel_threads: int = 4


@dataclass(frozen=True)
class OrcaSpectralControls(IntegrationControls):
    """Controls for the existing shared ORCA complex-fluid field branch."""


@dataclass(frozen=True)
class GamaRayControls:
    maximum_bounces: int | None = None
    turning_samples_per_layer: int = 41
    caustic_samples_per_layer: int = 81
    direct_caustic_corrections: bool = True
    mixed_cross_path_pairing: bool = True
    max_path_probes: int = 1_000_000
    cutoff_db: float | None = 60.0


CONTROL_TYPES = {"bellhop": RayControls, "kraken": KrakenControls,
                 "snap": ModeControls, "snaprd": ModeControls,
                 "prosim": ModeControls, "ramgeo": PEControls,
                 "oast": IntegrationControls,"orca":OrcaSpectralControls,"gama":GamaRayControls}
COMMON_PRESSURE_MODELS = frozenset(CONTROL_TYPES.keys())

MODEL_PROVIDERS = {name: (("native", "at") if name in {"kraken", "bellhop", "bellhop3d"} else ("native",))
                   for name in (*CONTROL_TYPES, "bellhop3d")}


def compile_kraken_scenario(s, controls):
    """Shared physical/control mapping for the native and AT common providers."""
    bounds = controls.phase_speed_limits
    _validate_kraken_phase_speed_limits(bounds)
    if bounds is None:
        bounds = (min(p.c for p in s.environment.ssp.data), s.environment.bottom.c_p)
    return SimulationConfig(s.name, s.frequency_hz, deepcopy(s.environment),
        GeometryModel(deepcopy(s.source), deepcopy(s.receivers)), KrakenConfig(
            phase_speed_limits=bounds,
            n_mesh_points=max(50, int(np.ceil(s.environment.bottom.depth/controls.depth_step_m))),
            mesh_multiplier=[1, 2], max_modes=controls.max_modes,
            radial_transform=controls.radial_transform))


def _validate_kraken_phase_speed_limits(bounds):
    if bounds is None:
        return
    if (not isinstance(bounds, tuple) or len(bounds) != 2 or
            any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
                for v in bounds) or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]):
        raise ValueError("Kraken phase_speed_limits must be None or a finite positive ordered (min, max) tuple in m/s")


def input_fingerprint(value) -> str:
    """Hash structured inputs, preserving numeric arrays instead of stringifying them."""
    def numeric(item):
        if isinstance(item, np.ndarray): return item.tolist()
        if isinstance(item, np.generic): return item.item()
        raise TypeError(f"Unsupported fingerprint input type: {type(item).__name__}")
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, default=numeric).encode()).hexdigest()


def scenario_fingerprint(scenario: ForwardScenario) -> str:
    return input_fingerprint(asdict(scenario))


def _validate(s: ForwardScenario) -> None:
    s.validate_coordinates()
    if s.run_grid.bearings_deg is not None:
        raise ForwardCapabilityError("Common 2D scene does not consume receiver bearings")
    if s.input_binding is not None:
        raise ForwardCapabilityError("Common scene requires a scene-driven input, not a frozen replay binding")
    e = s.environment
    if e.ssp.type != "c-linear" or any(getattr(e.ssp, k) is not None
            for k in ("ranges", "c_matrix", "x", "y", "z", "c")):
        raise ForwardCapabilityError("Common scene requires a 1D c-linear SSP")
    if e.attenuation_units != "W" or e.absorption_model is not None:
        raise ForwardCapabilityError("Common scene requires W (dB/wavelength), no volume absorption")
    for key, default in (("absorption_temperature_c", 20.0), ("absorption_salinity_psu", 35.0),
                         ("absorption_ph", 8.0), ("absorption_depth_m", 0.0)):
        if getattr(e, key) != default:
            raise ForwardCapabilityError(f"Common scene does not consume {key} without volume absorption")
    if e.surface.type != "vacuum" or e.surface.depth not in (None, 0.0):
        raise ForwardCapabilityError("Common scene requires a pressure-release surface at zero")
    if e.bottom.type != "acousto-elastic" or (e.bottom.c_s or 0) != 0:
        raise ForwardCapabilityError("Common scene requires a fluid bottom halfspace")
    for key in ("c_p", "c_s", "density"):
        if getattr(e.surface, key) is not None:
            raise ForwardCapabilityError(f"Common scene does not consume surface.{key} on a vacuum boundary")
    for boundary, label, keys in ((e.surface, "surface", ("attenuation_p", "attenuation_s")),
                                  (e.bottom, "bottom", ("attenuation_s",))):
        for key in keys:
            if getattr(boundary, key) not in (None, 0.0):
                raise ForwardCapabilityError(f"Common scene does not consume {label}.{key}")
    for boundary in (e.surface, e.bottom):
        for key in ("bathymetry", "bathymetry_file", "bathymetry_interpolation",
                    "bathymetry_geoacoustics", "altimetry", "altimetry_file",
                    "altimetry_interpolation", "altimetry_geoacoustics",
                    "bathymetry_3d", "altimetry_3d", "reflection_table", "reflection_file",
                    "grain_size_phi"):
            if getattr(boundary, key) is not None:
                raise ForwardCapabilityError(f"Common scene does not support {key}")
        if (boundary.rms_roughness_m or 0) != 0:
            raise ForwardCapabilityError("Common scene does not support roughness")
    bottom = e.bottom
    if any(v is None or not np.isfinite(v) or v <= 0
           for v in (bottom.depth, bottom.c_p, bottom.density)):
        raise ValueError("Bottom depth, cp and density must be positive and finite")
    if not np.isfinite(bottom.attenuation_p or 0) or (bottom.attenuation_p or 0) < 0:
        raise ValueError("Bottom attenuation must be finite and non-negative")
    z = np.array([p.depth for p in e.ssp.data])
    c = np.array([p.c for p in e.ssp.data])
    if len(z) < 2 or not np.all(np.isfinite(z)) or not np.all(np.diff(z) > 0):
        raise ValueError("SSP depths must be finite and strictly increasing")
    if z[0] != 0 or z[-1] != bottom.depth or not np.all(np.isfinite(c) & (c > 0)):
        raise ValueError("SSP must span surface to bottom with positive finite speeds")
    if any(p.density != 1.0 or p.attenuation != 0.0 for p in e.ssp.data):
        raise ForwardCapabilityError("Common scene requires lossless water, density 1 g/cm^3")
    if s.source.x is not None or s.source.y is not None or s.source.beam_pattern is not None:
        raise ForwardCapabilityError("Common scene requires an omnidirectional source on the range origin")
    for values in (s.source.depths, s.run_grid.depths_m):
        a = np.asarray(values)
        if not len(a) or not np.all(np.isfinite(a) & (a > 0) & (a < bottom.depth)):
            raise ValueError("Source and receiver depths must lie strictly within water")
    for values in (s.run_grid.ranges_m, s.run_grid.depths_m):
        a = np.asarray(values)
        if not np.all(np.isfinite(a) & (a > 0)) or not np.all(np.diff(a) > 0):
            raise ValueError("Run-grid coordinates must be positive, finite, strictly increasing")


def _snap_environment(s: ForwardScenario, max_modes: int):
    from .solvers.snap import SnapEnvironment, SnapOptions
    n = len(s.run_grid.depths_m)
    bottom = s.environment.bottom
    return SnapEnvironment(
        options=SnapOptions(source=""), frequencies=np.array(s.frequency_grid_hz),
        maximum_modes=max_modes, water_depth=bottom.depth,
        roughness=np.zeros(2), attenuation=np.array([0, 0, bottom.attenuation_p or 0, 0, 0]),
        water_heights=np.array([p.depth for p in s.environment.ssp.data]),
        water_speeds=np.array([p.c for p in s.environment.ssp.data]),
        sediment_thickness=0, sediment_density=bottom.density,
        sediment_heights=np.array([0.]), sediment_speeds=np.array([bottom.c_p]),
        bottom_density=bottom.density, bottom_compressional_speed=bottom.c_p,
        bottom_shear_speed=0, source_depths=np.array(s.source.depths),
        receiver_depths=np.array(s.run_grid.depths_m), receiver_ranges=np.array(s.run_grid.ranges_m),
        array_tilt=0, receiver_range_offsets=np.zeros(n), receiver_time_offsets=np.zeros(n),
        array_x=np.zeros(n), array_y=np.zeros(n), array_shape=np.zeros(5),
        multiple_geometry=np.zeros(4), grain_size=None, source_factors=np.ones(len(s.frequency_grid_hz)),
        source_spectrum=np.zeros((0, 0), complex), time_delay=0, error_variance=None,
        eof_coefficients=np.empty(0))


class OceanForwardModel(ForwardModel):
    """Fresh deterministic solve; options are model-specific typed controls."""

    def __init__(self, model: str, controls=None, *, arrival_controls=None, mode_output_controls=None):
        if model not in CONTROL_TYPES:
            raise ForwardCapabilityError(f"{model}: {MODEL_CATALOG.get(model, ('', '', 'unknown model'))[2]}")
        self.model = model
        self.model_id = f"native-{model}"
        from .forward_arrivals import ArrivalControls
        if arrival_controls is not None and model != "bellhop":
            raise ForwardCapabilityError(f"{model} does not provide canonical arrivals")
        self.arrival_controls = arrival_controls if arrival_controls is not None else ArrivalControls()
        if not isinstance(self.arrival_controls, ArrivalControls):
            raise TypeError("arrival_controls requires ArrivalControls")
        from .forward_modes import ModeOutputControls
        if mode_output_controls is not None and model != "kraken":
            raise ForwardCapabilityError(f"{model} does not provide canonical modes")
        self._mode_output_controls = mode_output_controls if mode_output_controls is not None else ModeOutputControls()
        if not isinstance(self._mode_output_controls, ModeOutputControls):
            raise TypeError("mode_output_controls requires ModeOutputControls")
        expected = CONTROL_TYPES[model]
        self.controls = controls or expected()
        if type(self.controls) is not expected:
            raise TypeError(f"{model} requires {expected.__name__}")
        for key, value in asdict(self.controls).items():
            if key == "phase_speed_limits":
                _validate_kraken_phase_speed_limits(value)
                continue
            if key=="depth_kernel":
                if value not in {"numpy","numba"}:raise ValueError("Invalid depth_kernel")
                continue
            if key=="depth_kernel_threads":
                if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or value<1:raise ValueError("depth_kernel_threads requires a positive integer")
                continue
            if key=="profile_discretization":
                if value not in {"midpoint","cf4"}:raise ValueError("Invalid profile_discretization")
                continue
            if key=="reuse_depth_states":
                if not isinstance(value,bool):raise ValueError("reuse_depth_states must be bool")
                continue
            if key=="max_fluid_cells":
                if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<1:
                    raise ValueError("max_fluid_cells must be a positive integer")
                continue
            if key=="vertical_root_storage":
                if value not in {"cached","streamed"}:raise ValueError("Invalid vertical_root_storage")
                continue
            if model=="gama":
                if key in {"direct_caustic_corrections","mixed_cross_path_pairing"}:
                    if not isinstance(value,bool):raise ValueError(f"{key} requires bool")
                elif key=="maximum_bounces":
                    if value is not None and (isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<0):
                        raise ValueError("Invalid GAMA integer control maximum_bounces")
                elif key=="cutoff_db":
                    if value is not None and (isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating)) or not np.isfinite(value) or value<=0):
                        raise ValueError("GAMA cutoff_db must be None or a positive finite scalar")
                elif isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<3:
                    raise ValueError(f"Invalid GAMA integer control {key}")
                continue
            if key == "mode_addition":
                field_addition(value)
                continue
            if key == "beam_batch_size":
                from .solvers.bellhop.resources import beam_batch_size
                self.controls = replace(self.controls, beam_batch_size=beam_batch_size(value))
                continue
            if key == "max_beam_state_mib":
                from .solvers.bellhop.resources import beam_budget_mib
                beam_budget_mib(value)
                continue
            if key == "mode_policy":
                if value not in {"legacy","physical","perturbative"}:raise ValueError("Invalid control mode_policy")
                continue
            if key in {"startup_range_step_m","startup_range_m","contour_offset_per_m"} and value is None:
                continue
            if key == "taper_fraction":
                if not np.isfinite(value) or not 0<=value<1:
                    raise ValueError("Invalid control taper_fraction")
                continue
            if key == "interface_scheme":
                if value not in {"legacy","nodal-fluid"}:
                    raise ValueError("Invalid control interface_scheme")
                continue
            if key == "pade_precision":
                if value not in {"legacy","extended"}:
                    raise ValueError("Invalid control pade_precision")
                continue
            if key == "radial_transform":
                allowed = {"asymptotic", "hankel"} if model == "kraken" else {"asymptotic", "bessel"}
                if value not in allowed:
                    raise ValueError("Invalid control radial_transform")
                continue
            if not np.isfinite(value) or (key not in {"angle_min_deg", "angle_max_deg"} and value <= 0):
                raise ValueError(f"Invalid control {key}")
        for key in ("beams", "max_modes", "scan_points", "pade_terms", "samples"):
            if hasattr(self.controls, key) and (int(getattr(self.controls, key)) != getattr(self.controls, key)
                    or getattr(self.controls, key) < 2):
                raise ValueError(f"{key} must be an integer >= 2")
        if model == "bellhop" and not -90 < self.controls.angle_min_deg < self.controls.angle_max_deg < 90:
            raise ValueError("Ray angles must be ordered within (-90, 90)")
        if model in {"oast","orca"} and self.controls.maximum_phase_speed_mps <= self.controls.minimum_phase_speed_mps:
            raise ValueError("Spectral phase speed bounds must be ordered")
        if model == "ramgeo":
            ctl=self.controls
            from .solvers.ramgeo_cache import validate_cache_limits
            validate_cache_limits(ctl.max_cached_march_matrices,ctl.max_matrix_state_mib)
            if (ctl.startup_range_step_m is None) != (ctl.startup_range_m is None):
                raise ValueError("RAMGeo startup controls must be specified together")
            if ctl.startup_range_step_m is not None and (ctl.interface_scheme!="nodal-fluid" or
                ctl.startup_range_m<ctl.startup_range_step_m):
                raise ValueError("RAMGeo independent startup requires nodal-fluid and startup range >= startup step")
        if model in {"snap","snaprd","prosim"} and self.controls.scan_points<3:
            raise ValueError("SNAP scan_points must be an integer >= 3")

    @property
    def capabilities(self):
        if self.model == "bellhop":
            return bellhop_field_capabilities(self.controls.mode_addition) | ({ForwardOutput.ARRIVALS} if not self.controls.beam_batch_size else set())
        return frozenset({ForwardOutput.PRESSURE, ForwardOutput.TRANSFER_FUNCTION, ForwardOutput.TL}) | ({ForwardOutput.MODES} if self.model == "kraken" else set())

    def run(self, scenario, request):
        if not self.supports(request):
            raise ForwardCapabilityError(f"{self.model_id} cannot deliver the requested outputs")
        _validate(scenario)
        if self.model=="gama":
            probes, _, _ = _gama_plan(scenario, self.controls, full_batch=True)
            if probes>self.controls.max_path_probes:
                raise ForwardCapabilityError("GAMA full frequency/source search grid exceeds max_path_probes before ray discovery")
        s = deepcopy(scenario)
        start = perf_counter()
        fields = []
        details = []
        coherent = self.model != "bellhop" or self.controls.mode_addition == "coherent"
        has_field = bool(request.outputs.difference({ForwardOutput.ARRIVALS, ForwardOutput.MODES}))
        has_modes = ForwardOutput.MODES in request.outputs
        modal_profiles = []
        modal_bytes = 8 * (len(s.frequency_grid_hz) + 1)
        modal_plan = None
        if has_modes:
            from .forward_modes import ModeGrid, modal_array_bytes
            config = compile_kraken_scenario(s, self.controls)
            # Ceiling per material interval plus interface nodes on the finest mesh.
            depth_bound = config.solver.n_mesh_points * max(config.solver.mesh_multiplier) + 2*len(s.environment.ssp.data) + 2
            modal_plan = modal_bytes + len(s.frequency_grid_hz)*modal_array_bytes(self.controls.max_modes, depth_bound)
            self._mode_output_controls.admit(modal_plan)
        arrival_plan = arrivals = None
        if ForwardOutput.ARRIVALS in request.outputs:
            from .forward_arrivals import arrival_budget_plan
            arrival_plan = arrival_budget_plan((len(s.frequency_grid_hz), len(s.source.depths),
                len(s.run_grid.depths_m), len(s.run_grid.ranges_m)), self.arrival_controls, is_3d=False)
        for frequency in s.frequency_grid_hz if has_field or has_modes else ():
            by_source = []
            for source_index, source in enumerate(s.source.depths if has_field else s.source.depths[:1]):
                one = replace(s, frequency_hz=frequency, frequencies_hz=None,
                              source=replace(s.source, depths=[source]))
                if has_modes:
                    p, detail, profile = self._kraken(one, include_modes=source_index == 0, include_field=has_field,
                                                    modal_bytes=modal_bytes)
                    if profile is not None:
                        modal_profiles.append((profile,))
                        modal_bytes += profile.array_bytes
                    if not has_field:
                        details.append(detail)
                        continue
                else:
                    p, detail = self._field(one)
                expected = (len(s.run_grid.depths_m), len(s.run_grid.ranges_m))
                if p.shape != expected:
                    raise RuntimeError(f"{self.model_id}: invalid field {p.shape}, expected {expected}")
                if not np.all(np.isfinite(p)):
                    family = "pressure" if coherent else "intensity"
                    raise FloatingPointError(f"{self.model_id}: non-finite {family} at frequency {frequency} Hz, source depth {source} m")
                if not coherent and (np.iscomplexobj(p) or np.any(p < 0)):
                    raise FloatingPointError(f"{self.model_id}: intensity must be real and nonnegative")
                by_source.append(p)
                details.append(detail)
            fields.append(by_source)
        modes = ModeGrid(np.array(s.frequency_grid_hz), np.array([0.]), tuple(modal_profiles)).validate() if has_modes else None
        values = np.asarray(fields, dtype=np.complex128 if coherent else np.float64) if has_field else None
        pressure = values if coherent else None
        intensity = (abs(values)**2 if coherent else values) if ForwardOutput.INTENSITY in request.outputs else None
        magnitude = (np.abs(values) if coherent else np.sqrt(values)) if has_field else None
        tl = -20 * np.log10(np.maximum(magnitude, 1e-15)) if has_field else None
        if ForwardOutput.ARRIVALS in request.outputs:
            from .forward_arrivals import ArrivalGrid, AXES_2D
            slices = []
            for frequency in s.frequency_grid_hz:
                one = replace(s, frequency_hz=frequency, frequencies_hz=None)
                ctl = self.controls
                adapter = NativeBellhopForwardModel(BellhopConfig(
                    angles=(ctl.angle_min_deg, ctl.angle_max_deg), num_beams=ctl.beams, step_size=ctl.step_m,
                    beam_type="geometric_hat", max_beam_state_mib=ctl.max_beam_state_mib),
                    mode_addition=ctl.mode_addition, arrival_controls=self.arrival_controls)
                item = adapter.run(one, ForwardRequest(frozenset({ForwardOutput.ARRIVALS}))).arrivals
                slices.append(item.records[0])
            arrivals = ArrivalGrid(np.stack(slices), AXES_2D,
                {"frequency": np.asarray(s.frequency_grid_hz), "source_depth": np.asarray(s.source.depths),
                 "receiver_depth": np.asarray(s.run_grid.depths_m), "range": np.asarray(s.run_grid.ranges_m)},
                item.amplitude_reference, item.phase_convention, self.arrival_controls.max_arrivals)
        return ForwardResult(
            model_id=self.model_id, frequency_hz=s.frequency_hz,
            frequencies_hz=np.array(s.frequency_grid_hz),
            source_depths_m=np.array(s.source.depths), receiver_depths_m=np.array(s.run_grid.depths_m),
            ranges_m=np.array(s.run_grid.ranges_m),
            pressure=pressure if ForwardOutput.PRESSURE in request.outputs else None,
            transfer_function=pressure.copy() if ForwardOutput.TRANSFER_FUNCTION in request.outputs else None,
            transmission_loss_db=tl if ForwardOutput.TL in request.outputs else None,
            intensity=intensity,
            arrivals=arrivals, modes=modes,
            field_axes=("frequency", "source_depth", "receiver_depth", "range"),
            diagnostics={"backend": MODEL_CATALOG[self.model][1], "runs": details,
                         "pressure_reference": "positive outgoing point-source/image response; no fitted scale" if self.model in {"orca","gama"} else "unit-source model convention; no fitted amplitude scaling",
                         "phase_convention": "not-defined-for-intensity" if not coherent else
                         "exp(-i omega t)" if self.model in {"kraken","orca","gama"} else "model-native; compare TL, not raw cross-model phase",
                         "mode_addition":self.controls.mode_addition if self.model == "bellhop" else "coherent",
                         "intensity_definition":"coherent-magnitude-squared" if coherent else f"{self.controls.mode_addition}-beam-sum",
                         "intensity_reference":"unit-source squared response; not W/m^2 power flux",
                         "modal_estimated_array_bytes":modal_plan,
                         "modal_array_bytes":modes.array_bytes if modes is not None else None,
                         "modal_budget_scope":"delivered arrays; excludes raw solver allocations and RSS" if has_modes else None,
                         "modal_possibly_truncated": [p.possibly_truncated for row in modes.profiles for p in row] if has_modes else [],
                         "arrival_budget_plan":arrival_plan,
                         "arrival_possibly_truncated_cells":arrivals.possibly_truncated_cells if arrivals is not None else [],
                         "pressure_floor": 1e-15, "intensity_floor":1e-30, "floor_count": int((magnitude < 1e-15).sum()) if has_field else 0},
            provenance={"interface_version": "ocean-fields-modes-1", "scenario_sha256": scenario_fingerprint(s),
                        "controls": asdict(self.controls), "execution_mode": "native",
                        "mode_output_controls": asdict(self._mode_output_controls) if has_modes else None,
                        "runtime_s": perf_counter() - start,
                        "arrival_controls":asdict(self.arrival_controls) if arrivals is not None else None,
                        "mode_addition":self.controls.mode_addition if self.model == "bellhop" else "coherent"}).validate(request)

    def _kraken(self, s, *, include_modes=False, include_field=True, modal_bytes=0):
        ctl = self.controls
        from .solvers.kraken import PyKraken
        from .solvers.kraken.field import compute_field
        config = compile_kraken_scenario(s, ctl)
        raw = PyKraken(config).run_normal_modes(include_field=False)
        count = min(ctl.max_modes, len(raw["complex_roots"]))
        if count == 0:
            raise RuntimeError("Kraken found no modes")
        p = compute_field(raw["modes"][:count], raw["complex_roots"][:count],
            raw["z_bins_mod"], np.array(s.run_grid.ranges_m), s.source.depths[0],
            np.array(s.run_grid.depths_m), return_pressure=True,
            radial_transform=ctl.radial_transform) if include_field else None
        groups=raw["group_speeds"][:count]
        available=[value for value in groups if value is not None]
        detail = {"mode_count": count, "available_mode_count": len(raw["complex_roots"]),
                   "field_mode_cap_applied": count < len(raw["complex_roots"]),
                   "mesh_points": len(raw["z_bins_mod"]),
                   "radial_transform":ctl.radial_transform,
                   "spectrum":"solver discrete modes; no added continuum or evanescent poles",
                   "phase_speed_limits_mps": list(config.solver.phase_speed_limits),
                   "group_speeds_mps":groups,"group_velocity_status":raw["group_velocity_status"][:count],
                   "group_velocity_definition":raw["group_velocity_definition"],
                   "group_velocity_range_mps":[min(available),max(available)] if available else None}

        profile = None
        if include_modes:
            from .forward_modes import ModeProfile, modal_array_bytes
            self._mode_output_controls.admit(modal_bytes + modal_array_bytes(count, len(raw["z_bins_mod"])))
            profile = ModeProfile(s.frequency_hz, np.array(raw["z_bins_mod"], dtype=float, copy=True),
                np.array(raw["wavenumbers"][:count], dtype=complex, copy=True),
                np.array(raw["modes"][:count], dtype=complex, copy=True), len(raw["complex_roots"]), ctl.max_modes,
                "native Kraken bilinear pressure normalization; density in g/cm^3; boundary terms follow solver; no adapter rescaling",
                tuple(raw["group_speeds"][:count]), tuple(raw["group_velocity_status"][:count]), raw["group_velocity_definition"],
                metadata={"solver_mode_metadata": deepcopy(raw.get("mode_metadata", {})),
                          "spatial_accuracy_method": raw.get("spatial_accuracy_method"),
                          "profile_kind": "range-independent", "table_scope": "native modal mesh"}).validate()
        return p, detail, profile

    def _field(self, s):
        ctl = self.controls
        if self.model == "bellhop":
            adapter = NativeBellhopForwardModel(BellhopConfig(
                angles=(ctl.angle_min_deg, ctl.angle_max_deg), num_beams=ctl.beams,
                step_size=ctl.step_m, beam_type="geometric_hat", max_beam_state_mib=ctl.max_beam_state_mib,
                beam_batch_size=ctl.beam_batch_size), mode_addition=ctl.mode_addition)
            request = ForwardRequest(frozenset({ForwardOutput.PRESSURE if ctl.mode_addition == "coherent" else ForwardOutput.INTENSITY}))
            adapter.set_field_output_controls(self.field_output_controls)
            result = adapter.run(s, request)
            values = result.pressure if ctl.mode_addition == "coherent" else result.intensity
            return values[0], {"beams": ctl.beams, "beam_batch_size":ctl.beam_batch_size,
                                      "beam_state_plans":result.diagnostics["beam_state_plans"]}
        if self.model == "kraken":
            p, detail, _ = self._kraken(s)
            return p, detail
        if self.model in {"snap", "snaprd", "prosim"}:
            from .solvers.snap import solve_snap_modes, snap_modal_field
            from .solvers.snaprd import SnapRdSector, SnapRdEnvironment, snaprd_adiabatic_field
            env = _snap_environment(s, ctl.max_modes)
            env.implicit_water_absorption=False
            modes = solve_snap_modes(env, s.frequency_hz, maximum_step=ctl.depth_step_m,
                                     scan_points=ctl.scan_points,mode_policy=ctl.mode_policy)
            if not modes.count:
                raise RuntimeError("SNAP found no trapped modes")
            if self.model == "snap":
                p = snap_modal_field(env, modes)
            else:
                from dataclasses import fields
                sector = SnapRdSector(length=max(s.run_grid.ranges_m),
                    **{f.name: getattr(env, f.name) for f in fields(SnapRdSector) if f.name != "length"})
                rd = SnapRdEnvironment(env.options, env.frequencies, env.maximum_modes, [sector],
                    s.source.depths[0], env.receiver_depths, env.receiver_ranges, 0,
                    env.array_x, env.array_y, env.array_shape, np.empty(0))
                if self.model == "prosim":
                    from .solvers.prosim import ProsimEnvironment, ProsimOptions
                    rd = ProsimEnvironment(ProsimOptions(""), env.frequencies, env.maximum_modes,
                        [sector], s.source.depths[0], env.receiver_depths, env.receiver_ranges, 0, 0).as_snaprd()
                p = snaprd_adiabatic_field(rd, s.frequency_hz, modes=(modes,))
            return p, {"mode_count": modes.count, "total_mode_count":modes.total_mode_count,
                "mode_policy":ctl.mode_policy,"implicit_water_absorption":False,
                "matching_residual_max":float(np.max(modes.matching_residuals)) if modes.matching_residuals is not None else None,
                "shared_mode_solver": "SNAP","spectrum":"continued bound poles, no continuum",
                "mode_count_scope":"lossless bound roots before requested cap",
                "attenuation_model":"complex fluid media" if modes.complex_wavenumbers is not None else "first-order legacy/overlap",
                "radial_transform":"exact Hankel" if modes.mode_policy!="legacy" else "legacy asymptote",
                "group_velocity_range_mps":[float(np.min(modes.group_velocities)),float(np.max(modes.group_velocities))] if modes.group_velocities is not None else None,
                "mode_truncation":modes.total_mode_count is not None and modes.count<modes.total_mode_count}
        if self.model == "orca":
            from .solvers.orca import orca_spectral_observation_field
            environment,detail=compile_orca_scenario(s,ctl)
            return orca_spectral_observation_field(environment,s.frequency_hz),detail
        if self.model == "gama":
            return compute_gama_scene(s,ctl)
        if self.model == "oast":
            from .solvers.oases import oast_acoustic_field
            environment,detail=compile_oast_scenario(s,ctl)
            return oast_acoustic_field(environment,s.frequency_hz),detail
        return self._pe_field(s)

    def _pe_field(self, s):
        from .solvers.ramgeo import RamGeoEnvironment, RamGeoForwardModel, RamGeoProfile, RamGeoProperty
        from .solvers.legacy.parameters import ParameterSpace, ParameterSpec
        ctl = self.controls
        r = np.array(s.run_grid.ranges_m)
        z = np.array(s.run_grid.depths_m)
        if ctl.startup_range_step_m is not None and ctl.startup_range_step_m>r[0]:
            raise ForwardCapabilityError("RAMGeo startup step must not skip the first receiver")
        if len(r) < 2 or not np.allclose(np.diff(r), r[1] - r[0], atol=1e-8, rtol=0):
            raise ForwardCapabilityError("RAMGeo common adapter requires a uniform range grid")
        if not np.allclose(z / ctl.depth_step_m, np.round(z / ctl.depth_step_m), atol=1e-9, rtol=0):
            raise ForwardCapabilityError("RAMGeo receivers must lie on the PE depth grid")
        if ctl.range_step_m > r[0] or not np.allclose(r / ctl.range_step_m, np.round(r / ctl.range_step_m), atol=1e-8, rtol=0):
            raise ForwardCapabilityError("RAMGeo ranges must lie on the propagation grid")
        b = s.environment.bottom
        if ctl.interface_scheme == "nodal-fluid" and not np.isclose(b.depth/ctl.depth_step_m,round(b.depth/ctl.depth_step_m),atol=1e-9,rtol=0):
            raise ForwardCapabilityError("Nodal-fluid RAMGeo bottom must lie on a depth node")
        maximum_depth = b.depth + ctl.bottom_padding_m
        water = RamGeoProperty(np.array([p.depth for p in s.environment.ssp.data]),
                               np.array([p.c for p in s.environment.ssp.data]))
        def prop(value):
            return RamGeoProperty(np.array([0., maximum_depth]), np.array([value, value]))
        env = RamGeoEnvironment(np.array([s.frequency_hz]), s.source.depths[0], r[0], r[-1],
            r[1]-r[0], ctl.range_step_m, maximum_depth, ctl.depth_step_m, 1, z[0], z[-1],
            1500., ctl.pade_terms, 1, 0., np.array([0., r[-1] + ctl.range_step_m]),
            np.array([b.depth, b.depth]), [RamGeoProfile(0., (water, prop(b.c_p),
                prop(b.density), prop(b.attenuation_p or 0)))], np.empty(0))
        # A fixed source parameter reuses the established legacy execution API.
        space = ParameterSpace([ParameterSpec(8, 1, s.source.depths[0], s.source.depths[0], 1)])
        solver = RamGeoForwardModel(env, space)
        solver.initialize()
        raw = solver.predict([s.source.depths[0]],receiver_depths_m=z,interface_scheme=ctl.interface_scheme,
            startup_range_step_m=ctl.startup_range_step_m,startup_range_m=ctl.startup_range_m,pade_precision=ctl.pade_precision,
            max_cached_march_matrices=ctl.max_cached_march_matrices,max_matrix_state_mib=ctl.max_matrix_state_mib)[0]
        if not np.allclose(env.receiver_ranges, r, atol=1e-8, rtol=0):
            raise RuntimeError("RAMGeo range coordinates changed during compilation")
        return raw, {"depth_step_m": ctl.depth_step_m, "range_step_m": ctl.range_step_m,
                     "pade_terms":ctl.pade_terms,"bottom_padding_m": ctl.bottom_padding_m,
                     "interface_scheme":ctl.interface_scheme,
                     "startup_range_step_m":ctl.startup_range_step_m,"startup_range_m":ctl.startup_range_m,
                     "pade_precision":ctl.pade_precision,
                     "march_matrix_cache":solver.last_run_diagnostics['march_matrix_cache'],
                     "receiver_sampling":"physical depth nodes", "phase_convention":"exp(+i*k0*r)"}


def _gama_plan(s: ForwardScenario, controls: GamaRayControls, *, full_batch: bool = False) -> tuple[int, int, dict[str, Any]]:
    """Resolve effective bounce cap, probe budget estimate, and critical-angle metadata."""
    speeds = np.array([p.c for p in s.environment.ssp.data], dtype=float)
    is_isovelocity = bool(np.ptp(speeds) == 0.0)
    water_depth = float(s.environment.bottom.depth)
    c_min = float(np.min(speeds))
    c_bot = float(s.environment.bottom.c_p)
    max_range = float(max(s.run_grid.ranges_m))
    if c_bot > c_min > 0.0 and water_depth > 0.0:
        theta_c = float(np.arccos(min(1.0, c_min / c_bot)))
        # One full surface+bottom cycle advances 2*H/tan(theta_c) and adds 2 total bounces.
        estimated_critical_bounces = int(np.ceil(np.tan(theta_c) * max_range / water_depth))
    else:
        estimated_critical_bounces = 0
    if controls.maximum_bounces is not None:
        b = int(controls.maximum_bounces)
    elif is_isovelocity:
        # Match GAMARAY Fortran's kb2=40 default (80 total bounces) and scale up for long ranges.
        b = max(80, min(400, estimated_critical_bounces + 10))
    else:
        b = max(24, min(120, estimated_critical_bounces + 10))
    n_freq = len(s.frequency_grid_hz) if full_batch else 1
    n_src = len(s.source.depths) if full_batch else 1
    n_rx = len(s.run_grid.depths_m) * len(s.run_grid.ranges_m)
    if is_isovelocity:
        probes = n_freq * n_src * n_rx * (1 + 2 * b)
    else:
        intervals = max(1, len(s.environment.ssp.data))
        samples = max(8, min(controls.turning_samples_per_layer, 32))
        probes = n_freq * n_src * len(s.run_grid.depths_m) * (
            intervals * samples + len(s.run_grid.ranges_m) * (1 + 2 * max(1, b))
        )
    info = {
        "is_isovelocity": is_isovelocity,
        "estimated_critical_bounces": estimated_critical_bounces,
        "maximum_bounces_source": "explicit" if controls.maximum_bounces is not None else "auto",
    }
    return int(probes), b, info


def compute_gama_scene(s, controls):
    """Compose existing GAMA water-ray families without modal fallback.

    For homogeneous (isovelocity) water columns, uses the vectorized image
    summation with GAMARAY's ``cutdb`` dynamic bounce pruning (default 60 dB)
    and skips impossible turning-ray searches. For stratified SSPs, uses the
    vectorized 3-leg Snell-slowness ``a``-axis multicycle GAMA solver covering
    direct, refracted RR, RSR, and boundary-reflected paths with caustic
    subdivision and ``cutdb`` pruning.
    """
    from .solvers.gama import (
        gama_isovelocity_reflected_grid,
        gama_stratified_multicycle_grid,
    )

    probes, b, plan_info = _gama_plan(s, controls, full_batch=False)
    if probes > controls.max_path_probes:
        raise ForwardCapabilityError("GAMA requested path/search grid exceeds max_path_probes before ray discovery")
    depths = np.array([p.depth for p in s.environment.ssp.data])
    speeds = np.array([p.c for p in s.environment.ssp.data])
    bottom = s.environment.bottom
    source = float(s.source.depths[0])
    statistics = []
    fast_meta: dict[str, Any] = {}

    if plan_info["is_isovelocity"]:
        pressure, ray_counts, fast_meta = gama_isovelocity_reflected_grid(
            float(s.frequency_hz),
            float(bottom.depth),
            float(speeds[0]),
            source,
            np.asarray(s.run_grid.depths_m, dtype=float),
            np.asarray(s.run_grid.ranges_m, dtype=float),
            bottom_speed=float(bottom.c_p),
            bottom_density=float(bottom.density),
            bottom_attenuation_p=float(bottom.attenuation_p or 0.0),
            water_density=1.0,
            maximum_bounces=b,
            cutoff_db=controls.cutoff_db,
        )
        for zi in range(len(s.run_grid.depths_m)):
            for ri in range(len(s.run_grid.ranges_m)):
                statistics.append({
                    "receiver_index": [zi, ri],
                    "regular_paths": int(ray_counts[zi, ri]),
                    "direct_turn_paths": 0,
                    "direct_caustic_pairs": 0,
                    "mixed_turn_paths": 0,
                    "mixed_cross_pairs": 0,
                })
        bounces_truncated = bool(
            b < plan_info["estimated_critical_bounces"] and not fast_meta.get("stopped_early", False)
        )
    else:
        samples_per_interval = max(16, min(controls.turning_samples_per_layer, 32))
        pressure, reg_counts, dir_counts, mix_counts, fast_meta = gama_stratified_multicycle_grid(
            float(s.frequency_hz),
            depths,
            speeds,
            source,
            np.asarray(s.run_grid.depths_m, dtype=float),
            np.asarray(s.run_grid.ranges_m, dtype=float),
            bottom_speed=float(bottom.c_p),
            bottom_density=float(bottom.density),
            bottom_attenuation_p=float(bottom.attenuation_p or 0.0),
            water_density=1.0,
            maximum_bounces=b,
            cutoff_db=controls.cutoff_db,
            samples_per_interval=samples_per_interval,
        )
        for zi in range(len(s.run_grid.depths_m)):
            for ri in range(len(s.run_grid.ranges_m)):
                statistics.append({
                    "receiver_index": [zi, ri],
                    "regular_paths": int(reg_counts[zi, ri]),
                    "direct_turn_paths": int(dir_counts[zi, ri]),
                    "direct_caustic_pairs": 0,
                    "mixed_turn_paths": int(mix_counts[zi, ri]),
                    "mixed_cross_pairs": 0,
                })
        bounces_truncated = bool(
            b < plan_info["estimated_critical_bounces"] and not fast_meta.get("stopped_early", False)
        )

    return pressure, {
        "model_branch": "GAMA composed water-ray families; no SNAP fallback",
        "path_scope": "isovelocity image sum + stratified 3-leg multicycle RR/RSR/SRBR eigenrays; finite bounce cap",
        "requested_probe_grid_estimate": probes,
        "probe_scope": "requested search grids, not a bound on root iterations, workspace, RSS or runtime",
        "maximum_bounces": b,
        "maximum_bounces_source": plan_info["maximum_bounces_source"],
        "cutoff_db": controls.cutoff_db,
        "isovelocity_fast_path": plan_info["is_isovelocity"],
        "estimated_critical_bounces": plan_info["estimated_critical_bounces"],
        "bounces_truncated": bounces_truncated,
        **({k: v for k, v in fast_meta.items() if k != "isovelocity_fast_path"}),
        "turning_samples_per_layer": controls.turning_samples_per_layer,
        "caustic_samples_per_layer": controls.caustic_samples_per_layer,
        "receiver_path_statistics": statistics,
        "bottom_loss_consumed": "explicit complex OASR halfspace reflection",
        "pressure_phase": "GAMA internal positive propagation phase; no legacy observation conjugation",
    }


def compile_orca_scenario(s,controls):
    """Compile canonical c-linear physics for ORCA's shared fluid spectrum.

    Legacy ORCA water input uses n² interpolation. The canonical scene keeps
    c-linear interpolation through explicit midpoint-cell refinement instead.
    """
    environment,detail=compile_oast_scenario(s,controls)
    return environment,{**detail,"model_branch":"ORCA complex-fluid compatibility",
        "shared_numeric_kernel":"OAST spectral Green function; no independent ORCA root search",
        "output_convention":"-conjugate(OAST native pressure)",
        "legacy_input_mapping":"canonical c-linear midpoint cells; not legacy ORCA n2 interpolation"}


def compile_oast_scenario(s,controls):
    """Discretize the declared c-linear SSP at midpoint fluid cell speeds."""
    from .solvers.oases import OasesLayer,OastEnvironment
    depths=np.asarray([p.depth for p in s.environment.ssp.data])
    speeds=np.asarray([p.c for p in s.environment.ssp.data])
    layers=[OasesLayer(0.,0.,0.,0.,0.,0.)]
    maximum_speed_error=0.
    if np.all(speeds==speeds[0]):
        state_layers=2
    else:
        with np.errstate(over="ignore"):
            counts=np.where(np.diff(speeds)==0.,1.,np.ceil(np.diff(depths)/controls.depth_step_m))
        state_layers=np.sum(counts)+1
        if controls.profile_discretization=="cf4":
            state_layers=2*(state_layers-1+len(s.source.depths)+len(s.run_grid.depths_m))+1
    # Bound retained root storage, not all temporaries or process RSS.
    estimate=(state_layers if controls.vertical_root_storage=="cached" else 2)*controls.samples*16/(1024**2)
    if not np.isfinite(estimate) or estimate>controls.max_spectral_state_mib:
        raise ForwardCapabilityError("OAST spectral state estimate exceeds max_spectral_state_mib; revise depth/sample controls or explicitly raise the budget")
    if not np.isfinite(state_layers) or state_layers-1>controls.max_fluid_cells:
        raise ForwardCapabilityError("Spectral fluid-cell count exceeds max_fluid_cells before layer allocation")
    if np.all(speeds==speeds[0]):
        layers.append(OasesLayer(0.,float(speeds[0]),0.,0.,0.,1.,implicit_absorption=False))
    else:
        for z0,z1,c0,c1 in zip(depths[:-1],depths[1:],speeds[:-1],speeds[1:]):
            count=1 if c0==c1 else max(1,int(np.ceil((z1-z0)/controls.depth_step_m)))
            faces=np.linspace(z0,z1,count+1)
            if controls.profile_discretization=="cf4":
                samples=np.asarray([*s.source.depths,*s.run_grid.depths_m])
                faces=np.unique(np.concatenate((faces,samples[(samples>z0)&(samples<z1)])))
                a=(3-2*np.sqrt(3))/12;b=(3+2*np.sqrt(3))/12
                for lower,upper in zip(faces[:-1],faces[1:]):
                    width=upper-lower
                    points=lower+width*np.array([.5-np.sqrt(3)/6,.5+np.sqrt(3)/6])
                    speeds_at=c0+(c1-c0)*(points-z0)/(z1-z0)
                    inverse=1/speeds_at**2
                    effective=np.array([2*(b*inverse[0]+a*inverse[1]),2*(a*inverse[0]+b*inverse[1])])
                    if not np.isfinite(effective).all() or np.any(effective<=0):
                        raise ForwardCapabilityError("CF4 effective fluid potential is nonpositive; refine the profile cells")
                    for top,value in zip((lower,.5*(lower+upper)),1/np.sqrt(effective)):
                        layers.append(OasesLayer(float(top),float(value),0.,0.,0.,1.,implicit_absorption=False))
                continue
            centers=(faces[:-1]+faces[1:])/2
            values=c0+(c1-c0)*(centers-z0)/(z1-z0)
            maximum_speed_error=max(maximum_speed_error,abs(c1-c0)/(2*count))
            for top,value in zip(faces[:-1],values):
                layers.append(OasesLayer(float(top),float(value),0.,0.,0.,1.,implicit_absorption=False))
    b=s.environment.bottom
    layers.append(OasesLayer(b.depth,b.c_p,0.,b.attenuation_p or 0.,0.,b.density,implicit_absorption=False))
    lower=2*np.pi*s.frequency_hz/controls.maximum_phase_speed_mps
    upper=2*np.pi*s.frequency_hz/controls.minimum_phase_speed_mps
    spacing=(upper-lower)/(controls.samples-1)
    if spacing*max(s.run_grid.ranges_m)>=np.pi:
        raise ForwardCapabilityError("OAST spectral samples do not resolve the longest receiver range")
    taper_start=int((controls.samples-1)*(1-controls.taper_fraction))
    if controls.taper_fraction and lower+taper_start*spacing<=2*np.pi*s.frequency_hz/min(speeds):
        raise ForwardCapabilityError("OAST taper overlaps the water propagating band; lower minimum_phase_speed_mps")
    contour=controls.contour_offset_per_m if controls.contour_offset_per_m is not None else 2/max(s.run_grid.ranges_m)
    if contour*max(s.run_grid.ranges_m)>20:
        raise ForwardCapabilityError("OAST contour offset causes excessive range amplification; use a shallower contour")
    env=OastEnvironment("J",np.array([s.frequency_hz]),layers,s.source.depths[0],np.array(s.run_grid.depths_m),0.,
        controls.minimum_phase_speed_mps,controls.maximum_phase_speed_mps,np.array([controls.samples,0,taper_start]),
        np.array(s.run_grid.ranges_m),contour_offset_per_m=contour,radial_transform=controls.radial_transform,
        vertical_root_storage=controls.vertical_root_storage,reuse_depth_states=controls.reuse_depth_states,
        max_depth_state_cache_mib=controls.max_depth_state_cache_mib)
    env.depth_kernel=controls.depth_kernel;env.depth_kernel_threads=controls.depth_kernel_threads
    return env,{"samples":controls.samples,"fluid_cells":len(layers)-2,"depth_step_m":controls.depth_step_m,
        "ssp_discretization":"c-linear CF4 two-exponential effective fluid cells" if controls.profile_discretization=="cf4" else "c-linear midpoint isovelocity cells",
        "profile_discretization":controls.profile_discretization,
        "maximum_cell_speed_error_mps":float(maximum_speed_error) if controls.profile_discretization=="midpoint" else None,
        "implicit_water_absorption":False,"contour_offset_per_m":contour,
        "contour_policy":"explicit" if controls.contour_offset_per_m is not None else "fixed 2/max_range",
        "uniform_grid_min_k_per_m":float(lower),"maximum_k_per_m":float(upper),"k_step_per_m":float(spacing),
        "low_k_connector":controls.radial_transform=="bessel",
        "estimated_spectral_state_mib":estimate,
        "max_spectral_state_mib":controls.max_spectral_state_mib,
        "vertical_root_storage":controls.vertical_root_storage,
        "reuse_depth_states":controls.reuse_depth_states,
        "depth_kernel":controls.depth_kernel,"depth_kernel_threads":controls.depth_kernel_threads,
        "max_depth_state_cache_mib":controls.max_depth_state_cache_mib,
        "spectral_state_budget_scope":"retained vertical-root table or horizontal-square/current-layer vectors; excludes other work arrays and RSS",
        "taper_fraction":controls.taper_fraction,"radial_transform":controls.radial_transform}


def create_forward_model(model: str, *, provider: str = "native", field_output_controls=None, **controls) -> ForwardModel:
    """Construct a model with optional provider-neutral delivery limits."""
    from .field_resources import FieldOutputControls
    if field_output_controls is not None and not isinstance(field_output_controls,FieldOutputControls):
        raise TypeError("field_output_controls requires FieldOutputControls")
    model=_create_forward_model(model,provider=provider,**controls)
    return model if field_output_controls is None else model.set_field_output_controls(field_output_controls)


def _create_forward_model(model: str, *, provider: str = "native", **controls) -> ForwardModel:
    """Construct a canonical model; unknown controls raise TypeError."""
    name = model.lower()
    if provider not in MODEL_PROVIDERS.get(name, ()):
        raise ForwardCapabilityError(f"{name} has no canonical provider {provider!r}")
    if provider == "at":
        from .forward_at import ATKrakenForwardModel
        mode_output_controls = controls.pop("mode_output_controls", None) if name == "kraken" else None
        at_bin_path = controls.pop("at_bin_path", None)
        timeout_s = controls.pop("timeout_s", 300.)
        max_output_mib = controls.pop("max_output_mib", None if name == "bellhop3d" else 256.)
        solver = controls.pop("solver", None)
        if name == "bellhop3d":
            from .forward_at_bellhop3d import ATBellhop3DForwardModel
            from .schema import Bellhop3DConfig
            mode_addition = controls.pop("mode_addition", "coherent")
            max_external_runs = controls.pop("max_external_runs", 4096)
            ray_output_controls = controls.pop("ray_output_controls", None)
            arrival_controls = controls.pop("arrival_controls", None)
            source_batch_policy = controls.pop("source_batch_policy", "literal")
            if solver is None:
                solver = Bellhop3DConfig(**controls)
            elif controls:
                raise TypeError("An explicit Bellhop3DConfig cannot be mixed with numerical controls")
            return ATBellhop3DForwardModel(solver, mode_addition=mode_addition,
                at_bin_path=at_bin_path, timeout_s=timeout_s, max_output_mib=max_output_mib,
                max_external_runs=max_external_runs, source_batch_policy=source_batch_policy,
                ray_output_controls=ray_output_controls, arrival_controls=arrival_controls)
        if name == "bellhop":
            from .forward_at_bellhop import ATBellhopForwardModel
            query_controls = {k:controls.pop(k) for k in ("receiver_grid_policy", "max_external_runs", "max_guard_points","arrival_controls","arrival_grid_policy","ray_output_controls") if k in controls}
            if solver is not None:
                mode_addition = controls.pop("mode_addition", "coherent")
                if controls:
                    raise TypeError("An explicit BellhopConfig cannot be mixed with common numerical controls")
                return ATBellhopForwardModel(solver, mode_addition=mode_addition, at_bin_path=at_bin_path,
                    timeout_s=timeout_s, max_output_mib=max_output_mib, **query_controls)
            return ATBellhopForwardModel(controls=RayControls(**controls), at_bin_path=at_bin_path,
                timeout_s=timeout_s, max_output_mib=max_output_mib, **query_controls)
        if solver is not None:
            if controls:
                raise TypeError("An explicit KrakenConfig cannot be mixed with common numerical controls")
            return ATKrakenForwardModel(solver, at_bin_path=at_bin_path, timeout_s=timeout_s, max_output_mib=max_output_mib, mode_output_controls=mode_output_controls)
        return ATKrakenForwardModel(controls=KrakenControls(**controls), at_bin_path=at_bin_path, timeout_s=timeout_s, max_output_mib=max_output_mib, mode_output_controls=mode_output_controls)
    if name == "kraken" and "solver" in controls:
        from .forward_kraken import NativeKrakenForwardModel
        solver = controls.pop("solver")
        mode_output_controls = controls.pop("mode_output_controls", None)
        max_output_mib = controls.pop("max_output_mib", 256.)
        if controls:
            raise TypeError("An explicit KrakenConfig cannot be mixed with common numerical controls")
        return NativeKrakenForwardModel(solver, mode_output_controls=mode_output_controls, max_output_mib=max_output_mib)
    if name == "bellhop3d":
        from .schema import Bellhop3DConfig
        from .forward3d import NativeBellhop3DForwardModel
        mode_addition = controls.pop("mode_addition", "coherent")
        arrival_controls = controls.pop("arrival_controls", None)
        ray_output_controls = controls.pop("ray_output_controls", None)
        return NativeBellhop3DForwardModel(Bellhop3DConfig(**controls), mode_addition=mode_addition, arrival_controls=arrival_controls,ray_output_controls=ray_output_controls)
    if name not in CONTROL_TYPES:
        raise ForwardCapabilityError(f"{name} has no common-ocean compiler; consult MODEL_CATALOG")
    arrival_controls = controls.pop("arrival_controls", None)
    mode_output_controls = controls.pop("mode_output_controls", None)
    return OceanForwardModel(name, CONTROL_TYPES[name](**controls), arrival_controls=arrival_controls, mode_output_controls=mode_output_controls)
