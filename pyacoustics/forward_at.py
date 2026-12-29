"""Canonical field provider over external AT Kraken/KRAKENC and Field."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from importlib import resources
from pathlib import Path
from time import perf_counter

import numpy as np

from .forward import ForwardModel, ForwardOutput, ForwardResult, ForwardCapabilityError
from .schema import GeometryModel, KrakenConfig, ReceiverModel, SimulationConfig


class ATKrakenForwardModel(ForwardModel):
    """Model-neutral scenes, explicit RI point-source AT numerical controls."""

    model_id = "at-kraken"

    def __init__(self, solver=None, *, controls=None, at_bin_path=None, timeout_s=300., max_output_mib=256., mode_output_controls=None):
        from .models import OceanForwardModel, KrakenControls
        if solver is not None and controls is not None:
            raise TypeError("Choose KrakenConfig or common KrakenControls, not both")
        if solver is not None and not isinstance(solver, KrakenConfig):
            raise TypeError("ATKrakenForwardModel requires KrakenConfig")
        self._solver = deepcopy(solver)
        self._common = None if solver is not None else OceanForwardModel("kraken", controls or KrakenControls())
        from .forward_modes import ModeOutputControls
        self._mode_output_controls = mode_output_controls if mode_output_controls is not None else ModeOutputControls()
        if not isinstance(self._mode_output_controls, ModeOutputControls):
            raise TypeError("mode_output_controls requires ModeOutputControls")
        self.at_bin_path = at_bin_path
        if timeout_s is not None and (isinstance(timeout_s, bool) or not np.isfinite(timeout_s) or timeout_s <= 0):
            raise ValueError("timeout_s must be positive and finite, or None")
        if isinstance(max_output_mib, bool) or not np.isfinite(max_output_mib) or max_output_mib <= 0:
            raise ValueError("max_output_mib must be positive and finite")
        self.timeout_s = timeout_s
        self.max_output_mib = float(max_output_mib)
        if solver is not None:
            self._validate_controls(solver)

    @staticmethod
    def _validate_controls(solver):
        if solver.closed_complex_steps!=8 or solver.closed_complex_max_iterations!=20 or solver.closed_eigen_tolerance!=1e-10 or solver.closed_complex_detour!=0.:
            raise ForwardCapabilityError("AT does not consume native complex closed-depth controls")
        if solver.closed_depth_modes:
            raise ForwardCapabilityError("AT Field does not consume native closed_depth_modes")
        if solver.mode_interpolation!="linear":
            raise ForwardCapabilityError("AT Field does not consume native mode_interpolation")
        if solver.radial_transform != "asymptotic":
            raise ForwardCapabilityError("AT Field does not implement native exact Hankel radial_transform")
        option = str(solver.field_option or "RA").strip().strip("'\"").upper().ljust(4)
        if solver.type != "normal_modes" or option[0] != "R" or option[1] not in {" ", "A"}:
            raise ForwardCapabilityError("Standard AT Kraken supports RI cylindrical point-source fields")
        if option[2] not in {" ", "O", "*"} or option[3] not in {" ", "C", "I"}:
            raise ForwardCapabilityError("Unsupported AT Field output option")
        if solver.mesh_multiplier != [1, 2, 4, 8, 16] or solver.single_mesh_accuracy != "auto":
            raise ForwardCapabilityError("AT controls do not consume native mesh_multiplier or single_mesh_accuracy overrides")
        if (not isinstance(solver.n_mesh_points, (int, np.integer)) or isinstance(solver.n_mesh_points, (bool, np.bool_))
                or solver.n_mesh_points < 0 or not isinstance(solver.max_modes, (int, np.integer))
                or isinstance(solver.max_modes, (bool, np.bool_)) or solver.max_modes < 1):
            raise ValueError("AT mesh count must be a non-negative integer; max_modes must be positive")
        for key in ("field_profile_ranges_km", "field_profile_environments", "field_node_x_km", "field_node_y_km",
                    "field_node_env_files", "field_elements", "field_receiver_thetas_deg", "field_alpha_scan", "field_step", "field_epmult"):
            if getattr(solver, key) is not None:
                raise ForwardCapabilityError(f"Standard RI AT provider does not consume {key}; use the raw adapter")
        if solver.field_receiver_range_offsets_m is not None:
            raise ForwardCapabilityError("Receiver tilt requires an explicit canonical geometry contract")
        bounds = np.asarray(solver.phase_speed_limits, dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]:
            raise ValueError("Standard AT phase_speed_limits must be explicit, finite, positive and ordered")

    @property
    def capabilities(self):
        option = "RA" if self._solver is None else str(self._solver.field_option).strip().strip("'\"").upper().ljust(4)
        if option[3:4] == "I":
            return frozenset({ForwardOutput.TL, ForwardOutput.INTENSITY, ForwardOutput.MODES})
        return frozenset({ForwardOutput.PRESSURE, ForwardOutput.TRANSFER_FUNCTION, ForwardOutput.TL, ForwardOutput.MODES})

    @staticmethod
    def _validate_scene(scene, *, allow_surface_depths=False):
        from .kraken_scene import validate_kraken_ri_scene
        validate_kraken_ri_scene(scene, allow_surface_depths=allow_surface_depths)

    def run(self, scenario, request):
        from .models import _validate, compile_kraken_scenario, scenario_fingerprint, input_fingerprint
        from .solvers.external import ExternalSolver, KrakenExternal
        from .solvers.kraken.tl_parity import run_at_tl_grid, _with_mode_diagnostics_grid
        if not self.supports(request):
            raise ForwardCapabilityError(f"{self.model_id} cannot supply {sorted(o.value for o in request.outputs)}")
        has_modes = ForwardOutput.MODES in request.outputs
        has_field = bool(request.outputs.difference({ForwardOutput.MODES}))
        scenario = deepcopy(scenario)
        self._validate_scene(scenario)
        if self._common is not None:
            _validate(scenario)
            config = compile_kraken_scenario(scenario, self._common.controls)
            config.solver.mesh_multiplier = [1, 2, 4, 8, 16]
        else:
            config = SimulationConfig(scenario.name, scenario.frequency_hz, deepcopy(scenario.environment),
                       GeometryModel(deepcopy(scenario.source), deepcopy(scenario.receivers)), deepcopy(self._solver))
            if config.solver.frequencies_hz is not None and tuple(config.solver.frequencies_hz) != scenario.frequency_grid_hz:
                raise ValueError("AT numerical controls and canonical frequency axes disagree")
        config.solver.frequencies_hz = list(scenario.frequency_grid_hz) if len(scenario.frequency_grid_hz) > 1 else None
        self._validate_controls(config.solver)
        requested_hash = scenario_fingerprint(scenario)
        cells = len(scenario.frequency_grid_hz)*len(scenario.source.depths)*len(scenario.run_grid.depths_m)*len(scenario.run_grid.ranges_m)
        estimate = cells*96/(1024**2)
        if has_field and estimate > self.max_output_mib:
            raise ForwardCapabilityError("AT field tensor estimate exceeds max_output_mib before external execution")
        ranges, r_inverse = np.unique(scenario.run_grid.ranges_m, return_inverse=True)
        executed_sources = np.asarray(scenario.source.depths, dtype=np.float32).astype(float)
        executed_depths = np.asarray(scenario.run_grid.depths_m, dtype=np.float32).astype(float)
        if not np.isfinite(executed_sources).all() or not np.isfinite(executed_depths).all():
            raise ValueError("AT depth coordinates overflow its float32 position representation")
        bottom = scenario.environment.bottom.depth
        if not np.all((executed_sources > 0) & (executed_sources < bottom)) or not np.all((executed_depths > 0) & (executed_depths < bottom)):
            raise ValueError("Requested depths round onto or outside the boundary at AT float32 precision")
        depths, z_inverse = np.unique(executed_depths, return_inverse=True)
        config.geometry.source.depths = executed_sources.tolist()
        config.geometry.receivers = ReceiverModel(ranges.tolist(), depths.tolist())
        modal_plan = None
        if has_modes:
            from .forward_modes import modal_array_bytes
            table_depth_count = len(_with_mode_diagnostics_grid(config, ranges, literal_receiver_grid=True).geometry.receivers.depths)
            modal_plan = 8*(len(scenario.frequency_grid_hz)+1) + len(scenario.frequency_grid_hz)*modal_array_bytes(config.solver.max_modes, table_depth_count)
            self._mode_output_controls.admit(modal_plan)
        execution_hash = input_fingerprint(asdict(config))
        runner = ExternalSolver(config, bin_path=self.at_bin_path, timeout_s=self.timeout_s)
        names = ["krakenc" if KrakenExternal._needs_krakenc(config) else "kraken"] + (["field"] if has_field else [])
        binaries = {}
        for name in names:
            if not runner.is_available(name):
                raise RuntimeError(f"AT provider requires {name} in the configured binary directory")
            path = runner.bin_path/name
            if not path.exists(): path = path.with_suffix(".exe")
            binaries[name] = {"path": str(path.resolve()), "sha256": sha256(path.read_bytes()).hexdigest()}
        source_paths = ["forward.py", "models.py", "forward_at.py", "kraken_scene.py", "schema.py", "solvers/external.py",
                        "solvers/external_io.py", "solvers/source_pattern.py", "solvers/kraken/tl_parity.py"]
        source_hashes = {path: sha256(resources.files("pyacoustics").joinpath(path).read_bytes()).hexdigest() for path in source_paths}
        start = perf_counter()
        raw = run_at_tl_grid(config, ranges, depths, at_bin_path=runner.bin_path,
                             at_timeout_s=self.timeout_s, literal_receiver_grid=True, modes_only=not has_field,
                             require_converged_modes=True)
        if not np.array_equal(raw.source_depths_m, executed_sources) or not np.array_equal(raw.frequency_vector_hz, scenario.frequency_grid_hz):
            raise RuntimeError("AT provider source or frequency identities changed")
        pressure = intensity = magnitude = tl = None
        incoherent = ForwardOutput.INTENSITY in self.capabilities
        if has_field:
            expected = (len(scenario.frequency_grid_hz), len(scenario.source.depths), len(depths), len(ranges))
            values = np.asarray(raw.intensity_by_frequency if incoherent else raw.pressure_by_frequency)
            if values.shape != expected or not np.isfinite(values).all():
                raise RuntimeError("AT provider returned incomplete or nonfinite canonical fields")
            values = values[:, :, z_inverse, :][:, :, :, r_inverse]
            pressure = None if incoherent else np.conj(values).astype(np.complex128)
            intensity = values.astype(float) if incoherent else None
            magnitude = np.sqrt(intensity) if incoherent else abs(pressure)
            tl = -20*np.log10(np.maximum(magnitude, 1e-15))
        modes = None
        if has_modes:
            from .forward_modes import ModeGrid, ModeProfile, modal_array_bytes
            profiles = raw.mode_data_by_profile
            if len(profiles) != 1 or len(profiles[0]) != len(scenario.frequency_grid_hz):
                raise RuntimeError("AT RI modes require one environmental profile at every frequency")
            modal_bytes = 8*(len(scenario.frequency_grid_hz)+1)
            rows = []
            for frequency, item in zip(scenario.frequency_grid_hz, profiles[0]):
                if item.frequency_hz != frequency:
                    raise RuntimeError("AT modal frequency identity differs from requested axis")
                available = len(item.wavenumbers_1pm)
                count = min(available, config.solver.max_modes)
                modal_bytes += modal_array_bytes(count, len(item.z_bins_m))
                self._mode_output_controls.admit(modal_bytes)
                profile = ModeProfile(float(frequency), np.array(item.z_bins_m, dtype=float, copy=True),
                    np.conj(item.wavenumbers_1pm[:count]).astype(complex), np.conj(item.modes[:count]).astype(complex),
                    available, config.solver.max_modes,
                    "AT MOD solver-normalized pressure eigenfunctions; density in g/cm^3; conjugated, no fitted scale or phase",
                    metadata={"profile_kind":"range-independent", "table_scope":"AT source/receiver diagnostic depth table",
                              "original_phase_convention": raw.phasor_convention,
                              "group_velocity_unavailable_reason":"MOD parser does not provide group diagnostics"}).validate()
                rows.append((profile,))
            modes = ModeGrid(np.array(scenario.frequency_grid_hz), np.array([0.]), tuple(rows)).validate()
        if any(sha256(Path(item["path"]).read_bytes()).hexdigest() != item["sha256"] for item in binaries.values()):
            raise RuntimeError("AT executable changed during the canonical run")
        if any(sha256(resources.files("pyacoustics").joinpath(path).read_bytes()).hexdigest() != expected_hash
               for path, expected_hash in source_hashes.items()):
            raise RuntimeError("AT provider source files changed during the canonical run")
        return ForwardResult(model_id=self.model_id, frequency_hz=scenario.frequency_hz,
            source_depths_m=executed_sources, receiver_depths_m=executed_depths,
            ranges_m=np.asarray(scenario.run_grid.ranges_m), frequencies_hz=np.asarray(scenario.frequency_grid_hz),
            field_axes=("frequency", "source_depth", "receiver_depth", "range"),
            pressure=pressure if ForwardOutput.PRESSURE in request.outputs else None,
            transfer_function=pressure.copy() if ForwardOutput.TRANSFER_FUNCTION in request.outputs else None,
            transmission_loss_db=tl if ForwardOutput.TL in request.outputs else None,
            intensity=intensity if ForwardOutput.INTENSITY in request.outputs else None, modes=modes,
            diagnostics={"provider": "at", "phase_convention": None if incoherent else "exp(-i omega t)",
                "original_phase_convention": raw.phasor_convention, "pressure_reference": "AT Field unit-source response; no fitted scaling",
                "intensity_reference": "squared AT unit-source response, not W/m^2" if incoherent else None,
                "pressure_floor": 1e-15, "floor_count": int((magnitude < 1e-15).sum()) if has_field else 0,
                "execution_strategy": raw.execution_strategy, "literal_receiver_grid": True,
                "mesh_policy": "AT internal adaptive [1,2,4,8,16], not native Richardson controls",
                "source_pattern_reference_speed_mps": 1500. if scenario.source.beam_pattern is not None else None,
                "modal_estimated_array_bytes":modal_plan,
                "modal_array_bytes":modes.array_bytes if modes is not None else None,
                "modal_possibly_truncated":[p.possibly_truncated for row in modes.profiles for p in row] if modes is not None else [],
                "modal_budget_scope":"delivered modal arrays; excludes MOD parsing, external process RSS and Python object overhead" if has_modes else None,
                "estimated_tensor_mib": estimate if has_field else 0., "max_output_mib": self.max_output_mib,
                "budget_scope": "field tensors; excludes modal vectors, external process RSS and total batch duration"},
            provenance={"adapter": type(self).__name__, "interface_version": "at-fields-modes-1", "execution_mode": "external-at",
                "scenario_sha256": requested_hash, "execution_input_sha256": execution_hash, "controls": asdict(config.solver),
                "mode_output_controls":asdict(self._mode_output_controls) if has_modes else None,
                "executed_source_depths_m": executed_sources.tolist(), "executed_receiver_depths_m": executed_depths.tolist(),
                "requested_source_depths_m": list(scenario.source.depths), "requested_receiver_depths_m": list(scenario.run_grid.depths_m),
                "depth_coordinate_precision": "AT float32; returned axes label executed positions",
                "binaries": binaries, "source_sha256": source_hashes, "timeout_per_command_s": self.timeout_s,
                "runtime_s": perf_counter()-start}).validate(request)
