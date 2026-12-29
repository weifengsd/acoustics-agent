"""Native RI Kraken provider with explicit numerical controls and physical scene."""
from copy import deepcopy
from dataclasses import asdict
from time import perf_counter

import numpy as np

from .forward import ForwardModel,ForwardResult,ForwardOutput,ForwardCapabilityError
from .forward_modes import ModeGrid,ModeProfile,ModeOutputControls,modal_array_bytes
from .kraken_scene import validate_kraken_ri_scene
from .schema import KrakenConfig,SimulationConfig,GeometryModel


class NativeKrakenForwardModel(ForwardModel):
    """Explicit single-profile RI provider; no AT executable or file binding."""
    model_id="native-kraken"

    def __init__(self, solver, *, mode_output_controls=None, max_output_mib=256.):
        if not isinstance(solver,KrakenConfig): raise TypeError("NativeKrakenForwardModel requires KrakenConfig")
        self._solver=deepcopy(solver)
        self._mode_output_controls=mode_output_controls if mode_output_controls is not None else ModeOutputControls()
        if not isinstance(self._mode_output_controls,ModeOutputControls): raise TypeError("mode_output_controls requires ModeOutputControls")
        if isinstance(max_output_mib,(bool,np.bool_)) or not np.isfinite(max_output_mib) or max_output_mib<=0:
            raise ValueError("max_output_mib must be finite and positive")
        self.max_output_mib=float(max_output_mib)
        self._validate_controls()

    def _validate_controls(self):
        from .solvers.kraken import _validate_native_field_config
        solver=self._solver;_validate_native_field_config(solver)
        if solver.type!="normal_modes": raise ForwardCapabilityError("Native RI Kraken requires normal_modes controls")
        option=str(solver.field_option or "RA").strip().strip("'\"").upper().ljust(4)
        if option[0]!="R" or option[1] not in {" ","A"} or option[2] not in {" ","*"} or option[3] not in {" ","C","I"}:
            raise ForwardCapabilityError("Native standard Kraken requires single-profile cylindrical R/RA fields")
        for key in ("field_profile_ranges_km","field_profile_environments","field_receiver_range_offsets_m","field_receiver_thetas_deg",
                    "field_node_x_km","field_node_y_km","field_node_env_files","field_elements","field_alpha_scan","field_step","field_epmult"):
            if getattr(solver,key) is not None: raise ForwardCapabilityError(f"Native standard RI Kraken does not consume {key}; use raw workflows")
        for key,minimum in (("n_mesh_points",2),("max_modes",1)):
            value=getattr(solver,key)
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        mults=solver.mesh_multiplier
        if not mults or any(isinstance(m,(bool,np.bool_)) or not isinstance(m,(int,np.integer)) or m<1 for m in mults) or np.any(np.diff(mults)<=0):
            raise ValueError("mesh_multiplier must be positive increasing integers")
        if solver.acoustic_media_model not in {"auto","single"}:raise ValueError("Invalid acoustic_media_model")
        bounds=np.asarray(solver.phase_speed_limits,dtype=float)
        if solver.closed_depth_modes:
            if tuple(bounds)!=(0.,1e6):raise ValueError("Closed rank selection requires default phase_speed_limits")
            if solver.closed_depth_modes>solver.n_mesh_points+1:raise ValueError("closed_depth_modes exceeds the base grid capacity")
        elif bounds.shape!=(2,) or not np.isfinite(bounds).all() or not 0<bounds[0]<bounds[1]:
            raise ValueError("Native standard open Kraken requires explicit positive ordered phase_speed_limits")

    @property
    def capabilities(self):
        option=str(self._solver.field_option or "RA").strip().strip("'\"").upper().ljust(4)
        outputs={ForwardOutput.MODES,ForwardOutput.INTENSITY,ForwardOutput.TL}
        if option[3]!="I":outputs.update({ForwardOutput.PRESSURE,ForwardOutput.TRANSFER_FUNCTION})
        return frozenset(outputs)

    def run(self,scenario,request):
        from .models import scenario_fingerprint
        from .solvers.kraken import PyKraken
        from .solvers.kraken.field import compute_field
        if not self.supports(request):raise ForwardCapabilityError("Native Kraken cannot supply coherent pressure from an incoherent modal sum")
        self._validate_controls()
        scenario=deepcopy(scenario)
        validate_kraken_ri_scene(scenario,provider_label="Native Kraken")
        if scenario.environment.bottom.rms_roughness_m not in (None,0.):
            raise ForwardCapabilityError("Native RI Kraken does not consume bottom roughness")
        option=str(self._solver.field_option or "RA").strip().strip("'\"").upper().ljust(4)
        if option[2]=="*" and scenario.source.beam_pattern is None:
            raise ValueError("Native Field source pattern option requires SourceModel.beam_pattern")
        if self._solver.frequencies_hz is not None and tuple(self._solver.frequencies_hz)!=scenario.frequency_grid_hz:
            raise ValueError("Native numerical controls and canonical frequencies disagree")
        fields_requested=bool(request.outputs-{ForwardOutput.MODES});modes_requested=ForwardOutput.MODES in request.outputs
        cells=len(scenario.frequency_grid_hz)*len(scenario.source.depths)*len(scenario.run_grid.depths_m)*len(scenario.run_grid.ranges_m)
        estimate=cells*96/(1024**2)
        if fields_requested and estimate>self.max_output_mib:raise ForwardCapabilityError("Native field tensor estimate exceeds max_output_mib")
        modal_bytes=8*(len(scenario.frequency_grid_hz)+1)
        if modes_requested and self._solver.closed_depth_modes:
            count=min(self._solver.closed_depth_modes,self._solver.max_modes)
            points=self._solver.n_mesh_points*max(self._solver.mesh_multiplier)+1
            self._mode_output_controls.admit(modal_bytes+len(scenario.frequency_grid_hz)*modal_array_bytes(count,points))
        start=perf_counter();fields=[];profiles=[];details=[]
        coherent=ForwardOutput.PRESSURE in self.capabilities
        for frequency in scenario.frequency_grid_hz:
            solver=deepcopy(self._solver);solver.frequencies_hz=None
            config=SimulationConfig(scenario.name,float(frequency),deepcopy(scenario.environment),
                GeometryModel(deepcopy(scenario.source),deepcopy(scenario.receivers)),solver)
            engine=PyKraken(config);raw=engine.run_normal_modes(include_field=False)
            available=len(raw["wavenumbers"]);count=min(available,solver.max_modes)
            if count==0:raise RuntimeError(f"Native Kraken found no modes at {frequency} Hz")
            if fields_requested:
                if raw.get("closed_spectrum",{}).get("analytic_cutoff_mode_indices"):
                    raise ValueError("Uniform lossless closed waveguide has a singular analytic cutoff pole; field output is undefined")
                one=[]
                for source in scenario.source.depths:
                    value=compute_field(raw["modes"][:count],raw["complex_roots"][:count],raw["z_bins_mod"],
                        np.asarray(scenario.run_grid.ranges_m),float(source),np.asarray(scenario.run_grid.depths_m),
                        field_option=solver.field_option,source_beam_pattern=scenario.source.beam_pattern,frequency_hz=float(frequency),
                        source_sound_speed_mps=float(engine.water.sample(float(source)).real),mode_metadata=raw["mode_metadata"],
                        radial_transform=solver.radial_transform,return_pressure=coherent,return_intensity=not coherent,
                        mode_interpolation=solver.mode_interpolation,sampling_context=raw.get("field_sampling_context"))
                    if not np.isfinite(value).all():raise FloatingPointError("Native Kraken returned a nonfinite field")
                    one.append(value)
                fields.append(one)
            if modes_requested:
                modal_bytes+=modal_array_bytes(count,len(raw["z_bins_mod"]));self._mode_output_controls.admit(modal_bytes)
                p=ModeProfile(float(frequency),np.array(raw["z_bins_mod"],float,copy=True),np.array(raw["wavenumbers"][:count],complex,copy=True),
                    np.array(raw["modes"][:count],complex,copy=True),available,solver.max_modes,
                    "native Kraken pressure normalization; density in g/cm^3; closed modes use depth mass; no fitted scale or phase",
                    tuple(raw["group_speeds"][:count]),tuple(raw["group_velocity_status"][:count]),raw["group_velocity_definition"],
                    metadata={"solver_mode_metadata":deepcopy(raw["mode_metadata"]),"closed_spectrum":deepcopy(raw.get("closed_spectrum")),
                              "profile_kind":"range-independent","spatial_accuracy_method":raw["spatial_accuracy_method"]}).validate()
                profiles.append((p,))
            details.append({"frequency_hz":float(frequency),"mode_count":count,"available_mode_count":available,
                "radial_transform":solver.radial_transform,"spatial_accuracy_method":raw["spatial_accuracy_method"],
                "mode_interpolation":solver.mode_interpolation if fields_requested else "field-not-requested",
                "closed_spectrum":raw.get("closed_spectrum"),"internal_field_computed":raw["field_computed"]})
        values=np.asarray(fields,dtype=complex if coherent else float) if fields_requested else None
        pressure=values if coherent else None
        intensity=(abs(values)**2 if coherent else values) if fields_requested else None
        magnitude=(abs(values) if coherent else np.sqrt(values)) if fields_requested else None
        tl=-20*np.log10(np.maximum(magnitude,1e-15)) if fields_requested else None
        modes=ModeGrid(np.array(scenario.frequency_grid_hz),np.array([0.]),tuple(profiles)).validate() if modes_requested else None
        return ForwardResult(model_id=self.model_id,frequency_hz=scenario.frequency_hz,frequencies_hz=np.array(scenario.frequency_grid_hz),
            source_depths_m=np.array(scenario.source.depths),receiver_depths_m=np.array(scenario.run_grid.depths_m),ranges_m=np.array(scenario.run_grid.ranges_m),
            field_axes=("frequency","source_depth","receiver_depth","range"),modes=modes,
            pressure=pressure if ForwardOutput.PRESSURE in request.outputs else None,
            transfer_function=pressure.copy() if ForwardOutput.TRANSFER_FUNCTION in request.outputs else None,
            transmission_loss_db=tl if ForwardOutput.TL in request.outputs else None,intensity=intensity if ForwardOutput.INTENSITY in request.outputs else None,
            diagnostics={"provider":"native","runs":details,"phase_convention":"exp(-i omega t)" if coherent else None,
                "pressure_reference":"native Kraken unit-source response; no fitted amplitude scaling",
                "intensity_definition":"coherent-magnitude-squared" if coherent else "incoherent-modal-sum",
                "intensity_reference":"squared unit-source response, not W/m^2","pressure_floor":1e-15,
                "floor_count":int(np.sum(magnitude<1e-15)) if fields_requested else 0,
                "estimated_field_tensor_mib":estimate if fields_requested else 0.,"modal_array_bytes":modes.array_bytes if modes is not None else None,
                "budget_scope":"delivered field/modal arrays; excludes solver work arrays, Python objects and RSS"},
            provenance={"interface_version":"native-ri-kraken-1","execution_mode":"native","scenario_sha256":scenario_fingerprint(scenario),
                "controls":asdict(self._solver),"mode_output_controls":asdict(self._mode_output_controls),"runtime_s":perf_counter()-start}).validate(request)
