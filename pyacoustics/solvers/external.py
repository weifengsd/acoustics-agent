import os
import subprocess
import shutil
import tempfile
import math
from copy import deepcopy
from pathlib import Path
from typing import Optional
from pyacoustics.schema import SimulationConfig

class ExternalSolver:
    """
    Base class for wrapping legacy Fortran-based acoustics solvers (AT).
    """
    def __init__(self, config: SimulationConfig, bin_path: Optional[str] = None, *, timeout_s: float | None = 300.):
        self.config = config
        self.bin_path = self._resolve_bin_path(bin_path)
        if timeout_s is not None and (isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0):
            raise ValueError("External solver timeout_s must be positive and finite, or None")
        self.timeout_s = None if timeout_s is None else float(timeout_s)
        
    def _resolve_bin_path(self, provided_path: Optional[str]) -> Path:
        """
        Determines the directory containing the legacy binaries.
        Priority: 
        1. provided_path argument
        2. AT_BIN_PATH environment variable
        3. Local 'at/bin' directory relative to the package
        """
        # 1. Check provided path
        if provided_path:
            p = Path(provided_path)
            if p.exists() and p.is_dir():
                return p
        
        # 2. Check environment variable
        env_path = os.environ.get("AT_BIN_PATH")
        if env_path:
            p = Path(env_path)
            if p.exists() and p.is_dir():
                return p
                
        # 3. Check default relative path (relative to pyacoustics package)
        # Assuming structure: /some/path/pyacoustics/solvers/external.py
        # Default 'at/bin' might be in the root of the project: /some/path/at/bin
        pkg_root = Path(__file__).parent.parent.parent.parent # Coding/acoustics-agent/
        default_path = pkg_root / "at" / "bin"
        if default_path.exists() and default_path.is_dir():
            return default_path
            
        return None

    def is_available(self, exe_name: str) -> bool:
        """Checks if a specific executable exists in the bin_path."""
        if not self.bin_path:
            return False
        
        # Check for both with and without .exe extension
        exe_path = self.bin_path / exe_name
        if exe_path.exists():
            return True
            
        exe_path_with_ext = self.bin_path / f"{exe_name}.exe"
        if exe_path_with_ext.exists():
            return True
            
        return shutil.which(exe_name, path=str(self.bin_path)) is not None

    def run_command(self, cmd_args: list[str], cwd: str, stdin_input: str = None):
        """Runs the external command and handles errors."""
        try:
            result = subprocess.run(
                cmd_args, 
                cwd=cwd,
                input=stdin_input,
                capture_output=True, 
                text=True, 
                check=False,  # We check manually to capture output on failure
                timeout=self.timeout_s,
            )
            if result.returncode != 0:
                error_msg = f"External solver failed (rc={result.returncode}): {result.stderr}\nOutput: {result.stdout}"
                raise RuntimeError(error_msg)
            return result.stdout
        except FileNotFoundError as e:
            raise RuntimeError(f"Executable not found: {cmd_args[0]}") from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"External solver {Path(cmd_args[0]).name} exceeded timeout_s={self.timeout_s}") from e

class BellhopExternal(ExternalSolver):
    """Wrapper for the legacy Bellhop ray tracing solver."""
    
    def run(self):
        """
        Executes legacy Bellhop binary. 
        Note: This is a hybrid implementation that handles both Ray Tracing (R) 
        and Coherent TL (C) based on common patterns.
        """
        if not self.is_available("bellhop"):
            raise RuntimeError(f"Legacy bellhop executable not found in {self.bin_path}. Please set AT_BIN_PATH.")
            
        from pyacoustics.solvers.external_io import generate_at_bellhop_env, read_at_shd, read_at_ray
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            env_file = tmp_path / "legacy_run.env"
            
            # 1. Generate Input File
            generate_at_bellhop_env(self.config, env_file)
            
            # 2. Run Bellhop (Ray mode first to get paths)
            exe_path = self.bin_path / "bellhop"
            if not exe_path.exists():
                exe_path = self.bin_path / "bellhop.exe"
                
            self.run_command([str(exe_path), "legacy_run"], cwd=str(tmp_path))
            
            # 3. Parse Ray Paths
            ray_file = tmp_path / "legacy_run.ray"
            ray_paths = []
            if ray_file.exists():
                ray_paths = read_at_ray(ray_file)
            
            # 4. If we need Coherent TL, run it again in 'C' mode
            # (In legacy Bellhop, the .env 'R/C/I' option determines the output)
            # To be efficient, if the user requested TL, we should have used 'C' in generate_at_bellhop_env.
            # Here we just return the ray paths for now as standard run() behavior.
            return ray_paths

class KrakenExternal(ExternalSolver):
    """Wrapper for the legacy Kraken normal mode solver."""

    @staticmethod
    def _needs_krakenc(config: SimulationConfig) -> bool:
        """Return True when the AT complex normal-mode solver is required."""
        environments = [config.environment, *(getattr(config.solver, "field_profile_environments", None) or [])]
        for environment in environments:
            if environment.absorption_model is not None:
                return True
            ssp_layers = getattr(environment.ssp, "data", []) or []
            if any((getattr(layer, "attenuation", None) or 0.0) > 0.0 for layer in ssp_layers):
                return True
            bottom = environment.bottom
            if ((getattr(bottom, "attenuation_p", None) or 0.0) > 0.0
                    or (getattr(bottom, "attenuation_s", None) or 0.0) > 0.0
                    or getattr(bottom, "reflection_table", None) is not None):
                return True
            surface = getattr(environment, "surface", None)
            if surface is not None and (getattr(surface, "reflection_table", None) is not None
                    or (getattr(surface, "attenuation_p", None) or 0.0) > 0.0
                    or (getattr(surface, "attenuation_s", None) or 0.0) > 0.0
                    or (surface.type == "acousto-elastic" and (getattr(surface, "c_s", None) or 0.0) > 0.0)):
                return True
        return False
    
    def run(self):
        """
        Executes legacy Kraken binary and then field binary to get TL.
        """
        solver=self.config.solver
        if solver.closed_complex_steps!=8 or solver.closed_complex_max_iterations!=20 or solver.closed_eigen_tolerance!=1e-10 or solver.closed_complex_detour!=0.:
            raise ValueError("AT does not consume native complex closed-depth controls")
        if getattr(self.config.solver, "closed_depth_modes", 0):
            raise ValueError("AT Field does not consume native closed_depth_modes")
        if self.config.solver.mode_interpolation!="linear":
            raise ValueError("AT Field does not consume native mode_interpolation")
        if getattr(self.config.solver, "radial_transform", "asymptotic") != "asymptotic":
            raise ValueError("AT Field does not implement native exact Hankel radial_transform")
        from pyacoustics.solvers.external_io import kraken_frequencies_hz
        frequencies = kraken_frequencies_hz(self.config)
        pattern = self.config.geometry.source.beam_pattern
        if pattern is not None and len(self.config.geometry.source.depths) > 1:
            results = []
            for depth in self.config.geometry.source.depths:
                single = deepcopy(self.config)
                single.geometry.source.depths = [depth]
                results.append(KrakenExternal(single, bin_path=str(self.bin_path) if self.bin_path else None, timeout_s=self.timeout_s).run())
            first = results[0]
            if not all(np.array_equal(r["frequencies_hz"], first["frequencies_hz"])
                       and np.array_equal(r["r_bins"], first["r_bins"])
                       and np.array_equal(r["z_bins"], first["z_bins"]) for r in results):
                raise RuntimeError("AT source pattern runs returned inconsistent frequencies or receiver grids")
            pressure = (np.concatenate([r["pressure_frequency_full"] for r in results], axis=1)
                        if all(r.get("pressure_frequency_full") is not None for r in results) else None)
            tl = np.stack([r["tl_grids_by_frequency"] for r in results], axis=1)
            return {**first, "tl_grid": tl[0], "tl_grids_by_frequency": tl,
                    "pressure_frequency_full": pressure,
                    "intensity_frequency_full": np.concatenate([r["intensity_frequency_full"] for r in results], axis=1)
                    if all(r.get("intensity_frequency_full") is not None for r in results) else None,
                    "source_depths_m": np.asarray(self.config.geometry.source.depths, dtype=float),
                    "source_results": tuple(results), "at_execution_strategy": "per-source-pattern-runs"}
        if len(frequencies) > 1 and (pattern is not None or len(getattr(self.config.solver, "field_profile_ranges_km", None) or []) > 1):
            results = []
            for frequency in frequencies:
                single = deepcopy(self.config)
                single.frequency = float(frequency)
                single.solver.frequencies_hz = None
                results.append(KrakenExternal(single, bin_path=str(self.bin_path) if self.bin_path else None, timeout_s=self.timeout_s).run())
            first = results[0]
            if not all(len(r["mode_sets_by_profile"]) == len(first["mode_sets_by_profile"])
                       and np.array_equal(r["r_bins"], first["r_bins"]) and np.array_equal(r["z_bins"], first["z_bins"])
                       for r in results):
                raise RuntimeError("AT frequency profile runs returned inconsistent receiver grids")
            profiles = tuple(tuple(r["mode_sets_by_profile"][index][0] for r in results)
                             for index in range(len(first["mode_sets_by_profile"])))
            from pyacoustics.solvers.kraken.tl_parity import _validate_at_frequency_identity
            actual = np.asarray([r["frequencies_hz"][0] for r in results])
            _validate_at_frequency_identity(self.config, actual, profiles)
            return {**first, "frequencies_hz": actual,
                    "tl_grids_by_frequency": np.stack([r["tl_grid"] for r in results]),
                    "pressure_frequency_full": np.concatenate([r["pressure_frequency_full"] for r in results], axis=0)
                    if all(r.get("pressure_frequency_full") is not None for r in results) else None,
                    "intensity_frequency_full": np.concatenate([r["intensity_frequency_full"] for r in results], axis=0)
                    if all(r.get("intensity_frequency_full") is not None for r in results) else None,
                    "mode_sets": profiles[0], "mode_sets_by_profile": profiles,
                    "at_execution_strategy": "per-frequency-pattern-runs" if pattern is not None else "per-frequency-profile-runs",
                    "frequency_results": tuple(results)}
        is_complex = self._needs_krakenc(self.config)
        exe_name = "krakenc" if is_complex else "kraken"
        if not self.is_available(exe_name):
            raise RuntimeError(f"Legacy {exe_name} executable not found in {self.bin_path}.")
        if not self.is_available("field"):
            raise RuntimeError(f"Legacy field executable not found in {self.bin_path}.")
            
        from pyacoustics.solvers.external_io import generate_at_kraken_env, generate_at_field_flp, read_at_shd
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            case_name = "legacy_run"
            env_file = tmp_path / f"{case_name}.env"
            flp_file = tmp_path / f"{case_name}.flp"
            
            # 1. Generate Input Files
            generate_at_kraken_env(self.config, env_file)
            generate_at_field_flp(self.config, flp_file)

            # 2. Run the solver whose physics matches this environment.
            exe_path = self.bin_path / exe_name
            if not exe_path.exists():
                exe_path = self.bin_path / f"{exe_name}.exe"

            # Pass case_name both as argv AND via stdin to maximize compatibility
            self.run_command(
                [str(exe_path), case_name], 
                cwd=str(tmp_path),
                stdin_input=f"{case_name}\n"
            )
            mod_file = tmp_path / f"{case_name}.mod"

            # 3. Run Field
            # field reads its input from the .flp file identified by the case name.
            # On many AT builds, field reads the case name from stdin (interactive mode).
            field_exe = self.bin_path / "field"
            if not field_exe.exists():
                field_exe = self.bin_path / "field.exe"
            # Pass case_name both as argv AND via stdin to maximize compatibility
            field_output = self.run_command(
                [str(field_exe), case_name],
                cwd=str(tmp_path),
                stdin_input=f"{case_name}\n"  # some AT builds expect stdin
            )
            
            # 4. Parse SHD
            shd_file = tmp_path / f"{case_name}.shd"
            if not shd_file.exists():
                # Read PRT file for detailed diagnostics
                prt_file = tmp_path / f"{case_name}.prt"
                prt_content = ""
                if prt_file.exists():
                    try:
                        prt_content = f"\nPRT Log Tail:\n{prt_file.read_text()[-2000:]}"
                    except: pass
                
                mod_file = tmp_path / f"{case_name}.mod"
                if not mod_file.exists():
                    raise RuntimeError(f"Legacy kraken run failed to generate .mod file. {prt_content}")
                raise RuntimeError(f"Legacy field run failed to generate .shd file. Check if .flp and .mod files are compatible.\nField Output: {field_output}{prt_content}")
                 
            from pyacoustics.solvers.external_io import (
                generate_at_kraken_env,
                generate_at_field_flp,
                read_at_mod_profiles,
                read_at_shd_full,
            )
            
            shade = read_at_shd_full(shd_file)
            pressure_full = shade.pressure_frequency_full[:, 0, 0, 0]
            pressure_by_frequency = pressure_full[:, 0] if pressure_full.shape[1] == 1 else pressure_full
            tl_grids_by_frequency = -20 * np.log10(np.abs(pressure_by_frequency) + 1e-20)

            # Also parse every frequency's modal table.
            mod_file = tmp_path / f"{case_name}.mod"
            profiles = read_at_mod_profiles(mod_file, frequency_precision="float64")
            mode_sets = profiles[0] if profiles else ()
            from pyacoustics.solvers.kraken.tl_parity import _validate_at_frequency_identity
            _validate_at_frequency_identity(self.config, shade.frequency_vector_hz, profiles)
            first_mode_set = mode_sets[0] if mode_sets else None
            option = str(self.config.solver.field_option or "RA").strip().strip("'\"").upper().ljust(4)
            incoherent = option[3] == "I"
            
            return {
                "tl_grid": tl_grids_by_frequency[0],
                "r_bins": shade.receiver_ranges_m,
                "z_bins": shade.receiver_depths_m,
                "modes": first_mode_set.modes if first_mode_set is not None else np.array([]),
                "z_bins_mod": first_mode_set.z_bins_m if first_mode_set is not None else np.array([]),
                "frequencies_hz": shade.frequency_vector_hz,
                "tl_grids_by_frequency": tl_grids_by_frequency,
                "mode_sets": mode_sets,
                "mode_sets_by_profile": profiles,
                "at_execution_strategy": "single-at-run",
                "pressure_frequency_full": None if incoherent else pressure_full,
                "intensity_frequency_full": abs(pressure_full)**2 if incoherent else None,
                "pressure_representation": "relative-modal-intensity" if incoherent else "coherent-complex-pressure",
                "pressure_axes": ("frequency", "source_depth", "receiver_depth", "range"),
                "phasor_convention": "exp(+i omega t)",
                "source_depths_m": shade.source_depths_m,
                "timeout_per_command_s": self.timeout_s,
                "source_pattern_reference_speed_mps": 1500. if pattern is not None else None,
            }

import numpy as np # Needed for log10
