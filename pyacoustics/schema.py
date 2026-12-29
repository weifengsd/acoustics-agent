from dataclasses import dataclass, field
from typing import List, Tuple, Literal, Optional, Union

# ==========================================
# Environment Models
# ==========================================

@dataclass
class SSPLayer:
    """Sound Speed Profile layer point"""
    depth: float
    c: float
    density: float = 1.0
    attenuation: float = 0.0

@dataclass
class SSPModel:
    """Sound Speed Profile definition"""
    data: List[SSPLayer]
    type: Literal["c-linear", "spline", "pchip", "n2-linear", "quad-2d", "analytic", "hexahedral-3d"] = "spline"
    ranges: Optional[List[float]] = None
    c_matrix: Optional[List[List[float]]] = None
    x: Optional[List[float]] = None
    y: Optional[List[float]] = None
    z: Optional[List[float]] = None
    c: Optional[List[List[List[float]]]] = None

@dataclass
class Bathymetry3DModel:
    """3D Grid Bathymetry (Depth as a function of X and Y)"""
    x: List[float]
    y: List[float]
    z: List[List[float]]
    interpolation: Literal["R", "C"] = "R"
    # Bellhop3D long-format bottom data: each grid node chooses a 1-based
    # acousto-elastic province described by (cp, cs, density, alpha_p, alpha_s).
    province_indices: Optional[List[List[int]]] = None
    province_properties: Optional[List[Tuple[float, float, float, float, float]]] = None
    # Bellhop3D ``G`` long-format bottom data. Each 1-based province index
    # selects a grain-size value in phi units instead of five geoacoustic values.
    province_grain_sizes: Optional[List[float]] = None

@dataclass
class BoundaryCondition:
    """Boundary condition (e.g., for bottom or surface)"""
    type: Literal["vacuum", "rigid", "acousto-elastic", "grain-size"]
    depth: Optional[float] = None
    c_p: Optional[float] = None
    c_s: Optional[float] = None
    density: Optional[float] = None
    attenuation_p: Optional[float] = 0.0
    attenuation_s: Optional[float] = 0.0
    grain_size_phi: Optional[float] = None
    rms_roughness_m: Optional[float] = 0.0
    bathymetry: Optional[List[Tuple[float, float]]] = None
    bathymetry_file: Optional[str] = None
    bathymetry_interpolation: Optional[Literal["L", "C"]] = None
    bathymetry_geoacoustics: Optional[List[Tuple[float, float, float, float, float]]] = None
    altimetry: Optional[List[Tuple[float, float]]] = None
    altimetry_file: Optional[str] = None
    altimetry_interpolation: Optional[Literal["L", "C"]] = None
    altimetry_geoacoustics: Optional[List[Tuple[float, float, float, float, float]]] = None
    reflection_table: Optional[List[Tuple[float, float, float]]] = None
    reflection_file: Optional[str] = None
    bathymetry_3d: Optional[Bathymetry3DModel] = None
    altimetry_3d: Optional[Bathymetry3DModel] = None

@dataclass
class EnvironmentModel:
    """Complete acoustic environment"""
    ssp: SSPModel
    bottom: BoundaryCondition
    surface: BoundaryCondition = field(default_factory=lambda: BoundaryCondition(type="vacuum", depth=0.0))
    attenuation_units: Literal["N", "F", "M", "W", "Q", "L"] = "W"
    absorption_model: Optional[Literal["thorp", "francois-garrison"]] = None
    absorption_temperature_c: float = 20.0
    absorption_salinity_psu: float = 35.0
    absorption_ph: float = 8.0
    absorption_depth_m: float = 0.0

# ==========================================
# Geometry Models
# ==========================================

@dataclass
class SourceModel:
    depths: List[float]
    x: Optional[List[float]] = None
    y: Optional[List[float]] = None
    # (launch or grazing angle in degrees, relative pressure level in dB).
    beam_pattern: Optional[List[Tuple[float, float]]] = None

@dataclass
class ReceiverModel:
    ranges: List[float]
    depths: List[float]
    bearings_deg: Optional[List[float]] = None

@dataclass
class GeometryModel:
    """Simulation geometry (Source & Receivers)"""
    source: SourceModel
    receivers: ReceiverModel

# ==========================================
# Solver & Config Models
# ==========================================

@dataclass
class BellhopConfig:
    """Bellhop specific solver configurations"""
    angles: Tuple[float, float]
    num_beams: int = 0
    step_size: float = 0.0
    beam_type: Literal[
        "default",
        "geometric_hat",
        "geometric_gaussian",
        "simple_gaussian",
        "geometric_hat_ray_centered",
        "geometric_gaussian_ray_centered",
        "cerveny_cartesian",
        "cerveny_ray_centered",
    ] = "default"
    # AT Cerveny (paraxial) beam controls.  These fields are used only for
    # ``cerveny_cartesian`` and ``cerveny_ray_centered`` beam types.
    cerveny_width: Literal["F", "M", "W"] = "M"
    cerveny_curvature: Literal["D", "S", "Z"] = "S"
    cerveny_epsilon_multiplier: float = 1.0
    cerveny_loop_range_km: float = 25.0
    cerveny_num_images: int = 1
    cerveny_beam_window: int = 5
    cerveny_component: Literal["P", "V", "H"] = "P"
    beam_displacement: Literal["none", "seongil"] = "none"
    source_type: Literal["point", "line"] = "point"
    receiver_grid: Literal["rectilinear", "irregular"] = "rectilinear"
    type: str = "bellhop"
    # Native 2D beam NumPy state/work arrays only; not an AT option or RSS cap.
    max_beam_state_mib: float = 4096.0
    beam_batch_size: int = 0

@dataclass
class KrakenConfig:
    """Kraken normal modes specific solver configurations"""
    phase_speed_limits: Tuple[float, float] = (0.0, 1e6)
    frequencies_hz: Optional[List[float]] = None
    mesh_multiplier: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    n_mesh_points: int = 2000
    max_modes: int = 9999
    acoustic_media_model: Literal["auto", "single"] = "auto"
    field_option: str = "RA"
    field_profile_ranges_km: Optional[List[float]] = None
    # Independent range profiles used by AT Field's adiabatic mode march.
    # The first entry applies at ``field_profile_ranges_km[0]`` (which must
    # be 0 km); later entries take effect at their matching profile ranges.
    field_profile_environments: Optional[List[EnvironmentModel]] = None
    field_receiver_range_offsets_m: Optional[List[float]] = None
    field_receiver_thetas_deg: Optional[List[float]] = None
    field_node_x_km: Optional[List[float]] = None
    field_node_y_km: Optional[List[float]] = None
    field_node_env_files: Optional[List[str]] = None
    field_elements: Optional[List[Tuple[int, int, int]]] = None
    field_alpha_scan: Optional[Tuple[float, float, int]] = None
    field_step: Optional[Tuple[float, int]] = None
    field_epmult: Optional[float] = None
    type: str = "normal_modes"
    single_mesh_accuracy: Literal["auto", "finite-difference", "defect-corrected"] = "auto"
    # Native RI point-source synthesis; not an AT ENV/Field option.
    radial_transform: Literal["asymptotic", "hankel"] = "asymptotic"
    # Native closed-fluid field reconstruction; modal tables are unchanged.
    mode_interpolation: Literal["linear", "ode-cubic"] = "linear"
    # Native closed fluid depth-spectrum prefix, including evanescent modes.
    # Zero preserves the phase-speed-selected original Kraken controller.
    closed_depth_modes: int = 0
    closed_complex_steps: int = 8
    closed_eigen_tolerance: float = 1e-10
    closed_complex_max_iterations: int = 20
    closed_complex_detour: float = 0.

@dataclass
class Bellhop3DConfig:
    """Bellhop3D solver configuration; step and box dimensions use meters."""
    elevation_angles: Tuple[float, float]
    azimuth_angles: Tuple[float, float]
    num_elevation_beams: int = 0
    num_azimuth_beams: int = 0
    receiver_bearings: Optional[List[float]] = None
    step_size: float = 0.0
    box_x: Optional[float] = None
    box_y: Optional[float] = None
    box_z: Optional[float] = None
    type: str = "bellhop3d"
    max_output_mib: float = 512.0

@dataclass
class SimulationConfig:
    """Root simulation configuration model"""
    project: str
    frequency: float
    environment: EnvironmentModel
    geometry: GeometryModel
    solver: Union[BellhopConfig, KrakenConfig, Bellhop3DConfig]
