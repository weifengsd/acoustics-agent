import yaml
import typing
from pathlib import Path
from typing import Any, Type, TypeVar, List, Tuple, get_type_hints, get_args, get_origin
from pyacoustics.schema import (
    SimulationConfig, EnvironmentModel, GeometryModel, 
    SourceModel, ReceiverModel, BellhopConfig, KrakenConfig, SSPModel, SSPLayer, BoundaryCondition
)

T = TypeVar("T")

def from_dict(cls: Type[T], data: Any) -> T:
    """
    Recursively instantiates a dataclass from a dictionary.
    Handles nested dataclasses and lists of dataclasses.
    """
    if data is None:
        return None
        
    # If the class is not a dataclass or data is not a dict, return as is
    if not hasattr(cls, "__dataclass_fields__") or not isinstance(data, dict):
        return data

    type_hints = get_type_hints(cls)
    kwargs = {}

    unknown_fields = sorted(set(data) - set(type_hints))
    if unknown_fields:
        names = ", ".join(unknown_fields)
        raise ValueError(f"Unknown field(s) for {cls.__name__}: {names}")
    
    for field_name, field_value in data.items():
        field_type = type_hints[field_name]
        origin = get_origin(field_type)
        args = get_args(field_type)

        if origin is list or origin is List:
            item_type = args[0]
            kwargs[field_name] = [from_dict(item_type, item) for item in field_value]
        elif origin is tuple or origin is Tuple:
            # Assume it's a fixed size tuple of simple types (like angles)
            kwargs[field_name] = tuple(field_value)
        elif origin is typing.Union:
            instantiated = False
            for arg_type in args:
                if hasattr(arg_type, "__dataclass_fields__"):
                    if isinstance(field_value, dict) and 'type' in field_value:
                        if 'type' in arg_type.__dataclass_fields__:
                            if arg_type.__dataclass_fields__['type'].default == field_value['type']:
                                kwargs[field_name] = from_dict(arg_type, field_value)
                                instantiated = True
                                break
                    elif not instantiated:
                        # Fallback for unions without explicit type discriminators
                        try:
                            kwargs[field_name] = from_dict(arg_type, field_value)
                            instantiated = True
                            break
                        except Exception:
                            pass
            if not instantiated:
                kwargs[field_name] = field_value
        elif hasattr(field_type, "__dataclass_fields__"):
            kwargs[field_name] = from_dict(field_type, field_value)
        else:
            kwargs[field_name] = field_value
            
    return cls(**kwargs)


def _resolve_path(base_dir: Path, maybe_path: str | Path) -> Path:
    path = Path(maybe_path)
    if not path.is_absolute():
        path = base_dir / path
    return path


def _load_external_boundary_profiles(config: SimulationConfig, base_dir: Path) -> None:
    from pyacoustics.solvers.external_io import read_at_ati, read_at_bty, read_at_reflection_table

    bottom = config.environment.bottom
    if bottom.bathymetry_file:
        bty_path = _resolve_path(base_dir, bottom.bathymetry_file)
        profile = read_at_bty(bty_path)
        bottom.bathymetry = list(zip(profile.ranges_m.tolist(), profile.values_m.tolist()))
        bottom.bathymetry_interpolation = profile.interpolation
        if profile.geoacoustics is not None:
            bottom.bathymetry_geoacoustics = [tuple(row) for row in profile.geoacoustics.tolist()]
    if bottom.reflection_file:
        brc_path = _resolve_path(base_dir, bottom.reflection_file)
        table = read_at_reflection_table(brc_path)
        bottom.reflection_table = list(
            zip(table.angles_deg.tolist(), table.amplitudes.tolist(), table.phases_deg.tolist())
        )

    surface = config.environment.surface
    if surface.altimetry_file:
        ati_path = _resolve_path(base_dir, surface.altimetry_file)
        profile = read_at_ati(ati_path)
        surface.altimetry = list(zip(profile.ranges_m.tolist(), profile.values_m.tolist()))
        surface.altimetry_interpolation = profile.interpolation
        if profile.geoacoustics is not None:
            surface.altimetry_geoacoustics = [tuple(row) for row in profile.geoacoustics.tolist()]
    if surface.reflection_file:
        irc_path = _resolve_path(base_dir, surface.reflection_file)
        table = read_at_reflection_table(irc_path)
        surface.reflection_table = list(
            zip(table.angles_deg.tolist(), table.amplitudes.tolist(), table.phases_deg.tolist())
        )


class ConfigLoader:
    """Utility to load and validate YAML configurations using dataclasses."""
    
    @staticmethod
    def load_yaml(file_path: str | Path) -> SimulationConfig:
        """
        Loads a YAML file and returns a SimulationConfig object.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
            
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
            
        config = from_dict(SimulationConfig, data)
        _load_external_boundary_profiles(config, path.parent)
        return config

    @staticmethod
    def from_dict(data: dict, base_dir: str | Path | None = None) -> SimulationConfig:
        """
        Loads configuration from a Python dictionary.
        """
        config = from_dict(SimulationConfig, data)
        if base_dir is not None:
            _load_external_boundary_profiles(config, Path(base_dir))
        return config
