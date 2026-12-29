import pytest

from pyacoustics.config import ConfigLoader
from pyacoustics.schema import Bellhop3DConfig


def _bellhop3d_config_dict():
    return {
        "project": "bellhop3d-config",
        "frequency": 100.0,
        "environment": {
            "ssp": {
                "type": "c-linear",
                "data": [
                    {"depth": 0.0, "c": 1500.0},
                    {"depth": 1000.0, "c": 1510.0},
                ],
            },
            "surface": {"type": "vacuum", "depth": 0.0},
            "bottom": {"type": "vacuum", "depth": 1000.0},
        },
        "geometry": {
            "source": {"depths": [100.0]},
            "receivers": {"ranges": [1000.0], "depths": [100.0]},
        },
        "solver": {
            "type": "bellhop3d",
            "elevation_angles": [-20.0, 20.0],
            "azimuth_angles": [0.0, 90.0],
            "receiver_bearings": [0.0, 45.0, 90.0],
        },
    }


def test_config_loader_preserves_bellhop3d_receiver_bearings():
    config = ConfigLoader.from_dict(_bellhop3d_config_dict())

    assert isinstance(config.solver, Bellhop3DConfig)
    assert config.solver.receiver_bearings == [0.0, 45.0, 90.0]


def test_config_loader_rejects_unknown_nested_fields():
    data = _bellhop3d_config_dict()
    data["solver"]["receiver_bearing"] = [30.0]

    with pytest.raises(ValueError, match=r"Unknown field\(s\) for Bellhop3DConfig: receiver_bearing"):
        ConfigLoader.from_dict(data)
