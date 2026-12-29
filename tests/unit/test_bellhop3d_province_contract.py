"""Province inputs cannot silently change IDs or ignored physical parameters."""
from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest

from pyacoustics.forward import ForwardScenario, ForwardRequest
from pyacoustics.forward3d import NativeBellhop3DForwardModel
from pyacoustics.forward_at_bellhop3d import ATBellhop3DForwardModel
from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
from pyacoustics.solvers.external import ExternalSolver
from pyacoustics.solvers.external_io import (generate_at_bellhop3d_env, write_at_bathymetry_3d_provinces,
    ATBathymetry3DProvinces)
from pyacoustics.schema import Bathymetry3DModel, BoundaryCondition
from tests.unit.test_forward3d import small_config


def config():
    c = small_config()
    c.environment.bottom = BoundaryCondition("acousto-elastic", depth=200., c_p=1700., density=1.6)
    c.environment.bottom.bathymetry_3d = Bathymetry3DModel([-500., 0., 500.], [-500., 500.],
        [[200., 200., 200.], [200., 200., 200.]], province_indices=[[1, 2, 2], [1, 2, 2]],
        province_properties=[(1700., 0., 1.6, .1, 0.), (1800., 500., 1.8, .3, .1)])
    return c


MUTATIONS = [
    lambda b: setattr(b, "province_indices", [[1.5, 2, 2], [1, 2, 2]]),
    lambda b: setattr(b, "province_indices", [[True, 2, 2], [1, 2, 2]]),
    lambda b: setattr(b, "province_indices", [[0, 2, 2], [1, 2, 2]]),
    lambda b: setattr(b, "province_indices", [[1, 3, 2], [1, 2, 2]]),
    lambda b: setattr(b, "province_properties", [(1700., 0., 0., .1, 0.), b.province_properties[1]]),
    lambda b: setattr(b, "province_properties", [(1700., 0., 1.6, .1, .2), b.province_properties[1]]),
    lambda b: setattr(b, "province_properties", [(1700., -1., 1.6, .1, 0.), b.province_properties[1]]),
    lambda b: setattr(b, "province_properties", [(np.nan, 0., 1.6, .1, 0.), b.province_properties[1]]),
    lambda b: setattr(b, "province_properties", [(True, 0., 1.6, .1, 0.), b.province_properties[1]]),
    lambda b: setattr(b, "province_properties", [(1700.+1j, 0., 1.6, .1, 0.), b.province_properties[1]]),
]


@pytest.mark.parametrize("mutate", MUTATIONS)
@pytest.mark.parametrize("entry", ["core", "native", "at", "env", "sidecar"])
def test_province_contract_rejects_invalid_physics_and_preserves_codec_values(entry, mutate, tmp_path, monkeypatch):
    def forbidden(*a, **k): pytest.fail("Invalid province reached numerics")
    import pyacoustics.solvers.bellhop3d.core as core
    monkeypatch.setattr(core, "trace_single_ray_3d", forbidden)
    monkeypatch.setattr(ExternalSolver, "run_command", forbidden)
    c = config(); grid = c.environment.bottom.bathymetry_3d; mutate(grid)
    target = tmp_path / "case.env"
    if entry == "sidecar" and mutate in MUTATIONS[4:7]:
        from pyacoustics.solvers.external_io import read_at_bathymetry_3d_provinces
        write_at_bathymetry_3d_provinces(target, ATBathymetry3DProvinces("RL", np.array(grid.x), np.array(grid.y), np.array(grid.z), grid.province_indices, grid.province_properties, "geoacoustic"))
        np.testing.assert_array_equal(read_at_bathymetry_3d_provinces(target).province_properties, grid.province_properties)
        return
    with pytest.raises(ValueError):
        if entry == "core": PyBellhop3D(c).run_ray_tracing()
        elif entry == "native": NativeBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), ForwardRequest.coherent_field())
        elif entry == "at": ATBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c), ForwardRequest.coherent_field())
        elif entry == "env": generate_at_bellhop3d_env(c, target)
        else:
            write_at_bathymetry_3d_provinces(target, ATBathymetry3DProvinces("RL", np.array(grid.x), np.array(grid.y), np.array(grid.z), grid.province_indices, grid.province_properties, "geoacoustic"))
    assert not target.exists()


def test_province_validation_preserves_physical_input_and_valid_units():
    from pyacoustics.solvers.bellhop3d.material import province_materials
    c = config(); grid = c.environment.bottom.bathymetry_3d
    before = deepcopy(grid)
    checked = province_materials(grid, "acousto-elastic")
    np.testing.assert_array_equal(checked["indices"], grid.province_indices)
    np.testing.assert_array_equal(checked["geoacoustics"], grid.province_properties)
    assert grid == before and checked["grain_sizes"] is None


@pytest.mark.parametrize("grains", [[True, 3.], [3.+1j, 3.], [np.nan, 3.], [-2., 3.]])
def test_grain_province_validation_rejects_nonphysical_values(grains):
    from pyacoustics.solvers.bellhop3d.material import province_materials
    c = config(); grid = c.environment.bottom.bathymetry_3d
    grid.province_properties = None; grid.province_grain_sizes = grains
    with pytest.raises(ValueError): province_materials(grid, "grain-size")


def test_one_physical_ray_reflects_from_both_provinces_with_correct_complex_coefficients():
    from pyacoustics.forward import ForwardOutput
    c = config()
    c.environment.bottom.bathymetry_3d.province_properties = [(1700., 0., 1.6, 0., 0.), (2500., 0., 2.5, 0., 0.)]
    c.geometry.source.x = [-300.]; c.geometry.source.y = [0.]; c.geometry.source.depths = [100.]
    c.solver.elevation_angles = (45., 45.); c.solver.azimuth_angles = (0., 0.)
    c.solver.num_elevation_beams = c.solver.num_azimuth_beams = 1
    c.solver.box_x = 1000.; c.solver.box_y = 100.; c.solver.box_z = 300.
    path = NativeBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c),
        ForwardRequest(frozenset({ForwardOutput.RAYS}))).rays.fans[0, 0, 0, 0].paths[0, 0]
    hits = np.flatnonzero(np.diff(path.bottom_bounces) > 0) + 1
    np.testing.assert_allclose(path.position_m[hits, 0], [-200., 200.], atol=1e-11)
    np.testing.assert_array_equal(path.bottom_bounces[hits], [1, 2])
    water_normal = water_tangent = 1. / (np.sqrt(2.) * 1500.)
    def coefficient(speed, density):
        normal = np.emath.sqrt(1. / speed**2 - water_tangent**2)
        # With exp(-i*k*s) propagation, evanescent outgoing waves decay
        # when the normal wavenumber has negative imaginary part.
        if np.imag(normal) > 0: normal = np.conj(normal)
        return (density * water_normal - normal) / (density * water_normal + normal)
    first, second = coefficient(1700., 1.6), coefficient(2500., 2.5)
    np.testing.assert_allclose(path.path_amplitude[hits], [first, -first * second], rtol=1e-12, atol=1e-14)
    length = path.travel_time_s.real * 1500.
    np.testing.assert_allclose(path.position_m[:, 0], -300. + length / np.sqrt(2.), atol=1e-11)
    analytic_depth = 200. - abs((100. + length / np.sqrt(2.)) % 400. - 200.)
    np.testing.assert_allclose(path.position_m[:, 2], analytic_depth, atol=1e-11)
