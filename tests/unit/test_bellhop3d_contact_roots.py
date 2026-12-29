"""Reflection landing uses actual trajectory roots, not the internal h_min."""
import numpy as np
import pytest
from pyacoustics.solvers.bellhop3d.contacts import reflection_accepted_step, reflection_predictor_step

EMPTY = np.zeros(0)
GRID = np.zeros((0, 0))


def rhs(x=0., y=0., z=0.): return (x, y, z, 0., 0., 0., 0., 0.)


def test_modified_midpoint_parabola_hits_first_outward_root_even_if_end_is_inside():
    h, hit = reflection_accepted_step((0., 0., 1.), rhs(z=-3.), rhs(z=-1.), 1., 2.,
        0., EMPTY, EMPTY, GRID, 100., EMPTY, EMPTY, GRID)
    assert h == .5 and hit == 1
    # z(h)=1-3h+2h^2 crosses at .5, returns at 1, and ends inside at 2.
    assert 1. - 3. * h + 2. * h * h == 0.


def test_bent_ray_contact_synchronizes_with_quadratic_trajectory():
    h, hit = reflection_accepted_step((0., 0., 10.), rhs(x=1., z=-1.), rhs(x=1., z=-2.), 10., 10.,
        0., EMPTY, EMPTY, GRID, 100., EMPTY, EMPTY, GRID)
    expected = .5 * (np.sqrt(500.) - 10.)
    assert hit == 1
    np.testing.assert_allclose(h, expected, rtol=1e-15)
    np.testing.assert_allclose(10. - h - h * h / 10., 0., atol=2e-15)


def test_nearby_grid_event_does_not_force_a_minimum_step_past_surface():
    gap = 3.4e-13
    step, initial = reflection_predictor_step((0., 0., gap), rhs(x=1., z=-1.), .005,
        0., EMPTY, EMPTY, GRID, 100., EMPTY, EMPTY, GRID)
    assert initial == 0 and step == 2. * gap
    h, hit = reflection_accepted_step((0., 0., gap), rhs(x=1., z=-1.), rhs(x=1., z=-1.), step, step,
        0., EMPTY, EMPTY, GRID, 100., EMPTY, EMPTY, GRID)
    assert hit == 1 and h == gap


def test_piecewise_boundary_detects_first_facet_contact_before_reentry():
    x = np.array([0., 10., 20.]); y = np.array([-10., 10.]); z = np.array([[100., 80., 100.], [100., 80., 100.]])
    h, hit = reflection_accepted_step((0., 0., 90.), rhs(x=1.), rhs(x=1.), 20., 20.,
        0., EMPTY, EMPTY, GRID, 100., x, y, z)
    assert h == 5. and hit == -1


@pytest.mark.parametrize("depth,vertical,hit", [(0., -1., 1), (100., 1., -1)])
def test_outward_launch_on_physical_boundary_is_an_immediate_contact(depth, vertical, hit):
    h, actual = reflection_accepted_step((0., 0., depth), rhs(x=1., z=vertical), rhs(x=1., z=vertical), 1., 1.,
        0., EMPTY, EMPTY, GRID, 100., EMPTY, EMPTY, GRID)
    assert h == 0. and actual == hit


@pytest.mark.parametrize("depth,elevation,counts,coefficient", [(0., -45., (1, 0), -1.), (200., 45., (0, 1), 1.)])
def test_boundary_source_reflects_before_advancing_and_retains_typed_ray(depth, elevation, counts, coefficient):
    from tests.unit.test_forward_rays import single_config
    from pyacoustics.forward import ForwardScenario, ForwardRequest, ForwardOutput
    from pyacoustics.forward3d import NativeBellhop3DForwardModel
    c = single_config(); c.geometry.source.depths = [depth]; c.solver.elevation_angles = (elevation, elevation)
    path = NativeBellhop3DForwardModel(c.solver).run(ForwardScenario.from_simulation_config(c),
        ForwardRequest(frozenset({ForwardOutput.RAYS}))).rays.fans[0, 0, 0, 0].paths[0, 0]
    contact = np.flatnonzero(path.top_bounces + path.bottom_bounces > 0)[0]
    np.testing.assert_array_equal(path.position_m[contact], [0., 0., depth])
    assert path.travel_time_s[contact] == 0.
    assert (path.top_bounces[contact], path.bottom_bounces[contact]) == counts
    assert path.path_amplitude[contact] == coefficient
    assert np.all(path.position_m[:, 2] >= 0.) and np.all(path.position_m[:, 2] <= 200.)
    assert path.termination == "finite-domain"
