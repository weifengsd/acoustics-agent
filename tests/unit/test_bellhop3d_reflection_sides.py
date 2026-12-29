"""A planar reflection owns outgoing loss and phase only after contact."""
import numpy as np
import pytest

from pyacoustics.forward import ForwardOutput, ForwardRequest, ForwardScenario
from pyacoustics.forward3d import NativeBellhop3DForwardModel
from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
from pyacoustics.solvers.bellhop3d.beam import compute_pressure_field_receiver_grid_3d
from pyacoustics.solvers.bellhop3d.arrivals import compute_arrival_grid_3d
from tests.unit.test_forward_rays import single_config


def reflection_config():
    config = single_config()
    config.solver.elevation_angles = (45., 45.)
    config.solver.step_size = 100.
    config.solver.box_x = 160.
    config.environment.bottom.reflection_table = [(0., .4, 60.), (90., .4, 60.)]
    return config


def test_ray_keeps_both_physical_sides_of_a_vacuum_reflection():
    config = reflection_config()
    config.environment.bottom.reflection_table = None
    config.environment.bottom.type = "vacuum"
    result = NativeBellhop3DForwardModel(config.solver).run(
        ForwardScenario.from_simulation_config(config),
        ForwardRequest(frozenset({ForwardOutput.RAYS})),
    )
    path = result.rays.fans[0, 0, 0, 0].paths[0, 0]
    contact_length = 100. * np.sqrt(2.)
    length = path.travel_time_s.real * 1500.
    # Independent specular path: z rises to 200 m, then falls at 45 degrees.
    expected_z = 100. + np.minimum(length, contact_length) / np.sqrt(2.)
    expected_z -= np.maximum(length - contact_length, 0.) / np.sqrt(2.)
    np.testing.assert_allclose(path.position_m[:, 0], length / np.sqrt(2.), atol=1e-12)
    np.testing.assert_allclose(path.position_m[:, 2], expected_z, atol=1e-12)
    contact = np.flatnonzero(np.isclose(length, contact_length, atol=1e-12, rtol=0.))
    assert len(contact) == 2
    incoming, outgoing = contact
    np.testing.assert_array_equal(path.position_m[incoming], path.position_m[outgoing])
    np.testing.assert_array_equal(path.dynamic_q[incoming], path.dynamic_q[outgoing])
    assert path.travel_time_s[incoming] == path.travel_time_s[outgoing]
    assert path.bottom_bounces[incoming] == 0 and path.bottom_bounces[outgoing] == 1
    coefficient = -1. + 0j
    np.testing.assert_allclose(path.path_amplitude[:outgoing], 1., atol=1e-14)
    np.testing.assert_allclose(path.path_amplitude[outgoing:], coefficient, atol=1e-14)
    np.testing.assert_allclose(path.reflection_phase_rad[:outgoing], 0., atol=1e-14)
    np.testing.assert_allclose(path.reflection_phase_rad[outgoing:], np.pi, atol=1e-14)


@pytest.mark.parametrize("arc_length,coefficient,bounces", [(120., 1.+0j, 0),
    (100. * np.sqrt(2.), .4 * np.exp(1j * np.pi / 3.), 1),
    (160., .4 * np.exp(1j * np.pi / 3.), 1)])
def test_field_and_arrival_before_and_after_contact(arc_length, coefficient, bounces):
    config = reflection_config()
    radius = arc_length / np.sqrt(2.)
    depth = 200. - abs(arc_length - 100. * np.sqrt(2.)) / np.sqrt(2.)
    grid = (np.array([0.]), np.array([radius]), np.array([depth]))
    beam = PyBellhop3D(config).run_beam_tracing()
    inputs = {key: value for key, value in beam.items() if key.startswith("rays_")}
    pressure = compute_pressure_field_receiver_grid_3d(*grid, **inputs,
        freq=config.frequency, c_src=1500., source_x=0., source_y=0.,
        d_azim=beam["d_azim"], d_elev=beam["d_elev"], incoherent=False)
    # On the ray centerline the Gaussian weight is one, Q=s, and spreading
    # is 1/(2*pi*s). No boundary coefficient acts on the incoming branch.
    expected = coefficient / (2. * np.pi * arc_length)
    expected *= np.exp(-2j * np.pi * config.frequency * arc_length / 1500.)
    np.testing.assert_allclose(pressure[0, 0, 0], expected, rtol=1e-12, atol=1e-15)
    arrivals = compute_arrival_grid_3d(config, receiver_bearings=grid[0],
        receiver_ranges=grid[1], receiver_depths=grid[2], tolerance_m=1e-8)
    record = arrivals.arrivals[0, 0, 0, 0]
    assert record.count == 1
    np.testing.assert_allclose(record.amplitudes[0], coefficient / (2. * np.pi * arc_length), rtol=1e-12)
    np.testing.assert_allclose(record.delays[0], arc_length / 1500., atol=1e-14)
    assert record.num_bottom_bounces[0] == bounces
    assert record.num_top_bounces[0] == 0


def test_reflection_pair_fits_at_last_working_slot(monkeypatch):
    import pyacoustics.solvers.bellhop3d.core as core
    trace = core.trace_single_ray_3d

    def short_storage(*args, **kwargs):
        kwargs["max_steps"] = 3
        return trace(*args, **kwargs)

    monkeypatch.setattr(core, "trace_single_ray_3d", short_storage)
    ray = PyBellhop3D(reflection_config()).run_ray_tracing(include_phi=True)[0]
    assert len(ray[0]) == 4
    np.testing.assert_array_equal(ray[0][-2:], [ray[0][-1]] * 2)
    np.testing.assert_array_equal(ray[14][-2:], [0, 1])
    np.testing.assert_allclose(ray[7][-2:], [1., .4 * np.exp(1j * np.pi / 3.)], atol=1e-14)
