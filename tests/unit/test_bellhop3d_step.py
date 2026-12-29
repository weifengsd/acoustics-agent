"""Independent RK formulas and event-sensitive Bellhop3D regression."""

import os
from pathlib import Path

import numpy as np
import pytest

from pyacoustics.solvers.bellhop3d.step import step3d_kinematic, step3d_dynamic
from pyacoustics.solvers.bellhop3d.boundary import reduce_step_3d


@pytest.mark.parametrize("ssp_type", [0, 3])
@pytest.mark.parametrize("accepted_h", [100.0, 40.0])
def test_linear_gradient_midpoint_bending_and_travel_time(ssp_type, accepted_h):
    z = np.array([0., 2000.])
    c = 1500. + .02*z
    xy = np.array([-1e5, 1e5])
    tensor = np.broadcast_to(c, (2, 2, 2)).copy()
    c0 = 1502.
    result = step3d_kinematic(accepted_h, 0., 0., 100., 1/c0, 0., 0., 0., 0.,
                              ssp_type, z, c, np.zeros((4, 1)), xy, xy, z, tensor, 100.)
    np.testing.assert_allclose(result[:3], [accepted_h, 0., 100 - accepted_h**2*.02/(2*c0)], atol=1e-12)
    np.testing.assert_allclose(result[3:7], [1/c0, 0., -accepted_h*.02/c0**2, accepted_h/c0], atol=1e-15)


@pytest.mark.parametrize("accepted_h", [10., 3.])
@pytest.mark.parametrize("variable_medium", [False, True])
def test_dynamic_matrix_matches_independent_modified_midpoint(accepted_h, variable_medium):
    q = np.array([[1.+2j, 3.-1j], [2.+0j, 4.+1j]])
    p = np.array([[.02+.01j, .03], [.01j, -.02]])
    a0 = np.array([[.003, .001], [.001, .002]])
    a1 = a0 * 1.3 if variable_medium else a0
    c0, c1 = 1500., 1510. if variable_medium else 1500.
    halfh = 5.
    qm, pm = q + halfh*c0*p, p - halfh*a0@q/c0**2
    hw1 = accepted_h**2/(2*halfh)
    hw0 = accepted_h-hw1
    expected_q = q + hw0*c0*p + hw1*c1*pm
    expected_p = p - hw0*a0@q/c0**2 - hw1*a1@qm/c1**2
    extra = (10., (c1, *a1.ravel())) if variable_medium else (10.,)
    actual = step3d_dynamic(accepted_h, c0, *q.ravel(), *p.ravel(), *a0.ravel(), *extra)
    np.testing.assert_allclose(actual[:4], expected_q.ravel(), atol=1e-13)
    np.testing.assert_allclose(actual[4:], expected_p.ravel(), atol=1e-15)


def test_second_reduction_rechecks_surface_from_original_point():
    empty = np.zeros(0)
    plane = np.zeros((0, 0))
    grid = np.array([0., 2000.])
    def reduce(uz, h):
        return reduce_step_3d(0., 0., 1., 1., 0., uz, h, 100.,
                              0., empty, empty, plane, empty, empty, plane, 2000.,
                              empty, empty, grid, False, 0., 0., 1e5, 1e5, 3000.)
    assert reduce(0., 100.) == 100.
    assert reduce(-.02, 100.) == 50.


@pytest.mark.parametrize("event", ["ssp_x", "ssp_z", "facet_diagonal", "box"])
def test_step_reduction_lands_on_grid_facet_and_source_relative_box(event):
    empty = np.zeros(0)
    plane = np.zeros((0, 0))
    bx = by = sx = sy = empty
    bz = plane
    sz = np.array([0., 2000.])
    x, y, z, ux, uy, uz = 10., 20., 100., 1., 0., 0.
    source_x, box_x = 0., 10000.
    if event == "ssp_x":
        sx, sy = np.array([0., 30., 1000.]), np.array([0., 1000.])
    elif event == "ssp_z":
        sz, uz = np.array([0., 120., 2000.]), 1.
    elif event == "facet_diagonal":
        bx = by = np.array([0., 1000.])
        bz = np.full((2, 2), 2000.)
    else:
        source_x, box_x = 10., 20.
    h = reduce_step_3d(x, y, z, ux, uy, uz, 100., 100.,
                       0., empty, empty, plane, bx, by, bz, 2000.,
                       sx, sy, sz, event == "ssp_x", source_x, 0., box_x, 1e5, 3000.)
    assert h == (10. if event == "facet_diagonal" else 20.)


def test_taiwan_thirteen_launch_angles_against_at():
    from pyacoustics.benchmarks.bellhop3d_integration import reference_h_config, compare_eastward_ray
    from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
    from pyacoustics.solvers.bellhop3d.ray_parity import run_at_ray_records_3d
    at_root = os.environ.get("AT_INTEGRATION_ROOT")
    if not at_root:
        pytest.skip("AT_INTEGRATION_ROOT must select the repaired AT 2026 snapshot")
    root = Path(at_root).resolve()
    config = reference_h_config(root)
    native = PyBellhop3D(config).run_ray_tracing()
    references = run_at_ray_records_3d(config, at_bin_path=root / "bin", run_type="RG   3")
    assert len(native) == len(references) == 13
    angles = np.linspace(-20., 20., 13)
    matched = set()
    for ref in references:
        idx = int(np.argmin(abs(angles-ref.launch_angle_deg)))
        assert idx not in matched and abs(angles[idx]-ref.launch_angle_deg) < 1e-3
        matched.add(idx)
        metrics = compare_eastward_ray(native[idx], ref)
        assert metrics["common_x_end_m"] == 50000.
        assert metrics["depth_mae_m"] < 4.
        assert metrics["depth_max_m"] < 12.
        # Whole-path counts include a different terminal distance in AT's box;
        # the quantitative path comparison above uses only the common domain.


@pytest.mark.parametrize("name,limit", [
    ("bellhop3d-iso-direct-coherent-tl", 1e-6),
    ("bellhop3d-munk-slanted-terrain-oblique-tl", 1e-3),
])
def test_at_complex_pressure_without_phase_or_amplitude_fitting(name, limit):
    from pyacoustics.benchmarks.at_presets import canonical_bellhop3d_benchmark_cases
    from pyacoustics.benchmarks.bellhop3d_integration import coherent_pressure_metrics
    root = os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT must select the repaired AT 2026 snapshot")
    case = next(c for c in canonical_bellhop3d_benchmark_cases() if c.name == name)
    metrics = coherent_pressure_metrics(case, Path(root) / "bin")
    assert metrics["sample_count"] > 0
    assert metrics["complex_pressure_relative_l2"] < limit


def test_translated_source_keeps_the_same_ray_box_extent():
    from copy import deepcopy
    from pyacoustics.benchmarks.at_presets import canonical_bellhop3d_benchmark_cases
    from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
    config = deepcopy(canonical_bellhop3d_benchmark_cases()[0].config)
    config.solver.num_elevation_beams = config.solver.num_azimuth_beams = 1
    config.solver.elevation_angles = config.solver.azimuth_angles = (0., 0.)
    config.solver.box_x = config.solver.box_y = None
    base = PyBellhop3D(config).run_ray_tracing()[0]
    config.geometry.source.x = [10000.]
    config.geometry.source.y = [-20000.]
    translated = PyBellhop3D(config).run_ray_tracing()[0]
    np.testing.assert_allclose(translated[0]-10000., base[0], atol=1e-8)
    np.testing.assert_allclose(translated[1]+20000., base[1], atol=1e-8)
    np.testing.assert_allclose(translated[2], base[2], atol=1e-8)


@pytest.mark.parametrize("physics", ["density", "roughness", "surface_grain"])
def test_bellhop3d_rejects_unimplemented_physics_instead_of_dropping_it(physics):
    from copy import deepcopy
    from pyacoustics.benchmarks.at_presets import canonical_bellhop3d_benchmark_cases
    from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
    config = deepcopy(canonical_bellhop3d_benchmark_cases()[0].config)
    if physics == "attenuation":
        config.environment.ssp.data[0].attenuation = .1
    elif physics == "absorption":
        config.environment.absorption_model = "thorp"
    elif physics == "density":
        config.environment.ssp.data[0].density = 1.05
    elif physics == "roughness":
        config.environment.bottom.rms_roughness_m = .1
    else:
        config.environment.surface.type = "grain-size"
    with pytest.raises(NotImplementedError):
        PyBellhop3D(config)
