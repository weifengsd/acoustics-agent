import numpy as np

from pyacoustics.schema import (
    Bellhop3DConfig,
    Bathymetry3DModel,
    BoundaryCondition,
    EnvironmentModel,
    GeometryModel,
    ReceiverModel,
    SimulationConfig,
    SourceModel,
    SSPLayer,
    SSPModel,
)
from pyacoustics.solvers.bellhop3d.core import PyBellhop3D
from pyacoustics.solvers.bellhop3d.boundary import (
    apply_reflection_curvature_correction,
    boundary_crossing_fraction_3d,
    check_boundary_3d,
    get_bathymetry_3d_curvature,
    get_bathymetry_3d_reflection_normal,
    get_bathymetry_3d_z,
    get_reflection_coef,
    reduce_step_fraction_3d,
    reflect_ray_3d,
)


def _minimal_bellhop3d_config(bottom_type: str) -> SimulationConfig:
    return SimulationConfig(
        project="3d bottom type mapping",
        frequency=100.0,
        environment=EnvironmentModel(
            ssp=SSPModel(
                type="c-linear",
                data=[SSPLayer(depth=0.0, c=1500.0), SSPLayer(depth=100.0, c=1500.0)],
            ),
            surface=BoundaryCondition(type="vacuum", depth=0.0),
            bottom=BoundaryCondition(
                type=bottom_type,
                depth=100.0,
                c_p=1700.0,
                c_s=600.0,
                attenuation_p=0.5,
                attenuation_s=0.1,
            ),
        ),
        geometry=GeometryModel(
            source=SourceModel(depths=[50.0]),
            receivers=ReceiverModel(ranges=[100.0], depths=[50.0]),
        ),
        solver=Bellhop3DConfig(
            elevation_angles=(0.0, 0.0),
            azimuth_angles=(0.0, 0.0),
            num_elevation_beams=1,
            num_azimuth_beams=1,
            step_size=1.0,
        ),
    )


def test_grain_reflection_uses_local_sound_speed_in_at_2026_loss():
    from pyacoustics.solvers.attenuation import grain_size_to_geoacoustic
    from pyacoustics.solvers.bellhop3d.boundary import get_reflection_coef_at_complex
    ratio, density, loss = grain_size_to_geoacoustic(3.)
    c = 1600.
    angle = np.radians(40.)
    xi, zeta = np.cos(angle)/c, np.sin(angle)/c
    empty = np.zeros(0)
    actual = reflect_ray_3d(xi, 0., zeta, -1, 0., 0., density, 0., 0., 0., 0., c,
                            empty, empty, empty, empty, empty, empty,
                            bot_grain_speed_ratio=ratio, bot_grain_loss_parameter=loss)[-1]
    cp = ratio*c*complex(1., loss*c/1500.)
    expected = get_reflection_coef_at_complex(zeta, xi, 1., c, density, cp, 0j)
    np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_pybellhop3d_bottom_type_overrides_default_halfspace(monkeypatch):
    captured = []

    def fake_trace_single_ray_3d(*args, **kwargs):
        captured.append(
            (
                kwargs["bot_c"],
                kwargs["bot_c_s"],
                kwargs["bot_alpha"],
                kwargs["bot_alpha_s"],
            )
        )
        n = 1
        zeros = np.zeros(n, dtype=np.float64)
        zeros_c = np.zeros(n, dtype=np.complex128)
        zeros_i = np.zeros(n, dtype=np.int64)
        return (
            zeros,
            zeros,
            zeros,
            zeros_c,
            zeros_c,
            zeros_c,
            zeros_c,
            zeros_c,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros_i,
            zeros_i,
            n,
            0,
            0,
        )

    import pyacoustics.solvers.bellhop3d.core as core_mod

    monkeypatch.setattr(core_mod, "trace_single_ray_3d", fake_trace_single_ray_3d)

    PyBellhop3D(_minimal_bellhop3d_config("vacuum")).run_ray_tracing()
    PyBellhop3D(_minimal_bellhop3d_config("rigid")).run_ray_tracing()
    PyBellhop3D(_minimal_bellhop3d_config("acousto-elastic")).run_ray_tracing()

    assert captured == [
        (0.0, 0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0, 0.0),
        (1700.0, 600.0, 0.5, 0.1),
    ]


def test_bellhop3d_bathymetry_geoacoustics_controls_bottom_reflection():
    def make_config(use_geo: bool) -> SimulationConfig:
        bottom_kwargs = {}
        if use_geo:
            bottom_kwargs = {
                "bathymetry": [(0.0, 100.0), (1000.0, 100.0)],
                "bathymetry_geoacoustics": [
                    (2500.0, 900.0, 3.0, 0.6, 0.2),
                    (2500.0, 900.0, 3.0, 0.6, 0.2),
                ],
            }
        return SimulationConfig(
            project="3d bty geo reflection",
            frequency=100.0,
            environment=EnvironmentModel(
                ssp=SSPModel(
                    type="c-linear",
                    data=[SSPLayer(depth=0.0, c=1500.0), SSPLayer(depth=100.0, c=1500.0)],
                ),
                surface=BoundaryCondition(type="vacuum", depth=0.0),
                bottom=BoundaryCondition(
                    type="acousto-elastic",
                    depth=100.0,
                    c_p=1600.0,
                    c_s=0.0,
                    density=1.2,
                    attenuation_p=0.0,
                    attenuation_s=0.0,
                    **bottom_kwargs,
                ),
            ),
            geometry=GeometryModel(
                source=SourceModel(depths=[50.0]),
                receivers=ReceiverModel(ranges=[120.0], depths=[50.0]),
            ),
            solver=Bellhop3DConfig(
                elevation_angles=(45.0, 45.0),
                azimuth_angles=(0.0, 0.0),
                num_elevation_beams=1,
                num_azimuth_beams=1,
                step_size=5.0,
            ),
        )

    no_geo_ray = PyBellhop3D(make_config(False)).run_ray_tracing(include_phi=True)[0]
    geo_ray = PyBellhop3D(make_config(True)).run_ray_tracing(include_phi=True)[0]

    no_geo_amp = no_geo_ray[7]
    geo_amp = geo_ray[7]
    no_geo_first_bottom = np.flatnonzero(np.abs(no_geo_amp - 1.0) > 1.0e-10)[0]
    geo_first_bottom = np.flatnonzero(np.abs(geo_amp - 1.0) > 1.0e-10)[0]

    assert no_geo_first_bottom == geo_first_bottom
    assert not np.isclose(abs(no_geo_amp[no_geo_first_bottom]), abs(geo_amp[geo_first_bottom]))


def test_bellhop3d_bathymetry_geoacoustics_converts_meter_attenuation_units():
    def make_config(unit: str, attenuation_p: float, attenuation_s: float) -> SimulationConfig:
        return SimulationConfig(
            project="3d bty geo attenuation units",
            frequency=100.0,
            environment=EnvironmentModel(
                ssp=SSPModel(
                    type="c-linear",
                    data=[SSPLayer(depth=0.0, c=1500.0), SSPLayer(depth=100.0, c=1500.0)],
                ),
                attenuation_units=unit,
                surface=BoundaryCondition(type="vacuum", depth=0.0),
                bottom=BoundaryCondition(
                    type="acousto-elastic",
                    depth=100.0,
                    bathymetry=[(0.0, 100.0), (1000.0, 100.0)],
                    bathymetry_geoacoustics=[
                        (2500.0, 900.0, 3.0, attenuation_p, attenuation_s),
                        (2500.0, 900.0, 3.0, attenuation_p, attenuation_s),
                    ],
                ),
            ),
            geometry=GeometryModel(
                source=SourceModel(depths=[50.0]),
                receivers=ReceiverModel(ranges=[120.0], depths=[50.0]),
            ),
            solver=Bellhop3DConfig(
                elevation_angles=(45.0, 45.0),
                azimuth_angles=(0.0, 0.0),
                num_elevation_beams=1,
                num_azimuth_beams=1,
                step_size=5.0,
            ),
        )

    # At 100 Hz, 0.002 dB/m is 0.05/0.018 dB/wavelength for cp/cs.
    meter_ray = PyBellhop3D(make_config("M", 0.002, 0.002)).run_ray_tracing(include_phi=True)[0]
    wavelength_ray = PyBellhop3D(make_config("W", 0.05, 0.018)).run_ray_tracing(include_phi=True)[0]
    loss_ray = PyBellhop3D(make_config("L", 0.01, 0.01)).run_ray_tracing(include_phi=True)[0]
    loss_as_wavelength_ray = PyBellhop3D(
        make_config("W", 8.6858896 * 2.0 * np.pi * 0.01, 8.6858896 * 2.0 * np.pi * 0.01)
    ).run_ray_tracing(include_phi=True)[0]

    np.testing.assert_allclose(meter_ray[7], wavelength_ray[7], rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(loss_ray[7], loss_as_wavelength_ray[7], rtol=0.0, atol=1.0e-12)


def test_bellhop3d_long_format_provinces_select_the_active_bottom_cell():
    def make_config(source_x: float) -> SimulationConfig:
        return SimulationConfig(
            project="3d province selection",
            frequency=100.0,
            environment=EnvironmentModel(
                ssp=SSPModel(
                    type="c-linear",
                    data=[SSPLayer(depth=0.0, c=1500.0), SSPLayer(depth=100.0, c=1500.0)],
                ),
                surface=BoundaryCondition(type="vacuum", depth=0.0),
                bottom=BoundaryCondition(
                    type="acousto-elastic",
                    depth=100.0,
                    bathymetry_3d=Bathymetry3DModel(
                        x=[0.0, 500.0, 1000.0],
                        y=[-100.0, 100.0],
                        z=[[100.0, 100.0, 100.0], [100.0, 100.0, 100.0]],
                        province_indices=[[1, 2, 2], [1, 2, 2]],
                        province_properties=[
                            (1600.0, 0.0, 1.2, 0.0, 0.0),
                            (2500.0, 900.0, 3.0, 0.5, 0.2),
                        ],
                    ),
                ),
            ),
            geometry=GeometryModel(
                source=SourceModel(depths=[50.0], x=[source_x], y=[0.0]),
                receivers=ReceiverModel(ranges=[120.0], depths=[50.0]),
            ),
            solver=Bellhop3DConfig(
                elevation_angles=(45.0, 45.0),
                azimuth_angles=(0.0, 0.0),
                num_elevation_beams=1,
                num_azimuth_beams=1,
                step_size=5.0,
            ),
        )

    left_ray = PyBellhop3D(make_config(100.0)).run_ray_tracing(include_phi=True)[0]
    right_ray = PyBellhop3D(make_config(600.0)).run_ray_tracing(include_phi=True)[0]
    left_bounce = np.flatnonzero(np.abs(left_ray[7] - 1.0) > 1.0e-10)[0]
    right_bounce = np.flatnonzero(np.abs(right_ray[7] - 1.0) > 1.0e-10)[0]

    assert not np.isclose(abs(left_ray[7][left_bounce]), abs(right_ray[7][right_bounce]))


def test_bellhop3d_long_format_provinces_convert_meter_attenuation_units():
    def make_config(unit: str, alpha_p: float, alpha_s: float) -> SimulationConfig:
        return SimulationConfig(
            project="3d province attenuation units",
            frequency=100.0,
            environment=EnvironmentModel(
                ssp=SSPModel(
                    type="c-linear",
                    data=[SSPLayer(depth=0.0, c=1500.0), SSPLayer(depth=100.0, c=1500.0)],
                ),
                attenuation_units=unit,
                surface=BoundaryCondition(type="vacuum", depth=0.0),
                bottom=BoundaryCondition(
                    type="acousto-elastic",
                    depth=100.0,
                    bathymetry_3d=Bathymetry3DModel(
                        x=[0.0, 1000.0],
                        y=[-100.0, 100.0],
                        z=[[100.0, 100.0], [100.0, 100.0]],
                        province_indices=[[1, 1], [1, 1]],
                        province_properties=[(2500.0, 900.0, 3.0, alpha_p, alpha_s)],
                    ),
                ),
            ),
            geometry=GeometryModel(
                source=SourceModel(depths=[50.0], x=[100.0], y=[0.0]),
                receivers=ReceiverModel(ranges=[120.0], depths=[50.0]),
            ),
            solver=Bellhop3DConfig(
                elevation_angles=(45.0, 45.0),
                azimuth_angles=(0.0, 0.0),
                num_elevation_beams=1,
                num_azimuth_beams=1,
                step_size=5.0,
            ),
        )

    meter_ray = PyBellhop3D(make_config("M", 0.002, 0.002)).run_ray_tracing(include_phi=True)[0]
    wavelength_ray = PyBellhop3D(make_config("W", 0.05, 0.018)).run_ray_tracing(include_phi=True)[0]

    np.testing.assert_allclose(meter_ray[7], wavelength_ray[7], rtol=0.0, atol=1.0e-12)


def test_bellhop3d_bathymetry_uses_at_triangular_facets():
    bty_x = np.array([0.0, 1.0], dtype=np.float64)
    bty_y = np.array([0.0, 1.0], dtype=np.float64)
    bty_z = np.array(
        [
            [0.0, 10.0],
            [100.0, 1000.0],
        ],
        dtype=np.float64,
    )

    z_tri1, dz_dx_tri1, dz_dy_tri1 = get_bathymetry_3d_z(0.75, 0.25, bty_x, bty_y, bty_z)
    z_tri2, dz_dx_tri2, dz_dy_tri2 = get_bathymetry_3d_z(0.25, 0.75, bty_x, bty_y, bty_z)

    assert np.isclose(z_tri1, 255.0)
    assert np.isclose(dz_dx_tri1, 10.0)
    assert np.isclose(dz_dy_tri1, 990.0)
    assert np.isclose(z_tri2, 300.0)
    assert np.isclose(dz_dx_tri2, 900.0)
    assert np.isclose(dz_dy_tri2, 100.0)


def test_bellhop3d_surface_altimetry_uses_local_facet_and_crossing():
    ati_x = np.array([0.0, 100.0], dtype=np.float64)
    ati_y = np.array([-50.0, 50.0], dtype=np.float64)
    ati_z = np.array([[0.0, 10.0], [0.0, 10.0]], dtype=np.float64)
    empty = np.zeros(0, dtype=np.float64)

    hit, _, dz_dx, dz_dy = check_boundary_3d(
        0.0, 0.0, 5.0,
        100.0, 0.0, -5.0,
        0.0, ati_x, ati_y, ati_z, empty, empty, np.zeros((0, 0)), 200.0,
    )
    fraction = boundary_crossing_fraction_3d(
        0.0, 0.0, 5.0,
        100.0, 0.0, -5.0,
        hit, 0.0, ati_x, ati_y, ati_z, empty, empty, np.zeros((0, 0)), 200.0,
    )

    assert hit == 1
    assert np.isclose(dz_dx, 0.1)
    assert np.isclose(dz_dy, 0.0)
    assert np.isclose(fraction, 0.25, atol=1.0e-6)


def test_pybellhop3d_traces_and_reflects_from_surface_altimetry_grid():
    config = _minimal_bellhop3d_config("rigid")
    config.environment.surface.altimetry_3d = Bathymetry3DModel(
        x=[-50.0, 200.0], y=[-100.0, 100.0], z=[[-5.0, 20.0], [-5.0, 20.0]],
    )
    config.geometry.source.depths = [50.0]
    config.solver.elevation_angles = (-45.0, -45.0)
    config.solver.azimuth_angles = (0.0, 0.0)
    config.solver.num_elevation_beams = 1
    config.solver.num_azimuth_beams = 1
    config.solver.step_size = 2.0
    config.solver.box_x = 300.0
    config.solver.box_y = 150.0
    config.solver.box_z = 200.0

    ray = PyBellhop3D(config).run_ray_tracing(include_phi=True)[0]

    assert np.max(ray[13]) >= 1
    first_top = np.flatnonzero(ray[13] > 0)[0]
    assert np.isclose(ray[2][first_top], ray[0][first_top] * 0.1, atol=0.05)


def test_bellhop3d_reduce_step_stops_on_bathymetry_diagonal():
    bty_x = np.array([0.0, 1.0], dtype=np.float64)
    bty_y = np.array([0.0, 1.0], dtype=np.float64)
    empty = np.zeros(0, dtype=np.float64)

    frac = reduce_step_fraction_3d(
        0.25,
        0.75,
        100.0,
        1.0,
        -1.0,
        0.0,
        1.0,
        bty_x,
        bty_y,
        empty,
        empty,
        empty,
        empty,
        empty,
        False,
    )

    assert np.isclose(frac, 0.25)


def test_bellhop3d_reflection_curvature_rotates_dynamic_ray_on_sloped_facet():
    empty = np.zeros(0, dtype=np.float64)
    xi = 0.20 / 1500.0
    eta = 0.10 / 1500.0
    zeta = 0.97 / 1500.0
    xi_out, eta_out, zeta_out, _ = reflect_ray_3d(
        xi,
        eta,
        zeta,
        -1,
        0.2,
        -0.1,
        1.8,
        1700.0,
        0.0,
        0.0,
        0.0,
        1500.0,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
    )

    p_in = (
        1.0 / 1500.0 + 0.0j,
        0.1 / 1500.0 + 0.0j,
        0.05 / 1500.0 + 0.0j,
        1.2 / 1500.0 + 0.0j,
    )
    q_in = (2.0 + 0.0j, 0.3 + 0.0j, -0.2 + 0.0j, 1.5 + 0.0j)

    p_out = apply_reflection_curvature_correction(
        *p_in,
        *q_in,
        xi,
        eta,
        zeta,
        xi_out,
        eta_out,
        zeta_out,
        -1,
        0.2,
        -0.1,
        0.0,
        0.0,
        0.0,
        1500.0,
        0.0,
        0.0,
        0.0,
    )

    assert np.all(np.isfinite(np.asarray(p_out, dtype=np.complex128)))
    assert not np.allclose(np.asarray(p_out), np.asarray(p_in))


def test_bellhop3d_reflection_curvature_applies_sound_speed_gradient_jump():
    empty = np.zeros(0, dtype=np.float64)
    xi = 0.20 / 1500.0
    eta = 0.10 / 1500.0
    zeta = 0.97 / 1500.0
    xi_out, eta_out, zeta_out, _ = reflect_ray_3d(
        xi,
        eta,
        zeta,
        -1,
        0.2,
        -0.1,
        1.8,
        1700.0,
        0.0,
        0.0,
        0.0,
        1500.0,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
    )
    args = (
        1.0 / 1500.0 + 0.0j,
        0.1 / 1500.0 + 0.0j,
        0.05 / 1500.0 + 0.0j,
        1.2 / 1500.0 + 0.0j,
        2.0 + 0.0j,
        0.3 + 0.0j,
        -0.2 + 0.0j,
        1.5 + 0.0j,
        xi,
        eta,
        zeta,
        xi_out,
        eta_out,
        zeta_out,
        -1,
        0.2,
        -0.1,
        0.0,
        0.0,
        0.0,
        1500.0,
    )

    without_gradient = apply_reflection_curvature_correction(*args, 0.0, 0.0, 0.0)
    with_gradient = apply_reflection_curvature_correction(*args, 0.0, 0.0, 0.017)

    assert np.all(np.isfinite(np.asarray(with_gradient, dtype=np.complex128)))
    assert not np.allclose(np.asarray(with_gradient), np.asarray(without_gradient), atol=1.0e-12, rtol=0.0)


def test_bellhop3d_curvilinear_grid_uses_at_node_normal_derivatives():
    grid_x = np.array([-1.0, 0.0, 1.0])
    grid_y = np.array([-1.0, 0.0, 1.0])
    grid_z = np.array(
        [[x * x + 2.0 * x * y + 3.0 * y * y for x in grid_x] for y in grid_y],
        dtype=np.float64,
    )

    curvature = get_bathymetry_3d_curvature(0.2, 0.2, grid_x, grid_y, grid_z, True)
    regular = get_bathymetry_3d_curvature(0.2, 0.2, grid_x, grid_y, grid_z, False)
    np.testing.assert_allclose(curvature, (1.0, 2.0, 3.0), rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(regular, (0.0, 0.0, 0.0), rtol=0.0, atol=0.0)

    _, facet_dx, facet_dy = get_bathymetry_3d_z(0.2, 0.2, grid_x, grid_y, grid_z)
    normal = get_bathymetry_3d_reflection_normal(
        0.2, 0.2, grid_x, grid_y, grid_z, facet_dx, facet_dy, True
    )
    planar_normal = get_bathymetry_3d_reflection_normal(
        0.2, 0.2, grid_x, grid_y, grid_z, facet_dx, facet_dy, False
    )
    assert not np.allclose(normal, planar_normal)


def test_bellhop3d_curvature_matrix_changes_reflection_drt():
    empty = np.zeros(0, dtype=np.float64)
    xi = 0.20 / 1500.0
    eta = 0.10 / 1500.0
    zeta = 0.97 / 1500.0
    xi_out, eta_out, zeta_out, _ = reflect_ray_3d(
        xi, eta, zeta, -1, 0.0, 0.0,
        1.0, -1.0, 0.0, 0.0, 0.0, 1500.0,
        empty, empty, empty, empty, empty, empty,
    )
    args = (
        1.0 / 1500.0 + 0.0j, 0.1 / 1500.0 + 0.0j,
        0.05 / 1500.0 + 0.0j, 1.2 / 1500.0 + 0.0j,
        2.0 + 0.0j, 0.3 + 0.0j, -0.2 + 0.0j, 1.5 + 0.0j,
        xi, eta, zeta, xi_out, eta_out, zeta_out, -1, 0.0, 0.0,
    )
    planar = apply_reflection_curvature_correction(*args, 0.0, 0.0, 0.0, 1500.0, 0.0, 0.0, 0.0)
    curved = apply_reflection_curvature_correction(*args, 0.01, -0.003, 0.02, 1500.0, 0.0, 0.0, 0.0)

    assert np.all(np.isfinite(np.asarray(curved, dtype=np.complex128)))
    assert not np.allclose(curved, planar, atol=1.0e-12, rtol=0.0)


def test_bellhop3d_bottom_reflection_table_overrides_halfspace():
    empty = np.zeros(0, dtype=np.float64)
    table_angles = np.array([0.0, 90.0], dtype=np.float64)
    table_amp = np.array([0.5, 0.5], dtype=np.float64)
    table_phase = np.array([0.0, 0.0], dtype=np.float64)

    _, _, _, coeff = reflect_ray_3d(
        0.0,
        0.5 / 1500.0,
        0.5 / 1500.0,
        -1,
        0.0,
        0.0,
        1.8,
        1700.0,
        700.0,
        0.0,
        0.0,
        1500.0,
        empty,
        empty,
        empty,
        table_angles,
        table_amp,
        table_phase,
    )

    assert np.isclose(coeff, 0.5 + 0.0j)


def test_bellhop3d_rigid_surface_uses_positive_reflection():
    empty = np.zeros(0, dtype=np.float64)

    _, _, _, coeff = reflect_ray_3d(
        0.0,
        0.5 / 1500.0,
        -0.5 / 1500.0,
        1,
        0.0,
        0.0,
        1.8,
        1700.0,
        0.0,
        0.0,
        0.0,
        1500.0,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        1.0,
        -1.0,
        0.0,
        0.0,
        0.0,
    )

    assert np.isclose(coeff, 1.0 + 0.0j)


def test_bellhop3d_acoustic_surface_uses_halfspace_coefficient():
    empty = np.zeros(0, dtype=np.float64)

    _, _, _, coeff = reflect_ray_3d(
        0.0,
        0.5 / 1500.0,
        -0.5 / 1500.0,
        1,
        0.0,
        0.0,
        1.8,
        1700.0,
        0.0,
        0.0,
        0.0,
        1500.0,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        1.2,
        1300.0,
        0.0,
        0.0,
        0.0,
    )

    assert not np.isclose(coeff, -1.0 + 0.0j)
    assert not np.isclose(coeff, 1.0 + 0.0j)


def test_bellhop3d_bottom_vacuum_and_rigid_have_at_reflection_signs():
    empty = np.zeros(0, dtype=np.float64)
    args = (
        0.0,
        0.5 / 1500.0,
        0.5 / 1500.0,
        -1,
        0.0,
        0.0,
        1.0,
    )

    _, _, _, vacuum_coeff = reflect_ray_3d(
        *args,
        0.0,
        0.0,
        0.0,
        0.0,
        1500.0,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
    )
    _, _, _, rigid_coeff = reflect_ray_3d(
        *args,
        -1.0,
        0.0,
        0.0,
        0.0,
        1500.0,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
    )

    assert np.isclose(vacuum_coeff, -1.0 + 0.0j)
    assert np.isclose(rigid_coeff, 1.0 + 0.0j)


def test_bellhop3d_legacy_reflection_coef_uses_at_vacuum_rigid_signs():
    grazing = np.radians(30.0)

    vacuum_coeff = get_reflection_coef(grazing, 1.0, 1500.0, 1.0, 0.0, 0.0)
    rigid_coeff = get_reflection_coef(grazing, 1.0, 1500.0, 1.0, -1.0, 0.0)

    assert np.isclose(vacuum_coeff, -1.0 + 0.0j)
    assert np.isclose(rigid_coeff, 1.0 + 0.0j)


def test_bellhop3d_elastic_bottom_changes_halfspace_coefficient():
    empty = np.zeros(0, dtype=np.float64)
    args = (
        0.0,
        0.5 / 1500.0,
        0.5 / 1500.0,
        -1,
        0.0,
        0.0,
        1.8,
        1700.0,
    )

    _, _, _, fluid_coeff = reflect_ray_3d(
        *args,
        0.0,
        0.0,
        0.0,
        1500.0,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
    )
    _, _, _, elastic_coeff = reflect_ray_3d(
        *args,
        700.0,
        0.0,
        0.0,
        1500.0,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
    )

    assert not np.isclose(fluid_coeff, elastic_coeff)
