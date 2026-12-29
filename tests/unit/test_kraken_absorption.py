import numpy as np
import pytest

from pyacoustics.solvers.attenuation import volume_attenuation_db_per_km
from pyacoustics.solvers.kraken.material import KrakenWaterProfile,boundary_losses
from pyacoustics.solvers.kraken.core import complex_sound_speed
from pyacoustics.solvers.external import KrakenExternal
from tools.audit_kraken_material import scenario


@pytest.mark.parametrize("model",["thorp","francois-garrison"])
@pytest.mark.parametrize("kind",["c-linear","n2-linear","spline","pchip"])
def test_volume_loss_is_added_to_complex_nodes_before_interpolation(model,kind):
    config=scenario(kind)
    config.environment.absorption_model=model
    config.frequency=400.
    profile=KrakenWaterProfile(config.environment,config.frequency)
    volume=volume_attenuation_db_per_km(config.environment,config.frequency)
    speeds=np.asarray([p.c for p in config.environment.ssp.data])
    explicit=np.asarray([p.attenuation for p in config.environment.ssp.data])
    expected=explicit*speeds/(8.6858896*2*np.pi)+volume*speeds**2/(8685.8896*2*np.pi*config.frequency)
    np.testing.assert_allclose(-profile.nodes.imag,expected,rtol=2e-14,atol=1e-13)


@pytest.mark.parametrize("model",["thorp","francois-garrison"])
def test_at_global_volume_law_includes_actual_halfspace_p_and_s(model):
    config=scenario("c-linear")
    config.environment.absorption_model=model
    boundary=config.environment.bottom
    boundary.c_s=520.
    boundary.attenuation_s=.35
    volume=volume_attenuation_db_per_km(config.environment,config.frequency)
    losses=boundary_losses(config.environment,boundary,config.frequency)
    for speed,explicit,loss in zip([boundary.c_p,boundary.c_s],[.5,.35],losses):
        actual=complex_sound_speed(speed,loss)
        imaginary=speed*explicit/(8.6858896*2*np.pi)+volume*speed**2/(8685.8896*2*np.pi*config.frequency)
        np.testing.assert_allclose(actual,speed-1j*imaginary,rtol=1e-14,atol=1e-13)


@pytest.mark.parametrize("model,suffix",[("thorp","T"),("francois-garrison","F")])
def test_volume_only_requires_complex_oracle_and_preserves_broadband_flag(tmp_path,model,suffix):
    from pyacoustics.solvers.external_io import generate_at_kraken_env
    config=scenario("c-linear")
    for point in config.environment.ssp.data:
        point.attenuation=0.
    config.environment.bottom.attenuation_p=0.
    config.environment.absorption_model=model
    config.solver.frequencies_hz=[200.,400.]
    assert KrakenExternal._needs_krakenc(config)
    path=tmp_path/"case.env"
    generate_at_kraken_env(config,path)
    lines=path.read_text().splitlines()
    assert lines[3]==f"'CVW{suffix} B'"
    if model=="francois-garrison":
        assert lines[4]=="20.0 35.0 8.0 0.0 /"


def test_reused_solver_recomputes_volume_rate_when_frequency_and_model_change():
    from pyacoustics.solvers.kraken import PyKraken
    config=scenario("n2-linear")
    config.environment.absorption_model="thorp"
    reused=PyKraken(config)
    first=reused.run_normal_modes()
    config.frequency=400.
    config.environment.absorption_model="francois-garrison"
    config.environment.absorption_temperature_c=14.5
    config.environment.absorption_depth_m=110.
    actual=reused.run_normal_modes()
    expected=PyKraken(config).run_normal_modes()
    np.testing.assert_array_equal(actual["complex_roots"],expected["complex_roots"])
    np.testing.assert_array_equal(actual["tl_grid"],expected["tl_grid"])
    assert actual["water_material"]["volume_db_per_km"]!=first["water_material"]["volume_db_per_km"]
    assert actual["water_material"]["volume_scope"]=="AT-global-water-and-halfspaces"


@pytest.mark.parametrize("field,value",[("absorption_temperature_c",-273.),("absorption_salinity_psu",-1.),
    ("absorption_ph",np.nan),("absorption_depth_m",-1.)])
def test_invalid_fg_parameters_reject_in_native_and_export_before_writing(tmp_path,field,value):
    from pyacoustics.solvers.external_io import generate_at_kraken_env
    config=scenario("c-linear")
    config.environment.absorption_model="francois-garrison"
    setattr(config.environment,field,value)
    with pytest.raises(ValueError,match="Francois-Garrison"):
        KrakenWaterProfile(config.environment,config.frequency)
    path=tmp_path/"case.env"
    with pytest.raises(ValueError,match="Francois-Garrison"):
        generate_at_kraken_env(config,path)
    assert not path.exists()


@pytest.mark.parametrize("model",["thorp","francois-garrison"])
def test_analytic_munk_adds_volume_to_actual_speed_not_placeholder(model):
    from pyacoustics.schema import SSPLayer
    from pyacoustics.environment import evaluate_analytic_munk_ssp
    config=scenario("c-linear")
    config.environment.ssp.type="analytic"
    config.environment.ssp.data=[SSPLayer(220.,0.)]
    config.environment.absorption_model=model
    profile=KrakenWaterProfile(config.environment,config.frequency)
    depths=np.asarray([0.,50.,110.,220.])
    real=np.asarray([evaluate_analytic_munk_ssp(z)[0] for z in depths])
    volume=volume_attenuation_db_per_km(config.environment,config.frequency)
    expected=real-1j*volume*real**2/(8685.8896*2*np.pi*config.frequency)
    np.testing.assert_allclose(profile.sample(depths),expected,rtol=1e-14,atol=1e-13)
