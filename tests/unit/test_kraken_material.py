import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from pyacoustics.environment import at_pchip_coefficients
from pyacoustics.solvers.kraken.material import KrakenWaterProfile
from tools.audit_kraken_material import scenario


@pytest.mark.parametrize("kind",["c-linear","n2-linear","spline","pchip"])
def test_complex_profile_matches_interpolation_of_complex_material(kind):
    config=scenario(kind,3.)
    profile=KrakenWaterProfile(config.environment,config.frequency)
    depths=np.asarray([0.,17.,55.,100.,180.,220.])
    nodes=np.asarray([p.c*(1-1j*p.attenuation/(8.6858896*2*np.pi)) for p in config.environment.ssp.data])
    coordinates=np.asarray([p.depth for p in config.environment.ssp.data])
    if kind=="c-linear":
        expected=np.interp(depths,coordinates,nodes)
    elif kind=="n2-linear":
        expected=1/np.sqrt(np.interp(depths,coordinates,1/nodes**2))
        real_only=1/np.sqrt(np.interp(depths,coordinates,1/nodes.real**2))
        assert np.max(abs(expected.real-real_only))>1e-3
    elif kind=="spline":
        expected=CubicSpline(coordinates,nodes,bc_type="not-a-knot")(depths)
    else:
        coefficients=at_pchip_coefficients(coordinates,nodes)
        i=np.clip(np.searchsorted(coordinates,depths,side="left")-1,0,len(nodes)-2)
        x=depths-coordinates[i]
        expected=coefficients[3,i]+x*(coefficients[2,i]+x*(coefficients[1,i]+x*coefficients[0,i]))
    np.testing.assert_allclose(profile.sample(depths),expected,rtol=2e-14,atol=1e-12)


@pytest.mark.parametrize("unit,value",[("W",.15),("N",.002),("M",.01),("F",.15),("Q",200.),("L",.003)])
def test_node_units_follow_independent_crci_formulas(unit,value):
    config=scenario("c-linear",unit=unit)
    for point in config.environment.ssp.data:
        point.attenuation=value
    speeds=np.asarray([p.c for p in config.environment.ssp.data])
    profile=KrakenWaterProfile(config.environment,config.frequency)
    omega=2*np.pi*config.frequency
    db=8.6858896
    expected={"W":value*speeds/(db*2*np.pi),"N":value*speeds**2/omega,
        "M":value*speeds**2/(db*omega),"F":value*speeds**2/(db*2*np.pi*1000),
        "Q":speeds/(2*value),"L":value*speeds}[unit]
    np.testing.assert_allclose(-profile.nodes.imag,expected,rtol=2e-9,atol=1e-12)


def equivalent_input(rate,speed,frequency,unit):
    return {"W":rate,"N":rate*frequency/(8.6858896*speed),"M":rate*frequency/speed,
        "F":rate*1000/speed,"Q":8.6858896*np.pi/rate,"L":rate/(8.6858896*2*np.pi)}[unit]


@pytest.mark.parametrize("unit",["N","M","F","Q","L"])
def test_native_modes_and_halfspace_metadata_use_actual_input_unit(unit):
    from pyacoustics.solvers.kraken import PyKraken
    base=scenario("n2-linear")
    converted=scenario("n2-linear",unit=unit)
    for point in converted.environment.ssp.data:
        point.attenuation=equivalent_input(point.attenuation,point.c,converted.frequency,unit)
    bottom=converted.environment.bottom
    bottom.attenuation_p=equivalent_input(bottom.attenuation_p,bottom.c_p,converted.frequency,unit)
    expected=PyKraken(base).run_normal_modes()
    actual=PyKraken(converted).run_normal_modes()
    np.testing.assert_allclose(actual["complex_roots"],expected["complex_roots"],rtol=2e-8,atol=1e-10)
    np.testing.assert_allclose(actual["modes"],expected["modes"],rtol=2e-6,atol=1e-9)
    np.testing.assert_allclose(actual["mode_metadata"]["bottom"]["c_p"],expected["mode_metadata"]["bottom"]["c_p"],rtol=1e-12)


@pytest.mark.parametrize("unit",["N","M","F","W","Q","L"])
def test_env_keeps_unit_and_original_values(tmp_path,unit):
    from pyacoustics.solvers.external_io import generate_at_kraken_env
    config=scenario("pchip",unit=unit)
    path=tmp_path/"case.env"
    generate_at_kraken_env(config,path)
    assert path.read_text().splitlines()[3]==f"'PV{unit}'"
    assert f"{config.environment.ssp.data[0].attenuation} 0.0 /" in path.read_text()


@pytest.mark.parametrize("value",[-.1,np.nan,np.inf])
def test_invalid_water_loss_rejected(value):
    config=scenario("c-linear")
    config.environment.ssp.data[0].attenuation=value
    with pytest.raises(ValueError,match="speeds and loss"):
        KrakenWaterProfile(config.environment,config.frequency)


def test_unknown_volume_absorption_rejected_by_both_paths(tmp_path):
    from pyacoustics.solvers.kraken import PyKraken
    from pyacoustics.solvers.external_io import generate_at_kraken_env
    config=scenario("c-linear")
    config.environment.absorption_model="unknown"
    with pytest.raises(ValueError,match="absorption model"):
        PyKraken(config)
    with pytest.raises(ValueError,match="absorption model"):
        generate_at_kraken_env(config,tmp_path/"case.env")
    assert not (tmp_path/"case.env").exists()


def test_spline_gain_is_rejected_instead_of_clipping_the_imaginary_speed():
    config=scenario("spline")
    for point,loss in zip(config.environment.ssp.data,[0.,1.,0.,0.,0.]):
        point.attenuation=loss
    profile=KrakenWaterProfile(config.environment,config.frequency)
    with pytest.raises(ValueError,match="active water loss"):
        profile.sample(np.linspace(0.,220.,1001))


@pytest.mark.parametrize("unit",["m","BAD"])
def test_unsupported_units_do_not_silently_become_w(unit,tmp_path):
    from pyacoustics.solvers.external_io import generate_at_kraken_env
    config=scenario("c-linear",unit=unit)
    with pytest.raises(ValueError,match="attenuation_units"):
        KrakenWaterProfile(config.environment,config.frequency)
    with pytest.raises(ValueError,match="attenuation_units"):
        generate_at_kraken_env(config,tmp_path/"case.env")


def test_reused_solver_refreshes_frequency_units_and_interpolant():
    from pyacoustics.solvers.kraken import PyKraken
    config=scenario("c-linear")
    model=PyKraken(config)
    model.run_normal_modes()
    config.frequency=210.
    config.environment.ssp.type="n2-linear"
    config.environment.attenuation_units="M"
    for point in config.environment.ssp.data:
        point.attenuation*=.02
    config.environment.bottom.attenuation_p=.006
    reused=model.run_normal_modes()
    fresh=PyKraken(config).run_normal_modes()
    np.testing.assert_array_equal(reused["complex_roots"],fresh["complex_roots"])
    np.testing.assert_array_equal(reused["tl_grid"],fresh["tl_grid"])
    assert reused["water_material"]["ssp_type"]=="n2-linear"
    assert reused["water_material"]["input_attenuation_units"]=="M"


@pytest.mark.parametrize("nodes",[1,2])
def test_lossless_analytic_munk_preserves_placeholder_nodes(nodes):
    from pyacoustics.schema import SSPLayer
    from pyacoustics.environment import evaluate_analytic_munk_ssp
    config=scenario("c-linear")
    config.environment.ssp.type="analytic"
    config.environment.ssp.data=[SSPLayer(220.,0.)] if nodes==1 else [SSPLayer(0.,0.),SSPLayer(220.,0.)]
    profile=KrakenWaterProfile(config.environment,config.frequency)
    depths=np.asarray([0.,50.,130.,220.])
    expected=np.asarray([evaluate_analytic_munk_ssp(z)[0] for z in depths],dtype=complex)
    np.testing.assert_array_equal(profile.sample(depths),expected)
