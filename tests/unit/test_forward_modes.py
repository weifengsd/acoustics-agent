"""Modal contracts, exact adapters and a real modal-only AT workflow."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from pyacoustics.forward import ForwardCapabilityError, ForwardOutput, ForwardRequest
from pyacoustics.forward_modes import ModeOutputControls, ModeGrid, ModeProfile
from pyacoustics.models import create_forward_model, compile_kraken_scenario, KrakenControls
from pyacoustics.execution import verify_result_receipt
from tests.unit.test_forward_at import scene, at_bin


MODES = ForwardRequest(frozenset({ForwardOutput.MODES}))
MIXED = ForwardRequest(ForwardRequest.coherent_field().outputs | {ForwardOutput.MODES})


def profile(frequency=80., count=2, depths=3):
    return ModeProfile(frequency, np.arange(depths, dtype=float), np.ones(count, complex),
        np.ones((count, depths), complex), count, 3, "explicit test normalization")


def test_ragged_tables_preserve_frequency_order_and_profile_local_dimensions():
    grid = ModeGrid(np.array([120., 80., 120.]), np.array([0., 1000.]),
        ((profile(120., 2, 3), profile(120., 1, 4)),
         (profile(80., 1, 5), profile(80., 3, 2)),
         (profile(120., 2, 3), profile(120., 1, 4)))).validate()
    assert grid.axes == ("frequency", "profile")
    assert grid.profiles[1][1].possibly_truncated
    assert not grid.profiles[0][0].possibly_truncated


@pytest.mark.parametrize("change", ["shape", "real_k", "real_phi", "depth_order", "frequency", "counts", "group", "normalization"])
def test_bad_modal_tables_cannot_be_delivered(change):
    p = profile()
    updates = {"shape":{"eigenfunctions":np.ones((3, 2),complex)},
        "real_k":{"wavenumbers_1pm":np.ones(2)}, "real_phi":{"eigenfunctions":np.ones((2, 3))},
        "depth_order":{"depths_m":np.array([0., 2., 1.])}, "frequency":{"frequency_hz":np.nan},
        "counts":{"available_mode_count":3}, "group":{"group_speeds_mps":(1., None)},
        "normalization":{"normalization":""}}
    with pytest.raises((TypeError, ValueError)): replace(p, **updates[change]).validate()


def test_native_modes_use_the_existing_solver_without_rescaling_and_keep_fields_identical():
    from pyacoustics.solvers.kraken import PyKraken
    s = scene(); model = create_forward_model("kraken", depth_step_m=.5, max_modes=100)
    field = model.run(s, ForwardRequest.coherent_field())
    mixed = model.run(s, MIXED); only = model.run(s, MODES)
    assert only.pressure is None and only.transmission_loss_db is None
    assert len(mixed.modes.profiles) == 2 and len(mixed.modes.profiles[0]) == 1
    np.testing.assert_array_equal(field.pressure, mixed.pressure)
    np.testing.assert_array_equal(field.transmission_loss_db, mixed.transmission_loss_db)
    for frequency, row, only_row in zip(s.frequency_grid_hz, mixed.modes.profiles, only.modes.profiles):
        p = row[0]
        raw = PyKraken(compile_kraken_scenario(replace(s,frequency_hz=frequency,frequencies_hz=None), KrakenControls(.5,100))).run_normal_modes()
        np.testing.assert_array_equal(p.wavenumbers_1pm, raw["wavenumbers"][:100])
        np.testing.assert_array_equal(p.eigenfunctions, raw["modes"][:100])
        np.testing.assert_array_equal(p.depths_m, raw["z_bins_mod"])
        np.testing.assert_array_equal(p.eigenfunctions, only_row[0].eigenfunctions)
        assert p.group_velocity_definition == raw["group_velocity_definition"]
        assert p.group_speeds_mps == tuple(raw["group_speeds"][:100])
    assert verify_result_receipt(mixed)
    changed = deepcopy(mixed); changed.modes.profiles[0][0].eigenfunctions[0,1] *= 2
    assert not verify_result_receipt(changed)
    with pytest.raises(TypeError, match="typed canonical ModeGrid"): replace(mixed,modes={}).validate()
    wrong = replace(mixed.modes, frequencies_hz=np.array([81.,120.]),
                    profiles=((replace(mixed.modes.profiles[0][0],frequency_hz=81.),),mixed.modes.profiles[1]))
    with pytest.raises(ValueError, match="modal frequency"): replace(mixed,modes=wrong).validate()


@pytest.mark.parametrize("provider", ["native", "at"])
def test_modal_budget_rejects_before_solver_execution(provider, monkeypatch):
    from pyacoustics.solvers.kraken import PyKraken, tl_parity
    def unexpected(*args, **kwargs): pytest.fail("solver ran before modal budget rejection")
    monkeypatch.setattr(PyKraken, "run_normal_modes", unexpected)
    monkeypatch.setattr(tl_parity, "run_at_tl_grid", unexpected)
    model = create_forward_model("kraken", provider=provider, mode_output_controls=ModeOutputControls(1e-7))
    with pytest.raises(ForwardCapabilityError, match="modal arrays"): model.run(scene(), MODES)


def test_modal_cap_and_source_independence_are_explicit():
    s = replace(scene(), frequency_hz=120., frequencies_hz=(120.,80.,120.))
    model = create_forward_model("kraken", depth_step_m=2., max_modes=2)
    a = model.run(s, MODES); s.source.depths = [75.]
    b = model.run(s, MODES)
    np.testing.assert_array_equal(a.modes.frequencies_hz, [120.,80.,120.])
    for row, other in zip(a.modes.profiles, b.modes.profiles):
        p = row[0]
        assert p.mode_count == 2 and p.available_mode_count >= 2 and p.possibly_truncated
        assert "unverified" in p.spectrum_status
        np.testing.assert_array_equal(p.eigenfunctions, other[0].eigenfunctions)
    with pytest.raises(ForwardCapabilityError): create_forward_model("snap", mode_output_controls=ModeOutputControls())
    with pytest.raises(ForwardCapabilityError): create_forward_model("ramgeo").run(s, MODES)


def test_at_modes_only_runs_without_field_and_matches_the_actual_mod_table(monkeypatch):
    from pyacoustics.solvers.external import ExternalSolver
    from pyacoustics.solvers.kraken.tl_parity import run_at_tl_grid
    s = scene(); bin_path = at_bin()
    model = create_forward_model("kraken",provider="at",depth_step_m=.5,max_modes=100,at_bin_path=bin_path)
    mixed = model.run(s, MIXED)
    np.testing.assert_array_equal(mixed.pressure, model.run(s,ForwardRequest.coherent_field()).pressure)
    config = compile_kraken_scenario(s, KrakenControls(.5,100)); config.solver.mesh_multiplier=[1,2,4,8,16]
    config.solver.frequencies_hz=list(s.frequency_grid_hz)
    raw = run_at_tl_grid(config,np.array(s.run_grid.ranges_m),np.array(s.run_grid.depths_m),
                         at_bin_path=bin_path,literal_receiver_grid=True)
    for row, data in zip(mixed.modes.profiles, raw.mode_data_by_frequency):
        np.testing.assert_array_equal(row[0].eigenfunctions, np.conj(data.modes[:100]))
        np.testing.assert_array_equal(row[0].wavenumbers_1pm, np.conj(data.wavenumbers_1pm[:100]))
        assert row[0].group_speeds_mps is None
    calls = []; command = ExternalSolver.run_command; available = ExternalSolver.is_available
    def capture(self,args,**kwargs):
        calls.append(args[0]); return command(self,args,**kwargs)
    monkeypatch.setattr(ExternalSolver,"run_command",capture)
    monkeypatch.setattr(ExternalSolver,"is_available",lambda self,name: False if name=="field" else available(self,name))
    only = model.run(s, MODES)
    assert calls and not any("field" in name for name in calls)
    assert only.pressure is None and set(only.provenance["binaries"]) == {"krakenc"}
    for a,b in zip(mixed.modes.profiles,only.modes.profiles):
        np.testing.assert_array_equal(a[0].eigenfunctions,b[0].eigenfunctions)
    assert verify_result_receipt(only)
