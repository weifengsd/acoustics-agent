"""Human-approved supplemental gates; raw AT tests and failures remain separate."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pytest
from pyacoustics.config import ConfigLoader
from pyacoustics.simulation import Simulation
from pyacoustics.solvers.bellhop3d.tl_parity import compute_native_tl_grid_3d, compare_tl_grids_3d

FIXTURES=Path(__file__).resolve().parents[1]/'fixtures/s1_supplemental_2026_10_12'
MANIFEST=json.loads((FIXTURES/'manifest.json').read_text())

@pytest.mark.parametrize('case',MANIFEST['cases'],ids=lambda row:row['id'])
def test_approved_original_scene_supplemental_reference(case):
    approval=FIXTURES/MANIFEST['approval_file']
    assert hashlib.sha256(approval.read_bytes()).hexdigest()==MANIFEST['approval_sha256']
    assert json.loads(approval.read_text())['raw_failures_preserved']
    path=FIXTURES/case['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==case['sha256']
    config=ConfigLoader.from_dict(case['configuration'])
    with np.load(path,allow_pickle=False) as data:
        ranges=data['ranges_m'];depths=data['depths_m'];bearings=data['bearings_deg']
        if case['id']=='grain-original':
            native=compute_native_tl_grid_3d(config,bearings,ranges,depths)
            reference=data['reference_tl']
            assert native.shape==reference.shape==(1,1,2)
            np.testing.assert_array_equal(ranges,[500.,1000.])
            np.testing.assert_array_equal(depths,[100.])
            np.testing.assert_array_equal(bearings,[0.])
            assert config.solver.num_elevation_beams==81
            assert config.solver.step_size==10.
            metrics=compare_tl_grids_3d(reference,native,active_tl_max_db=190.)
            assert metrics.mae_db<1e-4
        else:
            np.testing.assert_array_equal(ranges,np.linspace(0.,10000.,100))
            np.testing.assert_array_equal(depths,np.linspace(0.,5000.,100))
            np.testing.assert_array_equal(bearings,[0.])
            simulation=Simulation(config)
            simulation.compute_coherent_tl_3d_receiver_grid(theta_grid_deg=bearings,r_grid=ranges,z_grid=depths)
            native=simulation._coherent_pressure_receiver_grid_3d[0][0]
            reference=data['reference_pressure']
            assert native.shape==reference.shape==(100,100)
            assert np.isfinite(native).all() and np.isfinite(reference).all()
            error=np.linalg.norm(native-reference)/np.linalg.norm(reference)
            assert error<=1e-3
