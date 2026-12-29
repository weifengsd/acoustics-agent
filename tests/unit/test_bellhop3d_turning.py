"""Repeated receiver crossings and explicit box extent for returning rays."""
import os
from pathlib import Path

import numpy as np
import pytest

from pyacoustics.schema import SSPLayer, SSPModel, ReceiverModel
from pyacoustics.benchmarks.bellhop3d_returning import returning_h_config
from pyacoustics.solvers.bellhop3d.arrivals import compute_arrival_grid_3d
from pyacoustics.solvers.bellhop3d.core import PyBellhop3D


def returning_config():
    return returning_h_config((8760.,))


def test_grid_retains_multiple_crossings_from_the_same_ray(monkeypatch):
    config=returning_config()
    config.environment.ssp=SSPModel(type="c-linear",data=[SSPLayer(0.,1500.),SSPLayer(30000.,1500.)])
    config.geometry.receivers=ReceiverModel([500.],[100.])
    config.solver.elevation_angles=config.solver.azimuth_angles=(0.,0.)
    config.solver.num_elevation_beams=config.solver.num_azimuth_beams=1
    x=np.array([0.,1000.,0.,1000.]);zeros=np.zeros(4);q=np.array([0.,1000.,2000.,3000.])
    path=(x,zeros,np.full(4,100.),q,zeros,zeros,q,np.ones(4),zeros,np.arange(4)*2/3,
          zeros,np.full(4,1500.),zeros,np.zeros(4,int),np.array([0,0,1,1]),0,1,0.)
    monkeypatch.setattr(PyBellhop3D,"run_ray_tracing",lambda *a,**k:[path])
    record=compute_arrival_grid_3d(config).arrivals[0,0,0,0]
    np.testing.assert_allclose(record.delays,[1/3,1.,5/3])
    np.testing.assert_allclose(record.rcvr_azim_angles,[0.,180.,0.])
    np.testing.assert_array_equal(record.num_bottom_bounces,[0,1,1])


def test_explicit_box_keeps_ray_until_it_returns_inside_receiver_range():
    rays=PyBellhop3D(returning_config()).run_ray_tracing()
    center=rays[4]
    assert center[0].max()>2000.
    assert center[0][-1]<0.
    assert np.any(np.diff(center[0])<0)


@pytest.mark.parametrize("depth,count",[(5000.,6),(8760.,3)])
def test_returning_h_field_arrivals_match_at(depth,count):
    from pyacoustics.solvers.bellhop3d.arrival_parity import run_bellhop3d_arrival_parity
    root=os.environ.get("AT_INTEGRATION_ROOT")
    if not root:
        pytest.skip("AT_INTEGRATION_ROOT selects the returning-ray oracle")
    metrics=run_bellhop3d_arrival_parity(returning_h_config((depth,)),at_bin_path=Path(root)/"bin")
    assert metrics.at_count == metrics.native_count == count
    assert metrics.match_fraction==1.
    assert metrics.delay_max_abs_s<1e-3
    assert metrics.amplitude_median_relative_error<1e-3


def test_batched_depth_arrivals_equal_independent_queries():
    depths=[1000.,3000.,5000.,6000.,7000.,8760.,10000.]
    batch=compute_arrival_grid_3d(returning_h_config(depths))
    for iz,depth in enumerate(depths):
        single=compute_arrival_grid_3d(returning_h_config((depth,)))
        a,b=batch.arrivals[0,iz,0,0],single.arrivals[0,0,0,0]
        for name in ("delays","amplitudes","src_decl_angles","src_azim_angles","rcvr_decl_angles","rcvr_azim_angles","num_top_bounces","num_bottom_bounces"):
            np.testing.assert_allclose(getattr(a,name),getattr(b,name),rtol=1e-12,atol=1e-12)
    center=batch.arrivals[0,2,0,0]
    headings=center.rcvr_azim_angles[(center.src_decl_angles==60.) & (center.src_azim_angles==0.)]
    assert len(headings)==2
    assert np.any(abs(headings)<1.) and np.any(abs(headings)>179.)
