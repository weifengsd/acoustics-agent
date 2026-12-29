"""A smooth horizontal gradient that returns rays through a receiver ring."""
import numpy as np

from pyacoustics.schema import (SSPLayer, SSPModel, BoundaryCondition, EnvironmentModel,
    SourceModel, ReceiverModel, GeometryModel, SimulationConfig, Bellhop3DConfig)


def returning_h_config(depths=(5000.,)):
    x=np.array([-4000.,4000.])
    speeds=np.broadcast_to((1500.+.1*x)[:,None,None],(2,2,2)).copy()
    return SimulationConfig(project="horizontal-gradient returning rays",frequency=50.,
        environment=EnvironmentModel(ssp=SSPModel(type="hexahedral-3d",
            data=[SSPLayer(0.,1500.),SSPLayer(30000.,1500.)],x=x.tolist(),y=x.tolist(),
            z=[0.,30000.],c=speeds.tolist()),bottom=BoundaryCondition(type="rigid",depth=30000.)),
        geometry=GeometryModel(SourceModel([100.]),ReceiverModel([1000.],list(depths))),
        solver=Bellhop3DConfig((50.,70.),(-1.,1.),num_elevation_beams=3,num_azimuth_beams=3,
            step_size=10.,box_x=3000.,box_y=1000.,box_z=25000.,receiver_bearings=[0.]))
