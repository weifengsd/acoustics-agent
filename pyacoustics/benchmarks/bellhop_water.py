"""2D water-loss pressure cases sharing the native/AT physical input."""
from pyacoustics.schema import (BellhopConfig, BoundaryCondition, EnvironmentModel,
    GeometryModel, ReceiverModel, SimulationConfig, SourceModel, SSPLayer, SSPModel)


def water_config(kind="c-linear", unit="M", loss=.001, absorption=None, beam="geometric_hat", step_m=1.):
    return SimulationConfig("2d-water-loss", 1000.,
        EnvironmentModel(SSPModel([SSPLayer(0.,1500.,attenuation=loss),
                                  SSPLayer(200.,1500.,attenuation=loss)], type=kind),
                         BoundaryCondition("rigid",depth=200.), attenuation_units=unit,
                         absorption_model=absorption),
        GeometryModel(SourceModel([100.]), ReceiverModel([500.,1000.,1500.,2000.],[50.,100.,150.])),
        BellhopConfig((-45.,45.),num_beams=201,step_size=step_m,beam_type=beam))
