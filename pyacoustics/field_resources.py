"""Provider-neutral admission for delivered field arrays, not process RSS."""
from dataclasses import dataclass
import math
import numpy as np


FIELD_FAMILIES={"pressure":("pressure",16),"transfer_function":("transfer_function",16),
    "transmission_loss":("transmission_loss_db",8),"intensity":("intensity",8)}


@dataclass(frozen=True)
class FieldOutputControls:
    """Logical bytes of P/TF/TL/I arrays; aliased observables count separately."""
    max_output_mib: float=256.
    max_field_cells: int=10_000_000

    def __post_init__(self):
        value=self.max_output_mib
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating)) or not np.isfinite(value) or value<=0:
            raise ValueError("FieldOutputControls max_output_mib must be finite and positive")
        count=self.max_field_cells
        if isinstance(count,(bool,np.bool_)) or not isinstance(count,(int,np.integer)) or count<1:
            raise ValueError("FieldOutputControls max_field_cells must be a positive integer")
        object.__setattr__(self,"max_output_mib",float(value));object.__setattr__(self,"max_field_cells",int(count))

    def admit(self,cells,logical_bytes):
        from .forward import ForwardCapabilityError
        if cells>self.max_field_cells:
            raise ForwardCapabilityError("Canonical field cell count exceeds FieldOutputControls.max_field_cells")
        if logical_bytes>self.max_output_mib*1024**2:
            raise ForwardCapabilityError("Canonical field arrays exceed FieldOutputControls.max_output_mib")


DEFAULT_FIELD_OUTPUT_CONTROLS=FieldOutputControls()


def _count(values,name,*,optional=False):
    if values is None and optional:return 1
    a=np.asarray(values)
    if a.ndim!=1 or not a.size or not np.issubdtype(a.dtype,np.number) or np.iscomplexobj(a) or not np.isfinite(a).all():
        raise ValueError(f"Field admission {name} requires a nonempty finite real coordinate vector")
    return int(a.size)


def field_output_plan(scenario,request,controls):
    """Count the Cartesian scene grid without allocating any field tensor."""
    if not isinstance(controls,FieldOutputControls):raise TypeError("field_output_controls requires FieldOutputControls")
    families=sorted(o.value for o in request.outputs if o.value in FIELD_FAMILIES)
    if not families:
        return {"requested_fields":[],"axis_counts":{},"field_cells":0,"estimated_logical_bytes":0}
    # Provider validation owns duplicated/physical/binding coordinates. This
    # layer counts primary requested axes without replacing those error gates.
    counts={"frequency":_count(scenario.frequency_grid_hz,"frequency"),
        "source_depth":_count(scenario.source.depths,"source_depth"),
        "source_x":_count(scenario.source.x,"source_x",optional=True),
        "source_y":_count(scenario.source.y,"source_y",optional=True),
        "bearing":_count(scenario.run_grid.bearings_deg,"bearing",optional=True),
        "receiver_depth":_count(scenario.run_grid.depths_m,"receiver_depth"),"range":_count(scenario.run_grid.ranges_m,"range")}
    cells=math.prod(counts.values())
    estimate=cells*sum(FIELD_FAMILIES[o][1] for o in families)
    controls.admit(cells,estimate)
    return {"requested_fields":families,"axis_counts":counts,"field_cells":cells,"estimated_logical_bytes":estimate,
        "estimate_dtype":"complex128 fields; float64 TL/intensity"}


def measure_field_output(result,plan,controls):
    """Recheck actual logical array storage before result/receipt publication."""
    fields={};cells=0
    for family,(name,_size) in FIELD_FAMILIES.items():
        value=getattr(result,name)
        if value is None:continue
        if not isinstance(value,np.ndarray):raise TypeError("Canonical field arrays must be numpy arrays for byte admission")
        cells=max(cells,int(value.size))
        fields[family]={"shape":list(value.shape),"dtype":value.dtype.str,"logical_bytes":int(value.nbytes)}
    logical_bytes=sum(item["logical_bytes"] for item in fields.values())
    controls.admit(cells,logical_bytes)
    return {"plan":plan,"actual_fields":fields,"actual_field_cells":cells,"actual_logical_bytes":logical_bytes,
        "limits":{"max_output_mib":controls.max_output_mib,"max_field_cells":controls.max_field_cells},
        "scope":"logical delivered P/TF/TL/I arrays; aliased observables count separately; excludes coordinates, modes/rays/arrivals, solver workspace, retained bases and RSS"}
