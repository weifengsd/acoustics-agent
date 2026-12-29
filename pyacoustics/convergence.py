"""Controlled refinement studies for canonical field outputs.

Sampled stability is evidence about the supplied levels and receivers. It is
not a proof of continuum convergence, correctness, or complete physics.
"""
from dataclasses import dataclass
from copy import deepcopy
from collections.abc import Sequence
import math

import numpy as np

from .execution import controls_identity, identity_digest, verify_result_receipt
from .field_resources import FIELD_FAMILIES, FieldOutputControls, field_output_plan
from .forward import ForwardModel, ForwardOutput, ForwardRequest


@dataclass(frozen=True)
class FieldTolerance:
    output: ForwardOutput
    tolerance: float
    metric: str = 'relative_l2'

    def __post_init__(self):
        object.__setattr__(self,'output',ForwardOutput(self.output))
        if self.output.value not in FIELD_FAMILIES:
            raise ValueError('Refinement requires scalar field outputs')
        if self.metric not in {'relative_l2','mean_absolute','max_absolute'}:
            raise ValueError('Unknown refinement error metric')
        if self.output == ForwardOutput.TL and self.metric == 'relative_l2':
            raise ValueError('TL refinement requires an absolute dB metric')
        if isinstance(self.tolerance,(bool,np.bool_)) or not np.isfinite(self.tolerance) or self.tolerance<=0:
            raise ValueError('Refinement tolerance must be finite and positive')


@dataclass(frozen=True)
class RefinementAxis:
    control_path: tuple[str,...]
    direction: str = 'decrease'

    def __post_init__(self):
        object.__setattr__(self,'control_path',tuple(self.control_path))
        if not self.control_path or any(not isinstance(p,str) or not p for p in self.control_path):
            raise ValueError('Refinement control path must contain names')
        if self.direction not in {'decrease','increase'}:
            raise ValueError('Refinement direction must be decrease or increase')

    def value(self, model):
        value=controls_identity(model)
        for name in self.control_path:
            value=value[name] if isinstance(value,dict) else getattr(value,name)
        if isinstance(value,(bool,np.bool_)) or not np.isscalar(value) or not np.isreal(value) or not np.isfinite(value) or value<=0:
            raise ValueError('Refinement control must be a finite positive real scalar')
        return float(value)


@dataclass(frozen=True)
class FieldDifference:
    coarse_level: int
    fine_level: int
    errors: tuple[float,...]
    within_tolerances: bool


@dataclass(frozen=True)
class RefinementStudy:
    axis: RefinementAxis
    control_values: tuple[float,...]
    criteria: tuple[FieldTolerance,...]
    results: tuple
    adjacent: tuple[FieldDifference,...]
    against_finest: tuple[FieldDifference,...]
    sampled_stable: bool
    retained_field_bytes: int
    input_sha256: str


def _coordinate_identity(result):
    return identity_digest({name:getattr(result,name) for name in
        ('field_axes','frequencies_hz','frequency_hz','source_x_m','source_y_m',
         'source_depths_m','receiver_depths_m','ranges_m','bearings_deg')})


def _implementation_identity(result):
    receipt=result.provenance['execution_receipt']
    binaries=[]
    def collect(value):
        if isinstance(value,dict):
            for name,item in value.items():
                if name=='execution_receipt':continue
                if name in {'binary','binaries'}:binaries.append(item)
                else:collect(item)
        elif isinstance(value,(list,tuple)):
            for item in value:collect(item)
    collect(result.provenance)
    return identity_digest({'implementation':receipt['implementation'],'runtime':receipt['runtime'],
        'entrypoint':receipt['entrypoint'],'external_binaries':binaries})


def field_difference(coarse,fine,criteria,*,coarse_level=0,fine_level=1):
    """Compare all field cells; do not mask shadows or fit gain/phase."""
    if _coordinate_identity(coarse)!=_coordinate_identity(fine):
        raise ValueError('Refinement result coordinates or axis order changed')
    errors=[]
    for criterion in criteria:
        name=FIELD_FAMILIES[criterion.output.value][0]
        left,right=getattr(coarse,name),getattr(fine,name)
        if left is None or right is None or left.shape!=right.shape:
            raise ValueError('Refinement field is absent or has changed shape')
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError('Refinement fields must be finite')
        # Scaling avoids overflow in squared norms and does not modify data.
        scale=float(max(np.max(abs(left)),np.max(abs(right))))
        if criterion.metric=='relative_l2':
            if scale==0.:error=0.
            else:
                a,b=left/scale,right/scale;denominator=float(np.linalg.norm(b.ravel()))
                error=float(np.linalg.norm((a-b).ravel())/denominator) if denominator else math.inf
        else:
            delta=abs(left-right)
            error=float(np.mean(delta) if criterion.metric=='mean_absolute' else np.max(delta))
        errors.append(error)
    return FieldDifference(coarse_level,fine_level,tuple(errors),
        all(error<=criterion.tolerance for error,criterion in zip(errors,criteria)))


def run_refinement_study(scenario,models,axis,criteria,*,max_levels=16,max_retained_mib=256.):
    """Run every explicit level of one provider with a fixed physical scene.

    The caller declares which control refines accuracy. Its values must change
    strictly in the declared direction. Two final adjacent comparisons must
    satisfy every threshold. This does not infer Richardson order or accuracy.
    """
    if not isinstance(models,Sequence) or len(models)<3:
        raise ValueError('Refinement requires an explicit sequence of at least three models')
    if isinstance(max_levels,bool) or not isinstance(max_levels,int) or max_levels<3 or len(models)>max_levels:
        raise ValueError('Refinement level count exceeds a valid max_levels')
    if not isinstance(axis,RefinementAxis):raise TypeError('axis requires RefinementAxis')
    criteria=tuple(criteria)
    if not criteria or any(not isinstance(c,FieldTolerance) for c in criteria):
        raise TypeError('criteria requires FieldTolerance entries')
    if len({c.output for c in criteria})!=len(criteria):raise ValueError('Duplicate refinement output criterion')
    if any(not isinstance(m,ForwardModel) for m in models):raise TypeError('Refinement levels require ForwardModel instances')
    if len({m.model_id for m in models})!=1 or len({type(m) for m in models})!=1:
        raise ValueError('A refinement study must retain the same provider/model implementation')
    values=tuple(axis.value(m) for m in models)
    direction=1 if axis.direction=='increase' else -1
    if any(direction*(b-a)<=0 for a,b in zip(values,values[1:])):
        raise ValueError('Refinement control must change strictly in the declared direction')
    normalized=[]
    for model in models:
        controls=deepcopy(controls_identity(model));cursor=controls
        for name in axis.control_path[:-1]:cursor=cursor[name] if isinstance(cursor,dict) else getattr(cursor,name)
        if isinstance(cursor,dict):cursor[axis.control_path[-1]]=None
        else:object.__setattr__(cursor,axis.control_path[-1],None)
        normalized.append(identity_digest(controls))
    if len(set(normalized))!=1:
        raise ValueError('Numerical controls other than the declared refinement axis changed')
    request=ForwardRequest(frozenset(c.output for c in criteria))
    if any(not m.supports(request) for m in models):raise ValueError('A refinement model cannot provide the requested fields')
    budget=FieldOutputControls(max_output_mib=max_retained_mib)
    # Bound all four logical field families, including provider extras/aliases.
    all_fields=ForwardRequest(frozenset(ForwardOutput(k) for k in FIELD_FAMILIES))
    plan=field_output_plan(scenario,all_fields,budget)
    budget.admit(plan['field_cells'],plan['estimated_logical_bytes']*len(models))
    before=identity_digest(scenario);results=[];retained=0
    for model in models:
        result=model.run(scenario,request)
        if not verify_result_receipt(result):raise RuntimeError('Refinement result has no valid execution receipt')
        if identity_digest(scenario)!=before:raise RuntimeError('Physical scenario changed during refinement')
        retained+=sum(getattr(result,name).nbytes for name,_ in FIELD_FAMILIES.values() if getattr(result,name) is not None)
        budget.admit(plan['field_cells'],retained)
        if results:
            if _implementation_identity(result)!=_implementation_identity(results[0]):
                raise ValueError('Refinement implementation, runtime or external binary changed')
            if _coordinate_identity(result)!=_coordinate_identity(results[0]):raise ValueError('Refinement result coordinates changed')
            for key in ('phase_convention','pressure_reference','intensity_reference'):
                if result.diagnostics.get(key)!=results[0].diagnostics.get(key):raise ValueError('Refinement field convention changed')
        results.append(result)
    if any(not verify_result_receipt(r) for r in results):raise RuntimeError('An earlier refinement result changed during later execution')
    adjacent=tuple(field_difference(a,b,criteria,coarse_level=i,fine_level=i+1) for i,(a,b) in enumerate(zip(results,results[1:])))
    finest=tuple(field_difference(r,results[-1],criteria,coarse_level=i,fine_level=len(results)-1) for i,r in enumerate(results[:-1]))
    return RefinementStudy(axis,values,criteria,tuple(results),adjacent,finest,
        all(d.within_tolerances for d in adjacent[-2:]),retained,before)
