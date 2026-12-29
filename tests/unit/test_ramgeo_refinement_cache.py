"""Canonical JSON cache matching and rejection before numerical reuse."""
from dataclasses import asdict
import json

import numpy as np
import pytest

from pyacoustics.benchmarks.ocean import ocean_case
from pyacoustics.benchmarks.runner import collect_benchmark_provenance
from tools import audit_ramgeo_startup as audit


@pytest.mark.parametrize("bad",[None,"source","shape","finite"])
def test_refinement_cache_uses_matching_scenes_and_validated_fields(tmp_path,monkeypatch,bad):
    scene=ocean_case("pekeris100")
    controls=dict(depth_step_m=.625,range_step_m=50.,pade_terms=20,bottom_padding_m=2000.,
        interface_scheme="nodal-fluid",pade_precision="extended",startup_range_step_m=3.125,startup_range_m=10000.)
    provenance=collect_benchmark_provenance(suite="unit-cache",at_bin_path=None)
    if bad=="source":provenance["python_source_sha256"]="mismatched"
    cache=tmp_path/"cache";cache.mkdir()
    payload={"provenance":provenance,"cases":[{"scenario":asdict(scene),"rows":[{
        "controls":controls,"pressure_key":"field","elapsed_s":2.}]}]}
    (cache/"refinement.json").write_text(json.dumps(payload))
    shape=(1,1,3,len(scene.run_grid.ranges_m)) if bad!="shape" else (1,1,1,1)
    field=np.ones(shape,complex)
    if bad=="finite":field.flat[0]=np.nan
    np.savez_compressed(cache/"pressure.npz",field=field)
    output=tmp_path/"output"
    monkeypatch.setattr(audit,"create_forward_model",lambda *a,**k:pytest.fail("matching cache should not invoke a solver"))
    monkeypatch.setattr("sys.argv",["audit","--output",str(output),"--cases","pekeris100",
        "--range-steps","3.125","--startup-range","10000","--march-step","50",
        "--pade-series","20","--pade-precision","extended","--cache-from",str(cache)])
    if bad is not None:
        with pytest.raises(ValueError,match="cache|Cached"):audit.main()
    else:
        audit.main()
        result=json.loads((output/"refinement.json").read_text())
        row=result["cases"][0]["rows"][0]
        assert row["elapsed_s"] is None
        assert row["original_elapsed_s"]==2.
        assert row["cache_source"]==str(cache)
