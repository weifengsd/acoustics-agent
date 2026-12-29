"""Per-solve RAMGeo matrix retention limits; not a workspace or RSS bound."""
from collections import OrderedDict
import numpy as np


def validate_cache_limits(max_entries, max_state_mib):
    if max_entries is not None and (isinstance(max_entries,(bool,np.bool_)) or not isinstance(max_entries,(int,np.integer)) or max_entries<1):
        raise ValueError('max_cached_march_matrices must be a positive integer or None')
    if max_state_mib is not None and (isinstance(max_state_mib,(bool,np.bool_)) or not np.isscalar(max_state_mib) or np.iscomplexobj(max_state_mib)
            or not np.isfinite(max_state_mib) or max_state_mib<=0):
        raise ValueError('max_matrix_state_mib must be finite and positive or None')


def matrix_retention_plan(maximum_depth, depth_step, terms, max_entries, max_state_mib):
    validate_cache_limits(max_entries,max_state_mib)
    if isinstance(terms,(bool,np.bool_)) or not isinstance(terms,(int,np.integer)) or terms<1:
        raise ValueError('RAMGeo matrix plan requires a positive integer Pade term count')
    ratio=maximum_depth/depth_step
    if not np.isfinite(ratio) or ratio<2:raise ValueError('RAMGeo depth grid is not representable')
    size=int(ratio-.5)+2
    # Six complex128 tridiagonal arrays, three float64 factor vectors,
    # one complex128 wavenumber vector, and two complex128 Pade vectors.
    per_entry=size*(96*terms+40)+32*terms
    capacity=None if max_entries is None else int(max_entries)
    if max_state_mib is not None:
        numerator,denominator=float(max_state_mib).as_integer_ratio()
        budget=numerator*2**20//denominator
        if per_entry>budget:raise MemoryError('RAMGeo single matrix state exceeds retention budget before depth-grid allocation')
        by_bytes=budget//per_entry
        capacity=by_bytes if capacity is None else min(capacity,by_bytes)
    return {'depth_grid_points':size,'per_entry_upper_bytes':per_entry,'effective_capacity':capacity,
        'max_cached_march_matrices':max_entries,'max_matrix_state_mib':max_state_mib,
        'scope':'retained march matrices and coefficient vectors only; excludes startup matrix, rebuilding scratch, acoustic profile, fields, Python objects and RSS'}


class MarchMatrixCache:
    def __init__(self,plan):
        self.plan=plan;self.data=OrderedDict();self.hits=0;self.misses=0;self.evictions=0;self.peak_entries=0

    def get(self,key):
        if key not in self.data:self.misses+=1;return None
        self.hits+=1;self.data.move_to_end(key);return self.data[key]

    def put(self,key,value):
        capacity=self.plan['effective_capacity']
        if key in self.data:del self.data[key]
        if capacity is not None:
            while len(self.data)>=capacity:self.data.popitem(last=False);self.evictions+=1
        self.data[key]=value;self.peak_entries=max(self.peak_entries,len(self.data))

    def diagnostics(self):
        return {**self.plan,'hits':self.hits,'misses':self.misses,'evictions':self.evictions,'peak_entries':self.peak_entries,
            'peak_retained_upper_bytes':self.peak_entries*self.plan['per_entry_upper_bytes']}
