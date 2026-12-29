# Legacy Model Inputs

Each named model has a peer input file. EOF sidecars belong to their matching cases.
Load with `from pyacoustics.solvers.legacy import load_saga_case` and `load_saga_case(model, path)`.
These samples describe different environments and are not suitable for same-environment TL ranking.

Use [common ocean scenarios](../../pyacoustics/benchmarks/ocean.py) and the [parameter contract](../../docs/api/forward_interface.md) for comparative experiments.
No solver implementations live here; models remain peers under pyacoustics/solvers.
