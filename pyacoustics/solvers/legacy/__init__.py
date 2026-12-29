"""Legacy format adapters shared by peer solver modules.

Lazy exports keep importing an individual solver independent of case discovery.
"""

__all__ = [
    "SAGACase",
    "SAGAExecutionSpec",
    "SAGALegacyForwardModel",
    "SAGAResponseKind",
    "load_saga_case",
]


def __getattr__(name):
    if name in {"SAGACase", "load_saga_case"}:
        from . import cases
        return getattr(cases, name)
    if name in {"SAGAExecutionSpec", "SAGALegacyForwardModel", "SAGAResponseKind"}:
        from . import adapters
        return getattr(adapters, name)
    raise AttributeError(name)
