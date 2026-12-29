"""Execution receipts for canonical models; no solver cache or physics fallback."""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from functools import wraps
from hashlib import sha256
from importlib import metadata, resources
import marshal
from pathlib import Path
import platform
import struct
import sys

import numpy as np


SCHEMA = "forward-execution-receipt-1"
VOLATILE = frozenset({"runtime_s", "elapsed_s", "wall_time_s", "started_at", "finished_at",
    "shd_sha256", "prt_sha256", "output_artifact_sha256"})
CONTROL_ATTRIBUTES = ("controls", "_solver", "_mode_addition", "_arrival_controls", "_ray_output_controls", "_mode_output_controls", "field_output_controls", "wrapped_model_controls",
    "timeout_s", "max_output_mib", "max_external_runs", "max_guard_points", "receiver_grid_policy",
    "source_batch_policy", "arrival_grid_policy", "at_bin_path", "_execution", "_parameter_values", "_execution_sha256")


def identity_digest(value):
    """Hash typed values without repr, array pointer bytes or a full array copy.

    Lists and ndarrays intentionally retain distinct representations. This is
    a conservative execution identity, separate from scenario value equality.
    """
    digest = sha256()
    def token(data):
        digest.update(len(data).to_bytes(8, "big")); digest.update(data)
    def visit(item):
        if is_dataclass(item) and not isinstance(item, type):
            token((type(item).__module__ + "." + type(item).__qualname__).encode())
            visit(len(fields(item)))
            for field in fields(item): token(field.name.encode()); visit(getattr(item, field.name))
        elif isinstance(item, Enum): visit(item.value)
        elif item is None: token(b"none")
        elif isinstance(item, (bool, np.bool_)): token(b"true" if item else b"false")
        elif isinstance(item, (int, np.integer)): token(b"int"); token(str(int(item)).encode())
        elif isinstance(item, np.floating) and item.dtype.itemsize > 8:
            token(b"extended-float"); token(item.dtype.str.encode())
            token(np.format_float_scientific(item, unique=True, trim="k").encode())
        elif isinstance(item, (float, np.floating)): token(b"float"); token(struct.pack(">d", float(item)))
        elif isinstance(item, (complex, np.complexfloating)): token(b"complex"); visit(item.real); visit(item.imag)
        elif isinstance(item, (str, Path)): token(b"str"); token(str(item).encode())
        elif isinstance(item, np.ndarray):
            token(b"array"); token(item.dtype.str.encode()); visit(item.shape)
            if item.dtype.hasobject or (item.dtype.kind == "f" and item.dtype.itemsize > 8) or (item.dtype.kind == "c" and item.dtype.itemsize > 16):
                for element in item.flat: visit(element)
            else:
                # Buffer at most 64K elements. A transposed field must not
                # allocate a second complete tensor merely to compute a hash.
                iterator = np.nditer(item, flags=["external_loop", "buffered", "zerosize_ok"],
                    op_flags=["readonly"], order="C", buffersize=65536)
                for block in iterator: digest.update(block.tobytes(order="C"))
        elif isinstance(item, Mapping):
            token(b"mapping"); visit(len(item))
            if any(not isinstance(key, str) for key in item): raise TypeError("Identity mapping keys must be strings")
            for key in sorted(item): token(key.encode()); visit(item[key])
        elif isinstance(item, (tuple, list)):
            token(b"tuple" if isinstance(item, tuple) else b"list"); visit(len(item))
            for element in item: visit(element)
        else: raise TypeError(f"Unsupported execution identity type: {type(item).__name__}")
    visit(value)
    return digest.hexdigest()


def source_identity():
    """Conservative identity of every Python source in the owning package."""
    hashes = {}
    def collect(directory, prefix=""):
        for entry in sorted(directory.iterdir(), key=lambda value: value.name):
            name = prefix + entry.name
            if entry.is_dir() and entry.name != "__pycache__": collect(entry, name + "/")
            elif entry.is_file() and entry.name.endswith(".py"): hashes[name] = sha256(entry.read_bytes()).hexdigest()
    collect(resources.files("pyacoustics"))
    if not hashes: raise RuntimeError("Canonical execution source identity is unavailable")
    return {"scope": "all-pyacoustics-python-sources", "sha256": identity_digest(hashes), "files": hashes}


def runtime_identity():
    versions = {}
    for name in ("numpy", "scipy", "numba", "llvmlite", "mpmath"):
        try: versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError: versions[name] = None
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
        "platform": platform.platform(), "machine": platform.machine(), "byteorder": sys.byteorder,
        "dependencies": versions}


def controls_identity(model):
    return {name: getattr(model, name) for name in CONTROL_ATTRIBUTES if hasattr(model, name)}


def stable_provenance(value):
    if isinstance(value, Mapping):
        return {key: stable_provenance(item) for key, item in value.items() if key not in VOLATILE and key != "execution_receipt"}
    if isinstance(value, (tuple, list)): return [stable_provenance(item) for item in value]
    return value


def result_payload(result):
    # Provenance contains timings and other execution records, not result data.
    # Omit optional derivative arrays when None so frozen historical receipts keep
    # identical output_sha256 hashes.
    return {
        **{
            field.name: getattr(result, field.name)
            for field in fields(result)
            if field.name not in {"provenance", "diagnostics"}
            and not (field.name in {"jacobian", "sensitivity"} and getattr(result, field.name) is None)
        },
        "diagnostics": stable_provenance(result.diagnostics),
    }


def receipt_matches(first, second, *, require_identical_output=False):
    """Compare complete receipts; this does not assert physical correctness."""
    if first.get("schema") != SCHEMA or second.get("schema") != SCHEMA: return False
    if not first.get("coverage_complete") or not second.get("coverage_complete"): return False
    keys = ["execution_sha256"] + (["output_sha256"] if require_identical_output else [])
    return all(first.get(key) is not None and first.get(key) == second.get(key) for key in keys)


def verify_result_receipt(result):
    """Detect later changes to result arrays, axes and observable metadata.

    A digest is an integrity check, not a signature or a physics certificate.
    """
    receipt = result.provenance.get("execution_receipt", {})
    if receipt.get("schema") != SCHEMA: return False
    try:
        identity = {"schema": SCHEMA, "model_id": result.model_id,
            "input_sha256": receipt["input_sha256"], "controls_sha256": receipt["controls_sha256"],
            "outputs_requested": receipt["outputs_requested"], "implementation": receipt["implementation"],
            "runtime": receipt["runtime"], "entrypoint": receipt["entrypoint"],
            "provider_execution": stable_provenance(result.provenance)}
        return (receipt.get("execution_sha256") == identity_digest(identity)
            and receipt.get("output_sha256") == identity_digest(result_payload(result)))
    except (KeyError, TypeError, ValueError): return False


def record_execution(run):
    """Wrap the canonical boundary, including nested adapter executions."""
    @wraps(run)
    def recorded(model, scenario, request):
        from .field_resources import field_output_plan,measure_field_output
        field_controls=model.field_output_controls
        plan=field_output_plan(scenario,request,field_controls)
        before_sources = source_identity()
        before_input = identity_digest(scenario)
        before_controls = identity_digest(controls_identity(model))
        result = run(model, scenario, request)
        from .forward import ForwardResult
        if not isinstance(result, ForwardResult): raise TypeError("Canonical execution must return ForwardResult")
        result.validate(request)
        field_admission=measure_field_output(result,plan,field_controls)
        if identity_digest(scenario) != before_input:
            raise RuntimeError("Canonical scenario changed during execution; no receipt issued")
        if identity_digest(controls_identity(model)) != before_controls:
            raise RuntimeError("Canonical numerical controls changed during execution; no receipt issued")
        after_sources = source_identity()
        if after_sources != before_sources:
            raise RuntimeError("Canonical package sources changed during execution; no receipt issued")
        result=replace(result,diagnostics={**result.diagnostics,"canonical_field_output":field_admission})
        stable = stable_provenance(result.provenance)
        runtime = runtime_identity()
        entrypoint = {"module": run.__module__, "qualname": run.__qualname__,
            "bytecode_sha256": sha256(marshal.dumps(run.__code__)).hexdigest()}
        scope_complete = run.__module__.startswith("pyacoustics.")
        identity = {"schema": SCHEMA, "model_id": result.model_id, "input_sha256": before_input,
            "controls_sha256": before_controls, "outputs_requested": sorted(output.value for output in request.outputs),
            "implementation": before_sources, "runtime": runtime, "entrypoint": entrypoint,
            "provider_execution": stable}
        receipt = {"schema": SCHEMA, "coverage_complete": scope_complete,
            "coverage_note": "owning package sources, entrypoint bytecode, runtime versions and declared execution; mutable runtime globals and dependency ABI require separate cache admission",
            "automatic_cache_admission": False,
            "input_sha256": before_input, "controls_sha256": before_controls,
            "implementation": before_sources, "runtime": runtime, "entrypoint": entrypoint,
            "execution_sha256": identity_digest(identity), "output_sha256": identity_digest(result_payload(result)),
            "outputs_requested": identity["outputs_requested"],
            "hash_buffer_scope": "64K elements per ndarray chunk; excludes input/object hashing overhead"}
        return replace(result, provenance={**result.provenance, "execution_receipt": receipt})
    return recorded
