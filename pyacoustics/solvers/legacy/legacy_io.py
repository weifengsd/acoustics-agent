"""Readers for compatibility input prefixes and parameter blocks."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, Sequence

from .options import LegacyOptions, parse_options
from .parameters import ParameterSpace, ParameterSpec


class LegacyInputError(ValueError):
    """Raised when a legacy list-directed input record is malformed."""


@dataclass(frozen=True)
class MCMCSettings:
    numh: float
    epsstop: float
    epscov: float
    kgrow: float
    rank_cd: float | None


@dataclass(frozen=True)
class LegacyRunHeader:
    title: str
    options: LegacyOptions
    iterations: int
    population_size: int
    populations: int
    initial_temperature: float | None
    quench_after: int | None
    initial_population_runs: int | None
    crossover_probability: float
    replacement_fraction: float
    mutation_probability: float
    snr_db: float | None = None
    sigma_range: float | None = None
    sigma_depth: float | None = None
    mcmc: MCMCSettings | None = None


@dataclass(frozen=True)
class LegacyInput:
    header: LegacyRunHeader
    model_records: tuple[str, ...]


def meaningful_records(text: str) -> list[str]:
    """Return non-empty records with Fortran ``!`` comments removed."""

    records: list[str] = []
    for raw in text.splitlines():
        record = raw.split("!", 1)[0].strip()
        if record:
            records.append(record)
    return records


_NUMBER_D = re.compile(r"(?<=\d)[dD](?=[+-]?\d)")


def numeric_fields(record: str) -> list[float]:
    """Parse a list-directed numeric record (spaces/commas and D exponents)."""

    normalized = _NUMBER_D.sub("e", record).replace(",", " ")
    values: list[float] = []
    for field in normalized.split():
        try:
            values.append(float(field))
        except ValueError:
            # Historical files often append unmarked labels after numeric data.
            break
    if not values:
        raise LegacyInputError(f"non-numeric legacy record: {record!r}")
    return values


def _integers(values: Sequence[float], count: int, label: str) -> list[int]:
    if len(values) < count:
        raise LegacyInputError(f"{label} requires {count} values")
    result = [int(value) for value in values[:count]]
    if any(float(integer) != value for integer, value in zip(result, values)):
        raise LegacyInputError(f"{label} requires integer values")
    return result


def parse_legacy_input(text: str) -> LegacyInput:
    """Parse the model-independent prefix consumed by ``readinputstart``."""

    records = meaningful_records(text)
    if len(records) < 4:
        raise LegacyInputError("input requires title, options, run, and GA records")
    title = records[0]
    options = parse_options(records[1])
    cursor = 2

    run_values = numeric_fields(records[cursor])
    cursor += 1
    iterations, population_size, populations = _integers(
        run_values, 3, "run record"
    )
    initial_temperature: float | None = None
    quench_after: int | None = None
    initial_population_runs: int | None = None
    if options.optimizer in {"simulated_annealing", "vfsa"}:
        if len(run_values) < 5:
            raise LegacyInputError("annealing run record requires five values")
        initial_temperature = run_values[3]
        quench_after = int(run_values[4])
    elif options.iopt[24] == 1:
        if len(run_values) < 4:
            raise LegacyInputError("initial-model option requires four run values")
        initial_population_runs = int(run_values[3])
        if (
            initial_population_runs != run_values[3]
            or initial_population_runs < 0
        ):
            raise LegacyInputError(
                "initial-model population count must be a non-negative integer"
            )

    ga_values = numeric_fields(records[cursor])
    cursor += 1
    if len(ga_values) < 3:
        raise LegacyInputError("GA control record requires px, pu, and pm")
    crossover_probability, replacement_fraction, mutation_probability = ga_values[:3]
    for name, value in (
        ("crossover", crossover_probability),
        ("replacement", replacement_fraction),
        ("mutation", mutation_probability),
    ):
        if not 0 <= value <= 1:
            raise LegacyInputError(f"{name} probability must lie in [0, 1]")

    snr_db = sigma_range = sigma_depth = None
    if options.iopt[11] == 1:
        snr_db = ga_values[3] if len(ga_values) >= 4 else 40.0
    elif options.iopt[5] == 10:
        if len(ga_values) < 5:
            raise LegacyInputError("range objective requires sigma_r and sigma_d")
        sigma_range, sigma_depth = ga_values[3:5]

    mcmc = None
    if options.optimizer == "mcmc":
        values = numeric_fields(records[cursor])
        cursor += 1
        if len(values) < 4:
            raise LegacyInputError("MCMC record requires at least four values")
        mcmc = MCMCSettings(
            numh=values[0],
            epsstop=values[1],
            epscov=values[2],
            kgrow=values[3],
            rank_cd=values[4] if len(values) >= 5 else None,
        )

    if iterations < 0 or populations < 0:
        raise LegacyInputError("iterations and populations must be non-negative")
    if population_size % 2:
        raise LegacyInputError("population size must be even")

    return LegacyInput(
        header=LegacyRunHeader(
            title=title,
            options=options,
            iterations=iterations,
            population_size=population_size,
            populations=populations,
            initial_temperature=initial_temperature,
            quench_after=quench_after,
            initial_population_runs=initial_population_runs,
            crossover_probability=crossover_probability,
            replacement_fraction=replacement_fraction,
            mutation_probability=mutation_probability,
            snr_db=snr_db,
            sigma_range=sigma_range,
            sigma_depth=sigma_depth,
            mcmc=mcmc,
        ),
        model_records=tuple(records[cursor:]),
    )


def parse_parameter_block(
    records: Sequence[str],
    start: int,
    *,
    three_indices: bool = False,
    priors: bool = False,
) -> tuple[ParameterSpace, int]:
    """Parse ``readoptparm`` records and return the next record index."""

    if not 0 <= start < len(records):
        raise LegacyInputError("parameter block start is outside the input")
    count_values = numeric_fields(records[start])
    parameter_count = _integers(count_values, 1, "parameter count")[0]
    if parameter_count < 1:
        raise LegacyInputError("parameter count must be positive")
    cursor = start + 1
    parameters: list[ParameterSpec] = []
    required = 6 if three_indices else 5
    if priors:
        required += 1
    for parameter_index in range(parameter_count):
        if cursor >= len(records):
            raise LegacyInputError("parameter block ended early")
        values = numeric_fields(records[cursor])
        cursor += 1
        if len(values) < required:
            raise LegacyInputError(
                f"parameter {parameter_index + 1} requires {required} values"
            )
        physical_index = int(values[0])
        layer_index = int(values[1])
        offset = 2
        third_index = None
        if three_indices:
            third_index = int(values[offset])
            offset += 1
        minimum, maximum = values[offset : offset + 2]
        points = int(values[offset + 2])
        prior_weight = values[offset + 3] if priors else None
        parameters.append(
            ParameterSpec(
                physical_index=physical_index,
                layer_index=layer_index,
                third_index=third_index,
                minimum=minimum,
                maximum=maximum,
                points=points,
                prior_weight=prior_weight,
            )
        )
    return ParameterSpace(parameters), cursor
