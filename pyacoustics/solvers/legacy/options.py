"""Decoder for the compact option string used by ``gaoptions.f``."""

from __future__ import annotations

from dataclasses import dataclass


class OptionError(ValueError):
    """Raised when a compatibility option string is contradictory or invalid."""


_OPTIMIZERS = {
    0: "genetic",
    1: "simulated_annealing",
    2: "powell",
    3: "vfsa",
    4: "mcmc",
}
_DATA_FORMATS = {
    # ``ga.f`` distinguishes all four legacy readers/writers: d, D, e, T.
    # Keep these names aligned with the original option slot rather than the
    # modern reader implementation selected as a fallback.
    1: "direct",
    2: "range_table",
    3: "hydrophone",
    4: "horizontal_array",
}
_OBJECTIVES = {
    0: "coherent_complex",
    1: "amplitude_scaled",
    3: "amplitude_raw",
    4: "incoherent_frequency",
    5: "matched_frequency",
    6: "phase_magnitude_depth",
    7: "horizontal_array",
    8: "lag_search",
    10: "range_uncertainty",
}


@dataclass(frozen=True)
class LegacyOptions:
    """Decoded form of the original 1-based ``iopt`` arrays.

    Index zero is intentionally unused so values can be compared directly with
    compatibility fixtures.
    """

    source: str
    iopt: tuple[int, ...]
    itrans: tuple[int, ...]
    isubopt: tuple[int, ...]
    ippd: tuple[int, int] | None = None
    nummodes: int = 5

    @property
    def optimizer(self) -> str:
        return _OPTIMIZERS[self.iopt[4]]

    @property
    def data_format(self) -> str:
        if self.iopt[13] == 1:
            return "covariance"
        return _DATA_FORMATS[self.iopt[2]]

    @property
    def objective(self) -> str:
        if self.iopt[13] == 1:
            return "bartlett_covariance"
        return _OBJECTIVES[self.iopt[5]]

    @property
    def domain(self) -> str | None:
        return {0: None, 1: "wavenumber_depth", 2: "range_depth"}[
            self.iopt[1]
        ]

    def as_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "optimizer": self.optimizer,
            "data_format": self.data_format,
            "objective": self.objective,
            "domain": self.domain,
            "iopt": list(self.iopt[1:]),
            "itrans": list(self.itrans[1:]),
            "isubopt": list(self.isubopt[1:]),
            "ippd": self.ippd,
            "nummodes": self.nummodes,
        }


def _digit(text: str, index: int) -> int | None:
    if index < len(text) and text[index].isdigit():
        return int(text[index])
    return None


def parse_options(text: str, *, validate: bool = True) -> LegacyOptions:
    """Parse a compact compatibility option string.

    The decoder follows ``src/gaoptions.f`` and keeps its numeric option slots
    visible for cross-language verification.
    """

    source = text.rstrip("\n")
    iopt = [0] * 41
    itrans = [0] * 41
    isubopt = [0] * 41
    iopt[7] = 1
    iopt[14] = 1
    iopt[2] = iopt[5] = iopt[13] = 99
    ippd: tuple[int, int] | None = None
    nummodes = 5

    objective_seen = False
    data_seen = False

    def set_data(code: int) -> None:
        nonlocal data_seen
        if data_seen:
            raise OptionError("multiple data formats were specified")
        data_seen = True
        iopt[2] = code
        iopt[13] = 0

    def set_objective(code: int) -> None:
        nonlocal objective_seen
        if objective_seen:
            raise OptionError("multiple objective functions were specified")
        objective_seen = True
        iopt[5] = code
        iopt[13] = 0

    j = 0
    while j < len(source):
        option = source[j]
        if option == "!":
            break
        if option.isspace():
            j += 1
            continue

        if option == "w":
            iopt[1] = 1
        elif option == "r":
            iopt[1] = 2
        elif option in {"d", "D", "e", "T"}:
            set_data({"d": 1, "D": 2, "e": 3, "T": 4}[option])
        elif option == "c":
            if data_seen or objective_seen:
                raise OptionError("covariance conflicts with another data/objective option")
            data_seen = objective_seen = True
            iopt[13] = 1
            iopt[2] = 1
            iopt[5] = 0
        elif option == "s":
            iopt[3] = 1
            itrans[1] = 1
        elif option == "R":
            iopt[3] = 3
            itrans[2] = 3
        elif option == "l":
            if _digit(source, j + 1) == 2:
                iopt[3] = itrans[3] = 12
                j += 1
            else:
                iopt[3] = itrans[3] = 2
        elif option == "M":
            sub = _digit(source, j + 1)
            if sub == 1:
                iopt[3] = itrans[4] = 40
                j += 1
            elif sub == 2:
                iopt[3] = itrans[4] = 4
                j += 1
            elif sub is None:
                iopt[3] = itrans[4] = 44
            else:
                raise OptionError(f"invalid M suboption: {sub}")
        elif option == "G":
            iopt[25] = 1
            iopt[3] = itrans[5] = 5
        elif option == "a":
            iopt[4] = 1
            if _digit(source, j + 1) == 1:
                isubopt[4] = 1
                j += 1
        elif option == "v":
            iopt[4] = 3
            isubopt[4] = 1
            if _digit(source, j + 1) == 1:
                isubopt[4] = 0
                j += 1
        elif option == "S":
            iopt[4] = 4
            isubopt[4] = 1
            sub = _digit(source, j + 1)
            if sub == 1:
                isubopt[4] = 0
            elif sub == 2:
                isubopt[4] = 2
                j += 1
            # ``gaoptions.f`` deliberately re-inspects the character after
            # S after handling its 1/2 mode suffix.  Consequently ``S1``
            # means both sequential MCMC and adaptive intervals; S2 consumes
            # the enumerative suffix first and can then have a separate 0/1
            # adaptive suffix.  Retain that slightly unusual fixed-column
            # consumption order for legacy option lines.
            adaptive = _digit(source, j + 1)
            if adaptive in {0, 1}:
                j += 1
                if adaptive == 1:
                    isubopt[35] = 1
                j += 1
        elif option == "*":
            isubopt[36] = 1
        elif option == "g":
            iopt[4] = 2
        elif option in {"N", "n", "X", "f", "F", "j", "k", "Y", "J"}:
            set_objective(
                {"N": 0, "n": 1, "X": 3, "f": 4, "F": 5, "j": 6, "k": 7, "Y": 8, "J": 10}[option]
            )
            sub = _digit(source, j + 1)
            if option in {"f", "k", "Y"} and sub == 1:
                isubopt[5] = 1
                j += 1
            elif option == "F" and sub in {1, 2, 3, 4}:
                isubopt[5] = sub
                j += 1
            elif option == "F":
                isubopt[5] = 1
        elif option == "Q":
            iopt[6] = 1
        elif option == "C":
            iopt[8] = 1
            sub = _digit(source, j + 1)
            if sub in {1, 2, 3}:
                iopt[8] = sub + 1
                j += 1
        elif option == "p":
            iopt[10] = 1
            sub = _digit(source, j + 1)
            if sub in {2, 3}:
                iopt[10] = sub
                j += 1
            elif sub is not None:
                raise OptionError(f"invalid p suboption: {sub}")
        elif option == "z":
            iopt[11] = 1
        elif option == "I":
            iopt[14] = 0
        elif option == "i":
            iopt[14] = 1
        elif option == "H":
            iopt[15] = 1
        elif option == "m":
            first = _digit(source, j + 1)
            second = _digit(source, j + 2)
            if first is None or second is None:
                raise OptionError("m requires two one-digit parameter indices")
            iopt[16] = 1
            ippd = (first, second)
            j += 2
        elif option == "E":
            iopt[17] = 1
        elif option == "A":
            iopt[19] = 1
        elif option == "b":
            iopt[20] = 1
        elif option == "B":
            iopt[20] = 2
        elif option == "W":
            iopt[21] = 1
        elif option == "U":
            iopt[22] = 1
        elif option == "q":
            iopt[23] = 1
        elif option == "x":
            iopt[24] = 1
        elif option == "L":
            iopt[9] = 1
        elif option == "h":
            iopt[27] = 1
        elif option == "O":
            iopt[18] = 1
        elif option == "t":
            iopt[26] = 1
        elif option == "o":
            iopt[18] = 2
        elif option == "u":
            iopt[28] = 2
        elif option == "P":
            iopt[28] = 1
            end = j + 1
            while end < len(source) and source[end].isdigit():
                end += 1
            if end > j + 1:
                nummodes = int(source[j + 1 : end])
                j = end - 1
        elif option == "Z":
            iopt[29] = 1
        elif option == "V":
            iopt[31] = 1
        elif option == "K":
            iopt[32] = 1
            sub = _digit(source, j + 1)
            if sub in {1, 2}:
                iopt[32] = sub + 1
                j += 1
        elif option == "y":
            iopt[33] = 1
        elif option == "?":
            iopt[34] = 1
        elif option == "+":
            iopt[35] = 1
        else:
            raise OptionError(f"unknown inversion option: {option!r}")
        j += 1

    if validate:
        if not objective_seen:
            raise OptionError("an objective function is required")
        if iopt[13] == 0 and not data_seen:
            raise OptionError("a data format is required")
        if iopt[13] == 1 and itrans[3] >= 1:
            raise OptionError("covariance data is incompatible with dB transformation")

    return LegacyOptions(
        source=source,
        iopt=tuple(iopt),
        itrans=tuple(itrans),
        isubopt=tuple(isubopt),
        ippd=ippd,
        nummodes=nummodes,
    )
