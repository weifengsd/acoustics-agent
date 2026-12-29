# Third-Party Notices

## Acoustics Toolbox (AT)

Acoustics Toolbox (AT) is distributed under the GNU General Public License v3.0 or later (`GPL-3.0-or-later`). AT binaries are not bundled in this repository and are only required for optional external parity runs (`AT_BIN_PATH`).

Selected AT-compatible numerical fixtures under `tests/` remain covered by `GPL-3.0-or-later` and are retained strictly for compatibility and regression validation.

## SAGA

SAGA (Seismo-Acoustic Inversion using Genetic Algorithms) is distributed under `GPL-3.0-or-later`. Native Python forward-model ports under `pyacoustics/solvers/` (`oases`, `orca`, `gama`, `snap`, `snaprd`, `prosim`, `popp`, `ramgeo`, `tpem`) follow SAGA physical formulations and file formats.

## Repository License

Starting with `v2.0.0` (following `1.2.x` SAGA consolidation), this repository is distributed under `GPL-3.0-or-later` (see [LICENSE](LICENSE)). Earlier `v1.1.0` snapshots were released under MIT prior to SAGA solver consolidation.
