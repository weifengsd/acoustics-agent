"""Native-to-AT MOD serialization at the phasor and profile boundary."""
from copy import deepcopy
from pathlib import Path
import shutil
import tempfile

import numpy as np


def write_native_mod(result, filename, title="PyAcoustics native Kraken", *, phase_convention="at"):
    from pyacoustics.solvers.external_io import write_at_mod

    if phase_convention not in {"at", "legacy-native"}:
        raise ValueError("MOD phase_convention must be at or legacy-native")
    frequency_results = tuple(result.get("frequency_results", (result,)))
    frequencies = np.asarray(result.get("frequencies_hz", [frequency_results[0]["mode_metadata"]["frequency"]]), dtype=float)
    if frequencies.ndim != 1 or frequencies.size != len(frequency_results):
        raise ValueError("frequency_results must contain one native result per frequency")
    profiles_by_frequency = []
    for frame in frequency_results:
        profiles = frame.get("adiabatic_profile_results", frame.get("coupled_profile_results", (frame,)))
        profiles_by_frequency.append(tuple(profiles))
    count = len(profiles_by_frequency[0])
    if count == 0 or any(len(profiles) != count for profiles in profiles_by_frequency):
        raise ValueError("MOD export requires the same non-empty profile sequence at every frequency")

    blocks = []
    for profile_index in range(count):
        frames = [profiles[profile_index] for profiles in profiles_by_frequency]
        real_radiation = any(not np.iscomplexobj(frame["modes"]) and np.any(np.imag(frame["wavenumbers"]) != 0)
                             for frame in frames)
        if real_radiation and any(np.iscomplexobj(frame["modes"])
                                  and np.any(abs(np.imag(frame["wavenumbers"])) > 64*np.finfo(float).eps*abs(frame["wavenumbers"]))
                                  for frame in frames):
            raise ValueError("One MOD profile cannot mix real-perturbative and complex lossy halfspace basis types")
        family = "KRAKEN" if real_radiation or not any(np.iscomplexobj(frame["modes"]) for frame in frames) else "KRAKENC"
        block_title = str(title)
        provided = "KRAKENC" if block_title.startswith("KRAKENC") else "KRAKEN" if block_title.startswith("KRAKEN") else None
        if phase_convention == "at" and provided != family:
            block_title = f"{family} - {block_title}"
        mode_sets, wave_sets, halfspaces = [], [], []
        depths = None
        for frequency_index, frame in enumerate(frames):
            if float(frame["mode_metadata"]["frequency"]) != frequencies[frequency_index]:
                raise ValueError("MOD profile frequency metadata does not match its frequency axis")
            source_frame = frequency_results[frequency_index]
            grid = np.asarray(frame["z_bins_mod"], dtype=float)
            modes = np.asarray(frame["modes"])
            if "coupled_profile_results" in source_frame:
                target = np.linspace(grid[0], grid[-1], 401)
                modes = np.asarray([np.interp(target, grid, row) for row in modes]).reshape(len(modes), len(target))
                grid = target
            if depths is None:
                depths = grid
            elif not np.array_equal(grid, depths):
                raise ValueError("MOD frequency sets require an identical depth tabulation within each profile")
            factors = source_frame.get("adiabatic_profile_phase_factors")
            if factors is not None:
                selected = np.asarray(factors)[profile_index]
                scale = np.ones(len(modes), dtype=complex)
                scale[:len(selected)] = selected
                modes = modes * scale[:, None]
            waves = np.asarray(frame["wavenumbers"])
            metadata = deepcopy(frame["mode_metadata"])
            if phase_convention == "at":
                modes, waves = np.conj(modes), np.conj(waves)
                for side in ("top", "bottom"):
                    for speed in ("c_p", "c_s"):
                        metadata[side][speed] = complex(metadata[side].get(speed, 0.)).conjugate()
            mode_sets.append(modes)
            wave_sets.append(waves)
            halfspaces.append(metadata)
        metadata = deepcopy(halfspaces[0])
        metadata["frequency"] = float(frequencies[0])
        metadata["freq_vec"] = frequencies.tolist()
        required_words = max(32, 2*len(depths), 2*max(len(m) for m in mode_sets),
                             3*len(metadata.get("media", [])), 2*len(frequencies))
        blocks.append((mode_sets, depths, wave_sets, metadata, halfspaces, block_title, required_words))
    record_words = max(block[-1] for block in blocks)

    # Prepare every profile before replacing the destination, so invalid
    # later profiles cannot publish a truncated multi-profile file.
    with tempfile.TemporaryDirectory() as temporary:
        paths = []
        for index, (modes, depths, waves, metadata, halfspaces, block_title, _) in enumerate(blocks):
            path = Path(temporary)/f"profile_{index}.mod"
            write_at_mod(path, modes, depths, title=block_title, wavenumbers=waves, metadata=metadata,
                         halfspaces_by_frequency=halfspaces, record_words=record_words)
            paths.append(path)
        target = Path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as output:
            for path in paths:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, output)
