#!/usr/bin/env python3
"""Cross-model forward TL comparison on pekeris100 and munk50."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pyacoustics.benchmarks.ocean import benchmark_controls, ocean_case
from pyacoustics.forward import ForwardCapabilityError, ForwardRequest, RunGrid
from pyacoustics.models import MODEL_CATALOG, MODEL_PROVIDERS, create_forward_model
from pyacoustics.schema import ReceiverModel

OUT_DIR = Path(__file__).resolve().parent
AT_BIN = os.environ.get("AT_BIN_PATH", "")

EXPERIMENTAL_WEAK_HELPERS = [
    "weak_depth",
    "weak_field",
    "weak_open",
    "weak_contour",
    "weak_condensed",
    "weak_condensed_parallel",
]


def _tl_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    return {
        "median_abs_db": float(np.median(diff)),
        "p95_abs_db": float(np.quantile(diff, 0.95)),
        "rmse_db": float(np.sqrt(np.mean(diff ** 2))),
        "max_abs_db": float(np.max(diff)),
    }


def _extract_2d_tl(result, expected_shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(result.transmission_loss_db, dtype=float)
    axes = list(result.field_axes)
    # Collapse singleton source/frequency/bearing axes
    slicer = []
    for ax, dim in zip(axes, arr.shape):
        if ax in ("receiver_depth", "range"):
            slicer.append(slice(None))
        else:
            if dim != 1:
                raise ValueError(f"Expected singleton axis {ax}, got dim={dim}")
            slicer.append(0)
    tl2d = arr[tuple(slicer)]
    remaining = [ax for ax in axes if ax in ("receiver_depth", "range")]
    if remaining == ["range", "receiver_depth"]:
        tl2d = tl2d.T
    if tl2d.shape != expected_shape:
        raise ValueError(f"Shape mismatch: got {tl2d.shape}, expected {expected_shape}")
    return tl2d


def _normalize_controls(controls: dict[str, Any]) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in controls.items()}


def _run_model(scene_name: str, key: str, label: str, model_name: str, provider: str, scenario,
               controls: dict[str, Any], expected_shape: tuple[int, int],
               cache: tuple[dict[str, Any], dict[str, np.ndarray]] | None = None) -> dict[str, Any]:
    norm_ctrl = _normalize_controls(controls)
    if cache is not None:
        prev_summary, prev_arrays = cache
        prev_rec = prev_summary.get("scenes", {}).get(scene_name, {}).get(key)
        arr_key = f"{scene_name}__{key}"
        if (prev_rec and prev_rec.get("status") == "ok" and prev_rec.get("controls") == norm_ctrl
                and arr_key in prev_arrays):
            tl = np.asarray(prev_arrays[arr_key], dtype=float)
            if tl.shape == expected_shape:
                rec = dict(prev_rec)
                rec["tl"] = tl
                print(f"  [CACHED] {label:20s} | {rec['runtime_s']:7.2f}s | finite={rec['finite_fraction']:.4f} | "
                      f"med={rec['tl_median_db']:6.2f} dB")
                return rec
    req = ForwardRequest.coherent_field()
    t0 = time.perf_counter()
    try:
        model = create_forward_model(model_name, provider=provider, **controls)
        res = model.run(scenario, req)
        elapsed = time.perf_counter() - t0
        tl = _extract_2d_tl(res, expected_shape)
        finite_frac = float(np.isfinite(tl).mean())
        print(f"  [OK] {label:22s} | {elapsed:7.2f}s | finite={finite_frac:.4f} | "
              f"med={float(np.nanmedian(tl)):6.2f} dB | range=[{float(np.nanmin(tl)):.1f}, {float(np.nanmax(tl)):.1f}]")
        return {
            "status": "ok",
            "label": label,
            "model": model_name,
            "provider": provider,
            "controls": norm_ctrl,
            "runtime_s": round(elapsed, 4),
            "finite_fraction": finite_frac,
            "tl_median_db": float(np.nanmedian(tl)),
            "tl_min_db": float(np.nanmin(tl)),
            "tl_max_db": float(np.nanmax(tl)),
            "tl": tl,
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        print(f"  [ERR] {label:22s} | {elapsed:7.2f}s | {type(exc).__name__}: {exc}")
        return {
            "status": "rejected" if isinstance(exc, ForwardCapabilityError) else "failed",
            "label": label,
            "model": model_name,
            "provider": provider,
            "controls": norm_ctrl,
            "runtime_s": round(elapsed, 4),
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_pekeris100(cache: tuple[dict[str, Any], dict[str, np.ndarray]] | None = None) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    print("\n=== Scene 1: pekeris100 ===")
    case = ocean_case("pekeris100")
    ranges_m = np.asarray(case.run_grid.ranges_m, dtype=float)
    depths_m = np.asarray(case.run_grid.depths_m, dtype=float)
    shape_2d = (len(depths_m), len(ranges_m))

    case3d = replace(
        case,
        receivers=ReceiverModel(list(case.run_grid.ranges_m), list(case.run_grid.depths_m), bearings_deg=[0.0]),
        run_grid=RunGrid.from_sequences(case.run_grid.ranges_m, case.run_grid.depths_m, bearings_deg=[0.0]),
    )

    records: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {
        "pekeris100__ranges_m": ranges_m,
        "pekeris100__depths_m": depths_m,
    }

    # 8 standard common 2D native models
    for name in ["bellhop", "kraken", "snap", "snaprd", "prosim", "ramgeo", "oast", "orca"]:
        ctrl = benchmark_controls(name, "base", "pekeris100")
        if name == "kraken":
            ctrl["phase_speed_limits"] = (1500.0, 20000.0)
            ctrl["radial_transform"] = "hankel"
        if name in ("oast", "orca"):
            ctrl["depth_kernel"] = "numpy"
        key = f"{name}_native"
        rec = _run_model("pekeris100", key, f"{name}[native]", name, "native", case, ctrl, shape_2d, cache)
        if rec["status"] == "ok":
            arrays[f"pekeris100__{key}"] = rec.pop("tl")
        records[key] = rec

    # GAMA on full pekeris100 grid with default Fortran-aligned auto bounces & 60 dB cutoff
    rec_gama = _run_model("pekeris100", "gama_native", "gama[native]", "gama", "native", case, {}, shape_2d, cache)
    if rec_gama["status"] == "ok":
        arrays["pekeris100__gama_native"] = rec_gama.pop("tl")
    records["gama_native"] = rec_gama

    # AT references: bellhop, kraken
    rec_bh_at = _run_model("pekeris100", "bellhop_at", "bellhop[at]", "bellhop", "at", case,
                           dict(beams=1001, step_m=50.0, receiver_grid_policy="literal", at_bin_path=AT_BIN), shape_2d, cache)
    if rec_bh_at["status"] == "ok":
        arrays["pekeris100__bellhop_at"] = rec_bh_at.pop("tl")
    records["bellhop_at"] = rec_bh_at

    rec_kr_at = _run_model("pekeris100", "kraken_at", "kraken[at]", "kraken", "at", case,
                           dict(depth_step_m=0.5, max_modes=1000, phase_speed_limits=(1500.0, 20000.0), at_bin_path=AT_BIN), shape_2d, cache)
    if rec_kr_at["status"] == "ok":
        arrays["pekeris100__kraken_at"] = rec_kr_at.pop("tl")
    records["kraken_at"] = rec_kr_at

    # Bellhop3D native & AT (fine elevation & azimuth resolution: d_az=0.25 deg, d_el=0.16 deg)
    b3d_base = dict(
        elevation_angles=(-80.0, 80.0),
        azimuth_angles=(-5.0, 5.0),
        num_elevation_beams=1001,
        num_azimuth_beams=41,
        receiver_bearings=[0.0],
        step_size=50.0,
    )
    rec_b3d_nat = _run_model("pekeris100", "bellhop3d_native", "bellhop3d[native]", "bellhop3d", "native", case3d, dict(b3d_base), shape_2d, cache)
    if rec_b3d_nat["status"] == "ok":
        arrays["pekeris100__bellhop3d_native"] = rec_b3d_nat.pop("tl")
    records["bellhop3d_native"] = rec_b3d_nat

    rec_b3d_at = _run_model("pekeris100", "bellhop3d_at", "bellhop3d[at]", "bellhop3d", "at", case3d,
                            dict(b3d_base, at_bin_path=AT_BIN), shape_2d, cache)
    if rec_b3d_at["status"] == "ok":
        arrays["pekeris100__bellhop3d_at"] = rec_b3d_at.pop("tl")
    records["bellhop3d_at"] = rec_b3d_at

    return records, arrays


def run_munk50(cache: tuple[dict[str, Any], dict[str, np.ndarray]] | None = None) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    print("\n=== Scene 2: munk50 ===")
    case = ocean_case("munk50")
    ranges_m = np.asarray(case.run_grid.ranges_m, dtype=float)
    depths_m = np.asarray(case.run_grid.depths_m, dtype=float)
    shape_2d = (len(depths_m), len(ranges_m))

    case3d = replace(
        case,
        receivers=ReceiverModel(list(case.run_grid.ranges_m), list(case.run_grid.depths_m), bearings_deg=[0.0]),
        run_grid=RunGrid.from_sequences(case.run_grid.ranges_m, case.run_grid.depths_m, bearings_deg=[0.0]),
    )

    records: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {
        "munk50__ranges_m": ranges_m,
        "munk50__depths_m": depths_m,
    }

    for name in ["bellhop", "kraken", "snap", "snaprd", "prosim", "ramgeo", "oast", "orca"]:
        ctrl = benchmark_controls(name, "fine" if name == "bellhop" else "base", "munk50")
        if name == "bellhop":
            ctrl["beam_batch_size"] = 200
        if name == "kraken":
            ctrl["phase_speed_limits"] = (1490.0, 10000.0)
            ctrl["radial_transform"] = "hankel"
        if name in ("oast", "orca"):
            ctrl["vertical_root_storage"] = "streamed"
            ctrl["reuse_depth_states"] = True
            ctrl["depth_kernel"] = "numpy"
        key = f"{name}_native"
        rec = _run_model("munk50", key, f"{name}[native]", name, "native", case, ctrl, shape_2d, cache)
        if rec["status"] == "ok":
            arrays[f"munk50__{key}"] = rec.pop("tl")
        records[key] = rec

    # GAMA Phase 2 stratified multicycle 3-leg solver on munk50
    rec_gama = _run_model("munk50", "gama_native", "gama[native]", "gama", "native", case, {}, shape_2d, cache)
    if rec_gama["status"] == "ok":
        arrays["munk50__gama_native"] = rec_gama.pop("tl")
    records["gama_native"] = rec_gama

    # AT references: bellhop, kraken
    rec_bh_at = _run_model("munk50", "bellhop_at", "bellhop[at]", "bellhop", "at", case,
                           dict(beams=2001, step_m=25.0, receiver_grid_policy="literal", at_bin_path=AT_BIN), shape_2d, cache)
    if rec_bh_at["status"] == "ok":
        arrays["munk50__bellhop_at"] = rec_bh_at.pop("tl")
    records["bellhop_at"] = rec_bh_at

    rec_kr_at = _run_model("munk50", "kraken_at", "kraken[at]", "kraken", "at", case,
                           dict(depth_step_m=1.0, max_modes=1000, phase_speed_limits=(1490.0, 10000.0), at_bin_path=AT_BIN), shape_2d, cache)
    if rec_kr_at["status"] == "ok":
        arrays["munk50__kraken_at"] = rec_kr_at.pop("tl")
    records["kraken_at"] = rec_kr_at

    # Bellhop3D native & AT (same angular density d_az=0.25 deg, d_el=0.16 deg)
    b3d_base = dict(
        elevation_angles=(-80.0, 80.0),
        azimuth_angles=(-2.5, 2.5),
        num_elevation_beams=1001,
        num_azimuth_beams=21,
        receiver_bearings=[0.0],
        step_size=50.0,
    )
    rec_b3d_nat = _run_model("munk50", "bellhop3d_native", "bellhop3d[native]", "bellhop3d", "native", case3d, dict(b3d_base), shape_2d, cache)
    if rec_b3d_nat["status"] == "ok":
        arrays["munk50__bellhop3d_native"] = rec_b3d_nat.pop("tl")
    records["bellhop3d_native"] = rec_b3d_nat

    rec_b3d_at = _run_model("munk50", "bellhop3d_at", "bellhop3d[at]", "bellhop3d", "at", case3d,
                            dict(b3d_base, at_bin_path=AT_BIN), shape_2d, cache)
    if rec_b3d_at["status"] == "ok":
        arrays["munk50__bellhop3d_at"] = rec_b3d_at.pop("tl")
    records["bellhop3d_at"] = rec_b3d_at

    return records, arrays


def compute_pairwise_metrics(scene_name: str, records: dict[str, Any], arrays: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows = []
    depths = arrays[f"{scene_name}__depths_m"]
    ranges = arrays[f"{scene_name}__ranges_m"]
    kr_ref = arrays.get(f"{scene_name}__kraken_at")
    oast_ref = arrays.get(f"{scene_name}__oast_native")

    for key, rec in records.items():
        if rec["status"] != "ok":
            continue
        tl = arrays[f"{scene_name}__{key}"]
        m_kr = _tl_metrics(tl, kr_ref) if kr_ref is not None else {}
        m_oast = _tl_metrics(tl, oast_ref) if oast_ref is not None else {}
        row = {
            "scene": scene_name,
            "key": key,
            "label": rec["label"],
            "runtime_s": rec["runtime_s"],
            "tl_median_db": rec["tl_median_db"],
            "scope": f"full ({len(depths)}x{len(ranges)})",
            "vs_kraken_at_median_db": m_kr.get("median_abs_db"),
            "vs_kraken_at_p95_db": m_kr.get("p95_abs_db"),
            "vs_kraken_at_rmse_db": m_kr.get("rmse_db"),
            "vs_oast_median_db": m_oast.get("median_abs_db"),
            "vs_oast_p95_db": m_oast.get("p95_abs_db"),
            "vs_oast_rmse_db": m_oast.get("rmse_db"),
        }
        rows.append(row)
    return rows


def make_plots(arrays: dict[str, np.ndarray]) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
    })

    styles = {
        "kraken_at":     dict(color="#111111", ls="-",  lw=1.7, alpha=0.95, label="Kraken (AT, wide c_ph)"),
        "kraken_native": dict(color="#555555", ls="--", lw=1.4, alpha=0.90, label="Kraken (native, wide c_ph)"),
        "oast_native":   dict(color="#CC79A7", ls="-",  lw=1.4, alpha=0.90, label="OAST (native)"),
        "ramgeo_native": dict(color="#D55E00", ls="-",  lw=1.3, alpha=0.88, label="RAMGeo (native)"),
        "snap_native":   dict(color="#009E73", ls="-.", lw=1.3, alpha=0.88, label="SNAP (native, bound modes)"),
        "bellhop_native":dict(color="#0072B2", ls="-",  lw=1.2, alpha=0.85, label="Bellhop (native)"),
        "bellhop_at":    dict(color="#56B4E9", ls=":",  lw=1.4, alpha=0.90, label="Bellhop (AT)"),
        "bellhop3d_native": dict(color="#E69F00", ls="--", lw=1.2, alpha=0.85, label="Bellhop3D (native)"),
        "gama_native":   dict(color="#882255", ls="-.", lw=1.35, alpha=0.90, label="GAMA (native, auto/60dB)"),
    }

    # 1. pekeris100 4-panel TL comparison
    r_km = arrays["pekeris100__ranges_m"] / 1000.0
    depths = arrays["pekeris100__depths_m"]
    fig, axes = plt.subplots(4, 1, figsize=(12.5, 13.0), sharex=True, constrained_layout=True)
    order = ["kraken_at", "kraken_native", "oast_native", "ramgeo_native",
             "snap_native", "bellhop_native", "bellhop_at", "bellhop3d_native"]
    for di, depth in enumerate(depths):
        ax = axes[di]
        for key in order + ["gama_native"]:
            arr = arrays.get(f"pekeris100__{key}")
            if arr is not None:
                ax.plot(r_km, arr[di], **styles[key])
        ax.invert_yaxis()
        ax.set_ylabel("TL (dB)")
        ax.set_title(f"Pekeris100 | 100 Hz | Tx 50 m | Rx {depth:g} m", loc="left", fontweight="bold")
        ax.grid(alpha=0.25)
        if di == 0:
            ax.legend(ncol=5, fontsize=8.5, loc="lower left")

    # Panel 4: Delta TL vs OAST at zr = 100 m (di = 1)
    ax_diff = axes[3]
    oast_100 = arrays["pekeris100__oast_native"][1]
    for key in ["kraken_at", "kraken_native", "ramgeo_native", "snap_native", "bellhop_native", "bellhop3d_native", "gama_native"]:
        arr = arrays.get(f"pekeris100__{key}")
        if arr is not None:
            ax_diff.plot(r_km, arr[1] - oast_100, color=styles[key]["color"],
                         ls=styles[key]["ls"], lw=1.2, alpha=0.88, label=styles[key]["label"])
    ax_diff.axhline(0.0, color="#000000", lw=0.8, alpha=0.4)
    ax_diff.set_ylim(-15.0, 15.0)
    ax_diff.set_ylabel("TL - OAST (dB)")
    ax_diff.set_xlabel("Range (km)")
    ax_diff.set_title("Signed TL Difference Relative to OAST (native) at Rx 100 m (clipped +/-15 dB)", loc="left", fontweight="bold")
    ax_diff.grid(alpha=0.25)
    ax_diff.legend(ncol=4, fontsize=8.5, loc="upper right")

    fig.suptitle("Pekeris100 Shallow-Water Benchmark (200 m, 100 Hz, Fluid Bottom): Cross-Model TL vs Range", fontsize=12.5)
    fig.savefig(OUT_DIR / "pekeris100_tl_comparison.png", dpi=180)
    plt.close(fig)

    # 2. pekeris100 shared-kernel & parity checks (2 panels)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.5, 5.0), constrained_layout=True)
    for k, col, ls, lbl in [
        ("snap_native", "#009E73", "-", "SNAP (native)"),
        ("snaprd_native", "#56B4E9", "--", "SNAPRD (native)"),
        ("prosim_native", "#A57C00", ":", "PROSIM (native)"),
        ("oast_native", "#CC79A7", "-", "OAST (native)"),
        ("orca_native", "#111111", "--", "ORCA (native)"),
    ]:
        arr = arrays.get(f"pekeris100__{k}")
        if arr is not None:
            offset = 0.0 if k.startswith("snap") or k == "prosim_native" else 8.0
            suffix = "" if offset == 0 else " (+8 dB offset)"
            axL.plot(r_km, arr[1] + offset, color=col, ls=ls, lw=1.5, label=lbl + suffix)
    axL.invert_yaxis()
    axL.set_xlabel("Range (km)")
    axL.set_ylabel("TL (dB)")
    axL.set_title("Shared Kernel Consistency at Rx 100 m\n(SNAP/SNAPRD/PROSIM & OAST/ORCA)", loc="left", fontweight="bold")
    axL.grid(alpha=0.25)
    axL.legend(fontsize=8.5)

    for lbl, k_nat, k_at, col in [
        ("Kraken (native - AT)", "kraken_native", "kraken_at", "#222222"),
        ("Bellhop (native - AT)", "bellhop_native", "bellhop_at", "#0072B2"),
        ("Bellhop3D (native - AT)", "bellhop3d_native", "bellhop3d_at", "#E69F00"),
    ]:
        a_nat = arrays.get(f"pekeris100__{k_nat}")
        a_at = arrays.get(f"pekeris100__{k_at}")
        if a_nat is not None and a_at is not None:
            axR.plot(r_km, a_nat[1] - a_at[1], color=col, lw=1.3, alpha=0.9, label=lbl)
    axR.axhline(0.0, color="#000000", lw=0.8, alpha=0.4)
    axR.set_ylim(-5.0, 5.0)
    axR.set_xlabel("Range (km)")
    axR.set_ylabel("TL_native - TL_AT (dB)")
    axR.set_title("Native vs Fortran AT Parity Difference at Rx 100 m\n(clipped +/-5 dB)", loc="left", fontweight="bold")
    axR.grid(alpha=0.25)
    axR.legend(fontsize=8.5)

    fig.savefig(OUT_DIR / "pekeris100_shared_kernels.png", dpi=180)
    plt.close(fig)

    # 3. munk50 4-panel TL comparison
    munk_styles = {
        **styles,
        "bellhop_native": dict(styles["bellhop_native"], label="Bellhop (native, fine)"),
        "bellhop_at": dict(styles["bellhop_at"], label="Bellhop (AT, fine)"),
    }
    r_m_km = arrays["munk50__ranges_m"] / 1000.0
    depths_m = arrays["munk50__depths_m"]
    fig, axes = plt.subplots(4, 1, figsize=(12.5, 13.0), sharex=True, constrained_layout=True)
    for di, depth in enumerate(depths_m):
        ax = axes[di]
        for key in order + ["gama_native"]:
            arr = arrays.get(f"munk50__{key}")
            if arr is not None:
                ax.plot(r_m_km, arr[di], **munk_styles[key])
        ax.invert_yaxis()
        ax.set_ylabel("TL (dB)")
        ax.set_title(f"Munk50 | 50 Hz | Tx 100 m | Rx {depth:g} m", loc="left", fontweight="bold")
        ax.grid(alpha=0.25)
        if di == 0:
            ax.legend(ncol=5, fontsize=8.5, loc="lower left")

    ax_diff = axes[3]
    oast_1000 = arrays["munk50__oast_native"][1]
    for key in ["kraken_at", "kraken_native", "ramgeo_native", "snap_native", "bellhop_native", "bellhop3d_native", "gama_native"]:
        arr = arrays.get(f"munk50__{key}")
        if arr is not None:
            ax_diff.plot(r_m_km, arr[1] - oast_1000, color=munk_styles[key]["color"],
                         ls=munk_styles[key]["ls"], lw=1.2, alpha=0.88, label=munk_styles[key]["label"])
    ax_diff.axhline(0.0, color="#000000", lw=0.8, alpha=0.4)
    ax_diff.set_ylim(-15.0, 15.0)
    ax_diff.set_ylabel("TL - OAST (dB)")
    ax_diff.set_xlabel("Range (km)")
    ax_diff.set_title("Signed TL Difference Relative to OAST (native) at Rx 1000 m (clipped +/-15 dB)", loc="left", fontweight="bold")
    ax_diff.grid(alpha=0.25)
    ax_diff.legend(ncol=3, fontsize=8.5, loc="upper right")

    fig.suptitle("Munk50 Deep-Ocean Benchmark (4000 m, 50 Hz, 81-pt Munk SSP): Cross-Model TL vs Range", fontsize=12.5)
    fig.savefig(OUT_DIR / "munk50_tl_comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-unchanged", action="store_true",
                        help="Reuse cached results from summary.json/results_data.npz when controls are identical")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = None
    summary_path = OUT_DIR / "summary.json"
    npz_path = OUT_DIR / "results_data.npz"
    if args.reuse_unchanged and summary_path.exists() and npz_path.exists():
        prev_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        with np.load(npz_path) as data:
            prev_arrays = {k: data[k] for k in data.files}
        cache = (prev_summary, prev_arrays)

    pek_rec, pek_arr = run_pekeris100(cache)
    munk_rec, munk_arr = run_munk50(cache)

    all_arrays = {**pek_arr, **munk_arr}
    np.savez_compressed(OUT_DIR / "results_data.npz", **all_arrays)

    pek_metrics = compute_pairwise_metrics("pekeris100", pek_rec, pek_arr)
    munk_metrics = compute_pairwise_metrics("munk50", munk_rec, munk_arr)
    all_metrics = pek_metrics + munk_metrics

    with (OUT_DIR / "metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "scene", "key", "label", "runtime_s", "tl_median_db", "scope",
            "vs_kraken_at_median_db", "vs_kraken_at_p95_db", "vs_kraken_at_rmse_db",
            "vs_oast_median_db", "vs_oast_p95_db", "vs_oast_rmse_db",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_metrics)

    summary = {
        "catalog": {k: list(v) for k, v in MODEL_CATALOG.items()},
        "providers": {k: list(v) for k, v in MODEL_PROVIDERS.items()},
        "experimental_weak_helpers": EXPERIMENTAL_WEAK_HELPERS,
        "scenes": {
            "pekeris100": pek_rec,
            "munk50": munk_rec,
        },
        "pairwise_metrics": all_metrics,
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    make_plots(all_arrays)
    print("\n=== Pairwise metrics summary ===")
    for r in all_metrics:
        print(f"{r['scene']:10s} | {r['label']:20s} | t={r['runtime_s']:6.2f}s | "
              f"medTL={r['tl_median_db']:6.2f} | vs_KrakenAT(med/p95)={r['vs_kraken_at_median_db']:.3f}/{r['vs_kraken_at_p95_db']:.3f} | "
              f"vs_OAST(med/p95)={r['vs_oast_median_db']:.3f}/{r['vs_oast_p95_db']:.3f}")


if __name__ == "__main__":
    main()
