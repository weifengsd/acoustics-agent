"""Deterministic acoustic field feature extraction for LLM reasoning."""

from __future__ import annotations

from typing import Any

import numpy as np

from pyacoustics.forward import ForwardResult
from pyacoustics.agent_tools.contracts import ToolResult, classify_exception


def _extract_receipt_summary(result: ForwardResult) -> dict[str, Any]:
    receipt = result.provenance.get("execution_receipt") if isinstance(result.provenance, dict) else None
    provider = result.provenance.get("provider") if isinstance(result.provenance, dict) else None
    if not isinstance(receipt, dict):
        return {
            "model_id": result.model_id,
            "provider": provider,
            "has_execution_receipt": False,
        }
    return {
        "model_id": result.model_id,
        "provider": provider,
        "has_execution_receipt": True,
        "schema": receipt.get("schema"),
        "input_sha256": receipt.get("input_sha256"),
        "controls_sha256": receipt.get("controls_sha256"),
        "output_sha256": receipt.get("output_sha256"),
    }


def _find_convergence_zone_peaks(
    ranges_m: np.ndarray,
    tl_1d: np.ndarray,
    *,
    min_gain_db: float = 3.0,
    max_peaks: int = 5,
) -> list[dict[str, float]]:
    """Identify local TL minima (high-intensity convergence zones) along range."""
    if ranges_m.size < 5 or tl_1d.size != ranges_m.size:
        return []
    finite_mask = np.isfinite(tl_1d)
    if not np.any(finite_mask):
        return []
    baseline = float(np.median(tl_1d[finite_mask]))
    peaks: list[dict[str, float]] = []
    for idx in range(1, tl_1d.size - 1):
        val = float(tl_1d[idx])
        if not np.isfinite(val):
            continue
        left = float(tl_1d[idx - 1])
        right = float(tl_1d[idx + 1])
        if val <= left and val <= right and (val < left or val < right):
            gain = baseline - val
            if gain >= min_gain_db:
                peaks.append(
                    {
                        "range_m": float(ranges_m[idx]),
                        "tl_db": val,
                        "relative_gain_db": gain,
                    }
                )
    peaks.sort(key=lambda item: item["tl_db"])
    return peaks[:max_peaks]


def extract_field_features(
    result: ForwardResult,
    *,
    tl_threshold_db: float = 80.0,
    top_k_modes: int = 5,
) -> ToolResult:
    """Compress ForwardResult arrays into structured, receipt-anchored physical features."""
    try:
        provider = result.provenance.get("provider") if isinstance(result.provenance, dict) else None
        features: dict[str, Any] = {
            "model_id": result.model_id,
            "provider": provider,
            "frequency_hz": float(result.frequency_hz),
            "field_axes": list(result.field_axes),
            "coordinates": {
                "source_depths_m": [float(v) for v in np.asarray(result.source_depths_m, dtype=float).ravel()],
                "receiver_depths_m": [float(v) for v in np.asarray(result.receiver_depths_m, dtype=float).ravel()],
                "ranges_m_bounds": (
                    [float(result.ranges_m[0]), float(result.ranges_m[-1])]
                    if result.ranges_m.size > 0
                    else []
                ),
                "num_ranges": int(result.ranges_m.size),
            },
            "diagnostics": dict(result.diagnostics),
        }

        warnings_list: list[dict[str, Any]] = []

        # 1. Transmission Loss (TL) statistics & shadow-zone geometry
        tl_arr = result.transmission_loss_db
        if tl_arr is None and result.pressure is not None:
            tl_arr = -20.0 * np.log10(np.maximum(np.abs(result.pressure), 1.0e-15))
        if tl_arr is not None:
            tl_np = np.asarray(tl_arr, dtype=float)
            finite = np.isfinite(tl_np)
            finite_frac = float(np.mean(finite)) if tl_np.size else 0.0
            vals = tl_np[finite]
            tl_stats: dict[str, Any] = {
                "shape": list(tl_np.shape),
                "finite_fraction": finite_frac,
                "threshold_db": float(tl_threshold_db),
            }
            if vals.size > 0:
                tl_stats.update(
                    {
                        "mean_db": float(np.mean(vals)),
                        "median_db": float(np.median(vals)),
                        "min_db": float(np.min(vals)),
                        "max_db": float(np.max(vals)),
                        "p05_db": float(np.percentile(vals, 5)),
                        "p95_db": float(np.percentile(vals, 95)),
                        "shadow_fraction": float(np.mean(vals > tl_threshold_db)),
                    }
                )

                # Shadow-zone spatial bounding box & convergence-zone peaks on (..., z, r)
                ranges = np.asarray(result.ranges_m, dtype=float)
                depths = np.asarray(result.receiver_depths_m, dtype=float)
                if tl_np.ndim >= 2 and tl_np.shape[-1] == ranges.size and tl_np.shape[-2] == depths.size:
                    tl_2d = tl_np.reshape(-1, depths.size, ranges.size)[0]
                    shadow_mask = np.isfinite(tl_2d) & (tl_2d > tl_threshold_db)
                    if np.any(shadow_mask):
                        iz_idx, ir_idx = np.where(shadow_mask)
                        tl_stats["shadow_bbox"] = {
                            "depth_m": [float(depths[iz_idx.min()]), float(depths[iz_idx.max()])],
                            "range_m": [float(ranges[ir_idx.min()]), float(ranges[ir_idx.max()])],
                        }
                    else:
                        tl_stats["shadow_bbox"] = None

                    # Depth-averaged TL curve for convergence zone peaks
                    with np.errstate(invalid="ignore"):
                        tl_range_curve = np.nanmedian(tl_2d, axis=0)
                    tl_stats["convergence_zones"] = _find_convergence_zone_peaks(ranges, tl_range_curve)
            features["tl_features"] = tl_stats

            if finite_frac < 1.0:
                warnings_list.append(
                    {
                        "severity": "warning",
                        "code": "NON_FINITE_TL",
                        "message": f"Only {finite_frac * 100:.2f}% of TL cells are finite.",
                    }
                )

        # 2. Modal features (if present or reported in diagnostics)
        mode_info: dict[str, Any] = {}
        if result.modes is not None:
            mode_sets = getattr(result.modes, "sets", None) or ()
            if len(mode_sets) > 0:
                first_set = mode_sets[0]
                k_vals = np.asarray(first_set.wavenumbers, dtype=complex)
                mode_info["num_modes_returned"] = int(k_vals.size)
                if k_vals.size > 0 and result.frequency_hz > 0.0:
                    omega = 2.0 * np.pi * float(result.frequency_hz)
                    c_phase = omega / np.maximum(np.real(k_vals), 1.0e-30)
                    k_top = min(top_k_modes, k_vals.size)
                    mode_info["top_modes"] = [
                        {
                            "index": i + 1,
                            "k_real": float(np.real(k_vals[i])),
                            "k_imag": float(np.imag(k_vals[i])),
                            "phase_speed_mps": float(c_phase[i]),
                        }
                        for i in range(k_top)
                    ]
        for diag_key in ("modes_found", "modes_available", "mode_cap_applied", "modes_synthesized"):
            if diag_key in result.diagnostics:
                mode_info[diag_key] = result.diagnostics[diag_key]
        if mode_info:
            features["mode_features"] = mode_info
            if mode_info.get("mode_cap_applied"):
                warnings_list.append(
                    {
                        "severity": "warning",
                        "code": "MODE_CAP_APPLIED",
                        "message": "Modal solver reached max_modes cap; high-order modes may be truncated.",
                        "suggestion": "Increase controls.max_modes and re-run refinement study.",
                    }
                )

        # 3. Arrival features (if present)
        if result.arrivals is not None:
            records = getattr(result.arrivals, "records", None)
            if records is not None:
                flat = np.asarray(records, dtype=object).ravel()
                delays = []
                amps = []
                total_arrivals = 0
                for cell in flat:
                    if cell is None:
                        continue
                    c_delays = np.asarray(getattr(cell, "delays", ()), dtype=complex)
                    c_amps = np.asarray(getattr(cell, "amplitudes", ()), dtype=complex)
                    total_arrivals += int(c_delays.size)
                    if c_delays.size > 0:
                        delays.append(np.real(c_delays))
                        amps.append(np.abs(c_amps))
                arr_summary: dict[str, Any] = {"total_arrivals": total_arrivals, "receiver_cells": int(flat.size)}
                if delays:
                    all_d = np.concatenate(delays)
                    all_a = np.concatenate(amps)
                    weights = all_a ** 2
                    w_sum = float(np.sum(weights))
                    mean_d = float(np.sum(weights * all_d) / w_sum) if w_sum > 0 else float(np.mean(all_d))
                    rms_spread = (
                        float(np.sqrt(np.sum(weights * (all_d - mean_d) ** 2) / w_sum))
                        if w_sum > 0
                        else float(np.std(all_d))
                    )
                    arr_summary.update(
                        {
                            "first_arrival_s": float(np.min(all_d)),
                            "last_arrival_s": float(np.max(all_d)),
                            "weighted_mean_delay_s": mean_d,
                            "rms_delay_spread_s": rms_spread,
                        }
                    )
                features["arrival_features"] = arr_summary

        receipt_summary = _extract_receipt_summary(result)
        return ToolResult(
            ok=True,
            tool="extract_field_features",
            data=features,
            warnings=warnings_list,
            receipt=receipt_summary,
        )
    except Exception as exc:
        return ToolResult(ok=False, tool="extract_field_features", error=classify_exception(exc))
