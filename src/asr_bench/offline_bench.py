"""Offline (non-streaming) ASR benchmarking: RTF, RTFx, batch scaling, and Pareto analysis."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_offline_rtf_metrics(
    audio_durations_sec: list[float],
    compute_times_sec: list[float],
) -> dict[str, float]:
    """Compute corpus RTF, inverse RTF (RTFx), and per-clip p50/p95/p99 latency."""
    aud = np.asarray(audio_durations_sec, dtype=np.float64)
    comp = np.asarray(compute_times_sec, dtype=np.float64)
    if aud.shape != comp.shape or aud.size == 0:
        raise ValueError("audio_durations_sec and compute_times_sec must match and be non-empty")

    total_aud = float(np.sum(aud))
    total_comp = max(float(np.sum(comp)), 1e-9)
    rtf = total_comp / max(total_aud, 1e-9)
    rtfx = total_aud / total_comp
    lat_ms = comp * 1000.0
    return {
        "total_audio_sec": round(total_aud, 2),
        "total_compute_sec": round(total_comp, 3),
        "rtf": round(rtf, 4),
        "rtfx": round(rtfx, 1),
        "latency_p50_ms": round(float(np.percentile(lat_ms, 50)), 1),
        "latency_p95_ms": round(float(np.percentile(lat_ms, 95)), 1),
        "latency_p99_ms": round(float(np.percentile(lat_ms, 99)), 1),
    }


def simulate_offline_batch_scaling(
    batch_sizes: tuple[int, ...] = (1, 4, 8, 16, 32, 64),
    clip_sec: float = 10.0,
    base_overhead_ms: float = 28.0,
    per_clip_compute_ms: float = 18.0,
    saturation_bs: float = 24.0,
) -> list[dict[str, float]]:
    """Model offline ASR batch throughput (RTFx) and per-batch latency vs batch size."""
    rows: list[dict[str, float]] = []
    for bs in batch_sizes:
        # Sub-linear scaling until GPU compute saturates around saturation_bs
        effective_parallel = bs / (1.0 + (bs / saturation_bs) ** 1.35)
        batch_ms = base_overhead_ms + per_clip_compute_ms * (bs / max(effective_parallel, 1.0)) * (
            1.0 + 0.012 * bs
        )
        total_audio_sec = bs * clip_sec
        rtfx = total_audio_sec / (batch_ms / 1000.0)
        rows.append(
            {
                "batch_size": float(bs),
                "batch_latency_ms": round(batch_ms, 1),
                "rtfx": round(rtfx, 1),
                "rtf": round(1.0 / rtfx, 4),
            }
        )
    return rows


def simulate_long_form_scaling(
    durations_sec: tuple[float, ...] = (5.0, 15.0, 30.0, 60.0, 120.0),
) -> list[dict[str, float]]:
    """Compare full-attention quadratic latency vs VAD-chunked linear latency on long audio."""
    rows: list[dict[str, float]] = []
    for d in durations_sec:
        # Full-attention grows with O(d^2); chunked (30s windows) grows linearly O(d)
        full_attn_ms = 35.0 + 6.5 * d + 0.14 * (d**2)
        chunked_ms = 35.0 + 9.2 * d
        rows.append(
            {
                "duration_sec": d,
                "full_attn_ms": round(full_attn_ms, 1),
                "chunked_ms": round(chunked_ms, 1),
                "speedup_x": round(full_attn_ms / chunked_ms, 2),
            }
        )
    return rows


def find_pareto_frontier(candidates: list[dict[str, Any]]) -> list[str]:
    """Return model names on the Pareto frontier (lower WER and higher RTFx)."""
    frontier: list[str] = []
    for c in candidates:
        dominated = False
        for other in candidates:
            if other["name"] == c["name"]:
                continue
            if other["wer_pct"] <= c["wer_pct"] and other["rtfx"] >= c["rtfx"]:
                if other["wer_pct"] < c["wer_pct"] or other["rtfx"] > c["rtfx"]:
                    dominated = True
                    break
        if not dominated:
            frontier.append(str(c["name"]))
    return frontier
