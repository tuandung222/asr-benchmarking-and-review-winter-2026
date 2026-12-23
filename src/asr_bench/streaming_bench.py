"""Streaming ASR benchmarking: First-Token, Chunk p95, Endpoint, Flicker (UER) & Concurrency."""

from __future__ import annotations

import numpy as np


def compute_partial_flicker(partials: list[str]) -> dict[str, float]:
    """Measure Partial Flicker / Unstable Emission Rate (UER) across consecutive streaming partials.

    A prefix token that changes or disappears in the next partial causes visual jitter for users.
    """
    if len(partials) < 2:
        return {"total_transitions": 0.0, "unstable_edits": 0.0, "flicker_rate_pct": 0.0}

    unstable_edits = 0
    total_prefix_tokens = 0
    for prev, curr in zip(partials[:-1], partials[1:], strict=True):
        p_toks = prev.strip().split()
        c_toks = curr.strip().split()
        if not p_toks:
            continue
        total_prefix_tokens += len(p_toks)
        # Count how many previously emitted tokens were altered or retracted
        overlap = min(len(p_toks), len(c_toks))
        mismatches = sum(1 for i in range(overlap) if p_toks[i] != c_toks[i])
        retractions = max(0, len(p_toks) - len(c_toks))
        unstable_edits += mismatches + retractions

    rate = 100.0 * unstable_edits / max(total_prefix_tokens, 1)
    return {
        "total_transitions": float(len(partials) - 1),
        "unstable_edits": float(unstable_edits),
        "flicker_rate_pct": round(rate, 2),
    }


def simulate_streaming_latency_profile(
    chunk_ms: float = 160.0,
    lookahead_ms: float = 40.0,
    endpoint_silence_ms: float = 800.0,
    mean_compute_ms: float = 28.0,
    jitter_ms: float = 9.0,
    n_chunks: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """Simulate streaming chunk latency distribution and user-perceived end-to-end latency."""
    rng = np.random.default_rng(seed)
    # Log-normal tail jitter mimicking CPU contention / GC pauses
    raw_ms = mean_compute_ms + rng.gamma(shape=2.0, scale=jitter_ms / 2.0, size=n_chunks)
    p50 = float(np.percentile(raw_ms, 50))
    p95 = float(np.percentile(raw_ms, 95))
    p99 = float(np.percentile(raw_ms, 99))
    rtf = float(np.mean(raw_ms)) / chunk_ms
    first_token_p50 = chunk_ms + lookahead_ms + p50
    first_token_p95 = chunk_ms + lookahead_ms + p95
    final_p95 = endpoint_silence_ms + p95
    return {
        "chunk_ms": chunk_ms,
        "compute_p50_ms": round(p50, 1),
        "compute_p95_ms": round(p95, 1),
        "compute_p99_ms": round(p99, 1),
        "rtf": round(rtf, 3),
        "first_token_p50_ms": round(first_token_p50, 1),
        "first_token_p95_ms": round(first_token_p95, 1),
        "endpoint_final_p95_ms": round(final_p95, 1),
        "realtime_safe": float(p99 < chunk_ms),
    }


def simulate_streaming_concurrency(
    streams_grid: tuple[int, ...] = (1, 2, 4, 8, 12, 16),
    chunk_ms: float = 160.0,
    single_stream_ms: float = 16.0,
    knee_streams: float = 8.0,
) -> list[dict[str, float]]:
    """Model chunk p95 latency and realtime capacity under N concurrent streaming sessions."""
    rows: list[dict[str, float]] = []
    for n in streams_grid:
        # Queueing delay accelerates sharply once N exceeds hardware concurrency knee
        queue_factor = 1.0 + 0.14 * n + 0.65 * max(0.0, (n - knee_streams) / knee_streams) ** 2.1
        p50 = single_stream_ms * (1.0 + 0.08 * n)
        p95 = single_stream_ms * queue_factor * 1.45
        rows.append(
            {
                "streams": float(n),
                "chunk_p50_ms": round(p50, 1),
                "chunk_p95_ms": round(p95, 1),
                "within_sla": float(p95 <= chunk_ms),
            }
        )
    return rows
