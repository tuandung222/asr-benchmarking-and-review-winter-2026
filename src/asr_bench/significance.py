"""Statistical significance tests for ASR: MAPSSWE (Gillick & Cox 1989) and Paired Bootstrap."""

from __future__ import annotations

import math

import numpy as np


def mapsswe_test(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
) -> dict[str, float | bool]:
    """Matched-Pairs Sentence-Segment Word Error test (Gillick & Cox, ICASSP 1989).

    Compares per-utterance word error counts (A = baseline, B = candidate).
    Positive mean_diff means B has fewer errors than A.
    """
    ea = np.asarray(errors_a, dtype=np.float64)
    eb = np.asarray(errors_b, dtype=np.float64)
    if ea.shape != eb.shape or ea.size < 2:
        raise ValueError("errors_a and errors_b must have identical shape with N >= 2")

    diff = ea - eb
    n = float(diff.size)
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1))
    if std_d == 0.0:
        z_stat = 0.0 if mean_d == 0.0 else math.copysign(1e6, mean_d)
        p_val = 1.0 if mean_d == 0.0 else 0.0
    else:
        se = std_d / math.sqrt(n)
        z_stat = mean_d / se
        p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))

    return {
        "n_utterances": n,
        "mean_error_diff": round(mean_d, 4),
        "z_stat": round(z_stat, 4),
        "p_value": round(p_val, 6),
        "significant_005": bool(p_val < 0.05),
        "significant_001": bool(p_val < 0.01),
    }


def paired_bootstrap_wer(
    ref_lengths: np.ndarray,
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    *,
    num_samples: int = 2000,
    seed: int = 42,
) -> dict[str, float | bool]:
    """Paired Bootstrap Resampling for WER difference (Bisani & Ney, ICASSP 2004).

    Returns corpus WER of A, B, delta (A - B in percentage points), 95% CI, and P(B better than A).
    """
    lens = np.asarray(ref_lengths, dtype=np.float64)
    ea = np.asarray(errors_a, dtype=np.float64)
    eb = np.asarray(errors_b, dtype=np.float64)
    if not (lens.shape == ea.shape == eb.shape) or lens.size < 2:
        raise ValueError("Input arrays must match in length with N >= 2")

    total_ref = float(np.sum(lens))
    wer_a = 100.0 * float(np.sum(ea)) / max(total_ref, 1.0)
    wer_b = 100.0 * float(np.sum(eb)) / max(total_ref, 1.0)
    obs_gain = wer_a - wer_b

    rng = np.random.default_rng(seed)
    n = lens.size
    idx = rng.integers(0, n, size=(num_samples, n))
    boot_ref = np.maximum(np.sum(lens[idx], axis=1), 1.0)
    boot_wa = 100.0 * np.sum(ea[idx], axis=1) / boot_ref
    boot_wb = 100.0 * np.sum(eb[idx], axis=1) / boot_ref
    gains = boot_wa - boot_wb

    ci_lo, ci_hi = np.percentile(gains, [2.5, 97.5])
    prob_b_better = float(np.mean(gains > 0.0))
    return {
        "wer_a_pct": round(wer_a, 2),
        "wer_b_pct": round(wer_b, 2),
        "wer_gain_pp": round(obs_gain, 2),
        "ci95_low_pp": round(float(ci_lo), 2),
        "ci95_high_pp": round(float(ci_hi), 2),
        "prob_b_better": round(prob_b_better, 4),
        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }
