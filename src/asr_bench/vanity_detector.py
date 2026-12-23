"""Forensic detector for inflated, cherry-picked, or vanity ASR benchmark claims."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel


def analyze_relative_vs_absolute_wer(
    wer_baseline_pct: float,
    wer_candidate_pct: float,
) -> dict[str, float | bool | str]:
    """Compare absolute WER gain (pp) vs relative WERR (%) and flag headline inflation.

    A small absolute gain on an already low clean baseline can look huge in relative terms
    (e.g., 2.0% -> 1.5% is only 0.5 pp absolute, yet 25% relative WERR).
    """
    if wer_baseline_pct <= 0.0:
        raise ValueError("wer_baseline_pct must be > 0")
    abs_gain = wer_baseline_pct - wer_candidate_pct
    rel_werr = 100.0 * abs_gain / wer_baseline_pct
    inflated = bool(wer_baseline_pct <= 4.0 and abs_gain < 0.6 and rel_werr >= 15.0)
    return {
        "wer_baseline_pct": round(wer_baseline_pct, 2),
        "wer_candidate_pct": round(wer_candidate_pct, 2),
        "abs_gain_pp": round(abs_gain, 2),
        "rel_werr_pct": round(rel_werr, 1),
        "inflated_relative_headline": inflated,
        "flag": "INFLATED_RELATIVE_HEADLINE" if inflated else "NORMAL",
    }


def simulate_outlier_trimming_illusion(
    ref_lengths: np.ndarray,
    errors: np.ndarray,
    *,
    trim_top_pct: float = 5.0,
) -> dict[str, float]:
    """Show how silently dropping the worst X% utterances artificially lowers corpus WER."""
    lens = np.asarray(ref_lengths, dtype=np.float64)
    errs = np.asarray(errors, dtype=np.float64)
    if lens.shape != errs.shape or lens.size < 10:
        raise ValueError("ref_lengths and errors must match with N >= 10")
    if not (0.0 <= trim_top_pct < 50.0):
        raise ValueError("trim_top_pct must be in [0, 50)")

    raw_wer = 100.0 * float(np.sum(errs)) / max(float(np.sum(lens)), 1.0)
    per_utt_wer = errs / np.maximum(lens, 1.0)
    n_drop = int(round(lens.size * trim_top_pct / 100.0))
    keep_idx = np.argsort(per_utt_wer)[: max(lens.size - n_drop, 1)]
    trimmed_wer = 100.0 * float(np.sum(errs[keep_idx])) / max(float(np.sum(lens[keep_idx])), 1.0)
    fake_gain = raw_wer - trimmed_wer
    fake_werr = 100.0 * fake_gain / max(raw_wer, 1e-9)
    return {
        "n_total": float(lens.size),
        "n_dropped": float(n_drop),
        "raw_wer_pct": round(raw_wer, 2),
        "trimmed_wer_pct": round(trimmed_wer, 2),
        "fake_abs_gain_pp": round(fake_gain, 2),
        "fake_rel_werr_pct": round(fake_werr, 1),
    }


class VanityClaimProfile(BaseModel):
    """Structured audit checklist for spotting exaggerated or vanity ASR claims."""

    report_name: str
    headline_uses_relative_werr_only: bool
    undisclosed_outlier_trimming: bool
    uses_oracle_vad_segments: bool
    rtfx_is_model_only_no_e2e: bool
    streaming_reports_mean_only_no_p95: bool
    tuned_on_test_without_holdout: bool


_VANITY_QUESTIONS: dict[str, str] = {
    "headline_uses_relative_werr_only": (
        "Cho xem Baseline WER tuyệt đối và mức giảm theo điểm phần trăm (pp) trên từng lát cắt."
    ),
    "undisclosed_outlier_trimming": (
        "Tập test gốc có bao nhiêu câu? Có lọc bỏ câu WER > 100% hoặc câu bị hallucination không?"
    ),
    "uses_oracle_vad_segments": (
        "Kết quả WER thay đổi ra sao khi chạy End-to-End bằng VAD thực tế thay vì đoạn cắt sẵn?"
    ),
    "rtfx_is_model_only_no_e2e": (
        "RTFx End-to-End (gồm decode audio + VAD + inference + post-process) "
        "ở batch thực tế là bao nhiêu?"
    ),
    "streaming_reports_mean_only_no_p95": (
        "First-Token Latency (gồm chunk + lookahead) và Chunk Compute p95/p99 "
        "dưới tải đa luồng là bao nhiêu?"
    ),
    "tuned_on_test_without_holdout": (
        "Cấu hình beam/LM này được tune trên Dev hay trên chính Test set? "
        "Có kết quả trên tập hold-out độc lập không?"
    ),
}


def audit_vanity_claims(profile: VanityClaimProfile) -> dict[str, Any]:
    """Score a report for vanity/exaggeration patterns and return forensic challenge questions."""
    flags = {k: bool(getattr(profile, k)) for k in _VANITY_QUESTIONS}
    triggered = [k for k, is_bad in flags.items() if is_bad]
    n_flags = len(triggered)
    if n_flags == 0:
        risk = "LOW"
    elif n_flags <= 2:
        risk = "MODERATE"
    else:
        risk = "HIGH"
    return {
        "report_name": profile.report_name,
        "risk_level": risk,
        "triggered_count": n_flags,
        "triggered_flags": triggered,
        "forensic_questions": [_VANITY_QUESTIONS[k] for k in triggered],
    }
