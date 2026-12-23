"""Unit tests for ASR accuracy metrics, MAPSSWE/Bootstrap, offline/streaming bench, and audit."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np

from asr_bench.metrics import compute_asr_metrics, compute_entity_recall
from asr_bench.offline_bench import (
    compute_offline_rtf_metrics,
    find_pareto_frontier,
    simulate_long_form_scaling,
    simulate_offline_batch_scaling,
)
from asr_bench.report_review import (
    SAMPLE_SCIENTIST_REPORTS,
    audit_scientist_report,
    run_benchmark_signoff_gate,
)
from asr_bench.significance import mapsswe_test, paired_bootstrap_wer
from asr_bench.streaming_bench import (
    compute_partial_flicker,
    simulate_streaming_concurrency,
    simulate_streaming_latency_profile,
)
from asr_bench.vanity_detector import (
    VanityClaimProfile,
    analyze_relative_vs_absolute_wer,
    audit_vanity_claims,
    simulate_outlier_trimming_illusion,
)


def test_metrics_wer_mer_wil_nfc_and_entity_recall() -> None:
    refs = ["chuyển năm triệu cho nguyễn văn an"]
    hyps = ["chuyển năm triệu cho nguyễn văn bình"]
    m = compute_asr_metrics(refs, hyps, normalize_nfc=True)
    assert m["wer_pct"] > 0.0
    assert m["mer_pct"] <= m["wer_pct"]
    assert m["wil_pct"] >= m["mer_pct"]

    nfd_hyp = [unicodedata.normalize("NFD", refs[0])]
    assert compute_asr_metrics(refs, nfd_hyp, normalize_nfc=True)["wer_pct"] == 0.0
    assert compute_asr_metrics(refs, nfd_hyp, normalize_nfc=False)["wer_pct"] > 20.0

    ent = compute_entity_recall(refs, hyps, ["năm triệu", "nguyễn văn an"])
    assert ent["entity_recall_pct"] == 50.0


def test_mapsswe_and_paired_bootstrap_significance() -> None:
    rng = np.random.default_rng(7)
    lens = rng.integers(10, 25, size=300)
    ea = rng.binomial(lens, 0.11)
    eb = rng.binomial(lens, 0.08)
    msw = mapsswe_test(ea, eb)
    boot = paired_bootstrap_wer(lens, ea, eb, num_samples=1500, seed=7)
    assert msw["significant_005"] is True
    assert boot["wer_gain_pp"] > 1.5
    assert boot["ci_excludes_zero"] is True


def test_offline_benchmark_metrics_and_pareto() -> None:
    off = compute_offline_rtf_metrics([10.0, 20.0, 30.0], [0.2, 0.4, 0.6])
    assert off["rtf"] == 0.02
    assert off["rtfx"] == 50.0

    batch_rows = simulate_offline_batch_scaling()
    assert batch_rows[-1]["rtfx"] > batch_rows[0]["rtfx"]

    lf = simulate_long_form_scaling()
    assert lf[-1]["speedup_x"] > 1.5

    frontier = find_pareto_frontier(
        [
            {"name": "M1", "wer_pct": 6.5, "rtfx": 40.0},
            {"name": "M2", "wer_pct": 8.0, "rtfx": 120.0},
            {"name": "M3_dom", "wer_pct": 8.5, "rtfx": 100.0},
        ]
    )
    assert frontier == ["M1", "M2"]


def test_streaming_flicker_latency_and_concurrency() -> None:
    clean = compute_partial_flicker(["hôm", "hôm nay", "hôm nay trời đẹp"])
    jittery = compute_partial_flicker(["hôm nay", "hôm qua trời", "hôm nay trời đẹp"])
    assert clean["flicker_rate_pct"] == 0.0
    assert jittery["flicker_rate_pct"] > 0.0

    prof = simulate_streaming_latency_profile(chunk_ms=160.0, mean_compute_ms=25.0)
    assert prof["realtime_safe"] == 1.0
    assert prof["first_token_p95_ms"] > prof["chunk_ms"]

    conc = simulate_streaming_concurrency()
    assert conc[0]["within_sla"] == 1.0
    assert conc[-1]["chunk_p95_ms"] > conc[0]["chunk_p95_ms"]


def test_scientist_report_audit_and_gate(tmp_path: Path) -> None:
    audits = [audit_scientist_report(s) for s in SAMPLE_SCIENTIST_REPORTS]
    assert [a["verdict"] for a in audits] == ["APPROVE", "REJECT", "REVISE"]

    rep_md = tmp_path / "gate.qmd"
    res = run_benchmark_signoff_gate(report_md=rep_md)
    assert res["gate_passed"] is True
    assert rep_md.is_file()


def test_vanity_detector_and_outlier_trimming() -> None:
    rel = analyze_relative_vs_absolute_wer(2.0, 1.5)
    assert rel["abs_gain_pp"] == 0.5
    assert rel["rel_werr_pct"] == 25.0
    assert rel["inflated_relative_headline"] is True

    rng = np.random.default_rng(123)
    lens = rng.integers(8, 22, size=400)
    errs = rng.binomial(lens, 0.08)
    errs[:20] += 18  # Inject 5% hallucination outliers
    trim = simulate_outlier_trimming_illusion(lens, errs, trim_top_pct=5.0)
    assert trim["trimmed_wer_pct"] < trim["raw_wer_pct"]
    assert trim["fake_abs_gain_pp"] > 3.0

    bad = VanityClaimProfile(
        report_name="Vendor Pitch v1",
        headline_uses_relative_werr_only=True,
        undisclosed_outlier_trimming=True,
        uses_oracle_vad_segments=True,
        rtfx_is_model_only_no_e2e=True,
        streaming_reports_mean_only_no_p95=False,
        tuned_on_test_without_holdout=True,
    )
    audit = audit_vanity_claims(bad)
    assert audit["risk_level"] == "HIGH"
    assert audit["triggered_count"] == 5
    assert len(audit["forensic_questions"]) == 5
