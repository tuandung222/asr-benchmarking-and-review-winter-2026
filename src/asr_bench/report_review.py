"""Automated auditor for Speech Scientist A/B reports and fail-closed Sign-off Gate."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from asr_bench.metrics import compute_asr_metrics
from asr_bench.offline_bench import compute_offline_rtf_metrics
from asr_bench.significance import mapsswe_test, paired_bootstrap_wer
from asr_bench.streaming_bench import compute_partial_flicker, simulate_streaming_latency_profile


class ScientistReportSubmission(BaseModel):
    """Structured fields extracted from a Speech Scientist's promotion report."""

    title: str
    mode: str  # "offline" or "streaming"
    wer_baseline_pct: float
    wer_candidate_pct: float
    p_value: float | None
    ci95_excludes_zero: bool
    has_domain_slices: bool
    has_silence_hallucination_check: bool
    normalization_identical: bool
    nfc_verified: bool
    leakage_checked: bool
    latency_p95_ms: float | None
    latency_budget_ms: float
    flicker_rate_pct: float | None = None


def audit_scientist_report(sub: ScientistReportSubmission) -> dict[str, Any]:
    """Audit a Speech Scientist report against 8 mandatory production sign-off criteria."""
    checks: dict[str, bool] = {
        "stat_significance_reported": sub.p_value is not None and sub.p_value < 0.05,
        "bootstrap_ci_clean": sub.ci95_excludes_zero,
        "domain_and_noise_slices": sub.has_domain_slices,
        "silence_hallucination_audited": sub.has_silence_hallucination_check,
        "identical_text_normalization": sub.normalization_identical,
        "vietnamese_nfc_verified": sub.nfc_verified,
        "test_leakage_checked": sub.leakage_checked,
        "latency_p95_within_sla": (
            sub.latency_p95_ms is not None and sub.latency_p95_ms <= sub.latency_budget_ms
        ),
    }
    if sub.mode == "streaming":
        checks["streaming_flicker_ok"] = (
            sub.flicker_rate_pct is not None and sub.flicker_rate_pct <= 8.0
        )

    failed = [k for k, ok in checks.items() if not ok]
    verdict = "APPROVE" if not failed else ("REVISE" if len(failed) <= 2 else "REJECT")
    return {
        "title": sub.title,
        "verdict": verdict,
        "passed_count": sum(checks.values()),
        "total_checks": len(checks),
        "failed_checks": failed,
        "checks": checks,
    }


SAMPLE_SCIENTIST_REPORTS: list[ScientistReportSubmission] = [
    ScientistReportSubmission(
        title="Case A: Zipformer-vi v2.1 (Streaming, đủ kiểm định)",
        mode="streaming",
        wer_baseline_pct=9.4,
        wer_candidate_pct=7.9,
        p_value=0.0021,
        ci95_excludes_zero=True,
        has_domain_slices=True,
        has_silence_hallucination_check=True,
        normalization_identical=True,
        nfc_verified=True,
        leakage_checked=True,
        latency_p95_ms=54.0,
        latency_budget_ms=160.0,
        flicker_rate_pct=3.8,
    ),
    ScientistReportSubmission(
        title="Case B: Whisper-FT v1.3 (Offline, báo cáo làm đẹp số)",
        mode="offline",
        wer_baseline_pct=8.8,
        wer_candidate_pct=7.6,
        p_value=None,
        ci95_excludes_zero=False,
        has_domain_slices=False,
        has_silence_hallucination_check=False,
        normalization_identical=False,
        nfc_verified=True,
        leakage_checked=False,
        latency_p95_ms=None,
        latency_budget_ms=1200.0,
    ),
    ScientistReportSubmission(
        title="Case C: FastConformer-TDT v3 (Streaming, rủi ro tail latency)",
        mode="streaming",
        wer_baseline_pct=8.5,
        wer_candidate_pct=7.4,
        p_value=0.0084,
        ci95_excludes_zero=True,
        has_domain_slices=True,
        has_silence_hallucination_check=True,
        normalization_identical=True,
        nfc_verified=True,
        leakage_checked=True,
        latency_p95_ms=192.0,
        latency_budget_ms=160.0,
        flicker_rate_pct=12.4,
    ),
]


def run_benchmark_signoff_gate(report_md: Path | None = None) -> dict[str, Any]:
    """Run deterministic end-to-end A/B benchmark verification and emit QMD report."""
    # 1. Verify Vietnamese metrics + NFC
    refs = ["hôm nay trời hà nội mát mẻ", "chuyển năm triệu đồng vào tài khoản"]
    hyps = ["hôm nay trời hà nội mát mẻ", "chuyển năm triệu đồng vào tài khoản"]
    acc = compute_asr_metrics(refs, hyps, normalize_nfc=True)

    # 2. Verify MAPSSWE + Paired Bootstrap on synthetic 400-utterance A/B split
    rng = np.random.default_rng(42)
    lens = rng.integers(8, 26, size=400)
    err_a = rng.binomial(lens, 0.095)
    err_b = rng.binomial(lens, 0.078)
    msw = mapsswe_test(err_a, err_b)
    boot = paired_bootstrap_wer(lens, err_a, err_b, num_samples=2000, seed=42)

    # 3. Verify Offline RTFx & Streaming SLA + Flicker
    off = compute_offline_rtf_metrics(
        [10.0] * 10, [0.14, 0.15, 0.16, 0.14, 0.18, 0.15, 0.17, 0.15, 0.16, 0.21]
    )
    stm = simulate_streaming_latency_profile(chunk_ms=160.0, mean_compute_ms=28.0)
    flk = compute_partial_flicker(["hôm nay", "hôm nay trời", "hôm nay trời đẹp"])

    # 4. Audit 3 sample Speech Scientist reports
    audits = [audit_scientist_report(s) for s in SAMPLE_SCIENTIST_REPORTS]
    verdicts_ok = (
        audits[0]["verdict"] == "APPROVE"
        and audits[1]["verdict"] == "REJECT"
        and audits[2]["verdict"] == "REVISE"
    )

    gate_passed = bool(
        acc["wer_pct"] == 0.0
        and msw["significant_005"]
        and boot["ci_excludes_zero"]
        and off["rtfx"] > 40.0
        and stm["realtime_safe"] == 1.0
        and flk["flicker_rate_pct"] == 0.0
        and verdicts_ok
    )

    summary = {
        "run_date": datetime.now(tz=UTC).strftime("%Y-%m-%d"),
        "wer_a_pct": boot["wer_a_pct"],
        "wer_b_pct": boot["wer_b_pct"],
        "wer_gain_pp": boot["wer_gain_pp"],
        "mapsswe_p": msw["p_value"],
        "offline_rtfx": off["rtfx"],
        "streaming_p95_ms": stm["compute_p95_ms"],
        "audits": audits,
        "gate_passed": gate_passed,
    }

    if report_md is not None:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        run_date = summary["run_date"]
        ci_txt = f"[{boot['ci95_low_pp']}, {boot['ci95_high_pp']}]"
        wer_cell = (
            f"`{boot['wer_a_pct']}% -> {boot['wer_b_pct']}%` "
            f"(`+{boot['wer_gain_pp']} pp`, CI `{ci_txt}`)"
        )
        m_rows = [
            ("WER A vs B (Paired Bootstrap 95% CI)", wer_cell, bool(boot["ci_excludes_zero"])),
            (
                "MAPSSWE p-value (Gillick & Cox 1989)",
                f"`p = {msw['p_value']}` (`Z = {msw['z_stat']}`)",
                bool(msw["significant_005"]),
            ),
            (
                "Offline Throughput (RTFx / p95)",
                f"`{off['rtfx']}x` (`p95 = {off['latency_p95_ms']} ms`)",
                off["rtfx"] > 40.0,
            ),
            (
                "Streaming Chunk Latency (chunk=160ms)",
                f"`p95 = {stm['compute_p95_ms']} ms`, `p99 = {stm['compute_p99_ms']} ms`",
                stm["realtime_safe"] == 1.0,
            ),
        ]
        lines = [
            "---",
            'title: "Báo cáo Benchmark & Sign-off Gate (Tự động)"',
            f'subtitle: "Kiểm định A/B Offline, Streaming và audit 3 báo cáo ({run_date})"',
            "---",
            "",
            "## 1. Kết quả Kiểm định Thống kê & Hiệu năng (A/B 400 câu)",
            "",
            "| Hạng mục | Kết quả | Trạng thái |",
            "| --- | ---: | :---: |",
        ]
        for lbl, val, ok in m_rows:
            st = "PASS" if ok else "FAIL"
            lines.append(f"| **{lbl}** | {val} | `{st}` |")
        lines.extend(
            [
                "",
                "## 2. Kết quả Audit 3 Báo cáo Giải trình của Speech Scientist",
                "",
                "| Hồ sơ báo cáo | Điểm đạt | Kết luận | Hạng mục chưa đạt |",
                "| --- | :---: | :---: | --- |",
            ]
        )
        for a in audits:
            failed_str = ", ".join(a["failed_checks"]) if a["failed_checks"] else "Không có"
            score = f"`{a['passed_count']}/{a['total_checks']}`"
            lines.append(f"| **{a['title']}** | {score} | `{a['verdict']}` | {failed_str} |")
        final_st = "PASS" if gate_passed else "FAIL"
        lines.append(f"\n**Tổng kết Sign-off Gate:** **`{final_st}`** (fail-closed CI).\n")
        report_md.write_text("\n".join(lines), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ASR Benchmark & Report Review Gate.")
    parser.add_argument("--report-md", type=Path, default=None)
    args = parser.parse_args()
    res = run_benchmark_signoff_gate(report_md=args.report_md)
    print(
        f"Sign-off Gate: {'PASS' if res['gate_passed'] else 'FAIL'} | "
        f"WER {res['wer_a_pct']}%->{res['wer_b_pct']}% (p={res['mapsswe_p']}) | "
        f"Offline RTFx={res['offline_rtfx']}x | Streaming p95={res['streaming_p95_ms']}ms"
    )
    if not res["gate_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
