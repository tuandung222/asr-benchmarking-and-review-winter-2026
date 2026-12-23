"""Exact ASR accuracy metrics: WER, CER, MER, WIL, S/D/I breakdown, and Entity Recall."""

from __future__ import annotations

import re
import unicodedata

_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_vi_transcript(
    text: str,
    *,
    normalize_nfc: bool = True,
    strip_punct: bool = True,
    lowercase: bool = True,
) -> str:
    """Normalize Vietnamese transcript consistently for ASR scoring."""
    s = unicodedata.normalize("NFC", text) if normalize_nfc else text
    if lowercase:
        s = s.lower()
    if strip_punct:
        s = _PUNCT_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def align_sequence(ref: list[str], hyp: list[str]) -> dict[str, int]:
    """Compute minimum-edit alignment returning Hits (H), Subs (S), Dels (D), Ins (I)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    op = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        op[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        op[0][j] = "I"

    for i in range(1, n + 1):
        r_i = ref[i - 1]
        for j in range(1, m + 1):
            if r_i == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                op[i][j] = "H"
            else:
                sub = dp[i - 1][j - 1] + 1
                dele = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1
                best = min(sub, dele, ins)
                dp[i][j] = best
                if best == sub:
                    op[i][j] = "S"
                elif best == dele:
                    op[i][j] = "D"
                else:
                    op[i][j] = "I"

    hits = subs = dels = ins_c = 0
    i, j = n, m
    while i > 0 or j > 0:
        cur = op[i][j]
        if cur == "H":
            hits += 1
            i -= 1
            j -= 1
        elif cur == "S":
            subs += 1
            i -= 1
            j -= 1
        elif cur == "D":
            dels += 1
            i -= 1
        else:
            ins_c += 1
            j -= 1
    return {"H": hits, "S": subs, "D": dels, "I": ins_c}


def compute_asr_metrics(
    references: list[str],
    hypotheses: list[str],
    *,
    normalize_nfc: bool = True,
    strip_punct: bool = True,
) -> dict[str, float]:
    """Compute corpus WER, CER, MER, WIL (Morris et al., 2004), and S/D/I breakdown."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have equal length")

    w_h = w_s = w_d = w_i = 0
    c_s = c_d = c_i = c_ref = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        r_str = normalize_vi_transcript(ref, normalize_nfc=normalize_nfc, strip_punct=strip_punct)
        h_str = normalize_vi_transcript(hyp, normalize_nfc=normalize_nfc, strip_punct=strip_punct)
        w = align_sequence(r_str.split(), h_str.split())
        w_h += w["H"]
        w_s += w["S"]
        w_d += w["D"]
        w_i += w["I"]

        c = align_sequence(list(r_str), list(h_str))
        c_s += c["S"]
        c_d += c["D"]
        c_i += c["I"]
        c_ref += c["H"] + c["S"] + c["D"]

    ref_words = max(w_h + w_s + w_d, 1)
    hyp_words = max(w_h + w_s + w_i, 1)
    edits = w_s + w_d + w_i
    wer = 100.0 * edits / ref_words
    mer = 100.0 * edits / max(w_h + edits, 1)
    wil = 100.0 * (1.0 - (w_h / ref_words) * (w_h / hyp_words))
    cer = 100.0 * (c_s + c_d + c_i) / max(c_ref, 1)
    return {
        "wer_pct": round(wer, 2),
        "cer_pct": round(cer, 2),
        "mer_pct": round(mer, 2),
        "wil_pct": round(wil, 2),
        "sub_pct": round(100.0 * w_s / ref_words, 2),
        "del_pct": round(100.0 * w_d / ref_words, 2),
        "ins_pct": round(100.0 * w_i / ref_words, 2),
        "ref_words": float(w_h + w_s + w_d),
    }


def compute_entity_recall(
    references: list[str],
    hypotheses: list[str],
    entities: list[str],
) -> dict[str, float]:
    """Measure exact recall of critical domain entities (names, drugs, codes, amounts)."""
    norm_ents = [normalize_vi_transcript(e) for e in entities if e.strip()]
    total_occ = 0
    matched_occ = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        r_norm = normalize_vi_transcript(ref)
        h_norm = normalize_vi_transcript(hyp)
        for ent in norm_ents:
            if ent in r_norm:
                total_occ += 1
                if ent in h_norm:
                    matched_occ += 1
    recall = 100.0 * matched_occ / max(total_occ, 1)
    return {
        "entity_occurrences": float(total_occ),
        "entity_matched": float(matched_occ),
        "entity_recall_pct": round(recall, 2),
    }
