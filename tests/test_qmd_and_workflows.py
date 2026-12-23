"""Validate Quarto config, zero em-dash, anti-AI-slop, Mermaid echo:false, and lecture chunks."""

from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[1]
_PY_BLOCK_RE = re.compile(r"```\{python[^}]*\}\n(.*?)```", re.DOTALL)
_MERMAID_RE = re.compile(r"```\{mermaid\}\n(.*?)```", re.DOTALL)

_BANNED_PHRASES = [
    "\u2014",  # Zero em-dash policy
    "H100",
    "A100",
    "Điểm thiên tài",
    "điểm thiên tài",
    "vượt bậc",
    "sống còn",
    "Đọc biểu đồ trong 3 giây",
    "Bức tranh toàn cảnh",
    "chìa khóa vàng",
    "cách mạng hóa",
    "trong kỷ nguyên",
    "không thể phủ nhận",
    "bí quyết",
    "Bí quyết",
    "Quy tắc vàng",
    "quy tắc vàng",
    "Khoác áo",
    "khoác áo",
    "chốt hạ",
]


def _extract_hrefs(items: list) -> list[str]:
    out: list[str] = []
    for item in items:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            if isinstance(item.get("href"), str):
                out.append(item["href"])
            if isinstance(item.get("contents"), list):
                out.extend(_extract_hrefs(item["contents"]))
    return out


def test_quarto_config_and_workflows() -> None:
    cfg = yaml.safe_load((_ROOT / "_quarto.yml").read_text(encoding="utf-8"))
    assert cfg["project"]["type"] == "website"
    assert cfg["format"]["html"]["lightbox"] is True
    assert cfg["format"]["html"]["include-after-body"] == "assets/diagram-viewer.html"
    assert (_ROOT / "assets" / "diagram-viewer.html").is_file()

    for rel in _extract_hrefs(cfg["website"]["sidebar"]["contents"]) + _extract_hrefs(
        cfg["website"]["navbar"]["left"]
    ):
        assert (_ROOT / rel).is_file(), f"Missing Quarto target: {rel}"

    wfs = sorted((_ROOT / ".github" / "workflows").glob("*.yml"))
    assert len(wfs) >= 2
    for wf in wfs:
        data = yaml.safe_load(wf.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and "jobs" in data


def test_hygiene_no_emdash_no_slop_no_leaks() -> None:
    targets = (
        [
            _ROOT / "index.qmd",
            _ROOT / "syllabus.qmd",
            _ROOT / "glossary.qmd",
            _ROOT / "README.X.md",
        ]
        + sorted((_ROOT / "docs").glob("*.qmd"))
        + sorted((_ROOT / "reports").glob("*.qmd"))
        + sorted((_ROOT / "src").rglob("*.py"))
    )
    for path in targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        assert "file://" not in text, f"file:// leak in {path.name}"
        assert "/Users/" not in text, f"/Users/ leak in {path.name}"
        for phrase in _BANNED_PHRASES:
            assert phrase not in text, f"Banned token {phrase!r} in {path.name}"
        for m in _MERMAID_RE.findall(text):
            assert m.lstrip().startswith("%%| echo: false"), (
                f"Mermaid missing '%%| echo: false' in {path.name}"
            )
        if path.suffix in {".qmd", ".md"}:
            list_re = re.compile(r"^(?:[-*+]|\d+\.)\s+")
            in_code = False
            lines = text.splitlines()
            for idx, line in enumerate(lines):
                if line.strip().startswith("```"):
                    in_code = not in_code
                    continue
                if in_code or idx == 0:
                    continue
                if list_re.match(line):
                    prev = lines[idx - 1]
                    if (
                        prev.strip() != ""
                        and not list_re.match(prev.lstrip())
                        and not prev.startswith("   ")
                        and not prev.lstrip().startswith(("#", ">", ":::", "<", "|", "---"))
                        and not prev.strip().startswith("```")
                    ):
                        raise AssertionError(
                            f"Missing blank line before list at {path.name}:{idx + 1}"
                        )


def _lecture_qmds() -> list[Path]:
    return sorted((_ROOT / "docs").glob("[0-9][0-9]-*.qmd"))


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive:UserWarning")
@pytest.mark.parametrize("qmd_path", _lecture_qmds(), ids=lambda p: p.name)
def test_lecture_depth_and_python_chunks(
    qmd_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = qmd_path.read_text(encoding="utf-8")
    assert len(content.splitlines()) >= 175, f"{qmd_path.name} is too thin"
    assert "```{mermaid}" in content, f"{qmd_path.name} must include a Mermaid diagram"
    assert ".callout-warning" in content, f"{qmd_path.name} must include production pitfalls"
    assert ".callout-tip" in content, f"{qmd_path.name} must include a Cheat Sheet"
    assert "<details>" in content, f"{qmd_path.name} must include collapsible answers"
    assert "Tài liệu tham khảo" in content, f"{qmd_path.name} must include references"

    blocks = _PY_BLOCK_RE.findall(content)
    assert len(blocks) >= 2, f"Expected >= 2 python blocks in {qmd_path.name}"

    monkeypatch.setenv("MPLBACKEND", "Agg")
    prev_cwd = Path.cwd()
    ns: dict = {"__name__": "__main__"}
    try:
        os.chdir(qmd_path.parent)
        for idx, code in enumerate(blocks, start=1):
            exec(compile(code, f"{qmd_path.name}#chunk{idx}", "exec"), ns)
    finally:
        plt.close("all")
        os.chdir(prev_cwd)
