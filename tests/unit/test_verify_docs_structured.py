"""Negative-control unit tests for III-6 structured `--verify-docs` table & ratio verification."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))

from run_reproduction import build_scorecard, verify_docs  # noqa: E402


def test_verify_docs_structured_passes_clean_and_rejects_tampered_number_or_ratio():
    """III-6: Verify clean docs pass, AND tampering with EITHER a table numeric cell
    OR a stated speedup multiplier in `docs/reproduction_report.md` deterministically fails!"""
    sc = build_scorecard()
    ok, errs = verify_docs(sc, docs_root=ROOT)
    assert ok, f"Clean docs failed verify_docs: {errs}"

    with tempfile.TemporaryDirectory(prefix="timely_doc_neg_") as td:
        td_p = Path(td)
        (td_p / "docs").mkdir()
        for rel_dir in ("src", "benchmarks", "tests", "logs", "scripts"):
            (td_p / rel_dir).symlink_to(ROOT / rel_dir)
        shutil.copy2(ROOT / "README.md", td_p / "README.md")
        shutil.copy2(ROOT / "docs/reproduction_report.md", td_p / "docs/reproduction_report.md")
        shutil.copy2(ROOT / "docs/paper_audit.md", td_p / "docs/paper_audit.md")
        shutil.copy2(ROOT / "docs/architecture.md", td_p / "docs/architecture.md")
        shutil.copy2(ROOT / "docs/timelyrt_k500sm_paper.md", td_p / "docs/timelyrt_k500sm_paper.md")
        shutil.copy2(ROOT / "docs/experiment_log.md", td_p / "docs/experiment_log.md")
        if (ROOT / "docs/timelyrt_k500sm_paper.pdf").exists():
            (td_p / "docs/timelyrt_k500sm_paper.pdf").symlink_to(ROOT / "docs/timelyrt_k500sm_paper.pdf")

        orig_report = (td_p / "docs/reproduction_report.md").read_text(encoding="utf-8")
        orig_paper = (td_p / "docs/timelyrt_k500sm_paper.md").read_text(encoding="utf-8")
        orig_log = (td_p / "docs/experiment_log.md").read_text(encoding="utf-8")
        orig_arch = (td_p / "docs/architecture.md").read_text(encoding="utf-8")

        # Negative Control 1: Tamper with one SGLang 8B cell number (401.4 -> 412.6)
        tampered_num = orig_report.replace("401.4", "412.6", 1)
        assert tampered_num != orig_report
        (td_p / "docs/reproduction_report.md").write_text(tampered_num, encoding="utf-8")
        ok1, errs1 = verify_docs(sc, docs_root=td_p)
        assert not ok1 and any("numeric mismatch" in e for e in errs1), (
            f"Negative control 1 failed to catch tampered cell number: ok={ok1}, errs={errs1}"
        )

        # Negative Control 2: Tamper with the first stated 3-decimal speedup ratio in 8B Cold/Warm table
        import re as _re
        tampered_ratio, n_sub = _re.subn(r"1\.\d{3}×", "1.500×", orig_report, count=1)
        assert n_sub == 1 and tampered_ratio != orig_report
        (td_p / "docs/reproduction_report.md").write_text(tampered_ratio, encoding="utf-8")
        ok2, errs2 = verify_docs(sc, docs_root=td_p)
        assert not ok2 and any("Speedup ratio mismatch" in e for e in errs2), (
            f"Negative control 2 failed to catch tampered 8B speedup ratio: ok={ok2}, errs={errs2}"
        )

        # Negative Control 3 (FV-Round 4): Tamper a Qwen3-0.6B Cold-Unique vLLM ratio
        lines = orig_report.splitlines(keepends=True)
        tampered_06_lines = []
        hit_06 = False
        for ln in lines:
            if not hit_06 and "Qwen3-0.6B" in ln and "Cold-Unique" in ln:
                new_ln, cnt = _re.subn(r"1\.\d{3}×", "1.999×", ln, count=1)
                assert cnt == 1, f"Expected 3-decimal vLLM ratio in 0.6B Cold-Unique row: {ln}"
                tampered_06_lines.append(new_ln)
                hit_06 = True
            else:
                tampered_06_lines.append(ln)
        assert hit_06
        (td_p / "docs/reproduction_report.md").write_text("".join(tampered_06_lines), encoding="utf-8")
        ok3, errs3 = verify_docs(sc, docs_root=td_p)
        assert not ok3 and any("0.6B Cold vs vLLM" in e and "Speedup ratio mismatch" in e for e in errs3), (
            f"Negative control 3 failed to catch tampered 0.6B ratio: ok={ok3}, errs={errs3}"
        )
        (td_p / "docs/reproduction_report.md").write_text(orig_report, encoding="utf-8")

        # Negative Control 4 (FV-Round 4): Inject forbidden stale claim into docs/timelyrt_k500sm_paper.md
        (td_p / "docs/timelyrt_k500sm_paper.md").write_text(
            orig_paper + "\nStale regression test: 1,384 GB/s.\n", encoding="utf-8"
        )
        ok4, errs4 = verify_docs(sc, docs_root=td_p)
        assert not ok4 and any("[docs/timelyrt_k500sm_paper.md]" in e and "forbidden stale claim" in e for e in errs4), (
            f"Negative control 4 failed to catch stale claim in paper.md: ok={ok4}, errs={errs4}"
        )
        (td_p / "docs/timelyrt_k500sm_paper.md").write_text(orig_paper, encoding="utf-8")

        # Negative Control 5 (FV-Round 4): Inject non-existent backtick path into docs/experiment_log.md
        (td_p / "docs/experiment_log.md").write_text(
            orig_log + "\nBroken path test: `src/timelyrt/does_not_exist_fv4.py`.\n", encoding="utf-8"
        )
        ok5, errs5 = verify_docs(sc, docs_root=td_p)
        assert not ok5 and any("[docs/experiment_log.md]" in e and "non-existent file path" in e for e in errs5), (
            f"Negative control 5 failed to catch dead path in experiment_log.md: ok={ok5}, errs={errs5}"
        )

        # Negative Control 6 (FV-Round 12): Inject non-existent `scripts/` backtick path into docs/experiment_log.md
        (td_p / "docs/experiment_log.md").write_text(
            orig_log + "\nBroken scripts path test: `scripts/nonexistent_fv12.py`.\n", encoding="utf-8"
        )
        ok6, errs6 = verify_docs(sc, docs_root=td_p)
        assert not ok6 and any(
            "[docs/experiment_log.md]" in e and "scripts/nonexistent_fv12.py" in e for e in errs6
        ), f"Negative control 6 failed to catch dead scripts/ path: ok={ok6}, errs={errs6}"
        (td_p / "docs/experiment_log.md").write_text(orig_log, encoding="utf-8")

        # Negative Control 7 (FV-Round 13): Inject non-existent path into docs/architecture.md
        (td_p / "docs/architecture.md").write_text(
            orig_arch + "\nBroken arch path test: `src/timelyrt/does_not_exist_fv13.py`.\n", encoding="utf-8"
        )
        ok7, errs7 = verify_docs(sc, docs_root=td_p)
        assert not ok7 and any(
            "[docs/architecture.md]" in e and "src/timelyrt/does_not_exist_fv13.py" in e for e in errs7
        ), f"Negative control 7 failed to catch dead path in architecture.md: ok={ok7}, errs={errs7}"
        (td_p / "docs/architecture.md").write_text(orig_arch, encoding="utf-8")

        # Negative Control 8 (FV-Round 13): Verify path existence checks `docs_root` (not hardcoded `ROOT`)!
        (td_p / "scripts").unlink()
        ok8, errs8 = verify_docs(sc, docs_root=td_p)
        assert not ok8 and any("non-existent file path" in e and "scripts/" in e for e in errs8), (
            f"Negative control 8 failed: verify_docs leaked ROOT instead of checking docs_root! ok={ok8}, errs={errs8}"
        )
