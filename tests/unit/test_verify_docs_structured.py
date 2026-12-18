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
        shutil.copy2(ROOT / "README.md", td_p / "README.md")
        shutil.copy2(ROOT / "docs/reproduction_report.md", td_p / "docs/reproduction_report.md")
        shutil.copy2(ROOT / "docs/paper_audit.md", td_p / "docs/paper_audit.md")

        orig_report = (td_p / "docs/reproduction_report.md").read_text(encoding="utf-8")

        # Negative Control 1: Tamper with one SGLang 8B cell number (401.4 -> 412.6)
        tampered_num = orig_report.replace("401.4", "412.6", 1)
        assert tampered_num != orig_report
        (td_p / "docs/reproduction_report.md").write_text(tampered_num, encoding="utf-8")
        ok1, errs1 = verify_docs(sc, docs_root=td_p)
        assert not ok1 and any("numeric mismatch" in e for e in errs1), (
            f"Negative control 1 failed to catch tampered cell number: ok={ok1}, errs={errs1}"
        )

        # Negative Control 2: Tamper with the first stated 3-decimal speedup ratio in Cold/Warm table
        import re as _re
        tampered_ratio, n_sub = _re.subn(r"1\.\d{3}×", "1.500×", orig_report, count=1)
        assert n_sub == 1 and tampered_ratio != orig_report
        (td_p / "docs/reproduction_report.md").write_text(tampered_ratio, encoding="utf-8")
        ok2, errs2 = verify_docs(sc, docs_root=td_p)
        assert not ok2 and any("Speedup ratio mismatch" in e for e in errs2), (
            f"Negative control 2 failed to catch tampered speedup ratio: ok={ok2}, errs={errs2}"
        )
