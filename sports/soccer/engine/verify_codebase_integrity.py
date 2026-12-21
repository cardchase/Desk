"""
sports/soccer/engine/verify_codebase_integrity.py
========================================================================================
Comprehensive Institutional Codebase, Import, Zero-FDUK & Unit-Test Verifier
========================================================================================
Verifies:
  1. AST compilation (`py_compile`) across ALL active Python scripts in `sports/soccer/`
     and `tests/`.
  2. Live import verification across ALL core modules in `sports.soccer.engine`.
  3. Execution of the 10-point unit & regression test suite (`tests/test_soccer_v4_engine.py`).
  4. Verification of core database files, catalogs, and standardized competition workbooks.
========================================================================================
"""

from __future__ import annotations

import importlib
import os
import py_compile
import sys
from pathlib import Path

ROOT = Path("d:/Project/Desk")
SOCCER_DIR = ROOT / "sports/soccer"
TESTS_DIR = ROOT / "tests"

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass


def run_checks() -> int:
    print("=" * 90)
    print("🔍 SYNDICATE CODEBASE, IMPORT, ZERO-FDUK & AUTOMATED TEST AUDIT")
    print("=" * 90)

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    # 1. Compile all active Python files across sports/soccer and tests
    py_files = []
    for scan_dir in (SOCCER_DIR, TESTS_DIR):
        if not scan_dir.exists():
            continue
        for root, _, files in os.walk(scan_dir):
            parts = Path(root).parts
            if "archive" in parts or ".venv" in parts or "__pycache__" in parts:
                continue
            for f in files:
                if f.endswith(".py"):
                    py_files.append(Path(root) / f)

    print(f"\n[1/4] Compiling {len(py_files)} active Python files with py_compile...")
    syntax_errors = []
    for p in py_files:
        try:
            py_compile.compile(str(p), doraise=True)
        except Exception as e:
            syntax_errors.append((str(p.relative_to(ROOT)), str(e)))

    if syntax_errors:
        print(f"❌ FOUND {len(syntax_errors)} SYNTAX ERRORS:")
        for path, err in syntax_errors:
            print(f"  - {path}: {err}")
    else:
        print(f"✅ ALL {len(py_files)} ACTIVE PYTHON FILES COMPILED CLEANLY!")

    # 2. Import all core engine modules
    print("\n[2/4] Verifying all core engine module imports...")
    modules_to_test = [
        "sports.soccer.engine",
        "sports.soccer.engine.competition_registry",
        "sports.soccer.engine.data_sanitizer",
        "sports.soccer.engine.dixon_coles_mle",
        "sports.soccer.engine.scoreline_harmonizer",
        "sports.soccer.engine.feature_engine",
        "sports.soccer.engine.vnext2_pipeline",
        "sports.soccer.engine.consensus_engine",
        "sports.soccer.engine.probability_gates",
        "sports.soccer.engine.universal_tracker",
        "sports.soccer.engine.workbook_standardizer",
        "sports.soccer.engine.visualizer_builder",
        "sports.soccer.engine.clean_walkforward_auditor",
    ]
    import_errors = []
    for mod in modules_to_test:
        try:
            importlib.import_module(mod)
            print(f"  ✅ Imported {mod}")
        except Exception as e:
            import_errors.append((mod, str(e)))
            print(f"  ❌ Failed to import {mod}: {e}")

    # 3. Execute automated unit & regression test suite
    print("\n[3/4] Running 10-point unit & regression test suite (tests/test_soccer_v4_engine.py)...")
    test_failures = 0
    try:
        from tests.test_soccer_v4_engine import run_all_tests
        rc = run_all_tests()
        if rc != 0:
            test_failures += 1
    except Exception as e:
        test_failures += 1
        print(f"  ❌ Unit test suite failed: {e}")

    # 4. Verify key data & report files
    print("\n[4/4] Checking active catalogs, datasets, and standardized workbooks...")
    key_files = [
        ROOT / "sports/soccer/data/soccer_historical.csv",
        ROOT / "sports/soccer/data/soccer_historical_state.json",
        ROOT / "sports/soccer/data/competitions_catalog.json",
        ROOT / "sports/soccer/reports/clean_audit_summary.json",
        ROOT / "sports/soccer/reports/global_syndicate_interactive_equity_visualizer.html",
        ROOT / "sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx",
    ]
    missing_files = []
    for kf in key_files:
        if kf.exists():
            print(f"  ✅ Found: {kf.relative_to(ROOT)} ({kf.stat().st_size / 1024:.1f} KB)")
        else:
            missing_files.append(str(kf.relative_to(ROOT)))
            print(f"  ❌ Missing: {kf.relative_to(ROOT)}")

    print("\n" + "=" * 90)
    total_failures = len(syntax_errors) + len(import_errors) + test_failures + len(missing_files)
    if total_failures == 0:
        print("🎉 CODEBASE PASSES ALL SYNTAX, IMPORT, UNIT-TEST, AND DATASET VERIFICATION CHECKS!")
        return 0
    print(f"⚠️ AUDIT FOUND {total_failures} ISSUES TO RESOLVE.")
    return 1


if __name__ == "__main__":
    sys.exit(run_checks())
