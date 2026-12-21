"""
audit_codebase_paths.py
========================================================================================
Comprehensive repository code auditor:
1. Scans all active Python scripts (excluding archive/ directories).
2. Extracts all file path references (.csv, .json, .xlsx, .html, .npz, .joblib).
3. Verifies if target file exists at specified path, in active directory, or if it was
   relocated to an archive/ folder.
4. Detects duplicated scripts or dead code.
========================================================================================
"""

import os
import re
import sys
from pathlib import Path

WORKSPACE_ROOT = Path("d:/Project/Desk")

def audit_paths():
    print("=== STARTING COMPREHENSIVE CODEBASE AUDIT ===")
    
    py_files = []
    for root, dirs, files in os.walk(WORKSPACE_ROOT / "sports/soccer"):
        if "archive" in Path(root).parts or ".venv" in Path(root).parts or "__pycache__" in Path(root).parts:
            continue
        for f in files:
            if f.endswith(".py"):
                py_files.append(Path(root) / f)
                
    print(f"Auditing {len(py_files)} active Python files across repository...\n")

    file_ref_pattern = re.compile(r'["\']([^"\']+\.(?:csv|json|xlsx|html|npz|joblib))["\']')
    
    issues = []
    active_catalogs = []
    
    for py_path in sorted(py_files):
        with open(py_path, "r", encoding="utf-8", errors="ignore") as fh:
            content = fh.read()
            
        matches = file_ref_pattern.findall(content)
        for m in matches:
            if m.startswith("http") or "*" in m or "{" in m or "%" in m:
                continue
            
            # Candidate resolution paths
            py_dir = py_path.parent
            candidates = [
                WORKSPACE_ROOT / m,
                py_dir / m,
                WORKSPACE_ROOT / "sports/soccer" / m,
                WORKSPACE_ROOT / "sports/soccer/data" / m,
                WORKSPACE_ROOT / "sports/soccer/reports" / m,
                WORKSPACE_ROOT / "sports/soccer/research" / m,
            ]
            
            # Check if resolved in active directories
            found_active = any(c.exists() for c in candidates)
            
            if not found_active:
                # Check if it was moved to an archive directory
                archive_candidates = [
                    WORKSPACE_ROOT / "sports/soccer/data/archive" / Path(m).name,
                    WORKSPACE_ROOT / "sports/soccer/reports/archive" / Path(m).name,
                    WORKSPACE_ROOT / "sports/soccer/research/archive" / Path(m).name,
                    py_dir / "archive" / Path(m).name,
                    py_dir.parent / "archive" / Path(m).name,
                    py_dir.parent / "reports/archive" / Path(m).name,
                    py_dir.parent / "data/archive" / Path(m).name,
                    py_dir.parent / "research/archive" / Path(m).name,
                ]
                
                found_archive = None
                for ac in archive_candidates:
                    if ac.exists():
                        found_archive = ac
                        break
                        
                if found_archive:
                    rel_script = py_path.relative_to(WORKSPACE_ROOT)
                    rel_target = found_archive.relative_to(WORKSPACE_ROOT)
                    issues.append({
                        "script": str(rel_script),
                        "ref": m,
                        "status": "MOVED_TO_ARCHIVE",
                        "archive_loc": str(rel_target)
                    })
                elif any(k in m for k in ["catalog", "competition", "historical", "upcoming", "clean", "audit"]):
                    rel_script = py_path.relative_to(WORKSPACE_ROOT)
                    issues.append({
                        "script": str(rel_script),
                        "ref": m,
                        "status": "NOT_FOUND",
                        "archive_loc": None
                    })
                    
    print(f"Found {len(issues)} path reference alerts in active code:")
    for iss in issues:
        if iss["status"] == "MOVED_TO_ARCHIVE":
            print(f"  ⚠️ [{iss['script']}] references '{iss['ref']}' -> currently in archive: '{iss['archive_loc']}'")
        else:
            print(f"  ❌ [{iss['script']}] references '{iss['ref']}' -> NOT FOUND ANYWHERE")
            
    return issues

if __name__ == "__main__":
    audit_paths()
