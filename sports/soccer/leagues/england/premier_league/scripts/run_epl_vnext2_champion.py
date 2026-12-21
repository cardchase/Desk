"""
Canonical Zero-FDUK English Premier League Turnkey Runner.
Delegates 100% to the competition-agnostic institutional engine (`sports.soccer.engine.vnext2_pipeline`).
"""

from __future__ import annotations

import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[5]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from sports.soccer.engine.vnext2_pipeline import run_turnkey_league_pipeline


if __name__ == "__main__":
    run_turnkey_league_pipeline("premier_league", update_global_registry=True)
