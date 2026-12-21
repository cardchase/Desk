"""
test_healing_execution.py
"""
import sys
import os

try:
    import playwright
    print("Playwright is installed.")
except ImportError as e:
    print("Playwright NOT installed:", e)

try:
    import polars
    print("Polars is installed.")
except ImportError as e:
    print("Polars NOT installed:", e)
