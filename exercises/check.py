"""Check your exercise answers against the tested FinIntel implementations.

Usage: python exercises/check.py 01        (runs exercises/checks/check_01.py against exercises/ex01_*.py)
Each checker exposes check() -> bool and compares your functions with FinIntel's tested code on many random cases.
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    num = sys.argv[1].zfill(2)
    ok = importlib.import_module(f"checks.check_{num}").check()
    print("ALL CHECKS PASSED" if ok else "Some checks failed - read the module section 8 (debugging) and try again.")
    sys.exit(0 if ok else 1)
