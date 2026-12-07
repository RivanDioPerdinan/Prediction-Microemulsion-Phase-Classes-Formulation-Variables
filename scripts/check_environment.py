"""Fail early with actionable setup information; only uses the standard library."""
from __future__ import annotations

import importlib.metadata
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    errors = []
    if sys.version_info[:2] != (3, 12):
        errors.append(f"Python 3.12 is required for the pinned manuscript environment; current: {sys.version.split()[0]}")
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = "not installed"
        if actual != expected:
            errors.append(f"{name}: expected {expected}; found {actual}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print("Install Python 3.12, then run run.bat (Windows) or ./run.sh (Linux/macOS).", file=sys.stderr)
        return 1
    print(f"Pinned manuscript environment verified: Python {sys.version.split()[0]}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
