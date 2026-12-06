"""Check that every decimal number in README.md appears in a generated results file.

Usage: python scripts/check_readme_numbers.py
Exits 1 and lists any README number not found in results/*.md or results/*.csv.
Integers (counts such as 400 questions) are not checked here.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUM = re.compile(r"(?<![\w.])[+-]?\d+\.\d+(?![\w.])")


def main() -> int:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # Ignore code blocks and version strings such as 3.12 or 2.5.1.
    readme = re.sub(r"```.*?```", "", readme, flags=re.S)
    readme = re.sub(r"`[^`]*`", "", readme)
    generated = "\n".join(
        p.read_text(encoding="utf-8")
        for pattern in ("*.md", "*.csv")
        for p in sorted((ROOT / "results").glob(pattern))
    )
    found = set(NUM.findall(generated)) | {n.lstrip("+-") for n in NUM.findall(generated)}
    missing = sorted({n for n in NUM.findall(readme) if n.lstrip("+-") not in found})
    if missing:
        print("README numbers not found in results/:", ", ".join(missing))
        return 1
    print(f"all {len(set(NUM.findall(readme)))} README decimals found in results/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
