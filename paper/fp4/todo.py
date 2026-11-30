"""List the placeholder macros in missing-macros.tex and whether numbers.tex now defines them.

Usage: python3 todo.py   (or `make todo`). Exit code 1 while any placeholder is still undefined.
"""
import re
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
placeholders = re.findall(r"\\providecommand\{\\(\w+)\}", (here / "missing-macros.tex").read_text())
generated = set(re.findall(r"\\newcommand\{\\(\w+)\}", (here / "numbers.tex").read_text()))
missing = [m for m in placeholders if m not in generated]
for m in placeholders:
    print(("generated " if m in generated else "MISSING   ") + m)
print(f"{len(missing)} of {len(placeholders)} placeholders still missing from numbers.tex")
sys.exit(1 if missing else 0)
