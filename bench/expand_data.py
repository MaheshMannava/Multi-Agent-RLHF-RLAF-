"""Create independent development inputs. This module never loads the test split."""
from pathlib import Path

from bench import fresh

ROOT = Path("runs/expand03")
POOL = tuple(f"{prefix}-{i}" for prefix, ids in [
    ("marshmallow-code__marshmallow", (1164, 1229, 1252, 1524, 1702, 1810, 2123)),
    ("pydicom__pydicom", (800, 944, 1048, 1069, 1365, 1375, 1458, 1608)),
    ("pvlib__pvlib-python", (1213, 1216, 1224, 1239)),
] for i in ids)


if __name__ == "__main__":
    fresh.export(ROOT, POOL)
