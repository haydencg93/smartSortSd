from pathlib import Path
import sys

ML_ROOT = Path(__file__).resolve().parents[1]
for path in (ML_ROOT, ML_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
