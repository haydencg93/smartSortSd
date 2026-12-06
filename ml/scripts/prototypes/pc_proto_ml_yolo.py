"""Run firmware/desktop YOLO11n -> MobileNetV2 desktop prototype from ml/.

This does NOT overwrite your existing background-difference pc_proto_ml.py.
Usage from ml/: python pc_proto_ml_yolo.py --source 0
"""
from pathlib import Path
import runpy
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
ML_ROOT = REPO_ROOT / 'ml'
script = REPO_ROOT / 'firmware' / 'desktop' / 'yolo11n_pc_test.py'
if not script.is_file():
    raise SystemExit(f'Missing YOLO integration at {script}; extract the ZIP to the repo root.')
sys.path.insert(0, str(script.parent))
if not any(arg == '--model' or arg.startswith('--model=') for arg in sys.argv[1:]):
    sys.argv[1:1] = ['--model', str(ML_ROOT / 'artifacts' / 'models' / 'yolo' / 'yolo11n.pt')]
runpy.run_path(str(script), run_name='__main__')
