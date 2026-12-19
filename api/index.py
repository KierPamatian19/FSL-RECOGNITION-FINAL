from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
FSL_DIR = ROOT / "FSL_Recognition"
if str(FSL_DIR) not in sys.path:
    sys.path.insert(0, str(FSL_DIR))

from web_app import app  # noqa: E402,F401
