"""Check that your Python environment is ready for the FSL project.

Run from the project root:
    python -m src.check_environment

It prints the Python version, which libraries are installed (and their
versions), whether Tkinter is available, which MediaPipe API your installed
version provides, and whether the project folders exist.
"""

import importlib
import sys
from typing import List, Tuple

from src import config

# (import name, pip name) for every third-party library the project needs.
REQUIRED_PACKAGES: List[Tuple[str, str]] = [
    ("cv2", "opencv-python"),
    ("mediapipe", "mediapipe"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("sklearn", "scikit-learn"),
    ("joblib", "joblib"),
    ("matplotlib", "matplotlib"),
    ("PIL", "pillow"),
]


def check_python_version() -> bool:
    version = sys.version_info
    text = f"{version.major}.{version.minor}.{version.micro}"
    if version < (3, 9):
        print(f"[FAIL] Python {text} is too old. Use Python 3.10 - 3.12.")
        return False
    if version >= (3, 13):
        print(f"[WARN] Python {text}: MediaPipe may not provide wheels for this "
              "version yet. If installation fails, use Python 3.10 - 3.12.")
    else:
        print(f"[ OK ] Python {text}")
    return True


def check_packages() -> bool:
    all_ok = True
    for import_name, pip_name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "unknown version")
            print(f"[ OK ] {pip_name:<14} {version}")
        except ImportError:
            print(f"[FAIL] {pip_name:<14} not installed  ->  pip install {pip_name}")
            all_ok = False
    return all_ok


def check_tkinter() -> bool:
    try:
        import tkinter
        print(f"[ OK ] tkinter        {tkinter.TkVersion}")
        return True
    except ImportError:
        print("[FAIL] tkinter is missing. On Ubuntu/Debian: sudo apt install python3-tk")
        return False


def check_mediapipe_api() -> None:
    """Report which MediaPipe hand API is available (matters for Stage 3)."""
    try:
        import mediapipe as mp
    except ImportError:
        return  # already reported by check_packages
    has_legacy = hasattr(mp, "solutions")
    try:
        from mediapipe.tasks.python import vision
        has_tasks = hasattr(vision, "HandLandmarker")
    except ImportError:
        has_tasks = False
    print(f"[INFO] MediaPipe legacy 'solutions' API: {'yes' if has_legacy else 'no'}")
    print(f"[INFO] MediaPipe Tasks 'HandLandmarker' API: {'yes' if has_tasks else 'no'}")
    if not has_legacy and not has_tasks:
        print("[FAIL] No usable MediaPipe hand API found. Reinstall mediapipe.")


def check_project_folders() -> bool:
    all_ok = True
    required = [config.RAW_DIR, config.PROCESSED_DIR, config.MODELS_DIR]
    required += [config.RAW_DIR / name for name in config.CLASS_NAMES]
    for folder in required:
        relative = folder.relative_to(config.PROJECT_ROOT)
        if folder.is_dir():
            print(f"[ OK ] folder {relative}")
        else:
            print(f"[FAIL] folder {relative} is missing")
            all_ok = False
    return all_ok


def main() -> int:
    print(f"Project root: {config.PROJECT_ROOT}\n")
    results = [
        check_python_version(),
        check_packages(),
        check_tkinter(),
        check_project_folders(),
    ]
    check_mediapipe_api()
    print()
    if all(results):
        print("Environment looks good.")
        return 0
    print("Some checks failed. Fix the [FAIL] lines above, then run this again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
