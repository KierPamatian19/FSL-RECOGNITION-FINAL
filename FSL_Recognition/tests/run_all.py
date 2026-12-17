"""Run every test script and print a short summary.

    python -m tests.run_all            # summary only
    python -m tests.run_all -v         # also show every check
    python -m tests.run_all --static   # also run the static checker on all modules

Each script runs in its own process, because the tests replace settings (and, for the GUI test,
the tkinter module) to stay away from your real data. Your dataset/ and models/ are never touched.
"""
import argparse, re, subprocess, sys, time
from pathlib import Path

SCRIPTS = ["test_camera_hand_features", "test_collect", "test_dataset_summary", "test_preprocess_train",
           "test_evaluate", "test_predict_main", "test_dataset_card", "test_ui_logic", "test_ui_app"]
MODULES = ["src.config", "src.camera", "src.hand_detection", "src.feature_extraction", "src.collect_data",
           "src.dataset_summary", "src.dataset_card", "src.preprocess", "src.train", "src.evaluate", "src.predict",
           "src.main", "ui.logic", "ui.app"]


def run(args_list, root):
    start = time.time()
    done = subprocess.run([sys.executable] + args_list, cwd=root, capture_output=True, text=True)
    return done, time.time() - start


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--static", action="store_true"); args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    failed = []
    for name in SCRIPTS:
        done, seconds = run(["-m", f"tests.{name}"], root)
        text = done.stdout + done.stderr
        passed, bad = len(re.findall(r"^\[PASS\]", text, re.M)), re.findall(r"^\[FAIL\] (.*)$", text, re.M)
        ok = done.returncode == 0 and not bad
        print(f"{'OK  ' if ok else 'FAIL'} {name:<30} {passed:>3} checks passed  ({seconds:.1f}s)")
        if args.verbose: print("\n".join("     " + l for l in text.splitlines() if l.startswith(("[", "---"))))
        if not ok:
            failed.append(name)
            print("     failed checks:", bad or "(the script crashed)")
            if not bad: print("\n".join("     " + l for l in text.strip().splitlines()[-12:]))
    if args.static:
        done, _ = run(["-m", "tests.static_check"] + MODULES, root); text = (done.stdout + done.stderr).strip()
        print("\nStatic check (undefined names, never-assigned self attributes, unused imports):")
        print("\n".join("     " + l for l in text.splitlines()))
    print("\n" + ("ALL TEST SCRIPTS PASSED" if not failed else f"FAILED: {', '.join(failed)}"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
