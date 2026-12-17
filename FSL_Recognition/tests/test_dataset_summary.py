"""Run from the project root:  python -m tests.test_dataset_summary"""
from tests.helpers import VIDEO, MISSING_VIDEO  # noqa: F401
import pathlib, tempfile, sys, numpy as np
import src.dataset_summary as ds
from src import config
from src.collect_data import CollectionSession
from src.feature_extraction import extract_full_features, _make_test_hand

def vec(seed): return extract_full_features([_make_test_hand("Right", seed=seed)])
fails = []
def check(n, c):
    print(f"[{'PASS' if c else 'FAIL'}] {n}")
    if not c: fails.append(n)

with tempfile.TemporaryDirectory() as d:
    raw = pathlib.Path(d); classes = ["salamat", "kumusta"]
    def record(pid, cls_idx, takes, n=4, seed0=0):
        s = CollectionSession(pid, "S1", classes, raw)
        s.set_class(cls_idx)
        for t in range(takes):
            s.begin_take()
            for i in range(n): s.add_sample(vec(seed0 + t * 10 + i + 1))
            s.end_take()
    record("P01", 0, 3); record("P01", 1, 2); record("P02", 0, 1, n=6)
    table, problems = ds.load_raw_dataset(raw, classes)
    summary = ds.summarize(table, classes)
    print(summary.to_string(index=False))
    check("clean data: no problems", problems == [])
    check("samples per class: salamat 18, kumusta 8", summary.set_index("class")["samples"].to_dict() == {"salamat": 18, "kumusta": 8})
    check("takes per class: salamat 4, kumusta 2", summary.set_index("class")["takes"].to_dict() == {"salamat": 4, "kumusta": 2})
    check("participants per class: salamat 2, kumusta 1", summary.set_index("class")["participants"].to_dict() == {"salamat": 2, "kumusta": 1})
    check("unbalanced warning (18 vs 8 > 2x)", any("Unbalanced" in w for w in ds.make_warnings(table, summary)))

    # --- damage the data in several ways ---
    (raw/"kumusta"/"P09_X.csv").write_text("a,b\n1,2\n")                                   # wrong columns
    (raw/"kumusta"/"P08_X.csv").write_text("")                                             # empty
    src = (raw/"salamat"/"P01_S1.csv").read_text().splitlines()
    (raw/"kumusta"/"P07_X.csv").write_text("\n".join([src[0]] + src[1:3]) + "\n")          # class_name says salamat, in kumusta folder
    bad = src[:]; cells = bad[2].split(","); cells[10] = "abc"; bad[2] = ",".join(cells)    # non-numeric value
    cells = bad[3].split(","); cells[11] = "inf"; bad[3] = ",".join(cells)                    # infinity
    cells = bad[4].split(","); cells[6] = "0"; cells[7] = "0"; bad[4] = ",".join(cells)           # both hand flags 0 = no hand
    (raw/"salamat"/"P06_S1.csv").write_text("\n".join(bad) + "\n")
    (raw/"stray").mkdir(); (raw/"stray"/"x.csv").write_text("x\n")                         # folder not in CLASS_NAMES
    table, problems = ds.load_raw_dataset(raw, classes)
    for p in problems: print("   problem:", p)
    check("wrong-columns file skipped + reported", any("P09_X.csv" in p and "columns" in p for p in problems))
    check("empty file skipped + reported", any("P08_X.csv" in p for p in problems))
    check("class_name/folder mismatch caught", any("P07_X.csv" in p and "salamat" in p for p in problems))
    check("3 invalid rows removed (text, infinity, no hand)", any("P06_S1.csv" in p and "3 invalid" in p for p in problems))
    check("unknown folder reported", any("stray" in p for p in problems))
    check("valid rows of the damaged file are kept (salamat: 18 clean + 9 left of 12)", (table["class_name"] == "salamat").sum() == 27)
    check("no NaN/inf reach the loaded table", np.isfinite(table[ds.FEATURE_COLUMNS].to_numpy(dtype=float)).all())
    # one participant only -> warning
    t1, _ = ds.load_raw_dataset(raw, classes); t1 = t1[t1.participant_id == "P01"]
    check("single participant warning", any("Only 1 participant" in w for w in ds.make_warnings(t1, ds.summarize(t1, classes))))
print("\nALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
