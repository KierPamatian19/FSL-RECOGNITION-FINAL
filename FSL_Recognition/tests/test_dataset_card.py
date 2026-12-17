"""Run from the project root:  python -m tests.test_dataset_card"""
import pathlib, sys, tempfile
import numpy as np
import pandas as pd
import src.dataset_card as dc, src.dataset_summary as ds, src.preprocess as pre
from src import config
from src.collect_data import CollectionSession
from src.feature_extraction import extract_full_features
from src.hand_detection import DetectedHand

fails = []
def check(name, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond: fails.append(name)
def proto(ci):
    g = np.random.default_rng(1000 + ci); w = g.normal(0, .05, (21, 3)).astype(np.float32); w[9] = w[0] + np.array([0, -.09, 0], np.float32); return w
cnt = [0]
def hand(ci, label="Right"):
    cnt[0] += 1; g = np.random.default_rng(cnt[0])
    return DetectedHand(label, .9, np.zeros((21, 3), np.float32), proto(ci) + g.normal(0, .004, (21, 3)).astype(np.float32))
classes = ["salamat", "kumusta", "oo"]
def record(raw, pid, takes, n, hands=None):
    s = CollectionSession(pid, "S1", classes, raw)
    for ci, cn in enumerate(classes):
        s.set_class(ci)
        for t in range(takes):
            s.begin_take()
            for _ in range(n): s.add_sample(extract_full_features([hand(ci, (hands or {}).get((cn, t), "Right"))]))
            s.end_take()

with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); raw = d / "raw"
    record(raw, "TEST01", 2, 10, hands={("kumusta", 0): "Left"})
    table, problems = ds.load_raw_dataset(raw, classes); summary = ds.summarize(table, classes)

    print("--- card built from real (synthetic) files, split not built yet ---")
    card = dc.build_dataset_card(table, summary, problems, None, classes)
    check("counts in the card match the files (60 samples, 6 takes, 1 participant)", "Total samples: 60; takes: 6; participants: 1 (TEST01)" in card)
    check("per-class table has the right numbers", "| salamat | 20 | 33.3% | 2 | 1 | 0 | 20 | 0 |" in card and "| kumusta | 20 | 33.3% | 2 | 1 | 10 | 10 | 0 |" in card)
    check("participant table", "| TEST01 | 20 | 20 | 20 | 60 |" in card)
    check("missing split is explained", "has not been built yet" in card)
    check("limitation: only 1 participant", "Only 1 participant(s)" in card)
    check("limitation: a class recorded with both hands is flagged (kumusta 50% / 50%)", "'kumusta' was recorded with both hands (50.0% left, 50.0% right)" in card and "'salamat' was recorded with both" not in card)
    check("fixed design limitations always present", "ONE frame" in card and "discarded by the normalization" in card and f"MIRROR_PREVIEW` = {config.MIRROR_PREVIEW}" in card)
    check("team-only facts are left as TO COMPLETE, not invented", sum(1 for l in card.splitlines() if l.startswith("- ") and "**TO COMPLETE**" in l) == 5)

    print("--- with the processed dataset ---")
    t2, info = pre.build_processed_dataset(raw_dir=raw, class_names=classes); proc = d / "proc"; pre.write_processed_dataset(t2, info, proc)
    _, info = pre.load_processed_dataset(proc)
    card = dc.build_dataset_card(table, summary, problems, info, classes)
    check("split section: mode, not participant-independent, seed", "Split mode: **take**" in card and "Participant-independent: **no**" in card and "random seed 42" in card)
    check("split table sums to the total", "| **total** | 30 | 0 | 30 | 60 |" in card)
    check("limitation: split not participant-independent", "not participant-independent: evaluation scores are optimistic" in card)
    check("up to date -> no stale warning", "Out of date" not in card)
    record(raw, "TEST02", 1, 5); table2, p2 = ds.load_raw_dataset(raw, classes)
    card = dc.build_dataset_card(table2, ds.summarize(table2, classes), p2, info, classes)
    check("new raw data after preprocessing -> 'Out of date' warning with both numbers", "Out of date" in card and "60 rows" in card and "75" in card)

    print("--- other situations ---")
    t3 = table[table.class_name != "oo"]; s3 = ds.summarize(t3, classes)
    card = dc.build_dataset_card(t3, s3, ["x.csv: bad"], None, classes)
    check("class without data and raw-file problems are reported", "no data for: oo" in card and "1 raw file problem(s)" in card)
    oo_first_take = table[(table.class_name == "oo") & (table.take_id == table[table.class_name == "oo"].take_id.min())].head(8)   # 8 samples, 1 take
    one = pd.concat([table[table.class_name == "salamat"], oo_first_take])
    card = dc.build_dataset_card(one, ds.summarize(one, classes), [], None, classes)
    check("single-take class and imbalance are reported", "Fewer than 2 takes for: oo" in card and "Unbalanced classes" in card)
    check("pipe-table has a header row and a separator row", "| Class | Samples | Share | Takes | Participants |" in card and "|---|---|" in card)

    print("--- command line (patched paths) ---")
    config.RAW_DIR, config.PROCESSED_DIR, config.RESULTS_DIR, config.CLASS_NAMES = raw, proc, d / "res", classes
    code = dc.main(); out = d / "res" / "dataset_card.md"
    check("main() writes results/dataset_card.md and exits 0", code == 0 and out.is_file() and "# Dataset card" in out.read_text(encoding="utf-8"))
    config.RAW_DIR = d / "empty"; check("no data -> exit 1 with a clear message", dc.main() == 1)
print(); print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)