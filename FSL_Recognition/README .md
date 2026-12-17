# Computer-Vision-Based Filipino Sign Language (FSL) Gesture Recognition

> **Status:** all 10 development stages plus Stage 11 (facial-expression features) are implemented and
> covered by automated tests (`python -m tests.run_all`). **Stage 11 has not been tried on a real webcam
> by the developer yet**: the face model cannot be downloaded or run in the development sandbox, so check
> it yourself first with `python -m src.face_detection` (Section 20). Confirmed by hand on the developer's computer: webcam, hand
> detection, data collection, training, evaluation, real-time recognition, and opening the
> desktop app with the camera. The other GUI buttons (Settings, Record Data, Train, Evaluate,
> Export) are covered by tests that use a stand-in for Tkinter and should be tried by hand once.
>
> **Not done yet (this needs people, not code):** signs validated against an FSL source, and data
> from several participants. Until then, no accuracy figure from this project should be presented
> as a research result (see Sections 17 and 18).

## 1. Purpose

A college research project that recognizes a small, defined set of Filipino Sign
Language gestures in real time from a webcam and shows the predicted sign with a
confidence score in a desktop app.

The class labels in `src/config.py` (`salamat`, `kumusta`, `oo`, `hindi`) are
**placeholders**. They have not been validated against an official FSL
reference. Validate each gesture with a trusted FSL source before collecting
data (see Section 17).

## 2. Architecture

Pipeline:

```
Webcam -> OpenCV frame -> MediaPipe hand landmarks (21 per hand)
       -> feature extraction + normalization -> RandomForest classifier
       -> predicted sign + confidence -> Tkinter GUI
```

| Module | Responsibility | Status |
|---|---|---|
| `src/config.py` | Paths, class names, camera settings | done |
| `src/check_environment.py` | Verifies Python/libraries/folders | done |
| `src/camera.py` | Webcam capture | done (webcam-tested) |
| `src/hand_detection.py` | MediaPipe hand landmarks (Tasks API) | done (webcam-tested) |
| `src/face_detection.py` | MediaPipe face expression scores (24 numbers) | built; needs your webcam check |
| `src/feature_extraction.py` | Feature vector: hands 128 + face 25 = 153 numbers, feature views | done (hands part webcam-tested) |
| `src/compare_features.py` | Hands only vs hands + face on the same split, with an interval | built; tested on synthetic data |
| `src/collect_data.py` | Record labelled samples to CSV | done (webcam-tested) |
| `src/dataset_summary.py` | Check/summarize the raw dataset | done (run on real data) |
| `src/preprocess.py` | Processed dataset + leakage-aware split | done (run on real data) |
| `src/train.py` | RandomForest baseline, model bundle | done (run on real data) |
| `src/evaluate.py` | Metrics and plots | done (run on real data) |
| `src/predict.py` | Features -> label + confidence, threshold, smoothing | done (webcam-tested) |
| `src/main.py` | Real-time pipeline + OpenCV window | done (webcam-tested) |
| `src/dataset_card.py` | Writes the dataset description from the real files | done (tested) |
| `ui/logic.py` | GUI logic without Tkinter (session, history, background tasks) | done (tested headless) |
| `ui/app.py` | Tkinter application | done (window + camera confirmed by hand; rest tested with a Tkinter stand-in) |
| `tests/` | Automated tests (synthetic data only) | done (see Section 19) |

## 3. Prerequisites

- Python 3.10 - 3.12 recommended (MediaPipe wheels may not exist for newer versions).
- A working webcam.
- Tkinter (bundled with the python.org installers; on Ubuntu/Debian run `sudo apt install python3-tk`).

## 4. Installation

Run all commands from the `FSL_Recognition/` folder.

```bash
# 1. Create a virtual environment (Section 5)
# 2. Install dependencies (Section 6)
pip install -r requirements.txt

# 3. Verify the environment
python -m src.check_environment

# 4. Test the webcam
python -m src.camera
```

Webcam test options:

| Command | What it does |
|---|---|
| `python -m src.camera` | Live preview with FPS. Press `q` or `ESC` to quit. |
| `python -m src.camera --list` | Lists camera indexes that open successfully. |
| `python -m src.camera --index 1` | Uses the second camera. |
| `python -m src.camera --no-display --max-frames 60` | Reads 60 frames without a window. |
| `python -m src.camera --source some_video.mp4` | Tests with a video file instead of a webcam. |

### Quick start (after installation)

```bash
python -m src.check_environment
python -m src.hand_detection --download         # once: downloads the MediaPipe hand model
python -m src.collect_data --participant P01    # record each sign (several takes per sign)
python -m src.dataset_summary                   # check what you collected
python -m src.preprocess                        # processed dataset + train/val/test split
python -m src.train                             # train and save models/fsl_model.pkl
python -m src.evaluate                          # measure it on the held-out test data
python -m ui.app                                # the desktop app (or: python -m src.main)
python -m src.dataset_card                      # document the dataset (results/dataset_card.md)
python -m tests.run_all                         # automated tests
```

## 5. Virtual environment

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

You should see `(.venv)` at the start of your prompt. Run `deactivate` to leave it.

## 6. Requirements

See `requirements.txt`. Core libraries: OpenCV, MediaPipe, NumPy, Pandas,
scikit-learn, joblib, Matplotlib, Pillow (for showing frames in Tkinter).
No deep-learning frameworks are used.

> **MediaPipe note:** recent MediaPipe versions removed the old `mp.solutions`
> API (confirmed on MediaPipe 1.2.3). This project uses the newer MediaPipe
> *Tasks* API, which needs a separate model file:
>
> ```bash
> python -m src.hand_detection --download      # saves models/hand_landmarker.task
> ```
>
> If the download fails, save the file manually from
> `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`
> into the `models/` folder as `hand_landmarker.task`.

### Testing hand detection (Stage 3)

```bash
python -m src.hand_detection
```

Shows the live camera with the hand skeleton, the Left/Right label and a status
line. Press `q` or `ESC` to quit. Raise your **right** hand and confirm the
label says "Right". Options: `--max-hands 1`, `--index 1`, `--source video.mp4`,
`--no-display --max-frames 100`.

## 7. Data collection

Before recording: get each participant's **consent** (it must mention the facial-expression numbers), give them an **anonymous
code** (P01, P02, ...; never a real name), and confirm each sign with a validated
FSL source. Only numbers are saved (hand landmarks and 24 facial-expression scores): no images, no video, no face pictures.

```bash
python -m src.collect_data --participant P01
```

Optional: `--session MORNING1`, `--countdown 3`, `--every-n 3`, `--max-take 30`.

**Face numbers:** the face model is needed (`python -m src.face_detection --download`, once). Every sample then
includes the expression numbers; the window shows `Face: detected / NOT detected`. A sample with a hand but no
visible face is still saved (face numbers 0, `face_present` 0). `--no-face` records hands only (a hands+face
model cannot then be trained). Keep your face toward the camera and well lit.

| Key | Action |
|---|---|
| SPACE | start a take (after a countdown) / stop and save it |
| `n` / `p` | next / previous class |
| `1`-`9` | jump to a class |
| `u` | undo the last take of this session |
| `q` / ESC | quit (a take in progress is saved first) |

The window shows the current sign, participant, session, the take progress, a
warning when no hand is visible, and the sample counters.

**What is a take?** One press of SPACE records a short series of samples in time
order (every Nth camera frame, `--every-n`). Frames with no hand are never saved.
A take stops by itself after `--max-take` samples. Keep each take to ONE sign,
and vary the hand position, angle and lighting between takes.

**Output:** `dataset/raw/<class>/<participant>_<session>.csv`, one row per sample:

| Columns | Meaning |
|---|---|
| `participant_id`, `session_id`, `class_name` | where the row came from and its label |
| `take_id`, `frame_index` | which take, and the order inside it |
| `feature_set_version` | feature layout used (`hands_face_v1`) |
| 153 feature columns | 128 hand numbers + 25 face numbers, see Section 8 |

Why this matters: neighbouring samples of one take look almost the same. Training
and testing must never share a take (ideally never share a participant), or the
accuracy will look better than it really is. The IDs make a correct split possible.

**Check what you collected** (read-only, changes nothing):

```bash
python -m src.dataset_summary            # per-class samples, takes, participants + problems/warnings
python -m src.dataset_summary --save     # also writes results/dataset_summary.csv
```

It reports invalid files (wrong columns, label not matching the folder, unreadable
numbers, rows with no hand) and warns when the data cannot support a fair test
(for example only one participant).

Safety checks: IDs are validated, the CSV header is verified before appending
(files from another feature version are refused), and a take is written to disk
only when it ends.


## 8. Preprocessing

`python -m src.preprocess` loads the raw CSVs (with the same checks as
`dataset_summary.py`), assigns every row to `train`, `val` or `test`, and writes
`dataset/processed/dataset.csv` plus `split_info.json` (how the split was made).
`train.py` and `evaluate.py` both read these files, so they always agree on which
rows are test data.

**The split never cuts through a group**, because neighbouring samples of one take
are almost identical and a random split would inflate the score:

| `--split-mode` | What is kept together | When | Meaning of the score |
|---|---|---|---|
| `participant` | whole participants | `auto` uses it with >= 3 participants | participant-independent (the honest test) |
| `take` | whole takes | `auto` uses it with < 3 participants | OPTIMISTIC: same person in train and test |
| `random` | nothing | only if you ask for it | LEAKY: for debugging; never report it |

- The test part always gets at least 1 group; a validation part is used only
  with >= 5 groups. Fractions: `--test-fraction 0.2`, `--val-fraction 0.2`.
- `--seed` (default 42) makes the split reproducible.
- Classes with no data are left out (with a warning); at least 2 classes are needed.
- Always state the split mode when you quote a result.

### Feature vector (feature set `hands_face_v1`, 153 numbers)

| Index | Content |
|---|---|
| 0 | `left_present` (1.0 or 0.0) |
| 1 | `right_present` (1.0 or 0.0) |
| 2-64 | LEFT hand: 21 landmarks x (x, y, z) |
| 65-127 | RIGHT hand: 21 landmarks x (x, y, z) |
| 128 | `face_present` (1.0 or 0.0) |
| 129-152 | 24 facial-expression scores (0-1): eyebrows (5), eyes (6), jaw and mouth (13) |

- Every recording stores all 153 numbers. A model is trained on a **view** of them: `hands` (the first 128
  numbers, the baseline) or `hands_face` (all 153). The hand numbers are identical in both views, so one set of
  recordings trains both models and the comparison is fair.
- The Left slot always comes first. A missing hand or face is zero-filled and its `present` flag is 0, so the
  size never changes.
- Each hand is normalized: MediaPipe *world* landmarks, wrist moved to the
  origin, divided by the wrist-to-middle-finger-base distance. Moving the hand
  around the frame or bringing it closer/farther does not change the numbers.
- The face numbers are MediaPipe "blendshapes" (how raised the eyebrows are, how open the jaw is, ...). No face
  image or face outline is stored. Eye gaze and head pose are not used.
- The same functions are used for data collection, training and live
  prediction (never re-implement them elsewhere).
- Left/Right: MediaPipe labels hands (and the Left/Right blendshapes) by how they look in the image. Our preview
  is mirrored, so the labels are swapped to match the signer's real left and right.
  **Data collected with a mirrored camera must be used with a mirrored camera**
  (`MIRROR_PREVIEW` in `src/config.py`); the setting is saved in the model metadata.
- Files recorded before Stage 11 (128 numbers, `hands_v1`) cannot be used with this layout:
  `dataset_summary` skips them and says so. Record again.

Checks:

```bash
python -m src.feature_extraction --selftest   # checks the hand and face feature code, no camera needed
python -m src.feature_extraction              # live: SPACE prints the vector
```

In the live test, hold one pose and move your hand closer/farther or
left/right: `Feature norm` should stay about the same.


## 9. Training

```bash
python -m src.preprocess     # builds dataset/processed/dataset.csv + split_info.json
python -m src.train          # trains on the "train" rows, saves models/fsl_model.pkl
```

- Baseline: `RandomForestClassifier` (200 trees, `class_weight="balanced"`,
  fixed `--seed`, default 42).
- `python -m src.train --features hands_face` trains on hands + facial expression (default: `hands`, set by
  `DEFAULT_FEATURE_VIEW` in `config.py`). It refuses if the face was detected in fewer than half of the training samples.
- Training uses ONLY the `train` rows. The test rows are never used here.
- "Training accuracy" printed by `train.py` is measured on data the model has
  already seen. It is always high and is NOT a performance measure.
- Replacing the model later: add a builder function to `MODEL_BUILDERS` in
  `src/train.py` (anything with `fit`, `predict`, `predict_proba`).
- `.pkl` files are Python pickles: only load model files you created or trust.


## 10. Evaluation

```bash
python -m src.evaluate               # the held-out TEST split (default)
python -m src.evaluate --split val   # the validation split
```

Reports accuracy, precision, recall and F1 (macro and weighted averages, and per class),
the confusion matrix, the most frequent mistakes, and how accuracy changes with a
confidence threshold. Everything is computed from the saved model's real predictions
on the real held-out rows. Saved in `results/evaluation_<split>/`:

| File | Content |
|---|---|
| `metrics.json` | all numbers + split mode + caveats |
| `per_class_metrics.csv` | precision / recall / F1 / support per class |
| `confusion_matrix.csv`, `confusion_matrix.png` | confusion matrix (counts and row-normalized) |
| `per_class_scores.png` | bar chart per class |

How to read it: *precision* = of the samples called X, how many were X; *recall* = of
the real X samples, how many were found; *F1* balances them; *macro* averages the classes
equally; *weighted* averages by class size; in the confusion matrix, rows are the true
class and columns the predicted class.

### Does facial expression help? (`compare_features.py`)

```bash
python -m src.compare_features              # hands only vs hands + face, same data, same split
python -m src.compare_features --bootstrap 5000 --seed 7
```

It trains a hands-only and a hands+face model on exactly the same training rows (same seed and settings), measures
both on exactly the same held-out rows, and reports accuracy, macro-F1, F1 per class, the difference, and a 95%
interval for that difference. The interval comes from resampling the test **takes** (samples inside one take are
near-copies, so takes are the unit of evidence). Saved in `results/feature_comparison/`.

- Interval **contains 0**: the data does NOT show that the face helps or hurts (the difference may be chance).
- Whole interval **above 0**: on this test set the face helped. That supports "facial expression helps recognize
  these signs" only with a participant-independent split, several test participants, and an FSL source saying
  the signs use expression. Otherwise the model may have learned a participant's habitual expression.
- With few test takes the interval is very wide or missing (`n/a`). The honest fix is more participants.

Safeguards:
- The plots and `metrics.json` always carry the split mode (e.g. "optimistic: not
  participant-independent"), so a result cannot be mistaken for a better one.
- `evaluate.py` refuses to run if the dataset was split again after the model was
  trained (the model stores a fingerprint of the split), because test rows might then
  have been used for training. Train again with `python -m src.train`.
- It also refuses classes the model never learned, and an empty validation split.
- Classes missing from the evaluated data show `n/a` instead of a misleading 0.
- The report states how many *takes* and participants the samples come from: samples
  inside one take are near-copies, so the real evidence is closer to the number of
  takes/participants than to the number of samples.


## 11. Real-time recognition

```bash
python -m src.main                        # needs models/fsl_model.pkl (train first)
python -m src.main --threshold 0.8        # stricter: more "Uncertain", fewer wrong answers
python -m src.main --smoothing 1          # no smoothing (fastest reaction, more flicker)
python -m src.main --no-display --max-frames 200   # no window: prints a summary of predictions
```

Keys: `+` / `-` change the confidence threshold by 5 points, `q` or `ESC` quits.

The window shows the detected sign, the confidence, the hand status, the threshold and
the FPS. Pipeline: frame -> hand detection -> `extract_features` (the same function used
for training) -> model -> label.

What the label can be:

| Label | Meaning |
|---|---|
| a class name | the best guess reached the confidence threshold |
| `Uncertain` | a hand is visible but the best guess is below the threshold (the best guess is still shown) |
| `No hand` | no hand in the frame; the model is not asked |

Settings in `src/config.py`: `CONFIDENCE_THRESHOLD` (0.70), `PREDICTION_SMOOTHING_WINDOW` (5),
`UNCERTAIN_LABEL`, `NO_HAND_LABEL`.

- **Confidence is not correctness.** It is the model's probability for its best guess. A
  model can be confidently wrong, especially on people or signs it has not seen.
- **0.70 is only a starting value.** It has not been validated. Choose the threshold with
  data from several participants, using the confidence table printed by `evaluate.py`.
- **Smoothing** averages the probabilities of the last N frames so the answer does not
  flicker. It reacts about N frames later and is reset when the hand disappears. The
  numbers from `evaluate.py` score single frames, so they do not include smoothing.
- `predict.py` can be used on its own: `SignPredictor().predict_features(features)`.
  `RecognitionPipeline` in `main.py` is reused by the Tkinter app.
- The model expects mirrored webcam frames (`MIRROR_PREVIEW`); every source is mirrored the same way.
- A model trained on `hands_face` also runs the face detector (slower; the FPS drops) and shows `Face: detected / NOT
  detected`. Without a visible face it works with empty face numbers, so keep your face toward the camera. A
  hands-only model never runs the face detector.


## 12. GUI controls

```bash
python -m ui.app          # run from the project root (the folder that contains src/ and ui/)
```

The window shows the live camera preview, the **Detected Sign** in large letters, the
**Confidence** (percentage and bar), the hand **Status** and FPS, the list of gesture
classes (the recognized one is highlighted), a history of recent signs, and a status box
with messages and instructions.

| Button | What it does |
|---|---|
| Start Camera / Stop Camera | opens / releases the webcam (also released when the window closes) |
| Record Data | collect training samples from inside the app (asks for consent confirmation and an anonymous participant ID; one "take" at a time; Undo last take) |
| Train Model | rebuilds the dataset, splits it, trains and replaces `models/fsl_model.pkl`; runs in the background and the new model is used immediately |
| Evaluate Model | measures the model on the held-out test split and shows the report (plots are saved in `results/`) |
| Compare Features | trains hands-only and hands+face models on the same data and shows whether the face helped (needs the processed dataset; does not replace your saved model) |
| Settings | confidence threshold, smoothing window, camera index, **features used when training** (`hands` or `hands_face`) |
| Help / About | instructions, limitations, privacy |
| Clear History / Export CSV | clear the list of recognized signs / save it as a CSV file |

Colors of the sign display: green = recognized, orange = `UNCERTAIN`, grey = `NO HAND`,
red = `NO MODEL` (train first).

How it stays responsive: the camera loop uses Tk's `after()` (one frame per call, never a
blocking loop); training and evaluation run in a background thread that never touches the
widgets. A sign is added to the history only after it has been stable for several frames.

If something is missing the app explains it instead of failing: no trained model (the
camera and hand detection still work), the webcam cannot be opened, or the hand-landmark
model file is missing.

**Not tested on a real display yet:** Tkinter is not available in the development sandbox, so
the GUI logic (`ui/logic.py`) and the wiring of `ui/app.py` were tested with a stand-in for
Tkinter. Layout, fonts and widget options are only verified when you run the app.


## 13. Adding a class

1. **Validate the sign** with an FSL source and write down where it came from (Section 17).
2. Add the name to `CLASS_NAMES` in `src/config.py`. Use only letters, digits, `-` and `_`
   (no spaces; no `?` because Windows does not allow it in folder names).
3. Record it: `python -m src.collect_data --participant P01` (or Record Data in the app). The folder
   `dataset/raw/<class_name>/` is created automatically. Record the new sign for the SAME participants
   as the existing signs, with the same hand, so the classes stay comparable.
4. Check the data: `python -m src.dataset_summary`.
5. **Train again**: `python -m src.preprocess` then `python -m src.train`. An old model does not know
   the new class (and `evaluate.py` refuses test data with classes the model never learned).
6. Evaluate and update the dataset description: `python -m src.evaluate`, `python -m src.dataset_card`.

Renaming or removing a class: the label is stored inside every CSV (`class_name` column) as well as in
the folder name. `dataset_summary` reports files whose label does not match their folder. Rename by
editing both, or re-record. Models trained with the old names must be trained again.

## 14. Dataset structure

```
FSL_Recognition/
├── dataset/
│   ├── raw/           one sub-folder per class; one CSV per participant+session: <participant>_<session>.csv
│   └── processed/     dataset.csv (all rows + `split` column) and split_info.json, made by preprocess.py
├── models/            fsl_model.pkl (model bundle), hand_landmarker.task and face_landmarker.task (MediaPipe models)
├── results/           evaluation_<split>/ (metrics, plots), feature_comparison/, dataset_summary.csv, dataset_card.md
├── src/               all Python modules (camera, detection, features, collection, training, ...)
├── ui/                app.py (Tkinter) and logic.py (GUI logic without Tkinter)
├── tests/             automated tests (python -m tests.run_all)
├── requirements.txt
└── README.md
```

**Dataset documentation.** `python -m src.dataset_card` writes `results/dataset_card.md`, counted from the
real files: number of classes, samples / takes / participants per class, class distribution, the
train/validation/test split (mode, seed, participants per split), and the limitations that follow from those
numbers. Facts only the research team knows (source of the signs, participant details, consent, recording
conditions) are left as **TO COMPLETE**. Re-run it whenever the data changes; it warns if the processed
dataset is out of date. No dataset statistics are written in this README on purpose: they would go stale.

## 15. Model structure

`models/fsl_model.pkl` is one joblib file holding a dictionary:

| Key | Content |
|---|---|
| `model` | the trained scikit-learn classifier |
| `class_names` | the classes the model can output |
| `feature_metadata` | feature set version, vector size, **feature view** (`hands` / `hands_face`), face feature names, hand slots, normalization, mirrored-input setting |
| `training_info` | date, model type, hyper-parameters, split mode, number of participants, library versions |
| `format_version` | version of this bundle layout |

When a model is loaded, the code refuses it if the feature layout or the mirror
setting differs from the current code (it would give wrong predictions silently).
Models are saved through a temporary file, so a failed save never leaves a broken model.

## 16. Troubleshooting

| Problem | What to try |
|---|---|
| `Could not open camera index 0` | Close Zoom/Teams/browser tabs; check OS camera permission; try `--index 1`; run `--list`. |
| Camera opens but no frames | Same as above; unplug/replug an external webcam. |
| OpenCV cannot open a window | You may have `opencv-python-headless` installed. Uninstall it and install `opencv-python`. |
| `No module named tkinter` | Ubuntu/Debian: `sudo apt install python3-tk`. Windows/macOS: reinstall Python from python.org with Tcl/Tk selected. |
| `Hand model file not found` | Run `python -m src.hand_detection --download`, or download the file manually (see Section 6). |
| `Face model file not found` | Run `python -m src.face_detection --download` (once), or save the file manually into `models/` (the message shows the link). |
| `face detection` shows `No face detected` | Face the camera, light your face from the front, keep the whole face in the frame; check with `python -m src.face_detection`. |
| `older hands-only feature set` in `dataset_summary` | Those files were recorded before Stage 11 (no face numbers). Record again or move them out of `dataset/raw`. |
| `A hands+face model needs the face in most training samples` | Record with the face model installed and the face visible, or train with `--features hands`. |
| `The model was trained with face_features=...` | The list of face features changed since training: run preprocess and train again. |
| `The dataset was split again after this model was trained` | Run `python -m src.train` again, then `python -m src.evaluate`. |
| `No module named 'ui'` / `No module named 'src'` | Run commands from the project root (the folder containing `src/` and `ui/`), e.g. `python -m ui.app`. |
| `Cannot open a window` / `TclError` | The GUI needs a screen; it cannot run over SSH or in a notebook. |
| `Model file not found` when running `src.main` | Train first: `python -m src.preprocess` then `python -m src.train`. |
| `The model was trained with ... but the current code uses ...` | The feature layout or `MIRROR_PREVIEW` changed since training. Run preprocess and train again. |
| Prediction shows `Uncertain` all the time | Lower the threshold with `-`, or check lighting/hand position; the model may not know this person's way of signing. |
| `Processed dataset not found` | Run `python -m src.preprocess` first. |
| `Class '...' has only 1 take` | Record at least 2 takes per class (more is better). |
| `pip install mediapipe` fails | Check your Python version (3.10 - 3.12 recommended). |
| Slow Windows webcam startup | A known OpenCV backend issue; the `Camera` class accepts `backend=cv2.CAP_DSHOW`. |

## 17. Research limitations

**Labels and data**
- Class labels must come from validated FSL references or from data approved by FSL signers. The names in
  `config.py` are labels only: a Filipino word is not a translation rule, and an FSL sign is not a word-for-word
  rendering of Tagalog. Record the validation source for every sign.
- Results from a small number of participants will not generalize to all signers. A participant-independent
  evaluation needs at least 3 participants (the code switches to it automatically); having 3 does not by itself
  make the result reliable. Report the number of participants and takes next to every score.
- Samples inside one take are almost identical, so a test set of many samples can still contain very little
  independent evidence (see `Takes` and `Participants` in the dataset card and the evaluation report).

**What the features can and cannot see**
- Features describe ONE frame (a hand pose). Signs defined by movement may be hard to tell apart; a
  sequence-based approach would be needed.
- Hand location relative to the face/body is discarded on purpose by the normalization. Signs that differ mainly
  by location (e.g. forehead vs chest) may be confused. The relative position of the two hands is not encoded.
- Sign languages generally also use facial expression, gaze, head and body movement. The default model uses only the
  hands. The optional `hands_face` model adds 24 expression scores (eyebrows, eyes, mouth) from a MediaPipe face
  model; gaze, head pose and body posture are still ignored. The face scores depend on lighting and head pose, and a
  model may learn a participant's habitual expression instead of a meaningful facial marker.
- A sign recorded with the LEFT hand and the same sign with the RIGHT hand fill different parts of the feature
  vector, so the model treats them as different patterns. Decide and document which hand participants use
  (e.g. the dominant hand), or record both.
- Hand detection (MediaPipe) can fail with poor lighting, motion blur, hands partly out of frame, or
  overlapping hands. Lighting, background, camera quality and distance were not varied systematically.
- Data and models are only compatible with the same `MIRROR_PREVIEW` setting; the code refuses mismatches.

**Interpreting the output**
- `Confidence` is the model's probability for its best guess, not the chance that it is correct. The model
  only knows its classes: an unknown sign can still be labelled as a known one with high confidence
  (open-set recognition is not handled).
- The default threshold (0.70) and smoothing window (5) are starting values and have not been validated.
  `evaluate.py` scores single frames; it does not include smoothing.
- With fewer than 3 participants the split is take-level only: scores are optimistic and cannot show how the
  system works on new people. A random split is leaky and must never be reported.

**Software**
- Developed and run on Windows with Python 3.12. macOS and Linux were not tested.
- The automated tests use synthetic data and a stand-in for Tkinter. They prove the code behaves as designed;
  they cannot show real recognition quality or how the window looks on every screen.

## 18. Privacy / ethical considerations

- **Consent first.** Every participant must give informed, voluntary consent before recording, and be told they
  can withdraw. Follow your institution's research-ethics procedure and the data-protection law that applies
  where you collect the data. The app asks you to confirm consent before recording.
- **Data minimization.** Only numbers are saved: hand landmarks and 24 facial-expression scores. No images, no
  video, no face pictures. These numbers are still data about a person (they describe their hands and facial
  movements), so treat them as personal data, and make sure the consent form says the facial-expression numbers
  are collected.
- **Anonymous codes.** Use codes such as P01, never names. Keep the list that links codes to people separately
  and securely. `dataset/raw/**/*.csv` is ignored by git by default; do not publish raw data without consent.
- **Withdrawal.** To remove one participant, delete their files (`dataset/raw/<class>/<participant>_*.csv`),
  then run `python -m src.preprocess` and `python -m src.train` again so no model keeps their data.
- **Trained models** are derived from participant data; share them only within the terms of the consent.
- **Community.** Involve Deaf and FSL community members in choosing and validating signs, and credit your sources.
  Do not present this system as a replacement for human interpreters or use it where a recognition error could
  cause harm (medical, legal, emergency communication).
- **Honest reporting.** Always state the split mode, number of participants and number of takes with any
  accuracy figure, and never report scores from a leaky split.
- **Model files** (`.pkl`) are Python pickles: only load files you created or trust.

## 19. Testing

```bash
python -m tests.run_all             # every test script, one summary line each
python -m tests.run_all -v          # also list every check
python -m tests.run_all --static    # also look for undefined names / typos in all modules
python -m tests.test_evaluate       # a single script
```

| Script | Covers |
|---|---|
| `test_camera_hand_features` | camera, hand-detection helpers (no real model needed), features, config |
| `test_collect` | data collection: CSV files, takes, undo, countdown, no-hand protection, the OpenCV loop |
| `test_dataset_summary` | loading and validating raw CSVs, warnings |
| `test_preprocess_train` | split rules (no leakage), processed dataset, training, saving and loading the model |
| `test_evaluate` | metrics checked against hand-computed answers, plots, the "split changed" guard |
| `test_predict_main` | predictor (threshold, smoothing, no-hand), pipeline, real-time loop |
| `test_face_stage11` | face expression features: detector helpers, recording, training views, predictor, comparison, GUI session (stand-ins for the face model) |
| `test_dataset_card` | the generated dataset description |
| `test_ui_logic` | GUI logic: session, history, background tasks, settings, jobs |
| `test_ui_app` | the Tkinter app's wiring, using a stand-in for Tkinter |

The tests work in temporary folders with **synthetic** (made-up) landmarks and never touch your `dataset/`
or `models/`. A passing test only shows that the code does what it was designed to do.

**Not covered by automated tests (check by hand before relying on the system):**
live webcam and real MediaPipe detection (`python -m src.hand_detection`), how the window looks, and
recognition of real signs by real people. A short manual checklist for the app: Start Camera shows the preview and
skeleton; a trained sign appears with a confidence; lowering the hand shows `NO HAND`; Settings changes the
threshold; Record Data saves a take and Undo removes it; Evaluate Model shows a report; Stop Camera and closing the
window turn the webcam light off.

## 20. Facial-expression features: first-time setup and checklist

```bash
python -m src.face_detection --download      # once: downloads models/face_landmarker.task
python -m src.face_detection                 # check it on your webcam (bars for the 24 expression numbers)
python -m src.collect_data --participant P01 # recordings now include the face numbers
python -m src.dataset_summary                # shows the share of samples with a face (Face coverage warnings)
python -m src.preprocess
python -m src.train --features hands_face    # or --features hands (the baseline)
python -m src.compare_features               # does the face help? (hands only vs hands + face)
python -m ui.app                             # Settings -> Features; Compare Features button
```

Check by hand: with `python -m src.face_detection`, raising your eyebrows should move the `brow...Up` bars, opening
your mouth should move `jawOpen`, smiling should move `mouthSmile...`. The `Left`/`Right` names are swapped to
match your real left and right because the preview is mirrored (as for the hands); this was not verified on a real
webcam, so test it: raise only your left eyebrow and see which `browOuterUp` bar moves. If it is the opposite one,
the swap in `src/face_detection.py` (`blendshapes_from_categories`) must be switched off.
Recordings made before Stage 11 must be repeated. The face model and `RECORD_FACE` / `DEFAULT_FEATURE_VIEW` are set in
`src/config.py`.
