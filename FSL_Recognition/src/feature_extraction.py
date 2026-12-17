"""Feature extraction for the FSL Recognition project (Stage 4).

Turns what the camera sees into ONE fixed-size list of numbers (a "feature vector")
that a machine-learning model can use: the hands (Stage 4) and, since Stage 11, the
facial expression.

IMPORTANT: this same code is used for collecting data, training, and live
prediction. Never copy its logic somewhere else. If training and live
prediction preprocess differently, accuracy silently drops.

The FULL feature vector (feature set "hands_face_v1", size 153) is what is recorded
in the CSV files and what the camera loop produces:

    index 0        left_present   (1.0 if a left hand was seen, else 0.0)
    index 1        right_present  (1.0 if a right hand was seen, else 0.0)
    index 2..64    LEFT hand:  21 landmarks x (x, y, z) = 63 numbers
    index 65..127  RIGHT hand: 21 landmarks x (x, y, z) = 63 numbers
    index 128      face_present   (1.0 if a face was seen, else 0.0)
    index 129..152 24 facial-expression scores (eyebrows, eyes, mouth), each 0-1

If a hand or the face is missing, its numbers are all 0.0 (zero-filled) and its
"present" flag is 0.0, so the vector size never changes. The Left slot always
comes first, so the layout is identical every time.

A model is trained on a VIEW of this vector (the first N numbers):
    "hands"       the first 128 numbers (hands only: the baseline)
    "hands_face"  all 153 numbers (hands + facial expression)
Because the hands come first, the hands-only numbers are exactly the same whether or
not the face is included. One recording therefore supports both models, which makes
the comparison "does facial expression help?" fair.

How each hand is normalized (this makes the numbers independent of WHERE the
hand is in the camera frame and of how far it is from the camera):
  1. Use MediaPipe's world landmarks (real-world units, not screen pixels).
  2. Subtract the wrist position, so the wrist becomes the origin (0, 0, 0).
  3. Divide by the wrist-to-middle-finger-base distance, so hand SIZE no longer
     matters (a child's hand and an adult's hand give similar numbers).

What this does NOT do (known limitations, see README Section 17):
  - Face: only the 24 expression scores are used (no gaze, no head pose, no face image).
  - Where the hand is relative to the face/body is thrown away on purpose.
    Some FSL signs may depend on location.
  - Only ONE frame is described. Movement over time is not captured, so signs
    that depend on motion may be hard to tell apart.
  - The hand's rotation is kept (palm orientation matters in sign language).

Run the checks and the live test from the project root:
    python -m src.feature_extraction --selftest     (no camera needed)
    python -m src.feature_extraction                (live camera)
"""

import argparse
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src import config
from src.camera import Camera, CameraError
from src.hand_detection import (
    NUM_LANDMARKS,
    DetectedHand,
    HandDetectionError,
    HandDetector,
    draw_hands,
)
from src.face_detection import FACE_BLENDSHAPE_NAMES, NUM_FACE_FEATURES, DetectedFace

# Increase this number whenever the feature layout or normalization changes,
# so an old model is never used with a new feature layout by mistake.
FEATURE_SET_VERSION = "hands_face_v1"

COORDS_PER_LANDMARK = 3                      # x, y, z
FEATURES_PER_HAND = NUM_LANDMARKS * COORDS_PER_LANDMARK   # 63
HAND_SLOT_NAMES = ("left", "right")          # fixed order: Left slot, then Right slot
NUM_HAND_SLOTS = len(HAND_SLOT_NAMES)
HANDS_VECTOR_SIZE = NUM_HAND_SLOTS + NUM_HAND_SLOTS * FEATURES_PER_HAND   # 128
FACE_VECTOR_SIZE = 1 + NUM_FACE_FEATURES                                  # 25: face_present + 24 scores
FEATURE_VECTOR_SIZE = HANDS_VECTOR_SIZE + FACE_VECTOR_SIZE                # 153: the full recorded vector

# A "view" is the first N numbers of the full vector (the hands always come first).
VIEW_SIZES = {"hands": HANDS_VECTOR_SIZE, "hands_face": FEATURE_VECTOR_SIZE}
FEATURE_VIEWS = tuple(VIEW_SIZES)

WRIST = 0                 # landmark index of the wrist
MIDDLE_FINGER_BASE = 9    # landmark index of the base (knuckle) of the middle finger
MIN_HAND_SCALE = 1e-6     # hands smaller than this are treated as invalid


# ----------------------------------------------------------------------
# Normalizing one hand
# ----------------------------------------------------------------------
def normalize_hand(world_landmarks: np.ndarray) -> Optional[np.ndarray]:
    """Normalize one hand's 21 world landmarks into 63 numbers.

    Returns None if the hand is unusable (contains NaN/infinity, or all points
    are on top of each other). Raises ValueError if the array has the wrong shape.
    """
    points = np.asarray(world_landmarks, dtype=np.float64)
    if points.shape != (NUM_LANDMARKS, COORDS_PER_LANDMARK):
        raise ValueError(
            f"Expected landmarks of shape ({NUM_LANDMARKS}, {COORDS_PER_LANDMARK}), "
            f"got {points.shape}."
        )
    if not np.all(np.isfinite(points)):
        return None

    relative = points - points[WRIST]                        # wrist becomes the origin
    scale = np.linalg.norm(relative[MIDDLE_FINGER_BASE])     # hand size
    if scale < MIN_HAND_SCALE:
        return None
    # We scale by the wrist-to-knuckle distance (not the longest finger) because
    # it stays the same whether the fingers are open or curled.
    return (relative / scale).astype(np.float32).ravel()


# ----------------------------------------------------------------------
# Choosing which hand goes in which slot
# ----------------------------------------------------------------------
def assign_hand_slots(
    hands: Sequence[DetectedHand],
) -> Tuple[Optional[DetectedHand], Optional[DetectedHand]]:
    """Decide which detected hand fills the Left slot and which the Right slot.

    Rules (always the same, so the result does not depend on input order):
      - No hands: (None, None).
      - One hand: it goes in the slot named by its Left/Right label.
      - Two hands with different labels: Left label -> Left slot, Right -> Right.
      - Two hands with the SAME label (MediaPipe sometimes mislabels): the hand
        that is further left in the image goes in the Left slot.
      - More than two hands: only the two most confident are kept.
    """
    if not hands:
        return None, None

    # Most confident first; wrist position breaks ties so the order is deterministic.
    kept = sorted(hands, key=lambda h: (-h.score, h.wrist_x))[:2]

    if len(kept) == 1:
        hand = kept[0]
        return (hand, None) if hand.handedness == "Left" else (None, hand)

    first, second = kept
    labels = {first.handedness, second.handedness}
    if labels == {"Left", "Right"}:
        left = first if first.handedness == "Left" else second
        right = second if left is first else first
        return left, right

    # Same label on both hands: fall back to their position in the image.
    left, right = sorted(kept, key=lambda h: h.wrist_x)
    return left, right


# ----------------------------------------------------------------------
# The main function used everywhere
# ----------------------------------------------------------------------
def extract_features(hands: Sequence[DetectedHand]) -> np.ndarray:
    """The HANDS part of the feature vector (shape (128,), float32) for one frame.

    `hands` may be empty. The vector then contains only zeros. Cameras and recordings
    use extract_full_features(), which adds the face part.
    """
    vector = np.zeros(HANDS_VECTOR_SIZE, dtype=np.float32)
    left, right = assign_hand_slots(hands)

    for slot_index, hand in enumerate((left, right)):
        if hand is None:
            continue                                  # missing hand stays zero-filled
        normalized = normalize_hand(hand.world_landmarks)
        if normalized is None:
            continue                                  # unusable hand: treat as missing
        vector[slot_index] = 1.0                      # "present" flag
        start = NUM_HAND_SLOTS + slot_index * FEATURES_PER_HAND
        vector[start:start + FEATURES_PER_HAND] = normalized
    return vector


def extract_face_features(face: Optional[DetectedFace]) -> np.ndarray:
    """The FACE part of the feature vector (shape (25,), float32): face_present + 24 scores.

    A missing face, or scores that are not finite numbers, give all zeros with
    face_present = 0. Raises ValueError if the face has the wrong number of scores.
    """
    vector = np.zeros(FACE_VECTOR_SIZE, dtype=np.float32)
    if face is None:
        return vector
    scores = np.asarray(face.blendshapes, dtype=np.float32)
    if scores.shape != (NUM_FACE_FEATURES,):
        raise ValueError(f"Expected {NUM_FACE_FEATURES} face scores, got shape {scores.shape}.")
    if not np.isfinite(scores).all():
        return vector
    vector[0] = 1.0
    vector[1:] = scores
    return vector


def extract_full_features(hands: Sequence[DetectedHand], face: Optional[DetectedFace] = None) -> np.ndarray:
    """The full feature vector (shape (153,), float32): hands part, then face part."""
    return np.concatenate([extract_features(hands), extract_face_features(face)])


def validate_feature_vector(vector: np.ndarray, size: Optional[int] = None) -> None:
    """Raise ValueError if `vector` is not a valid feature vector of `size` numbers.

    `size` defaults to the full vector (153). Used to catch malformed rows in CSV
    files and bad inputs to the model.
    """
    expected = FEATURE_VECTOR_SIZE if size is None else size
    array = np.asarray(vector)
    if array.shape != (expected,):
        raise ValueError(f"Feature vector must have shape ({expected},), got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError("Feature vector contains NaN or infinite values.")


# ----------------------------------------------------------------------
# Views: which numbers a model uses
# ----------------------------------------------------------------------
def check_view(view: str) -> str:
    """Return `view` if it is a known feature view, otherwise raise ValueError."""
    if view not in VIEW_SIZES:
        raise ValueError(f"Unknown feature view '{view}'. Choose from {list(FEATURE_VIEWS)}.")
    return view


def view_needs_face(view: str) -> bool:
    """True if models trained on this view need the face detector at prediction time."""
    return check_view(view) == "hands_face"


def select_view(vector: np.ndarray, view: str) -> np.ndarray:
    """The numbers of the full vector that belong to `view` (works for one vector or a matrix)."""
    size = VIEW_SIZES[check_view(view)]
    array = np.asarray(vector)
    if array.shape[-1] != FEATURE_VECTOR_SIZE:
        raise ValueError(f"Expected {FEATURE_VECTOR_SIZE} numbers per sample, got {array.shape[-1]}.")
    return array[..., :size]


def get_hand_feature_names() -> List[str]:
    """Column names of the hands part (128 names)."""
    names = [f"{side}_present" for side in HAND_SLOT_NAMES]
    for side in HAND_SLOT_NAMES:
        for landmark in range(NUM_LANDMARKS):
            for axis in ("x", "y", "z"):
                names.append(f"{side}_lm{landmark:02d}_{axis}")
    return names


def get_face_feature_names() -> List[str]:
    """Column names of the face part (25 names)."""
    return ["face_present"] + [f"face_{name}" for name in FACE_BLENDSHAPE_NAMES]


def get_feature_names() -> List[str]:
    """Column names for the FULL feature vector (153 names), e.g. for CSV headers."""
    return get_hand_feature_names() + get_face_feature_names()


def get_feature_metadata(view: str = "hands") -> Dict[str, object]:
    """Describe the feature layout and the view a model uses. Saved together with the
    trained model so we can always check that live prediction uses the same features."""
    check_view(view)
    return {
        "feature_set_version": FEATURE_SET_VERSION,
        "vector_size": FEATURE_VECTOR_SIZE,
        "feature_view": view,
        "view_size": VIEW_SIZES[view],
        "hand_slots": list(HAND_SLOT_NAMES),
        "features_per_hand": FEATURES_PER_HAND,
        "face_features": list(FACE_BLENDSHAPE_NAMES),
        "landmark_source": "MediaPipe world landmarks",
        "normalization": "wrist at origin; divided by wrist-to-middle-finger-base distance",
        "missing_hand_fill": 0.0,
        "missing_face_fill": 0.0,
        "mirrored_input": bool(config.MIRROR_PREVIEW),
    }


# ----------------------------------------------------------------------
# Self-test (needs no camera and no model file)
# ----------------------------------------------------------------------
def _make_test_hand(label: str = "Right", score: float = 0.9, seed: int = 0,
                    wrist_x: float = 0.5) -> DetectedHand:
    """Build a fake but plausible hand for testing."""
    rng = np.random.default_rng(seed)
    world = rng.normal(0.0, 0.05, size=(NUM_LANDMARKS, 3)).astype(np.float32)
    world[MIDDLE_FINGER_BASE] = world[WRIST] + np.array([0.0, -0.09, 0.0], dtype=np.float32)
    image_landmarks = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    image_landmarks[WRIST, 0] = wrist_x
    return DetectedHand(label, score, image_landmarks, world)


def raises_value_error(function) -> bool:
    """True if calling `function` raises ValueError (used by the self-test)."""
    try:
        function()
    except ValueError:
        return True
    return False


def run_selftest() -> int:
    """Check the feature code with synthetic hands and faces. Returns 0 if all pass."""
    failures = []

    def check(name: str, condition: bool) -> None:
        print(f"[{'PASS' if condition else 'FAIL'}] {name}")
        if not condition:
            failures.append(name)

    right = _make_test_hand("Right", seed=1)
    left = _make_test_hand("Left", seed=2, wrist_x=0.2)

    vector = extract_features([right])
    check(f"vector has shape ({HANDS_VECTOR_SIZE},) and float32",
          vector.shape == (HANDS_VECTOR_SIZE,) and vector.dtype == np.float32)
    check("no hands -> all zeros", not extract_features([]).any())

    only_right = extract_features([right])
    check("one right hand -> flags [0, 1]", list(only_right[:2]) == [0.0, 1.0])
    check("one right hand -> left block is zero-filled",
          not only_right[2:2 + FEATURES_PER_HAND].any())
    check("one right hand -> right block is filled",
          only_right[2 + FEATURES_PER_HAND:].any())
    only_left = extract_features([left])
    check("one left hand -> flags [1, 0]", list(only_left[:2]) == [1.0, 0.0])

    both = extract_features([left, right])
    check("both hands -> flags [1, 1]", list(both[:2]) == [1.0, 1.0])
    check("input order does not change the result (Left slot always first)",
          np.array_equal(both, extract_features([right, left])))

    moved = _make_test_hand("Right", seed=1)
    moved.world_landmarks = moved.world_landmarks + np.array([0.3, -0.2, 0.5], dtype=np.float32)
    check("moving the hand does not change features",
          np.allclose(extract_features([moved]), only_right, atol=1e-4))
    bigger = _make_test_hand("Right", seed=1)
    bigger.world_landmarks = bigger.world_landmarks * 2.5
    check("a bigger/closer hand does not change features",
          np.allclose(extract_features([bigger]), only_right, atol=1e-4))

    a = _make_test_hand("Right", seed=3, wrist_x=0.8)
    b = _make_test_hand("Right", seed=4, wrist_x=0.1)
    same_label = extract_features([a, b])
    check("two hands with the same label: leftmost goes to Left slot",
          np.array_equal(same_label[2:2 + FEATURES_PER_HAND],
                         normalize_hand(b.world_landmarks))
          and np.array_equal(same_label, extract_features([b, a])))

    extra = _make_test_hand("Left", score=0.1, seed=5)
    check("more than two hands -> still correct size, weakest ignored",
          np.array_equal(extract_features([left, right, extra]), both))

    flat = _make_test_hand("Right", seed=6)
    flat.world_landmarks = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    check("degenerate hand (all points equal) -> treated as missing, no NaN",
          not extract_features([flat]).any())
    nan_hand = _make_test_hand("Right", seed=7)
    nan_hand.world_landmarks[3, 1] = np.nan
    check("hand containing NaN -> treated as missing",
          np.isfinite(extract_features([nan_hand])).all() and not extract_features([nan_hand]).any())

    try:
        normalize_hand(np.zeros((5, 3)))
        check("wrong landmark shape raises ValueError", False)
    except ValueError:
        check("wrong landmark shape raises ValueError", True)
    try:
        validate_feature_vector(np.zeros(10))
        check("validate_feature_vector rejects wrong size", False)
    except ValueError:
        check("validate_feature_vector rejects wrong size", True)
    try:
        bad = both.copy()
        bad[5] = np.inf
        validate_feature_vector(bad, HANDS_VECTOR_SIZE)
        check("validate_feature_vector rejects infinity", False)
    except ValueError:
        check("validate_feature_vector rejects infinity", True)
    validate_feature_vector(both, HANDS_VECTOR_SIZE)

    names = get_hand_feature_names()
    check("hand feature names: one per feature, all unique",
          len(names) == HANDS_VECTOR_SIZE and len(set(names)) == HANDS_VECTOR_SIZE)
    # ---- face part and views (Stage 11) ----
    face = DetectedFace(np.linspace(0.0, 1.0, NUM_FACE_FEATURES).astype(np.float32))
    face_part = extract_face_features(face)
    check("face part: shape (25,), face_present 1, scores copied",
          face_part.shape == (FACE_VECTOR_SIZE,) and face_part[0] == 1.0 and np.array_equal(face_part[1:], face.blendshapes))
    check("no face -> all zeros (flag 0)", not extract_face_features(None).any())
    check("face with NaN scores -> treated as missing",
          not extract_face_features(DetectedFace(np.full(NUM_FACE_FEATURES, np.nan, np.float32))).any())
    try:
        extract_face_features(DetectedFace(np.zeros(3, np.float32)))
        check("wrong number of face scores raises ValueError", False)
    except ValueError:
        check("wrong number of face scores raises ValueError", True)
    full = extract_full_features([left, right], face)
    check("full vector: shape (153,), float32",
          full.shape == (FEATURE_VECTOR_SIZE,) and full.dtype == np.float32 and FEATURE_VECTOR_SIZE == 153)
    check("hands part of the full vector is identical to the hands-only features",
          np.array_equal(full[:HANDS_VECTOR_SIZE], both) and np.array_equal(full[HANDS_VECTOR_SIZE:], face_part))
    check("without a face the face block is zero but the hands are unchanged",
          not extract_full_features([left, right])[HANDS_VECTOR_SIZE:].any()
          and np.array_equal(extract_full_features([left, right])[:HANDS_VECTOR_SIZE], both))
    check("the face cannot change the hand numbers",
          np.array_equal(extract_full_features([right], face)[:HANDS_VECTOR_SIZE],
                         extract_full_features([right], None)[:HANDS_VECTOR_SIZE]))
    validate_feature_vector(full)
    check("validate_feature_vector: full vector OK, hands-only vector rejected by default",
          raises_value_error(lambda: validate_feature_vector(both)))
    check("views: 'hands' = first 128 numbers, 'hands_face' = all 153",
          np.array_equal(select_view(full, "hands"), full[:HANDS_VECTOR_SIZE])
          and np.array_equal(select_view(full, "hands_face"), full))
    check("views work on a matrix of samples", select_view(np.vstack([full, full]), "hands").shape == (2, HANDS_VECTOR_SIZE))
    check("unknown view / wrong width refused",
          raises_value_error(lambda: select_view(full, "face_only")) and raises_value_error(lambda: select_view(both, "hands")))
    check("only the face view needs the face detector", view_needs_face("hands_face") and not view_needs_face("hands"))
    all_names = get_feature_names()
    check("full names: 153, unique, hands first, then face_present and face_* names",
          len(all_names) == FEATURE_VECTOR_SIZE and len(set(all_names)) == FEATURE_VECTOR_SIZE
          and all_names[:HANDS_VECTOR_SIZE] == names and all_names[HANDS_VECTOR_SIZE] == "face_present"
          and all(n.startswith("face_") for n in all_names[HANDS_VECTOR_SIZE:]))
    meta = get_feature_metadata("hands_face")
    check("metadata describes the view and the face features",
          meta["vector_size"] == FEATURE_VECTOR_SIZE and meta["view_size"] == FEATURE_VECTOR_SIZE
          and get_feature_metadata("hands")["view_size"] == HANDS_VECTOR_SIZE and len(meta["face_features"]) == NUM_FACE_FEATURES
          and meta["feature_set_version"] == FEATURE_SET_VERSION)
    check("metadata refuses an unknown view", raises_value_error(lambda: get_feature_metadata("x")))

    check("same input twice gives the same output",
          np.array_equal(extract_features([left, right]), extract_features([left, right])))

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED.")
        return 1
    print("All checks passed.")
    return 0


# ----------------------------------------------------------------------
# Live test on the camera (hands part; use  python -m src.face_detection  for the face)
# ----------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Feature extraction test for the FSL project.")
    parser.add_argument("--selftest", action="store_true",
                        help="run checks on synthetic hands (no camera needed) and exit")
    parser.add_argument("--index", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--source", type=str, default=None,
                        help="path to a video file to use instead of a webcam")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def run_live_test(args: argparse.Namespace) -> int:
    """Show the live feature vector status. Returns 0 on success, 1 on failure."""
    source = args.source if args.source else args.index
    camera = Camera(source=source, mirror=isinstance(source, int))
    try:
        detector = HandDetector(input_is_mirrored=isinstance(source, int))
    except HandDetectionError as error:
        print(f"[ERROR] {error}")
        return 1
    try:
        camera.open()
    except CameraError as error:
        detector.close()
        print(f"[ERROR] {error}")
        return 1

    if not args.no_display:
        print("Keys: SPACE = print the vector summary, q / ESC = quit.")
        print("Tip: hold ONE pose and move your hand closer/farther or left/right.")
        print("     The 'Feature norm' number should stay about the same.")

    frames_read = frames_with_hand = invalid_vectors = 0
    try:
        while True:
            success, frame = camera.read()
            if not success:
                break
            frames_read += 1

            hands = detector.detect(frame)
            vector = extract_features(hands)
            try:
                validate_feature_vector(vector, HANDS_VECTOR_SIZE)
            except ValueError as error:
                invalid_vectors += 1
                print(f"[WARN] invalid vector: {error}")
            if vector[:NUM_HAND_SLOTS].any():
                frames_with_hand += 1

            if not args.no_display:
                draw_hands(frame, hands)
                left_on, right_on = bool(vector[0]), bool(vector[1])
                norm = float(np.linalg.norm(vector[NUM_HAND_SLOTS:]))
                lines = [
                    f"Vector size: {vector.shape[0]}",
                    f"Left: {'yes' if left_on else 'no'} | Right: {'yes' if right_on else 'no'}",
                    f"Feature norm: {norm:.3f}" if (left_on or right_on) else "Feature norm: - (no hand)",
                ]
                for row, text in enumerate(lines):
                    cv2.putText(frame, text, (10, 30 + 28 * row), cv2.FONT_HERSHEY_SIMPLEX,
                                0.65, (0, 255, 0), 2)
                try:
                    cv2.imshow("FSL Feature Test (SPACE = print, q / ESC = quit)", frame)
                except cv2.error:
                    print("[ERROR] OpenCV cannot open a window (is opencv-python-headless installed?).")
                    return 1
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    print(f"shape={vector.shape} flags(L,R)={vector[:2]} "
                          f"left[:6]={np.round(vector[2:8], 3)} "
                          f"right[:6]={np.round(vector[2 + FEATURES_PER_HAND:8 + FEATURES_PER_HAND], 3)}")

            if args.max_frames and frames_read >= args.max_frames:
                break
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()

    print(f"Frames read: {frames_read} | frames with a hand: {frames_with_hand} | "
          f"invalid vectors: {invalid_vectors} | vector size: {HANDS_VECTOR_SIZE}")
    return 0 if frames_read > 0 and invalid_vectors == 0 else 1


if __name__ == "__main__":
    arguments = _parse_args()
    sys.exit(run_selftest() if arguments.selftest else run_live_test(arguments))
