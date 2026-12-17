"""Turn the 24 facial-expression scores into readable expression names.

Used by the web app (web_app.py). The scores are the last 24 numbers of the full
feature vector made by extract_full_features(), in the same order as
FACE_BLENDSHAPE_NAMES. An expression counts as "detected" when its score is at
least EXPRESSION_THRESHOLD (0.50 = the bar is half full).
"""

from typing import List, Optional, Sequence

from src.face_detection import FACE_BLENDSHAPE_NAMES

# Change this one number to make detection stricter (for example 0.70) or looser.
EXPRESSION_THRESHOLD = 0.50

# A Left/Right pair (for example mouthSmileLeft and mouthSmileRight) shares one name,
# so a smile on both sides is reported as just "Smile".
EXPRESSION_LABELS = {
    "browDown": "Eyebrows lowered",
    "browInnerUp": "Inner eyebrows raised",
    "browOuterUp": "Eyebrows raised",
    "eyeBlink": "Eyes closed",
    "eyeSquint": "Eyes squinting",
    "eyeWide": "Eyes wide open",
    "jawOpen": "Mouth open",
    "mouthClose": "Lips closed",
    "mouthFunnel": "Mouth rounded",
    "mouthPucker": "Lips puckered",
    "mouthSmile": "Smile",
    "mouthFrown": "Frown",
    "mouthPress": "Lips pressed",
    "mouthStretch": "Mouth stretched",
    "mouthShrugUpper": "Upper lip raised",
}


def face_present(features) -> bool:
    """True when the face detector found a face, whether or not a hand is visible.

    The face_present flag sits just before the facial-expression scores in the vector.
    """
    count = len(FACE_BLENDSHAPE_NAMES)
    if features is None or len(features) < count + 1:
        return False
    return float(features[-(count + 1)]) >= 0.5


def expression_scores(features) -> Optional[List[float]]:
    """The facial-expression scores (0 to 1) from a full feature vector, or None."""
    count = len(FACE_BLENDSHAPE_NAMES)
    if features is None or len(features) < count:
        return None
    return [float(value) for value in features[-count:]]


def detect_expressions(scores: Sequence[float], threshold: float = EXPRESSION_THRESHOLD,
                       names: Sequence[str] = FACE_BLENDSHAPE_NAMES) -> List[str]:
    """Friendly names of the expressions whose score is at or above the threshold."""
    found = {}      # base name -> which sides reached the threshold
    order = []      # keeps the order of the bars
    for name, score in zip(names, scores):
        if score < threshold:
            continue
        if name.endswith("Left"):
            base, side = name[:-4], "left"
        elif name.endswith("Right"):
            base, side = name[:-5], "right"
        else:
            base, side = name, ""
        if base not in found:
            found[base] = set()
            order.append(base)
        found[base].add(side)

    result = []
    for base in order:
        label = EXPRESSION_LABELS.get(base, base)
        sides = found[base]
        if sides == {"left"}:
            label += " (left side)"
        elif sides == {"right"}:
            label += " (right side)"
        result.append(label)
    return result