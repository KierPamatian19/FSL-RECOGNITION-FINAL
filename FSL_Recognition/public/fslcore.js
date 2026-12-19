/* fslcore.js: the project's feature math, ported from Python so it runs in the browser.

   It is a line-by-line port of:
     src/hand_detection.py     (_convert_result, order_hands: the Left/Right swap for mirrored frames)
     src/face_detection.py     (blendshapes_from_categories: the 24 expression scores)
     src/feature_extraction.py (normalize_hand, assign_hand_slots, extract_full_features: the 153 numbers)
     src/predict.py            (confidence threshold and smoothing)
     src/expressions.py        (the readable expression names)
   Keep it in step with those files: if the Python feature code changes, this file must change too
   (and model.json must be exported again). */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory(require("./forest.js"));
  else root.FSLCore = factory(root.FSLForest);
})(typeof self !== "undefined" ? self : this, function (FSLForest) {
  "use strict";

  const NUM_LANDMARKS = 21;
  const WRIST = 0, MIDDLE_FINGER_BASE = 9, MIN_HAND_SCALE = 1e-6;
  const FEATURES_PER_HAND = NUM_LANDMARKS * 3;                 // 63
  const HANDS_VECTOR_SIZE = 2 + 2 * FEATURES_PER_HAND;          // 128
  const FACE_NAMES = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthPressLeft", "mouthPressRight", "mouthStretchLeft", "mouthStretchRight", "mouthShrugUpper",
  ];
  const NUM_FACE = FACE_NAMES.length;                           // 24
  const FACE_VECTOR_SIZE = 1 + NUM_FACE;                        // 25
  const FEATURE_VECTOR_SIZE = HANDS_VECTOR_SIZE + FACE_VECTOR_SIZE;   // 153

  const HAND_CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[9,10],[10,11],[11,12],
    [13,14],[14,15],[15,16],[17,18],[18,19],[19,20],[5,9],[9,13],[13,17],[0,17]];

  const isFinite3 = (p) => Number.isFinite(p[0]) && Number.isFinite(p[1]) && Number.isFinite(p[2]);
  const swapHand = (n) => (n === "Left" ? "Right" : n === "Right" ? "Left" : n);
  function swapSide(name) {                                     // 'mouthSmileLeft' <-> 'mouthSmileRight'
    if (name.endsWith("Left")) return name.slice(0, -4) + "Right";
    if (name.endsWith("Right")) return name.slice(0, -5) + "Left";
    return name;
  }

  // ---------------------------------------------------------------- hands
  // result = what MediaPipe's HandLandmarker returns in the browser. mirrored = the frame was flipped like a mirror.
  function orderHands(hands) {                                  // Left first, then by wrist position
    return hands.slice().sort((a, b) =>
      (Number(a.handedness !== "Left") - Number(b.handedness !== "Left")) || (a.wristX - b.wristX));
  }

  function convertHandResult(result, mirrored) {
    const hands = [];
    const lms = (result && result.landmarks) || [];
    const worlds = (result && result.worldLandmarks) || [];
    const handed = (result && (result.handedness || result.handednesses)) || [];
    for (let i = 0; i < lms.length; i++) {
      if (!lms[i] || lms[i].length !== NUM_LANDMARKS) continue;       // malformed: skip
      if (i >= handed.length || i >= worlds.length) continue;
      if (!worlds[i] || worlds[i].length !== NUM_LANDMARKS) continue;
      const label = handed[i][0];
      let name = label.categoryName !== undefined ? label.categoryName : label.category_name;
      if (mirrored) name = swapHand(name);
      const landmarks = lms[i].map((p) => [p.x, p.y, p.z]);
      hands.push({
        handedness: name,
        score: Number(label.score),
        landmarks: landmarks,
        world: worlds[i].map((p) => [p.x, p.y, p.z]),
        wristX: landmarks[0][0],
      });
    }
    return orderHands(hands);
  }

  function normalizeHand(world) {                               // 63 numbers, or null if the hand is unusable
    if (!world || world.length !== NUM_LANDMARKS) return null;
    for (let i = 0; i < NUM_LANDMARKS; i++) if (!world[i] || !isFinite3(world[i])) return null;
    const w = world[WRIST], m = world[MIDDLE_FINGER_BASE];
    const dx = m[0] - w[0], dy = m[1] - w[1], dz = m[2] - w[2];
    const scale = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (scale < MIN_HAND_SCALE) return null;
    const out = new Float32Array(FEATURES_PER_HAND);              // float32, like the Python vector
    for (let i = 0; i < NUM_LANDMARKS; i++) {
      out[i * 3] = (world[i][0] - w[0]) / scale;
      out[i * 3 + 1] = (world[i][1] - w[1]) / scale;
      out[i * 3 + 2] = (world[i][2] - w[2]) / scale;
    }
    return out;
  }

  function assignHandSlots(hands) {                             // [leftHand, rightHand]
    if (!hands.length) return [null, null];
    const kept = hands.slice().sort((a, b) => (b.score - a.score) || (a.wristX - b.wristX)).slice(0, 2);
    if (kept.length === 1) return kept[0].handedness === "Left" ? [kept[0], null] : [null, kept[0]];
    const first = kept[0], second = kept[1];
    const labels = [first.handedness, second.handedness];
    if (labels.includes("Left") && labels.includes("Right")) {
      const left = first.handedness === "Left" ? first : second;
      return [left, left === first ? second : first];
    }
    const byPosition = kept.slice().sort((a, b) => a.wristX - b.wristX);   // same label twice: leftmost = Left slot
    return [byPosition[0], byPosition[1]];
  }

  function extractFeatures(hands) {                             // the hands part: 128 numbers
    const v = new Float32Array(HANDS_VECTOR_SIZE);
    const slots = assignHandSlots(hands);
    for (let s = 0; s < 2; s++) {
      if (slots[s] === null) continue;
      const n = normalizeHand(slots[s].world);
      if (n === null) continue;                                 // unusable hand = missing
      v[s] = 1;
      v.set(n, 2 + s * FEATURES_PER_HAND);
    }
    return v;
  }

  // ---------------------------------------------------------------- face
  // Returns Float32Array(24) in FACE_NAMES order, or null if there is no face / a score is not a number.
  function convertFaceResult(result, mirrored) {
    const shapes = result && result.faceBlendshapes;
    if (!shapes || !shapes.length) return null;
    const cats = shapes[0].categories || shapes[0];
    const scores = {};
    for (const c of cats) {
      const name = c.categoryName !== undefined ? c.categoryName : c.category_name;
      scores[mirrored ? swapSide(name) : name] = Number(c.score);
    }
    const missing = FACE_NAMES.filter((n) => !(n in scores));
    if (missing.length) throw new Error("The face model did not return these expected blendshapes: " + missing.join(", "));
    const values = Float32Array.from(FACE_NAMES, (n) => scores[n]);
    for (let i = 0; i < values.length; i++) if (!Number.isFinite(values[i])) return null;
    return values;
  }

  function extractFaceFeatures(scores) {                        // 25 numbers: face_present + 24 scores
    const v = new Float32Array(FACE_VECTOR_SIZE);
    if (!scores) return v;
    for (let i = 0; i < NUM_FACE; i++) if (!Number.isFinite(scores[i])) return v;
    v[0] = 1;
    for (let i = 0; i < NUM_FACE; i++) v[1 + i] = scores[i];
    return v;
  }

  function extractFull(hands, faceScores) {                     // the full 153 numbers
    const v = new Float32Array(FEATURE_VECTOR_SIZE);
    v.set(extractFeatures(hands), 0);
    v.set(extractFaceFeatures(faceScores), HANDS_VECTOR_SIZE);
    return v;
  }

  // ---------------------------------------------------------------- readable expressions (the 50% rule)
  const EXPRESSION_THRESHOLD = 0.5;
  const EXPRESSION_LABELS = {
    browDown: "Eyebrows lowered", browInnerUp: "Inner eyebrows raised", browOuterUp: "Eyebrows raised",
    eyeBlink: "Eyes closed", eyeSquint: "Eyes squinting", eyeWide: "Eyes wide open",
    jawOpen: "Mouth open", mouthClose: "Lips closed", mouthFunnel: "Mouth rounded", mouthPucker: "Lips puckered",
    mouthSmile: "Smile", mouthFrown: "Frown", mouthPress: "Lips pressed", mouthStretch: "Mouth stretched",
    mouthShrugUpper: "Upper lip raised",
  };
  function detectExpressions(scores, threshold) {
    const limit = threshold === undefined ? EXPRESSION_THRESHOLD : threshold;
    const found = new Map();                                    // base name -> which sides reached the threshold
    FACE_NAMES.forEach((name, i) => {
      if (!(scores[i] >= limit)) return;
      let base = name, side = "";
      if (name.endsWith("Left")) { base = name.slice(0, -4); side = "left"; }
      else if (name.endsWith("Right")) { base = name.slice(0, -5); side = "right"; }
      if (!found.has(base)) found.set(base, new Set());
      found.get(base).add(side);
    });
    const result = [];
    found.forEach((sides, base) => {
      let label = EXPRESSION_LABELS[base] || base;
      if (sides.size === 1 && sides.has("left")) label += " (left side)";
      else if (sides.size === 1 && sides.has("right")) label += " (right side)";
      result.push(label);
    });
    return result;
  }

  // ---------------------------------------------------------------- the predictor (threshold + smoothing)
  class Predictor {
    constructor(forest, options) {
      const o = options || {};
      this.forest = forest;
      this.needsFace = (forest.meta && forest.meta.feature_view) === "hands_face";
      this.threshold = o.threshold === undefined ? 0.6 : o.threshold;           // config.CONFIDENCE_THRESHOLD
      this.smoothing = o.smoothing === undefined ? 5 : o.smoothing;              // config.PREDICTION_SMOOTHING_WINDOW
      this.history = [];
    }
    setSmoothing(n) { this.smoothing = n; while (this.history.length > n) this.history.shift(); }
    reset() { this.history = []; }

    // features: the FULL 153 numbers. Returns {label, status, confidence, bestGuess, probabilities, faceDetected}
    predict(features) {
      if (features.length !== FEATURE_VECTOR_SIZE) throw new Error("Feature vector must have shape (" + FEATURE_VECTOR_SIZE + ",)");
      for (let i = 0; i < features.length; i++) if (!Number.isFinite(features[i])) throw new Error("Feature vector contains NaN or infinite values.");
      if (!features[0] && !features[1]) {                                         // no hand: the model is not asked
        this.reset();
        return { label: "No hand", status: "no_hand", confidence: null, bestGuess: null, probabilities: null, faceDetected: null };
      }
      const row = features.subarray(0, this.forest.nFeatures);                    // the view the model was trained on
      const faceDetected = this.needsFace ? Boolean(features[HANDS_VECTOR_SIZE]) : null;
      this.history.push(FSLForest.predictProba(this.forest, row));
      while (this.history.length > this.smoothing) this.history.shift();
      const n = this.forest.nClasses, avg = new Float64Array(n);
      for (const p of this.history) for (let c = 0; c < n; c++) avg[c] += p[c];
      for (let c = 0; c < n; c++) avg[c] /= this.history.length;
      let k = 0;
      for (let c = 1; c < n; c++) if (avg[c] > avg[k]) k = c;                     // first maximum, like numpy argmax
      const confidence = avg[k], bestGuess = this.forest.classes[k];
      const ok = confidence >= this.threshold;
      return { label: ok ? bestGuess : "Uncertain", status: ok ? "ok" : "uncertain",
               confidence: confidence, bestGuess: bestGuess, probabilities: avg, faceDetected: faceDetected };
    }
  }

  return {
    FACE_NAMES, FEATURE_VECTOR_SIZE, HANDS_VECTOR_SIZE, HAND_CONNECTIONS, EXPRESSION_THRESHOLD,
    convertHandResult, orderHands, assignHandSlots, normalizeHand, extractFeatures,
    convertFaceResult, extractFaceFeatures, extractFull, detectExpressions, Predictor,
  };
});
