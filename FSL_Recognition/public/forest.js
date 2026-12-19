/* forest.js: runs the exported random forest (model.json) in the browser.
   It gives the same answers as scikit-learn's predict_proba.

   Browser:   <script src="forest.js"></script>
              const forest = await FSLForest.load("model.json");
              const probs = FSLForest.predictProba(forest, features);   // features: 153 numbers
   Node:      const FSLForest = require("./forest.js");                 // used by the tests */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.FSLForest = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // Turn the parsed JSON into typed arrays (fast, and Float32Array rounds the thresholds exactly like Math.fround).
  function prepare(json) {
    return {
      classes: json.classes,
      nClasses: json.classes.length,
      nFeatures: json.n_features,
      meta: json.meta || {},
      roots: Int32Array.from(json.roots),
      feat: Int16Array.from(json.feat),
      thr: Float32Array.from(json.thr),
      right: Int32Array.from(json.right),
      mix: json.mix.map(function (row) { return Float64Array.from(row); }),
    };
  }

  async function load(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error("Could not load " + url + " (" + response.status + ")");
    return prepare(await response.json());
  }

  // features: array-like of numbers (length nFeatures). Returns a Float64Array of class probabilities.
  function predictProba(forest, features) {
    if (features.length !== forest.nFeatures) {
      throw new Error("Expected " + forest.nFeatures + " features, got " + features.length);
    }
    const x = Float32Array.from(features);          // the model compares float32 values
    const { roots, feat, thr, right, mix, nClasses } = forest;
    const total = new Float64Array(nClasses);
    for (let t = 0; t < roots.length; t++) {
      let i = roots[t];
      while (feat[i] >= 0) i = x[feat[i]] <= thr[i] ? i + 1 : i + right[i];
      const r = right[i];
      if (r >= 0) total[r] += 1;
      else { const row = mix[-1 - r]; for (let c = 0; c < nClasses; c++) total[c] += row[c]; }
    }
    for (let c = 0; c < nClasses; c++) total[c] /= roots.length;
    return total;
  }

  // The best guess and its probability.
  function best(forest, probs) {
    let k = 0;
    for (let c = 1; c < probs.length; c++) if (probs[c] > probs[k]) k = c;
    return { label: forest.classes[k], confidence: probs[k], index: k };
  }

  return { prepare: prepare, load: load, predictProba: predictProba, best: best };
});
