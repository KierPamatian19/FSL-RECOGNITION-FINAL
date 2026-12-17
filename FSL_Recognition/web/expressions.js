/* Facial-expression display for the FSL web app.

   It watches the answers of /api/predict and shows which expressions reached the
   threshold (smile, raised eyebrows, ...). It builds its own small panel in the
   bottom-left corner, so it does not depend on how index.html is written.

   Install: put this file in the web folder (next to index.html) and add
       <script src="expressions.js"></script>
   just before </body> in index.html. */
(function () {
  "use strict";
  if (window.__fslExpressionsLoaded) { return; }
  window.__fslExpressionsLoaded = true;

  var panel = null, textLine = null, toggle = null, barsBox = null;
  var barsVisible = false;
  var rows = [];            // {fill, value} for each of the bars

  function build() {
    if (panel || !document.body) { return; }

    panel = document.createElement("div");
    panel.style.cssText =
      "position:fixed;left:12px;bottom:12px;z-index:9999;max-width:320px;" +
      "background:rgba(17,24,39,.92);color:#f9fafb;padding:10px 12px;border-radius:10px;" +
      "font:14px/1.35 system-ui,-apple-system,'Segoe UI',sans-serif;" +
      "box-shadow:0 4px 14px rgba(0,0,0,.35)";

    var title = document.createElement("div");
    title.textContent = "Facial expression";
    title.style.cssText = "font-size:12px;color:#9ca3af;margin-bottom:2px";

    textLine = document.createElement("div");
    textLine.textContent = "-";
    textLine.style.cssText = "font-size:16px;font-weight:700";

    toggle = document.createElement("button");
    toggle.type = "button";
    toggle.textContent = "Show all bars";
    toggle.style.cssText = "margin-top:8px;padding:3px 8px;font-size:12px;cursor:pointer";
    toggle.addEventListener("click", function () {
      barsVisible = !barsVisible;
      barsBox.style.display = barsVisible ? "block" : "none";
      toggle.textContent = barsVisible ? "Hide bars" : "Show all bars";
    });

    barsBox = document.createElement("div");
    barsBox.style.cssText = "display:none;margin-top:8px;max-height:45vh;overflow-y:auto";

    panel.appendChild(title);
    panel.appendChild(textLine);
    panel.appendChild(toggle);
    panel.appendChild(barsBox);
    document.body.appendChild(panel);
  }

  function buildRows(pairs, threshold) {
    barsBox.innerHTML = "";
    rows = [];
    for (var i = 0; i < pairs.length; i++) {
      var row = document.createElement("div");
      row.style.cssText = "display:flex;align-items:center;gap:6px;margin:2px 0;font-size:12px";

      var name = document.createElement("span");
      name.textContent = pairs[i][0];
      name.style.cssText = "width:125px;flex:none";

      var track = document.createElement("div");
      track.style.cssText =
        "position:relative;flex:1;height:8px;background:#374151;border-radius:4px;overflow:hidden";
      var fill = document.createElement("div");
      fill.style.cssText = "height:100%;width:0;background:#6b7280";
      var marker = document.createElement("div");      // the detection threshold
      marker.style.cssText =
        "position:absolute;top:0;bottom:0;width:1px;background:#f9fafb;left:" + threshold + "%";
      track.appendChild(fill);
      track.appendChild(marker);

      var value = document.createElement("span");
      value.textContent = "0%";
      value.style.cssText = "width:34px;flex:none;text-align:right";

      row.appendChild(name);
      row.appendChild(track);
      row.appendChild(value);
      barsBox.appendChild(row);
      rows.push({ fill: fill, value: value, name: name });
    }
  }

  function updateBars(pairs, threshold) {
    if (!pairs || !pairs.length) {
      for (var j = 0; j < rows.length; j++) { paint(rows[j], 0, threshold); }
      return;
    }
    if (rows.length !== pairs.length) { buildRows(pairs, threshold); }
    for (var i = 0; i < pairs.length; i++) { paint(rows[i], pairs[i][1], threshold); }
  }

  function paint(row, percent, threshold) {
    var active = percent >= threshold;
    row.fill.style.width = percent + "%";
    row.fill.style.background = active ? "#22c55e" : "#6b7280";
    row.value.textContent = percent + "%";
    row.name.style.color = active ? "#4ade80" : "#f9fafb";
  }

  function show(data) {
    build();
    if (!panel || !data || data.error) { return; }

    var list = data.expressions;                      // null when the face is off / not found
    var threshold = data.expression_threshold || 50;

    if (list) {
      textLine.textContent = list.length ? list.join(", ") : "None detected";
      textLine.style.color = list.length ? "#4ade80" : "#f9fafb";
    } else if (data.face_detected === false) {
      textLine.textContent = "No face detected";
      textLine.style.color = "#f9fafb";
    } else {
      textLine.textContent = "Face expressions are off";
      textLine.style.color = "#9ca3af";
    }
    updateBars(data.expression_scores, threshold);
  }

  // Watch the answers of /api/predict without changing what the page receives.
  var originalFetch = window.fetch;
  if (typeof originalFetch === "function") {
    window.fetch = function () {
      var promise = originalFetch.apply(this, arguments);
      try {
        var first = arguments[0];
        var url = typeof first === "string" ? first : (first && first.url) || "";
        if (url.indexOf("/api/predict") !== -1) {
          promise.then(function (response) {
            return response.clone().json();
          }).then(show).catch(function () { /* never disturb the page */ });
        }
      } catch (error) { /* ignore */ }
      return promise;
    };
  }
})();
