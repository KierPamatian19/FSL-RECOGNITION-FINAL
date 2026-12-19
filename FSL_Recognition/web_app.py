"""Web front-end server for the FSL Recognition project.

Run from the project root (the folder that contains src/ and ui/):
    pip install flask
    python web_app.py            ->  this computer only: http://127.0.0.1:5000
    python web_app.py --phone    ->  phones on the same Wi-Fi can open it too (needs: pip install cryptography)

Live recognition: the browser sends one mirrored JPEG frame at a time to /api/predict. The frame is
decoded in memory, run through the SAME functions used for training (hand/face detection and
extract_full_features), and thrown away. The answer also holds the hand skeleton (so the page can
draw it) and the facial expressions that reached the threshold. Nothing is written to disk except
the consent log.

Admin tools (record data, train, evaluate, compare features) are protected by a password that only
the admin knows. Set it in ONE of these ways before starting the server:
    PowerShell:   $env:FSL_ADMIN_PASSWORD = "choose-a-password"
    or put the password on the first line of a file named admin_password.txt in the project root
Without a password the admin tools stay locked.
"""

import argparse
import hmac
import inspect
import json
import os
import secrets
import socket
import sys
import threading
import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, request, send_from_directory
from pathlib import Path
import sys

_PKG_DIR = str(Path(__file__).resolve().parent)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)
from src import config
from src.collect_data import CollectionError, Collector
from src.expressions import (EXPRESSION_THRESHOLD, detect_expressions, expression_scores,
                             face_present)
from src.face_detection import FACE_BLENDSHAPE_NAMES, FaceDetectionError
from src.feature_extraction import FEATURE_VIEWS, extract_full_features
from src.hand_detection import HandDetectionError
from src.main import RecognitionPipeline
from src.train import ModelError
from ui.logic import (BackgroundTask, run_comparison_job, run_evaluation_job, run_training_job,
                      start_data_collection)

CONSENT_VERSION = "2026-12-v1"          # keep equal to CONSENT_VERSION in web/index.html
CONSENT_LOG = config.RESULTS_DIR / "consent_log.jsonl"
PIPELINE_ERRORS = (ModelError, HandDetectionError, FaceDetectionError, CollectionError, ValueError)

# ---- where the web page lives -------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
WEB_DIR = _HERE / "web" if (_HERE / "web" / "index.html").is_file() else _HERE
STATIC_SUFFIXES = {".html", ".js", ".css", ".png", ".jpg", ".jpeg", ".svg", ".ico", ".webmanifest"}

# Only the files above are ever served, so .py files, the password file, models and data stay private.
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024      # a camera frame is far smaller than this

_lock = threading.Lock()                 # the detectors and the smoothing history are not thread-safe
_engine = None
_collector = None                        # the recording session started by the admin (if any)

# ---- admin ---------------------------------------------------------------------------------------
ADMIN_COOKIE = "fsl_admin"
ADMIN_SESSION_SECONDS = 2 * 60 * 60
MAX_FAILED_LOGINS = 5
LOCKOUT_SECONDS = 10 * 60
_admin_sessions = {}                     # token -> expiry time
_failed_logins = {}                      # ip -> times of recent wrong passwords

TASKS = {"train": "Training", "evaluate": "Evaluation", "compare": "Feature comparison"}
_task = None                             # the BackgroundTask that is running now
_task_result = None                      # what the last finished task reported
_task_lock = threading.Lock()


def admin_password() -> str:
    """The admin password, from FSL_ADMIN_PASSWORD or the first line of admin_password.txt."""
    value = os.environ.get("FSL_ADMIN_PASSWORD", "").strip()
    if value:
        return value
    path = config.PROJECT_ROOT / "admin_password.txt"
    if path.is_file():
        try:
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            return lines[0].strip() if lines else ""
        except OSError:
            return ""
    return ""


def is_admin() -> bool:
    token = request.cookies.get(ADMIN_COOKIE, "")
    expires = _admin_sessions.get(token)
    if not expires:
        return False
    if expires < time.time():
        _admin_sessions.pop(token, None)
        return False
    return True


def admin_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not is_admin():
            return jsonify(error="Admin login required. Please contact the admin for the password."), 401
        return view(*args, **kwargs)
    return wrapper


def login_is_safe() -> bool:
    """The password is only accepted over https, or from the computer that runs the server."""
    return request.is_secure or request.remote_addr in ("127.0.0.1", "::1")


def locked_out(ip: str) -> bool:
    now = time.time()
    recent = [t for t in _failed_logins.get(ip, []) if now - t < LOCKOUT_SECONDS]
    _failed_logins[ip] = recent
    return len(recent) >= MAX_FAILED_LOGINS


# ---- the detectors and the model ------------------------------------------------------------------
class Engine:
    """The detectors, and the predictor when a trained model exists."""

    def __init__(self, hand_detector, face_detector, predictor, model_message, face_message):
        self.hand_detector = hand_detector
        self.face_detector = face_detector
        self.predictor = predictor              # None until a model has been trained
        self.model_message = model_message
        self.face_message = face_message

    def close(self) -> None:
        for detector in (self.hand_detector, self.face_detector):
            close = getattr(detector, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:               # noqa: BLE001  (closing must never break a reload)
                    pass


def make_hand_detector():
    """Build the hand detector without needing a trained model."""
    import src.hand_detection as hand_module
    for name in ("HandDetector", "HandLandmarkDetector", "HandLandmarker"):
        cls = getattr(hand_module, name, None)
        if inspect.isclass(cls):
            return cls()
    for cls in vars(hand_module).values():
        if (inspect.isclass(cls) and cls.__module__ == hand_module.__name__
                and callable(getattr(cls, "detect", None))):
            return cls()
    raise HandDetectionError("Could not find the hand detector class in src/hand_detection.py.")


def build_engine() -> Engine:
    predictor = face_detector = None
    model_message = face_message = None
    try:
        pipeline = RecognitionPipeline()
        hand_detector = pipeline.detector
        face_detector = pipeline.face_detector
        predictor = pipeline.predictor
    except ModelError as error:                 # no trained model yet: detection works, recognition does not
        model_message = str(error)
        hand_detector = make_hand_detector()
    if face_detector is None:                   # a hands-only model does not start one, but expressions need it
        try:
            from src.face_detection import FaceDetector
            face_detector = FaceDetector()
        except (FaceDetectionError, OSError, ValueError, ImportError) as error:
            face_message = str(error)
    return Engine(hand_detector, face_detector, predictor, model_message, face_message)


def get_engine() -> Engine:
    """Create the engine on first use. The caller must hold _lock."""
    global _engine
    if _engine is None:
        _engine = build_engine()
    return _engine


def reset_engine() -> None:
    """Forget the loaded model (after training) so the next frame loads the new one."""
    global _engine
    with _lock:
        old, _engine = _engine, None
    if old is not None:
        old.close()


# ---- the hand skeleton for the page ---------------------------------------------------------------
_skeleton_warned = False


def _to_points(value):
    """21 [x, y] pairs from an array / list of landmarks, or None if it does not look like that."""
    if value is None:
        return None
    value = getattr(value, "landmark", value)              # a MediaPipe landmark list
    try:
        items = list(value)
    except TypeError:
        return None
    if len(items) != 21:
        return None
    points = []
    for item in items:
        try:
            if hasattr(item, "x") and hasattr(item, "y"):
                x, y = float(item.x), float(item.y)
            else:
                x, y = float(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError, KeyError):
            return None
        if not (-0.25 <= x <= 1.25 and -0.25 <= y <= 1.25):
            return None
        points.append([round(x, 4), round(y, 4)])
    return points


def hand_payload(hands) -> list:
    """What the page needs to draw the skeleton: [{"label": ..., "points": [[x, y] * 21]}]."""
    global _skeleton_warned
    result = []
    try:
        source = getattr(hands, "hands", hands)
        if source is None:
            return result
        items = list(source)
        for hand in items:
            getter = hand.get if isinstance(hand, dict) else (lambda name, h=hand: getattr(h, name, None))
            points = None
            for name in ("landmarks", "image_landmarks", "norm_landmarks", "normalized_landmarks",
                         "points", "landmark"):
                points = _to_points(getter(name))
                if points:
                    break
            if points is None:
                points = _to_points(hand)
            if points is None:
                continue
            label = getter("label") or getter("handedness") or getter("side")
            result.append({"label": label if isinstance(label, str) else None, "points": points})
        if items and not result and not _skeleton_warned:
            _skeleton_warned = True
            print("[web] Hands were found but their landmarks could not be read for the skeleton. "
                  f"Hand object type: {type(items[0]).__name__}; attributes: "
                  f"{[n for n in dir(items[0]) if not n.startswith('_')]}", file=sys.stderr)
    except Exception as error:                  # noqa: BLE001  (the skeleton must never break recognition)
        if not _skeleton_warned:
            _skeleton_warned = True
            print(f"[web] Skeleton skipped: {type(error).__name__}: {error}", file=sys.stderr)
    return result


def _number(value):
    return None if value is None else float(value)


# ---- recording (admin) ----------------------------------------------------------------------------
def collector_status():
    """The recording state shown on the page. The caller must hold _lock."""
    collector = _collector
    if collector is None:
        return None
    session = collector.session
    now = time.monotonic()
    if collector.state == Collector.COUNTDOWN:
        state = "countdown"
    elif collector.state == Collector.RECORDING:
        state = "recording"
    else:
        state = "idle"
    return {
        "state": state,
        "seconds_left": round(float(collector.seconds_left(now)), 1) if state == "countdown" else None,
        "take_samples": int(session.take_sample_count),
        "max_take_samples": int(collector.max_take_samples),
        "current_class": session.current_class,
        "class_total": int(session.class_total(session.current_class)),
        "saved_total": int(session.session_saved_total),
        "participant": session.participant_id,
        "session": session.session_id,
        "message": str(collector.message or ""),
    }


# ---- pages ----------------------------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/<path:name>")
def static_files(name):
    if Path(name).suffix.lower() not in STATIC_SUFFIXES:
        abort(404)
    return send_from_directory(WEB_DIR, name)


@app.after_request
def add_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


# ---- public API -----------------------------------------------------------------------------------
@app.get("/api/status")
def status():
    try:
        with _lock:
            engine = get_engine()
    except PIPELINE_ERRORS as error:
        return jsonify(ready=False, error=str(error)), 503
    predictor = engine.predictor
    return jsonify(
        ready=True,
        has_model=predictor is not None,
        model_message=engine.model_message,
        classes=list(predictor.class_names) if predictor is not None else list(config.CLASS_NAMES),
        needs_face=bool(predictor.needs_face) if predictor is not None else False,
        face_available=engine.face_detector is not None,
        face_message=engine.face_message,
        threshold=float(config.CONFIDENCE_THRESHOLD),
        admin_enabled=bool(admin_password()),
        admin=is_admin(),
        record_face=bool(getattr(config, "RECORD_FACE", True)),
        feature_views=list(FEATURE_VIEWS),
        default_view=getattr(config, "DEFAULT_FEATURE_VIEW", "hands"),
    )


@app.post("/api/consent")
def consent():
    """Keep an electronic record of the choice. It holds no name, IP address or image."""
    data = request.get_json(silent=True) or {}
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": str(data.get("version", "")),
        "action": "withdraw" if data.get("action") == "withdraw" else "grant",
        "hands": bool(data.get("hands")),
        "face": bool(data.get("face")),
    }
    CONSENT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with CONSENT_LOG.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
    with _lock:
        if _engine is not None and _engine.predictor is not None:
            _engine.predictor.reset()   # a new person starts with no smoothing history
    return jsonify(ok=True)


@app.post("/api/predict")
def predict():
    use_face = request.args.get("face") == "1"          # the participant's face choice
    wants_record = request.args.get("record") == "1" and is_admin()
    frame = cv2.imdecode(np.frombuffer(request.get_data(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(error="The frame could not be read."), 400
    try:
        with _lock:
            engine = get_engine()
            recording = wants_record and _collector is not None
            record_face = bool(getattr(config, "RECORD_FACE", True))
            hands = engine.hand_detector.detect(frame)
            face = None
            # The face detector never runs without the participant's choice (or, for the admin's
            # recording session, the consent that was confirmed before the session started).
            if engine.face_detector is not None and (use_face or (recording and record_face)):
                face = engine.face_detector.detect(frame)
            features = extract_full_features(hands, face)
            prediction = (engine.predictor.predict_features(features)
                          if engine.predictor is not None else None)
            record = None
            if recording:
                _collector.process_frame(features, time.monotonic())
                record = collector_status()
            skeleton = hand_payload(hands)
            face_ready = engine.face_detector is not None
    except PIPELINE_ERRORS as error:
        return jsonify(error=str(error)), 503

    hand_present = bool(float(features[0]) >= 0.5 or float(features[1]) >= 0.5)

    # The face is checked on its own, so expressions work even when no hand is visible.
    face_found = None             # None = the participant did not allow the face
    expressions = None            # None = not available
    expression_percent = None     # one [name, percent] pair per bar, in a fixed order
    if use_face:
        face_found = face_present(features)
        if face_found:
            scores = expression_scores(features)
            if scores is not None:
                expressions = detect_expressions(scores)
                expression_percent = [[name, int(round(score * 100))]
                                      for name, score in zip(FACE_BLENDSHAPE_NAMES, scores)]

    if prediction is None:        # no trained model yet
        label = best_guess = confidence = None
        state = "no_model"
        threshold = float(config.CONFIDENCE_THRESHOLD)
    else:
        label, best_guess = prediction.label, prediction.best_guess
        confidence, state = _number(prediction.confidence), prediction.status
        threshold = _number(prediction.threshold)

    return jsonify(
        label=label,
        status=state,
        confidence=confidence,
        best_guess=best_guess,
        threshold=threshold,
        hand_present=hand_present,
        hands=skeleton,
        face_available=face_ready,
        face_detected=face_found,
        expressions=expressions,
        expression_scores=expression_percent,
        expression_threshold=int(round(EXPRESSION_THRESHOLD * 100)),
        record=record,
    )


# ---- admin API ------------------------------------------------------------------------------------
@app.post("/api/admin/login")
def admin_login():
    password = admin_password()
    if not password:
        return jsonify(error="Admin access is not set up on this server. Please contact the admin."), 503
    if not login_is_safe():
        return jsonify(error="For safety, the admin login only works over https or on the computer "
                             "that runs the server."), 403
    ip = request.remote_addr or "?"
    if locked_out(ip):
        return jsonify(error="Too many wrong passwords. Please wait 10 minutes, or contact the admin."), 429
    data = request.get_json(silent=True) or {}
    given = str(data.get("password", ""))
    if not hmac.compare_digest(given.encode("utf-8"), password.encode("utf-8")):
        _failed_logins.setdefault(ip, []).append(time.time())
        return jsonify(error="Wrong password. Please contact the admin."), 401
    now = time.time()
    for token in [t for t, expires in _admin_sessions.items() if expires < now]:
        _admin_sessions.pop(token, None)
    token = secrets.token_urlsafe(32)
    _admin_sessions[token] = now + ADMIN_SESSION_SECONDS
    _failed_logins.pop(ip, None)
    response = jsonify(ok=True)
    response.set_cookie(ADMIN_COOKIE, token, max_age=ADMIN_SESSION_SECONDS, httponly=True,
                        samesite="Strict", secure=request.is_secure)
    return response


@app.post("/api/admin/logout")
def admin_logout():
    _admin_sessions.pop(request.cookies.get(ADMIN_COOKIE, ""), None)
    response = jsonify(ok=True)
    response.delete_cookie(ADMIN_COOKIE)
    return response


@app.post("/api/admin/record/session")
@admin_required
def record_session():
    global _collector
    data = request.get_json(silent=True) or {}
    if not data.get("consent"):
        return jsonify(error="Confirm the participant's consent first."), 400
    with _lock:
        if _collector is not None:
            return jsonify(error="A recording session is already running. End it first."), 409
        try:
            _collector = start_data_collection(str(data.get("participant_id", "")))
        except CollectionError as error:
            return jsonify(error=str(error)), 400
        return jsonify(ok=True, classes=list(_collector.session.class_names), record=collector_status())


@app.post("/api/admin/record/take")
@admin_required
def record_take():
    data = request.get_json(silent=True) or {}
    with _lock:
        collector = _collector
        if collector is None:
            return jsonify(error="Start a recording session first."), 400
        if collector.state == Collector.IDLE:          # the sign can only change between takes
            names = list(collector.session.class_names)
            name = str(data.get("class_name", ""))
            if name not in names:
                return jsonify(error="Choose a sign from the list."), 400
            collector.change_class(index=names.index(name))
        collector.toggle_recording(time.monotonic())
        return jsonify(ok=True, record=collector_status())


@app.post("/api/admin/record/undo")
@admin_required
def record_undo():
    with _lock:
        if _collector is None:
            return jsonify(error="Start a recording session first."), 400
        _collector.undo()
        return jsonify(ok=True, record=collector_status())


@app.post("/api/admin/record/stop")
@admin_required
def record_stop():
    global _collector
    with _lock:
        if _collector is None:
            return jsonify(ok=True, record=None)
        _collector.stop_recording()                    # never lose a take in progress
        summary = collector_status()
        _collector = None
        return jsonify(ok=True, record=summary)


def poll_task() -> None:
    """Collect the result of the background task when it has finished."""
    global _task, _task_result
    with _task_lock:
        if _task is None:
            return
        result = _task.poll()
        if result is None:
            return
        name = _task.name
        _task_result = {"name": name, "success": bool(result.success), "message": str(result.message),
                        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if getattr(result, "details", None):
            print(result.details, file=sys.stderr)
        _task = None
    if name == TASKS["train"] and result.success:
        reset_engine()                                  # the new model is used from the next frame on


@app.get("/api/admin/task")
@admin_required
def task_status():
    poll_task()
    with _task_lock:
        running = _task.name if _task is not None else None
        return jsonify(running=running, result=_task_result)


@app.post("/api/admin/task/<kind>")
@admin_required
def start_task(kind):
    global _task, _task_result
    if kind not in TASKS:
        abort(404)
    poll_task()
    data = request.get_json(silent=True) or {}
    if kind == "train":
        view = str(data.get("view", getattr(config, "DEFAULT_FEATURE_VIEW", "hands")))
        if view not in list(FEATURE_VIEWS):
            return jsonify(error="Unknown feature set."), 400

        def function():
            return run_training_job(view)
    elif kind == "evaluate":
        if not config.MODEL_PATH.is_file():
            return jsonify(error="There is no trained model yet. Train one first."), 400
        function = run_evaluation_job
    else:
        function = run_comparison_job
    with _task_lock:
        if _task is not None:
            return jsonify(error="Another task is still running."), 409
        _task = BackgroundTask(TASKS[kind], function)
        _task_result = None
        _task.start()
    return jsonify(ok=True, name=TASKS[kind])


# ---- starting the server --------------------------------------------------------------------------
def lan_address():
    """This computer's address on the local network (what a phone types), or None."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))     # nothing is sent: this only shows which network card is used
            return probe.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return None


def main() -> None:
    parser = argparse.ArgumentParser(description="FSL Recognition web app")
    parser.add_argument("--phone", action="store_true",
                        help="also let phones on the same Wi-Fi open the app (https, on --phone-port)")
    parser.add_argument("--no-https", action="store_true",
                        help="with --phone: plain http for phones (the admin login is then refused on phones)")
    parser.add_argument("--port", type=int, default=5000, help="port for this computer (default 5000)")
    parser.add_argument("--phone-port", type=int, default=5443, help="port for phones (default 5443)")
    args = parser.parse_args()

    if admin_password():
        print("Admin tools: password found (training and recording are available after login).")
    else:
        print("Admin tools: NO password set, so they stay locked. Set FSL_ADMIN_PASSWORD or create "
              "admin_password.txt (see the top of web_app.py).")

    if not args.phone:
        # 127.0.0.1 keeps the server on this computer only.
        print(f"Open http://127.0.0.1:{args.port} on this computer.")
        app.run(host="127.0.0.1", port=args.port, threaded=True)
        return

    from werkzeug.serving import make_server

    ssl_context, scheme = None, "http"
    if not args.no_https:
        try:
            import cryptography  # noqa: F401  (needed for the temporary certificate)
        except ImportError:
            print("Phone mode needs one more package. Run:  pip install cryptography")
            return
        ssl_context, scheme = "adhoc", "https"

    # Two doors into the same app: plain http for this computer (no warning, camera allowed on
    # localhost) and, for phones, https on the Wi-Fi address (the camera needs https there).
    local = make_server("127.0.0.1", args.port, app, threaded=True)
    threading.Thread(target=local.serve_forever, daemon=True).start()
    phone = make_server("0.0.0.0", args.phone_port, app, threaded=True, ssl_context=ssl_context)

    address = lan_address()
    print("PHONE MODE: anyone on the same Wi-Fi can open the phone address, so use a network you trust.")
    print(f"On this computer (no warning):  http://127.0.0.1:{args.port}")
    if address:
        print(f"On your phone (same Wi-Fi):     {scheme}://{address}:{args.phone_port}")
    else:
        print("Could not find this computer's Wi-Fi address. Run  ipconfig  and look for IPv4 Address.")
    if scheme == "https":
        print("The phone will warn that the connection is not private (the certificate was made on this "
              "computer). Tap Advanced / Show Details, then Proceed / Visit this website.")
    try:
        phone.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()