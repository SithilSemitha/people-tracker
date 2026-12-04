"""Local browser UI for face enrollment and recognized live tracks."""

from __future__ import annotations

import argparse
import base64
import os
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from operator_access import OperatorAccess

from main import confidence as parse_confidence, draw_frame, load_model, track_people, update_trails
from face_identity import EnrollmentStore, FaceRecognizer, IdentityEngine


ROOT = Path(__file__).resolve().parent
MAX_IMAGE_BYTES = 6 * 1024 * 1024
CAMERA_SLOTS = ("1", "2")


class FaceService:
    """Share one local face model safely between both camera streams."""

    def __init__(self):
        self.lock = Lock()
        self.recognizer = None

    def faces(self, frame):
        with self.lock:
            if self.recognizer is None:
                self.recognizer = FaceRecognizer()
            return self.recognizer.faces(frame)


class LiveTracker:
    def __init__(self, model_path: str, store: EnrollmentStore, threshold: float = 0.45,
                 interval: int = 3, required_matches: int = 3,
                 face_service: FaceService | None = None, detection_confidence: float = 0.55,
                 confirm_frames: int = 3, identity_hold_seconds: float = 15):
        self.model_path = model_path
        self.model = None
        self.lock = Lock()
        self.history = {}
        self.face_service = face_service or FaceService()
        self.identity = IdentityEngine(store, threshold, required_matches, interval,
                                       hold_seconds=identity_hold_seconds)
        self.store = store
        self.session_key = uuid4().hex
        self.owner_lock = Lock()
        self.owner = None
        self.owner_seen = 0.0
        self.observations = {}
        self.active_ids: set[int] = set()
        self.frame_number = 0
        self.force_face_check = False
        self.detection_confidence = detection_confidence
        self.confirm_frames = confirm_frames
        self.track_streaks: dict[int, int] = {}

    def reset(self) -> None:
        """Start a fresh tracker when the browser changes camera streams."""
        with self.lock:
            self.model = None
            self.history.clear()
            self.identity.reset()
            self.active_ids.clear()
            self.frame_number = 0
            self.force_face_check = False
            self.track_streaks.clear()
            self.session_key = uuid4().hex
            self.observations.clear()

    def request_recheck(self) -> None:
        with self.lock:
            self.force_face_check = True

    def process(self, frame):
        with self.lock:
            if self.model is None:
                self.model = load_model(self.model_path)
            candidates = track_people(self.model, frame, self.detection_confidence,
                                      tracker_path=str(ROOT / "office_tracker.yaml"))
            visible_ids = {d.track_id for d in candidates if d.track_id is not None}
            self.track_streaks = {
                track_id: self.track_streaks.get(track_id, 0) + 1
                for track_id in visible_ids
            }
            detections = [
                d for d in candidates
                if d.track_id is not None
                and self.track_streaks[d.track_id] >= self.confirm_frames
            ]
            self.frame_number += 1
            update_trails(self.history, detections, self.frame_number)
            self.active_ids = {d.track_id for d in detections if d.track_id is not None}
            faces = None
            if self.force_face_check or self.frame_number % self.identity.interval == 0:
                faces = self.face_service.faces(frame)
                self.force_face_check = False
            labels = self.identity.update(detections, faces)
            profiles = {p["id"]: p for p in self.store.people()}
            tracks, display_labels = [], {}
            self.observations = {k: v for k, v in self.observations.items() if k in labels}
            for track_id in sorted(self.active_ids):
                state = self.identity.tracks[track_id]
                profile = profiles.get(state.person_id) if track_id in labels else None
                if profile and not profile["enabled"]:
                    profile = None
                role = profile["role"] if profile else "unknown"
                evidence = state.evidence if profile else "unknown"
                name = profile["name"] if profile else "Unknown person"
                if profile and (track_id not in self.observations or
                                self.observations[track_id][0] != profile["id"]):
                    self.observations[track_id] = (profile["id"], uuid4().hex)
                tracks.append({"track_id": track_id, "person_id": profile["id"] if profile else None,
                               "name": name, "role": role, "evidence": evidence,
                               "observation_key": self.observations[track_id][1] if profile else None,
                               "visit_id": profile["visit_id"] if profile else None})
                if profile:
                    status = "face match" if evidence == "face_confirmed" else "tracked estimate"
                    role_label = role.title()
                    if role == "visitor" and not profile["visit_id"]:
                        role_label += " (no active visit)"
                    display_labels[track_id] = f"{status} | {role_label} | {name[:28]}"
            annotated = draw_frame(frame.copy(), detections, self.history, True, display_labels,
                                   {t["track_id"]: t["role"] for t in tracks})
            ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if not ok:
                raise RuntimeError("Could not encode the annotated video frame")
            return encoded.tobytes(), tracks, len(detections)

    def remove_person(self, person_id: int) -> None:
        with self.lock:
            for state in self.identity.tracks.values():
                if state.person_id == person_id or state.candidate == person_id:
                    state.person_id = state.candidate = None
                    state.streak = 0


def create_app(data_dir: Path | None = None, model_path: str = "yolo11n.pt",
               threshold: float = 0.45, interval: int = 3,
               required_matches: int = 3, detection_confidence: float = 0.55,
               confirm_frames: int = 3, identity_hold_seconds: float = 15) -> Flask:
    if (not 0 < detection_confidence <= 1 or not 0 < threshold <= 1 or interval < 1
            or required_matches < 1 or confirm_frames < 1 or not 0 <= identity_hold_seconds <= 60):
        raise ValueError("Invalid confidence, recognition, confirmation or identity hold setting.")
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES
    allowed_hosts = {"127.0.0.1", "localhost"}
    allowed_hosts.update(host.strip() for host in os.environ.get(
        "CAMERA_TRACKING_ALLOWED_HOSTS", "").split(",") if host.strip())
    username = os.environ.get("CAMERA_TRACKING_USERNAME", "operator")
    password_hash = os.environ.get("CAMERA_TRACKING_PASSWORD_HASH", "")
    access = OperatorAccess(username, password_hash)
    storage = Path(data_dir) if data_dir is not None else ROOT / "data"
    store = EnrollmentStore(storage)
    face_service = FaceService()
    trackers = {slot: LiveTracker(model_path, store, threshold, interval,
                                  required_matches, face_service, detection_confidence,
                                  confirm_frames, identity_hold_seconds) for slot in CAMERA_SLOTS}
    if store.has_legacy():
        try:
            store.migrate_legacy(face_service)
        except (RuntimeError, cv2.error):
            pass  # Gallery stays usable; no unverified embedding is invented.
    app.extensions["live_tracker"] = trackers["1"]  # Existing single-camera callers.
    app.extensions["live_trackers"] = trackers
    app.extensions["enrollment_store"] = store

    def selected_tracker():
        slot = request.args.get("camera", "1")
        return trackers.get(slot)

    @app.before_request
    def local_requests_only():
        if request.host.split(":")[0] not in allowed_hosts:
            return jsonify(error="This host is not allowed for this app."), 403
        local = (request.host.split(":")[0] in {"127.0.0.1", "localhost"}
                 and request.remote_addr in {"127.0.0.1", "::1"})
        if not password_hash and not local:
            return jsonify(error="Set CAMERA_TRACKING_PASSWORD_HASH on the server before network access."), 503
        if not local and not request.is_secure:
            return jsonify(error="HTTPS is required for network access."), 400
        if password_hash:
            status = access.verify(request.authorization, request.remote_addr)
            if status == 429:
                response = jsonify(error="Too many sign-in attempts. Try again in one minute.")
                response.status_code = 429
                response.headers["Retry-After"] = "60"
                return response
            if status != 200:
                response = jsonify(error="Operator sign-in required.")
                response.status_code = 401
                response.headers["WWW-Authenticate"] = 'Basic realm="Office tracking", charset="UTF-8"'
                return response
        origin = request.headers.get("Origin")
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and origin:
            if origin.rstrip("/") != request.host_url.rstrip("/"):
                return jsonify(error="Request origin is not this local app."), 403

    @app.after_request
    def no_browser_cache(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/people")
    def list_people():
        return jsonify(store.people())

    @app.get("/api/sightings")
    def sightings():
        return jsonify(store.recent_sightings())

    @app.patch("/api/people/<int:person_id>")
    def update_person(person_id):
        profile = store.profile(person_id)
        if profile is None:
            return jsonify(error="Person not found."), 404
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="Send a JSON object."), 400
        try:
            store.update_person(person_id, role=data.get("role", profile["role"]),
                                reference=data.get("reference", profile["reference"]),
                                enabled=data.get("enabled", profile["enabled"]))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except KeyError:
            return jsonify(error="Person not found."), 404
        for tracker in trackers.values():
            tracker.remove_person(person_id)
        return jsonify(store.profile(person_id))

    @app.post("/api/people/<int:person_id>/visit")
    def visit(person_id):
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="Send check_in or check_out as the action."), 400
        try:
            if data.get("action") == "check_in":
                store.check_in(person_id, data.get("hours", 12))
            elif data.get("action") == "check_out":
                store.check_out(person_id)
            else:
                raise ValueError("Choose check_in or check_out.")
        except KeyError:
            return jsonify(error="Person not found."), 404
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(store.profile(person_id))

    @app.post("/api/people")
    def add_person():
        person_id = request.form.get("person_id", type=int)
        name = request.form.get("name", "").strip()
        role = request.form.get("role", "unclassified")
        reference = request.form.get("reference", "").strip()
        if role not in {"employee", "visitor", "unclassified"} or len(reference) > 80:
            return jsonify(error="Choose a valid role and reference (maximum 80 characters)."), 400
        if person_id is None and (not name or len(name) > 80):
            return jsonify(error="Enter a name of 1 to 80 characters."), 400
        if person_id is not None and store.gallery_image(person_id) is None:
            return jsonify(error="Saved person not found."), 404
        upload = request.files.get("image")
        if upload is None:
            return jsonify(error="Choose or capture an image first."), 400
        raw = upload.read(MAX_IMAGE_BYTES + 1)
        if not raw:
            return jsonify(error="The selected image is empty."), 400
        if len(raw) > MAX_IMAGE_BYTES:
            return jsonify(error="Image is too large (maximum 6 MB)."), 413
        try:
            picture = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            picture = None
        if picture is None:
            return jsonify(error="The uploaded file is not a readable image."), 400
        if max(picture.shape[:2]) > 1200:
            factor = 1200 / max(picture.shape[:2])
            picture = cv2.resize(picture, (round(picture.shape[1] * factor),
                                           round(picture.shape[0] * factor)))
        try:
            faces = face_service.faces(picture)
            if len(faces) != 1:
                return jsonify(error="Capture exactly one clear, usable face in the image."), 400
            person_id = store.enroll(name, picture, faces[0].embedding, person_id, role, reference)
            for tracker in trackers.values():
                tracker.request_recheck()
        except (RuntimeError, cv2.error) as exc:
            return jsonify(error=str(exc)), 500
        return jsonify(next(p for p in store.people() if p["id"] == person_id)), 201

    @app.get("/api/people/<int:person_id>/image")
    def person_image(person_id: int):
        filename = store.gallery_image(person_id)
        if filename is None:
            return jsonify(error="Person not found."), 404
        return send_from_directory(store.images, filename, mimetype="image/jpeg")

    @app.delete("/api/people/<int:person_id>")
    def delete_person(person_id: int):
        if not store.delete(person_id):
            return jsonify(error="Person not found."), 404
        for tracker in trackers.values():
            tracker.remove_person(person_id)
        return jsonify(ok=True)

    @app.post("/api/frame")
    def process_frame():
        tracker = selected_tracker()
        if tracker is None:
            return jsonify(error="Choose camera 1 or 2."), 400
        raw = request.get_data()
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            return jsonify(error="Send a JPEG frame smaller than 6 MB."), 400
        try:
            frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            frame = None
        if frame is None:
            return jsonify(error="Could not read the camera frame."), 400
        if max(frame.shape[:2]) > 1280:
            height, width = frame.shape[:2]
            scale = 1280 / max(height, width)
            frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
        try:
            with tracker.owner_lock:
                if not tracker.owner or request.headers.get("X-Camera-Session") != tracker.owner:
                    return jsonify(error="Start this camera first. Its session may have expired."), 409
                tracker.owner_seen = monotonic()
                encoded, tracks, count = tracker.process(frame)
                tracker.owner_seen = monotonic()
                store.record_sightings(request.args.get("camera", "1"), tracker.session_key, tracks)
        except RuntimeError as exc:
            return jsonify(error=str(exc)), 500
        return jsonify(frame="data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii"),
                       tracks=tracks, count=count)

    @app.post("/api/reset")
    def reset_tracking():
        tracker = selected_tracker()
        if tracker is None:
            return jsonify(error="Choose camera 1 or 2."), 400
        with tracker.owner_lock:
            if (tracker.owner and request.headers.get("X-Camera-Session") != tracker.owner
                    and monotonic()-tracker.owner_seen < 30):
                return jsonify(error="This camera slot is in use by another browser. Stop it there first."), 409
            tracker.reset()
            tracker.owner = uuid4().hex
            tracker.owner_seen = monotonic()
            return jsonify(ok=True, session=tracker.owner)

    @app.post("/api/stop")
    def stop_tracking():
        tracker = selected_tracker()
        if tracker is None:
            return jsonify(error="Choose camera 1 or 2."), 400
        with tracker.owner_lock:
            if request.headers.get("X-Camera-Session") != tracker.owner or not tracker.owner:
                return jsonify(error="This camera belongs to another session."), 409
            tracker.reset()
            tracker.owner = None
        return jsonify(ok=True)

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="Image is too large (maximum 6 MB)."), 413

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11n.pt", help="Local YOLO detection weights")
    parser.add_argument("--port", type=int, default=5000, help="Local web port (default: 5000)")
    parser.add_argument("--confidence", type=parse_confidence, default=0.55,
                        help="Minimum person detection confidence (default: 0.55)")
    parser.add_argument("--confirm-frames", type=int, default=3,
                        help="Consecutive tracked frames before showing a person (default: 3)")
    parser.add_argument("--recognition-threshold", type=float, default=0.45)
    parser.add_argument("--recognition-interval", type=int, default=3)
    parser.add_argument("--required-matches", type=int, default=3)
    args = parser.parse_args()
    if (not 0 < args.recognition_threshold <= 1 or args.recognition_interval < 1
            or args.required_matches < 1 or args.confirm_frames < 1):
        parser.error("Recognition threshold must be in (0,1], interval, matches and confirm frames must be positive")
    create_app(model_path=args.model, threshold=args.recognition_threshold,
               interval=args.recognition_interval, required_matches=args.required_matches,
               detection_confidence=args.confidence, confirm_frames=args.confirm_frames).run(host="127.0.0.1", port=args.port,
                                              debug=False, use_reloader=False)
