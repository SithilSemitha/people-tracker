"""Local face enrollment, matching, and conservative track identity state."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from time import monotonic

import cv2
import numpy as np
from office_records import OfficeRecords, ROLES, utc_now


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
YUNET = MODEL_DIR / "face_detection_yunet_2026may.onnx"
SFACE = MODEL_DIR / "face_recognition_sface_2021dec.onnx"


@dataclass(frozen=True)
class Face:
    bounds: tuple[int, int, int, int]
    embedding: np.ndarray


class FaceRecognizer:
    def __init__(self, detector_path: Path = YUNET, recognizer_path: Path = SFACE,
                 min_face: int = 48):
        if not detector_path.is_file() or not recognizer_path.is_file():
            raise RuntimeError("Face models missing. Run: python download_models.py")
        self.detector = cv2.FaceDetectorYN.create(str(detector_path), "", (320, 320),
                                                   score_threshold=0.85)
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        self.min_face = min_face

    def faces(self, frame) -> list[Face]:
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, found = self.detector.detect(frame)
        result = []
        for item in found if found is not None else []:
            x, y, w, h = item[:4]
            if min(w, h) < self.min_face or x < 0 or y < 0 or x + w > width or y + h > height:
                continue
            try:
                aligned = self.recognizer.alignCrop(frame, item)
                vector = self.recognizer.feature(aligned).astype(np.float32).reshape(-1)
                norm = np.linalg.norm(vector)
                if norm < 1e-8 or not np.isfinite(vector).all():
                    continue
                result.append(Face((round(x), round(y), round(x + w), round(y + h)),
                                   vector / norm))
            except cv2.error:
                continue
        return result


class EnrollmentStore(OfficeRecords):
    """Images and normalized vectors live only under the chosen local directory."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.images = self.directory / "images"
        self.images.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "people.sqlite3"
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS people (id INTEGER PRIMARY KEY, "
                       "name TEXT NOT NULL, image_file TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS samples (id INTEGER PRIMARY KEY, "
                       "person_id INTEGER NOT NULL, image_file TEXT NOT NULL, "
                       "embedding BLOB NOT NULL, FOREIGN KEY(person_id) REFERENCES people(id))")
            self.upgrade_schema(db)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=15)
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def people(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT p.id,p.name,p.image_file,COUNT(s.id),p.role,p.reference,p.enabled, "
                              "(SELECT id FROM visits v WHERE v.person_id=p.id AND v.checked_out IS NULL "
                              "AND v.expires_at>? ORDER BY id DESC LIMIT 1), "
                              "(SELECT expires_at FROM visits v WHERE v.person_id=p.id AND v.checked_out IS NULL "
                              "AND v.expires_at>? ORDER BY id DESC LIMIT 1) FROM people p "
                              "LEFT JOIN samples s ON s.person_id=p.id "
                              "GROUP BY p.id ORDER BY p.id DESC", (utc_now(), utc_now())).fetchall()
        return [{"id": i, "name": n, "image_url": f"/api/people/{i}/image",
                 "samples": count, "role": role, "reference": reference, "enabled": bool(enabled),
                 "visit_id": visit_id, "visit_expires_at": expires}
                for i, n, _, count, role, reference, enabled, visit_id, expires in rows]

    def gallery_image(self, person_id: int) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT image_file FROM people WHERE id=?", (person_id,)).fetchone()
        return row[0] if row else None

    def migrate_legacy(self, recognizer: FaceRecognizer) -> None:
        """Index existing intentionally saved gallery photos when they have one usable face."""
        with self.connect() as db:
            pending = db.execute("SELECT p.id,p.image_file FROM people p "
                                 "WHERE NOT EXISTS (SELECT 1 FROM samples s WHERE s.person_id=p.id)").fetchall()
        for person_id, filename in pending:
            image = cv2.imread(str(self.images / filename))
            if image is None:
                continue
            try:
                faces = recognizer.faces(image)
            except cv2.error:
                continue
            if len(faces) == 1:
                with self.connect() as db:
                    db.execute("INSERT INTO samples(person_id,image_file,embedding) VALUES (?,?,?)",
                               (person_id, filename, faces[0].embedding.astype(np.float32).tobytes()))

    def has_legacy(self) -> bool:
        with self.connect() as db:
            row = db.execute("SELECT 1 FROM people p WHERE NOT EXISTS "
                             "(SELECT 1 FROM samples s WHERE s.person_id=p.id) LIMIT 1").fetchone()
        return row is not None

    def enroll(self, name: str, frame, embedding: np.ndarray, person_id: int | None = None,
               role: str = "unclassified", reference: str = "") -> int:
        if role not in ROLES or not isinstance(reference, str) or len(reference) > 80:
            raise ValueError("Invalid role or reference.")
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(vector)
        if not len(vector) or not np.isfinite(vector).all() or norm < 1e-8:
            raise ValueError("Invalid face embedding")
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("Could not encode enrollment image")
        filename = f"{uuid4().hex}.jpg"
        path = self.images / filename
        path.write_bytes(jpeg.tobytes())
        try:
            with self.connect() as db:
                if person_id is None:
                    cursor = db.execute("INSERT INTO people(name,image_file,role,reference) VALUES (?,?,?,?)",
                                        (name, filename, role, reference.strip()))
                    person_id = cursor.lastrowid
                else:
                    if db.execute("SELECT 1 FROM people WHERE id=?", (person_id,)).fetchone() is None:
                        raise KeyError(person_id)
                db.execute("INSERT INTO samples(person_id,image_file,embedding) VALUES (?,?,?)",
                           (person_id, filename, (vector / norm).tobytes()))
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return person_id

    def embeddings(self) -> dict[int, tuple[str, list[np.ndarray]]]:
        with self.connect() as db:
            rows = db.execute("SELECT p.id,p.name,s.embedding FROM people p JOIN samples s "
                              "ON s.person_id=p.id WHERE p.enabled=1 ORDER BY s.id").fetchall()
        result: dict[int, tuple[str, list[np.ndarray]]] = {}
        for person_id, name, blob in rows:
            if len(blob) % np.dtype(np.float32).itemsize:
                continue
            vector = np.frombuffer(blob, dtype=np.float32)
            if not len(vector) or not np.isfinite(vector).all():
                continue
            norm = np.linalg.norm(vector)
            if norm < 1e-8:
                continue
            result.setdefault(person_id, (name, []))[1].append(vector / norm)
        return result

    def delete(self, person_id: int) -> bool:
        with self.connect() as db:
            row = db.execute("SELECT image_file FROM people WHERE id=?", (person_id,)).fetchone()
            if row is None:
                return False
            files = {row[0]}
            files.update(r[0] for r in db.execute("SELECT image_file FROM samples WHERE person_id=?",
                                                   (person_id,)))
            db.execute("DELETE FROM samples WHERE person_id=?", (person_id,))
            db.execute("DELETE FROM people WHERE id=?", (person_id,))
        for filename in files:
            (self.images / filename).unlink(missing_ok=True)
        return True


def associate_faces(faces: list[Face], detections) -> dict[int, Face]:
    """Associate a face only when a single person box contains its center."""
    associated = {}
    ambiguous = set()
    for face in faces:
        fx1, fy1, fx2, fy2 = face.bounds
        cx, cy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
        candidates = []
        for detection in detections:
            x1, y1, x2, y2 = detection.bounds
            if detection.track_id is not None and x1 <= cx <= x2 and y1 <= cy <= y2:
                overlap = max(0, min(fx2, x2) - max(fx1, x1)) * max(0, min(fy2, y2) - max(fy1, y1))
                if overlap >= 0.8 * (fx2 - fx1) * (fy2 - fy1):
                    candidates.append(detection.track_id)
        if len(candidates) == 1:
            track_id = candidates[0]
            if track_id in associated:
                ambiguous.add(track_id)
            else:
                associated[track_id] = face
    for track_id in ambiguous:
        del associated[track_id]
    return associated


@dataclass
class TrackIdentity:
    person_id: int | None = None
    candidate: int | None = None
    streak: int = 0
    missed_checks: int = 0
    last_face_at: float = 0.0
    evidence: str = "unknown"


class IdentityEngine:
    def __init__(self, store: EnrollmentStore, threshold: float = 0.363,
                 required_matches: int = 2, interval: int = 3, max_missed: int = 2,
                 hold_seconds: float = 0, clock=monotonic):
        self.store = store
        self.threshold = threshold
        self.required_matches = required_matches
        self.interval = interval
        self.max_missed = max_missed
        self.tracks: dict[int, TrackIdentity] = {}
        self.frame_number = 0
        self.hold_seconds = hold_seconds
        self.clock = clock
        self.previous_bounds = {}

    def reset(self):
        self.tracks.clear()
        self.frame_number = 0
        self.previous_bounds.clear()

    def match(self, vector: np.ndarray) -> int | None:
        scores = []
        for person_id, (_, samples) in self.store.embeddings().items():
            compatible = [sample for sample in samples if sample.shape == vector.shape]
            if compatible:
                scores.append((max(float(np.dot(vector, sample)) for sample in compatible), person_id))
        scores.sort(reverse=True)
        if not scores or scores[0][0] < self.threshold:
            return None
        if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.06:
            return None
        return scores[0][1]

    def update(self, detections, faces: list[Face] | None = None) -> dict[int, str]:
        self.frame_number += 1
        now = self.clock()
        visible = {d.track_id for d in detections if d.track_id is not None}
        for track_id in list(self.tracks):
            if track_id not in visible:
                del self.tracks[track_id]
        for track_id in visible:
            self.tracks.setdefault(track_id, TrackIdentity())
        # In office mode, overlap and implausible jumps invalidate identity immediately.
        # Appearance tracking is supporting evidence, never a fresh identity match.
        ambiguous = set()
        if self.hold_seconds > 0:
            for d in detections:
                x1, y1, x2, y2 = d.bounds
                area = max(1, (x2-x1)*(y2-y1))
                old = self.previous_bounds.get(d.track_id)
                if old:
                    ox1, oy1, ox2, oy2 = old
                    old_area = max(1, (ox2-ox1)*(oy2-oy1))
                    if (abs((x1+x2)-(ox1+ox2)) > 2*max(x2-x1, ox2-ox1)
                            or abs((y1+y2)-(oy1+oy2)) > 2*max(y2-y1, oy2-oy1)
                            or max(area/old_area, old_area/area) > 3):
                        ambiguous.add(d.track_id)
                for other in detections:
                    if other.track_id == d.track_id:
                        continue
                    a, b, c, e = other.bounds
                    overlap = max(0, min(x2,c)-max(x1,a))*max(0,min(y2,e)-max(y1,b))
                    if overlap / min(area, max(1,(c-a)*(e-b))) > 0.35:
                        ambiguous.update((d.track_id, other.track_id))
            for track_id in ambiguous:
                self.tracks[track_id] = TrackIdentity()
        self.previous_bounds = {d.track_id: d.bounds for d in detections if d.track_id is not None}
        for state in self.tracks.values():
            state.evidence = "tracked" if state.person_id is not None else "unknown"
            if self.hold_seconds > 0 and now-state.last_face_at > self.hold_seconds:
                state.person_id = None
                state.evidence = "unknown"
        if faces is not None:
            associated = associate_faces(faces, detections)
            for track_id, state in self.tracks.items():
                if track_id in ambiguous:
                    continue
                face = associated.get(track_id)
                if face is None:
                    state.missed_checks += 1
                    state.candidate = None
                    state.streak = 0
                    if self.hold_seconds <= 0 and state.missed_checks > self.max_missed:
                        state.person_id = state.candidate = None
                        state.streak = 0
                    continue
                state.missed_checks = 0
                found = self.match(face.embedding)
                if found is None:
                    state.person_id = state.candidate = None
                    state.streak = 0
                elif found == state.person_id:
                    state.candidate = None
                    state.streak = 0
                    state.last_face_at = now
                    state.evidence = "face_confirmed"
                else:
                    state.person_id = None
                    state.streak = state.streak + 1 if state.candidate == found else 1
                    state.candidate = found
                    if state.streak >= self.required_matches:
                        state.person_id = found
                        state.candidate = None
                        state.streak = 0
                        state.last_face_at = now
                        state.evidence = "face_confirmed"
        # A saved identity can appear at most once in a frame. Conflicts need fresh evidence.
        claims: dict[int, list[int]] = {}
        for track_id, state in self.tracks.items():
            if state.person_id is not None:
                claims.setdefault(state.person_id, []).append(track_id)
        for ids in claims.values():
            if len(ids) > 1:
                for track_id in ids:
                    self.tracks[track_id] = TrackIdentity()
        enrolled = self.store.embeddings()
        return {track_id: enrolled[state.person_id][0]
                for track_id, state in self.tracks.items()
                if state.person_id in enrolled}
