"""Track people from a local webcam with Ultralytics YOLO and ByteTrack."""

from __future__ import annotations

import argparse
import sys
from collections import deque
from dataclasses import dataclass, field

import cv2


WINDOW_TITLE = "Person tracking - press Q to quit"
TRAIL_LENGTH = 30
STALE_AFTER_FRAMES = 60
CAMERA_SCAN_LIMIT = 6


@dataclass(frozen=True)
class Detection:
    bounds: tuple[int, int, int, int]
    track_id: int | None


@dataclass
class Trail:
    points: deque[tuple[int, int]] = field(
        default_factory=lambda: deque(maxlen=TRAIL_LENGTH)
    )
    last_seen: int = 0


def frame_size(value: str) -> tuple[int, int]:
    """Parse a display/processing size such as 640x480."""
    try:
        width, height = (int(part) for part in value.lower().split("x"))
        if width > 0 and height > 0:
            return width, height
    except (ValueError, TypeError):
        pass
    raise argparse.ArgumentTypeError("frame size must be WIDTHxHEIGHT with positive integers")


def confidence(value: str) -> float:
    try:
        number = float(value)
        if 0.0 < number <= 1.0:
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("confidence must be greater than 0 and at most 1")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-index", type=int, help="Use this camera index without prompting")
    parser.add_argument("--list-cameras", action="store_true", help="List available camera indexes and exit")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO detection weights or local path (default: yolo11n.pt)")
    parser.add_argument("--confidence", type=confidence, default=0.25, help="Detection confidence, 0 < value <= 1 (default: 0.25)")
    parser.add_argument("--frame-size", type=frame_size, default=(640, 480), metavar="WIDTHxHEIGHT", help="Processing and display size (default: 640x480)")
    parser.add_argument("--no-trails", action="store_true", help="Hide movement trails")
    parser.add_argument("--recognition-threshold", type=float, default=0.363)
    parser.add_argument("--recognition-interval", type=int, default=3)
    parser.add_argument("--required-matches", type=int, default=2)
    return parser.parse_args(argv)


def find_cameras() -> list[int]:
    """Probe common OpenCV camera indexes, releasing each device immediately."""
    available = []
    for index in range(CAMERA_SCAN_LIMIT):
        camera = cv2.VideoCapture(index)
        try:
            if camera.isOpened():
                available.append(index)
        finally:
            camera.release()
    return available


def select_camera_index(available: list[int]) -> int:
    if not available:
        raise RuntimeError(
            "No cameras found at indexes 0-5. Check the webcam connection and "
            "permissions, or specify another index with --camera-index N."
        )
    print("Available cameras (OpenCV cannot reliably report device names):")
    for index in available:
        print(f"  {index}: Camera {index}")
    if len(available) == 1:
        print(f"Using camera {available[0]}.")
        return available[0]

    while True:
        try:
            choice = input("Choose a camera index (Q to quit): ").strip()
        except EOFError as exc:
            raise RuntimeError(
                "Camera selection needs terminal input. Run again with --camera-index N."
            ) from exc
        if choice.lower() == "q":
            raise KeyboardInterrupt
        if choice.isdecimal() and int(choice) in available:
            return int(choice)
        print(f"Enter one of these indexes: {', '.join(map(str, available))}.")


def load_model(path: str):
    try:
        from ultralytics import YOLO

        model = YOLO(path)
        if model.task != "detect":
            raise ValueError(f"model task is {model.task!r}; a detection model is required")
        return model
    except Exception as exc:
        raise RuntimeError(f"Cannot load YOLO model {path!r}: {exc}") from exc


def open_camera(index: int, size: tuple[int, int]):
    camera = cv2.VideoCapture(index)
    try:
        if not camera.isOpened():
            raise RuntimeError(
                f"Cannot open webcam at index {index}. Check its connection, permissions, "
                "and whether another application is using it. Run --list-cameras to find another index."
            )
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        return camera
    except Exception:
        camera.release()
        raise


def track_people(model, frame, threshold: float, tracker_path: str = "bytetrack.yaml") -> list[Detection]:
    """Run local detection and ByteTrack on one consecutive webcam frame."""
    try:
        results = model.track(
            frame,
            persist=True,
            tracker=tracker_path,
            classes=[0],
            conf=threshold,
            verbose=False,
        )
    except Exception as exc:
        raise RuntimeError(f"Person detection or tracking failed: {exc}") from exc
    if not results:
        return []
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return []

    coordinates = boxes.xyxy.cpu().tolist()
    ids = boxes.id
    track_ids = ids.int().cpu().tolist() if ids is not None else []
    return [
        Detection(tuple(round(value) for value in bounds),
                  track_ids[i] if i < len(track_ids) else None)
        for i, bounds in enumerate(coordinates)
    ]


def update_trails(
    history: dict[int, Trail], detections: list[Detection], frame_number: int
) -> None:
    for detection in detections:
        if detection.track_id is None:
            continue
        x1, y1, x2, y2 = detection.bounds
        trail = history.setdefault(detection.track_id, Trail())
        trail.points.append(((x1 + x2) // 2, y2))
        trail.last_seen = frame_number

    for track_id in list(history):
        if frame_number - history[track_id].last_seen > STALE_AFTER_FRAMES:
            del history[track_id]


def draw_frame(frame, detections: list[Detection], history: dict[int, Trail],
               show_trails: bool, names: dict[int, str] | None = None,
               roles: dict[int, str] | None = None):
    names = names or {}
    for detection in detections:
        x1, y1, x2, y2 = detection.bounds
        track_id = detection.track_id
        known = track_id is not None and track_id in names
        color = (0, 170, 65) if known else (0, 180, 255)
        if roles and known:
            color = {"employee": (0, 170, 65), "visitor": (220, 130, 30)}.get(
                roles.get(track_id), (0, 180, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{names.get(track_id, 'Unknown person')} - Track {track_id}" if track_id is not None else "Unknown - untracked"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        width, height = cv2.getTextSize(label, font, scale, 2)[0]
        left = max(0, x1)
        while width + left + 10 > frame.shape[1] and scale > 0.35:
            scale -= 0.05
            width, height = cv2.getTextSize(label, font, scale, 2)[0]
        while width + 10 > frame.shape[1] and len(label) > 4:
            label = label[:-4] + "..."
            width, height = cv2.getTextSize(label, font, scale, 2)[0]
        left = max(0, min(left, frame.shape[1] - width - 10))
        baseline = max(height + 6, y1 - 8)
        cv2.rectangle(frame, (left, baseline - height - 5),
                      (min(frame.shape[1] - 1, left + width + 10), baseline + 5), color, -1)
        cv2.putText(frame, label, (left + 5, baseline), font, scale, (255, 255, 255), 2)

        if show_trails and track_id is not None:
            points = list(history[track_id].points)
            for start, end in zip(points, points[1:]):
                cv2.line(frame, start, end, color, 2)

    cv2.rectangle(frame, (0, 0), (225, 36), (0, 0, 0), -1)
    cv2.putText(frame, f"Visible people: {len(detections)}", (8, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return frame


def run(args: argparse.Namespace) -> None:
    from face_identity import EnrollmentStore, FaceRecognizer, IdentityEngine, ROOT

    camera = None
    try:
        model = load_model(args.model)
        camera = open_camera(args.camera_index, args.frame_size)
        history: dict[int, Trail] = {}
        store = EnrollmentStore(ROOT / "data")
        identity = IdentityEngine(store,
                                  getattr(args, "recognition_threshold", 0.363),
                                  getattr(args, "required_matches", 2),
                                  getattr(args, "recognition_interval", 3))
        recognizer = None
        if store.has_legacy():
            recognizer = FaceRecognizer()
            store.migrate_legacy(recognizer)
        frame_number = 0

        while True:
            ok, frame = camera.read()
            if not ok or frame is None or frame.size == 0:
                raise RuntimeError(
                    f"Cannot read a frame from webcam at index {args.camera_index}. "
                    "Check that it is still connected and available."
                )
            if (frame.shape[1], frame.shape[0]) != args.frame_size:
                frame = cv2.resize(frame, args.frame_size)

            frame_number += 1
            detections = track_people(model, frame, args.confidence)
            update_trails(history, detections, frame_number)
            faces = None
            if frame_number % identity.interval == 0:
                recognizer = recognizer or FaceRecognizer()
                faces = recognizer.faces(frame)
            labels = identity.update(detections, faces)
            cv2.imshow(WINDOW_TITLE, draw_frame(frame, detections, history, not args.no_trails, labels))
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if not 0 < args.recognition_threshold <= 1 or args.recognition_interval < 1 or args.required_matches < 1:
            raise RuntimeError("Recognition threshold must be in (0,1], interval and matches must be positive")
        if args.list_cameras:
            cameras = find_cameras()
            if cameras:
                print("Available camera indexes:", ", ".join(map(str, cameras)))
            else:
                print("No cameras found at indexes 0-5.")
            return 0
        if args.camera_index is None:
            args.camera_index = select_camera_index(find_cameras())
        run(args)
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
