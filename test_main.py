"""Camera-free checks for the tracking loop's edge cases."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from main import (
    Detection,
    STALE_AFTER_FRAMES,
    TRAIL_LENGTH,
    find_cameras,
    main,
    run,
    select_camera_index,
    track_people,
    update_trails,
)


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def int(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class FakeBoxes:
    def __init__(self, coordinates, ids=None):
        self.xyxy = FakeTensor(coordinates)
        self.id = FakeTensor(ids) if ids is not None else None

    def __len__(self):
        return len(self.xyxy.values)


class TrackingTests(unittest.TestCase):
    @patch("main.cv2.VideoCapture")
    def test_camera_probe_releases_every_device(self, video_capture):
        cameras = [
            Mock(isOpened=Mock(return_value=index in (0, 2)))
            for index in range(6)
        ]
        video_capture.side_effect = cameras
        self.assertEqual(find_cameras(), [0, 2])
        for camera in cameras:
            camera.release.assert_called_once()

    @patch("builtins.input", side_effect=["9", "2"])
    def test_picker_accepts_an_available_camera(self, _input):
        self.assertEqual(select_camera_index([0, 2]), 2)

    @patch("main.find_cameras")
    @patch("main.run")
    def test_explicit_camera_skips_picker(self, run_app, find_cameras_mock):
        self.assertEqual(main(["--camera-index", "3"]), 0)
        find_cameras_mock.assert_not_called()
        self.assertEqual(run_app.call_args.args[0].camera_index, 3)

    def test_empty_and_untracked_results(self):
        model = Mock()
        model.track.return_value = [SimpleNamespace(boxes=None)]
        self.assertEqual(track_people(model, object(), 0.25), [])

        boxes = FakeBoxes([[10.2, 20.6, 100.1, 200.8]])
        model.track.return_value = [SimpleNamespace(boxes=boxes)]
        self.assertEqual(
            track_people(model, object(), 0.25),
            [Detection((10, 21, 100, 201), None)],
        )
        self.assertEqual(model.track.call_args.kwargs["tracker"], "bytetrack.yaml")
        self.assertTrue(model.track.call_args.kwargs["persist"])
        self.assertEqual(model.track.call_args.kwargs["classes"], [0])

    def test_trails_are_bounded_and_expire(self):
        history = {}
        detection = Detection((0, 0, 20, 20), 7)
        for frame_number in range(1, TRAIL_LENGTH + 10):
            update_trails(history, [detection], frame_number)
        self.assertEqual(len(history[7].points), TRAIL_LENGTH)
        update_trails(history, [], TRAIL_LENGTH + 10 + STALE_AFTER_FRAMES)
        self.assertEqual(history, {})

    @patch("main.cv2.destroyAllWindows")
    @patch("main.open_camera")
    @patch("main.load_model")
    def test_failed_read_releases_camera(self, _load_model, open_camera, close_windows):
        camera = Mock()
        camera.read.return_value = (False, None)
        open_camera.return_value = camera
        args = SimpleNamespace(
            model="test.pt", camera_index=0, frame_size=(640, 480),
            confidence=0.25, no_trails=False
        )
        with self.assertRaisesRegex(RuntimeError, "Cannot read a frame"):
            run(args)
        camera.release.assert_called_once()
        close_windows.assert_called_once()


if __name__ == "__main__":
    unittest.main()
