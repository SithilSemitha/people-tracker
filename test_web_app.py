"""Camera-free checks for enrollment endpoints and local processing."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from werkzeug.security import generate_password_hash

import cv2
import numpy as np

from face_identity import Face
from main import Detection
from web_app import create_app


class WebAppTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", {"CAMERA_TRACKING_PASSWORD_HASH":"", "CAMERA_TRACKING_USERNAME":"operator"})
        env.start()
        self.addCleanup(env.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.app = create_app(Path(self.temp.name), model_path="test.pt", interval=1,
                              required_matches=2, confirm_frames=1)
        self.client = self.app.test_client()
        self.vector = np.array([1.0, 0.0], dtype=np.float32)
        self.face = Face((10, 10, 35, 35), self.vector)
        self.sessions = {}

    def reset(self, camera="1"):
        response = self.client.post(f"/api/reset?camera={camera}",
                                    headers={"X-Camera-Session": self.sessions.get(camera, "")})
        if response.status_code == 200:
            self.sessions[camera] = response.json["session"]
        return response

    def frame(self, camera="1"):
        if camera not in self.sessions:
            self.reset(camera)
        return self.client.post(f"/api/frame?camera={camera}", data=self.photo(),
                                content_type="image/jpeg",
                                headers={"X-Camera-Session": self.sessions[camera]})

    def photo(self):
        ok, encoded = cv2.imencode(".jpg", np.zeros((80, 80, 3), dtype=np.uint8))
        self.assertTrue(ok)
        return encoded.tobytes()

    def enroll(self, person_id=None):
        data = {"image": (io.BytesIO(self.photo()), "camera.jpg")}
        if person_id is None:
            data["name"] = "Alex"
        else:
            data["person_id"] = str(person_id)
        with patch("web_app.FaceRecognizer") as recognizer:
            recognizer.return_value.faces.return_value = [self.face]
            return self.client.post("/api/people", data=data)

    def test_enrollment_persists_adds_samples_and_deletes_all_images(self):
        first = self.enroll()
        self.assertEqual(first.status_code, 201)
        self.assertTrue(self.app.extensions["live_tracker"].force_face_check)
        person_id = first.json["id"]
        self.assertEqual(self.enroll(person_id).json["samples"], 2)
        reopened = create_app(Path(self.temp.name), model_path="test.pt")
        self.assertEqual(reopened.test_client().get("/api/people").json[0]["samples"], 2)
        self.assertEqual(len(list((Path(self.temp.name) / "images").iterdir())), 2)
        self.assertEqual(self.client.delete(f"/api/people/{person_id}").status_code, 200)
        self.assertEqual(list((Path(self.temp.name) / "images").iterdir()), [])
        self.assertEqual(self.client.get("/api/people").json, [])

    def test_rejects_multiple_or_no_faces_and_bad_image(self):
        for faces in ([], [self.face, self.face]):
            with patch("web_app.FaceRecognizer") as recognizer:
                recognizer.return_value.faces.return_value = faces
                response = self.client.post("/api/people", data={
                    "name": "Alex", "image": (io.BytesIO(self.photo()), "camera.jpg")})
            self.assertEqual(response.status_code, 400)
        bad = self.client.post("/api/people", data={
            "name": "Alex", "image": (io.BytesIO(b"not an image"), "bad.jpg")})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(self.client.get("/api/people").json, [])

    def test_local_frames_unknown_then_recognized_and_reset(self):
        self.enroll()
        with patch("web_app.track_people", return_value=[Detection((0, 0, 70, 75), 11)]), \
             patch("web_app.load_model"), patch("web_app.FaceRecognizer") as recognizer:
            recognizer.return_value.faces.return_value = [self.face]
            first = self.frame()
            second = self.frame()
            self.assertEqual(first.json["tracks"][0]["name"], "Unknown person")
            self.assertEqual(second.json["tracks"][0]["name"], "Alex")
            self.reset()
            third = self.frame()
            self.assertEqual(third.json["tracks"][0]["name"], "Unknown person")

    def test_two_cameras_keep_independent_tracking_state(self):
        self.enroll()
        person = [Detection((0, 0, 70, 75), 11)]
        with patch("web_app.track_people", return_value=person), patch("web_app.load_model"):
            first = self.frame("1")
            second = self.frame("2")
            third = self.frame("2")
            self.assertEqual(first.json["tracks"][0]["name"], "Unknown person")
            self.assertEqual(second.json["tracks"][0]["name"], "Unknown person")
            self.assertEqual(third.json["tracks"][0]["name"], "Alex")
            self.assertEqual(self.reset("1").status_code, 200)
            fourth = self.frame("2")
            self.assertEqual(fourth.json["tracks"][0]["name"], "Alex")
            self.assertEqual(self.app.extensions["live_trackers"]["1"].frame_number, 0)
            self.assertEqual(self.app.extensions["live_trackers"]["2"].frame_number, 3)
        self.assertEqual(self.client.post("/api/reset?camera=3").status_code, 400)

    def test_brief_detection_is_hidden_until_track_is_stable(self):
        app = create_app(Path(self.temp.name), model_path="test.pt", interval=3,
                         confirm_frames=3)
        self.client = app.test_client()
        person = [Detection((0, 0, 70, 75), 11)]
        with patch("web_app.track_people", side_effect=[person, [], person, person, person]) as track, \
             patch("web_app.load_model"), patch("web_app.FaceRecognizer") as recognizer:
            recognizer.return_value.faces.return_value = []
            counts = [self.frame().json["count"]
                      for _ in range(5)]
        self.assertEqual(counts, [0, 0, 0, 0, 1])
        self.assertTrue(all(call.args[2] == 0.55 for call in track.call_args_list))

    def test_rejects_cross_origin_changes(self):
        response = self.client.post("/api/people", headers={"Origin": "https://example.com"},
                                    data={"name": "Alex"})
        self.assertEqual(response.status_code, 403)

    def test_configured_lan_host_accepts_https_requests(self):
        with patch.dict("os.environ", {"CAMERA_TRACKING_ALLOWED_HOSTS": "192.168.1.185",
             "CAMERA_TRACKING_PASSWORD_HASH": generate_password_hash("test-secret")}):
            app = create_app(Path(self.temp.name), model_path="test.pt")
        client = app.test_client()
        base_url = "https://192.168.1.185:5000"
        self.assertEqual(client.get("/", base_url=base_url, auth=("operator", "test-secret")).status_code, 200)
        response = client.post("/api/reset", base_url=base_url,
                               headers={"Origin": base_url}, auth=("operator", "test-secret"))
        self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
