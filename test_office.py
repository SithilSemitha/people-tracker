"""Regression tests for role migration, visits, identity continuity and network access."""

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from werkzeug.security import generate_password_hash
from werkzeug.datastructures import Authorization

from face_identity import EnrollmentStore, Face, IdentityEngine
from main import Detection
from web_app import create_app
from operator_access import OperatorAccess


class OfficeTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict("os.environ", {"CAMERA_TRACKING_PASSWORD_HASH":"", "CAMERA_TRACKING_USERNAME":"operator"})
        env.start()
        self.addCleanup(env.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.store = EnrollmentStore(self.directory)
        self.vector = np.array([1., 0.], dtype=np.float32)
        self.person = self.store.enroll("Alex", np.zeros((80,80,3), dtype=np.uint8),
                                        self.vector, role="employee", reference="E-1")

    def test_legacy_records_migrate_without_guessing_role(self):
        legacy = self.directory / "legacy"
        legacy.mkdir()
        with sqlite3.connect(legacy / "people.sqlite3") as db:
            db.execute("CREATE TABLE people(id INTEGER PRIMARY KEY,name TEXT NOT NULL,image_file TEXT NOT NULL)")
            db.execute("INSERT INTO people VALUES(5,'Existing person','existing.jpg')")
        db.close()
        migrated = EnrollmentStore(legacy)
        self.assertEqual(migrated.people()[0]["role"], "unclassified")
        self.assertEqual(migrated.people()[0]["id"], 5)
        self.assertEqual(EnrollmentStore(legacy).people(), migrated.people())

    def test_visitor_expiry_checkout_and_reentry(self):
        self.store.update_person(self.person, role="visitor", reference="V-1", enabled=True)
        first = self.store.check_in(self.person, 2)
        self.assertEqual(self.store.profile(self.person)["visit_id"], first)
        with self.assertRaises(ValueError):
            self.store.check_in(self.person)
        self.store.check_out(self.person)
        self.assertIsNone(self.store.profile(self.person)["visit_id"])
        second = self.store.check_in(self.person)
        self.assertNotEqual(first, second)
        with self.store.connect() as db:
            db.execute("UPDATE visits SET expires_at='2000-01-01T00:00:00+00:00' WHERE id=?", (second,))
        self.assertIsNone(self.store.profile(self.person)["visit_id"])

    def test_employee_cannot_check_in_as_visitor_and_disabled_not_matched(self):
        with self.assertRaises(ValueError):
            self.store.check_in(self.person)
        self.store.update_person(self.person, role="employee", reference="E-1", enabled=False)
        self.assertEqual(self.store.embeddings(), {})

    def test_sightings_have_retention_and_delete_with_person(self):
        track = {"person_id": self.person, "track_id": 7, "evidence": "face_confirmed"}
        self.store.record_sightings("1", "session", [track])
        self.store.record_sightings("1", "session", [track])
        self.assertEqual(len(self.store.recent_sightings()), 1)
        track["evidence"] = "tracked"
        self.store.record_sightings("1", "session", [track])
        self.assertIsNotNone(self.store.recent_sightings()[0]["last_face_seen"])
        with self.store.connect() as db:
            db.execute("UPDATE sightings SET last_seen='2000-01-01T00:00:00+00:00'")
        self.assertEqual(self.store.recent_sightings(), [])
        self.store.record_sightings("1", "session", [track])
        self.store.delete(self.person)
        self.assertEqual(self.store.recent_sightings(), [])
        self.store.record_sightings("1", "session", [track])
        self.assertEqual(self.store.recent_sightings(), [])

    def engine(self):
        self.now = 100.
        return IdentityEngine(self.store, required_matches=2, hold_seconds=15,
                              clock=lambda: self.now)

    def confirm(self, engine):
        person = [Detection((0,0,50,70), 7)]
        face = [Face((10,10,30,30), self.vector)]
        self.assertEqual(engine.update(person, face), {})
        self.assertEqual(engine.update(person, face), {7: "Alex"})
        return person

    def test_face_hidden_identity_is_bounded_and_evidence_distinct(self):
        engine = self.engine()
        person = self.confirm(engine)
        self.assertEqual(engine.tracks[7].evidence, "face_confirmed")
        self.now += 10
        self.assertEqual(engine.update(person, []), {7: "Alex"})
        self.assertEqual(engine.tracks[7].evidence, "tracked")
        self.now += 6
        self.assertEqual(engine.update(person, None), {})

    def test_crossing_loss_and_jump_require_fresh_face_evidence(self):
        for scenario in ("crossing", "loss", "jump", "conflict"):
            with self.subTest(scenario=scenario):
                engine = self.engine()
                person = self.confirm(engine)
                if scenario == "crossing":
                    self.assertEqual(engine.update(person + [Detection((5,0,55,70), 8)], []), {})
                elif scenario == "loss":
                    engine.update([], [])
                elif scenario == "jump":
                    self.assertEqual(engine.update([Detection((200,0,250,70),7)], []), {})
                else:
                    self.assertEqual(engine.update(person, [Face((10,10,30,30), -self.vector)]), {})
                self.assertEqual(engine.update(person, []), {})

    def test_role_changes_api_validation_and_disabled_identity(self):
        client = create_app(self.directory).test_client()
        url = f"/api/people/{self.person}"
        self.assertEqual(client.patch(url, json={"role":"admin"}).status_code, 400)
        self.assertEqual(client.patch(url, json={"enabled":"false"}).status_code, 400)
        response = client.patch(url, json={"role":"visitor"})
        self.assertEqual(response.json["role"], "visitor")
        visit = client.post(url+"/visit", json={"action":"check_in", "hours":2})
        self.assertEqual(visit.status_code, 200)
        self.assertIsNotNone(visit.json["visit_id"])
        self.assertEqual(client.patch(url, json={"enabled":False}).status_code, 200)
        self.assertIsNone(self.store.profile(self.person)["visit_id"])

    def test_camera_lease_prevents_mixed_browser_feeds(self):
        app = create_app(self.directory)
        first, second = app.test_client(), app.test_client()
        token = first.post("/api/reset").json["session"]
        self.assertEqual(second.post("/api/reset").status_code, 409)
        self.assertEqual(second.post("/api/stop", headers={"X-Camera-Session":"wrong"}).status_code, 409)
        self.assertEqual(first.post("/api/stop", headers={"X-Camera-Session":token}).status_code, 200)
        self.assertEqual(second.post("/api/reset").status_code, 200)

    def test_network_requires_password_and_all_routes_are_protected(self):
        with patch.dict("os.environ", {"CAMERA_TRACKING_ALLOWED_HOSTS":"192.168.1.185",
                                       "CAMERA_TRACKING_PASSWORD_HASH":""}):
            client = create_app(self.directory).test_client()
        self.assertEqual(client.get("/", base_url="https://192.168.1.185:5000").status_code, 503)
        with patch.dict("os.environ", {"CAMERA_TRACKING_PASSWORD_HASH":generate_password_hash("test-secret")}):
            client = create_app(self.directory).test_client()
        for url in ("/", "/api/people", "/api/sightings", f"/api/people/{self.person}/image"):
            self.assertEqual(client.get(url).status_code, 401)
            self.assertEqual(client.get(url, auth=("operator","incorrect")).status_code, 401)
            with client.get(url, auth=("operator","test-secret")) as response:
                self.assertEqual(response.status_code, 200)

    def test_failed_signins_are_limited_and_success_is_cached(self):
        now = [100.]
        access = OperatorAccess("operator", generate_password_hash("secret"), clock=lambda: now[0])
        bad = Authorization("basic", {"username":"other", "password":"incorrect"})
        good = Authorization("basic", {"username":"operator", "password":"secret"})
        for _ in range(8):
            self.assertEqual(access.verify(bad, "client"), 401)
        self.assertEqual(access.verify(good, "client"), 429)
        now[0] += 61
        self.assertEqual(access.verify(good, "client"), 200)
        with patch("operator_access.check_password_hash", side_effect=AssertionError("Cache should be used")):
            self.assertEqual(access.verify(good, "client"), 200)


if __name__ == "__main__":
    unittest.main()
