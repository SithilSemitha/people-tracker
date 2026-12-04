"""Camera-free identity, association, and re-entry checks."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from face_identity import EnrollmentStore, Face, IdentityEngine, associate_faces
from main import Detection


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = EnrollmentStore(Path(self.temp.name))
        self.image = np.zeros((80, 80, 3), dtype=np.uint8)
        self.alex = np.array([1.0, 0.0], dtype=np.float32)
        self.sam = np.array([0.0, 1.0], dtype=np.float32)
        self.store.enroll("Alex", self.image, self.alex)

    def test_association_requires_one_containing_person(self):
        face = Face((10, 10, 30, 30), self.alex)
        people = [Detection((0, 0, 50, 70), 1), Detection((60, 0, 110, 70), 2)]
        self.assertEqual(associate_faces([face], people), {1: face})
        overlapping = [Detection((0, 0, 50, 70), 1), Detection((5, 0, 55, 70), 2)]
        self.assertEqual(associate_faces([face], overlapping), {})

    def test_unknown_and_reentry_need_new_face_evidence(self):
        engine = IdentityEngine(self.store, threshold=0.45, required_matches=2, interval=1)
        old = [Detection((0, 0, 50, 70), 7)]
        face = Face((10, 10, 30, 30), self.alex)
        unknown = Face((10, 10, 30, 30), np.array([-1.0, 0.0], dtype=np.float32))
        self.assertEqual(engine.update(old, [unknown]), {})
        self.assertEqual(engine.update(old, [face]), {})
        self.assertEqual(engine.update(old, [face]), {7: "Alex"})
        self.assertEqual(engine.update([], []), {})
        new = [Detection((0, 0, 50, 70), 99)]
        self.assertEqual(engine.update(new, []), {})
        self.assertEqual(engine.update(new, [face]), {})
        self.assertEqual(engine.update(new, [face]), {99: "Alex"})
        reopened = IdentityEngine(EnrollmentStore(Path(self.temp.name)), required_matches=2)
        self.assertEqual(reopened.update(new, [face]), {})
        self.assertEqual(reopened.update(new, [face]), {99: "Alex"})

    def test_conflict_and_duplicate_name_are_conservative(self):
        engine = IdentityEngine(self.store, required_matches=2)
        people = [Detection((0, 0, 50, 70), 1), Detection((60, 0, 110, 70), 2)]
        faces = [Face((10, 10, 30, 30), self.alex), Face((70, 10, 90, 30), self.alex)]
        engine.update(people, faces)
        self.assertEqual(engine.update(people, faces), {})
        self.assertEqual(engine.update([people[0]], [faces[0]]), {})
        self.assertEqual(engine.update([people[0]], [faces[0]]), {1: "Alex"})
        self.assertEqual(engine.update([people[0]], [Face((10, 10, 30, 30), self.sam)]), {})

    def test_two_enrolled_people_and_unknown(self):
        self.store.enroll("Sam", self.image, self.sam)
        engine = IdentityEngine(self.store, required_matches=2)
        people = [Detection((0, 0, 50, 70), 1), Detection((60, 0, 110, 70), 2),
                  Detection((120, 0, 170, 70), 3)]
        faces = [Face((10, 10, 30, 30), self.alex),
                 Face((70, 10, 90, 30), self.sam),
                 Face((130, 10, 150, 30), np.array([-1.0, 0.0], dtype=np.float32))]
        self.assertEqual(engine.update(people, faces), {})
        self.assertEqual(engine.update(people, faces), {1: "Alex", 2: "Sam"})

    def test_default_cutoff_accepts_consistent_moderate_match(self):
        engine = IdentityEngine(self.store)
        person = [Detection((0, 0, 50, 70), 1)]
        vector = np.array([0.4, np.sqrt(0.84)], dtype=np.float32)
        face = Face((10, 10, 30, 30), vector)
        self.assertEqual(engine.update(person, [face]), {})
        self.assertEqual(engine.update(person, [face]), {1: "Alex"})

    def test_second_enrolled_view_can_identify_person_after_restart(self):
        person_id = self.store.people()[0]["id"]
        self.store.enroll("Alex", self.image, self.sam, person_id=person_id)
        engine = IdentityEngine(EnrollmentStore(Path(self.temp.name)),
                                threshold=0.8, required_matches=2, interval=1)
        person = [Detection((0, 0, 50, 70), 1)]
        side_view = Face((10, 10, 30, 30), self.sam)
        self.assertEqual(engine.update(person, [side_view]), {})
        self.assertEqual(engine.update(person, [side_view]), {1: "Alex"})


if __name__ == "__main__":
    unittest.main()
