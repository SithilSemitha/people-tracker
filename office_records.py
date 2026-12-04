"""Office roles, visits and timestamped sightings; never inferred from appearance."""

from datetime import datetime, timedelta, timezone


ROLES = {"employee", "visitor", "unclassified"}


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class OfficeRecords:
    @staticmethod
    def upgrade_schema(db):
        columns = {row[1] for row in db.execute("PRAGMA table_info(people)")}
        for name, definition in {
            "role": "TEXT NOT NULL DEFAULT 'unclassified'",
            "reference": "TEXT NOT NULL DEFAULT ''",
            "enabled": "INTEGER NOT NULL DEFAULT 1",
        }.items():
            if name not in columns:
                db.execute(f"ALTER TABLE people ADD COLUMN {name} {definition}")
        db.execute("CREATE TABLE IF NOT EXISTS visits (id INTEGER PRIMARY KEY, "
                   "person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE, "
                   "checked_in TEXT NOT NULL, expires_at TEXT NOT NULL, checked_out TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS sightings (id INTEGER PRIMARY KEY, "
                   "person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE, "
                   "camera TEXT NOT NULL, track_key TEXT NOT NULL, first_seen TEXT NOT NULL, "
                   "last_seen TEXT NOT NULL, evidence TEXT NOT NULL, last_face_seen TEXT, "
                   "UNIQUE(person_id,camera,track_key))")
        if "last_face_seen" not in {row[1] for row in db.execute("PRAGMA table_info(sightings)")}:
            db.execute("ALTER TABLE sightings ADD COLUMN last_face_seen TEXT")
        db.execute("CREATE INDEX IF NOT EXISTS sightings_time ON sightings(last_seen)")
        db.execute("CREATE INDEX IF NOT EXISTS visits_person ON visits(person_id)")

    def profile(self, person_id):
        return next((p for p in self.people() if p["id"] == person_id), None)

    def update_person(self, person_id, *, role, reference, enabled):
        if not isinstance(role, str) or role not in ROLES or not isinstance(reference, str) or len(reference) > 80:
            raise ValueError("Choose a valid role and a reference of at most 80 characters.")
        if not isinstance(enabled, bool):
            raise ValueError("Enabled must be true or false.")
        with self.connect() as db:
            if db.execute("SELECT 1 FROM people WHERE id=?", (person_id,)).fetchone() is None:
                raise KeyError(person_id)
            db.execute("UPDATE people SET role=?,reference=?,enabled=? WHERE id=?",
                       (role, reference.strip(), int(enabled), person_id))
            if role != "visitor" or not enabled:
                db.execute("UPDATE visits SET checked_out=? WHERE person_id=? AND checked_out IS NULL",
                           (utc_now(), person_id))

    def check_in(self, person_id, hours=12):
        if isinstance(hours, bool) or not isinstance(hours, int) or not 1 <= hours <= 24:
            raise ValueError("Visit duration must be 1 to 24 hours.")
        now = utc_now()
        expires = (datetime.fromisoformat(now) + timedelta(hours=hours)).isoformat(timespec="seconds")
        with self.connect() as db:
            # Serialize concurrent check-ins, so a visitor never has two open visits.
            db.execute("BEGIN IMMEDIATE")
            person = db.execute("SELECT role,enabled FROM people WHERE id=?", (person_id,)).fetchone()
            if person is None:
                raise KeyError(person_id)
            if person != ("visitor", 1):
                raise ValueError("Only enabled visitors can check in.")
            active = db.execute("SELECT id FROM visits WHERE person_id=? AND checked_out IS NULL "
                                "AND expires_at>?", (person_id, now)).fetchone()
            if active:
                raise ValueError("This visitor is already checked in.")
            db.execute("UPDATE visits SET checked_out=expires_at WHERE person_id=? "
                       "AND checked_out IS NULL AND expires_at<=?", (person_id, now))
            return db.execute("INSERT INTO visits(person_id,checked_in,expires_at) VALUES (?,?,?)",
                              (person_id, now, expires)).lastrowid

    def check_out(self, person_id):
        with self.connect() as db:
            if not db.execute("SELECT 1 FROM people WHERE id=?", (person_id,)).fetchone():
                raise KeyError(person_id)
            db.execute("UPDATE visits SET checked_out=? WHERE person_id=? AND checked_out IS NULL",
                       (utc_now(), person_id))

    def record_sightings(self, camera, track_key, tracks):
        now = utc_now()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat(timespec="seconds")
        with self.connect() as db:
            for track in tracks:
                if track.get("person_id") is None:
                    continue
                # INSERT SELECT avoids recreating data after an operator deletes a person.
                db.execute("INSERT INTO sightings(person_id,camera,track_key,first_seen,last_seen,evidence,last_face_seen) "
                           "SELECT id,?,?,?,?,?,? FROM people WHERE id=? AND enabled=1 "
                           "ON CONFLICT(person_id,camera,track_key) DO UPDATE SET "
                           "last_seen=excluded.last_seen,evidence=excluded.evidence, "
                           "last_face_seen=COALESCE(excluded.last_face_seen,sightings.last_face_seen)",
                           (camera, f"{track_key}:{track.get('observation_key', track['track_id'])}", now, now,
                            track["evidence"], now if track["evidence"] == "face_confirmed" else None,
                            track["person_id"]))
            db.execute("DELETE FROM sightings WHERE last_seen<?", (cutoff,))

    def recent_sightings(self):
        cutoff = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat(timespec="seconds")
        with self.connect() as db:
            db.execute("DELETE FROM sightings WHERE last_seen<?", (cutoff,))
            rows = db.execute("SELECT s.person_id,p.name,p.role,s.camera,s.first_seen,s.last_seen,s.evidence,s.last_face_seen "
                              "FROM sightings s JOIN people p ON p.id=s.person_id "
                              "ORDER BY s.last_seen DESC,s.id DESC LIMIT 100").fetchall()
        fields = ("person_id", "name", "role", "camera", "first_seen", "last_seen", "evidence", "last_face_seen")
        return [dict(zip(fields, row)) for row in rows]
