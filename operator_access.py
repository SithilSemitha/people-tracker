"""Single operator HTTP Basic authentication for TLS deployments."""

from collections import OrderedDict
from hashlib import sha256
from threading import Lock
from time import monotonic

from werkzeug.security import check_password_hash


class OperatorAccess:
    def __init__(self, username, password_hash, clock=monotonic):
        self.username = username
        self.password_hash = password_hash
        self.clock = clock
        self.lock = Lock()
        self.accepted = OrderedDict()
        self.failures = OrderedDict()

    def verify(self, authorization, address):
        if not authorization or authorization.type != "basic":
            return 401
        user, password = authorization.username or "", authorization.password or ""
        if len(user) > 100 or len(password) > 1024:
            return 401
        # Cache only a digest, not the supplied credentials. Avoid hashing a password
        # with scrypt on every video frame. The cache is bounded and expires in 60s.
        digest = sha256((user + "\0" + password).encode("utf-8")).digest()
        with self.lock:
            now = self.clock()
            if self.accepted.get(digest, 0) > now:
                return 200
            failures, since = self.failures.get(address, (0, now))
            if now-since >= 60:
                failures, since = 0, now
            if failures >= 8:
                return 429
            if user == self.username and check_password_hash(self.password_hash, password):
                self.accepted[digest] = now+60
                self.accepted.move_to_end(digest)
                if len(self.accepted) > 128:
                    self.accepted.popitem(last=False)
                self.failures.pop(address, None)
                return 200
            self.failures[address] = (failures+1, since)
            self.failures.move_to_end(address)
            if len(self.failures) > 1024:
                self.failures.popitem(last=False)
            return 401
