"""Create an owner-readable operator configuration; run interactively on Linux."""

from getpass import getpass
import os
from pathlib import Path
import re
from shlex import quote

from werkzeug.security import generate_password_hash


def main():
    hosts = input("Server IP or hostname [192.168.1.185]: ").strip() or "192.168.1.185"
    if not all(re.fullmatch(r"[A-Za-z0-9.-]+", host.strip()) for host in hosts.split(",")):
        raise SystemExit("Enter an IP/hostname, without https://, a port or a path.")
    username = input("Operator username [operator]: ").strip() or "operator"
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,50}", username):
        raise SystemExit("Use 1 to 50 letters, numbers, underscores, dots or hyphens.")
    password = getpass("Operator password (at least 12 characters): ")
    if len(password) < 12 or len(password) > 1024:
        raise SystemExit("Password must contain 12 to 1024 characters.")
    if password != getpass("Repeat password: "):
        raise SystemExit("Passwords do not match; configuration was not changed.")
    settings = {"CAMERA_TRACKING_ALLOWED_HOSTS": hosts,
                "CAMERA_TRACKING_USERNAME": username,
                "CAMERA_TRACKING_PASSWORD_HASH": generate_password_hash(password)}
    path = Path(__file__).resolve().parent / "office.env"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.chmod(path, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
        for key, value in settings.items():
            stream.write(f"{key}={quote(value)}\n")
    print(f"Saved {path}. The password itself was not stored. Restart the service to apply it.")


if __name__ == "__main__":
    main()
