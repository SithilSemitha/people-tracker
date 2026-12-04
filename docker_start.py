"""Load the operator file and launch a single TLS-enabled tracking worker."""

import os
from pathlib import Path
import shlex


def main():
    configuration = Path(os.environ.get("OFFICE_ENV_FILE", "/run/config/office.env"))
    if not configuration.is_file():
        raise SystemExit("Missing office.env. Run configure_office.py before docker compose up.")
    for line in configuration.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if separator and key.startswith("CAMERA_TRACKING_"):
            parts = shlex.split(value)
            os.environ[key] = parts[0] if parts else ""
    if not os.environ.get("CAMERA_TRACKING_PASSWORD_HASH"):
        raise SystemExit("Configure an operator password before starting Docker.")
    cert = os.environ.get("TLS_CERT_FILE", "/run/tls/lan-cert.pem")
    key = os.environ.get("TLS_KEY_FILE", "/run/tls/lan-key.pem")
    if not Path(cert).is_file() or not Path(key).is_file():
        raise SystemExit("Missing TLS certificate/key. See README Docker instructions.")
    os.execvp("gunicorn", ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "120",
                          "--bind", "0.0.0.0:5000", "--certfile", cert, "--keyfile", key,
                          "web_app:create_app()"])


if __name__ == "__main__":
    main()
