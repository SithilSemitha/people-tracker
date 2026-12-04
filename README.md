# Office employee and visitor tracking

## Docker Desktop on Windows

Use Linux containers. The image includes application code and models; personal data, passwords and certificates are mounted separately. Browser cameras need no USB passthrough into Docker. This image uses CPU inference.

Prepare models and operator settings:

```powershell
cd "D:\Camera tracking"
.\.venv\Scripts\python.exe download_models.py
.\.venv\Scripts\python.exe configure_office.py
```

Enter your Windows PC's LAN IPv4 address in the configuration helper (find it with `ipconfig`), rather than the old Linux IP. You may enter `localhost` for local use. Compose mounts `office.env` directly, preserving the password hash without variable interpolation.

With mkcert installed, create certificates for this PC. Replace the sample IP below with your actual Windows IP:

```powershell
mkcert -install
mkcert -cert-file lan-cert.pem -key-file lan-key.pem localhost 127.0.0.1 192.168.1.18
docker compose up -d --build
docker compose logs --tail 50 tracker
```

Open `https://localhost:5000/` locally or `https://YOUR_WINDOWS_IP:5000/` from another PC. Other PCs must trust the issuing root CA certificate. Share only `rootCA.pem`, never its private key. Stop any existing local app using port 5000 first. LAN access may require a Windows Firewall inbound TCP 5000 rule for the Private network profile.

The local `data` directory preserves enrolled people across container replacement. Back it up while stopped, and avoid running the host app and container against it simultaneously. On Linux hosts, UID 10001 must be able to write `data` and read mounted settings/certificates.

```powershell
docker compose stop
docker compose start
docker compose down
docker save -o office-tracker-image.tar office-tracker:local
```

`down` removes the container/network while retaining `data`. The exported image excludes enrollment data, operator credentials and TLS keys. Another host needs its own settings, TLS files and Compose file.

The browser app uses YOLO person detection and BoT-SORT with appearance features, role labels, trails, and people counts. The desktop entry point still uses ByteTrack and the **Q** quit control. OpenCV YuNet detects faces and SFace makes local embeddings. A name appears only after repeated face matches. Track IDs are temporary; after leaving and returning, a person needs fresh face evidence before their saved name appears. An uncertain or unseen face is shown as **Unknown**.

Browser frames are sent to the configured server for processing; enrollment data and sightings are stored there. On a Linux deployment, data therefore stays on that server, not on the browser PC. Neither entry point calls an external face recognition service. Run `download_models.py` to fetch and verify face models. Ultralytics can download missing YOLO weights; the supplied YOLO11 model uses native features for appearance tracking without an additional ReID download.

## Windows setup and run

From PowerShell:

```powershell
cd "D:\Camera tracking"
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_models.py
.\.venv\Scripts\python.exe web_app.py
```

Open `http://127.0.0.1:5000`, press **Find cameras**, and allow browser access. This reveals the device choices that some browsers hide until permission is granted. Choose a different device in each camera panel, then press **Start** for either or both. If only one device appears, check that both cameras are connected and available to the browser. Each feed has its own boxes, trails, count, and temporary track IDs. Press the relevant **Stop** button to release just that camera; Ctrl+C stops the server. To use the OpenCV desktop window instead, close the browser cameras and run:

```powershell
.\.venv\Scripts\python.exe main.py
```

If your environment has a low process memory limit and OpenBLAS reports allocation errors, set `$env:OPENBLAS_NUM_THREADS='1'` in that PowerShell session before running the commands.

## Linux setup and run

```bash
cd '/path/to/Camera tracking'
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python download_models.py
.venv/bin/python web_app.py
```

Open `http://127.0.0.1:5000` in a browser on the same machine. Choose two distinct video devices and start both panels to use two cameras. For the desktop window, stop the browser cameras and run `.venv/bin/python main.py`. Python 3.10 or newer and a webcam are required. The desktop mode also needs a graphical session. The first YOLO run may download its detection weights if `yolo11n.pt` is absent; this project already contains local weights. Two active cameras run two independent YOLO trackers and may reduce frame rate on a CPU.

## Enroll and manage people

In the browser app, enter a name (or select an existing person), choose **Capture from** Camera 1 or Camera 2, then press **Start multi-angle face scan**. Follow the five prompts for a front view, small left and right turns, and slight chin up and down tilts. Press **Capture this angle** at each prompt. A rejected view stays on the same step so you can try again. Each accepted view is saved immediately; **Stop scan** keeps views already saved. You can also use **Capture from selected camera** for one image, or choose a local image and press **Save selected image**. Each capture is accepted only if YuNet finds exactly one clear, usable face in the image. The face must be at least 48 pixels across and fully inside the image. A rejected capture is not stored.

This is a guided collection of 2D face views, not a true 3D depth scan. A standard color webcam, including a 4K webcam, does not supply a depth map. The recognizer compares each live face with the saved views, so several distinct angles can improve coverage, but matching accuracy still depends on lighting, face size, pose, and the camera image.

The **Saved people** list shows image counts. **Add images** selects a person for another capture. **Delete** removes the person's database record, embeddings, and all saved images. Old gallery photos created by the previous manual labeling version are indexed on startup only if each contains exactly one usable face. A photo that cannot be indexed remains listed with zero samples; add a new usable image to enable recognition.

The persistent data directory is `data/`: `people.sqlite3` stores names and embeddings; `images/` stores the intentionally enrolled images. Back up the whole `data/` directory while the app is stopped. Delete a person through the browser to remove their enrollment completely, or delete the entire `data/` directory while the app is stopped to clear all enrollments. `data/` and downloaded `models/` are excluded from Git.

## Recognition controls and limitations

Both `main.py` and `web_app.py` accept:

```text
--recognition-threshold FLOAT   Minimum SFace cosine similarity (web 0.45; desktop 0.363)
--recognition-interval N        Check faces every N frames (default 3)
--required-matches N           Consistent checks before naming a track (web 3; desktop 2)
```

The desktop similarity cutoff follows [OpenCV's published SFace example](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/sface.py). Higher similarity and more required matches reduce false names but increase Unknown results. A larger interval uses less CPU but delays recognition. Saving an image requests a face check on the next live frame. Matching also requires a 0.06 margin over the second best enrolled person. A name is cleared on contradictory face evidence, when its track disappears, and when two visible tracks claim the same enrollment. The browser app additionally clears identity during substantial box overlap or implausible position/scale changes. After the face is hidden, the browser app can retain the name as a tracked estimate for at most 15 seconds from its last face confirmation. This is a bounded estimate, not proof that a tracker ID has never switched people. Overlapping person boxes may leave a face unassociated and show Unknown. Faces too small, turned away, poorly lit, or partly occluded may not be recognized. Recognition is not perfectly accurate and must not be used as an access control or safety decision.

The desktop entry point also supports `--camera-index N`, `--list-cameras`, `--model PATH`, `--confidence FLOAT`, `--frame-size WIDTHxHEIGHT`, and `--no-trails`. The browser entry point supports `--port N` and `--model PATH`. Choose `--camera-index N` if the desktop camera picker does not find your device. A smaller frame or larger recognition interval can improve CPU speed.

The browser app shows a person only after a tracker ID has appeared in three consecutive frames, using a 0.55 minimum YOLO confidence. These defaults reduce brief false boxes, but a background object consistently mistaken for a person can still be detected. When running `web_app.py` directly, use `--confidence 0.7` to filter more aggressively or `--confirm-frames 5` to require a longer track; higher values can also hide small or distant people. With Gunicorn, pass `detection_confidence=0.7` or `confirm_frames=5` to `create_app(...)`. For LAN deployment, follow the operator password and HTTPS instructions below. The face threshold is a starting point, not a calibrated office accuracy guarantee. `create_app(identity_hold_seconds=0)` disables timed identity retention; values up to 60 seconds are supported. Keep one Gunicorn worker because trackers and camera leases live in process memory.

The face weights are pinned and SHA-256 checked by `download_models.py`: YuNet 2026may and SFace 2021dec from OpenCV Zoo. [YuNet's model directory](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) publishes an MIT license; [SFace's directory](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) publishes Apache 2.0. Review the model and training data rights for your specific commercial deployment. Ultralytics YOLO has its own [license terms](https://www.ultralytics.com/license).

## Verification

```bash
python -m py_compile main.py web_app.py face_identity.py download_models.py
python -m unittest discover -v
```

The automated tests use synthetic embeddings and mocked detections, so they do not measure recognition accuracy. For a webcam check:

1. Enroll Person A with several images, then confirm their name appears after a few face checks.
2. Have A leave long enough for their track to end. Have A return and confirm their saved name appears after fresh face checks, even with a new track ID.
3. Restart the app and repeat.
4. Repeat with two enrolled people and one unknown person in view; the unknown person should stay Unknown.

No images of unknown people are saved by the live recognition loop.


## Employee and visitor workflow

- Assign **Employee**, **Visitor**, or **Unclassified** explicitly during enrollment. Existing records migrate to Unclassified, retaining names, face images and IDs. A failed face match is **Unknown person**, never automatically a visitor.
- Use **Save details** to change a role/reference or disable recognition. A role change invalidates live identity for that person until fresh face evidence is seen. References are descriptive labels; P-number IDs are the unique internal identity.
- Registering a visitor does not check them in. Click **Check in** and choose 1?24 hours (default 12). Each visit receives a distinct V-number. Checkout or expiry ends the active visit. Their face can still be recognized, but the label explicitly says **no active visit**. Camera sightings do not automatically check a visitor in or out, and an active visit does not prove presence in the building.
- Green boxes indicate employees, blue boxes indicate registered visitors, and amber indicates unknown/unclassified identities. Live text distinguishes **Face match** from **Tracked estimate**. All enabled enrolled people are face-match candidates regardless of role; disabling a person removes them from matching.
- **Recent sightings** records first/last observed times and the last face-match time for each uninterrupted identified observation. It displays the person's current role. It is not a live location guarantee, and gaps create new observations. It shows the latest 100 observations in the last 30 days. Older sightings are purged on the next read/write. Enrollment images and visit history remain until the person is deleted. Deleting a person removes their samples, images, visits and sightings.
- Each of the two browser camera slots has one owner. A second browser cannot mix its frames into that slot. Stop releases it; an abandoned slot can be reclaimed after 30 seconds without a processed frame. This version does not distribute the live preview to other browsers.

BoT-SORT uses the bundled YOLO11 model's native features as appearance evidence; this is not a dedicated trained person ReID model or cross-camera identity handoff. A lost track requires fresh face evidence. CCTV RTSP ingestion, camera topology, cross-camera handoff, multiple operator roles and calibrated office accuracy are later work. This build is an operator-assisted prototype, not a certified access-control system.

## Upgrade the Linux server at 192.168.1.185

The prepared `office-update.tar.gz` contains application code only. It does not contain your data, certificates, environment file, models, or passwords.

From Windows PowerShell:

```powershell
cd "D:\Camera tracking"
scp office-update.tar.gz hs2@192.168.1.185:~/camera-tracking/
```

On Linux, first stop the current Gunicorn process with Ctrl+C. If it runs as a service instead, use `sudo systemctl stop camera-tracking`. Back up the data while it is stopped, then install the update:

```bash
cd ~/camera-tracking
umask 077
cp -a data "data-backup-$(date +%Y%m%d-%H%M%S)"
tar -xzf office-update.tar.gz
.venv/bin/python -m pip install -r requirements-server.txt
.venv/bin/python -m unittest discover -v
.venv/bin/python configure_office.py
```

The configuration helper asks for the server IP (default `192.168.1.185`), operator username (default `operator`), and a password of at least 12 characters. It writes an owner-readable `office.env` with a password hash. Do not commit this file. The browser uses an HTTP Basic sign-in prompt over your existing HTTPS connection. Network access is rejected until a password is configured. Local loopback development can run without it. Failed sign-ins are limited to eight per IP per minute; successful credential digests are cached for 60 seconds to avoid expensive password verification on every frame. This is one shared operator account; it is not a multi-user permission or audit system.

The service below is configured for your existing `/home/hs2/camera-tracking` directory and `lan-cert.pem` / `lan-key.pem` certificates:

```bash
sudo cp deploy/camera-tracking.service /etc/systemd/system/camera-tracking.service
sudo systemctl daemon-reload
sudo systemctl enable --now camera-tracking
sudo systemctl status camera-tracking
```

Open `https://192.168.1.185:5000/`, sign in, and hard-refresh the page (Ctrl+F5) to load the new camera-session code. Each PC still needs to trust the existing local CA certificate. Keep exactly one worker; changing the worker count can split tracking state and break camera ownership. To inspect a startup failure:

```bash
sudo journalctl -u camera-tracking -n 100 --no-pager
```

To run manually instead of using the service:

```bash
set -a
source ./office.env
set +a
.venv/bin/gunicorn --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:5000 --certfile lan-cert.pem --keyfile lan-key.pem 'web_app:create_app()'
```

## Verify before office use

Automated tests cover role migration, visit expiry, disabled identities, conflicting identities, face-hidden retention limits, camera ownership, authentication and deletion. The optional `tools/verify_ui.py` uses Playwright with installed Microsoft Edge and synthetic cameras/face results to exercise the browser workflow; install Playwright separately to run it. Synthetic tests do not measure identification accuracy.

Use representative recordings to check an empty room, multiple employees crossing, similar clothing, side/back views, a registered visitor without an active visit, a person leaving/re-entering, poor light, and camera interruption. Measure wrong identity assignments and missed people, not only whether a box is displayed. Tune the face threshold and detector on these recordings before trusting name labels. Camera geometry and occlusion thresholds are starting settings, and a tracker can still switch people without triggering them. Do not make automatic access decisions from a name label.
