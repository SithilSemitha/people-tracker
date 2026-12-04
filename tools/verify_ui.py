"""Optional browser check: pip install playwright; uses installed Microsoft Edge."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import tempfile
    from threading import Thread
    from unittest.mock import patch
    import cv2
    import numpy as np
    from playwright.sync_api import sync_playwright, expect
    from werkzeug.serving import make_server
    from face_identity import Face
    from main import Detection
    from web_app import create_app

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with patch.dict("os.environ", {"CAMERA_TRACKING_PASSWORD_HASH":""}):
            app = create_app(root)
        store = app.extensions["enrollment_store"]
        image = np.zeros((80,80,3), dtype=np.uint8)
        alex = np.array([1.,0.], dtype=np.float32)
        sam = np.array([0.,1.], dtype=np.float32)
        store.enroll("Alex", image, alex, role="employee", reference="E-014")
        store.enroll("Sam", image, sam, role="visitor", reference="Reception")
        server = make_server("127.0.0.1", 0, app, threaded=True)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch("web_app.load_model"), patch("web_app.track_people", return_value=[Detection((0,0,200,300),7)]), \
                 patch("web_app.FaceRecognizer") as recognizer, sync_playwright() as pw:
                recognizer.return_value.faces.return_value = [Face((10,10,35,35), alex)]
                browser = pw.chromium.launch(channel="msedge", headless=True,
                    args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"])
                context = browser.new_context(permissions=["camera"], viewport={"width":1440,"height":1000})
                page = context.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(f"http://127.0.0.1:{server.server_port}")
                expect(page.locator(".person-card")).to_have_count(2)
                visitor = page.locator(".person-card").filter(has=page.get_by_text("Sam", exact=False))
                visitor.get_by_role("button", name="Check in", exact=True).click()
                expect(visitor.get_by_role("button", name="Check out", exact=True)).to_be_visible()
                visitor.get_by_role("button", name="Check out", exact=True).click()
                expect(visitor.get_by_text("No active visit", exact=True)).to_be_visible()
                page.locator("#start-camera-1").click()
                expect(page.locator("#tracks-1")).to_contain_text("Alex", timeout=15000)
                expect(page.locator("#tracks-1")).to_contain_text("employee")
                page.locator("#refresh-sightings").click()
                expect(page.locator("#sightings-body")).to_contain_text("Alex")
                page.locator("#stop-camera-1").click()
                expect(page.locator("#tracks-1")).to_be_empty()
                # New enrollment stores the selected role, not an appearance inference.
                cv2.imwrite(str(root/"upload.jpg"), image)
                page.locator("#person-name").fill("Charlie")
                page.locator("#person-role").select_option("employee")
                page.locator("#person-image").set_input_files(root/"upload.jpg")
                page.get_by_role("button", name="Save selected image", exact=True).click()
                expect(page.locator(".person-card")).to_have_count(3)
                charlie = page.locator(".person-card").filter(has=page.get_by_text("Charlie", exact=False))
                expect(charlie.locator("select")).to_have_value("employee")
                charlie.locator("select").select_option("visitor")
                charlie.get_by_role("button", name="Save details", exact=True).click()
                expect(charlie.get_by_role("button", name="Check in", exact=True)).to_be_visible()
                output = Path("artifacts")
                output.mkdir(exist_ok=True)
                page.screenshot(path=str(output/"office-preview.png"), full_page=True)
                page.set_viewport_size({"width":390,"height":844})
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
                assert not errors, errors
                browser.close()
                print("Browser checks passed: enrollment, role update, visits, camera labels, sightings, stop and mobile layout.")
        finally:
            server.shutdown()
            thread.join()
            server.server_close()


if __name__ == "__main__":
    main()
