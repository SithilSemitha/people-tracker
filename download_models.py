"""Download pinned OpenCV Zoo face models; no camera data is uploaded."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from face_identity import MODEL_DIR

MODELS = {
    "face_detection_yunet_2026may.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/47534e27c9851bb1128ccc0102f1145e27f23f98/models/face_detection_yunet/face_detection_yunet_2026may.onnx",
        "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"),
    "face_recognition_sface_2021dec.onnx": (
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    for filename, (url, expected) in MODELS.items():
        target = MODEL_DIR / filename
        if target.exists() and sha256(target.read_bytes()).hexdigest() == expected:
            print(f"Verified {target}")
            continue
        temporary = target.with_suffix(".download")
        print(f"Downloading {filename}...")
        try:
            with urlopen(url, timeout=120) as source, temporary.open("wb") as output:
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)
            if sha256(temporary.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Checksum mismatch for {filename}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Verified {target}")


if __name__ == "__main__":
    main()
