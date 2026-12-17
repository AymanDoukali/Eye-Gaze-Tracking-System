"""Download the MediaPipe face_landmarker.task model into models/."""
import urllib.request

from gazetrack.config import MODEL_TASK_PATH, MODEL_TASK_URL

if __name__ == "__main__":
    MODEL_TASK_PATH.parent.mkdir(exist_ok=True)
    if MODEL_TASK_PATH.exists():
        print(f"Already present: {MODEL_TASK_PATH}")
    else:
        urllib.request.urlretrieve(MODEL_TASK_URL, MODEL_TASK_PATH)
        print(f"Saved {MODEL_TASK_PATH} ({MODEL_TASK_PATH.stat().st_size / 1e6:.1f} MB)")
