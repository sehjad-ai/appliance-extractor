"""Image quality check and cleanup (OpenCV)."""
import cv2
import numpy as np

BLUR_MIN = 40.0      # Laplacian variance below this = blurry (tune on your photos)
DARK_MIN = 35.0      # mean gray level below this = too dark


def assess(img: np.ndarray) -> dict:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    small = cv2.resize(gray, (800, max(int(h * 800 / w), 1)))
    blur = float(cv2.Laplacian(small, cv2.CV_64F).var())
    bright = float(gray.mean())
    return {
        "blur_score": round(blur, 1),
        "brightness": round(bright, 1),
        "poor": blur < BLUR_MIN or bright < DARK_MIN,
    }


def prepare(img: np.ndarray) -> np.ndarray:
    """Resize to a sensible OCR size and lift dark photos."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest > 1280:
        s = 1280 / longest
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    elif longest < 800:
        s = 1000 / longest
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    if cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() < 80:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
        img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return img


def rotate(img: np.ndarray, angle: int) -> np.ndarray:
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img
