import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def segment_roi(img):
    if img is None:
        return None, None

    resized = cv2.resize(img, (128, 128))
    blur = cv2.GaussianBlur(resized, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    lower = np.array([35, 50, 0])
    upper = np.array([110, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    hull_mask = np.zeros_like(mask)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 500:
            hull = cv2.convexHull(largest)
            cv2.drawContours(hull_mask, [hull], -1, 255, -1)
        else:
            hull_mask = mask.copy()
    else:
        hull_mask = mask.copy()

    h_img, w_img = hull_mask.shape
    center_mask = np.zeros_like(hull_mask)
    radius = int(min(h_img, w_img) * 0.35)
    cv2.circle(center_mask, (w_img // 2, h_img // 2), radius, 255, -1)

    final_mask = cv2.bitwise_and(hull_mask, center_mask)
    if np.sum(final_mask) == 0:
        final_mask = hull_mask.copy()

    if np.sum(final_mask) == 0:
        return None, None

    roi = cv2.bitwise_and(resized, resized, mask=final_mask)
    return roi, final_mask


def extract_hsv_features(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, _ = cv2.split(hsv)

    gray_mask = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = cv2.threshold(gray_mask, 1, 255, cv2.THRESH_BINARY)[1]

    hist_h = cv2.calcHist([h], [0], mask, [16], [0, 180])
    hist_h = cv2.normalize(hist_h, hist_h).flatten()

    hist_s = cv2.calcHist([s], [0], mask, [16], [0, 256])
    hist_s = cv2.normalize(hist_s, hist_s).flatten()

    return np.concatenate([hist_h, hist_s])


def extract_glcm_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = (gray / 16).astype(np.uint8)

    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=16,
        symmetric=True,
        normed=True,
    )

    contrast = graycoprops(glcm, "contrast").flatten()
    correlation = graycoprops(glcm, "correlation").flatten()
    energy = graycoprops(glcm, "energy").flatten()
    homogeneity = graycoprops(glcm, "homogeneity").flatten()

    return np.concatenate([contrast, correlation, energy, homogeneity])


def extract_features(img):
    """Menghasilkan 48 fitur: 32 HSV + 16 GLCM."""
    features = np.concatenate([
        extract_hsv_features(img),
        extract_glcm_features(img),
    ])
    if features.shape[0] != 48:
        raise ValueError(
            f"Jumlah fitur tidak sesuai: diharapkan 48, diperoleh {features.shape[0]}."
        )
    return features
