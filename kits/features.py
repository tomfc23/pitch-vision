"""Jersey colour features shared by the runtime pipeline and experiments."""

import cv2


def torso_rgb(crop):
    h, w = crop.shape[:2]
    x0, x1 = int(w * 0.2), max(int(w * 0.8), int(w * 0.2) + 1)
    y0, y1 = int(h * 0.05), max(int(h * 0.55), int(h * 0.05) + 1)
    return crop[y0:y1, x0:x1]


def rgb_feature(crop):
    torso = torso_rgb(crop)
    hsv = cv2.cvtColor(torso, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grass = (h >= 35) & (h <= 85) & (s >= 40) & (v >= 40)
    pixels = torso[~grass]
    if len(pixels) < 10:
        pixels = torso.reshape(-1, 3)
    return (pixels.mean(axis=0) / 255.0).astype("float32")
