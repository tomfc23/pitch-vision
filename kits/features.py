"""Jersey colour features shared by the runtime pipeline and experiments."""


def torso_rgb(crop):
    h, w = crop.shape[:2]
    x0, x1 = int(w * 0.2), max(int(w * 0.8), int(w * 0.2) + 1)
    y0, y1 = int(h * 0.05), max(int(h * 0.55), int(h * 0.05) + 1)
    return crop[y0:y1, x0:x1]


def rgb_feature(crop):
    torso = torso_rgb(crop)
    r, g, b = torso[..., 0].astype(int), torso[..., 1].astype(int), torso[..., 2].astype(int)
    keep = ~((g > r + 15) & (g > b + 15))
    pixels = torso[keep] if keep.sum() >= 10 else torso.reshape(-1, 3)
    return (pixels.mean(axis=0) / 255.0).astype("float32")
