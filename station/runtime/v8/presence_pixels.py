"""Native screw crops and pixel preprocessing shared by collection, training and V8."""

import cv2
import numpy as np

SIZE = 96
ANGLES = np.arange(48) * 2 * np.pi / 48
COS, SIN = np.cos(ANGLES).astype(np.float32), np.sin(ANGLES).astype(np.float32)
y, x = np.mgrid[:SIZE, :SIZE] - (SIZE - 1) / 2
MASK = np.hypot(x, y) <= 0.47 * SIZE
HOG = cv2.HOGDescriptor((SIZE, SIZE), (24, 24), (12, 12), (12, 12), 9)
NORMAL_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
NORMAL_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def roi(image, center, diameter):
    if center is None:
        return None, {}, '孔位未可靠定位'
    side = int(round(diameter * 1.55))
    x, y = center
    half = (side - 1) / 2
    if (
        side < 16
        or x - half < 0
        or y - half < 0
        or x + half >= image.shape[1]
        or y + half >= image.shape[0]
    ):
        return None, {}, '孔口出画或原图像素不足'
    patch = cv2.getRectSubPix(image, (side, side), (float(x), float(y)))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    axis = np.arange(side) - half
    disk = np.hypot(axis[:, None], axis) <= 0.34 * side
    inside = gray[disk]
    metrics = dict(
        luma=float(np.median(inside)),
        saturation=float(np.mean(inside >= 248)),
        shadow=float(np.mean(inside <= 7)),
        focus=float(cv2.Laplacian(gray, cv2.CV_32F)[disk].var()),
    )
    if metrics['saturation'] > 0.20:
        return patch, metrics, '孔口过曝'
    if metrics['shadow'] > 0.55:
        return patch, metrics, '孔内阴影过重'
    if metrics['focus'] < 18:
        return patch, metrics, '孔口模糊'
    return patch, metrics, ''


def canonical(patch):
    image = cv2.resize(patch, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    image[~MASK] = np.median(image[MASK], axis=0)
    return image


def gradients(patch):
    gray = cv2.cvtColor(canonical(patch), cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray[MASK], [8, 92])
    gray = np.clip((gray.astype(np.float32) - low) * (255 / max(32, high - low)), 0, 255).astype(
        np.uint8
    )
    return HOG.compute(gray).reshape(-1)


def cnn_inputs(patches):
    images = np.stack([canonical(p)[:, :, ::-1] for p in patches]).astype(np.float32) / 255
    return np.ascontiguousarray(((images - NORMAL_MEAN) / NORMAL_STD).transpose(0, 3, 1, 2))


def extract(image, gray, center, nearby=()):
    """Estimate diameter on the original image. Keep a context crop when the rim is inconclusive."""
    x, y = map(float, center)
    distances = [np.hypot(x - a, y - b) for a, b in nearby if (a, b) != (x, y)]
    limit = min(90.0, min(distances) * 0.48) if distances else 90.0
    radii = np.arange(5.0, max(6.0, limit), dtype=np.float32)[:, None]
    xs, ys = x + radii * COS, y + radii * SIN
    outer = cv2.remap(
        gray, xs + 2 * COS, ys + 2 * SIN, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    inner = cv2.remap(
        gray, xs - 2 * COS, ys - 2 * SIN, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    gradient = outer.astype(np.float32) - inner
    support = gradient > 10
    scores = np.percentile(gradient, 45, axis=1)
    scores[support.reshape(-1, 4, 12).mean(axis=2).min(axis=1) < 0.25] = -1
    index = int(np.argmax(scores))
    reliable = scores[index] >= 12 and index not in (0, len(radii) - 1)
    diameter = float(2 * radii[index, 0]) if reliable else min(40.0, max(16.0, limit))
    patch, quality, reason = roi(image, (x, y), diameter)
    return patch, diameter, quality, reason or ('' if reliable else '孔缘或尺寸不清')
