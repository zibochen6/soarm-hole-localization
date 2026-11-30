"""ArUco scene markers give a global similarity prior for right-wall registration.

Markers are taped to the base plate / table, never to the arm. The calibration
frame records their corners in reference coordinates; each live frame then
yields a scene transform that seeds part acquisition and gates gross pose
changes. Per-part anchor verification and hole-rim checks stay authoritative.
"""
import json

import cv2
import numpy as np

MARKER_DICT = cv2.aruco.DICT_4X4_50
MARKER_IDS = (0, 1, 2)
MIN_MARKERS = 2
MIN_CORNERS = 8
MAX_RESIDUAL = 3.0
SCALE_RANGE = (.94, 1.06)
MAX_ANGLE = 5.0
# Group transform vs scene prior: parts may sit slightly off the marker plane,
# so allow more drift than the marker fit itself before dropping a track.
GROUP_DRIFT_PX = 60.0
GROUP_SCALE_RANGE = (.85, 1.2)
GROUP_ANGLE_DEG = 12.0


def detector():
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(MARKER_DICT),
                                  cv2.aruco.DetectorParameters())


def detect(gray):
    corners, ids, _ = detector().detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.ravel(), corners)}


def similarity(source, target):
    matrix, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                                  ransacReprojThreshold=MAX_RESIDUAL, maxIters=64)
    if matrix is None:
        return None
    valid = inliers.ravel().astype(bool)
    if valid.sum() < MIN_CORNERS:
        return None
    src, dst = source[valid], target[valid]
    residual = float(np.max(np.linalg.norm(src @ matrix[:, :2].T + matrix[:, 2] - dst, axis=1)))
    scale = float(np.hypot(*matrix[0, :2]))
    angle = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, :2][0])))
    if residual > MAX_RESIDUAL or not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1] or abs(angle) > MAX_ANGLE:
        return None
    return dict(matrix=matrix, scale=scale, angle=angle, residual=residual,
                markers=int(valid.sum() // 4), corners=int(valid.sum()))


def load_calibration(root):
    path = root / 'markers.json'
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema') != 1 or data.get('dict') != '4x4_50':
        raise ValueError('标记标定文件版本不受支持')
    return {int(k): np.asarray(v, dtype=np.float64).reshape(4, 2)
            for k, v in data['markers'].items()}


def estimate(gray, calibration):
    """Return (matrix, info, reason). matrix None means no usable scene prior."""
    if not calibration:
        return None, None, '未标定场景标记'
    found = detect(gray)
    common = sorted(set(found) & set(calibration))
    if not common:
        # Markers fully hidden: silent fallback to part-only acquisition.
        return None, {'found': []}, ''
    if len(common) < MIN_MARKERS:
        return None, {'found': sorted(found)}, f'场景标记不足（{len(common)}/{MIN_MARKERS}）'
    source = np.concatenate([calibration[i] for i in common])
    target = np.concatenate([found[i] for i in common])
    fit = similarity(source, target)
    if fit is None:
        return None, {'found': sorted(found)}, '标记几何不一致或摆位越界'
    return fit['matrix'], fit, ''


def drift_ok(matrix, prior):
    if matrix is None or prior is None:
        return True
    centers = np.array([[720., 1280.], [400., 700.], [1000., 1900.]])
    a = centers @ matrix[:, :2].T + matrix[:, 2]
    b = centers @ prior[:, :2].T + prior[:, 2]
    if np.max(np.linalg.norm(a - b, axis=1)) > GROUP_DRIFT_PX:
        return False
    ratio = np.hypot(*matrix[0, :2]) / np.hypot(*prior[0, :2])
    angle = np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]) - np.arctan2(prior[1, 0], prior[0, 0]))
    return GROUP_SCALE_RANGE[0] <= ratio <= GROUP_SCALE_RANGE[1] and abs(angle) <= GROUP_ANGLE_DEG


def calibrate(gray, reference_hash):
    """Freeze the markers visible in an upright calibration frame."""
    found = detect(gray)
    if len(found) < MIN_MARKERS:
        raise ValueError(f'标定需要至少 {MIN_MARKERS} 个可见标记，当前 {len(found)} 个')
    data = {'schema': 1, 'dict': '4x4_50', 'reference': reference_hash,
            'markers': {str(i): found[i].round(2).tolist() for i in sorted(found)}}
    return data


def print_sheet(path, side_px=400):
    """Printable marker sheet (ids 0-2) for taping beside the base."""
    tiles = [cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(MARKER_DICT), i, side_px)
             for i in MARKER_IDS]
    margin = side_px // 4
    sheet = np.full((side_px + 2 * margin, len(tiles) * (side_px + margin) + margin), 255, np.uint8)
    for k, tile in enumerate(tiles):
        x = margin + k * (side_px + margin)
        sheet[margin:margin + side_px, x:x + side_px] = tile
    if not cv2.imwrite(str(path), sheet):
        raise OSError(f'无法保存标记打印图 {path}')
    return path