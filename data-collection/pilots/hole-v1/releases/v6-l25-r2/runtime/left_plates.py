"""Visual verification of the two left four-hole plates at the 450 px analysis scale."""

import cv2
import numpy as np

# Source: L-raised-c31a6c69e6.png, coordinates after resize to 450 x 800.
# The motor face sets the orientation of the wrist even when the wrist rotates.
MOTOR = np.float32([[93, 160], [42, 225], [76, 257], [128, 182]])
WRIST = {"L09": (26.5, 306), "L10": (46, 317), "L23": (36.5, 284), "L24": (54, 294)}
LINK = {
    "L14": (361, 380.6),
    "L15": (384.4, 386.9),
    "L16": (353.8, 405.6),
    "L17": (376.6, 410.9),
}

# Corner identity in the reference view: top-left, top-right, bottom-left, bottom-right.
PLATE_ORDER = {
    3: ("L23", "L24", "L09", "L10"),
    4: ("L11", "L12", "L13", "L25"),
    5: ("L14", "L15", "L16", "L17"),
}


def axes(q):
    across = (q[2] - q[1] + q[3] - q[0]) / 2
    along = (q[1] + q[2] - q[0] - q[3]) / 2
    return np.column_stack((across, along))


WRIST_UV = (np.float32(list(WRIST.values())) - MOTOR.mean(0)) @ np.linalg.inv(
    axes(MOTOR)
).T


def motor_faces(gray):
    faces = []
    for threshold in (40, 58, 77, 95):
        contours, _ = cv2.findContours(
            cv2.inRange(gray, 0, threshold), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 1100 < area < 18000:
                continue
            poly = cv2.approxPolyDP(contour, 0.036 * cv2.arcLength(contour, True), True)
            if (
                len(poly) != 4
                or not cv2.isContourConvex(poly)
                or area < 0.89 * cv2.contourArea(poly)
            ):
                continue
            q = poly[:, 0].astype("float32")
            if any(
                np.linalg.norm(old.mean(0) - q.mean(0)) < 3
                and abs(cv2.contourArea(old) / area - 1) < 0.15
                for old in faces
            ):
                continue
            faces.append(q)
    return faces


def round_centers(gray, expected, margin, scale):
    """Collect enclosed dark elliptic rims. Long wires and clipped rims cannot vote."""
    lo = np.maximum(0, np.floor(expected.min(0) - margin).astype(int))
    hi = np.minimum(gray.shape[::-1], np.ceil(expected.max(0) + margin).astype(int) + 1)
    if np.any(hi - lo < 8):
        return np.empty((0, 2))
    tile = gray[lo[1] : hi[1], lo[0] : hi[0]]
    response = cv2.morphologyEx(
        tile, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    )
    centers = []
    for level in (28, 46, 65):
        contours, _ = cv2.findContours(
            cv2.inRange(response, level, 255),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if x == 0 or y == 0 or x + w == tile.shape[1] or y + h == tile.shape[0]:
                continue
            if (
                min(w, h) < 4 * scale
                or max(w, h) > 17 * scale
                or min(w, h) / max(w, h) < 0.40
            ):
                continue
            area = cv2.contourArea(contour)
            if area < 0.43 * w * h or area > 0.94 * w * h:
                continue
            moments = cv2.moments(contour)
            center = lo + np.array([moments["m10"], moments["m01"]]) / area
            if not any(np.linalg.norm(center - c) < 2 for c in centers):
                centers.append(center)
    return np.array(centers).reshape(-1, 2)


def wrist_points(gray, existing):
    # Adjacent link or gripper evidence prevents an isolated dark screen or a similar
    # fastener cluster elsewhere in the station from seeding wrist identity.
    neighbors = [
        np.asarray(existing[n][0])
        for n in ("L07", "L08", "L03", "L04", "L05", "L06")
        if n in existing
    ]
    if not neighbors:
        return {}
    best = {}
    best_score = -np.inf
    for quad in motor_faces(gray):
        for offset in range(4):
            q = np.roll(quad, offset, axis=0)
            transform = axes(q)
            width, length = np.linalg.norm(transform, axis=0)
            scale = length / np.linalg.norm(axes(MOTOR)[:, 1])
            if not (0.63 < scale < 1.65 and 1.15 < length / max(1, width) < 2.5):
                continue
            expected = WRIST_UV @ transform.T + q.mean(0)
            distances = np.linalg.norm(expected.mean(0) - neighbors, axis=1)
            if distances.min() > 178 * scale:
                continue
            centers = round_centers(gray, expected, 32 * scale, scale)
            if len(centers) < 2:
                continue
            # Fit the shared displacement using candidate screw rims. Accept partial
            # occlusion only when the remaining three corners independently agree.
            for shift in (centers[:, None, :] - expected).reshape(-1, 2):
                travel = np.linalg.norm(shift)
                if travel > 25 * scale:
                    continue
                dist = np.linalg.norm((expected + shift)[:, None, :] - centers, axis=2)
                which = dist.argmin(1)
                err = dist.min(1)
                valid = err < 5.2 * scale
                n = valid.sum()
                matched_existing = any(
                    ok
                    and name in existing
                    and np.linalg.norm(existing[name][0] - centers[index]) < 3 * scale
                    for name, index, ok in zip(WRIST, which, valid)
                )
                if n < (2 if matched_existing else 3) or len(set(which[valid])) != n:
                    continue
                score = n - 0.045 * err[valid].mean() / scale - 0.015 * travel / scale
                if score > best_score:
                    best_score = score
                    best = {
                        name: centers[j]
                        for name, j, ok in zip(WRIST, which, valid)
                        if ok
                    }
    return best


def complete_link(gray, group):
    missing = [name for name in LINK if name not in group]
    if len(missing) > 1:
        return {}
    # The upper outer hole often touches the cable in the low-resolution view.
    name = missing[0] if missing else "L15"
    known = [n for n in LINK if n != name]
    source = np.float32([LINK[n] for n in known])
    found = np.float32([group[n][0] for n in known])
    mat, _ = cv2.estimateAffinePartial2D(source, found, method=cv2.LMEDS)
    if mat is None:
        return {}
    scale = np.linalg.norm(mat[0, :2])
    if (
        not 0.62 < scale < 1.65
        or np.max(np.linalg.norm(source @ mat[:, :2].T + mat[:, 2] - found, axis=1))
        > 3.5
    ):
        return {}
    point = mat[:, :2] @ LINK[name] + mat[:, 2]
    centers = round_centers(gray, point.reshape(1, 2), 16 * scale, scale)
    near = [p for p in centers if np.linalg.norm(point - p) < 5.5 * scale]
    if len(near) == 1:
        return {name: near[0]}
    center = rim_center(gray, point, scale)
    return {name: center} if center is not None and not near else {}


def rim_center(gray, p, scale):
    # Compare opposing sectors so that a long dark edge can't supply all the votes.
    x, y = np.rint(p).astype(int)
    pad = round(16 * scale)
    if (
        x - pad < 0
        or y - pad < 0
        or x + pad >= gray.shape[1]
        or y + pad >= gray.shape[0]
    ):
        return None
    tile = cv2.GaussianBlur(
        gray[y - pad : y + pad + 1, x - pad : x + pad + 1], (3, 3), 0.8
    ).astype("float32")
    dirs = np.column_stack(
        (np.cos(np.arange(12) * np.pi / 6), np.sin(np.arange(12) * np.pi / 6))
    )
    spread = round(5 * scale)
    gy, gx = np.mgrid[-spread : spread + 1, -spread : spread + 1]
    offsets = np.column_stack((gx.ravel(), gy.ravel()))
    cand = offsets + pad
    best_score = 0
    best = None
    for radius in (4 * scale, 5.5 * scale, 7 * scale):

        def sample(r):
            q = np.rint(cand[:, None, :] + dirs * (radius * r)).astype(int)
            return tile[q[:, :, 1], q[:, :, 0]]

        growth = sample(1.35) - sample(0.70)
        paired = np.minimum(growth[:, :6], growth[:, 6:])
        strong = (growth > 9).sum(1)
        score = np.median(growth, axis=1) - 1.6 * np.linalg.norm(offsets, axis=1)
        score[(strong < 8) | ((paired > 7).sum(1) < 3)] = 0
        i = score.argmax()
        if score[i] > max(best_score, 14):
            best_score = score[i]
            best = np.array([x, y]) + offsets[i]
    return best


def narrow_rim_above_wire(gray, color, expected, down, scale):
    """Find the exposed, narrow lip of a foreshortened hole just above a cable."""
    height, width = gray.shape
    margin = int(np.ceil(15 * scale)) + 3
    if any(p < margin or p >= bound - margin for p, bound in zip(expected, (width, height))):
        return None
    normal = np.array([down[1], -down[0]])
    # Require an actual red cable below the hole in this frame.
    wire_area = np.array([expected + scale * (s * down + t * normal)
                          for s in range(4, 14) for t in range(-5, 6)])
    wx, wy = np.rint(wire_area).astype(int).T
    blue, green, red = color[wy, wx].astype(float).T
    if np.count_nonzero((red - np.maximum(blue, green) > 35) & (red > 1.3 * green)) < 8:
        return None
    shifts = np.array([(x, y) for x in range(-2, 3) for y in range(-2, 3)])
    centers = expected + shifts
    strip = centers[:, None] + np.arange(-2, 3)[None, :, None] * scale * down

    def sample(coords):
        xs, ys = np.rint(coords).astype(int).transpose(2, 0, 1)
        return gray[ys, xs].astype(float)

    core = sample(strip)
    flanks = np.minimum(sample(strip - 4 * scale * normal), sample(strip + 4 * scale * normal))
    contrast = flanks - core
    cap = sample(strip - 7 * scale * down).mean(1) - core.mean(1)
    score = np.median(contrast, axis=1) - 2 * np.linalg.norm(shifts, axis=1)
    score[((contrast > 14).sum(1) < 4) | (np.median(flanks, axis=1) < 110) | (cap < 15)] = 0
    best = score.argmax()
    return (expected + centers[best]) / 2 if score[best] >= 19 else None


def verified_plate(gray, order, raw, existing, color=None):
    """Verify a four-screw plate against pixels and the other corners in this frame."""
    seeds = {n: xy for n, (xy, conf) in raw.items() if conf >= .65}
    if len(seeds) < 3:
        return {}
    # Opposite corners sum to the same position on a locally affine plate.
    signs = (1, -1, -1, 1)
    layout = [seeds.get(n) for n in order]
    if len(seeds) == 3:
        j = next(i for i, p in enumerate(layout) if p is None)
        layout[j] = -sum(signs[k] * p for k, p in enumerate(layout) if k != j) / signs[j]
    a, b, c, d = layout
    across, down = (b - a + d - c) / 2, (c - a + d - b) / 2
    width, height = np.linalg.norm(across), np.linalg.norm(down)
    if not (7 <= width <= 45 and 7 <= height <= 45 and .43 < width / height < 2.3):
        return {}
    sine = (across[0] * down[1] - across[1] * down[0]) / (width * height)
    if sine < .52 or np.linalg.norm(a + d - b - c) > .48 * min(width, height):
        return {}
    scale = float(np.clip((width + height) / 44, .65, 1.55))
    enclosed = round_centers(gray, np.array(layout), 11 * scale, scale)

    def measured(seed):
        if len(enclosed):
            dist = np.linalg.norm(enclosed - seed, axis=1)
            nearest = int(dist.argmin())
            if dist[nearest] < 5.5 * scale:
                return enclosed[nearest]
        return rim_center(gray, seed, scale)

    anchors = {}
    for name, seed in seeds.items():
        if name in existing and np.linalg.norm(existing[name][0] - seed) <= 5:
            anchors[name] = np.asarray(existing[name][0])
            continue
        position = measured(seed)
        if position is not None:
            anchors[name] = position
    if len(anchors) < 3:
        return {}
    verified = {}
    for j, name in enumerate(order):
        if name not in raw:
            continue
        if name in existing and existing[name][1] in {"both", "reference", "plate"}:
            if np.linalg.norm(existing[name][0] - raw[name][0]) <= 7 * scale:
                continue
        others = [(signs[k], anchors[n]) for k, n in enumerate(order) if k != j and n in anchors]
        point = anchors.get(name)
        if len(others) == 3:
            projection = -sum(sign * p for sign, p in others) / signs[j]
            if np.linalg.norm(projection - raw[name][0]) > max(8, 8 * scale):
                continue
            refined = measured(projection)
            if refined is not None and np.linalg.norm(refined - projection) <= 5.5 * scale:
                point = refined
            if (color is not None and order == PLATE_ORDER[5] and j < 2
                    and width < .9 * height and raw[name][1] >= .85):
                seed = (projection + raw[name][0]) / 2
                exposed = narrow_rim_above_wire(gray, color, seed, down / height, scale)
                if exposed is not None:
                    point = exposed
        if point is not None and np.linalg.norm(point - raw[name][0]) <= max(7, 7 * scale):
            # A wire can pull the rim estimate to one edge of a screw.
            verified[name] = .78 * point + .22 * raw[name][0]
    return verified
