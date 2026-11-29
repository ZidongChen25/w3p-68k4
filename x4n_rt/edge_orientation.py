import cv2
import numpy as np

def fit_edge_nut(frames, cameras, part, kit):
    angles = np.arange(0.0, np.pi, np.deg2rad(5))
    angle = np.linspace(0, 2 * np.pi, 49)[:-1]
    vertices = np.arange(6) * np.pi / 3
    rim = np.stack((np.cos(angle), np.sin(angle)), axis=1) * (0.5 * kit['hole'])
    corners = np.stack((np.cos(vertices), np.sin(vertices)), axis=1) * kit['across_flats'] / np.sqrt(3)
    fractions = np.linspace(0, 1, 8, endpoint=False)[None, :, None]
    outline = (corners[:, None] * (1 - fractions) + np.roll(corners, -1, axis=0)[:, None] * fractions).reshape(-1, 2)
    profile = np.vstack((rim, outline))
    up = np.array([0.0, 0.0, 1.0])
    origin = part.pos.copy()
    origin[2] = kit['across_flats'] * 0.5
    maps = []
    for frame, cam in zip(frames, cameras):
        if frame is None:
            continue
        uv = cam.project(origin)[0]
        h, w = frame.shape[:2]
        if np.any(uv < 20) or np.any(uv > [w - 20, h - 20]):
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 35, 95)
        dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
        x, y = np.rint(uv).astype(int)
        scale = cam.K[0, 0] * kit['across_flats'] / np.linalg.norm(cam.pos - origin)
        radius = int(np.clip(1.1 * scale, 12, 80))
        x0, y0 = (max(0, x - radius), max(0, y - radius))
        patch = frame[y0:y + radius + 1, x0:x + radius + 1].astype(np.float32)
        lum = patch.mean(axis=2)
        bg = np.median(np.r_[lum[0], lum[-1], lum[:, 0], lum[:, -1]])
        mask = ((lum > max(58.0, bg + 26.0)) & (np.ptp(patch, axis=2) < 40.0)).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) > 0.17 * scale ** 2 and cv2.contourArea(c) < 2.0 * scale ** 2 and (cv2.pointPolygonTest(c, (float(x - x0), float(y - y0)), True) > -0.22 * scale)]
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2) + [x0 + 0.5, y0 + 0.5]
        directions = np.stack((np.cos(angle[::3]), np.sin(angle[::3])), axis=0)
        if cv2.contourArea(max(contours, key=cv2.contourArea)) > 1.55 * scale ** 2:
            upward = cam.project(origin + [0.0, 0.0, 0.01])[0] - uv
            directions = directions[:, upward @ directions >= -0.1 * np.linalg.norm(upward)]
        support = np.max(contour @ directions, axis=0)
        maps.append((dist, cam, support, directions))
    if len(maps) < 2:
        return None

    def search(angles, centre, steps):
        axes = np.stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)), axis=1)
        offsets = np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
        centres = np.tile(centre, (len(offsets), 1))
        centres[:, :2] += offsets
        sides = np.cross(up, axes)
        shape = profile[None, :, 0, None] * sides[:, None] + profile[None, :, 1, None] * up
        score = np.zeros((len(axes), len(centres)))
        by_view = []
        for dist, cam, support, directions in maps:
            sign = np.sign(axes @ (cam.pos - centre))
            near = shape + axes[:, None] * (sign * kit['thickness'] * 0.5)[:, None, None]
            points = near[:, None] + centres[None, :, None]
            uv = cam.project(points.reshape(-1, 3)).reshape(*points.shape[:-1], 2)
            uv = np.rint(uv).astype(int)
            h, w = dist.shape
            d = dist[uv[..., 1].clip(0, h - 1), uv[..., 0].clip(0, w - 1)]
            world_corners = corners[None, :, 0, None] * sides[:, None] + corners[None, :, 1, None] * up
            thick = axes[:, None] * kit['thickness'] * 0.5
            boundary = np.concatenate((world_corners + thick, world_corners - thick), axis=1)
            verts = boundary[:, None] + centres[None, :, None]
            projected = cam.project(verts.reshape(-1, 3)).reshape(*verts.shape[:-1], 2)
            predicted = np.max(projected @ directions, axis=-2)
            cost = 0.3 * np.minimum(d, 4.0).mean(axis=-1) + 0.7 * np.minimum(abs(predicted - support), 6.0).mean(axis=-1)
            by_view.append(cost)
            score += cost
        per_angle = score.min(axis=1)
        i, j = np.unravel_index(np.argmin(score), score.shape)
        return (angles[i], centres[j], per_angle / len(maps), sum((c[i, j] <= c.min() + 0.6 and c[i, j] < 2.65 for c in by_view)))
    yaw, centre, scores, agree = search(angles, origin, np.arange(-0.0061, 0.0062, 0.003))
    separate = np.abs(np.sin(angles - yaw)) > 0.45
    if agree < 2 or scores.min() > 2.1 or min(scores[separate]) - scores.min() < 0.09:
        return None
    fine_yaw, centre, _, agree = search(yaw + np.deg2rad(np.arange(-5, 6)), centre, np.arange(-0.002, 0.0021, 0.001))
    if agree < 2:
        return None
    return (centre, np.array([np.cos(fine_yaw), np.sin(fine_yaw), 0.0]))

def fit_leaning_bolt(views, cameras, part, fixture, block, kit):
    from scipy.optimize import least_squares
    from .scene import ALL_PARTS
    head = part.bolt_points()['head']
    local = fixture.to_local(head[:2])
    bounds = np.asarray([block['x'], block['y']]) * 0.001
    choices = [(sign * (local[i] - bounds[i, j]), i, j, sign) for i in range(2) for j, sign in enumerate((-1, 1))]
    _, i, j, sign = max(choices)
    face = local.copy()
    face[i] = bounds[i, j]
    n = np.zeros(2)
    n[i] = sign
    outward = np.r_[fixture.dir_world(n), 0.0]
    along = np.cross([0.0, 0.0, 1.0], outward)
    origin = np.r_[fixture.to_world(face), 0.0]
    length, hh, af, diam = (kit[k] for k in ('length', 'head_height', 'across_flats', 'diameter'))

    def shape(v):
        t, u = v
        c, s = (np.cos(t), np.sin(t))
        axis = s * outward - np.array([0.0, 0.0, c])
        side = -c * outward - np.array([0.0, 0.0, s])
        edge = origin + along * u + outward * (s * (length + hh) - 0.5 * c * (af - diam))
        centre = edge - 0.5 * (length + hh) * axis - 0.5 * af * side
        return (centre, axis)
    obs = []
    for view, cam in zip(views, cameras):
        near = cam.project(head)[0]
        candidates = [d for d in view.parts if ALL_PARTS[d.cls] == part.part_id and d.tip is not None and (d.score > 0.45) and (np.linalg.norm(d.uv - near) < 25)]
        if candidates:
            d = min(candidates, key=lambda d: np.linalg.norm(d.uv - near))
            obs.append((cam, d.uv, d.tip))
    if len(obs) < 2:
        return None

    def residual(v):
        p, a = shape(v)
        pts = np.stack([p + a * 0.5 * length, p - a * 0.5 * (length + hh)])
        return np.concatenate([(cam.project(pts) - [head, tip]).ravel() for cam, head, tip in obs])
    t0 = np.arccos(np.clip(-part.axis[2], 0, 1))
    fit = least_squares(residual, [np.clip(t0, 0.25, 1.15), 0.0], bounds=([0.18, -0.02], [1.25, 0.02]), loss='soft_l1', f_scale=1.0)
    p, a = shape(fit.x)
    if np.median(abs(fit.fun)) > 2.0 or np.linalg.norm(p - part.pos) > 0.01:
        return None
    return (p, a)
