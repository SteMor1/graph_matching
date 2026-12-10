"""Is a room match ambiguous in the plan? Pure functions, no ROS: used offline (ambig_proto.py) and by the
matcher patch. A graph is given as rooms {id: (cx, cy)}, planes {id: (nx, ny, nz, d)} and edges [(a, b)]."""
import itertools, math
import numpy as np


def room_axes(rooms, planes, edges, ang_tol=math.radians(20)):
    """Per room: list of (axis angle in [0, pi), width or None) from its wall planes (n.x + d = 0)."""
    nbr = {}
    for a, b in edges:
        if a in rooms and b in planes: nbr.setdefault(a, []).append(b)
        if b in rooms and a in planes: nbr.setdefault(b, []).append(a)
    out = {}
    for r, c in rooms.items():
        walls = []  # (angle mod pi, side, |offset|)
        for p in nbr.get(r, []):
            nx, ny, _, d = planes[p]
            n = math.hypot(nx, ny)
            if n < 1e-6: continue
            off = -(nx * c[0] + ny * c[1] + d) / n          # wall position along (nx, ny)/n from the centre
            ang = math.atan2(ny, nx)
            u = (math.cos(ang), math.sin(ang))
            # direction from the centre to the wall
            dirv = (u[0] * off, u[1] * off)
            walls.append((math.atan2(dirv[1], dirv[0]) % math.pi, math.atan2(dirv[1], dirv[0]), abs(off)))
        axes = []
        for a, full, o in walls:
            for ax in axes:
                if abs((a - ax['a'] + math.pi / 2) % math.pi - math.pi / 2) < ang_tol:
                    ax['w'].append((full, o)); break
            else:
                axes.append({'a': a, 'w': [(full, o)]})
        res = []
        for ax in axes:
            sides = {}
            for full, o in ax['w']:          # the two opposite walls of an axis point opposite ways from the centre
                key = 0 if math.cos(full - ax['a']) > 0 else 1
                sides[key] = max(sides.get(key, 0.0), o)
            res.append((ax['a'], sides[0] + sides[1] if len(sides) == 2 else None))
        out[r] = res
    return out


def fit_se2(src, dst):
    """Rigid 2D fit dst ~ R src + t. Returns (yaw, t, max residual)."""
    S, D = np.asarray(src, float), np.asarray(dst, float)
    cs, cd = S.mean(0), D.mean(0)
    A, B = S - cs, D - cd
    yaw = math.atan2((A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum(), (A * B).sum())
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    t = cd - R @ cs
    res = np.linalg.norm((S @ R.T + t) - D, axis=1).max()
    return yaw, t, float(res)


def shapes_agree(ax_o, ax_p, yaw, ang_tol=math.radians(10), size_tol=0.75):
    for a, w in ax_o:
        if w is None: continue
        ar = (a + yaw) % math.pi
        hit = [wp for ap, wp in ax_p if abs((ar - ap + math.pi / 2) % math.pi - math.pi / 2) < ang_tol]
        if not hit: return False
        if all(wp is not None and abs(wp - w) > size_tol for wp in hit): return False
    return True


def alternatives(match, online, prior, centre_tol=0.5, size_tol=0.75, max_rooms=3):
    """match: [(prior_room, online_room)]. online / prior: (rooms, planes, edges).
    Returns the other assignments of the same online rooms to plan rooms that fit as well:
    [[(prior_room, online_room)], ...] (empty = not ambiguous). Only for 2..max_rooms rooms."""
    on_rooms = [o for _, o in match]
    if not (2 <= len(on_rooms) <= max_rooms): return []
    ro, po = online[0], prior[0]
    if any(o not in ro for o in on_rooms): return []
    axo, axp = room_axes(*online), room_axes(*prior)
    src = [ro[o] for o in on_rooms]
    found = tuple(p for p, _ in match)
    alts = []
    for cand in itertools.permutations(list(po), len(on_rooms)):
        if cand == found: continue
        yaw, t, res = fit_se2(src, [po[p] for p in cand])
        if res > centre_tol: continue
        if all(shapes_agree(axo.get(o, []), axp.get(p, []), yaw, size_tol=size_tol) for o, p in zip(on_rooms, cand)):
            alts.append([(p, o) for p, o in zip(cand, on_rooms)])
    return alts
