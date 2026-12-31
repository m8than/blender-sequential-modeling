"""modelkit - high-level modelling helpers + automatic QA for Blender 5.x.

Conventions: metres, Z up, model faces -Y (front), sits on z=0, centred on x=0.
Rotations are degrees. Colours are "#RRGGBB" as seen on screen (converted for you).
Re-using an object name replaces the old object, so scripts can be re-run safely.
"""
import bmesh
import bpy
import fnmatch
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import sys
import time
import traceback

import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import tessellate_polygon

VERSION = "3.8-sequential"
ROUNDS = 4  # builds with a changed script that one part may use
_S = {}


def _reset_state():
    _S.clear()
    _S.update(col=None, spec=None, view=dict(az=35, el=18, lens=70, aspect=4 / 3), studio=dict(), ref=None, part=None, solo=False, project=None, ns=None, pins={}, notes=[], fit=None)


_reset_state()

# --------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------


def _v3(p, what="point"):
    try:
        v = tuple(float(c) for c in p)
    except TypeError:
        raise TypeError(f"{what} must be (x, y, z), got {p!r}")
    if len(v) != 3:
        raise ValueError(f"{what} must have 3 numbers, got {p!r}")
    return v


def _objs(o):
    """Accept an object, a name, a pattern with * anywhere, or a list of those."""
    if o is None:
        return []
    if isinstance(o, bpy.types.Object):
        return [o]
    if isinstance(o, str):
        if "*" in o:
            found = [x for x in bpy.data.objects if fnmatch.fnmatchcase(x.name, o) and not x.get("mk_studio")]
        else:
            found = [bpy.data.objects[o]] if o in bpy.data.objects else []
        if not found:
            near = [x.name for x in bpy.data.objects if o.strip("*").lower()[:4] in x.name.lower()][:8]
            raise KeyError(f"no object called {o!r}. Similar names: {near}")
        return found
    out = []
    for x in o:
        out += _objs(x)
    return out


def _link(o):
    (_S["col"] or bpy.context.scene.collection).objects.link(o)


def _remove(o):
    data = o.data
    bpy.data.objects.remove(o, do_unlink=True)
    if data is not None and data.users == 0 and isinstance(data, bpy.types.Mesh):
        bpy.data.meshes.remove(data)


class group:
    """with group("Frame"): ... puts every object made inside into that collection."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.prev = _S["col"]
        col = bpy.data.collections.get(self.name) or bpy.data.collections.new(self.name)
        if col.name not in bpy.context.scene.collection.children:
            bpy.context.scene.collection.children.link(col)
        _S["col"] = col
        return col

    def __exit__(self, *a):
        _S["col"] = self.prev


_AXIS = {
    "Z": Matrix.Identity(4),
    "-Z": Matrix.Rotation(math.pi, 4, "X"),
    "X": Matrix.Rotation(math.pi / 2, 4, "Y"),
    "-X": Matrix.Rotation(-math.pi / 2, 4, "Y"),
    "Y": Matrix.Rotation(-math.pi / 2, 4, "X"),
    "-Y": Matrix.Rotation(math.pi / 2, 4, "X"),
}


def _axis(a):
    a = str(a).upper().replace("+", "")
    if a not in _AXIS:
        raise ValueError(f"axis must be one of {list(_AXIS)}, got {a!r}")
    return _AXIS[a]


def _finish(name, verts, faces, at, rot, anchor, mat, bevel=0.0, seg=3, angle=35.0, xform=None):
    old = bpy.data.objects.get(name)
    if old:
        if old.get("mk_part", "") != (_S["part"] or ""):
            raise ValueError(f"{name!r} already exists in part {old.get('mk_part')!r}. Start every object name with its own part name.")
        _remove(old)
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
    if xform is not None:
        me.transform(xform)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if len(bm.faces) and all(e_.is_manifold for e_ in bm.edges) and bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    co = np.array([v.co for v in me.vertices]) if len(me.vertices) else np.zeros((1, 3))
    lo, hi = co.min(0), co.max(0)
    mid = (lo + hi) / 2
    if anchor == "center":
        off = mid
    elif anchor == "bottom":
        off = np.array([mid[0], mid[1], lo[2]])
    elif anchor == "top":
        off = np.array([mid[0], mid[1], hi[2]])
    elif anchor == "origin":
        off = np.zeros(3)
    else:
        raise ValueError('anchor must be "center", "bottom", "top" or "origin"')
    me.transform(Matrix.Translation(-Vector(off)))
    o = bpy.data.objects.new(name, me)
    o["mk"] = 1
    o["mk_part"] = _S["part"] or ""
    o.location = _v3(at, "at")
    o.rotation_euler = Euler([math.radians(a) for a in _v3(rot, "rot")])
    _link(o)
    _shade(me, angle)
    if bevel and bevel > 0:
        _bevel(o, bevel, seg)
    if mat is not None:
        paint(o, mat)
    return o


def _shade(me, angle=35.0):
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(angle))


def _bevel(o, width, seg=3):
    b = o.modifiers.get("Bevel") or o.modifiers.new("Bevel", "BEVEL")
    b.width = width
    b.segments = seg
    b.limit_method = "ANGLE"
    b.angle_limit = math.radians(35)
    b.miter_outer = "MITER_ARC"
    b.harden_normals = True
    return o


def bevel(obj, width, seg=3):
    """Set the edge rounding (metres) of existing objects. width=0 removes it."""
    for o in _objs(obj):
        if width <= 0:
            m = o.modifiers.get("Bevel")
            if m:
                o.modifiers.remove(m)
        else:
            _bevel(o, width, seg)
    return obj


def _auto_bevel(dims):
    d = sorted(abs(x) for x in dims)
    return min(0.12 * d[0], 0.02 * d[2])


def _eval_mesh(o):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    return bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)


def _model_objects():
    return [o for o in bpy.context.scene.objects
            if o.type in {"MESH", "CURVE", "FONT", "SURFACE", "META"} and not o.get("mk_studio") and not o.hide_render]


def _world_pts(o, dg):
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    m = np.array(o.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def bounds(obj=None):
    """World bounding box -> dict(min, max, size, center). No argument = whole model."""
    objs = [o for o in _objs(obj) if o.type != "CURVES"] if obj is not None else _model_objects()  # hair has no surface to measure
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    pts = [p for p in (_world_pts(o, dg) for o in objs) if len(p)]
    if not pts:
        raise ValueError("bounds(): nothing to measure")
    lo = np.min([p.min(0) for p in pts], axis=0)
    hi = np.max([p.max(0) for p in pts], axis=0)
    r = lambda a: tuple(round(float(x), 5) for x in a)
    return dict(min=r(lo), max=r(hi), size=r(hi - lo), center=r((lo + hi) / 2))


# --------------------------------------------------------------------------
# 2D / path helpers (return lists of points)
# --------------------------------------------------------------------------


def fillet(pts, r, closed=False, n=6):
    """Round the corners of a 2D or 3D polyline with radius r (number, or one per point)."""
    P = [np.array(p, float) for p in pts]
    N = len(P)
    rs = list(r) if hasattr(r, "__len__") else [r] * N
    out = []
    for i, p in enumerate(P):
        if (not closed and i in (0, N - 1)) or rs[i] <= 0:
            out.append(p)
            continue
        a, b = P[(i - 1) % N] - p, P[(i + 1) % N] - p
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        if la < 1e-9 or lb < 1e-9:
            continue
        a, b = a / la, b / lb
        ang = math.acos(max(-1, min(1, float(a @ b))))
        if ang > math.radians(176) or ang < math.radians(2):
            out.append(p)
            continue
        t = min(rs[i] / math.tan(ang / 2), 0.48 * la, 0.48 * lb)
        for k in range(n + 1):
            u = k / n
            # rational quadratic = true circular arc
            w = math.sin(ang / 2)
            c0, c1, c2 = (1 - u) ** 2, 2 * u * (1 - u) * w, u * u
            out.append((c0 * (p + a * t) + c1 * p + c2 * (p + b * t)) / (c0 + c1 + c2))
    return [tuple(float(c) for c in q) for q in out]


def curve(pts, n=48, closed=False):
    """Smooth curve through the given 2D/3D points (Catmull-Rom), n samples."""
    return [tuple(map(float, p)) for p in _catmull(np.array(pts, float), n, closed)[0]]


def _catmull(P, n, closed):
    N = len(P)
    if N < 3:
        t = np.linspace(0, 1, max(2, n))[:, None]
        return P[0] * (1 - t) + P[-1] * t, t[:, 0] * (N - 1)
    segs = N if closed else N - 1
    lens = np.array([np.linalg.norm(P[(i + 1) % N] - P[i]) for i in range(segs)]) + 1e-12
    cum = np.concatenate([[0], np.cumsum(lens)])
    s = np.linspace(0, cum[-1], n + 1)[:-1] if closed else np.linspace(0, cum[-1], n)
    out, par = [], []
    for d in s:
        i = min(int(np.searchsorted(cum, d, side="right") - 1), segs - 1)
        u = (d - cum[i]) / lens[i]
        p1, p2 = P[i % N], P[(i + 1) % N]
        p0 = P[(i - 1) % N] if closed or i > 0 else 2 * p1 - p2
        p3 = P[(i + 2) % N] if closed or i + 2 < N else 2 * p2 - p1
        d0, d1, d2 = (max(np.linalg.norm(q) ** 0.5, 1e-6) for q in (p1 - p0, p2 - p1, p3 - p2))
        m1 = ((p1 - p0) / d0 - (p2 - p0) / (d0 + d1) + (p2 - p1) / d1) * d1
        m2 = ((p2 - p1) / d1 - (p3 - p1) / (d1 + d2) + (p3 - p2) / d2) * d1
        a = 2 * p1 - 2 * p2 + m1 + m2
        b = -3 * p1 + 3 * p2 - 2 * m1 - m2
        out.append(((a * u + b) * u + m1) * u + p1)
        par.append(i + u)
    return np.array(out), np.array(par)


def _fair(P, tol, n=201):
    """The smoothest curve that stays within tol of measured points. Removes reading noise, keeps real bends and corners."""
    P = np.asarray(P, float)
    D = _catmull(P, n, False)[0]
    if len(P) < 6 or tol <= 0:
        return D
    # true turning, measured over a window wide enough to ignore single wrong points
    k = max(4, n // 14)
    turn = np.zeros(n)
    for i in range(k, n - k):
        a, b = D[i] - D[i - k], D[i + k] - D[i]
        turn[i] = abs(math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b)))
    v = 1.0 / (1.0 + (turn / math.radians(17)) ** 4)
    D3 = np.zeros((n - 3, n))
    for i in range(n - 3):
        D3[i, i:i + 4] = (-1, 3, -3, 1)
    vv = np.minimum(v[1:-2], v[2:-1])
    Q = D3.T @ (D3 * vv[:, None])
    w = np.ones(n)
    w[0] = w[-1] = 1e6
    lo, hi, best = -2.0, 9.0, D
    for _ in range(18):
        mid = (lo + hi) / 2
        X = np.linalg.solve(np.diag(w) + 10 ** mid * Q, D * w[:, None])
        if np.linalg.norm(X - D, axis=1).max() <= tol:
            lo, best = mid, X
        else:
            hi = mid
    return best


def rib(k, t0, t1, width, height):
    """For trace(press=[...]): a rounded rib pressed into the surface. k = position across, 0 = edge_a, 1 = edge_b, or (k at start, k at end).
    t0, t1 = start and end along the edges (0..1). width, height in metres; negative height = groove."""
    return ("rib", k if hasattr(k, "__len__") else (k, k), min(t0, t1), max(t0, t1), float(width), float(height))


def panel(k0, k1, t0, t1, height, edge=None, corner=None):
    """For trace(press=[...]): a flat raised (or, with negative height, sunk) field with soft borders, between k0..k1 across and t0..t1 along."""
    return ("panel", (min(k0, k1), max(k0, k1)), min(t0, t1), max(t0, t1), edge, float(height), corner)


def _press(press, u, t, L, length):
    """Height of all pressed features at across position u (0..1), along position t."""
    h = np.zeros(len(u))
    for q in press:
        if q[0] == "rib":
            _, (ka, kb), t0, t1, wid, hh = q
            kk = ka + (kb - ka) * np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1)
            along = max(t0 - t, 0.0, t - t1) * length
            d = np.sqrt(((u - kk) * L) ** 2 + along ** 2) / (wid / 2)
            x = np.clip((1.0 - d) / 0.7, 0, 1)
        else:
            _, (k0, k1), t0, t1, edge, hh, corner = q
            e = edge or max(1.6 * abs(hh), 1e-6)
            a = np.maximum((k0 - u) * L, (u - k1) * L)
            b = np.full(len(u), max(t0 - t, t - t1) * length)
            r = corner if corner is not None else min(0.18 * (k1 - k0) * L, 0.4 * (t1 - t0) * length)
            sd = np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0)) + np.minimum(np.maximum(a + r, b + r), 0) - r
            x = np.clip(-sd / e, 0, 1)
        f = hh * x * x * (3 - 2 * x)
        h = np.where(np.abs(f) > np.abs(h), f, h)
    return h


def rrect(w, h, r=0.0, n=6):
    """Rounded-rectangle outline centred on 0,0."""
    p = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    return fillet(p, min(r, 0.499 * min(w, h)), closed=True, n=n) if r > 0 else p


def ellipse(w, h=None, n=64, power=2.0):
    """Ellipse outline; power>2 gives a squarer superellipse."""
    h = w if h is None else h
    out = []
    for i in range(n):
        t = 2 * math.pi * i / n
        c, s = math.cos(t), math.sin(t)
        out.append((w / 2 * math.copysign(abs(c) ** (2 / power), c), h / 2 * math.copysign(abs(s) ** (2 / power), s)))
    return out


def gear(teeth, r, depth, n=1):
    """Gear outline: outer radius r, tooth depth."""
    out = []
    for i in range(teeth):
        for f, rr in ((0.0, r - depth), (0.22, r - depth), (0.34, r), (0.66, r), (0.78, r - depth)):
            a = 2 * math.pi * (i + f) / teeth
            out.append((rr * math.cos(a), rr * math.sin(a)))
    return out


def _pchip(x, y, xq):
    """Monotone cubic interpolation: smooth, never overshoots."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 2:
        return np.interp(xq, x, y)
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros_like(y)
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    m[0], m[-1] = d[0], d[-1]
    i = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, len(x) - 2)
    t = (xq - x[i]) / h[i]
    return ((1 + 2 * t) * (1 - t) ** 2 * y[i] + t * (1 - t) ** 2 * h[i] * m[i]
            + t * t * (3 - 2 * t) * y[i + 1] + t * t * (t - 1) * h[i] * m[i + 1])


# --------------------------------------------------------------------------
# solid builders
# --------------------------------------------------------------------------


def box(name, size, at=(0, 0, 0), mat=None, bevel=None, rot=(0, 0, 0), taper=1.0, anchor="center", seg=3):
    """Rounded box. size=(x,y,z). taper = top scale (number or (x,y)): 0.8 narrows the top."""
    x, y, z = (s / 2 for s in _v3(size, "size"))
    tx, ty = taper if hasattr(taper, "__len__") else (taper, taper)
    v = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z),
         (-x * tx, -y * ty, z), (x * tx, -y * ty, z), (x * tx, y * ty, z), (-x * tx, y * ty, z)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    bv = _auto_bevel(size) if bevel is None else bevel
    return _finish(name, v, f, at, rot, anchor, mat, bv, seg)


def _ring_faces(rows, cols, close_rows=False):
    f = []
    for i in range(rows if close_rows else rows - 1):
        j = (i + 1) % rows
        for k in range(cols):
            l = (k + 1) % cols
            f.append((i * cols + k, i * cols + l, j * cols + l, j * cols + k))
    return f


def cyl(name, r, h, at=(0, 0, 0), mat=None, axis="Z", r2=None, hole=0.0, bevel=None, sides=64,
        rot=(0, 0, 0), anchor="center"):
    """Cylinder/cone/pipe. r=bottom radius, r2=top radius, hole=inner radius (makes a ring/pipe)."""
    r2 = r if r2 is None else r2
    if hole >= min(x for x in (r, r2) if x > 0):
        raise ValueError(f"cyl {name}: hole {hole} must be smaller than the radius")
    a = [2 * math.pi * i / sides for i in range(sides)]
    prof = [(r, -h / 2), (r2, h / 2)]
    if hole > 0:
        prof += [(hole, h / 2), (hole, -h / 2)]
    v = [(rr * math.cos(t), rr * math.sin(t), z) for rr, z in prof for t in a]
    f = _ring_faces(len(prof), sides, close_rows=hole > 0)
    if not hole:
        f += [tuple(reversed(range(sides))), tuple(range(sides, 2 * sides))]
    wall = (min(r, r2) - hole) if hole else 2 * max(min(r, r2), 0.3 * max(r, r2))
    bv = _auto_bevel((wall, 2 * max(r, r2), h)) if bevel is None else bevel
    return _finish(name, v, f, at, rot, anchor, mat, bv, 3, xform=_axis(axis))


def ball(name, size, at=(0, 0, 0), mat=None, power=2.0, rot=(0, 0, 0), anchor="center", n=48):
    """Ellipsoid. size = diameter or (x,y,z). power 2=sphere, 3-5 = soft rounded box (superellipsoid)."""
    sx, sy, sz = (size,) * 3 if not hasattr(size, "__len__") else _v3(size, "size")
    e = 2 / power
    sp = lambda x: math.copysign(abs(x) ** e, x)
    v = [(0, 0, -sz / 2)]
    rows = n // 2
    for i in range(1, rows):
        p = -math.pi / 2 + math.pi * i / rows
        for k in range(n):
            t = 2 * math.pi * k / n
            v.append((sx / 2 * sp(math.cos(p)) * sp(math.cos(t)), sy / 2 * sp(math.cos(p)) * sp(math.sin(t)), sz / 2 * sp(math.sin(p))))
    v.append((0, 0, sz / 2))
    f = [tuple(i + 1 for i in q) for q in _ring_faces(rows - 1, n)]
    top = 1 + (rows - 2) * n
    f += [(0, 1 + (k + 1) % n, 1 + k) for k in range(n)]
    f += [(len(v) - 1, top + k, top + (k + 1) % n) for k in range(n)]
    return _finish(name, v, f, at, rot, anchor, mat, 0, angle=60)


def lathe(name, profile, at=(0, 0, 0), mat=None, axis="Z", wall=0.0, round=None, smooth=False,
          sides=96, rot=(0, 0, 0), hole=0.0, closed=False):
    """Revolve [(radius, height), ...] listed bottom to top. Best tool for bottles, cups, knobs, legs, wheels.
    wall>0 makes a hollow open vessel of that thickness. round = corner radius. smooth=True = flowing curve.
    hole = radius of a hole straight through: rings, bezels, tyres, lens barrels. closed=True: the profile itself goes all the way round the section of a ring."""
    p = [(max(0.0, float(r)), float(z)) for r, z in profile]
    if len(p) < 2:
        raise ValueError(f"lathe {name}: profile needs at least 2 points")
    span = max(max(r for r, _ in p) * 2, max(z for _, z in p) - min(z for _, z in p))
    rnd = 0.012 * span if round is None else round
    if smooth:
        p = [(max(0.0, r), z) for r, z in curve(p, max(40, 10 * len(p)))]
    if not wall and not hole and len(p) > 3 and p[0][0] > 1e-6 and p[-1][0] > 1e-6 and abs(p[0][1] - p[-1][1]) < 0.02 * max(max(z for _, z in p) - min(z for _, z in p), 1e-9):
        closed = True  # both ends at the same height: only makes sense as a ring
    if hole > 0:
        if min(r for r, _ in p) < hole:
            raise ValueError(f"lathe {name}: the profile goes to radius {min(r for r, _ in p):.4g}, inside the hole of {hole:.4g}. Leave the axis out of the profile.")
        p, closed = p + [(hole, p[-1][1]), (hole, p[0][1])], True
    if closed:
        if rnd > 0:
            p = fillet(p, rnd, closed=True, n=4)
        p = p + p[:1]
    elif wall > 0:
        P = np.array(p)
        d = np.gradient(P, axis=0)
        nrm = np.stack([-d[:, 1], d[:, 0]], 1)
        nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-12
        inner = P + nrm * wall
        if P[0, 0] < 1e-6:
            inner[0] = (0, P[0, 1] + wall)
        inner[:, 0] = np.maximum(inner[:, 0], 0)
        inner[-1] = (max(P[-1, 0] - wall, 0), P[-1, 1])
        p = [tuple(q) for q in P] + [tuple(q) for q in inner[::-1]]
        if not smooth:
            p = fillet(p, min(rnd, wall * 0.45), n=4)
    else:
        if p[0][0] > 1e-6:
            p = [(0.0, p[0][1])] + p
        if p[-1][0] > 1e-6:
            p = p + [(0.0, p[-1][1])]
        if rnd > 0 and not smooth:
            p = fillet(p, rnd, n=5)
        elif smooth:
            p = fillet(p, [min(rnd, 0.01 * span) if i in (1, len(p) - 2) else 0 for i in range(len(p))], n=4)
    q = [p[0]]
    for a in p[1:]:
        if math.dist(a, q[-1]) > 1e-6:
            q.append(a)
    if closed:
        q = q[:-1] if math.dist(q[0], q[-1]) < 1e-6 else q
    v, rows = [], []
    for r, z in q:
        if r < 1e-6:
            rows.append([len(v)])
            v.append((0, 0, z))
        else:
            rows.append(list(range(len(v), len(v) + sides)))
            v += [(r * math.cos(2 * math.pi * k / sides), r * math.sin(2 * math.pi * k / sides), z) for k in range(sides)]
    f = []
    if closed:
        rows.append(rows[0])
    for a, b in zip(rows, rows[1:]):
        for k in range(sides):
            l = (k + 1) % sides
            if len(a) == 1 and len(b) == 1:
                break
            if len(a) == 1:
                f.append((a[0], b[l], b[k]))
            elif len(b) == 1:
                f.append((a[k], a[l], b[0]))
            else:
                f.append((a[k], a[l], b[l], b[k]))
    return _finish(name, v, f, at, rot, "origin", mat, 0, angle=40, xform=_axis(axis))


def tube(name, pts, r, mat=None, bend=None, closed=False, flat=(1, 1), up=None, cap="round",
         sides=20, n=None, at=(0, 0, 0), rot=(0, 0, 0)):
    """Sweep a round/oval section along 3D points. r = radius, or one per point (tapering); each may be (side, up) for an oval section.
    bend=None: smooth curve through the points. bend=0.03: straight runs with 3 cm corner radius (bent pipe).
    flat=(1,0.2) with up=(0,0,1) makes straps/ribbons. cap = round | flat."""
    P = np.array([_v3(p) for p in pts])
    if len(P) < 2:
        raise ValueError(f"tube {name}: needs at least 2 points")
    rl = list(r) if hasattr(r, "__len__") else [r] * len(P)
    if len(rl) != len(P):
        raise ValueError(f"tube {name}: {len(P)} points but {len(rl)} radii. For an oval or flat section use one radius and flat=(1, 0.6)")
    R = np.array([(q[0], q[1]) if hasattr(q, "__len__") else (q * flat[0], q * flat[1]) for q in rl], float)
    if bend is not None:
        # interpolate radii by arc length of the original polyline
        path = np.array(fillet([tuple(p) for p in P], bend, closed=closed, n=8))
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        c2 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        rad = np.stack([np.interp(c2 / max(c2[-1], 1e-9), cum / max(cum[-1], 1e-9), R[:, i]) for i in (0, 1)], 1)
    else:
        cnt = n or max(24, 14 * len(P))
        path, par = _catmull(P, cnt, closed)
        RR = np.vstack([R, R[:1]]) if closed else R
        rad = np.stack([_pchip(np.arange(len(RR)), RR[:, i], par) for i in (0, 1)], 1)
    keep = [0] + [i for i in range(1, len(path)) if np.linalg.norm(path[i] - path[i - 1]) > 1e-7]
    path, rad = path[keep], rad[keep]
    M = len(path)
    if closed:
        T = np.roll(path, -1, 0) - np.roll(path, 1, 0)
    else:
        T = np.gradient(path, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    u0 = np.array(up if up is not None else ((0, 0, 1) if abs(T[0][2]) < 0.9 else (0, 1, 0)), float)
    N = []
    nv = u0 - T[0] * (u0 @ T[0])
    nv /= np.linalg.norm(nv) + 1e-12
    for i in range(M):
        base = u0 if up is not None and np.linalg.norm(u0 - T[i] * (u0 @ T[i])) > 0.2 else nv
        nv = base - T[i] * (base @ T[i])
        nv /= np.linalg.norm(nv) + 1e-12
        N.append(nv)
    N = np.array(N)
    if closed and up is None:
        # spread the leftover twist
        e = N[0] - T[-1] * (N[0] @ T[-1])
        e /= np.linalg.norm(e) + 1e-12
        tw = math.atan2(float(np.cross(N[-1], e) @ T[-1]), float(N[-1] @ e))
        for i in range(M):
            a = tw * i / (M - 1)
            N[i] = N[i] * math.cos(a) + np.cross(T[i], N[i]) * math.sin(a)
    rings = [(path[i], T[i], N[i], rad[i], 1.0) for i in range(M)]
    if cap == "round" and not closed:
        K = 5
        s, e = rings[0], rings[-1]
        a = [(s[0] - s[1] * min(s[3]) * math.sin(k / K * math.pi / 2), s[1], s[2], s[3], math.cos(k / K * math.pi / 2)) for k in range(K - 1, 0, -1)]
        b = [(e[0] + e[1] * min(e[3]) * math.sin(k / K * math.pi / 2), e[1], e[2], e[3], math.cos(k / K * math.pi / 2)) for k in range(1, K)]
        rings = a + rings + b
    v = []
    for c, t, nn, rr, sc in rings:
        bi = np.cross(t, nn)
        for k in range(sides):
            w = 2 * math.pi * k / sides
            v.append(c + bi * (rr[0] * sc * math.cos(w)) + nn * (rr[1] * sc * math.sin(w)))
    f = _ring_faces(len(rings), sides, close_rows=closed)
    if not closed:
        f += [tuple(reversed(range(sides))), tuple(range((len(rings) - 1) * sides, len(rings) * sides))]
    return _along(_finish(name, v, f, at, rot, "origin", mat, 0, angle=50), len(rings), sides)


def _along(o, rows, cols):
    """Store 0..1 position along the length so mat(fade=("T", ...)) can use it."""
    if len(o.data.vertices) == rows * cols:
        a = o.data.attributes.new("mk_t", "FLOAT", "POINT")
        a.data.foreach_set("value", np.repeat(np.linspace(0, 1, rows), cols).astype(np.float32))
    return o


def mesh(name, verts, faces, mat=None, at=(0, 0, 0), rot=(0, 0, 0), bevel=0.0, angle=40):
    """Your own geometry from vertex and face lists. Normals, smoothing and material are handled."""
    return _finish(name, verts, faces, at, rot, "origin", mat, bevel, angle=angle)


def skin(name, rings, mat=None, closed=False, cap=True, at=(0, 0, 0), rot=(0, 0, 0), angle=60):
    """Stretch a surface over your own cross-sections: rings = list of equally long lists of (x,y,z) points.
    The most general tool: compute any outline per ring (ears, hulls, shells, blades, stocks, petals)."""
    n = len(rings[0])
    bad = [i for i, q in enumerate(rings) if len(q) != n]
    if bad:
        raise ValueError(f"skin {name}: every ring needs {n} points; rings {bad[:5]} differ")
    v = [_v3(p) for q in rings for p in q]
    f = _ring_faces(len(rings), n, close_rows=closed)
    if cap and not closed:
        f += [tuple(reversed(range(n))), tuple(range((len(rings) - 1) * n, len(rings) * n))]
    return _along(_finish(name, v, f, at, rot, "origin", mat, 0, angle=angle), len(rings), n)


def trace(name, edge_a, edge_b, depth, mat=None, view="front", power=4.0, at=0.0, smooth=True, round=None, n=64, sides=48,
          press=(), side="both", ends="round", fair=True):
    """Solid between two edges read off a reference grid. Best tool for stocks, grips, magazines, covers, handguards, blades, soles, fenders.
    edge_a / edge_b = matching sides of the outline as (across, up) points listed in the same direction; counts may differ.
    depth = thickness into the picture: a number, or [(t, depth), ...] with t 0..1 along the edges. at = centre position in that direction.
    power = cross-section: 2 oval, 4 soft box, 8 nearly flat sides (or [(t, power), ...]). view front: (x,z), right: (y,z), top: (x,y).
    press = [rib(...), panel(...)] shapes pressed into the surface itself, like stamped sheet metal. side = "both", "near" (the side you see) or "far".
    ends = "round", or "cut" for sheet metal, tubes and boards that end in a sharp cut. smooth=False keeps every corner of the edges.
    Reading noise in the edges is removed for you (fair=False keeps every point, a number sets the allowed change in metres)."""
    PA, PB = (np.array([[float(q[0]), float(q[1])] for q in e]) for e in (edge_a, edge_b))
    if view not in ("front", "right", "top"):
        raise ValueError("trace view must be front, right or top")
    seg = lambda P: np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    gap = float(np.median([np.linalg.norm(PA - q, axis=1).min() for q in PB]))

    def along(P):
        if smooth and len(P) > 2:
            tol = 0.0 if fair is False else min(0.005 * seg(P)[-1], 0.012 * gap) if fair is True else float(fair)
            P = _fair(P, tol) if tol > 0 and len(P) >= 6 else _catmull(P, 400, False)[0]
        c = seg(P)
        return lambda t: np.stack([np.interp(t * c[-1], c, P[:, i]) for i in (0, 1)], 1)

    def track(v, t):
        if hasattr(v, "__len__"):
            k = np.array(sorted(v), float)
            return _pchip(k[:, 0], k[:, 1], t)
        return np.full(len(t), float(v))

    fa, fb = along(PA), along(PB)
    ends_ = np.linalg.norm(fa(np.array([0.0, 1.0])) - fb(np.array([0.0, 1.0])), axis=1)
    if np.linalg.norm(fa(np.array([0.0]))[0] - fb(np.array([1.0]))[0]) + np.linalg.norm(fa(np.array([1.0]))[0] - fb(np.array([0.0]))[0]) < 0.6 * ends_.sum():
        PB = PB[::-1]
        fb = along(PB)
    press = list(press)
    if press:
        n = max(n, 240)
    t = np.linspace(0, 1, n)
    if not smooth:  # rows exactly on the corners
        t = np.unique(np.concatenate([t] + [seg(P) / seg(P)[-1] for P in (PA, PB)]).round(6))
        n = len(t)
    A, B, D, W = fa(t), fb(t), track(depth, t), track(power, t)
    length = float(np.linalg.norm(np.diff((A + B) / 2, axis=0), axis=1).sum())
    width = float(np.median(np.linalg.norm(B - A, axis=1)))
    if round is None:
        round = min(0.012 * width, 0.05 * float(D.min())) if ends == "cut" else min(0.06 * width, 0.25 * float(D.min()), 0.2 * length)
    r = round
    rows = [(A[i], B[i], D[i], W[i], 0.0, t[i]) for i in range(n)]
    if r > 0:
        K = 5
        qs = [(r * (1 - math.sin(k / K * math.pi / 2)), r * (1 - math.cos(k / K * math.pi / 2))) for k in range(K + 1)]
        s = r / max(length, 1e-9)

        def end(sign):
            out = []
            for back, inset in qs:  # back = distance from the end face, inset = shrink of the section
                q = np.array([back / max(length, 1e-9) if sign < 0 else 1 - back / max(length, 1e-9)])
                out.append((fa(q)[0], fb(q)[0], float(track(depth, q)[0]), float(track(power, q)[0]), inset, float(q[0])))
            return out
        mid = [w for w, tt in zip(rows, t) if s < tt < 1 - s]
        rows = end(-1)[::-1] + mid + end(1)
    m = 0
    if press:
        fine = min([q[4] / 7 for q in press if q[0] == "rib"] + [(q[4] or 1.6 * abs(q[5])) / 3 for q in press if q[0] == "panel"])
        m = int(np.clip(width / max(fine, 1e-9), 40, 170))
    near = -1 if view == "front" else 1
    rings, lift = [], []
    for a, b, d, pw, inset, tt in rows:
        w = b - a
        L = np.linalg.norm(w) + 1e-12
        c = (a + b) / 2
        w = w / L
        pw = max(float(pw), 1.0)
        X, Y = max(L - 2 * inset, 1e-5), max(d - 2 * inset, 1e-5)
        if press:
            e = np.array(ellipse(1.0, 1.0, sides, pw))
            half = np.sort(np.concatenate([np.linspace(0, 1, m + 2), 0.5 + np.clip(np.unique(e[:, 0].round(9))[1:-1], -0.4999, 0.4999)]))
            half = np.interp(np.linspace(0, 1, m + sides // 2 + 1), np.linspace(0, 1, len(half)), half)
            yy = 0.5 * (1 - np.abs(2 * half - 1) ** pw).clip(0) ** (1 / pw)
            u = np.concatenate([half, half[-2:0:-1]])
            y = np.concatenate([yy, -yy[-2:0:-1]])
            h = _press(press, u, tt, L, length) * np.clip((np.abs(y) - 0.25) / 0.2, 0, 1)
            if side != "both":
                h = np.where(np.sign(y) == (near if side == "near" else -near), h, 0.0)
            pts = np.stack([(u - 0.5) * X, y * Y + np.sign(y) * h], 1)
            lift.append(h)
        else:
            pts = ellipse(X, Y, sides, pw)
        ring_ = []
        for x, y in pts:
            q = c + w * x
            ring_.append({"front": (q[0], at + y, q[1]), "right": (at + y, q[0], q[1]), "top": (q[0], q[1], at + y)}[view])
        rings.append(ring_)
    o = skin(name, rings, mat, angle=45)
    if press and len(o.data.vertices) == len(rings) * len(rings[0]):
        H = np.concatenate(lift)
        o.data.attributes.new("mk_press", "FLOAT", "POINT").data.foreach_set("value", (H / max(np.abs(H).max(), 1e-12)).astype(np.float32))
    return o


def ring(name, radius, r, at=(0, 0, 0), mat=None, axis="Z", rot=(0, 0, 0), sides=20):
    """Perfect torus: radius to the centre of the wire, r = wire thickness radius. Rims, hoops, O-rings, trims."""
    v = []
    for i in range(96):
        a = 2 * math.pi * i / 96
        for k in range(sides):
            b = 2 * math.pi * k / sides
            v.append(((radius + r * math.cos(b)) * math.cos(a), (radius + r * math.cos(b)) * math.sin(a), r * math.sin(b)))
    return _finish(name, v, _ring_faces(96, sides, close_rows=True), at, rot, "origin", mat, 0, angle=60, xform=_axis(axis))


def loft(name, sections, mat=None, axis="Y", power=2.6, steps=64, sides=64, cap="round",
         at=(0, 0, 0), rot=(0, 0, 0)):
    """Skin a smooth body through cross-sections. Best tool for car/boat/plane/animal bodies, shoes, bottles, handles.
    Each section: (pos_along_axis, width, height, centre_up[, centre_side[, power]]).
    axis Y (default): width along X, height along Z. axis X: width along Y, height Z. axis Z: width X, height Y.
    power 2=oval, 3-4=boxy with soft corners, 6+=nearly rectangular."""
    S = sorted([tuple(s) + (0.0,) * (5 - len(s)) if len(s) < 5 else tuple(s) for s in sections], key=lambda s: s[0])
    if len(S) < 2:
        raise ValueError(f"loft {name}: needs at least 2 sections")
    S = [s if len(s) >= 6 else s + (power,) for s in S]
    A = np.array(S, float)
    t = np.linspace(A[0, 0], A[-1, 0], steps)
    t = np.unique(np.concatenate([t, A[:, 0]]))
    cols = [_pchip(A[:, 0], A[:, i], t) for i in range(1, 6)]
    rows = [(t[i],) + tuple(c[i] for c in cols) for i in range(len(t))]
    if cap == "round":
        K = 6
        biggest = max(min(r[1], r[2]) for r in rows)

        def dome(r, sign):
            # narrow ends (ear tips, snouts, noses) close to a full point; wide ends get a rounded rim
            m = min(r[1], r[2])
            if m < 0.4 * biggest:
                return [(r[0] + sign * 0.5 * m * math.sin(q), r[1] * math.cos(q), r[2] * math.cos(q)) + r[3:] for q in (k / K * math.pi / 2 * 0.985 for k in range(1, K + 1))]
            d = 0.18 * m
            return [(r[0] + sign * d * math.sin(q), r[1] - 2 * d * (1 - math.cos(q)), r[2] - 2 * d * (1 - math.cos(q))) + r[3:] for q in (k / K * math.pi / 2 for k in range(1, K + 1))]

        rows = dome(rows[0], -1)[::-1] + rows + dome(rows[-1], 1)
    v = []
    for p, w, h, cu, cs, pw in rows:
        for x, y in ellipse(max(w, 1e-5), max(h, 1e-5), sides, max(pw, 1.0)):
            s, u = cs + x, cu + y
            v.append({"Y": (s, p, u), "X": (p, s, u), "Z": (s, u, p)}[axis.upper()])
    f = _ring_faces(len(rows), sides)
    f += [tuple(reversed(range(sides))), tuple(range((len(rows) - 1) * sides, len(rows) * sides))]
    return _along(_finish(name, v, f, at, rot, "origin", mat, 0, angle=50), len(rows), sides)


def plate(name, outline, depth, at=(0, 0, 0), mat=None, plane="XY", holes=(), bevel=None, rot=(0, 0, 0)):
    """Extrude a 2D outline. plane XY: lies flat, depth along Z. XZ: faces front, depth along Y. YZ: faces side, depth along X.
    Outline coordinates are relative to at; depth is centred on at. holes = list of outlines."""
    def clean(o):
        o = [tuple(map(float, p[:2])) for p in o]
        o = [p for i, p in enumerate(o) if math.dist(p, o[i - 1]) > 1e-7]
        area = sum(o[i - 1][0] * o[i][1] - o[i][0] * o[i - 1][1] for i in range(len(o)))
        return o if area > 0 else o[::-1]

    if len(outline) == 2 and len(outline[0]) > 2 and hasattr(outline[0][0], "__len__"):  # cutout(..., holes=True)
        outline, holes = outline[0], list(outline[1]) + list(holes)
    if len(holes) > 2 and isinstance(holes[0][0], (int, float)):  # one outline instead of a list of outlines
        holes = [holes]
    loops = [clean(outline)] + [clean(h)[::-1] for h in holes]
    if len(loops[0]) < 3:
        raise ValueError(f"plate {name}: outline needs at least 3 different points")
    inn = lambda q, l: sum((l[i - 1][1] > q[1]) != (l[i][1] > q[1]) and q[0] < (l[i][0] - l[i - 1][0]) * (q[1] - l[i - 1][1]) / (l[i][1] - l[i - 1][1]) + l[i - 1][0] for i in range(len(l))) % 2
    for i in range(1, len(loops)):
        if not all(inn(q, loops[0]) for q in loops[i]):
            raise ValueError(f"plate {name}: hole {i} reaches over the edge of the outline. Draw the notch as part of the outline, or use cut().")
        for j in range(1, i):
            if any(inn(q, loops[j]) for q in loops[i]) or any(inn(q, loops[i]) for q in loops[j]):
                raise ValueError(f"plate {name}: holes {j} and {i} overlap. Join them into one outline, or use cut() for one of them.")
    flat2 = [p for l in loops for p in l]
    n = len(flat2)
    v = [(x, y, -depth / 2) for x, y in flat2] + [(x, y, depth / 2) for x, y in flat2]
    f, k = [], 0
    for l in loops:
        for i in range(len(l)):
            j = (i + 1) % len(l)
            f.append((k + i, k + j, k + j + n, k + i + n))
        k += len(l)
    L0 = np.array(loops[0])
    e1, e2 = np.roll(L0, -1, 0) - L0, np.roll(L0, -2, 0) - np.roll(L0, -1, 0)
    if len(loops) == 1 and (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] > -1e-14).all():
        f += [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    else:
        for tri in tessellate_polygon([[Vector((x, y, 0)) for x, y in l] for l in loops]):
            a, b, c = tri
            (ax, ay), (bx, by), (cx, cy) = flat2[a], flat2[b], flat2[c]
            if (bx - ax) * (cy - ay) - (cx - ax) * (by - ay) < 0:
                b, c = c, b
            f += [(c, b, a), (a + n, b + n, c + n)]
    xs, ys = [p[0] for p in loops[0]], [p[1] for p in loops[0]]
    dims = (max(xs) - min(xs), max(ys) - min(ys), depth)
    m = {"XY": Matrix.Identity(4),
         "XZ": Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1))),
         "YZ": Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))}[plane.upper()]
    bv = _auto_bevel(dims) if bevel is None else bevel
    return _finish(name, v, f, at, rot, "origin", mat, bv, 3, xform=m)


def cushion(name, size, at=(0, 0, 0), mat=None, puff=0.5, edge=0.35, rot=(0, 0, 0), anchor="center", n=40, seam=True):
    """Soft pillow / seat pad / mattress. puff 0..1 = how domed; edge = side thickness fraction."""
    sx, sy, sz = _v3(size, "size")
    v, f = [], []
    k = 4.0

    def pt(a, b, s):
        # squircle outline so corners are soft
        q = (abs(a) ** 6 + abs(b) ** 6) ** (1 / 6) or 1e-9
        m = max(abs(a), abs(b)) or 1e-9
        a2, b2 = a * m / q, b * m / q
        dome = ((1 - abs(a) ** k) * (1 - abs(b) ** k)) ** 0.5
        t = edge + (1 - edge) * (dome ** (1.2 - 0.8 * puff))
        rim = 1 - max(abs(a), abs(b)) ** 14
        return (a2 * sx / 2, b2 * sy / 2, s * sz / 2 * t * (0.35 + 0.65 * rim ** 0.5))

    g = [math.sin(math.pi / 2 * (-1 + 2 * i / n)) for i in range(n + 1)]
    for s in (1, -1):
        base = len(v)
        for b in g:
            for a in g:
                v.append(pt(a, b, s))
        for j in range(n):
            for i in range(n):
                q = (base + j * (n + 1) + i, base + j * (n + 1) + i + 1, base + (j + 1) * (n + 1) + i + 1, base + (j + 1) * (n + 1) + i)
                f.append(q if s > 0 else q[::-1])
    m = (n + 1) ** 2
    loop = [i for i in range(n + 1)] + [j * (n + 1) + n for j in range(1, n + 1)] + \
           [n * (n + 1) + i for i in range(n - 1, -1, -1)] + [j * (n + 1) for j in range(n - 1, 0, -1)]
    for a, b in zip(loop, loop[1:] + loop[:1]):
        f.append((a, a + m, b + m, b))
    o = _finish(name, v, f, at, rot, anchor, mat, 0, angle=70)
    if seam:
        pr = sz * 0.045
        pts = [(v[i][0] * (1 + pr / sx), v[i][1] * (1 + pr / sy), 0) for i in loop[::3]]
        dz = {"center": 0, "bottom": sz / 2, "top": -sz / 2}[anchor]
        p = tube(name + "_piping", pts, pr, mat, closed=True, sides=10, n=160)
        p.data.transform(Matrix.Translation((0, 0, dz)))
        p.matrix_world = o.matrix_basis.copy()
    return o


_FACE = {"front": (90, 0, 0), "back": (90, 0, 180), "right": (90, 0, 90), "left": (90, 0, -90), "top": (0, 0, 0), "bottom": (180, 0, 0)}
_FONTS = {"sans": "arial.ttf", "bold": "arialbd.ttf", "serif": "times.ttf", "script": "segoesc.ttf", "mono": "consola.ttf", "din": "bahnschrift.ttf"}


def text(name, string, size, depth, at=(0, 0, 0), mat=None, rot=None, face="front", arc=None, start=90, font=None, spacing=1.0, on=None):
    """3D lettering, centred on at. size = height of a capital, depth = thickness (0.00005 = printed or engraved and filled; sink it half into the surface).
    face = front | back | left | right | top | bottom: the side it is read from (rot overrides it).
    arc = radius: letters run clockwise round a circle whose centre is at, for lens rings and dials; start = angle of the text's middle (90 top, 0 right).
    A negative arc runs the other way, readable at the bottom of the ring (start=-90).
    on = "Part": the letters are laid onto this curved or sloping part (cone, barrel, bottle), seen from `face`; the depth of at does not matter then. font = sans | bold | serif | script | mono | din or a .ttf path."""
    if rot is None:
        if face not in _FACE:
            raise ValueError(f"face must be one of {list(_FACE)}")
        rot = _FACE[face]
    cu = bpy.data.curves.new("tmp_text", "FONT")
    cu.body, cu.size, cu.extrude = string, size / 0.72, depth / 2
    cu.space_character = spacing
    if font:
        fp = font if os.path.exists(font) else os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", _FONTS.get(font, font))
        if os.path.exists(fp):
            cu.font = bpy.data.fonts.load(fp, check_existing=True)
    cu.align_x, cu.align_y = "CENTER", "CENTER"
    cu.bevel_depth, cu.bevel_resolution = depth * 0.08, 1
    t = bpy.data.objects.new("tmp_text", cu)
    bpy.context.scene.collection.objects.link(t)
    me = _eval_mesh(t)
    v, f = [tuple(x.co) for x in me.vertices], [tuple(p.vertices) for p in me.polygons]
    bpy.data.objects.remove(t, do_unlink=True)
    bpy.data.curves.remove(cu)
    bpy.data.meshes.remove(me)
    if not v:
        raise ValueError(f"text {name}: produced no geometry for {string!r}")
    if arc:
        R, sg = abs(float(arc)), 1 if arc > 0 else -1
        A = np.array(v)
        cap = A[:, 1] - A[:, 1].mean() * 0
        t = math.radians(start) - sg * A[:, 0] / R
        q = R + sg * cap
        v = np.stack([q * np.cos(t), q * np.sin(t), A[:, 2]], 1).tolist()
        o = _finish(name, v, f, at, rot, "origin", mat, 0, angle=30)
    else:
        o = _finish(name, v, f, at, rot, "center", mat, 0, angle=30)
    if on:
        if face not in _SIDES:
            raise ValueError(f"text {name}: on= works with face = {[q for q in _FACE if q in _SIDES]}")
        bpy.context.view_layer.update()
        long_ = 1.5 * size
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if e.calc_length() > 0.3 * size], cuts=2, use_grid_fill=False)  # so that long strokes follow the curve
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.to_mesh(o.data)
        bm.free()
        mw, out_ = o.matrix_world, Vector(_SIDES[face])
        P = [mw @ v_.co for v_ in o.data.vertices]
        mid_ = sum(p.dot(out_) for p in P) / len(P)
        H = _project([tuple(p) for p in P], on, face)
        if max(h.dot(out_) for h, _ in H) - min(h.dot(out_) for h, _ in H) > 12 * long_ + 0.5 * max(bounds(on)["size"]):
            raise ValueError(f"text {name}: some letters fall over the edge of {on!r}. Make the text smaller or move it.")
        inv = mw.inverted()
        for v_, p, (h, n_) in zip(o.data.vertices, P, H):
            v_.co = inv @ (h + n_ * (p.dot(out_) - mid_))
        o.data.update()
    return o


def bolt(name, r, at=(0, 0, 0), axis="Z", mat=None, kind="hex"):
    """Small fastener head: hex | allen | slot | rivet. axis = direction it points out of the surface."""
    h = r * 0.7
    if kind == "rivet":
        return lathe(name, [(r, -r * 0.15), (r * 0.95, r * 0.12), (r * 0.6, r * 0.4), (0, r * 0.5)], at, mat, axis, round=r * 0.1, smooth=False, sides=24)
    if kind == "hex":
        o = plate(name, [(r * math.cos(math.pi / 3 * i), r * math.sin(math.pi / 3 * i)) for i in range(6)], h, (0, 0, 0), mat, bevel=r * 0.12)
    else:
        o = cyl(name, r, h, (0, 0, 0), mat, sides=32, bevel=r * 0.12)
        if kind == "allen":
            c = plate(name + "_c", [(r * 0.5 * math.cos(math.pi / 3 * i), r * 0.5 * math.sin(math.pi / 3 * i)) for i in range(6)], h, (0, 0, h * 0.6), bevel=0)
        else:
            c = box(name + "_c", (r * 3, r * 0.36, h), (0, 0, h * 0.55), bevel=0)
        cut(o, c)
    o.data.transform(_axis(axis) @ Matrix.Translation((0, 0, h * 0.35)))
    o.location = _v3(at)
    return o


def leaf(name, length, width, at=(0, 0, 0), mat=None, bend=40, fold=18, rot=(0, 0, 0), tip=1.6):
    """Curved leaf/petal growing along +X from at. bend = droop in degrees, fold = V-fold along the midrib."""
    nl, nw = 18, 6
    v, f = [], []
    x = z = 0.0
    for i in range(nl + 1):
        t = i / nl
        a = math.radians(bend) * (t - 0.35)
        w = width / 2 * (math.sin(math.pi * min(1, t ** (1 / tip) * 0.98 + 0.02)) ** 0.8)
        for j in range(nw + 1):
            s = -1 + 2 * j / nw
            v.append((x, s * w, z + abs(s) * w * math.tan(math.radians(fold))))
        x += length / nl * math.cos(a)
        z -= length / nl * math.sin(a)
    for i in range(nl):
        for j in range(nw):
            p = i * (nw + 1) + j
            f.append((p, p + nw + 1, p + nw + 2, p + 1))
    o = _finish(name, v, f, at, rot, "origin", mat, 0, angle=80)
    s = o.modifiers.new("Thickness", "SOLIDIFY")
    s.thickness = max(width * 0.012, 0.0002)
    return o


# --------------------------------------------------------------------------
# editing / combining
# --------------------------------------------------------------------------


def cut(target, cutter, keep=False):
    """Boolean-subtract cutter(s) from target(s). Cutters are deleted unless keep=True. Cut edges get the target's bevel."""
    return _bool(target, cutter, "DIFFERENCE", keep)


def _bool(target, cutter, op, keep=False):
    cs = _objs(cutter)
    for t in _objs(target):
        for c in cs:
            before = sum(p.area for p in t.data.polygons)
            if t.data.users > 1:
                t.data = t.data.copy()
            shown = [(m, m.show_viewport) for m in t.modifiers]
            for m, _ in shown:
                m.show_viewport = False
            for sv_, heal_ in (("EXACT", False), ("MANIFOLD", False), ("EXACT", True), ("FLOAT", False)):
                b = t.modifiers.new("mk_bool", "BOOLEAN")
                b.operation, b.solver, b.object = op, sv_, c
                if heal_:
                    b.use_self = b.use_hole_tolerant = True
                t.modifiers.move(len(t.modifiers) - 1, 0)
                me = _eval_mesh(t)
                t.modifiers.remove(t.modifiers["mk_bool"])
                if len(me.polygons):
                    break
                if sv_ != "FLOAT":
                    bpy.data.meshes.remove(me)
            for m, s in shown:
                m.show_viewport = s
            after = sum(p.area for p in me.polygons)
            if not len(me.polygons):
                raise ValueError(f"cut: {c.name} removed all of {t.name}; the cutter is too big")
            if op == "DIFFERENCE" and abs(after - before) < 1e-9 * max(before, 1e-9):
                raise ValueError(f"cut: {c.name} does not touch {t.name}. cutter bounds {bounds(c)}, target bounds {bounds(t)}")
            old = t.data
            nm = old.name
            t.data = me
            if old.users == 0:
                bpy.data.meshes.remove(old)
            me.name = nm
            _shade(me)
    if not keep:
        for c in cs:
            _remove(c)
    return target


def fuse(name, parts, mat=None, voxel=None, smooth=8, keep=False):
    """Melt overlapping parts into one smooth organic skin (animals, hands, plush, melted joins).
    voxel = detail size (default 1/110 of the size). smooth = blend passes at the joins."""
    objs = _objs(parts)
    size = max(bounds(objs)["size"])
    bm = bmesh.new()
    dg = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        me = _eval_mesh(o)
        me.transform(o.matrix_world)
        bm.from_mesh(me)
        bpy.data.meshes.remove(me)
    tmp = bpy.data.meshes.new("tmp")
    bm.to_mesh(tmp)
    bm.free()
    t = bpy.data.objects.new("tmp_fuse", tmp)
    bpy.context.scene.collection.objects.link(t)
    r = t.modifiers.new("r", "REMESH")
    r.mode, r.voxel_size = "VOXEL", voxel or size / 110
    if smooth:
        s = t.modifiers.new("s", "SMOOTH")
        s.factor, s.iterations = 0.5, smooth
    me = _eval_mesh(t)
    v, f = [tuple(x.co) for x in me.vertices], [tuple(p.vertices) for p in me.polygons]
    bpy.data.objects.remove(t, do_unlink=True)
    bpy.data.meshes.remove(me)
    if mat is None and objs[0].data.materials:
        mat = objs[0].data.materials[0]
    if not keep:
        for o in objs:
            _remove(o)
    return _finish(name, v, f, (0, 0, 0), (0, 0, 0), "origin", mat, 0, angle=80)


def _flip_name(n, suffix):
    # Leg_L, Leg_FL, Rib_L3, Rib_L_3, LeftDoor
    m = re.search(r"_([FB]?)([LR])(?=\d|_|$)", n)
    if m:
        return n[:m.start()] + "_" + m.group(1) + ("R" if m.group(2) == "L" else "L") + n[m.end():]
    for a, b in (("Left", "Right"), ("Right", "Left")):
        if a in n:
            return n.replace(a, b, 1)
    return n + suffix


def mirror(obj, axis="X", about=0.0):
    """Mirrored copies across x=about (or Y). Names ending _L/_FL become _R/_FR. Returns the copies."""
    i = "XYZ".index(axis.upper())
    S = Matrix.Identity(4)
    S[i][i] = -1
    M = Matrix.Translation([2 * about if k == i else 0 for k in range(3)]) @ S
    out = []
    bpy.context.view_layer.update()
    for o in _objs(obj):
        fb = re.search(r"_([FB])([LR]?)(?=\d|_|$)", o.name) if axis.upper() == "Y" else None
        if fb:  # Leg_FL -> Leg_BL
            nm = o.name[:fb.start()] + "_" + ("B" if fb.group(1) == "F" else "F") + fb.group(2) + o.name[fb.end():]
        else:
            nm = _flip_name(o.name, "_mirror" if axis.upper() == "X" else "_mirror" + axis.upper())
        if nm in bpy.data.objects:
            _remove(bpy.data.objects[nm])
        c = o.copy()
        c.data = o.data.copy()
        c.name = c.data.name = nm
        W = M @ o.matrix_world
        # keep a clean transform: bake the reflection into the mesh
        F = Matrix.Scale(-1, 4, (1, 0, 0))
        c.data.transform(F)
        c.data.flip_normals()
        c.matrix_world = W @ F
        for col in o.users_collection:
            col.objects.link(c)
        out.append(c)
    return out


def copies(obj, offsets, rots=None, names=None):
    """Linked copies of object(s) moved by each (dx,dy,dz); rots = optional z-rotation degrees per copy. Originals stay."""
    src = _objs(obj)
    out = []
    bpy.context.view_layer.update()
    for i, d in enumerate(offsets):
        rz = Matrix.Rotation(math.radians(rots[i]) if rots else 0.0, 4, "Z")
        for o in src:
            nm = f"{o.name}_{names[i] if names else i + 2}"
            if nm in bpy.data.objects:
                _remove(bpy.data.objects[nm])
            c = o.copy()
            c.name = nm
            c.matrix_world = Matrix.Translation(_v3(d)) @ rz @ o.matrix_world
            for col in o.users_collection:
                col.objects.link(c)
            out.append(c)
    return out


def radial(obj, count, center=(0, 0, 0), axis="Z", angle=360.0):
    """Repeat object(s) around an axis through center. count includes the original. Good for spokes, petals, bolts."""
    src = _objs(obj)
    step = math.radians(angle) / (count if abs(angle) >= 360 else max(count - 1, 1))
    C = Matrix.Translation(_v3(center))
    out = list(src)
    bpy.context.view_layer.update()
    for i in range(1, count):
        R = C @ Matrix.Rotation(step * i, 4, axis.upper().strip("-")) @ C.inverted()
        for o in src:
            nm = f"{o.name}_{i + 1}"
            if nm in bpy.data.objects:
                _remove(bpy.data.objects[nm])
            c = o.copy()
            c.name = nm
            c.matrix_world = R @ o.matrix_world
            for col in o.users_collection:
                col.objects.link(c)
            out.append(c)
    return out


def scatter(obj, on, count, seed=1, scale=(0.7, 1.2), up=0.5, sink=0.0, min_up=0.2):
    """Scatter linked copies over a surface (grass, leaves, rocks, sprinkles). up=1 only near-vertical growth, 0 follows the surface.
    min_up = skip faces whose normal z is below this (-1 = everywhere)."""
    rng = np.random.default_rng(seed)
    src = _objs(obj)
    t = _objs(on)[0]
    me = _eval_mesh(t)
    me.transform(t.matrix_world)
    me.calc_loop_triangles()
    tri = []
    for lt in me.loop_triangles:
        if lt.normal.z >= min_up and lt.area > 0:
            tri.append(([me.vertices[i].co.copy() for i in lt.vertices], lt.normal.copy(), lt.area))
    bpy.data.meshes.remove(me)
    if not tri:
        raise ValueError(f"scatter: no faces on {t.name} point up enough; lower min_up")
    w = np.array([x[2] for x in tri])
    out = []
    for i, k in enumerate(rng.choice(len(tri), count, p=w / w.sum())):
        (a, b, c), nrm, _ = tri[k]
        r1, r2 = math.sqrt(rng.random()), rng.random()
        s = rng.uniform(*scale)
        p = a * (1 - r1) + b * (r1 * (1 - r2)) + c * (r1 * r2) - nrm * sink
        z = nrm.lerp(Vector((0, 0, 1)), up).normalized()
        o = src[int(rng.integers(len(src)))]
        nm = f"{o.name}_s{i + 1}"
        if nm in bpy.data.objects:
            _remove(bpy.data.objects[nm])
        q = o.copy()
        q.name = nm
        q["mk_scatter"] = 1
        q.matrix_world = Matrix.Translation(p) @ z.to_track_quat("Z", "Y").to_matrix().to_4x4() @ Matrix.Rotation(rng.uniform(0, 2 * math.pi), 4, "Z") @ Matrix.Diagonal((s, s, s, 1))
        for col in o.users_collection:
            col.objects.link(q)
        out.append(q)
    for o in src:
        _remove(o)
    return out


def snap(obj, to, side="top", gap=0.0, embed=0.0):
    """Move obj until it touches `to`. side = top|bottom|left|right|front|back of `to`. embed pushes it in slightly."""
    a, b = bounds(obj), bounds(to)
    ax, sg = {"top": (2, 1), "bottom": (2, -1), "right": (0, 1), "left": (0, -1), "back": (1, 1), "front": (1, -1)}[side]
    d = (b["max"][ax] - a["min"][ax] if sg > 0 else b["min"][ax] - a["max"][ax]) + sg * (gap - embed)
    for o in _objs(obj):
        o.location[ax] += d
    return obj


_SIDES = {"front": (0, -1, 0), "back": (0, 1, 0), "left": (-1, 0, 0), "right": (1, 0, 0), "top": (0, 0, 1), "bottom": (0, 0, -1)}


def _project(points, to, side):
    """Drop points onto the surface of `to` from the given side -> [(hit, normal), ...]."""
    if side not in _SIDES:
        raise ValueError(f"side must be one of {list(_SIDES)}, got {side!r}")
    out = Vector(_SIDES[side])
    bm = bmesh.new()
    for t in _objs(to):
        me = _eval_mesh(t)
        me.transform(t.matrix_world)
        bm.from_mesh(me)
        bpy.data.meshes.remove(me)
    tree = BVHTree.FromBMesh(bm)
    b = bounds(to)
    far = 2 * max(b["size"]) + 1e-3
    c = Vector(b["center"])
    res = []
    for p in points:
        p = Vector(_v3(p))
        start = p - out * (p - c).dot(out) + out * far
        hit, nrm, _, _ = tree.ray_cast(start, -out)
        if hit is None:
            bm.free()
            raise ValueError(f"point {tuple(round(x, 4) for x in p)} misses {to!r} seen from the {side}. {to!r} spans {b['min']} to {b['max']}")
        res.append((hit, nrm if nrm.dot(out) > 0 else -nrm))
    bm.free()
    if len(res) > 2:  # a point that slips past an edge lands far behind its neighbours
        dp = np.array([float(h.dot(out)) for h, _ in res])
        st_ = np.array([(points_[1] - points_[0]).length for points_ in zip([Vector(_v3(p)) for p in points][:-1], [Vector(_v3(p)) for p in points][1:])])
        jump = np.abs(np.diff(dp)) - 4 * st_ - 0.03 * max(b["size"])
        if (jump > 0).any():
            i = int(jump.argmax())
            _S["notes"].append(f"drape on {to!r}: point {i + 2} of {len(res)} lands {1000 * abs(dp[i + 1] - dp[i]):.0f} mm deeper or higher than point {i + 1}: the path runs over an edge of the part. Move it onto the surface.")
    return res


def stick(obj, to, side="front", out=0.5, align=True):
    """Place a part onto a curved surface: keeps its position in the other two axes and moves it in from `side`.
    out: 0 = sunk in, 0.5 = half sunk (eyes), 1 = sitting on the surface (badges, buttons). align tilts it to the surface."""
    objs = _objs(obj)
    b = bounds(objs)
    hit, nrm = _project([b["center"]], to, side)[0]
    o = Vector(_SIDES[side])
    depth = abs(Vector(b["size"]).dot(Vector([abs(x) for x in o])))
    R = o.rotation_difference(nrm).to_matrix().to_4x4() if align else Matrix.Identity(4)
    M = Matrix.Translation(hit + (nrm if align else o) * depth * (out - 0.5)) @ R @ Matrix.Translation(-Vector(b["center"]))
    for x in objs:
        x.matrix_world = M @ x.matrix_world
    bpy.context.view_layer.update()
    return obj


def drape(points, to, side="front", lift=0.0):
    """Project path points onto a surface; feed the result to tube(). For smiles, brows, seams, stitching, trims, cables."""
    return [tuple(h + n * lift) for h, n in _project(points, to, side)]


def move(obj, by=(0, 0, 0), rot=(0, 0, 0), about=None, scale=1.0):
    """Move/rotate/scale object(s) together about a pivot (default: their centre)."""
    objs = _objs(obj)
    c = Vector(about if about is not None else bounds(objs)["center"])
    R = Euler([math.radians(a) for a in rot]).to_matrix().to_4x4()
    M = Matrix.Translation(Vector(_v3(by)) + c) @ R @ Matrix.Scale(scale, 4) @ Matrix.Translation(-c)
    bpy.context.view_layer.update()
    for o in objs:
        o.matrix_world = M @ o.matrix_world
        if any(abs(a) > 0.01 for a in rot):
            o["mk_turned"] = 1
    bpy.context.view_layer.update()
    return obj


def rough_up(obj, amount, size=0.1, seed=0, subdiv=3):
    """Organic unevenness (rocks, bark, bread, clay). amount = depth in metres, size = bump size in metres."""
    for o in _objs(obj):
        if len(o.data.polygons) < 4000 and subdiv:
            s = o.modifiers.new("Subdiv", "SUBSURF")
            s.levels = s.render_levels = subdiv
            s.subdivision_type = "SIMPLE"
        tx = bpy.data.textures.new(o.name + "_rough", "CLOUDS")
        tx.noise_scale, tx.noise_depth = size, 4
        d = o.modifiers.new("Rough", "DISPLACE")
        d.texture, d.strength, d.mid_level = tx, amount * 2, 0.5
        d.texture_coords = "GLOBAL" if seed == 0 else "LOCAL"
        o.data.set_sharp_from_angle(angle=math.radians(180))
    return obj


# --------------------------------------------------------------------------
# materials
# --------------------------------------------------------------------------


def _rgb(c):
    if isinstance(c, str):
        h = c.strip().lstrip("#")
        if len(h) == 3:
            h = "".join(x * 2 for x in h)
        if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
            raise ValueError(f'colour must be "#RRGGBB", got {c!r}')
        s = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    else:
        s = [float(x) for x in tuple(c)[:3]]
        if max(s) > 1:
            s = [x / 255 for x in s]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in s)


_KINDS = {
    # kind: default colour, roughness, metallic
    "wood": ("#8A5A34", 0.42, 0), "steel": ("#C4C7CA", 0.30, 1), "chrome": ("#E8EAEC", 0.05, 1),
    "aluminum": ("#D2D4D6", 0.35, 1), "iron": ("#3C3B3A", 0.55, 1), "blued": ("#34363A", 0.36, 1), "brass": ("#D9A94A", 0.24, 1),
    "gold": ("#F2C14E", 0.16, 1), "copper": ("#D07F52", 0.25, 1), "paint": ("#B8322A", 0.32, 0),
    "plastic": ("#D8D8D4", 0.38, 0), "rubber": ("#1B1B1C", 0.75, 0), "glass": ("#F4FAFA", 0.0, 0),
    "fabric": ("#5B6B7C", 0.92, 0), "leather": ("#5A3421", 0.48, 0), "ceramic": ("#EFEBE2", 0.18, 0),
    "stone": ("#8D8A84", 0.8, 0), "concrete": ("#A5A29C", 0.85, 0), "brick": ("#9A4B36", 0.85, 0),
    "tile": ("#D9D6CE", 0.25, 0), "plaster": ("#E9E4DA", 0.9, 0), "glow": ("#FFD9A0", 0.5, 0),
    "skin": ("#D79C7C", 0.5, 0), "wax": ("#F0E4C8", 0.4, 0), "food": ("#C98B45", 0.55, 0),
    "leaf": ("#4E7A32", 0.5, 0), "soil": ("#4A3324", 0.95, 0), "water": ("#BFE3EA", 0.02, 0),
    "paper": ("#F1ECDF", 0.9, 0), "fur": ("#A9764A", 0.85, 0), "ink": ("#141414", 0.85, 0),
}


class _N:
    """Tiny node-graph builder."""

    def __init__(self, m):
        self.t = m.node_tree
        self.x = -300

    def new(self, kind, ins=None, **props):
        n = self.t.nodes.new(kind)
        n.location = (self.x, 200 - 40 * (len(self.t.nodes) % 9))
        self.x -= 60
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in (ins or {}).items():
            s = n.inputs[k]
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, s)
            else:
                s.default_value = v
        return n

    def noise(self, vec, scale, detail=5.0, rough=0.55, dist=0.0):
        return self.new("ShaderNodeTexNoise", {"Vector": vec, "Scale": scale, "Detail": detail, "Roughness": rough, "Distortion": dist}).outputs[0]

    def mixc(self, fac, a, b):
        n = self.t.nodes.new("ShaderNodeMix")
        n.data_type = "RGBA"
        cs = [s for s in n.inputs if s.type == "RGBA"]
        for sock, v in ((n.inputs[0], fac), (cs[0], a), (cs[1], b)):
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, sock)
            else:
                sock.default_value = v if isinstance(v, (int, float)) or len(v) == 4 else tuple(v) + (1,)
        return next(s for s in n.outputs if s.type == "RGBA")

    def ramp(self, fac, stops):
        n = self.new("ShaderNodeValToRGB", {0: fac})
        e = n.color_ramp.elements
        while len(e) < len(stops):
            e.new(0.5)
        for el, (p, c) in zip(e, stops):
            el.position = p
            el.color = tuple(c) + (1,) if len(c) == 3 else c
        return n.outputs[0]

    def remap(self, v, a, b, lo=0.3, hi=0.7):
        return self.new("ShaderNodeMapRange", {0: v, 1: lo, 2: hi, 3: a, 4: b}).outputs[0]

    def math(self, op, a, b=0.0):
        return self.new("ShaderNodeMath", {0: a, 1: b}, operation=op).outputs[0]


def _shades(c, k):
    return tuple(min(1, x * k) for x in c)


HSAT_, HGAM_, HMIX_, HBAL_ = 0.80, 1.0, 0.70, 1.1  # hair in Cycles: saturation, gamma, share of plain diffuse light, how much weak channels are lifted


def mat(name, kind="plastic", color=None, rough=None, scale=1.0, bump=1.0, color2=None, glow=5.0, grain="auto", vary=1.0, fade=None, wear=0.0, dirt=None, photo=0.0, photo_side=None, photo_rest="auto", _edge=False, _hair=False):
    """Procedural PBR material with natural variation. Kinds: wood steel chrome aluminum iron brass gold copper paint plastic
    rubber glass fabric leather ceramic stone concrete brick tile plaster glow skin wax food leaf soil water paper fur.
    wear 0..1 = used look: rubbed bright edges (on bevelled parts), scuffs and patches. 0.2 light use, 0.5 old tool. dirt 0..1 = dark crevices.
    fade = (axis, "#hex", start, end) or a list of them: blends to another colour between two positions. axis X/Y/Z = world metres,
    T = 0..1 along a tube/loft/skin. For ear tips, socks, tail tips, bellies, scorched metal, dirt near the ground.
    photo = 0..1: take the colours from the reference photo, laid straight onto the part (real wood grain, rust, coat markings). The part must lie exactly
    on the photo. Only for surfaces without modelled details: stocks, grips, leather, coats, labels. photo_side = "near" (default) or "both" (default for wood): is the photo
    also laid on the far side, mirrored? "near" keeps rivets and swivels of this side off the other one. photo_rest = (left, bottom, right, top) in model metres: a patch of the photo with plain coat (flank, back, chest; no eyes, no feet); it is repeated
    over all sides the photo does not show. "auto" finds the patch closest to `color`
    (so give white legs a white colour, brown flanks a brown one). None = plain colour.
    scale = texture feature size multiplier, color2 = second tone (grout/grain/spots), glow = emission strength."""
    k = kind.lower().replace(" ", "_")
    k = {"metal": "steel", "aluminium": "aluminum", "emission": "glow", "cloth": "fabric", "painted_metal": "paint",
         "porcelain": "ceramic", "print": "ink", "matte": "ink", "marble": "stone", "dirt": "soil", "foliage": "leaf", "silver": "chrome"}.get(k, k)
    if k not in _KINDS:
        raise ValueError(f"unknown material kind {kind!r}. Choose from: {', '.join(_KINDS)}")
    m = bpy.data.materials.get(name)
    if m:
        m.node_tree.nodes.clear()
    else:
        m = bpy.data.materials.new(name)
        m.node_tree.nodes.clear()
    m["mk_args"] = json.dumps(dict(kind=k, color=color, rough=rough, scale=scale, bump=bump, color2=color2, glow=glow, vary=vary, fade=fade, wear=wear, dirt=dirt, photo=photo, photo_side=photo_side, photo_rest=photo_rest))
    dc, dr, dm = _KINDS[k]
    c = _rgb(color or dc)
    c2 = _rgb(color2) if color2 else None
    r = dr if rough is None else rough
    g = _N(m)
    out = g.new("ShaderNodeOutputMaterial")
    out.location = (300, 200)
    b = g.new("ShaderNodeBsdfPrincipled", {"Base Color": c + (1,), "Roughness": r, "Metallic": dm})
    b.location = (0, 200)
    g.t.links.new(b.outputs[0], out.inputs[0])
    m.diffuse_color = c + (1,)

    def setin(sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            g.t.links.new(v, b.inputs[sock])
        else:
            b.inputs[sock].default_value = v

    def socket(name):
        i = b.inputs[name]
        if i.is_linked:
            return i.links[0].from_socket
        return tuple(i.default_value) if i.type == "RGBA" else i.default_value

    # object coordinates in metres, shifted per object so repeated parts differ
    co = g.new("ShaderNodeTexCoord").outputs["Object"]
    rnd = g.new("ShaderNodeObjectInfo").outputs["Random"]
    vec = g.new("ShaderNodeVectorMath", {0: co, 1: g.new("ShaderNodeVectorMath", {0: (37.1, 17.3, 51.7), "Scale": rnd}, operation="SCALE").outputs[0]}, operation="ADD").outputs[0]
    f = 1.0 / max(scale, 1e-6)

    def bumpy(h, dist, strength=0.6):
        if bump > 0:
            setin("Normal", g.new("ShaderNodeBump", {"Strength": min(1.0, strength * bump), "Distance": dist * scale, "Height": h}).outputs[0])

    def vary_rough(sc=9.0, amt=0.07):
        n = g.noise(vec, sc * f, 4)
        setin("Roughness", g.remap(n, max(0, r - amt * vary), min(1, r + amt * vary)))

    if k == "wood":
        ax = {"X": 0, "Y": 1, "Z": 2}.get(grain, 0)
        s = [16.0 * f] * 3
        s[ax] = 1.1 * f
        v1 = g.new("ShaderNodeVectorMath", {0: vec, 1: tuple(s)}, operation="MULTIPLY").outputs[0]
        s2 = [260.0 * f] * 3
        s2[ax] = 7.0 * f
        v2 = g.new("ShaderNodeVectorMath", {0: vec, 1: tuple(s2)}, operation="MULTIPLY").outputs[0]
        rings = g.noise(v1, 1.0, 5, 0.6, 1.2)
        fib = g.noise(v2, 1.0, 3)
        mixv = g.math("ADD", g.math("MULTIPLY", rings, 0.75), g.math("MULTIPLY", fib, 0.25))
        dark = c2 or tuple(x * y for x, y in zip(c, (0.45, 0.40, 0.36)))
        s3 = [2100.0 * f] * 3
        s3[ax] = 75.0 * f
        v3 = g.new("ShaderNodeVectorMath", {0: vec, 1: tuple(s3)}, operation="MULTIPLY").outputs[0]
        pore = g.remap(g.noise(v3, 1.0, 2), 0.0, 1.0, 0.60, 0.72)
        patch = g.noise(vec, 11 * f, 4)
        base = g.ramp(mixv, [(0.30, dark), (0.5, c), (0.70, _shades(c, 1.22))])
        tone = g.new("ShaderNodeHueSaturation", {"Color": base, "Hue": g.remap(patch, 0.488, 0.512), "Value": g.remap(patch, 0.78, 1.14)}).outputs[0]
        dk = g.new("ShaderNodeHueSaturation", {"Color": tone, "Value": 0.42}).outputs[0]
        col = g.mixc(g.math("MULTIPLY", pore, 0.55), tone, dk)
        # ingrained grime and handling: soft dark clouds drawn out along the grain
        s4 = [15.0 * f] * 3
        s4[ax] = 4.5 * f
        cloud = g.noise(g.new("ShaderNodeVectorMath", {0: vec, 1: tuple(s4)}, operation="MULTIPLY").outputs[0], 1.0, 6, 0.62, 0.6)
        used = 0.25 + 0.75 * min(1.0, (0.35 if dirt is None else dirt) * 1.6)
        col = g.mixc(g.math("MULTIPLY", g.remap(cloud, 0.0, 0.62, 0.50, 0.72), used), col, tuple(x * y for x, y in zip(c, (0.24, 0.17, 0.13))))
        setin("Base Color", col)
        setin("Roughness", g.math("ADD", g.remap(fib, r - 0.08, r + 0.10), g.remap(cloud, -0.07, 0.12)))
        if r < 0.5:
            setin("Coat Weight", 0.22)
            setin("Coat Roughness", 0.3)
        # shallow dents and a slightly uneven hand-sanded surface under the grain
        dent = g.remap(g.noise(vec, 34 * f, 2, 0.4), 0.0, 1.0, 0.30, 0.42)
        bumpy(g.math("ADD", g.math("SUBTRACT", mixv, g.math("MULTIPLY", pore, 0.5)), g.math("MULTIPLY", dent, 0.9)), 0.0006, 0.4)
    elif dm:
        vary_rough(60, 0.015 if k != "chrome" else 0.005)
        if k in ("steel", "aluminum") and bump > 0:
            sv = g.new("ShaderNodeVectorMath", {0: vec, 1: (14.0 * f, 900.0 * f, 900.0 * f)}, operation="MULTIPLY").outputs[0]
            bumpy(g.noise(sv, 1.0, 2), 0.00005, 0.12)
        if k == "blued":
            n = g.noise(vec, 70 * f, 8, 0.72)
            setin("Base Color", g.ramp(n, [(0.32, _shades(c, 0.82)), (0.5, c), (0.7, tuple(x * y for x, y in zip(c, (1.22, 1.15, 1.08))))]))
            setin("Roughness", g.remap(n, max(0, r - 0.07), min(1, r + 0.12)))
            bumpy(g.noise(vec, 700 * f, 3), 0.00008, 0.2)
        if k in ("blued", "steel", "aluminum") and wear > 0:
            # hairline scratches in two directions, broken up so that they do not cover everything
            m1 = 0.0
            for a_, b_ in (((90.0, 1500.0, 260.0), 0.0), ((520.0, 900.0, 70.0), 7.7)):
                q = g.new("ShaderNodeVectorMath", {0: g.new("ShaderNodeVectorRotate", {"Vector": vec, "Angle": 0.35 + b_}, rotation_type="AXIS_ANGLE").outputs[0],
                                                   1: tuple(x * f for x in a_)}, operation="MULTIPLY").outputs[0]
                m1 = g.math("MAXIMUM", g.remap(g.noise(q, 1.0, 1), 0.0, 1.0, 0.70, 0.76), m1)
            scr = g.math("MULTIPLY", m1, g.remap(g.noise(vec, 22 * f, 3), 0.0, 0.5 * min(1.0, 0.4 + wear), 0.45, 0.65))
            setin("Base Color", g.mixc(scr, socket("Base Color"), tuple(min(1.0, 0.30 + 0.55 * x) for x in c)))
            greasy = g.noise(vec, 17 * f, 5, 0.65, 0.8)
            setin("Roughness", g.math("ADD", socket("Roughness"), g.remap(greasy, -0.08 * min(1.0, wear / 0.2), 0.14 * min(1.0, wear / 0.2))))
        if k == "iron":
            n = g.noise(vec, 160 * f, 4)
            bumpy(n, 0.0006, 0.35)
    elif k == "paint":
        setin("Coat Weight", 0.7)
        setin("Coat Roughness", 0.06)
        vary_rough(6, 0.05)
        n = g.noise(vec, 3 * f, 3)
        setin("Base Color", g.ramp(n, [(0.3, _shades(c, 1 - 0.1 * vary)), (0.7, _shades(c, 1 + 0.06 * vary))]))
    elif k in ("plastic", "rubber"):
        vary_rough(12, 0.05)
        bumpy(g.noise(vec, 1400 * f, 2), 0.0001, 0.12 if k == "plastic" else 0.3)
    elif k in ("glass", "water"):
        setin("Transmission Weight", 1.0)
        setin("IOR", 1.45 if k == "glass" else 1.333)
        m.surface_render_method = "DITHERED"
        if hasattr(m, "use_raytrace_refraction"):
            m.use_raytrace_refraction = True
        if k == "water":
            bumpy(g.noise(vec, 14 * f, 3), 0.006, 0.4)
    elif k == "fabric":
        a = g.new("ShaderNodeVectorMath", {0: vec, 1: (1300 * f, 1300 * f, 260 * f)}, operation="MULTIPLY").outputs[0]
        d = g.new("ShaderNodeVectorMath", {0: vec, 1: (260 * f, 260 * f, 1300 * f)}, operation="MULTIPLY").outputs[0]
        h = g.math("MAXIMUM", g.noise(a, 1.0, 2), g.noise(d, 1.0, 2))
        big = g.noise(vec, 7 * f, 3)
        mx = g.math("ADD", g.math("MULTIPLY", h, 0.7), g.math("MULTIPLY", big, 0.3))
        setin("Base Color", g.ramp(mx, [(0.35, c2 or _shades(c, 0.62)), (0.68, _shades(c, 1.18))]))
        setin("Sheen Weight", 0.35)
        setin("Sheen Roughness", 0.5)
        bumpy(h, 0.0008, 0.5)
    elif k == "leather":
        vo = g.new("ShaderNodeTexVoronoi", {"Vector": vec, "Scale": 330 * f}, feature="DISTANCE_TO_EDGE").outputs[0]
        cre = g.remap(vo, 0, 1, 0.0, 0.25)
        big = g.noise(vec, 9 * f, 5)
        setin("Base Color", g.ramp(big, [(0.3, c2 or _shades(c, 0.6)), (0.7, _shades(c, 1.2))]))
        setin("Roughness", g.remap(big, r - 0.1, r + 0.12))
        bumpy(cre, 0.0005, 0.45)
    elif k == "ceramic":
        setin("Coat Weight", 0.6)
        setin("Coat Roughness", 0.04)
        vary_rough(8, 0.04)
        setin("Base Color", g.ramp(g.noise(vec, 5 * f, 3), [(0.3, _shades(c, 0.95)), (0.7, _shades(c, 1.03))]))
    elif k in ("stone", "concrete", "plaster", "soil", "food"):
        big, fine = g.noise(vec, (5 if k != "food" else 30) * f, 8, 0.62, 0.4), g.noise(vec, (90 if k != "food" else 240) * f, 5, 0.65)
        mx = g.math("ADD", g.math("MULTIPLY", big, 0.65), g.math("MULTIPLY", fine, 0.35))
        lo = {"stone": 0.5, "concrete": 0.72, "plaster": 0.88, "soil": 0.4, "food": 0.62}[k]
        setin("Base Color", g.ramp(mx, [(0.35, c2 or _shades(c, lo)), (0.65, _shades(c, 1.12))]))
        setin("Roughness", g.remap(fine, r - 0.1, min(1, r + 0.1)))
        if k == "concrete":  # sand grain, air holes and a few stains
            pit = g.remap(g.noise(vec, 210 * f, 2, 0.5), 1.0, 0.0, 0.27, 0.33)
            sand = g.remap(g.noise(vec, 1500 * f, 2, 0.6), 0.84, 1.12)
            tone = g.new("ShaderNodeVectorMath", {0: socket("Base Color"), "Scale": g.math("MULTIPLY", sand, g.remap(g.noise(vec, 9 * f, 9, 0.7, 1.5), 0.80, 1.10))}, operation="SCALE").outputs[0]
            setin("Base Color", g.mixc(g.math("MULTIPLY", pit, 0.75), tone, _shades(c, 0.35)))
            mx = g.math("SUBTRACT", mx, g.math("MULTIPLY", pit, 0.5))
        bumpy(mx, {"stone": 0.006, "concrete": 0.002, "plaster": 0.0012, "soil": 0.01, "food": 0.0012}[k], 0.55)
        if k == "food":
            setin("Subsurface Weight", 0.15)
            setin("Subsurface Scale", 0.004)
    elif k in ("brick", "tile"):
        # u = x+y works on any axis-aligned wall; floors use x,y directly
        sep = g.new("ShaderNodeSeparateXYZ", {0: co}).outputs
        nz = g.math("ABSOLUTE", g.new("ShaderNodeSeparateXYZ", {0: g.new("ShaderNodeNewGeometry").outputs["Normal"]}).outputs[2])
        flat = g.math("GREATER_THAN", nz, 0.7)
        inv = g.math("SUBTRACT", 1.0, flat)
        u = g.math("ADD", sep[0], g.math("MULTIPLY", sep[1], inv))
        w = g.math("ADD", g.math("MULTIPLY", sep[2], inv), g.math("MULTIPLY", sep[1], flat))
        uv = g.new("ShaderNodeCombineXYZ", {0: u, 1: w}).outputs[0]
        bw, bh, mo = (0.215, 0.065, 0.010) if k == "brick" else (0.15, 0.15, 0.004)
        grout = c2 or _rgb("#B9B2A6" if k == "brick" else "#8E8B84")
        br = g.new("ShaderNodeTexBrick", {"Vector": uv, "Color1": _shades(c, 0.75) + (1,), "Color2": _shades(c, 1.2) + (1,),
                                          "Mortar": grout + (1,), "Scale": 1.0, "Mortar Size": mo * scale / 2,
                                          "Brick Width": (bw + mo) * scale, "Row Height": (bh + mo) * scale})
        if k == "tile":
            br.offset = 0.0
        setin("Base Color", br.outputs[0])
        bumpy(g.math("SUBTRACT", 1.0, br.outputs[1]), 0.004, 0.8)
    elif k == "glow":
        setin("Emission Color", c + (1,))
        setin("Emission Strength", glow)
    elif k in ("skin", "wax", "fur"):
        n = g.noise(vec, 18 * f, 5)
        setin("Base Color", g.ramp(n, [(0.3, c2 or _shades(c, 0.82)), (0.7, _shades(c, 1.08))]))
        if k == "fur" and _hair:
            hi = g.new("ShaderNodeHairInfo").outputs
            # every strand slightly different, dark at the root, paler at the tip
            sh = g.math("MULTIPLY", g.remap(hi["Random"], 0.88, 1.40, 0.0, 1.0), g.remap(hi["Intercept"], 0.62, 1.22, 0.0, 0.80))
            setin("Sheen Weight", 0.0)
            setin("Specular IOR Level", 0.35)
            setin("Roughness", 0.42)
        elif k == "fur":
            sv = g.new("ShaderNodeVectorMath", {0: vec, 1: (420 * f, 420 * f, 60 * f)}, operation="MULTIPLY").outputs[0]
            bumpy(g.noise(sv, 1.0, 3), 0.004, 0.7)
            setin("Sheen Weight", 0.25)
            setin("Sheen Tint", c + (1,))
        else:
            setin("Subsurface Weight", 0.25)
            setin("Subsurface Scale", 0.01)
            vary_rough(30, 0.08)
            bumpy(g.noise(vec, 500 * f, 3), 0.0003, 0.2)
    elif k == "leaf":
        n = g.noise(vec, 22 * f, 4)
        setin("Base Color", g.ramp(g.math("ADD", g.math("MULTIPLY", n, 0.6), g.math("MULTIPLY", rnd, 0.4)), [(0.2, c2 or _shades(c, 0.55)), (0.75, _shades(c, 1.35))]))
        setin("Subsurface Weight", 0.12)
        setin("Subsurface Scale", 0.004)
        vary_rough(30, 0.1)
    elif k == "ink":
        setin("Specular IOR Level", 0.15)
    elif k == "paper":
        bumpy(g.noise(vec, 300 * f, 4), 0.0003, 0.2)
    where = g.new("ShaderNodeAttribute", attribute_name="mk_p").outputs["Vector"] if _hair else g.new("ShaderNodeNewGeometry").outputs["Position"]
    if photo and _S["ref"]:
        rf = _S["ref"]
        s_ = g.new("ShaderNodeSeparateXYZ", {0: where}).outputs
        u_ = g.new("ShaderNodeMapRange", {0: s_[rf["ax"]], 1: rf["left"], 2: rf["left"] + rf["sg"] * rf["size"][0], 3: 0.0, 4: 1.0}, clamp=False).outputs[0]
        if rf["down"]:
            sv = g.new("ShaderNodeVectorMath", {0: where, 1: tuple(float(c) for c in rf["M"][rf["up"], :3])}, operation="DOT_PRODUCT").outputs["Value"]
            sv = g.math("ADD", sv, float(rf["M"][rf["up"], 3]))
        else:
            sv = s_[rf["up"]]
        v_ = g.new("ShaderNodeMapRange", {0: sv, 1: rf["bottom"], 2: rf["bottom"] + rf["size"][1], 3: 0.0, 4: 1.0}, clamp=False).outputs[0]
        if k not in ("fur", "skin") and _misfit_rule(k, c):  # mk_fold = (from, width, 1 across | 2 up): only this stretch of the photo shows the right material
            fo_ = g.new("ShaderNodeSeparateXYZ", {0: g.new("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="mk_fold").outputs["Vector"]}).outputs
            fold = lambda q, n: g.math("ADD", g.math("MULTIPLY", q, g.math("SUBTRACT", 1.0, n)), g.math("MULTIPLY", g.math("ADD", fo_[0], g.math("PINGPONG", g.math("SUBTRACT", q, fo_[0]), fo_[1])), n))
            u_, v_ = (fold(q, g.math("SUBTRACT", 1.0, g.math("MINIMUM", g.math("ABSOLUTE", g.math("SUBTRACT", fo_[2], w)), 1.0))) for q, w in ((u_, 1.0), (v_, 2.0)))
        ti = g.new("ShaderNodeTexImage", {0: g.new("ShaderNodeCombineXYZ", {0: u_, 1: v_}).outputs[0]}, interpolation="Cubic", extension="EXTEND")
        hi_, lo_ = max(c), min(c)
        own_cast = hi_ > 0.012 and hi_ - lo_ > 0.3 * hi_ and max(c[1], c[2]) > 1.05 * c[0]  # a coat that really is blue or green
        warm_ = k in ("fur", "skin", "leather", "rubber") and not own_cast
        warm_ = (2 if k == "fur" else 1) if warm_ else 0
        m["mk_warm"] = warm_
        ti.image = _photo_image(rf, warm_)
        nn = g.new("ShaderNodeAttribute", attribute_name="mk_n").outputs["Vector"] if _hair else g.new("ShaderNodeNewGeometry").outputs["Normal"]
        dep = 3 - rf["ax"] - rf["up"]
        face_ = g.new("ShaderNodeSeparateXYZ", {0: nn}).outputs[dep]
        near_ = photo_side == "near" or (photo_side is None and k != "wood")
        if photo_rest == "auto" and k not in ("fur", "skin", "leather", "fabric"):
            photo_rest = None
        if near_ and photo_rest:
            q0, q1, q2, q3 = _photo_patch(rf, color) if photo_rest == "auto" else (min(photo_rest[0], photo_rest[2]), min(photo_rest[1], photo_rest[3]), max(photo_rest[0], photo_rest[2]), max(photo_rest[1], photo_rest[3]))
            dx_ = s_[3 - rf["ax"] - rf["up"]]
            nv = g.new("ShaderNodeSeparateXYZ", {0: g.new("ShaderNodeAttribute", attribute_name="mk_n").outputs["Vector"] if _hair else g.new("ShaderNodeNewGeometry").outputs["Normal"]}).outputs
            lift = g.math("ADD", s_[rf["up"]], g.math("MULTIPLY", dx_, 0.7))
            pv = g.new("ShaderNodeMapRange", {0: g.math("ADD", g.math("PINGPONG", lift, q3 - q1), q1), 1: rf["bottom"], 2: rf["bottom"] + rf["size"][1], 3: 0.0, 4: 1.0}, clamp=False).outputs[0]
            two = []
            for h_ in (dx_, s_[rf["ax"]]):
                pu = g.new("ShaderNodeMapRange", {0: g.math("ADD", g.math("PINGPONG", h_, q2 - q0), q0), 1: rf["left"], 2: rf["left"] + rf["sg"] * rf["size"][0], 3: 0.0, 4: 1.0}, clamp=False).outputs[0]
                t2 = g.new("ShaderNodeTexImage", {0: g.new("ShaderNodeCombineXYZ", {0: pu, 1: pv}).outputs[0]}, interpolation="Cubic", extension="EXTEND")
                t2.image = ti.image
                two.append(t2.outputs["Color"])
            side_ = g.new("ShaderNodeMapRange", {0: g.math("SUBTRACT", g.math("ABSOLUTE", nv[3 - rf["ax"] - rf["up"]]), g.math("ABSOLUTE", nv[rf["ax"]])), 1: -0.25, 2: 0.25, 3: 0.0, 4: 1.0}, interpolation_type="SMOOTHSTEP").outputs[0]
            setin("Base Color", g.mixc(0.88 * min(1.0, float(photo)), socket("Base Color"), g.mixc(side_, two[0], two[1])))
        if near_ and photo_rest:
            pa_ = _to_lin(_sample(rf["a"], *(q.ravel() for q in np.meshgrid(np.linspace(*sorted(_metric_px(rf, (q0, q1), (q2, q3))[0]), 40), np.linspace(*sorted(_metric_px(rf, (q0, q1), (q2, q3))[1]), 40))))).mean(0)
            pat = g.new("ShaderNodeVectorMath", {0: g.mixc(side_, two[0], two[1]), 1: (0.3, 0.6, 0.1)}, operation="DOT_PRODUCT").outputs["Value"]
            pat = g.math("POWER", g.math("MINIMUM", g.math("MAXIMUM", g.math("DIVIDE", pat, max(0.004, float(pa_ @ (0.3, 0.6, 0.1)))), 0.40), 1.6), 0.7)
            fl_ = g.new("ShaderNodeVectorMath", {0: g.new("ShaderNodeAttribute", attribute_name="mk_fill").outputs["Color"], "Scale": pat}, operation="SCALE").outputs[0]
            setin("Base Color", g.mixc(g.new("ShaderNodeAttribute", attribute_name="mk_fillw").outputs["Fac"], socket("Base Color"), fl_))
        if near_:  # towards the camera of the photo
            sgn = {"front": -1.0, "back": 1.0, "right": 1.0, "left": -1.0, "top": 1.0}[rf["view"]]
            face_ = g.math("MULTIPLY", face_, sgn)
        else:
            face_ = g.math("ABSOLUTE", face_)
        amt = g.new("ShaderNodeMapRange", {0: face_, 1: 0.05, 2: 0.42, 3: 0.0, 4: min(1.0, float(photo))}, interpolation_type="SMOOTHSTEP").outputs[0]
        amt = g.math("MULTIPLY", amt, g.math("SUBTRACT", 1.0, g.new("ShaderNodeAttribute", attribute_name="mk_hidden").outputs["Fac"]))
        pic_ = ti.outputs["Color"]
        if k not in ("fur", "skin"):
            if not (near_ and photo_rest):  # sides the photo does not show: same tone as the side it shows
                tn_ = g.new("ShaderNodeVectorMath", {0: g.new("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="mk_tone").outputs["Vector"], 1: (1, 1, 1)}, operation="ADD").outputs[0]
                own_ = socket("Base Color")
                setin("Base Color", g.new("ShaderNodeVectorMath", {0: own_ if isinstance(own_, bpy.types.NodeSocket) else tuple(own_)[:3], 1: tn_}, operation="MULTIPLY").outputs[0])
            rule = _misfit_rule(k, c)
            if rule:
                tl_ = g.new("ShaderNodeTexImage", {0: ti.inputs[0].links[0].from_socket}, interpolation="Cubic", extension="EXTEND")
                tl_.image = bpy.data.images[ti.image.name + "_lo"]
                if rule[0] == "lum":
                    q_ = g.new("ShaderNodeVectorMath", {0: tl_.outputs["Color"], 1: (0.3, 0.6, 0.1)}, operation="DOT_PRODUCT").outputs["Value"]
                else:
                    sp_ = g.new("ShaderNodeSeparateColor", {0: tl_.outputs["Color"]}).outputs
                    q_ = g.math("DIVIDE", g.math("ADD", sp_[0], 0.006), g.math("ADD", sp_[1], 0.006))
                ok_ = g.new("ShaderNodeMapRange", {0: q_, 1: rule[1], 2: rule[2], 3: 1.0 if rule[1] < rule[2] and rule[0] != "warm" else 0.0, 4: 0.0 if rule[0] != "warm" else 1.0}, interpolation_type="SMOOTHSTEP").outputs[0]
                amt = g.math("MULTIPLY", amt, g.math("MAXIMUM", ok_, g.new("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="mk_allphoto").outputs["Fac"]))
            if dm and c[2] < 1.25 * max(c[0], c[1]):  # steel mirrors the blue sky; that is not its colour
                sp_ = g.new("ShaderNodeSeparateColor", {0: pic_}).outputs
                gr_ = g.math("MINIMUM", sp_[1], g.math("MULTIPLY", sp_[0], 1.05))
                pic_ = g.new("ShaderNodeCombineColor", {0: sp_[0], 1: gr_, 2: g.math("MINIMUM", sp_[2], g.math("MULTIPLY", g.math("MAXIMUM", sp_[0], gr_), 1.09))}).outputs[0]
            fine_ = float(np.clip(1.25 - rf["ppm"] / 7000.0, 0.3, 1.0))
            if k == "wood":
                pic_ = g.mixc(g.math("MULTIPLY", pore, 0.34 * fine_), pic_, g.new("ShaderNodeVectorMath", {0: pic_, "Scale": 0.35}, operation="SCALE").outputs[0])
                pic_ = g.new("ShaderNodeVectorMath", {0: pic_, "Scale": g.remap(fib, 1 - 0.13 * fine_, 1 + 0.13 * fine_)}, operation="SCALE").outputs[0]
            elif dm and k != "chrome":
                pic_ = g.new("ShaderNodeVectorMath", {0: pic_, "Scale": g.remap(g.noise(vec, 2300 * f, 4, 0.75), 1 - 0.16 * fine_, 1 + 0.16 * fine_)}, operation="SCALE").outputs[0]
    if photo and _S["ref"]:
        setin("Base Color", g.mixc(amt, socket("Base Color"), pic_))
    for ax, hexc, lo, hi in ([fade] if fade and isinstance(fade[0], str) else fade or []):
        ax = ax.upper()
        if ax == "T":
            p = g.new("ShaderNodeAttribute", attribute_name="mk_t").outputs["Fac"]
        else:
            p = g.new("ShaderNodeSeparateXYZ", {0: where}).outputs["XYZ".index(ax)]
        wob = g.math("MULTIPLY", g.math("SUBTRACT", g.noise(vec, 60 * f, 3), 0.5), 1.2 * abs(hi - lo))
        t = g.new("ShaderNodeMapRange", {0: g.math("ADD", p, wob), 1: lo, 2: hi, 3: 0.0, 4: 1.0}, interpolation_type="SMOOTHSTEP").outputs[0]
        setin("Base Color", g.mixc(t, socket("Base Color"), _rgb(hexc)))
    if _hair:
        col = socket("Base Color")
        setin("Base Color", g.new("ShaderNodeVectorMath", {0: col, "Scale": sh}, operation="SCALE").outputs[0])
        if HBAL_:  # c * (1 + k max) / (1 + k c): the strongest channel stays, the others rise
            sp_ = g.new("ShaderNodeSeparateColor", {0: col}).outputs
            top_ = g.math("MAXIMUM", g.math("MAXIMUM", sp_[0], sp_[1]), sp_[2])
            num_ = g.new("ShaderNodeVectorMath", {0: col, "Scale": g.math("ADD", g.math("MULTIPLY", top_, HBAL_), 1.0)}, operation="SCALE").outputs[0]
            den_ = g.new("ShaderNodeVectorMath", {0: g.new("ShaderNodeVectorMath", {0: col, "Scale": HBAL_}, operation="SCALE").outputs[0], 1: (1, 1, 1)}, operation="ADD").outputs[0]
            col = g.new("ShaderNodeVectorMath", {0: num_, 1: den_}, operation="DIVIDE").outputs[0]
        hb = g.new("ShaderNodeBsdfHairPrincipled", {"Color": g.new("ShaderNodeVectorMath", {0: g.new("ShaderNodeGamma", {0: g.new("ShaderNodeHueSaturation", {"Color": col, "Saturation": HSAT_}).outputs[0], 1: HGAM_}).outputs[0], "Scale": g.remap(g.new("ShaderNodeHairInfo").outputs["Random"], 0.80, 1.14, 0.0, 1.0)}, operation="SCALE").outputs[0]})
        for q_, v in (("Roughness", 0.42), ("Radial Roughness", 0.55), ("Coat", 0.0), ("Random Roughness", 0.2)):
            if q_ in hb.inputs:
                hb.inputs[q_].default_value = v
        out.target = "EEVEE"
        o2 = g.new("ShaderNodeOutputMaterial")
        o2.target = "CYCLES"
        if HMIX_:
            db = g.new("ShaderNodeBsdfDiffuse", {"Color": g.new("ShaderNodeVectorMath", {0: col, "Scale": 1.3}, operation="SCALE").outputs[0]})
            mx = g.new("ShaderNodeMixShader", {0: HMIX_})
            g.t.links.new(hb.outputs[0], mx.inputs[1])
            g.t.links.new(db.outputs[0], mx.inputs[2])
            hb = mx
        g.t.links.new(hb.outputs[0], o2.inputs[0])
        return m
    solid = k not in ("glass", "water", "glow", "leaf", "skin", "wax", "food", "ink")
    if wear > 0 and solid:
        if dm:
            bare, br = tuple(min(1.0, 0.45 + 0.4 * x) for x in c), 0.26
        elif k == "wood":
            bare, br = _shades(c, 1.7), 0.62
        else:
            bare, br = _rgb("#8C8E90") if k == "paint" else _shades(c, 1.45), 0.5
        # small sharp rubs, not soft clouds
        big, fine = g.noise(vec, 38 * f, 8, 0.74, 0.5), g.noise(vec, 320 * f, 5, 0.72)
        n = g.math("ADD", g.math("MULTIPLY", big, 0.55), g.math("MULTIPLY", fine, 0.45))
        # edges are mostly rubbed, open surfaces only in patches
        # crests of pressed ribs rub bare first
        n = g.math("ADD", n, g.math("MULTIPLY", g.math("MAXIMUM", g.new("ShaderNodeAttribute", attribute_name="mk_press").outputs["Fac"], 0.0), 0.10))
        cut0 = (0.55 - 0.22 * wear) if _edge else (0.70 - 0.13 * wear)
        w = g.math("MULTIPLY", g.remap(n, 0.0, 1.0, cut0, cut0 + (0.20 if _edge else 0.045)), 0.80 if _edge else 0.42)
        setin("Base Color", g.mixc(w, socket("Base Color"), bare))
        rs = socket("Roughness")
        setin("Roughness", g.math("ADD", g.math("MULTIPLY", rs, g.math("SUBTRACT", 1.0, w)), g.math("MULTIPLY", w, br)))
        if k == "paint":
            setin("Metallic", w)
    d = (0.35 if solid and k not in ("chrome", "gold", "paper") else 0.0) if dirt is None else dirt
    if d > 0:
        ao = g.new("ShaderNodeAmbientOcclusion", {"Distance": 0.012 * scale}).outputs["AO"]
        grime = g.math("MULTIPLY", g.remap(ao, 1.0, 0.0, 0.35, 0.95), d)
        setin("Base Color", g.mixc(grime, socket("Base Color"), tuple(x * 0.18 for x in c)))
    return m


def paint(obj, material, faces=None):
    """Assign a material. faces = optional "top"|"bottom"|"front"|"back"|"left"|"right" to colour only those faces."""
    if isinstance(material, str):
        if material not in bpy.data.materials:
            raise KeyError(f"no material called {material!r}. Existing: {[m.name for m in bpy.data.materials]}")
        material = bpy.data.materials[material]
    for o in _objs(obj):
        m = material
        a = json.loads(m.get("mk_args", "{}"))
        if a.get("kind") == "wood":
            d = [max(v.co[i] for v in o.data.vertices) - min(v.co[i] for v in o.data.vertices) for i in range(3)]
            ax = "XYZ"[d.index(max(d))]
            nm = f"{material.name}_{ax}" if ax != "X" else material.name
            m = bpy.data.materials.get(nm) or mat(nm, grain=ax, **a)
            a["grain"] = ax
        if faces is None:
            o.data.materials.clear()
            o.data.materials.append(m)
            bev = o.modifiers.get("Bevel")
            if a.get("wear") and bev:
                o.data.materials.append(bpy.data.materials.get(m.name + "_edge") or mat(m.name + "_edge", _edge=True, **a))
                bev.material = 1
        else:
            d = Vector({"top": (0, 0, 1), "bottom": (0, 0, -1), "front": (0, -1, 0), "back": (0, 1, 0), "left": (-1, 0, 0), "right": (1, 0, 0)}[faces])
            o.data.materials.append(m)
            i = len(o.data.materials) - 1
            for p in o.data.polygons:
                if (o.matrix_basis.to_3x3() @ p.normal).dot(d) > 0.8:
                    p.material_index = i
    return obj


# --------------------------------------------------------------------------
# scene look
# --------------------------------------------------------------------------


def view(az=35, el=18, lens=70, aspect=4 / 3):
    """Hero camera. az: 0=front, 90=right side (+X), 180=back, -35=front-left. el = degrees above the horizon.
    aspect = final image width/height: 0.8 portrait for characters, 1.33 default, 1.78 for long objects."""
    _S["view"] = dict(az=az, el=el, lens=lens, aspect=aspect)


def studio(style="light", backdrop=None, strength=1.0):
    """Lighting: photo (softboxes and dark surroundings, best for metal and products) | flatlay (seen from above, lying on a surface:
    backdrop = "wood", "concrete", "fabric", "leather", "stone" or a colour) | light | dark | warm | dusk | outdoor | none (you add your own lights).
    backdrop = "#RRGGBB" or ("#floor", "#sky") for a gradient."""
    if style not in ("photo", "flatlay", "light", "dark", "warm", "dusk", "outdoor", "none"):
        raise ValueError("studio style must be photo, flatlay, light, dark, warm, dusk, outdoor or none")
    _S["studio"] = dict(style=style, backdrop=backdrop, strength=strength)


def spec(size=None, parts=None, ground=True):
    """Declare intended dimensions so check() can compare. size=(x,y,z) of the whole model.
    parts = {"Seat": (x,y,z), ...}; each key matches every object whose name starts with it."""
    _S["spec"] = dict(size=size, parts=parts or {}, ground=ground)


def _tag(o):
    o["mk_studio"] = 1
    return o


def _setup_studio():
    sc = bpy.context.scene
    for o in [o for o in sc.objects if o.get("mk_studio")]:
        bpy.data.objects.remove(o, do_unlink=True)
    b = bounds()
    R = max(0.5 * math.dist(b["min"], b["max"]), 1e-4)
    c = Vector(b["center"])
    st = _S["studio"]
    style = st.get("style", "light")
    k = st.get("strength", 1.0)
    flat = style == "flatlay"
    bd = st.get("backdrop") or {"photo": ("#77797B", "#3E4043"), "flatlay": "concrete", "light": "#C9CCD0", "dark": "#26282C", "warm": "#D8C6B0", "dusk": ("#D9977A", "#17384A"), "outdoor": "#8C9A6E", "none": "#808388"}[style]
    surface = {"wood": "#6B5038", "concrete": "#85827C", "fabric": "#5A5E50", "leather": "#4A3528", "stone": "#6A6966"}
    lying_on = bd if flat and bd in surface else None
    bg, bg2 = (_rgb(surface.get(bd, bd)), None) if isinstance(bd, str) else (_rgb(bd[0]), _rgb(bd[1]))
    col = sc.collection
    # ground + curved wall
    if "mk_backdrop" in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials["mk_backdrop"])
    m = bpy.data.materials.new("mk_backdrop")
    p = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = bg + (1,)
    p.inputs["Roughness"].default_value = 0.75
    p.inputs["Specular IOR Level"].default_value = 0.2
    if bg2:
        g = _N(m)
        z = g.new("ShaderNodeSeparateXYZ", {0: g.new("ShaderNodeNewGeometry").outputs["Position"]}).outputs[2]
        h = g.new("ShaderNodeMapRange", {0: z, 1: b["min"][2] - 0.3 * R, 2: b["min"][2] + 2.6 * R}, interpolation_type="SMOOTHERSTEP").outputs[0]
        gr = g.ramp(h, [(0.0, bg), (1.0, bg2)])
        m.node_tree.links.new(gr, p.inputs["Base Color"])
        m.node_tree.links.new(gr, p.inputs["Emission Color"])  # keeps the sky colour true under coloured light
        g2 = g.ramp(h, [(0.0, (0, 0, 0)), (1.0, (0.6, 0.6, 0.6))])
        m.node_tree.links.new(g2, p.inputs["Emission Strength"])
    z0 = 0.0 if not _S["spec"] or _S["spec"]["ground"] else b["min"][2] - 0.35 * R
    W = 60 * R
    prof = [(-W, 0), (6 * R, 0)] + [(6 * R + 6 * R * math.sin(a), 6 * R - 6 * R * math.cos(a)) for a in np.linspace(0, math.pi / 2, 24)] + [(12 * R, W)]
    v = [(s * W, y, z) for y, z in prof for s in (-1, 1)]
    f = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(prof) - 1)]
    me = bpy.data.meshes.new("mk_backdrop")
    me.from_pydata(v, [], f)
    me.shade_smooth()
    me.materials.append(m)
    cyc = _tag(bpy.data.objects.new("mk_backdrop", me))
    cyc.location = (c.x, c.y, z0 - 1e-4 * R)
    if flat:  # a table top seen from above: an upright sheet right behind the model
        me.clear_geometry()
        me.from_pydata([(-W, 0, -W), (W, 0, -W), (W, 0, W), (-W, 0, W)], [], [(0, 1, 2, 3)])
        dg = bpy.context.evaluated_depsgraph_get()
        back = []
        for x_ in np.linspace(b["min"][0], b["max"][0], 70):
            for z_ in np.linspace(b["min"][2], b["max"][2], 40):
                h_ = sc.ray_cast(dg, Vector((x_, b["max"][1] + R, z_)), Vector((0, -1, 0)))
                if h_[0]:
                    back.append(h_[1].y)
        cyc.location = (c.x, float(np.percentile(back, 93)) + 2e-4 * R if back else b["max"][1], c.z)
        cyc["mk_flat"] = 1
        if lying_on:
            me.materials.clear()
            me.materials.append(mat("mk_surface", lying_on, surface[bd], scale={"concrete": 0.45, "stone": 0.5, "wood": 1.0}.get(bd, 0.8) * float(np.clip(R / 0.45, 0.25, 4.0)), dirt=0.0))
    col.objects.link(cyc)
    # light rig that follows the camera azimuth
    rig = _tag(bpy.data.objects.new("mk_rig", None))
    rig.location = c
    col.objects.link(rig)
    warm = {"photo": (1, 0.97, 0.93), "flatlay": (1, 0.96, 0.9), "light": (1, 0.96, 0.9), "dark": (1, 0.93, 0.85), "warm": (1, 0.84, 0.66), "dusk": (1, 0.80, 0.60), "outdoor": (1, 0.93, 0.8), "none": (1, 1, 1)}[style]
    lights = [("key", (-2.6, -2.6, 3.2), 2.2, 235, warm), ("fill", (3.4, -2.4, 1.2), 3.2, 60, (0.86, 0.92, 1)),
              ("rim", (1.6, 3.4, 3.0), 1.6, 200, (0.93, 0.96, 1))]
    if style == "dark":
        lights = [("key", (-2.8, -2.0, 3.0), 1.8, 330, warm), ("fill", (3.4, -2.4, 1.0), 3.0, 35, (0.7, 0.82, 1)),
                  ("rim", (2.2, 3.2, 2.6), 1.4, 520, (0.75, 0.86, 1))]
    if style == "photo":  # one big softbox above, a strip on each side: bright edges and dark gaps for metal to mirror
        lights = [("key", (-1.1, -1.7, 3.0), (3.4, 1.3), 250, warm), ("strip", (3.3, -1.3, 0.9), (0.5, 2.6), 90, (0.9, 0.95, 1)),
                  ("rim", (-0.4, 3.2, 2.3), (3.6, 1.6), 115, (0.92, 0.96, 1)), ("fill", (-1.6, -4.2, 0.9), (3.4, 2.2), 78, (1, 0.99, 0.97))]
    if flat:
        lights = [("key", (-2.3, -2.4, 2.5), (1.5, 1.5), 340, warm), ("fill", (1.6, -4.2, 0.2), (3.4, 3.0), 92, (0.94, 0.97, 1))]
    if style == "dusk":
        lights = [("key", (-2.4, -2.8, 2.6), 1.7, 270, warm), ("fill", (3.4, -2.2, 1.2), 3.0, 45, (0.55, 0.75, 1)),
                  ("rim", (2.4, 3.0, 2.6), 1.4, 420, (0.5, 0.75, 1))]
    if style not in ("photo", "flatlay"):
        lights.append(("card", (0.5, -4.6, 1.3), 4.2, {"dark": 35, "dusk": 40}.get(style, 95), (1, 1, 1)))
    if style == "none":
        lights = []
    if style == "outdoor":
        s = bpy.data.lights.new("mk_sun", "SUN")
        s.energy, s.angle, s.color = 3.6 * k, math.radians(1.5), warm
        o = _tag(bpy.data.objects.new("mk_sun", s))
        o.parent = rig
        o.rotation_euler = (math.radians(48), 0, math.radians(-38))
        col.objects.link(o)
        lights = []
    for nm, pos, size, pw, colr in lights:
        l = bpy.data.lights.new("mk_" + nm, "AREA")
        if isinstance(size, tuple):
            l.shape, l.size, l.size_y = "RECTANGLE", size[0] * R, size[1] * R
        else:
            l.shape, l.size = "DISK", size * R
        l.energy, l.color = pw * R * R * k, colr
        o = _tag(bpy.data.objects.new("mk_" + nm, l))
        o.parent = rig
        o.location = Vector(pos) * R
        o.rotation_euler = (-Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        col.objects.link(o)
    w = bpy.data.worlds.get("mk_world") or bpy.data.worlds.new("mk_world")
    sc.world = w
    nt = w.node_tree
    nt.nodes.clear()
    bgn, plain, mix = nt.nodes.new("ShaderNodeBackground"), nt.nodes.new("ShaderNodeBackground"), nt.nodes.new("ShaderNodeMixShader")
    plain.inputs[0].default_value = (0.36, 0.36, 0.37, 1)
    nt.links.new(nt.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(bgn.outputs[0], mix.inputs[1])
    nt.links.new(plain.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes.new("ShaderNodeOutputWorld").inputs[0])
    amb = {"photo": ((0.82, 0.84, 0.88), 0.24), "flatlay": ((0.8, 0.86, 0.95), 0.32), "light": ((0.8, 0.86, 0.95), 0.55), "dark": ((0.35, 0.42, 0.55), 0.12), "warm": ((1, 0.86, 0.7), 0.4), "dusk": ((0.5, 0.62, 0.85), 0.25), "none": ((0.7, 0.75, 0.85), 0.05), "outdoor": ((0.45, 0.65, 1.0), 0.9)}[style]
    # dark floor / bright sky gradient so polished metal has something to reflect
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(nt.nodes.new("ShaderNodeTexCoord").outputs["Generated"], sep.inputs[0])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs[1].default_value, mr.inputs[2].default_value = -1, 1
    nt.links.new(sep.outputs[2], mr.inputs[0])
    rp = nt.nodes.new("ShaderNodeValToRGB")
    e = rp.color_ramp.elements
    e.new(0.5), e.new(0.56)
    for el, (pos, f) in zip(e, [(0.0, 0.3), (0.44, 0.35), (0.56, 0.95), (1.0, 1.25)]):
        el.position = pos
        el.color = tuple(x * f for x in amb[0]) + (1,)
    nt.links.new(mr.outputs[0], rp.inputs[0])
    nt.links.new(rp.outputs[0], bgn.inputs[0])
    bgn.inputs[1].default_value = amb[1] * k
    cam = bpy.data.cameras.new("mk_camera")
    co = _tag(bpy.data.objects.new("mk_camera", cam))
    col.objects.link(co)
    sc.camera = co
    try:
        sc.view_settings.view_transform = "Khronos PBR Neutral"  # keeps hex colours true
    except TypeError:
        sc.view_settings.view_transform = "AgX"
    return cyc, rig, co, R


def _turn(rig, cyc, az, el=0, ortho=False):
    """Turn lights and backdrop with the camera. A flatlay surface stays put and is hidden from views that would look through it."""
    if cyc.get("mk_flat"):
        a = (az + 180) % 360 - 180
        cyc.hide_render = ortho or abs(a) > 70 or el > 60
        rig.rotation_euler = (0, 0, math.radians(az) if cyc.hide_render else 0)
    else:
        rig.rotation_euler = cyc.rotation_euler = (0, 0, math.radians(az))
        cyc.hide_render = ortho


def _aim(cam, pts, az, el, lens=70, ortho=False, aspect=1.0, margin=1.12):
    a, e = math.radians(az), math.radians(el)
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    q = (-d).to_track_quat("-Z", "Y")
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = q
    M = np.array(q.to_matrix())
    L = pts @ M  # camera-space coords
    lo, hi = L.min(0), L.max(0)
    mid = (lo + hi) / 2
    size = max(float(np.linalg.norm(hi - lo)), 1e-5)
    data = cam.data
    data.clip_start, data.clip_end = size * 0.005, size * 200
    if ortho:
        data.type = "ORTHO"
        h = max((hi[0] - lo[0]) / aspect, hi[1] - lo[1]) * margin
        data.ortho_scale = h * max(aspect, 1.0)
        ctr = M @ mid
        cam.location = Vector(ctr) + d * size * 3
        return
    data.type = "PERSP"
    data.lens = lens
    tx = (data.sensor_width / 2 / lens) * (1 if aspect >= 1 else aspect)
    ty = tx / aspect
    # solve the smallest distance at which every point is inside the frame, recentring as we go
    cx, cy = mid[0], mid[1]
    for _ in range(12):
        dx = np.abs(L[:, 0] - cx) * margin / tx + L[:, 2]
        dy = np.abs(L[:, 1] - cy) * margin / ty + L[:, 2]
        z = max(dx.max(), dy.max())
        px, py = (L[:, 0] - cx) / (z - L[:, 2]), (L[:, 1] - cy) / (z - L[:, 2])
        depth = z - mid[2]
        cx += (px.max() + px.min()) / 2 * depth * 0.8
        cy += (py.max() + py.min()) / 2 * depth * 0.8
    dx = np.abs(L[:, 0] - cx) * margin / tx + L[:, 2]
    dy = np.abs(L[:, 1] - cy) * margin / ty + L[:, 2]
    z = max(dx.max(), dy.max())
    cam.location = Vector(M @ np.array([cx, cy, z]))


_FONT = {
    "A": "0E11111F111111", "B": "1E11111E11111E", "C": "0E11101010110E", "D": "1E11111111111E", "E": "1F10101E10101F", "F": "1F10101E101010",
    "G": "0E11101711110F", "H": "1111111F111111", "I": "0E04040404040E", "J": "0702020202120C", "K": "11121418141211", "L": "1010101010101F",
    "M": "111B1515111111", "N": "11111915131111", "O": "0E11111111110E", "P": "1E11111E101010", "Q": "0E11111115120D", "R": "1E11111E141211",
    "S": "0F10100E01011E", "T": "1F040404040404", "U": "1111111111110E", "V": "11111111110A04", "W": "11111115151B11", "X": "11110A040A1111",
    "Y": "1111110A040404", "Z": "1F01020408101F", "0": "0E11131519110E", "1": "040C040404040E", "2": "0E11010204081F", "3": "1F02040201110E",
    "4": "02060A121F0202", "5": "1F101E0101110E", "6": "0608101E11110E", "7": "1F010204080808", "8": "0E11110E11110E", "9": "0E11110F01020C",
    ".": "00000000000C0C", "-": "0000001F000000", "_": "0000000000001F", "/": "00010204081000", " ": "00000000000000",
}


def _label(img, s, x, y, k=2):
    """img is top-down RGB float array."""
    s = str(s).upper()
    w = len(s) * 6 * k + 2 * k
    img[y:y + 11 * k, x:x + w] = 0.08
    for i, ch in enumerate(s):
        rows = _FONT.get(ch, _FONT["-"])
        for r in range(7):
            bits = int(rows[2 * r:2 * r + 2], 16)
            for cc in range(5):
                if bits >> (4 - cc) & 1:
                    yy, xx = y + (r + 2) * k, x + (cc + i * 6) * k + 2 * k
                    img[yy:yy + k, xx:xx + k] = 1.0


def _read_png(path):
    im = bpy.data.images.load(path, check_existing=False)
    w, h = im.size
    a = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(h, w, 4)[::-1]


def _write_png(path, rgb):
    h, w = rgb.shape[:2]
    im = bpy.data.images.new("mk_sheet", w, h, alpha=False)
    a = np.ones((h, w, 4), dtype=np.float32)
    a[..., :3] = rgb[..., :3]
    im.pixels.foreach_set(a[::-1].ravel())
    im.filepath_raw, im.file_format = path, "PNG"
    im.save()
    bpy.data.images.remove(im)


def _fit(a, W, H, bg=0.5):
    h, w = a.shape[:2]
    s = min(W / w, H / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    yi, xi = (np.arange(nh) / s).astype(int).clip(0, h - 1), (np.arange(nw) / s).astype(int).clip(0, w - 1)
    out = np.full((H, W, 3), bg, dtype=np.float32)
    y0, x0 = (H - nh) // 2, (W - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = a[yi][:, xi][..., :3]
    return out


def _clay():
    m = bpy.data.materials.get("mk_clay") or bpy.data.materials.new("mk_clay")
    p = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = (0.42, 0.40, 0.38, 1)
    p.inputs["Roughness"].default_value = 0.6
    return m


def _render(path, w, h, engine, samples, transparent=False):
    sc = bpy.context.scene
    r = sc.render
    r.engine = engine
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.film_transparent = transparent
    r.filepath = path
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA" if transparent else "RGB"
    if engine == "CYCLES":
        sc.cycles.samples = samples
        sc.cycles.use_denoising = True
        sc.cycles.device = "CPU"
        sc.cycles.max_bounces = 10
        sc.cycles.time_limit = 100  # live calls die at 300 s; the denoiser cleans up whatever is left
    else:
        sc.eevee.taa_render_samples = samples
        if hasattr(r, "hair_type"):
            r.hair_type = "STRIP"
        if hasattr(sc.eevee, "use_raytracing"):
            sc.eevee.use_raytracing = True
    bpy.ops.render.render(write_still=True)


def _best_az(names, pts, el, prefer):
    """Azimuth from which most of a part is visible (rays towards the camera that hit nothing else)."""
    sc, dg = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    size = max(bounds()["size"])
    P = pts[np.random.default_rng(0).permutation(len(pts))[:90]]
    best = (-1, prefer)
    for d in (0, -40, 40, -80, 80, -120, 120, 160, -160):
        a, e = math.radians(prefer + d), math.radians(el)
        v = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
        seen = 0
        for p in P:
            o = Vector(p) + v * (1e-4 * size)
            hit, _, _, _, ob, _ = sc.ray_cast(dg, o, v)
            seen += not hit or ob.get("mk_studio", 0)
        if d == 0 and seen >= 0.22 * len(P):
            return prefer  # well visible from the hero side, where the light is made for it
        if seen > best[0] * 1.15 + 1:
            best = (seen, prefer + d)
    return best[1]


# --------------------------------------------------------------------------
# reference photos: find them, measure them, compare against them
# --------------------------------------------------------------------------

# view -> (world axis across the picture, its sign, world axis up the picture, camera az, camera el)
_VIEWS = {"front": (0, 1, 2, 0, 0), "back": (0, -1, 2, 180, 0), "right": (1, 1, 2, 90, 0), "left": (1, -1, 2, -90, 0), "top": (0, 1, 1, 0, 89.9)}
def _polite():
    if os.name == "nt" and bpy.app.background:
        try:
            import ctypes
            k = ctypes.WinDLL("kernel32")
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
            k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)  # below normal; the render processes it starts take this over
        except Exception:
            pass


_polite()
_UA = {"User-Agent": "modelkit/2.0 (3D reference lookup)"}


def refs(queries, out, n=8):
    """Download reference photos from Wikimedia Commons and Openverse. queries = short search terms (2-3 words) and/or direct image URLs.
    Returns the saved files and a numbered contact sheet."""
    import urllib.error
    import urllib.parse
    import urllib.request

    t0_ = time.time()
    store = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "BlenderMcp", "refs_cache")
    os.makedirs(store, exist_ok=True)
    old = sorted((q for q in os.scandir(store) if q.is_file()), key=lambda q: q.stat().st_mtime)
    full = sum(q.stat().st_size for q in old)
    for q in old:  # at most 400 MB, two weeks
        if full > 4e8 or time.time() - q.stat().st_mtime > 14 * 86400:
            full -= q.stat().st_size
            try:
                os.remove(q.path)
            except OSError:
                pass

    def turn(url):
        """Several sessions search at the same time: Wikimedia blocks a PC after about ten questions a minute."""
        api = "/w/" in url
        gate = os.path.join(store, "gate_api" if api else "gate")
        for _ in range(400):
            try:
                os.close(os.open(gate, os.O_CREAT | os.O_EXCL))
                return
            except OSError:
                try:
                    if time.time() - os.path.getmtime(gate) > (6.0 if api else 1.0):
                        os.remove(gate)
                        continue
                except OSError:
                    pass
                time.sleep(0.12)

    def get(url):
        keep_ = os.path.join(store, _sha(url))
        if os.path.exists(keep_):
            with open(keep_, "rb") as fh:
                return fh.read()
        for wait in (3, 9, 0):  # "too many requests": wait as long as the server says and try again
            turn(url)
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=40) as r:
                    data = r.read()
                if data[:10] != b'{"error":{':
                    with open(keep_ + f".{os.getpid()}", "wb") as fh:
                        fh.write(data)
                    os.replace(keep_ + f".{os.getpid()}", keep_)
                return data
            except urllib.error.HTTPError as e:
                rest_ = str(e.headers.get("Retry-After") or "0")
                rest_ = int(rest_) if rest_.isdigit() else 0
                if e.code not in (429, 503) or not wait or rest_ > 65 or time.time() - t0_ + max(wait, rest_) > 130:
                    raise
                time.sleep(max(wait, rest_ + 1))

    os.makedirs(out, exist_ok=True)
    found, notes, lic = [], [], {}

    def openverse(q, m):
        j = json.loads(get("https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(dict(q=q, page_size=20))))
        L = [i for i in j.get("results", []) if i.get("url") and (i.get("width") or 0) >= 900]
        L.sort(key=lambda i: (i.get("width") or 0) < 1400)
        for i in L[:m]:
            lic[i["url"]] = f"{i.get('license', '')} {i.get('license_version') or ''}, {i.get('creator') or 'unknown'}".strip()
            found.append((i["url"], (i.get("title") or q)[:80]))
        return len(L[:m])

    def titled(q, m):
        """Files and categories of Commons whose title begins with these words. Works when the full search is overloaded."""
        api, w = "https://commons.wikimedia.org/w/api.php?", q.split()
        info = dict(action="query", format="json", prop="imageinfo", iiprop="url|size|extmetadata", iiextmetadatafilter="LicenseShortName|Artist", iiurlwidth=1920)
        T = []
        for n_ in range(len(w), max(0, len(w) - 2), -1):
            T = json.loads(get(api + urllib.parse.urlencode(dict(action="opensearch", format="json", namespace="6|14", limit=40, search=" ".join(w[:n_])))))[1]
            if T:
                break
        F_ = [t for t in T if re.search(r"^File:.*\.(jpe?g|png|webp)$", t, re.I)]
        K_ = [t for t in T if t.startswith("Category:")]
        L = []
        if F_:
            L += list(json.loads(get(api + urllib.parse.urlencode(dict(info, titles="|".join(F_[:40]))))).get("query", {}).get("pages", {}).values())
        if K_ and len(L) < 3 * m:
            L += list(json.loads(get(api + urllib.parse.urlencode(dict(info, generator="categorymembers", gcmtitle=min(K_, key=len), gcmtype="file", gcmlimit=50)))).get("query", {}).get("pages", {}).values())
        L = {x["title"]: x for x in L if x.get("imageinfo") and x["imageinfo"][0].get("width", 0) >= 900 and re.search(r"\.(jpe?g|png|webp)$", x["imageinfo"][0]["url"].split("?")[0].lower())}
        hits = lambda x: -sum(y.lower() in x["title"].lower() for y in w)
        return sorted(L.values(), key=lambda x: (hits(x), x["imageinfo"][0]["width"] < 1400))[:m]

    def listed(q, m):
        """Pictures of the Wikipedia article and the Commons category with the closest title. Works when the search service is overloaded."""
        words, pages = q.split(), []
        info = dict(prop="imageinfo", iiprop="url|size|extmetadata", iiextmetadatafilter="LicenseShortName|Artist", iiurlwidth=1920)
        title = None
        for n_ in range(len(words), 0, -1):
            j = json.loads(get("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(dict(action="opensearch", format="json", limit=1, search=" ".join(words[:n_])))))
            if j[1]:
                title = j[1][0]
                break
        asks = [("https://commons.wikimedia.org/w/api.php?", dict(generator="categorymembers", gcmtitle="Category:" + c, gcmtype="file", gcmlimit=50)) for c in dict.fromkeys((q[:1].upper() + q[1:], (title or q)))]
        if title:
            asks.append(("https://en.wikipedia.org/w/api.php?", dict(generator="images", titles=title, gimlimit=50)))
        for base_, a_ in asks:
            try:
                pages += list(json.loads(get(base_ + urllib.parse.urlencode(dict(action="query", format="json", **a_, **info)))).get("query", {}).get("pages", {}).values())
            except Exception:
                pass
        L = [p for p in pages if p.get("imageinfo") and p["imageinfo"][0].get("width", 0) >= 900 and re.search(r"\.(jpe?g|png|webp)$", p["imageinfo"][0]["url"].split("?")[0].lower())]
        hits = lambda p: -sum(w.lower() in p["title"].lower() for w in words)
        return sorted(L, key=lambda p: (hits(p), p["imageinfo"][0]["width"] < 1400))[:m]

    for q in [queries] if isinstance(queries, str) else queries:
        if q.startswith("http"):
            found.append((q, q.rsplit("/", 1)[-1]))
            continue
        u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(dict(
            action="query", format="json", generator="search", gsrnamespace=6, gsrlimit=max(24, 3 * n), gsrsearch=q + " filetype:bitmap",
            prop="imageinfo", iiprop="url|size|extmetadata", iiextmetadatafilter="LicenseShortName|Artist", iiurlwidth=1920))
        pages, err = [], None
        for _ in range(1):
            try:
                j = json.loads(get(u))
                err = j.get("error", {}).get("info")
                pages = list(j.get("query", {}).get("pages", {}).values())
            except Exception as e:
                err = str(e)
            if not err:
                break
        extra, oerr = 0, None
        for other in (titled, listed):
            if len(pages) < max(3, n // 2):
                try:
                    have = {x["title"] for x in pages}
                    pages += [x for x in other(q, n) if x["title"] not in have]
                except Exception as e:
                    oerr = str(e)
        if len(pages) < max(3, n // 2):
            try:
                extra = openverse(q, n - min(len(pages), n - 3))
            except Exception as e:
                oerr = str(e)
        if err and not extra and not pages:
            notes.append(f"{q}: search failed ({err}; {oerr or 'second source found nothing'}). Find photos with a web search and pass direct image URLs.")
        if not err and not pages and not extra:
            notes.append(f"{q}: nothing found, use fewer words")
        for p in sorted(pages, key=lambda p: (p["imageinfo"][0].get("width", 0) < 1400, p.get("index", 0)))[:n]:
            i = p["imageinfo"][0]
            u_ = (i.get("thumburl") or i["url"]).split("?")[0]
            x_ = i.get("extmetadata", {})
            lic[u_] = re.sub(r"<[^>]+>", "", ", ".join(x_[k_]["value"] for k_ in ("LicenseShortName", "Artist") if k_ in x_)).strip()[:90]
            found.append((u_, p["title"][5:]))
    files, tiles, seen = [], [], set()
    k = len([f for f in os.listdir(out) if re.match(r"ref_\d+\.", f)])
    for url, title in found:
        if url in seen:
            continue
        if time.time() - t0_ > 225:
            notes.append("Out of time. Call refs again with the rest: " + json.dumps([u_ for u_, _ in found if u_ not in seen][:12]))
            break
        seen.add(url)
        ext = os.path.splitext(url.split("?")[0])[1].lower()
        p = os.path.join(out, f"ref_{k + 1:02d}{ext if ext in ('.jpg', '.jpeg', '.png', '.webp') else '.jpg'}")
        try:
            if k:
                time.sleep(0.5)
            try:
                data = get(url)
            except urllib.error.HTTPError:
                w_ = re.match(r"(https://upload\.wikimedia\.org/wikipedia/\w+)/(\w/\w\w)/([^/?]+)$", url)
                if not w_:
                    raise
                data = get(f"{w_[1]}/thumb/{w_[2]}/{w_[3]}/1920px-{w_[3]}")
            with open(p, "wb") as fh:
                fh.write(data)
            a, am = _photo(p)
        except Exception as e:
            notes.append(f"{title}: {e}")
            if os.path.exists(p):
                os.remove(p)
            continue
        k += 1
        files.append(dict(file=p.replace("\\", "/"), title=title, size=[a.shape[1], a.shape[0]], plain_background=am is not None or _mask(a) is not None, **({"licence": lic[url]} if lic.get(url) else {})))
        t = _fit(a, 440, 330, 0.15)
        _label(t, f"{k:02d}", 6, 6, 3)
        tiles.append(t)
    if files and not any(f["size"][0] >= 1400 for f in files):
        notes.append("No photo over 1400 px wide yet. Search again with other words (museum, side view, left side, model number), or pass image URLs "
                     "from a web search. A small main reference gives bumpy shapes.")
    res = dict(files=files, notes=notes)
    if tiles:
        cols = min(4, len(tiles))
        rows = math.ceil(len(tiles) / cols)
        sh = np.full((rows * 330, cols * 440, 3), 0.15, dtype=np.float32)
        for i, t in enumerate(tiles):
            y, x = divmod(i, cols)
            sh[y * 330:(y + 1) * 330, x * 440:(x + 1) * 440] = t
        j = 1
        while os.path.exists(os.path.join(out, f"sheet_{j}.png")):
            j += 1
        p = os.path.join(out, f"sheet_{j}.png")
        _write_png(p, sh)
        res["sheet"] = p.replace("\\", "/")
    return res


def _shift_sum(m):
    p = np.pad(m.astype(np.int16), 1)
    return sum(p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1))


def _mask(a, th=0.12):
    """Object mask of a photo with a plain background, else None."""
    h, w = a.shape[:2]
    k = max(2, min(h, w) // 60)
    # the background may be uneven (vignette, soft gradient): fit a smooth surface to the picture border, ignoring what touches it
    s = max(1, max(h, w) // 500)
    yy, xx = np.mgrid[0:h:s, 0:w:s]
    rim = (yy < k) | (yy >= h - k) | (xx < k) | (xx >= w - k)
    y, x = yy[rim] / h * 2 - 1, xx[rim] / w * 2 - 1
    B, P = np.stack([np.ones(len(x)), x, y, x * y, x * x, y * y], 1), a[yy[rim], xx[rim]].astype(float)
    ok = np.abs(P - np.median(P, 0)).max(1) < 0.35
    for _ in range(8):
        if ok.sum() < 40:
            return None
        C = np.linalg.lstsq(B[ok], P[ok], rcond=None)[0]
        res = np.abs(P - B @ C).max(1)
        ok = res < max(0.035, 2.5 * float(np.median(res[ok])))
    if ok.mean() < 0.72 or float(np.percentile(res[ok], 90)) > 0.07:
        return None
    lo, hi = P[ok].min(0) - 0.03, P[ok].max(0) + 0.03
    Y, X = (np.arange(h, dtype=np.float32) / h * 2 - 1)[:, None], (np.arange(w, dtype=np.float32) / w * 2 - 1)[None]
    d = np.zeros((h, w), np.float32)
    for i in range(3):
        c = C[:, i].astype(np.float32)
        d = np.maximum(d, np.abs(a[..., i] - np.clip(c[0] + c[1] * X + c[2] * Y + c[3] * X * Y + c[4] * X * X + c[5] * Y * Y, lo[i], hi[i])))
    m = _shift_sum(d > th) >= 5
    if not 0.01 < m.mean() < 0.9:
        return None
    return _clean(m)


def _grow(m, k):
    """Widen (k > 0) or shrink (k < 0) a mask by about k pixels."""
    pos = k > 0
    q = m if pos else ~m
    k = abs(int(k))
    h, w = q.shape
    for ax in (0, 1):  # box, twice as cheap as a disc and good enough
        c = np.cumsum(np.pad(q.astype(np.int32), [(k + 1, k) if i == ax else (0, 0) for i in (0, 1)]), axis=ax)
        q = (c[2 * k + 1:] - c[:-2 * k - 1] if ax == 0 else c[:, 2 * k + 1:] - c[:, :-2 * k - 1]) > 0
    return q if pos else ~q


def _sample(a, xs, ys, fill=1.0):
    """Bilinear lookup of image a at pixel positions (outside = fill)."""
    h, w = a.shape[:2]
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = (xs - x0)[..., None], (ys - y0)[..., None]
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0, y0 = x0.clip(0, w - 2), y0.clip(0, h - 2)
    b = a if a.ndim == 3 else a[..., None].astype(np.float32)
    v = (b[y0, x0] * (1 - fx) + b[y0, x0 + 1] * fx) * (1 - fy) + (b[y0 + 1, x0] * (1 - fx) + b[y0 + 1, x0 + 1] * fx) * fy
    v = np.where(ok[..., None], v, fill)
    return v if a.ndim == 3 else v[..., 0]


def reference(image, view="front", size=1.0, left=None, bottom=0.0, box=None, tilt=0.0, down=0.0, without=(), height=None):
    """Tie a straight-on photo to model coordinates. Every build is then compared with it.
    view = side of the model the photo shows: front (picture axis x,z), back, left, right (y,z), top (x,y).
    size = real width in metres of the object as it appears in the photo. left/bottom = model coordinates of its left edge / lowest point
    (default: centred, standing on 0). The object is cut out of any background by itself. box = (x0,y0,x1,y1) rough pixel rectangle, only if the photo shows several objects.
    height = real height (up the picture) of the same object from the maker's data, not measured off this photo: the kit then tells you if the photo is slanted and useless as a main photo.
    tilt = degrees to level the photo, at most 3. down = (degrees, y): the camera looked down on the subject by that angle; y = model position of what stands lowest in the picture
    (front paws). You see it when hind feet or tail lie higher in the picture than the front feet: down = asin(height difference / distance between them). Animals: usually 5-15.
    without = [(x0, y0, x1, y1), ...] pixel rectangles of the photo to leave out: a leash, a hand, a stand. mk.grid returns `pixels`, which converts grid readings to pixels."""
    if view not in _VIEWS:
        raise ValueError(f"view must be one of {list(_VIEWS)}")
    if not os.path.isabs(image):
        image = os.path.join(_S["project"] or os.getcwd(), image)
    if not os.path.exists(image):
        raise FileNotFoundError(f"reference image not found: {image}")
    a, m = _photo(image)
    plain = m if m is not None or box is not None else _mask(a)
    if m is None:
        m, why = _auto_cut(image, box)
        if m is None:
            m = plain if plain is not None else _mask(a)
            if m is None:
                _S["notes"].append(f"reference: the object could not be cut out of the photo ({why}). There is no outline to measure.")
        elif plain is not None:  # plain background: the simple test is sharper, the cut-out knows pale parts and shadows
            k = max(3, int(0.004 * max(a.shape[:2])))
            thick = lambda q: _grow(_grow(q, -k), k + 1) & q
            fine = _mask(a, 0.035)
            m = _clean((plain & ~thick(plain & ~m)) | thick(m & ~plain) | (m & fine if fine is not None else plain) | _grow(m, -max(2, int(0.002 * max(a.shape[:2])))))
    if tilt:
        h, w = a.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
        dx, dy = xx - w / 2, yy - h / 2
        a = _sample(a, dx * c - dy * s + w / 2, dx * s + dy * c + h / 2, fill=np.median(a[:4].reshape(-1, 3), 0)).astype(np.float32)
        if m is not None:
            m = _sample(m.astype(np.float32), dx * c - dy * s + w / 2, dx * s + dy * c + h / 2, fill=0.0) > 0.5
    if m is not None:
        for b_ in without:
            m = m.copy()
            m[max(0, int(min(b_[1], b_[3]))):int(max(b_[1], b_[3])), max(0, int(min(b_[0], b_[2]))):int(max(b_[0], b_[2]))] = False
        if len(without):
            m = _clean(m)
        if box is not None:
            q = np.zeros_like(m)
            q[max(0, int(box[1])):int(box[3]), max(0, int(box[0])):int(box[2])] = True
            m = m & q
        # whiskers and stray hairs do not count for the size
        xs, ys = np.where(m.sum(0) >= max(3, 0.008 * m.shape[0]))[0], np.where(m.sum(1) >= max(3, 0.008 * m.shape[1]))[0]
        if len(xs) and len(ys):
            box = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
        else:
            m = None
    if box is None:
        raise ValueError("the object could not be cut out of this photo. Take another photo, or give box=(x0, y0, x1, y1): the pixel rectangle that tightly encloses the object")
    ax, sg, up, az, el = _VIEWS[view]
    ppm = (box[2] - box[0]) / size
    hgt = (box[3] - box[1]) / ppm
    r = dict(image=image, a=a, mask=m, box=box, ppm=ppm, ax=ax, sg=sg, up=up, az=az, el=el, view=view,
             M=_tilted(ax, up, view, down), down=float(down[0] if hasattr(down, "__len__") else down), left=-sg * size / 2 if left is None else left, bottom=-hgt / 2 if view == "top" and bottom == 0 else bottom, size=(size, hgt))
    _S["ref"] = r
    r["bad"] = None
    if height:
        off = hgt / float(height) - 1
        if abs(off) > 0.06:
            r["bad"] = (f"WRONG MAIN PHOTO: scaled to {size:.3g} m width the object is {hgt:.3g} m high in this photo, but really {float(height):.3g} m ({100 * off:+.0f} %). "
                        "The camera looked from above or from a corner (or size/height are wrong). Everything measured from it will be wrong. Take another photo: camera level with the object, "
                        "you see neither its top nor its side, upright edges are upright.")
    elif abs(tilt) > 3 and not down:
        r["bad"] = f"DOUBTFUL MAIN PHOTO: it needs {tilt:g} degrees of levelling. Such photos are nearly always taken from a corner or from above. Take another one, or prove it with height= (real height)."
    if m is not None and not r["bad"]:
        H_, W_ = m.shape
        n_ = max(box[2] - box[0], box[3] - box[1])
        off_ = [k_ for k_, e_ in (("top", m[:2]), ("bottom", m[-2:]), ("left", m[:, :2].T), ("right", m[:, -2:].T)) if int(e_.any(0).sum()) > 0.05 * n_]
        if off_ and not without:
            r["warn"] = f"CUT OFF: the object runs out of the photo at the {' and '.join(off_)}. What is missing there cannot be measured. Take a photo that shows all of it."
        elif plain is None and view != "top":
            b_ = _blocked(r)
            if b_ and b_[0] > 0.06:
                u_ = sorted(r["left"] + (c_ * W_ - box[0]) / ppm * sg for c_ in b_[1:])
                r["warn"] = (f"SOMETHING STANDS IN FRONT: plants, a ridge or an edge seem to hide the lower part of the object between {'xyz'[ax]}={u_[0]:.3f} and {u_[1]:.3f}. "
                             "Open the photo. Are paws, wheels or feet hidden? Then take another photo: hidden parts come out as ugly stumps, and the plants get printed on the model.")
    if r.get("warn"):
        _S["notes"].append(r["warn"])
    if r["bad"]:
        _S["notes"].append(r["bad"])
    return dict(**({"problem": r["bad"] or r["warn"]} if r["bad"] or r.get("warn") else {}), width=round(size, 4), height=round(hgt, 4), box=list(box), outline_found=m is not None)


def _blocked(r):
    """[share of the lower outline with something nearer beside it, from, to] or None. Remembered next to the photo."""
    try:
        p = _beside(r["image"], "front") + ".npy"
        if not os.path.exists(p):
            d, q = _beside(r["image"], "depth") + ".npy", p + ".mask.npy"
            if not os.path.exists(d):
                _vision("depth", r["image"], d)
            np.save(q, r["mask"])
            _vision("block", d, q, p)
            os.remove(q)
        return [float(c) for c in np.load(p)]
    except Exception:  # advice only
        return None


def _tilted(ax, up, view, down):
    """World -> photo space (same axis names; a turn about the across axis when the camera looked down)."""
    deg, d0 = (float(down[0]), float(down[1])) if hasattr(down, "__len__") else (float(down), 0.0)
    M = np.eye(4)
    if deg and view != "top":
        dep = 3 - ax - up
        far = {"front": 1.0, "back": -1.0, "right": -1.0, "left": 1.0}[view]
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)) * far
        M[up, up], M[up, dep], M[dep, dep], M[dep, up] = c, s, c, -s
        M[up, 3], M[dep, 3] = -s * d0, d0 - c * d0
    return M


def _region_px(r, reg, W, H):
    """Pixel positions in the photo for a W x H picture of the model region (u0, v0, u1, v1); u0 is the left edge of the picture."""
    u = np.linspace(reg[0], reg[2], W)
    v = np.linspace(reg[3], reg[1], H)
    xs = r["box"][0] + (u - r["left"]) * r["sg"] * r["ppm"]
    ys = r["box"][3] - (v - r["bottom"]) * r["ppm"]
    return np.meshgrid(xs, ys)


def _use_ref(src, **kw):
    _S["project"] = _S["project"] or os.getcwd()
    if os.path.isdir(src):
        c = os.path.join(src, "common.py")
        if not os.path.exists(c):
            raise FileNotFoundError(f"no common.py in {src}")
        bpy.ops.wm.read_homefile(use_empty=True)
        _reset_state()
        _S["project"] = src
        _S["ns"] = _namespace(c)
        _run(c)
        if not _S["ref"]:
            raise ValueError("common.py does not call reference(...)")
    else:
        reference(os.path.abspath(src), **kw)
    return _S["ref"]


def grid(src, crop=None, step=None, out=None, **kw):
    """Draw a metric grid over a reference photo so you can read model coordinates off it.
    src = project folder (uses reference() from its common.py) or an image path plus reference() arguments (view, size, ...).
    crop = (left, bottom, right, top) in model metres to zoom into one part. Returns the image and a measured outline."""
    r = _use_ref(src, **kw)
    sg = r["sg"]
    full = (r["left"], r["bottom"], r["left"] + sg * r["size"][0], r["bottom"] + r["size"][1])
    reg = list(full if crop is None else crop)
    if (reg[2] - reg[0]) * sg < 0:
        reg[0], reg[2] = reg[2], reg[0]
    if reg[3] < reg[1]:
        reg[1], reg[3] = reg[3], reg[1]
    pad = 0.04 * max(abs(reg[2] - reg[0]), reg[3] - reg[1])
    reg = [reg[0] - sg * pad, reg[1] - pad, reg[2] + sg * pad, reg[3] + pad]
    w, h = abs(reg[2] - reg[0]), reg[3] - reg[1]
    W = int(min(1800, 1500 * w / h)) if w > h * 0.5 else int(1500 * w / h)
    H = max(2, int(W * h / w))
    xs, ys = _region_px(r, reg, W, H)
    img = _sample(r["a"], xs, ys).astype(np.float32)
    if step is None:
        raw = max(w, h) / 14
        e = 10 ** math.floor(math.log10(raw))
        step = next(m * e for m in (1, 2, 5, 10) if m * e >= raw * 0.99)
    dec = max(0, -math.floor(math.log10(step) + 1e-9))
    names = "xyz"
    for sub, alpha in ((step / 5, 0.16), (step, 0.6)):
        for i in range(math.ceil(min(reg[0], reg[2]) / sub), math.floor(max(reg[0], reg[2]) / sub) + 1):
            x = int(round((i * sub - reg[0]) / (reg[2] - reg[0]) * (W - 1)))
            img[:, x] = img[:, x] * (1 - alpha) + np.array([0, 0.45, 0.9]) * alpha
        for i in range(math.ceil(reg[1] / sub), math.floor(reg[3] / sub) + 1):
            y = int(round((reg[3] - i * sub) / h * (H - 1)))
            img[y] = img[y] * (1 - alpha) + np.array([0, 0.45, 0.9]) * alpha
    for i in range(math.ceil(min(reg[0], reg[2]) / step), math.floor(max(reg[0], reg[2]) / step) + 1):
        x = int(round((i * step - reg[0]) / (reg[2] - reg[0]) * (W - 1)))
        _label(img, f"{i * step:.{dec}f}", min(max(0, x - 26), W - 80), 0)
    for i in range(math.ceil(reg[1] / step), math.floor(reg[3] / step) + 1):
        y = int(round((reg[3] - i * step) / h * (H - 1)))
        if 24 < y < H - 24:
            _label(img, f"{i * step:.{dec}f}", 0, y - 11)
    if r["mask"] is not None:  # the outline that follow() and cutout() use
        q = _sample(r["mask"].astype(np.float32), xs, ys, 0.0) > 0.5
        img[_edges(q) & q] = (0.05, 0.85, 0.2)
    base = out or os.path.join(src if os.path.isdir(src) else os.path.dirname(os.path.abspath(src)), "grids")
    os.makedirs(base, exist_ok=True)
    k = 1
    while os.path.exists(os.path.join(base, f"grid_{k:02d}.png")):
        k += 1
    p = os.path.join(base, f"grid_{k:02d}.png")
    _write_png(p, img)
    res = dict(**({"problem": r.get("bad") or r["warn"]} if r.get("bad") or r.get("warn") else {}), image=p.replace("\\", "/"), across=names[r["ax"]], up=names[r["up"]], lines_every_m=step, region=[round(q, 4) for q in reg],
               pixels=f"photo x = {r['box'][0] - r['left'] * r['sg'] * r['ppm']:.0f} {'+' if r['sg'] > 0 else '-'} {r['ppm']:.0f} * across, photo y = {r['box'][3] + r['bottom'] * r['ppm']:.0f} - {r['ppm']:.0f} * up")
    if r["ppm"] * max(r["size"]) < 1300:
        res["warning"] = (f"LOW RESOLUTION: one pixel is {1000 / r['ppm']:.2g} mm. Use this photo for the outline only, with few points, "
                          "and read small details off other, larger photos.")
    if r["mask"] is not None:
        m = _sample(r["mask"].astype(np.float32), xs, ys, 0.0) > 0.5
        prof = []
        for c in np.linspace(int(W * 0.04), int(W * 0.96) - 1, 33).astype(int):
            q = np.where(m[:, c])[0]
            if len(q) > 1:
                vv = lambda y: round(reg[3] - y / (H - 1) * h, 4)
                prof.append([round(reg[0] + c / (W - 1) * (reg[2] - reg[0]), 4), vv(q[0]), vv(q[-1])])
        res[f"outline_{names[r['ax']]}_top_bottom"] = prof
    return res


def _edges(m):
    return (_shift_sum(m) < 9) & (_shift_sum(m) > 0)


def _hexof(c):
    return "#" + "".join(f"{int(round(float(np.clip(x, 0, 1)) * 255)):02X}" for x in c)


def _to_lin(c):
    c = np.clip(np.asarray(c, dtype=float), 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_srgb(c):
    c = np.clip(np.asarray(c, dtype=float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _colour_advice(dg, cam, w, h, model, photo, ok):
    """Per object and material: median colour in the photo and in the render, and the base colour that would close the gap.
    Metal is only ever made darker: in a studio photo it mirrors the lamps, so its brightness is not its colour."""
    H, W = ok.shape
    m = cam.matrix_world
    right, up, fwd, org = m.col[0].to_3d().normalized(), m.col[1].to_3d().normalized(), -m.col[2].to_3d().normalized(), m.translation
    got = {}
    n = 160
    for px in np.linspace(2, W - 3, n if W >= H else max(12, int(n * W / H))).astype(int):
        for py in np.linspace(2, H - 3, n if H > W else max(12, int(n * H / W))).astype(int):
            if not ok[py, px]:
                continue
            o = org + right * (((px + 0.5) / W - 0.5) * w) + up * ((0.5 - (py + 0.5) / H) * h)
            for _ in range(6):
                hit, loc, nor, idx, ob, _mw = bpy.context.scene.ray_cast(dg, o, fwd)
                if not hit or not (ob.get("mk_ctx") or ob.get("mk_studio")):
                    break
                o = loc + fwd * 1e-5
            if not hit or ob.get("mk_ctx") or ob.get("mk_studio") or abs(nor.normalized().dot(fwd)) < 0.35:
                continue
            slots = ob.material_slots
            k = ob.data.polygons[idx].material_index if ob.type == "MESH" and idx < len(ob.data.polygons) else 0
            mt = slots[k].material if k < len(slots) else None
            if mt is None or mt.name.endswith("_edge"):
                continue
            nm = mt.name[:-2] if mt.name[-2:] in ("_Y", "_Z") else mt.name
            key = (re.sub(r"[_.]?\d+$", "", ob.name), nm)
            got.setdefault(key, (mt, [], []))
            got[key][1].append(photo[py, px])
            got[key][2].append(model[py, px])
    res = []
    users = {}
    for part_, nm in got:
        users.setdefault(nm, set()).add(part_)
    for (part_, nm), (mt, P, M) in sorted(got.items(), key=lambda t: -len(t[1][1])):
        if len(P) < 25:
            continue
        a = json.loads(mt.get("mk_args", "{}"))
        if a.get("kind") in ("glass", "glow", "water", "chrome", "eye", "ink") or a.get("fade") or a.get("photo") or (a.get("kind") == "rubber" and re.search("nose|pad", part_, re.I)):
            continue
        p, q = np.median(P, 0), np.median(M, 0)
        if float(np.abs(p - q).max()) < 0.09:
            continue
        if a.get("color") and np.mean(_rgb(a["color"])) < 0.025 and p.mean() < q.mean() and p.mean() < 0.3:  # nearly black already: what is lighter is a reflection
            continue
        if a.get("kind") in ("steel", "blued", "iron", "aluminum", "brass", "copper", "gold"):
            # bright metal shows the room, not its colour; dark metal may be made darker, never lighter
            if p.mean() > q.mean() or not a.get("color") or np.mean(_rgb(a["color"])) > 0.16:
                continue
        t = f"{part_} ({nm}): photo {_hexof(p)}, render {_hexof(q)}"
        if a.get("color"):
            base = np.array([int(a["color"].lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])
            ratio = np.clip((_to_lin(p) + 0.004) / (_to_lin(q) + 0.004), 0.2, 6.0) ** 0.9
            new = np.clip(_to_lin(base) * ratio, 0.002, 0.8)
            t += f". Change its colour from {a['color']} to {_hexof(_to_srgb(new))}"
            if a.get("color2"):
                b2 = np.array([int(a["color2"].lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])
                t += f" and color2 to {_hexof(_to_srgb(np.clip(_to_lin(b2) * ratio, 0.002, 0.8)))}"
            if len(users[nm]) > 1:
                t += f" (in a material of its own: {nm} is also on {', '.join(sorted(users[nm] - {part_})[:3])})"
        res.append(t)
    return res[:5]


def _patches(m):
    """Connected pieces of a mask: (pixels, centre x, centre y, width, height)."""
    k = max(1, max(m.shape) // 400)
    h, w = m.shape[0] // k, m.shape[1] // k
    q = m[:h * k, :w * k].reshape(h, k, w, k).mean((1, 3)) > 0.5
    todo, out = set(zip(*np.where(q))), []
    while todo:
        st = [todo.pop()]
        P = []
        while st:
            y, x = st.pop()
            P.append((y, x))
            for n in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if n in todo:
                    todo.remove(n)
                    st.append(n)
        A = np.array(P)
        out.append((len(P) * k * k, float(np.median(A[:, 1])) * k, float(np.median(A[:, 0])) * k, float(np.ptp(A[:, 1]) + 1) * k, float(np.ptp(A[:, 0]) + 1) * k))
    return out


def _inside(m, x, y):
    """Is this open spot surrounded by the object?"""
    x, y = int(x), int(y)
    return bool(m[y, :x].any() and m[y, x:].any() and m[:y, x].any() and m[y:, x].any())


def _compare(path, r, solo):
    """Photo, model and overlay at identical scale -> (score dict)."""
    keep_studio, _S["studio"] = _S["studio"], dict(style="light")
    cyc, rig, cam, _ = _setup_studio()
    _S["studio"] = keep_studio
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    mine = [o for o in _model_objects() if not o.get("mk_ctx")]
    pts = np.concatenate([p for p in (_world_pts(o, dg) for o in mine) if len(p)])
    real, Mi = pts, np.linalg.inv(r["M"])
    pts = pts @ r["M"][:3, :3].T + r["M"][:3, 3]
    sg, ax, up = r["sg"], r["ax"], r["up"]
    lo = [pts[:, ax].min(), pts[:, up].min()]
    hi = [pts[:, ax].max(), pts[:, up].max()]
    if not solo:
        e = sorted((r["left"], r["left"] + sg * r["size"][0]))
        lo, hi = [min(lo[0], e[0]), min(lo[1], r["bottom"])], [max(hi[0], e[1]), max(hi[1], r["bottom"] + r["size"][1])]
    pad = (0.10 if solo else 0.02) * max(hi[0] - lo[0], hi[1] - lo[1])
    reg = [lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad]
    if sg < 0:
        reg[0], reg[2] = reg[2], reg[0]
    w, h = abs(reg[2] - reg[0]), reg[3] - reg[1]
    wide = w > h * 1.25
    W = 1600 if wide else int(min(900, 1300 * w / h))
    H = max(16, int(W * h / w))
    _aim(cam, real, r["az"], r["el"] + r["down"], ortho=True)
    d = cam.data
    d.ortho_scale = max(w, h)
    c = np.array(cam.location) @ r["M"][:3, :3].T + r["M"][:3, 3]
    c[ax], c[up] = (reg[0] + reg[2]) / 2, (reg[1] + reg[3]) / 2
    cam.location = tuple(c @ Mi[:3, :3].T + Mi[:3, 3])
    rig.rotation_euler = (0, 0, math.radians(r["az"]))
    cyc.hide_render = True
    hidden = [o for o in bpy.context.scene.objects if o.get("mk_ctx")]
    for o in hidden:
        o.hide_render = True
    tmp = path + ".tile.png"
    _render(tmp, W, H, "BLENDER_EEVEE", 24, transparent=True)
    for o in hidden:
        o.hide_render = False
    cyc.hide_render = False
    a = _read_png(tmp)
    os.remove(tmp)
    mm = a[..., 3] > 0.5
    model = a[..., :3] * a[..., 3:] + 0.93 * (1 - a[..., 3:])
    xs, ys = _region_px(r, reg, W, H)
    photo = _sample(r["a"], xs, ys).astype(np.float32)
    over = photo.mean(2, keepdims=True) * 0.55 + 0.42
    over = np.repeat(over, 3, axis=2)
    ed = _edges(mm)
    ed = _shift_sum(ed) > 0
    over[ed] = (0.95, 0.05, 0.05)
    res = {}
    if any(o.get("mk_headof") or o.get("mk_fur") for o in bpy.context.scene.objects):
        mm = _grow(_grow(mm, -2), 2) & mm
    if r["mask"] is not None:
        rm = _sample(r["mask"].astype(np.float32), xs, ys, 0.0) > 0.5
        if solo:
            res["outside_photo_percent"] = round(100 * float((mm & ~rm).sum()) / max(1, int(mm.sum())), 1)
        else:
            res["outline_match_percent"] = round(100 * float((mm & rm).sum()) / max(1, int((mm | rm).sum())), 1)
            errs = []
            nm = "xyz"[ax]
            for c0 in np.linspace(4, W - 5, 60).astype(int):
                a1, b1 = np.where(mm[:, c0])[0], np.where(rm[:, c0])[0]
                u = reg[0] + c0 / (W - 1) * (reg[2] - reg[0])
                if len(a1) > 1 and len(b1) > 1:
                    for i_ in (0, -1):  # beside a steep edge any height between the neighbours is right
                        q = [np.where(rm[:, c_])[0] for c_ in range(max(0, c0 - 4), min(W, c0 + 5))]
                        q = [x_[i_] for x_ in q if len(x_)]
                        b1[i_] = min(max(int(a1[i_]), min(q)), max(q)) if max(q) - min(q) > 0.02 * H else b1[i_]
                    for side, da, wa, wb in (("top", (b1[0] - a1[0]) / (H - 1) * h, "high", "low"), ("bottom", (a1[-1] - b1[-1]) / (H - 1) * h, "low", "high")):
                        errs.append((abs(da), f"at {nm}={u:.3f} the {side} edge is {abs(da) * 1000:.0f} mm too {wa if da > 0 else wb}"))
                elif len(b1) > 1:
                    errs.append(((b1[-1] - b1[0]) / (H - 1) * h, f"at {nm}={u:.3f} the photo has material but the model has none"))
                elif len(a1) > 1:
                    errs.append(((a1[-1] - a1[0]) / (H - 1) * h, f"at {nm}={u:.3f} the model has material but the photo has none"))
            errs.sort(key=lambda t: -t[0])
            res["outline_errors"] = [t for q, t in errs[:10] if q > 0.004 * max(w, h)]
    if r["mask"] is not None and not solo:
        k = max(2, int(0.006 * max(W, H)))
        gaps = []
        for hole, what in ((_grow(rm, -k) & ~mm, "the photo is solid here but you can look THROUGH the model: parts do not meet, extend one under the other"),
                           (_grow(mm, -k) & ~rm, "the photo has an opening or nothing here, the model is solid")):
            for n_, x_, y_, w_, h_ in _patches(hole):
                if n_ > (0.0011 * W * H if what[4] == "p" else 0.004 * W * H) and (what[10] != "h" or _inside(rm, x_, y_)):
                    if what[10] == "i" and not _inside(mm, x_, y_):
                        what = "the photo shows the object here but the model ends before it: make the nearest part wider or longer"
                    gaps.append((n_, f"at {'xyz'[ax]}={reg[0] + x_ / (W - 1) * (reg[2] - reg[0]):.3f}, {'xyz'[up]}={reg[3] - y_ / (H - 1) * h:.3f} ({1000 * w_ / W * w:.0f} x {1000 * h_ / H * h:.0f} mm): {what}"))
        if gaps:
            res["gaps"] = [t for _, t in sorted(gaps, reverse=True)[:6]]
    try:
        tips = _colour_advice(dg, cam, w, h, model, photo, mm if r["mask"] is None else mm & rm)
        if tips:
            res["colour_fixes"] = tips
    except Exception as e:  # advice only: never lose a build over it
        res["colour_fixes_error"] = f"{type(e).__name__}: {e}"
    for t, l in ((photo, "photo"), (model, "model"), (over, "overlay  red - model outline")):
        _label(t, l, 6, 6)
    gap = np.full((8, W, 3) if wide else (H, 8, 3), 0.1, dtype=np.float32)
    _write_png(path, np.concatenate([photo, gap, model, gap, over], axis=0 if wide else 1).astype(np.float32))
    return res


def sheet(path, close=None, ref=None, tile=600):
    """Render a labelled contact sheet. close = list of part names -> close-ups instead of overall views."""
    cyc, rig, cam, R = _setup_studio()
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    cloud = lambda objs: np.concatenate([p for p in (_world_pts(o, dg) for o in objs) if len(p)])
    mine = [o for o in _model_objects() if not o.get("mk_ctx")]
    allp = cloud(mine)
    v = _S["view"]
    sz = allp.max(0) - allp.min(0)

    def shape(az, el):
        a, e = math.radians(az), math.radians(el)
        q = np.array((-Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))).to_track_quat("-Z", "Y").to_matrix())
        L = allp @ q
        d = L.max(0) - L.min(0)
        return float(np.clip((d[0] + 0.05 * d[1]) / max(d[1] + 0.05 * d[0], 1e-9), 0.6, 3.6))

    if close:
        shots = []
        for nm in ([close] if isinstance(close, str) else list(close))[:6]:
            nm, _, fixed = nm.partition("@")
            if nm in ("WHOLE", "FAR SIDE"):
                shots.append((nm, allp, v["az"] + (180 if nm == "FAR SIDE" else 0), v["el"] + 6, False, False, tile, tile))
                continue
            objs = _objs(nm) if nm in bpy.data.objects else _objs(nm.rstrip("*") + "*")
            pts, el = cloud(objs), max(v["el"], 25)
            az = float(fixed) if fixed else _best_az(objs, pts, el, v["az"])
            shots.append((f"{nm} az{az:.0f}", pts, az, el, False, False, tile, tile))
        cols = min(3, len(shots))
        slots = [(c * tile, r * tile) for r, c in (divmod(i, cols) for i in range(len(shots)))]
    else:
        H0 = ("hero", v["az"], v["el"], False, False)
        BK = ("back 3/4", v["az"] + 180, v["el"] + 6, False, False)
        CL = ("clay", v["az"], v["el"], False, True)
        FR = (f"front  w{sz[0]:.3g} h{sz[2]:.3g}", 0, 0, True, False)
        RT = (f"right  d{sz[1]:.3g} h{sz[2]:.3g}", 90, 0, True, False)
        TP = ("top", 0, 89.9, True, False)
        if shape(v["az"], v["el"]) > 1.5 or shape(0, 0) > 1.7 or shape(90, 0) > 1.7:
            rows = [[(H0, 1800)], [(FR if shape(0, 0) >= shape(90, 0) else RT, 1800)], [(BK, 900), (CL, 900)],
                    [(TP, 1200), (RT if shape(0, 0) >= shape(90, 0) else FR, 600)]]
        else:
            rows = None
        shots, slots = [], []
        if rows:
            y = 0
            for row in rows:
                hh = max(int(w / shape(s[1], s[2])) for s, w in row if w > 600) if len(row) > 1 else int(row[0][1] / shape(row[0][0][1], row[0][0][2]))
                hh, x = int(np.clip(hh, 420, 1100)), 0
                for s, w in row:
                    shots.append((s[0], allp, s[1], s[2], s[3], s[4], w, hh))
                    slots.append((x, y))
                    x += w
                y += hh
        else:
            for s, (x, y, w) in zip((H0, BK, CL, FR, RT, TP), ((0, 0, 1200), (1200, 0, 600), (1200, 600, 600), (0, 1200, 600), (600, 1200, 600), (1200, 1200, 600))):
                shots.append((s[0], allp, s[1], s[2], s[3], s[4], w, w))
                slots.append((x, y))
    out = np.full((max(y + s[7] for (x, y), s in zip(slots, shots)), max(x + s[6] for (x, y), s in zip(slots, shots)), 3), 0.2, dtype=np.float32)
    tmp = path + ".tile.png"
    vl = bpy.context.view_layer
    for (x, y), (nm, pts, az, el, ortho, clay, w, h) in zip(slots, shots):
        _aim(cam, pts, az, el, v["lens"], ortho, w / h, 1.10 if not close else 1.35)
        _turn(rig, cyc, az, el, ortho)
        vl.material_override = _clay() if clay else None
        _render(tmp, w, h, "BLENDER_EEVEE", 24)
        t = _read_png(tmp)[..., :3].copy()
        _label(t, nm, 8, 8)
        out[y:y + h, x:x + w] = t
    vl.material_override = None
    if ref:
        t = _fit(_read_png(ref), out.shape[1], int(out.shape[1] * 0.45))
        _label(t, "reference", 8, 8)
        out = np.concatenate([t, out], 0)
    _write_png(path, out)
    if os.path.exists(tmp):
        os.remove(tmp)
    _hero_cam(cam, rig, cyc, allp, v["aspect"])
    return path


def _hero_cam(cam, rig, cyc, pts, aspect):
    v = _S["view"]
    _aim(cam, pts, v["az"], v["el"], v["lens"], False, aspect, 1.18)
    _turn(rig, cyc, v["az"], v["el"])


def hero(path, samples=160):
    """Final-quality Cycles render from the hero camera."""
    a = _S["view"]["aspect"]
    w, h = (int(1386 * a ** 0.5), int(1386 / a ** 0.5))
    sz = bounds()["size"]
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    hang = bool(_S["spec"]) and not _S["spec"]["ground"]
    if not hang and sz[0] > 2.2 * sz[2] and sz[1] < 0.2 * sz[0]:  # rifle, guitar, sword: touches the floor only in a few spots
        q = np.concatenate([p for p in (_world_pts(o, dg) for o in _model_objects()) if len(p)])
        q = q[q[:, 2] < q[:, 2].min() + 0.03 * sz[2], 0]
        hang = len(np.unique((q / (0.02 * sz[0])).astype(int))) < 14
    if hang and _S["studio"].get("style", "light") in ("photo", "light", "warm", "dark") and sz[1] < 0.35 * max(sz) and abs(_S["view"]["az"]) <= 40:
        _S["studio"] = dict(style="flatlay", backdrop=None, strength=1.0)
        _S["notes"].append('final picture: the object would hang in the air, so it was laid on a table: studio("flatlay"). That is right for it: do not build a stand and do not turn it. Choose the surface with backdrop=.')
    cyc, rig, cam, R = _setup_studio()
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    pts = np.concatenate([p for p in (_world_pts(o, dg) for o in _model_objects()) if len(p)])
    _hero_cam(cam, rig, cyc, pts, w / h)
    _final_render(path, w, h, samples)
    return path


_GPU = """
import bpy
s = bpy.context.scene
ok = False
try:
    pr = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            pr.compute_device_type = t
            pr.refresh_devices()
        except Exception:
            continue
        d = [x for x in pr.devices if x.type == t]
        if d:
            for x in pr.devices:
                x.use = x.type == t
            ok = True
            break
except Exception:
    pass
if ok:
    s.cycles.device = "GPU"
    bpy.ops.render.render(write_still=True)
"""


def _final_render(path, w, h, samples):
    """Cycles. First on the graphics card in a Blender of its own, so that a driver crash cannot take the model with it; else on the processor."""
    import subprocess
    sc = bpy.context.scene
    r = sc.render
    r.engine, r.filepath, r.film_transparent = "CYCLES", path, False
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGB"
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces, sc.cycles.time_limit = max(samples, 320), True, 12, 90
    if os.path.exists(path):
        os.remove(path)
    tmp = path + ".render.blend"
    try:
        bpy.ops.wm.save_as_mainfile(filepath=tmp, copy=True)
        subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", tmp, "--python-expr", _GPU], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=170,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        pass
    if os.path.exists(tmp):
        os.remove(tmp)
    if not os.path.exists(path):
        _render(path, w, h, "CYCLES", samples)


# --------------------------------------------------------------------------
# QA
# --------------------------------------------------------------------------

_DEFAULT_NAME = re.compile(r"^(Cube|Sphere|Cylinder|Cone|Torus|Plane|Circle|Icosphere|Object|Mesh|Part|BezierCurve|Text)(\.\d+|_?\d+)?$")


def check():
    """Measure the model and list problems with the fix for each one."""
    objs = _model_objects()
    if not objs:
        return dict(verdict="FAIL", problems=["the scene has no visible objects"])
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    P, tree, tris = {}, {}, 0
    for o in objs:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        n = len(me.vertices)
        co = np.empty(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        mw = np.array(o.matrix_world)
        w = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        tris += sum(len(p.vertices) - 2 for p in me.polygons)
        if n and len(me.polygons):
            P[o.name] = w
            if not o.get("mk_scatter"):
                tree[o.name] = BVHTree.FromPolygons([Vector(x) for x in w.tolist()], [tuple(p.vertices) for p in me.polygons])
        ev.to_mesh_clear()
    problems, warnings = [], []
    empty = [o.name for o in objs if o.name not in P]
    if empty:
        problems.append(f"objects with no faces: {empty[:6]}. Delete or rebuild them.")
    lo = {k: p.min(0) for k, p in P.items()}
    hi = {k: p.max(0) for k, p in P.items()}
    LO, HI = np.min(list(lo.values()), 0), np.max(list(hi.values()), 0)
    size = HI - LO
    diag = float(np.linalg.norm(size))
    tol = 0.002 * diag
    f3 = lambda a: "(" + ", ".join(f"{float(x):.3g}" for x in a) + ")"

    sp = _S["spec"]
    solo = _S["solo"]
    ground = (sp["ground"] if sp else True) and not solo
    if solo:
        sp = dict(size=None, ground=False, parts={k: v for k, v in (sp["parts"] if sp else {}).items() if any(n.startswith(k) for n in P)})
    if not sp:
        problems.append("no spec(). Call spec(size=(x,y,z), parts={...}) at the top of the script with real-world dimensions.")
    else:
        if sp["size"]:
            q_ = []
            for x in bpy.context.scene.objects:
                if x.get("mk_fur") and not x.hide_render:
                    a_ = np.empty(len(x.data.points) * 3, np.float32)
                    x.data.points.foreach_get("position", a_)
                    q_.append(a_.reshape(-1, 3)[::7])
            q_ = np.concatenate(q_) if q_ else None
            coat = np.maximum(np.percentile(q_, 99.7, 0), HI) - np.minimum(np.percentile(q_, 0.3, 0), LO) if q_ is not None and len(q_) else size
            for i, ax in enumerate("xyz"):
                want = sp["size"][i]
                if want and abs(size[i] - want) > 0.08 * want and abs(coat[i] - want) > 0.08 * want and not size[i] < want < coat[i]:
                    problems.append(f"overall {ax} size is {size[i]:.3g} m" + (f" ({coat[i]:.3g} m with fur)" if q_ is not None else "") + f" but the spec says {want:.3g} m.")
        for key, want in sp["parts"].items():
            ks = [k for k in P if k.startswith(key)]
            if not ks:
                problems.append(f"spec part {key!r} does not exist. Build it (object names must start with {key!r}).")
                continue
            if want is None or not hasattr(want, "__len__"):
                continue
            off = lambda g_: any(w and abs(g - w) > max(0.12 * w, tol) for g, w in zip(g_, want))
            got = np.max([hi[k] for k in ks], 0) - np.min([lo[k] for k in ks], 0)
            if off(got) and all(off(hi[k] - lo[k]) for k in ks):
                problems.append(f"{key} ({len(ks)} objects together) measures {f3(got)} but the spec says {f3(want)}.")

    if ground:
        if LO[2] < -tol:
            k = min(lo, key=lambda k: lo[k][2])
            problems.append(f"{k} goes {-LO[2]:.3g} m below the ground. Raise it.")
        if LO[2] > tol:
            problems.append(f"the whole model hovers {LO[2]:.3g} m above the ground. Lower everything by {LO[2]:.3g}.")
    if not solo and abs((LO[0] + HI[0]) / 2) > 0.15 * size[0] + tol:
        warnings.append(f"the model is centred on x={float(LO[0] + HI[0]) / 2:.3g}, not x=0.")

    # connectivity
    names = list(tree)
    rng = np.random.default_rng(0)
    samp = {k: P[k][rng.permutation(len(P[k]))[:260]] for k in names}
    parent = {k: k for k in names}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def inside(p, t):
        d, hits, o = Vector((0.0123, 0.0071, 1)).normalized(), 0, Vector(p)
        while hits < 40:
            h = t.ray_cast(o, d)
            if h[0] is None:
                break
            hits += 1
            o = h[0] + d * (1e-5 * diag)
        return hits % 2 == 1

    buried = []
    dup = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if np.any(lo[a] - tol > hi[b]) or np.any(lo[b] - tol > hi[a]):
                continue
            if len(P[a]) == len(P[b]) and np.allclose(lo[a], lo[b], atol=tol * 0.05) and np.allclose(hi[a], hi[b], atol=tol * 0.05) and np.allclose(np.sort(P[a] @ (1.0, 0.37, 0.71)), np.sort(P[b] @ (1.0, 0.37, 0.71)), atol=tol * 0.05):
                dup.append((a, b))
            hit = bool(tree[a].overlap(tree[b]))
            if not hit:
                near = lambda s, t: any(t.find_nearest(Vector(p), tol)[0] is not None for p in s.tolist())
                hit = near(samp[a], tree[b]) or near(samp[b], tree[a])
                for x, y in ((a, b), (b, a)):
                    if np.all(lo[x] > lo[y]) and np.all(hi[x] < hi[y]) and inside(P[x][0], tree[y]):
                        ms = [s.material for s in bpy.data.objects[y].material_slots if s.material]
                        if "Whisker" not in x and not any(json.loads(m.get("mk_args", "{}")).get("kind") in ("glass", "water") for m in ms):
                            buried.append((x, y))
                        hit = True
            if hit and find(a) != find(b):
                parent[find(a)] = find(b)
    if dup:
        problems.append(f"duplicate objects in exactly the same place: {dup[:4]}. Remove one of each.")
    if buried:
        warnings.append("completely hidden inside another part: " + ", ".join(f"{a} in {b}" for a, b in buried[:6]) + ". Move them out or delete them.")
    comps = {}
    for k in names:
        comps.setdefault(find(k), []).append(k)
    if len(comps) > 1:
        grounded = [c for c in comps.values() if ground and min(lo[k][2] for k in c) <= max(LO[2], 0.0) + tol]
        main = max(comps.values(), key=lambda c: float(np.prod(np.max([hi[k] for k in c], 0) - np.min([lo[k] for k in c], 0) + tol)))
        loose = [c for c in comps.values() if c is not main and c not in grounded]
        for c in loose[:8]:
            best = (1e9, None, None, None)
            for a in c[:12]:
                for p in samp[a][:80].tolist():
                    for b in names:
                        if b in c:
                            continue
                        h = tree[b].find_nearest(Vector(p), best[0])
                        if h[0] is not None and h[3] < best[0]:
                            best = (h[3], a, b, h[0] - Vector(p))
            d, a, b, mv = best
            more = f" (+{len(c) - 1} attached parts)" if len(c) > 1 else ""
            if a and solo:
                warnings.append(f"{a}{more} does not touch the rest of this part ({d:.3g} m away from {b}). Fine if a neighbouring part joins them, else move it by {f3(mv)}.")
            elif a:
                problems.append(f"FLOATING: {a}{more} touches nothing. Nearest is {b}, {d:.3g} m away. Move it by {f3(mv)} or add the missing connector.")
        if len(loose) > 8:
            problems.append(f"...and {len(loose) - 8} more floating pieces.")

    # left/right symmetry
    lone, askew = [], []
    for k in names:
        m = re.search(r"_([FB]?)L\d*$", k)
        if not m or bpy.data.objects[k].get("mk_turned"):
            continue
        j = _flip_name(k, "")
        if j not in P:
            lone.append(k)
        elif not any(abs((hi[k][i] - lo[k][i]) - (hi[j][i] - lo[j][i])) < 4 * tol and all(abs(lo[k][n] - lo[j][n]) < 4 * tol for n in range(3) if n != i) for i in (0, 1)):
            askew.append(f"{k}/{j}")
    if lone:
        warnings.append(f"left parts with no right twin: {lone[:6]}. Use mirror(name).")
    if askew:
        warnings.append(f"not mirror images across the centre: {askew[:6]}. Build one side and mirror() it.")

    # coplanar z-fighting on large flat faces
    planes = {}
    for o in objs:
        if o.name not in tree or len(o.data.polygons if o.type == "MESH" else []) > 3000:
            continue
        mw3 = o.matrix_world.to_3x3()
        for p in o.data.polygons:
            if p.area < 0.002 * diag * diag:
                continue
            n = (mw3 @ p.normal).normalized()
            ax = max(range(3), key=lambda i: abs(n[i]))
            if abs(n[ax]) < 0.999:
                continue
            q = [o.matrix_world @ o.data.vertices[i].co for i in p.vertices]
            uv = [i for i in range(3) if i != ax]
            planes.setdefault((ax, n[ax] > 0), []).append((q[0][ax], o.name, [min(x[i] for x in q) for i in uv], [max(x[i] for x in q) for i in uv]))
    zf = set()
    for (ax, up), L in planes.items():
        L.sort(key=lambda t: t[0])
        for i, a in enumerate(L):
            for b in L[i + 1:]:
                if b[0] - a[0] > 5e-5 * diag:
                    break
                if a[1] != b[1]:
                    ov = [min(a[3][k], b[3][k]) - max(a[2][k], b[2][k]) for k in (0, 1)]
                    if min(ov) > 0.01 * diag and not (ax == 2 and not up):
                        zf.add(tuple(sorted((a[1], b[1]))))
    if zf:
        warnings.append(f"flush faces that will flicker (z-fighting): {sorted(zf)[:5]}. Offset one by about {0.004 * diag:.2g} m.")

    # construction hygiene
    bad = [o.name for o in objs if _DEFAULT_NAME.match(o.name)]
    if bad:
        warnings.append(f"meaningless names: {bad[:6]}. Name parts by what they are.")
    nomat = [o.name for o in objs if not any(s.material for s in o.material_slots)]
    if nomat:
        problems.append(f"no material on: {nomat[:8]}{' ...' if len(nomat) > 8 else ''}.")
    raw = [o.name for o in objs if o.type == "MESH" and len(o.data.polygons) <= 12 and not o.modifiers]
    if raw:
        warnings.append(f"razor-sharp edges on: {raw[:6]}. Leave bevel at its default or call bevel(obj, width).")
    sc = [o.name for o in objs if max(abs(s - 1) for s in o.scale) > 1e-3 and not o.get("mk_scatter")]
    if sc and len(sc) > 0 and any(max(bpy.data.objects[n].scale) / max(min(bpy.data.objects[n].scale), 1e-9) > 1.01 for n in sc):
        warnings.append(f"stretched by non-uniform scale: {sc[:5]}. Build at the right size instead.")

    # level of detail
    ext = {k: float(np.max(hi[k] - lo[k])) for k in P}
    M = max(float(size.max()), 1e-9)
    big = sum(e > 0.4 * M for e in ext.values())
    med = sum(0.12 * M < e <= 0.4 * M for e in ext.values())
    small = sum(e <= 0.12 * M for e in ext.values())
    base = {re.sub(r"[_.]?(\d+|s\d+|[FB]?[LR]|mirrorY?)$", "", k) for k in P}
    mats = {s.material.name.replace("_edge", "") for o in objs for s in o.material_slots if s.material}
    mats = {n[:-2] if n[-2:] in ("_Y", "_Z") else n for n in mats}
    if len(base) < 12 and not solo:
        warnings.append(f"only {len(base)} distinct parts: this will look like a blockout. Add the secondary and small parts a real one has.")
    if small < 4 and not solo:
        warnings.append(f"only {small} small parts. Add fasteners, trims, feet, seams, buttons, joints or similar real details.")
    if len(mats) < 3 and not solo:
        warnings.append(f"only {len(mats)} material(s): {sorted(mats)}. Real objects usually show 3 or more.")
    return dict(verdict="FAIL" if problems else ("PASS with warnings" if warnings else "PASS"), problems=problems, warnings=warnings,
                size_xyz=[round(float(x), 4) for x in size], objects=len(objs), distinct_parts=len(base),
                large_medium_small=[big, med, small], materials=sorted(mats), triangles=int(tris))


# --------------------------------------------------------------------------
# one-call pipeline
# --------------------------------------------------------------------------



def _error(path, src):
    import sys
    et = traceback.format_exc().splitlines()
    e = sys.exc_info()[1]
    line, where = None, path
    for fr in traceback.extract_tb(e.__traceback__):
        if fr.filename.endswith(".py") and os.path.exists(fr.filename) and os.path.basename(fr.filename) != "modelkit.py":
            line, where = fr.lineno, fr.filename
    if isinstance(e, SyntaxError) and e.filename:
        line, where = e.lineno, e.filename
    if where != path and os.path.exists(where):
        with open(where, encoding="utf-8-sig") as fh:
            src = fh.read()
    L = src.splitlines()
    near = "\n".join(f"{'>>' if i + 1 == line else '  '} {i + 1}: {L[i]}" for i in range(max(0, (line or 1) - 3), min(len(L), (line or 1) + 2))) if line else ""
    out = dict(ok=False, error=f"{type(e).__name__}: {e}", file=where.replace("\\", "/"), line=line, code=near)
    m = re.search(r"(\w+)\(\) (got|missing|takes)", str(e))
    if m and inspect.isfunction(globals().get(m.group(1))):
        fn = globals()[m.group(1)]
        out["signature"] = f"{fn.__name__}{inspect.signature(fn)}"
    m = re.search(r"name '(\w+)' is not defined", str(e))
    if m:
        out["hint"] = "modelkit functions available: " + ", ".join(sorted(_PUBLIC))
    if line is None:
        out["trace"] = et[-6:]
    return out


def _namespace(script):
    import sys
    ns = {"__file__": script, "__name__": "__main__", "bpy": bpy, "math": math, "np": np, "Vector": Vector}
    ns.update({n: globals()[n] for n in _PUBLIC if n not in ("build",)})
    for k, fn in _ALIAS.items():
        ns.setdefault(k, fn)
    ns["mk"] = sys.modules[__name__]
    return ns


def _run(path, name=None, share=True):
    """Execute a script. share=True keeps its variables for later scripts (common.py)."""
    with open(path, encoding="utf-8-sig") as fh:
        src = fh.read()
    ns = _S["ns"] if share else dict(_S["ns"])
    ns["__file__"] = path
    prev, _S["part"] = _S["part"], name
    code = compile(src, path, "exec")
    try:
        if name:
            with group(name):
                exec(code, ns)
        else:
            exec(code, ns)
    finally:
        _S["part"] = prev


def part(*names):
    """In main.py: build parts/<name>.py. Each part file sees everything defined in common.py."""
    for n in names:
        p = os.path.join(_S["project"], "parts", n + ".py")
        if not os.path.exists(p):
            raise FileNotFoundError(f"part script not found: {p}")
        _run(p, n, share=False)


def _sha(text):
    return hashlib.sha1(text.replace("\r\n", "\n").strip().encode()).hexdigest()[:16]


def _read(p):
    with open(p, encoding="utf-8-sig") as fh:
        return fh.read()


def _script_files(script):
    """The files one round consists of: a part on its own, or the whole project for main.py."""
    folder = os.path.dirname(script)
    if os.path.basename(folder) == "parts":
        return {os.path.basename(script): script}
    r = {n: os.path.join(folder, n) for n in ("common.py", os.path.basename(script)) if os.path.exists(os.path.join(folder, n))}
    parts = os.path.join(folder, "parts")
    if os.path.isdir(parts):
        r.update({"parts/" + n: os.path.join(parts, n) for n in sorted(os.listdir(parts)) if n.endswith(".py")})
    return r


def _state(script):
    return _sha("\n#--\n".join(k + "\n" + _read(p) for k, p in _script_files(script).items()))


def _out(script):
    return os.path.join(os.path.dirname(script), os.path.splitext(os.path.basename(script))[0] + "_out")


def _log(script, rows=None):
    p = os.path.join(_out(script), "rounds", "log.json")
    if rows is None:
        return json.loads(_read(p)) if os.path.exists(p) else []
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)


def _store(script, label):
    d = os.path.join(_out(script), "rounds", label)
    for k, p in _script_files(script).items():
        q = os.path.join(d, k)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        shutil.copy2(p, q)
    return d


def _rounds_image(rows, path):
    """All rounds of a part in one picture, to choose the best."""
    tiles = []
    for r in rows:
        if r.get("compare_image") and os.path.exists(r["compare_image"]):
            a = _read_png(r["compare_image"])[..., :3]
            h, w = a.shape[:2]
            W = 900
            t = _fit(a, W, int(h * W / w)).copy()
            _label(t, f"round {r['round']}", W - 130, 6)
            tiles.append(t)
    if len(tiles) < 2:
        return None
    grid_rows = [tiles[i:i + 2] for i in range(0, len(tiles), 2)]
    H = [max(t.shape[0] for t in row) for row in grid_rows]
    img = np.full((sum(H) + 10 * (len(H) - 1), 1810, 3), 0.2, dtype=np.float32)
    y = 0
    for row, h in zip(grid_rows, H):
        for i, t in enumerate(row):
            img[y:y + t.shape[0], i * 910:i * 910 + t.shape[1]] = t[:, :900]
        y += h + 10
    _write_png(path, img)
    return path.replace("\\", "/")


def keep(script, round):
    """Go back to an earlier round: keep("parts/stock.py", 2), or keep("main.py", 3) for the whole project. Nothing is lost."""
    script = os.path.abspath(os.path.expanduser(script))
    rows = _log(script)
    row = next((r for r in rows if r["round"] == int(round)), None)
    if row is None:
        raise ValueError(f"no round {round}. Rounds of {os.path.basename(script)}: {[r['round'] for r in rows]}")
    if _state(script) not in [r["state"] for r in rows]:
        _store(script, "replaced_" + time.strftime("%H%M%S"))
    d = os.path.join(_out(script), "rounds", f"{int(round):02d}")
    for k, p in _script_files(script).items():
        if os.path.exists(os.path.join(d, k)):
            shutil.copy2(os.path.join(d, k), p)
    return dict(kept_round=int(round), file=script.replace("\\", "/"), next="Write this in plan.md, then go on with the next part.")


def build(script, close=None, final=False, ref=None, export=None, base=None, review=True, context=(), rounds=ROUNDS):
    """Fresh scene -> run the script -> check() -> contact sheet -> save .blend. Everything goes to <script>_out/.
    A file inside a parts/ folder is built on its own, using ../common.py; context=["receiver"] also loads neighbouring parts to test the fit.
    close=["Handle"] adds a close-up sheet. final=True adds a Cycles render. ref="photo.png" is shown above the views.
    export="glb" writes a GLB. base="file.blend" starts from an existing file (which is never overwritten).
    Every build of a changed script is a round. A part gets ROUNDS rounds; crashes and repeated builds do not count. keep() restores a round."""
    t0 = time.time()
    _spent()
    script = os.path.abspath(os.path.expanduser(script))
    if not os.path.exists(script):
        return dict(ok=False, error=f"script not found: {script}")
    folder = os.path.dirname(script)
    stem = os.path.splitext(os.path.basename(script))[0]
    solo = os.path.basename(folder) == "parts"
    out = os.path.join(folder, stem + "_out")
    os.makedirs(out, exist_ok=True)
    rows, state = _log(script), _state(script)
    known = next((r for r in rows if r["state"] == state), None)
    if not solo and known is None and len(rows) >= max(rounds, 16) and os.path.isdir(os.path.join(folder, "parts")):
        return dict(ok=False, error=f"BUILD LIMIT: {stem} has been built {len(rows)} times. More builds make a model worse.", rounds_image=_rounds_image(rows, os.path.join(out, "rounds.png")),
                    next=f"Open rounds_image, choose the build that looks most like the photo, run mk.keep(script, N), then finish. Only when the user asks for more: rounds={len(rows) + 4}.")
    if solo and known is None and len(rows) >= rounds:
        img = _rounds_image(rows, os.path.join(out, "rounds.png"))
        return dict(ok=False, error=f"ROUND LIMIT: {stem} has used its {len(rows)} rounds. More rounds usually make a part worse.", rounds_image=img,
                    next=f"Open rounds_image, choose the round that looks most like the photo, run mk.keep(script, N), and start the next part. "
                         f"Only when the final critic or the user asked for a change to this part: build with rounds={len(rows) + 2}.")
    if ref and not os.path.isabs(ref):
        ref = next((q for q in (os.path.join(os.path.dirname(folder) if solo else folder, ref), os.path.abspath(ref)) if os.path.exists(q)), ref)
        if not os.path.exists(ref):
            return dict(ok=False, error=f"ref: photo not found: {ref}")
    if base:
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(base))
    else:
        bpy.ops.wm.read_homefile(use_empty=True)
    _reset_state()
    _S["project"] = os.path.dirname(folder) if solo else folder
    _S["solo"] = solo
    _S["ns"] = _namespace(script)
    with open(script, encoding="utf-8-sig") as fh:
        src = fh.read()
    try:
        common = os.path.join(_S["project"], "common.py")
        if os.path.exists(common) and common != script:
            _run(common)
        if solo:
            for n in [context] if isinstance(context, str) else context:
                if n != stem:
                    part(n)
            for o in bpy.context.scene.objects:
                if not o.get("mk_studio"):
                    o["mk_ctx"] = 1
            _run(script, stem, share=False)
        else:
            _run(script, share=False)
        bpy.context.view_layer.update()
    except Exception:
        return _error(script, src)
    _declutter()
    try:
        misfit = _tone_parts()
    except Exception as e:
        misfit = []
        _S["notes"].append(f"photo tones were not measured: {type(e).__name__}: {e}")
    rep = dict(ok=True, check=check())
    if misfit:
        rep["material_errors"] = misfit
        try:
            p_ = os.path.join(out, "material_errors.png")
            if _misfit_sheet(p_):
                rep["material_image"] = p_.replace("\\", "/")
        except Exception as e:
            _S["notes"].append(f"material_image was not drawn: {type(e).__name__}: {e}")
        for nm_, _, bad_, _ in _S.get("misfit") or []:
            if bad_.mean() > 0.2:
                rep["check"]["problems"].append(f"{nm_} covers another material of the photo ({100 * bad_.mean():.0f} % of it). Open material_image: the red area must not belong to this part.")
                rep["check"]["verdict"] = "FAIL"
    if _S["ref"] and (_S["ref"].get("bad") or _S["ref"].get("warn")):
        rep["photo_problem"] = _S["ref"].get("bad") or _S["ref"]["warn"]
    if not [o for o in _model_objects() if not o.get("mk_ctx")]:
        return rep
    fwd = lambda p: p.replace("\\", "/")
    there = [o.name for o in bpy.context.scene.objects if not o.get("mk_studio")]
    want, close = [close] if isinstance(close, str) else list(close or []), []
    for q_ in want:
        q = q_.split("@")[0]
        if q in ("WHOLE", "FAR SIDE") or any(fnmatch.fnmatch(n_, q) or n_.startswith(q) for n_ in there):
            close.append(q_)
        else:
            _S["notes"].append(f"close={q!r}: there is no such part, so there is no close-up of it. Parts: {sorted({n_.split('.')[0] for n_ in there})[:12]}")

    def fresh(kind):
        n = 1
        while os.path.exists(os.path.join(out, f"{kind}_{n:02d}.png")):
            n += 1
        return os.path.join(out, f"{kind}_{n:02d}.png")

    try:
        if _S["ref"] and review:
            p = fresh("compare")
            rep.update(_compare(p, _S["ref"], solo))
            rep["compare_image"] = fwd(p)
        if solo and review:
            near = [close] if isinstance(close, str) else list(close or [])
            rep["closeup_image"] = fwd(sheet(fresh("close"), close=(near[:4] or ["WHOLE"]) + ["FAR SIDE"]))
        elif close:
            rep["closeup_image"] = fwd(sheet(fresh("close"), close=close))
        if review and (not solo or not _S["ref"]):
            rep["review_image"] = fwd(sheet(fresh("review"), ref=ref))
        if final and _spent() > 170:
            rep["final_error"] = "NOT RENDERED: the time of this tool call was used up. Run build(main, final=True) alone in a tool call of its own, without close=."
        elif final:
            rep["final_image"] = fwd(hero(os.path.join(out, stem + "_final.png")))
    except Exception as e:
        rep["render_error"] = f"{type(e).__name__}: {e}"
        rep["trace"] = traceback.format_exc().splitlines()[-4:]
    blend = os.path.join(out, stem + ".blend")
    bpy.context.scene["mk_state"] = json.dumps({k: _S[k] for k in ("view", "studio", "spec")})
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    rep["blend"] = fwd(blend)
    if export:
        p = os.path.join(out, stem + ".glb")
        for o in bpy.context.scene.objects:
            o.select_set(not o.get("mk_studio"))
        bpy.ops.export_scene.gltf(filepath=p, use_selection=True, export_apply=True)
        rep["export"] = fwd(p)
    if _S["fit"]:
        rep["fit"] = _S["fit"]
    if _S["notes"]:
        rep["notes"] = list(dict.fromkeys(_S["notes"]))[:14]
    try:
        rep.setdefault("notes", []).extend(_animal_notes())
        if not rep["notes"]:
            del rep["notes"]
    except Exception:
        pass
    rep["seconds"] = round(time.time() - t0, 1)
    if not review:
        return rep
    if known is None:
        known = dict(round=len(rows) + 1, state=state, compare_image=rep.get("compare_image") or rep.get("review_image"), problems=len(rep["check"]["problems"]))
        known.update({k: rep[k] for k in ("outside_photo_percent", "outline_match_percent") if k in rep})
        _store(script, f"{known['round']:02d}")
        rows.append(known)
        _log(script, rows)
    n = known["round"]
    rep["next"] = "Open the images with the read tool (compare_image first), list the worst differences from the photo and the brief, fix them, rebuild."
    if solo:
        rep["round"] = f"{n} of {rounds}"
        if len(rows) >= rounds:
            rep["rounds_image"] = _rounds_image(rows, os.path.join(out, "rounds.png"))
            rep["next"] = "LAST ROUND of this part. Open rounds_image, choose the round that looks most like the photo (often not the last), " \
                          "run mk.keep(script, N) if it is an earlier one, write it in plan.md and start the next part."
    else:
        rep["round"] = n
        if n >= 12:
            rep["next"] = f"{n} builds of the whole model. Earlier runs got worse from here on. Fix only what the critic named or what is plainly wrong, compare with the best earlier round, then finish."
    return rep


def _animal_notes():
    out = []
    for o in _model_objects():
        if o.get("mk_plane") and o.get("mk_headof"):
            m = np.array(list(o["mk_plane"])).reshape(4, 4)
            d = -m[:3, 1]
            face_, az = math.degrees(math.atan2(d[0], -d[1])), float(_S["view"].get("az", 0))
            if abs((az - face_ + 180) % 360 - 180) > 15 and not _S["solo"]:
                lo_, hi_ = sorted((0.0, face_))
                out.append(f"The face looks to az={face_:.0f}, but view(az={az:.0f}) sees it {abs((az - face_ + 180) % 360 - 180):.0f} degrees from the side. Use an az between {lo_ - 4:.0f} and {hi_ + 4:.0f}: that is the side the photo shows, and where the face looks like the photo.")
    skins = {o["mk_furof"] for o in bpy.context.scene.objects if o.get("mk_furof")}
    B = [o for o in _model_objects() if o.type == "MESH" and o.name in skins and not o.get("mk_headof")]
    dg = bpy.context.evaluated_depsgraph_get()
    P = {o.name: _world_pts(o, dg) for o in B}
    area = {o.name: sum(p.area for p in o.data.polygons) for o in B}
    for a in B:
        for b in B:
            if a is b or area[a.name] > area[b.name] or area[a.name] < 0.10 * area[b.name]:
                continue
            q = P[a.name]
            ev = np.sqrt(np.clip(np.linalg.eigvalsh(np.cov((q - q.mean(0)).T)), 1e-12, None))
            if ev[2] > 2.3 * ev[1]:  # legs and tails are allowed to be parts of their own
                continue
            bm = bmesh.new()
            me = _eval_mesh(b)
            me.transform(b.matrix_world)
            bm.from_mesh(me)
            bpy.data.meshes.remove(me)
            t = BVHTree.FromBMesh(bm)
            bm.free()
            n = 0
            S = q[:: max(1, len(q) // 160)]
            for p in S.tolist():
                h, nn, _, _ = t.find_nearest(Vector(p))
                n += h is not None and (Vector(p) - h).dot(nn) < 0
            if 0.12 < n / len(S) < 0.95:
                out.append(f"{a.name} and {b.name} are two skins that overlap: the coat of {b.name} ends on {a.name} like an apron. Put the shapes of both into ONE body() call, with one fur().")
    return out[:3]


def help_text(name=None):
    """Signatures of all functions, or the full help of one."""
    if name:
        fn = globals()[name]
        return f"{name}{inspect.signature(fn)}\n{inspect.getdoc(fn)}"
    return {n: str(inspect.signature(globals()[n])) for n in _PUBLIC}


# --------------------------------------------------------------------------
# outlines taken straight from the reference photo
# --------------------------------------------------------------------------


def _photo(path):
    """Photo as RGB on white, plus its own cut-out mask if the file has a transparent background."""
    a = _read_png(path)
    al = a[..., 3]
    if float((al < 0.5).mean()) > 0.02 and float((al > 0.5).mean()) > 0.01:
        return (a[..., :3] * al[..., None] + (1 - al[..., None])).astype(np.float32), _clean(al > 0.5)
    return a[..., :3].copy(), None


def _clean(m):
    """Drop specks: keep the pieces that are at least 0.4 % of the biggest one."""
    h, w = m.shape
    parent, area, runs = [], [], []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    d = np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    prev = []
    for y in range(h):
        s, e = np.where(d[y] == 1)[0], np.where(d[y] == -1)[0]
        cur, j = [], 0
        for a, b in zip(s.tolist(), e.tolist()):
            i = len(parent)
            parent.append(i)
            area.append(b - a)
            runs.append((y, a, b))
            while j < len(prev) and prev[j][1] <= a:
                j += 1
            q = j
            while q < len(prev) and prev[q][0] < b:
                x, z = find(prev[q][2]), find(i)
                if x != z:
                    parent[z] = x
                    area[x] += area[z]
                q += 1
            cur.append((a, b, i))
        prev = cur
    if not runs:
        return m
    top = max(area[find(i)] for i in range(len(parent)))
    out = np.zeros_like(m)
    for i, (y, a, b) in enumerate(runs):
        if area[find(i)] >= 0.004 * top:
            out[y, a:b] = True
    return out


def _loops_px(m):
    """Closed boundary loops of a mask as pixel-corner polylines."""
    p = np.pad(m, 1)
    c = p[1:-1, 1:-1]
    nxt = {}
    for miss, s, e in ((~p[:-2, 1:-1], (0, 0), (1, 0)), (~p[1:-1, 2:], (1, 0), (1, 1)), (~p[2:, 1:-1], (1, 1), (0, 1)), (~p[1:-1, :-2], (0, 1), (0, 0))):
        ys, xs = np.where(c & miss)
        for x, y in zip(xs.tolist(), ys.tolist()):
            nxt.setdefault((x + s[0], y + s[1]), []).append((x + e[0], y + e[1]))
    out = []
    while nxt:
        start = next(iter(nxt))
        loop, q = [start], start
        while True:
            L = nxt.get(q)
            if not L:
                break
            n = L.pop()
            if not L:
                del nxt[q]
            q = n
            if q == start:
                break
            loop.append(q)
        if len(loop) >= 12:
            out.append(np.array(loop, float))
    return out


def _smooth_loop(P, k=2):
    for _ in range(k):
        P = (np.roll(P, 1, 0) + 2 * P + np.roll(P, -1, 0)) / 4
    return P


def _simplify(P, tol):
    """Douglas-Peucker."""
    keep = np.zeros(len(P), bool)
    keep[[0, -1]] = True
    st = [(0, len(P) - 1)]
    while st:
        i, j = st.pop()
        if j - i < 2:
            continue
        a, b = P[i], P[j]
        d = b - a
        L = np.linalg.norm(d)
        q = P[i + 1:j] - a
        dist = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / L if L > 1e-12 else np.linalg.norm(q, axis=1)
        k = int(dist.argmax())
        if dist[k] > tol:
            keep[i + 1 + k] = True
            st += [(i, i + 1 + k), (i + 1 + k, j)]
    return P[keep]


def _need_mask(fn):
    r = _S["ref"]
    if not r:
        raise ValueError(f"{fn} needs reference(...) in common.py")
    if r["mask"] is None:
        raise ValueError(f"{fn}: the object could not be separated from the background of this photo. Use a photo with a plain or transparent background, or type the points yourself.")
    return r


def _metric(r, P):
    P = np.asarray(P, float)
    return np.stack([r["left"] + r["sg"] * (P[:, 0] - r["box"][0]) / r["ppm"], r["bottom"] + (r["box"][3] - P[:, 1]) / r["ppm"]], 1)


def _photo_tol(r):
    return max(0.9 / r["ppm"], 0.0005 * max(r["size"]))


def follow(start, end, via=None, tol=None):
    """The real outline of the object in the reference photo, between two points near its edge: exact edges for trace().
    start, end = (across, up) in model metres, roughly (they snap to the outline). Of the two ways round, the shorter one is taken,
    or the one that passes near `via`. Only outer edges and see-through holes can be followed; joints inside the object must be typed.
    trace("Stock_Body", follow((0.18, 0.19), (0.43, 0.17)), follow((0.18, 0.15), (0.42, 0.08)), 0.04, "Walnut")"""
    r = _need_mask("follow()")
    if "loops" not in r:
        r["loops"] = [_metric(r, _smooth_loop(L)) for L in _loops_px(r["mask"])]
    s, e = np.array(start[:2], float), np.array(end[:2], float)
    best = None
    for L in r["loops"]:
        ds, de = np.linalg.norm(L - s, axis=1), np.linalg.norm(L - e, axis=1)
        q = (max(ds.min(), de.min()), int(ds.argmin()), int(de.argmin()), L, ds.min(), de.min())
        if best is None or q[0] < best[0]:
            best = q
    d, i, j, L, d0, d1 = best
    if d > 0.05 * max(r["size"]):
        who, dd, k = ("start", d0, i) if d0 >= d1 else ("end", d1, j)
        raise ValueError(f"follow: {who} is {dd * 1000:.0f} mm away from the outline. The nearest outline point is ({L[k][0]:.4f}, {L[k][1]:.4f}). Read the point off mk.grid again.")
    for who, dd, k in (("start", d0, i), ("end", d1, j)):
        if dd > 0.010 * max(r["size"]):
            _S["notes"].append(f"follow({tuple(start[:2])}, {tuple(end[:2])}): {who} was moved {dd * 1000:.0f} mm to the outline at ({L[k][0]:.4f}, {L[k][1]:.4f}). "
                               "If this edge is a joint inside the object, type its points instead.")
    n = len(L)
    A = L[np.arange(i, i + (j - i) % n + 1) % n]
    B = L[np.arange(i, i - (i - j) % n - 1, -1) % n]
    ln = lambda P: float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    if via is not None:
        w = np.array(via[:2], float)
        P = min((A, B), key=lambda Q: np.linalg.norm(Q - w, axis=1).min())
    else:
        P = min((A, B), key=ln)
    if len(P) < 2:
        raise ValueError("follow: start and end snap to the same outline point")
    return [(round(float(x), 5), round(float(y), 5)) for x, y in _simplify(P, tol or _photo_tol(r))]


def cutout(crop, holes=False, tol=None):
    """The object's real silhouette inside a box of the photo, as an outline for plate(). crop = (left, bottom, right, top) in model metres.
    holes=True returns (outline, holes). For sights, brackets, triggers, handles, logos:
    o, h = cutout((-0.43, 0.15, -0.39, 0.24), holes=True); plate("FrontSight_Body", o, 0.012, (0, 0, 0), "Steel", plane="XZ", holes=h)"""
    r = _need_mask("cutout()")
    x0, x1 = sorted((r["box"][0] + (c - r["left"]) * r["sg"] * r["ppm"] for c in (crop[0], crop[2])))
    y0, y1 = sorted((r["box"][3] - (c - r["bottom"]) * r["ppm"] for c in (crop[1], crop[3])))
    m = np.zeros_like(r["mask"])
    s = (slice(max(0, int(round(y0))), max(0, int(round(y1)))), slice(max(0, int(round(x0))), max(0, int(round(x1)))))
    m[s] = r["mask"][s]
    L = _loops_px(m)
    if not L:
        raise ValueError(f"cutout: nothing of the object lies inside {tuple(crop)}")
    area = lambda P: 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    L.sort(key=lambda P: -abs(area(P)))
    outer = L[0]
    t = tol or _photo_tol(r)

    def done(P):
        P = _metric(r, _smooth_loop(P))
        k = int(np.linalg.norm(P - P.mean(0), axis=1).argmax())
        P = np.roll(P, -k, 0)
        return [(round(float(a), 5), round(float(b), 5)) for a, b in _simplify(np.vstack([P, P[:1]]), t)[:-1]]

    out = done(outer)
    if not holes:
        return out
    lo, hi = outer.min(0), outer.max(0)
    hs = [P for P in L[1:] if area(P) * area(outer) < 0 and (P.min(0) >= lo).all() and (P.max(0) <= hi).all() and abs(area(P)) > 0.0004 * abs(area(outer))]
    return out, [done(P) for P in hs]


def _photo_patch(r, color=None):
    """A square inside the object in the photo whose colour is closest to `color` (without one: the roomiest place). (left, bottom, right, top) in model metres."""
    key = "patch" + str(color)
    if key not in r:
        m = r["mask"] if r["mask"] is not None else np.ones(r["a"].shape[:2], bool)
        k = max(1, max(m.shape) // 260)
        q, a = m[::k, ::k], r["a"][::k, ::k]
        d, n = np.zeros(q.shape, np.int32), 0
        while q.any() and n < 200:
            d += q
            q = _shift_sum(q) >= 9
            n += 1
        y, x, s = *np.unravel_index(int(d.argmax()), d.shape), 0.62 * float(d.max())
        if color:
            c, t = np.array([int(color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]), max(3, int(0.36 * d.max()))
            best = 1e9
            for yy, xx in zip(*np.where(d >= 1.45 * t)):
                if yy % 2 or xx % 2:
                    continue
                p = a[yy - t:yy + t, xx - t:xx + t].reshape(-1, 3)
                e = float(np.abs(p.mean(0) - c).sum() + 0.25 * np.abs(p.mean(1).std() - 0.07) + 2.0 * (p[:, 0] - p[:, 2]).std())
                if e < best:
                    best, y, x, s = e, yy, xx, t
        P = _metric(r, [(x * k - s * k, y * k + s * k), (x * k + s * k, y * k - s * k)])
        r[key] = (float(min(P[0, 0], P[1, 0])), float(P[0, 1]), float(max(P[0, 0], P[1, 0])), float(P[1, 1]))
    return r[key]


def _metric_px(r, a, b):
    """Photo pixels (x0, x1), (y0, y1) of two points in model metres."""
    X = [r["box"][0] + (p[0] - r["left"]) * r["sg"] * r["ppm"] for p in (a, b)]
    return X, [r["box"][3] - (p[1] - r["bottom"]) * r["ppm"] for p in (a, b)]


def _photo_image(r, warm=False):
    """The reference photo as a colour map: background replaced by the nearest object colours, broad light and shadow evened out.
    warm = without the blue of shade and the green of grass (coats, skin, leather)."""
    nm_ = f"mk_photo_w{int(warm)}" if warm else "mk_photo"
    im = bpy.data.images.get(nm_)
    gone = r.get("hide_eyes", []) + (r.get("hide", []) if warm != 2 else r.get("hide_nose", []))
    key = r["image"] + json.dumps([[round(c, 4) for c in q] for q in gone])
    if im and im.get("src") == key:
        return im
    x0, y0, x1, y1 = (int(v) for v in r["box"])
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(r["a"].shape[1], x1), min(r["a"].shape[0], y1)
    a = _to_lin(r["a"][y0:y1, x0:x1]).astype(np.float32)
    m = r["mask"][y0:y1, x0:x1].copy() if r["mask"] is not None else np.ones(a.shape[:2], bool)
    for _ in range(max(2, int(0.002 * (x1 - x0)))):  # stay off the blurred rim
        m = _shift_sum(m) >= 9
    def spot(u0, v0, u1, v1):
        q = sorted((r["box"][0] + (u - r["left"]) * r["sg"] * r["ppm"] - x0) for u in (u0, u1)) + sorted((r["box"][3] - (v - r["bottom"]) * r["ppm"] - y0) for v in (v0, v1))
        i0, i1, j0, j1 = (int(round(c)) for c in q)
        return max(0, i0), i1, max(0, j0), j1

    hide_ = [spot(*q) for q in gone]
    busy = np.zeros(m.shape, bool)
    for i0, i1, j0, j1 in hide_:
        busy[j0:max(j0, j1), i0:max(i0, i1)] = True
    for i0, i1, j0, j1 in hide_:
        if i1 > i0 and j1 > j0:
            i1, j1 = min(i1, m.shape[1]), min(j1, m.shape[0])
            yy, xx = np.mgrid[j0:j1, i0:i1]
            e_ = ((xx - (i0 + i1) / 2) / ((i1 - i0) / 2)) ** 4 + ((yy - (j0 + j1) / 2) / ((j1 - j0) / 2)) ** 4
            w_, h_ = i1 - i0, j1 - j0
            rim = (e_ > 0.75) & m[j0:j1, i0:i1]
            best = (1e9, None)
            need_ = (e_ < 1) & m[j0:j1, i0:i1]
            for n_ in (1.05, 1.4, 1.9, 2.6, 3.6, 5.0):
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0.4), (-1, 0.4), (1, -0.4), (-1, -0.4)):
                    a0, b0 = i0 + int(dx * n_ * w_), j0 + int(dy * n_ * h_)
                    if a0 < 0 or b0 < 0 or a0 + w_ > m.shape[1] or b0 + h_ > m.shape[0] or (need_ & ~(m[b0:b0 + h_, a0:a0 + w_] & ~busy[b0:b0 + h_, a0:a0 + w_])).any():
                        continue
                    src_ = a[b0:b0 + h_, a0:a0 + w_]
                    k_ = np.clip((a[j0:j1, i0:i1][rim].mean(0) + 0.004) / (src_[rim].mean(0) + 0.004), 0.5, 2.0) if rim.sum() > 8 else 1.0  # same tone as the surroundings
                    src_ = np.clip(src_ * k_, 0, 1).astype(np.float32)
                    c_ = float(np.abs(src_[rim] - a[j0:j1, i0:i1][rim]).mean()) if rim.any() else 1.0
                    if c_ < best[0]:
                        best = (c_, src_)
            if best[1] is not None:
                t_ = (np.clip((1.0 - e_) / 0.55, 0, 1) * need_)[..., None].astype(np.float32)
                a[j0:j1, i0:i1] = a[j0:j1, i0:i1] * (1 - t_) + best[1] * t_
            else:
                m[j0:j1, i0:i1] &= e_ > 1
    k = max(1, math.ceil(max(a.shape[:2]) / 2400))
    a, m = a[::k, ::k], m[::k, ::k].astype(np.float32)

    def up(q, shape):
        ys, xs = np.linspace(0, q.shape[0] - 1.001, shape[0]), np.linspace(0, q.shape[1] - 1.001, shape[1])
        Y, X = np.meshgrid(ys, xs, indexing="ij")
        return _sample(np.pad(q, ((0, 1), (0, 1), (0, 0)), mode="edge"), X, Y).astype(np.float32)

    lv = [(a * m[..., None], m)]
    while min(lv[-1][1].shape) > 2:
        c, w = lv[-1]
        c, w = np.pad(c, ((0, c.shape[0] % 2), (0, c.shape[1] % 2), (0, 0))), np.pad(w, ((0, w.shape[0] % 2), (0, w.shape[1] % 2)))
        lv.append((c[::2, ::2] + c[1::2, ::2] + c[::2, 1::2] + c[1::2, 1::2], w[::2, ::2] + w[1::2, ::2] + w[::2, 1::2] + w[1::2, 1::2]))
    # fill outwards from coarse to fine
    cur = lv[-1][0] / np.maximum(lv[-1][1][..., None], 1e-6)
    cur = np.where(lv[-1][1][..., None] > 0, cur, (a * m[..., None]).sum((0, 1)) / max(float(m.sum()), 1e-6))
    low = None
    for c, w in lv[::-1][1:]:
        cur = up(cur, w.shape)
        cur = np.where(w[..., None] > 0, c / np.maximum(w[..., None], 1e-6), cur)
        if low is None and max(w.shape) >= 14:
            low = cur.copy()
    lum = np.maximum(up(low, a.shape[:2]).mean(2), 1e-4)
    gain = np.clip((float(np.median(lum[m > 0])) / lum) ** 0.50, 0.65, 1.4)
    cur = cur * gain[..., None]
    if warm:  # red >= green >= blue, same brightness
        w_ = np.array((0.3, 0.6, 0.1), np.float32)
        q = cur.copy()
        q[..., 1] = np.minimum(q[..., 1], q[..., 0])
        q[..., 2] = np.minimum(q[..., 2], q[..., 1])
        if warm == 2:  # hair: between orange and cream, neither pink nor yellow-green
            q[..., 1] = np.minimum(q[..., 1], q[..., 2] + 0.60 * (q[..., 0] - q[..., 2]))
            q[..., 2] = np.clip((q[..., 1] - 0.33 * q[..., 0]) / 0.67, 0.3 * q[..., 2], q[..., 2])
            pink = (np.clip((cur[..., 0] / np.maximum(cur[..., 1], 1e-4) - 1.5) / 0.4, 0, 1) * np.clip((cur[..., 2] / np.maximum(cur[..., 1], 1e-4) - 0.8) / 0.15, 0, 1))[..., None]
            q = q * (1 - pink) + cur * pink  # tongue, gums, bare skin
        cur = q * ((cur @ w_) / np.maximum(q @ w_, 1e-5))[..., None]
        l_ = cur @ w_
        pale = np.clip(1 - (cur[..., 0] - cur[..., 2]) / np.maximum(cur[..., 0], 1e-5) / 0.45, 0, 1)
        ref_ = l_[(m > 0) & (pale > 0.5)]
        if len(ref_) > 0.03 * m.sum():
            top_ = float(np.percentile(ref_, 92))
            if top_ > 0.12:
                t_ = np.clip(l_ / top_, 0, 1) * pale
                cur = cur * (1 + (min(1.55, max(1.0, 0.62 / top_)) - 1) * t_)[..., None] * (1 + t_[..., None] * np.array((0.035, 0.0, -0.10), np.float32))
    img = _to_srgb(cur).astype(np.float32)
    h, w = img.shape[:2]
    if im and tuple(im.size) != (w, h):
        bpy.data.images.remove(im)
        im = None
    im = im or bpy.data.images.new(nm_, w, h, alpha=False)
    px = np.ones((h, w, 4), dtype=np.float32)
    px[..., :3] = img
    im.pixels.foreach_set(px[::-1].ravel())
    im.update()
    im.pack()
    im["src"] = key
    n_ = max(1, max(h, w) // 200)  # blurred copy: which material is this spot?
    q = cur[:h // n_ * n_, :w // n_ * n_].reshape(h // n_, n_, w // n_, n_, 3).mean((1, 3))
    q = np.pad(q, ((1, 1), (1, 1), (0, 0)), mode="edge")
    q = sum(q[1 + dy:q.shape[0] - 1 + dy, 1 + dx:q.shape[1] - 1 + dx] * (2 - abs(dy)) * (2 - abs(dx)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 16
    lo = bpy.data.images.get(nm_ + "_lo")
    if lo and tuple(lo.size) != (q.shape[1], q.shape[0]):
        lo.scale(q.shape[1], q.shape[0])
    lo = lo or bpy.data.images.new(nm_ + "_lo", q.shape[1], q.shape[0], alpha=False)
    px = np.ones((q.shape[0], q.shape[1], 4), dtype=np.float32)
    px[..., :3] = _to_srgb(q)
    lo.pixels.foreach_set(px[::-1].ravel())
    lo.update()
    lo.pack()
    return im


def _misfit_rule(k, c):
    """Which photo colours cannot belong to this material: ("warm" | "cold" | "lum", from, to) or None. warm = red/green must be above, cold = below, lum = brightness below."""
    if k == "wood":
        return ("warm", 1.10, 1.30)
    if k in ("steel", "blued", "iron", "aluminum", "chrome"):
        hi = max(1.75, 1.5 * (c[0] + 0.01) / (c[1] + 0.01))
        return ("cold", hi, 1.25 * hi)
    if k in ("leather", "rubber") and 0.3 * c[0] + 0.6 * c[1] + 0.1 * c[2] < 0.05:
        return ("lum", 0.15, 0.32)
    return None


def _tone_parts():
    """Every hard part gets the middle tone of the photo under it for the sides the photo does not show.
    Returns parts that lie on another material of the photo: wood on a metal band, leather on a chrome plate."""
    r = _S["ref"]
    if not r or r["mask"] is None or r["down"]:
        return []
    todo, pics = {}, {}
    for o in _model_objects():
        A = [(json.loads(s_.material.get("mk_args", "{}")), int(s_.material.get("mk_warm") or 0)) for s_ in o.material_slots if s_.material]
        A = [q for q in A if q[0].get("photo") and q[0].get("kind") not in ("fur", "skin") and q[0].get("color")]
        if A and len({q[0]["color"] for q in A}) == 1:
            todo[o.name] = A[0]
    if not todo:
        return []
    ax, up = r["ax"], r["up"]
    dep = 3 - ax - up
    near = {"front": -1.0, "back": 1.0, "right": 1.0, "left": -1.0, "top": 1.0}[r["view"]]
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    W, H = r["size"][:2]
    st = max(W, H) / 300
    fwd, got = Vector([0.0, 0.0, 0.0]), {}
    fwd[dep] = -near
    lo_ = min(r["left"], r["left"] + r["sg"] * W) if r["sg"] < 0 else r["left"]
    cast, sc = bpy.context.scene.ray_cast, bpy.context.scene
    for i in range(int(W / st)):
        for j in range(int(H / st)):
            u, v = lo_ + (i + 0.5) * st, r["bottom"] + (j + 0.5) * st
            p = Vector((0.0, 0.0, 0.0))
            p[ax], p[up], p[dep] = u, v, near * 8 * max(W, H)
            for _ in range(5):
                hit, loc, nor, _i, ob, _m = cast(dg, p, fwd)
                if not hit or not (ob.get("mk_studio") or ob.hide_render):
                    break
                p = loc + fwd * 1e-5 * max(W, H)
            if hit and ob.name in todo:
                got.setdefault(ob.name, []).append((u, v, abs(nor.normalized()[dep])))
    out = []
    for nm, L in got.items():
        if len(L) < 6:
            continue
        a, w_ = todo[nm]
        if w_ not in pics:
            im = _photo_image(r, w_)
            q = np.empty(im.size[0] * im.size[1] * 4, np.float32)
            im.pixels.foreach_get(q)
            lo = bpy.data.images[im.name + "_lo"]
            q2 = np.empty(lo.size[0] * lo.size[1] * 4, np.float32)
            lo.pixels.foreach_get(q2)
            pics[w_] = q.reshape(im.size[1], im.size[0], 4)[..., :3], q2.reshape(lo.size[1], lo.size[0], 4)[..., :3]
        (q, q2), L = pics[w_], np.array(L)
        uu, vv = (L[:, 0] - r["left"]) / (r["sg"] * W), (L[:, 1] - r["bottom"]) / H
        C, B = (_to_lin(i_[np.clip((vv * i_.shape[0]).astype(int), 0, i_.shape[0] - 1), np.clip((uu * i_.shape[1]).astype(int), 0, i_.shape[1] - 1)]) for i_ in (q, q2))
        c = np.array(_rgb(a["color"]))
        rule = _misfit_rule(a["kind"], tuple(c))
        bad = np.zeros(len(L), bool)
        if rule:
            z = B @ (0.3, 0.6, 0.1) if rule[0] == "lum" else (B[:, 0] + 0.006) / (B[:, 1] + 0.006)
            mid = (rule[1] + rule[2]) / 2
            bad = z < mid if rule[0] == "warm" else z > mid
        o = bpy.data.objects[nm]
        o["mk_allphoto"], o["mk_fold"] = 0.0, [0.0, 0.0, 0.0]
        if bad.mean() > 0.6:  # rust, weathered wood, faded leather: then that is its colour
            o["mk_allphoto"], bad = 1.0, np.zeros(len(L), bool)
        good = ~bad & (L[:, 2] > 0.35)
        if good.sum() >= 8 and good.mean() > 0.2:
            t = np.median(C[good], 0)
            metal = a["kind"] in ("steel", "blued", "iron", "aluminum", "chrome")
            w3 = np.array((0.3, 0.6, 0.1))
            f_ = (t + 0.003) / (c + 0.003)
            l_ = float((t @ w3 + 0.003) / (c @ w3 + 0.003))
            f_ = np.clip(f_ / l_, 0.4, 3.0) ** (0.3 if metal else 0.7) * np.clip(l_ * (0.80 if a["kind"] == "wood" else 1.0), 0.35, 1.4 if metal else 2.6)
            o["mk_tone"] = [float(x) for x in f_ - 1.0]
        n = int(bad.sum())
        if o.get("mk_ctx") or n < 14 or n < 0.12 * len(L):
            continue
        what = {"warm": "metal or background, not wood", "cold": "wood or something brown, not metal", "lum": "something bright, not this dark material"}[rule[0]]
        t = f"{nm}: {100 * n / len(L):.0f} % of it lies where the photo shows {what}"
        for k_, ax_ in ((0, "xyz"[ax]), (1, "xyz"[up])):
            e = np.linspace(L[:, k_].min(), L[:, k_].max() + 1e-9, 25)
            b_ = np.digitize(L[:, k_], e) - 1
            sh = np.array([bad[b_ == i].mean() if (b_ == i).any() else 1.0 for i in range(24)])
            a0 = next((i for i in range(24) if sh[i] < 0.6), 24)
            a1 = next((i for i in range(24) if sh[23 - i] < 0.6), 24)
            if 2 <= max(a0, a1) < 24:
                g0, g1 = float(e[min(24, a0)]), float(e[24 - a1])
                if g1 - g0 > 0.2 * float(e[24] - e[0]):
                    g0, g1 = g0 + 0.05 * (g1 - g0), g1 - 0.05 * (g1 - g0)
                    q0, q1 = sorted((((q_ - r["left"]) / (r["sg"] * W)) if k_ == 0 else (q_ - r["bottom"]) / H) for q_ in (g0, g1))
                    o["mk_fold"] = [q0, q1 - q0, 1.0 + k_]
                t += (f". The right material starts at {ax_}={e[a0]:.4f}, the part at {e[0]:.4f}" if a0 >= a1 else f". The right material ends at {ax_}={e[24 - a1]:.4f}, the part at {e[24]:.4f}")
                break
        out.append((n, t + ". Shorten or move the part and lengthen its neighbour until both lie on their own material. This is measured on the photo, it is not a shadow.", nm, L[:, :2], bad))
    out.sort(key=lambda q: -q[0])
    _S["misfit"] = [(nm, uv, bad, st) for _, _, nm, uv, bad in out[:3]]
    return [q[1] for q in out[:5]]


def _misfit_sheet(path):
    """Photo beside the same photo with the part drawn on it: green = right material, red = another material."""
    r, rows = _S["ref"], []
    for nm, uv, bad, st in _S.get("misfit") or []:
        lo, hi = uv.min(0), uv.max(0)
        pad = 0.18 * float((hi - lo).max()) + 2 * st
        (x0, x1), (y0, y1) = (sorted(q) for q in _metric_px(r, (lo[0] - pad, lo[1] - pad), (hi[0] + pad, hi[1] + pad)))
        h_, w_ = r["a"].shape[:2]
        x0, x1, y0, y1 = max(0, x0), min(w_ - 1, x1), max(0, y0), min(h_ - 1, y1)
        k = min(900 / (x1 - x0), 520 / (y1 - y0))
        W_, H_ = int((x1 - x0) * k), int((y1 - y0) * k)
        X, Y = np.meshgrid(np.linspace(x0, x1, W_), np.linspace(y0, y1, H_))
        a = np.clip(_sample(r["a"], X, Y), 0, 1).astype(np.float32)
        b = a.copy()
        half = max(2, int(0.42 * st * r["ppm"] * k))
        PX, PY = zip(*[(q[0][0], q[1][0]) for q in (_metric_px(r, p, p) for p in uv)])
        for px, py, bd in zip(PX, PY, bad):
            i, j = int((px - x0) * k), int((py - y0) * k)
            cell = b[max(0, j - half):j + half, max(0, i - half):i + half]
            col = np.array((1.0, 0.05, 0.05) if bd else (0.1, 0.9, 0.2), np.float32)
            cell[:] = cell * (0.45 if bd else 0.78) + col * (0.55 if bd else 0.22)
        two = np.concatenate([a, np.ones((H_, 10, 3), np.float32), b], 1)
        head_ = np.full((30, two.shape[1], 3), 0.12, np.float32)
        _label(head_, f"{nm}  RED = PHOTO SHOWS ANOTHER MATERIAL HERE"[:max(10, two.shape[1] // 13)].upper(), 8, 8)
        rows.append(np.concatenate([head_, two], 0))
    if not rows:
        return None
    wide_ = max(q.shape[1] for q in rows)
    _write_png(path, np.concatenate([np.pad(q, ((0, 8), (0, wide_ - q.shape[1]), (0, 0)), constant_values=0.12) for q in rows], 0))
    return path


def _declutter():
    """Small parts that are modelled (pins, swivels, screws, buttons) are erased from the photo colours of the part they sit on. Otherwise you see them twice."""
    r = _S["ref"]
    if not r or r["mask"] is None or not any(n in bpy.data.images for n in ("mk_photo", "mk_photo_w1", "mk_photo_w2")):
        return
    ax, up = r["ax"], r["up"]
    dep = 3 - ax - up
    near = {"front": -1.0, "back": 1.0, "right": 1.0, "left": -1.0, "top": 1.0}[r["view"]]
    size, host, small = max(r["size"]), [], []
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    for o in _model_objects():
        if o.type != "MESH" or o.get("mk_headof") or o.get("mk_rigid") or not o.material_slots:
            continue
        A = [json.loads(s_.material.get("mk_args", "{}")) for s_ in o.material_slots if s_.material]
        P = _world_pts(o, dg)
        if not len(P) or not A:
            continue
        lo, hi = P.min(0), P.max(0)
        front = float((P[:, dep] * near).max())
        if any(a.get("photo") for a in A):
            if A[0].get("kind") not in ("fur", "skin"):
                host.append((lo, hi, front, float((P[:, dep] * near).min())))
        elif A[0].get("kind") not in ("glass", "water", "glow", "ink"):
            w, h = hi[ax] - lo[ax], hi[up] - lo[up]
            if 0 < max(w, h) < 0.17 * size and max(w, h) < 6 * max(min(w, h), 1e-6):
                small.append((lo, hi, front))
    out, area = [], 0.0
    for lo, hi, f in sorted(small, key=lambda q: float((q[1][ax] - q[0][ax]) * (q[1][up] - q[0][up]))):
        c = (lo + hi) / 2
        if not any(a[ax] < c[ax] < b[ax] and a[up] < c[up] < b[up] and f > (f1 + f0) / 2 and (hi[ax] - lo[ax]) * (hi[up] - lo[up]) < 0.35 * (b[ax] - a[ax]) * (b[up] - a[up]) for a, b, f1, f0 in host):
            continue
        g = [min(0.18 * (hi[i] - lo[i]), 0.010 * size) + 0.0016 * size for i in (ax, up)]
        if max(hi[ax] - lo[ax], hi[up] - lo[up]) > 0.075 * size and not any(a[ax] < lo[ax] - g[0] and hi[ax] + g[0] < b[ax] and a[up] < lo[up] - g[1] and hi[up] + g[1] < b[up] for a, b, f1, f0 in host):
            continue  # a butt plate or a band at the end is no fitting on a surface
        k = (hi[ax] - lo[ax] + 2 * g[0]) * (hi[up] - lo[up] + 2 * g[1])
        if area + k > 0.10 * r["size"][0] * r["size"][1] or len(out) >= 60:
            break
        area += k
        out.append((float(lo[ax] - g[0]), float(lo[up] - g[1]), float(hi[ax] + g[0]), float(hi[up] + g[1])))
    n_small, eyes_ = len(out), []
    for o in _model_objects():  # the eyes of the photo beside the eyes of the model look like a second pair
        if o.get("mk_headof") and re.search(r"_Eye_[LR]$", o.name) and o.name in _S["pins"]:
            e_, rad = _S["pins"][o.name], 0.5 * float(np.ptp(_world_pts(o, dg)[:, up]))
            eyes_.append((e_[0] - 1.9 * rad, e_[1] - 1.45 * rad, e_[0] + 1.9 * rad, e_[1] + 1.45 * rad))
    nose_ = []
    for o in _model_objects():
        if o.get("mk_headof") and o.name.endswith("_Nose") and o.name in _S["pins"]:
            P, e_ = _world_pts(o, dg), _S["pins"][o.name]
            a_, b_ = 0.5 * float(np.ptp(P[:, ax])), 0.5 * float(np.ptp(P[:, up]))
            nose_.append((e_[0] - 1.25 * a_, e_[1] - 1.75 * b_, e_[0] + 1.25 * a_, e_[1] + 1.25 * b_))
    if out or eyes_ or nose_:
        r["hide"], r["hide_eyes"], r["hide_nose"] = out, eyes_, nose_
        for w_ in (0, 1, 2):
            if (f"mk_photo_w{w_}" if w_ else "mk_photo") in bpy.data.images:
                _photo_image(r, w_)
    if n_small:
        _S["notes"].append(f"{n_small} small modelled parts were erased from the photo colours under them, so that they are not seen twice. Put them exactly where the photo has them.")


# --------------------------------------------------------------------------
# living things: bodies, fur, eyes
# --------------------------------------------------------------------------


def limb(*pts, pair=False, wide=1.0, blend=None):
    """For body(): a rounded limb through (x, y, z, radius) points: legs, necks, spines, muzzles, tails, fingers.
    pair=True adds the mirrored one. wide=1.3 makes it 30 % wider than deep (in x)."""
    if any(isinstance(p, str) for p in pts):
        raise TypeError("limb() is a shape for body(), not an object of its own: body(name, [limb((x,y,z,r), (x,y,z,r))], mat)")
    P = np.array([[float(c) for c in p] for p in pts])
    if P.ndim != 2 or P.shape[1] != 4:
        raise ValueError("limb points are (x, y, z, radius)")
    return dict(kind="limb", P=P, pair=pair, wide=float(wide), blend=blend, neg=False)


def blob(center, size, rot=(0, 0, 0), pair=False, blend=None):
    """For body(): an egg shape with full sizes (x, y, z). Skull, cheeks, chest, haunches, paws, brow, belly."""
    if isinstance(center, str):
        raise TypeError("blob() is a shape for body(), not an object of its own: body(name, [blob(center, size)], mat). A single egg is ball(name, size, at, mat)")
    return dict(kind="blob", c=np.array(_v3(center)), s=np.array(_v3(size)) / 2, R=np.array(Euler([math.radians(a) for a in rot]).to_matrix()), pair=pair, blend=blend, neg=False)


def carve(shape, blend=None):
    """For body(): removes this limb or blob instead of adding it. Eye sockets, mouth line, ear hollows."""
    return dict(shape, neg=True, blend=blend if blend is not None else shape["blend"])


def body(name, shapes, mat=None, blend=None, detail=None):
    """One smooth living body from overlapping limb(), blob() and carve() shapes that flow into each other like muscles under skin.
    blend = how far joins flow together (metres, default 5 % of the size; each shape can have its own). detail = smallest feature (default 1/170 of the size).
    Shapes are added in order. Everything that belongs to one skin goes into ONE body call."""
    todo = []
    for q in shapes:
        todo.append(q)
        if q["pair"]:
            w = dict(q)
            if q["kind"] == "limb":
                w["P"] = q["P"] * (-1, 1, 1, 1)
            else:
                F = np.diag((-1.0, 1.0, 1.0))
                w["c"], w["R"] = q["c"] * (-1, 1, 1), F @ q["R"] @ F
            todo.append(w)
    boxes = []
    for q in todo:
        if q["kind"] == "limb":
            r = q["P"][:, 3:4] * (max(q["wide"], 1), 1, 1)
            boxes.append(((q["P"][:, :3] - r).min(0), (q["P"][:, :3] + r).max(0)))
        else:
            e = np.sqrt(((q["R"] * q["s"]) ** 2).sum(1))
            boxes.append((q["c"] - e, q["c"] + e))
    pos = [b for b, q in zip(boxes, todo) if not q["neg"]]
    lo, hi = np.min([b[0] for b in pos], 0), np.max([b[1] for b in pos], 0)
    size = float((hi - lo).max())
    k0 = 0.05 * size if blend is None else float(blend)
    vx = float(detail) if detail else size / 170
    vx = max(vx, (float(np.prod(hi - lo + 0.1 * size)) / 14e6) ** (1 / 3))
    lo, hi = lo - 0.6 * k0 - 4 * vx, hi + 0.6 * k0 + 4 * vx
    n = np.ceil((hi - lo) / vx).astype(int) + 1
    F = np.full(tuple(n), 1e3, dtype=np.float32)
    ax = [lo[i] + np.arange(n[i]) * vx for i in range(3)]
    for q, (b0, b1) in zip(todo, boxes):
        k = max(k0 if q["blend"] is None else float(q["blend"]), 1.5 * vx)
        i0 = np.clip(np.floor((b0 - k - 3 * vx - lo) / vx).astype(int), 0, n)
        i1 = np.clip(np.ceil((b1 + k + 3 * vx - lo) / vx).astype(int) + 1, 0, n)
        if (i1 <= i0).any():
            continue
        sl = tuple(slice(a, b) for a, b in zip(i0, i1))
        X, Y, Z = (ax[i][sl[i]].astype(np.float32).reshape([-1 if j == i else 1 for j in range(3)]) for i in range(3))
        if q["kind"] == "blob":
            d = [X - q["c"][0], Y - q["c"][1], Z - q["c"][2]]
            L = [d[0] * q["R"][0, i] + d[1] * q["R"][1, i] + d[2] * q["R"][2, i] for i in range(3)]
            s = q["s"]
            a = np.sqrt((L[0] / s[0]) ** 2 + (L[1] / s[1]) ** 2 + (L[2] / s[2]) ** 2)
            b = np.sqrt((L[0] / s[0] ** 2) ** 2 + (L[1] / s[1] ** 2) ** 2 + (L[2] / s[2] ** 2) ** 2)
            D = np.where(b > 1e-6, a * (a - 1) / np.maximum(b, 1e-6), -float(s.min()))
        else:
            P = q["P"]
            if len(P) > 2:
                P = _catmull(P, 7 * (len(P) - 1) + 1, False)[0]
            wd, cx = q["wide"], float(P[:, 0].mean())
            Xw, Pw = (X - cx) / wd + cx, P.copy()
            Pw[:, 0] = (P[:, 0] - cx) / wd + cx
            D = None
            for u, v in zip(Pw[:-1], Pw[1:]):
                e = v[:3] - u[:3]
                t = np.clip(((Xw - u[0]) * e[0] + (Y - u[1]) * e[1] + (Z - u[2]) * e[2]) / max(float(e @ e), 1e-12), 0, 1)
                s = np.sqrt((Xw - u[0] - t * e[0]) ** 2 + (Y - u[1] - t * e[1]) ** 2 + (Z - u[2] - t * e[2]) ** 2) - (u[3] + t * (v[3] - u[3]))
                D = s if D is None else np.minimum(D, s)
        A = F[sl]
        if q["neg"]:
            A, D = -A, D
        h = np.maximum(k - np.abs(A - D), 0) / k
        S = np.minimum(A, D) - h * h * k * 0.25
        F[sl] = -S if q["neg"] else S
    import openvdb
    g = openvdb.FloatGrid(3 * vx)
    g.copyFromArray(np.clip(F, -3 * vx, 3 * vx))
    v, f = g.convertToQuads(0.0)
    if not len(v):
        raise ValueError(f"body {name}: nothing left. Check the radii and carve() shapes")
    v = np.asarray(v, float) * vx + lo
    return _finish(name, v.tolist(), np.asarray(f).tolist(), (0, 0, 0), (0, 0, 0), "origin", mat, 0, angle=180)


def _field(v, P, dim):
    """A value per point: constant, or blended between [(point, value), ...] control points."""
    if dim == 1 and not hasattr(v, "__len__"):
        return np.full(len(P), float(v), np.float32)
    if dim == 3 and not hasattr(v[0], "__len__"):
        return np.tile(np.array(_v3(v), np.float32), (len(P), 1))
    C = np.array([_v3(c) for c, _ in v], np.float32)
    V = np.array([w for _, w in v], np.float32).reshape(len(C), dim)
    d = np.stack([((P - c) ** 2).sum(1) for c in C], 1) + 1e-10
    w = 1.0 / d ** 1.6
    w /= w.sum(1, keepdims=True)
    q = w @ V
    return q[:, 0] if dim == 1 else q


def fur(on, length=None, mat=None, comb=(0, 0.15, -1), lie=0.7, clump=0.45, mess=0.12, count=None, width=None, bare=(), avoid=(), seed=1, name=None):
    """Real hair strands on finished parts. Do this last, when the body under it is right: fur does not hide a wrong shape.
    Skins made by head() know their own hair: fur("Head_Skin"), fur("Head_Ear*") need nothing else (length = a number then scales it, 1.3 = 30 % longer).
    length = metres, or [((x,y,z), length), ...]: control points on the body, blended in between (face 0.006, legs 0.008, back 0.03, neck ruff 0.05, tail 0.07).
    comb = direction the hair points to, or [((x,y,z), (dx,dy,dz)), ...]. lie = 0 stands up, 1 lies flat. clump = locks 0..1, mess = disorder 0..1.
    mat = a "fur" material (default: the one on the body); its fade and photo colours are used for every strand.
    bare = [((x,y,z), radius), ...] areas without hair. avoid = parts the hair must not cover (eyes, nose, claws)."""
    objs = [o for o in _objs(on) if o.type == "MESH" and not o.get("mk_nofur")]
    own_ = [o for o in objs if o.get("mk_hair")]
    if own_ and (length is None or (not hasattr(length, "__len__") and length > 0.3)):
        k_, made = float(length or 1.0), []
        for o in own_:
            q = json.loads(o["mk_hair"])
            L_ = q["length"] * k_ if not hasattr(q["length"], "__len__") else [(p, v * k_) for p, v in q["length"]]
            _S["own_hair"] = 1
            made.append(fur(o, L_, mat, q["comb"], 0.80, min(clump, 0.35), mess, count, width, list(q["bare"]) + list(bare), avoid or [x.name for x in bpy.data.objects if x.get("mk_rigid")], seed))
        _S["own_hair"] = 0
        for o in own_:
            if o.get("mk_tuft"):
                made.append(_ear_tuft(o, float(o["mk_tuft"]) * min(1.3, k_)))
        rest = [o for o in objs if o not in own_]
        return made + ([fur(rest, 0.03 if length is None else length, mat, comb, lie, clump, mess, count, width, bare, avoid, seed, name)] if rest else [])
    if not _S.get("own_hair") and any(json.loads(o["mk_hair"]).get("bare") for o in own_):
        _S["notes"].append(f"fur: {own_[0].name} has its own hair, which looked better than every hand-made list so far. Use fur({own_[0].name!r}) without length, comb and bare; for longer cheeks head(..., ruff=1.5).")
    length = 0.03 if length is None else length
    if not objs:
        raise ValueError(f"fur: no parts match {on!r}")
    for o in objs:
        if _S["ref"] and _S["ref"]["mask"] is not None and "mk_fill" not in o.data.attributes and any(s_.material and s_.material.get("mk_warm") for s_ in o.material_slots):
            _fill_alone(o)
    V, Nn, T, F, own, base, Hd, Fc = [], [], [], [], [], 0, [], []
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    mine = {o.get("mk_part") for o in objs}
    for x in bpy.context.scene.objects:  # the animal is shown together with its fur, eyes included
        if x.get("mk_ctx") and x.get("mk_part") in mine:
            del x["mk_ctx"]
    for o in objs:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        n = len(me.vertices)
        co, no = np.empty(n * 3, np.float32), np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", co)
        me.vertex_normals.foreach_get("vector", no)
        me.calc_loop_triangles()
        tri = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tri)
        if o.get("mk_barein"):  # the hollow side of an ear stays skin
            mi = np.empty(len(me.loop_triangles), np.int32)
            me.loop_triangles.foreach_get("material_index", mi)
            tri = tri.reshape(-1, 3)[mi == 0].ravel()
        t = np.zeros(n, np.float32)
        at = me.attributes.get("mk_t")
        if at and at.domain == "POINT":
            at.data.foreach_get("value", t)
        hd = np.zeros(n, np.float32)
        at = me.attributes.get("mk_hidden")
        if at and at.domain == "POINT":
            at.data.foreach_get("value", hd)
        Hd.append(hd)
        fc = np.zeros((n, 5), np.float32)
        at, aw = me.attributes.get("mk_fill"), me.attributes.get("mk_fillw")
        if at and aw and at.domain == "POINT":
            q, q1 = np.empty(n * 4, np.float32), np.empty(n, np.float32)
            at.data.foreach_get("color", q)
            aw.data.foreach_get("value", q1)
            fc[:, :4], fc[:, 4] = q.reshape(-1, 4), q1
        Fc.append(fc)
        mw = np.array(o.matrix_world)
        V.append(co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])
        q = no.reshape(-1, 3) @ np.linalg.inv(mw[:3, :3])
        Nn.append(q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12))
        T.append(t)
        F.append(tri.reshape(-1, 3) + base)
        base += n
        ev.to_mesh_clear()
    V, Nn, T, F, Hd = np.concatenate(V), np.concatenate(Nn), np.concatenate(T), np.concatenate(F), np.concatenate(Hd)
    Fc = np.concatenate(Fc)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    ar = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    rng = np.random.default_rng(seed)
    probe = _field(length, (a + b + c) / 3, 1)
    mean = float((probe * ar).sum() / ar.sum())
    if mean <= 0:
        raise ValueError("fur: length must be above 0")
    # short hair needs more strands per area than long hair
    dens = ar * np.clip((mean / np.maximum(probe, 0.12 * mean)), 0.5, 4.0) * (probe > 1e-6)
    fat = 1.0
    if count is None:
        rf_ = _S["ref"]
        size_ = max(rf_["size"]) if rf_ else float((V.max(0) - V.min(0)).max())
        gap_ = max(0.040 * mean, 0.0009 * size_)  # closer than this no picture can show
        want_ = float(dens.sum()) / gap_ ** 2
        used_ = sum(len(x.data.curves) for x in bpy.context.scene.objects if x.get("mk_fur") and x.name != (name or objs[0].name + "_Fur"))
        furry_ = sum(p_.area for x in _model_objects() if x.type == "MESH" and x not in objs and not x.get("mk_nofur") and not x.get("mk_ctx") and any(s_.material and '"kind": "fur"' in s_.material.get("mk_args", "") for s_ in x.material_slots) for p_ in x.data.polygons)
        share_ = 1500000 * max(0.02, float(ar.sum()) / max(1e-9, float(ar.sum()) + furry_))
        count = int(np.clip(want_, 4000, max(24000, min(260000, share_, 2000000 - used_))))
        fat = float(np.clip(gap_ / (0.040 * mean) * math.sqrt(max(1.0, want_ / count)), 1.0, 2.2))
    count = int(min(count, 400000))
    pick = rng.choice(len(F), count, p=dens / dens.sum())
    u, w = rng.random(count), rng.random(count)
    fl = u + w > 1
    u[fl], w[fl] = 1 - u[fl], 1 - w[fl]
    W = np.stack([1 - u - w, u, w], 1).astype(np.float32)
    mixv = lambda A: (A[F[pick]] * (W[..., None] if A.ndim == 2 else W)).sum(1)
    root, nor, tt, hd = mixv(V), mixv(Nn), mixv(T), np.concatenate([mixv(Hd)[:, None], mixv(Fc)], 1)
    nor /= np.linalg.norm(nor, axis=1, keepdims=True) + 1e-12
    ln = _field(length, root, 1) * rng.uniform(0.62, 1.12, count)
    ok = ln > 1e-5
    for p, r in bare:
        ok &= ((root - np.array(_v3(p))) ** 2).sum(1) > (r * rng.uniform(0.85, 1.15, count)) ** 2
    root, nor, tt, hd, ln = root[ok], nor[ok], tt[ok], hd[ok], ln[ok].astype(np.float32)
    whole = max(_S["ref"]["size"]) if _S["ref"] else float((V.max(0) - V.min(0)).max())
    n, K = len(root), 10 if mean > 0.055 * whole else 7
    cd = _field(comb, root, 3)
    tan = cd - nor * (cd * nor).sum(1, keepdims=True)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
    jit = rng.normal(0, 1, (n, 3)).astype(np.float32)
    # neighbouring strands share a drift, so locks form instead of static
    big = np.stack([np.sin(root @ np.array(k) / max(mean, 1e-4) * 0.9 + s) for k, s in (((1.3, .7, .4), 0), ((-.6, 1.1, .8), 2), ((.5, -.9, 1.2), 4))], 1)
    way = tan + 0.35 * mess * 3 * big * 0.4 + jit * mess * 0.55
    way /= np.linalg.norm(way, axis=1, keepdims=True) + 1e-9
    P = np.empty((n, K, 3), np.float32)
    P[:, 0] = root - nor * (0.03 * ln)[:, None]
    for j in range(1, K):
        s = j / (K - 1)
        la = min(0.94, lie * (0.55 + 0.6 * s))
        d = nor * (1 - la) + way * la
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        P[:, j] = P[:, j - 1] + d * (ln / (K - 1))[:, None]
    if clump > 0:
        from mathutils.kdtree import KDTree
        ng = max(1, n // 38)
        gi = rng.choice(n, ng, replace=False)
        kd = KDTree(ng)
        for i, g in enumerate(gi):
            kd.insert(root[g], i)
        kd.balance()
        near = gi[np.fromiter((kd.find(p)[1] for p in root.tolist()), np.int64, n)]
        far = np.linalg.norm(root - root[near], axis=1)
        pull = clump * np.clip(1.6 - far / (0.35 * mean + 1e-9), 0, 1) * rng.uniform(0.5, 1.0, n)
        for j in range(1, K):
            s = (j / (K - 1)) ** 1.4
            P[:, j] += (P[near, j] - P[:, j]) * (pull * s)[:, None]
    wave = ln * 0.050 * np.clip((ln / whole - 0.03) / 0.05, 0, 1)
    if K > 7:  # straight strands look like straw: every lock swings a little
        lock = near if clump > 0 else np.arange(n)
        ph, fr = rng.uniform(0, 6.283, n)[lock] + rng.normal(0, 0.4, n), rng.uniform(0.7, 1.5, n)[lock]
        sd = np.cross(nor, way)
        sd /= np.linalg.norm(sd, axis=1, keepdims=True) + 1e-9
        for j in range(1, K):
            s = j / (K - 1)
            P[:, j] += (sd * (wave * s * np.sin(6.283 * fr * s + ph))[:, None]).astype(np.float32)
    ok = np.ones(n, bool)
    for o in [x for x in _objs(avoid) if x.type == "MESH" and x not in objs] if avoid else []:
        me = _eval_mesh(o)
        me.transform(o.matrix_world)
        bm = bmesh.new()
        bm.from_mesh(me)
        bpy.data.meshes.remove(me)
        tree = BVHTree.FromBMesh(bm)
        bm.free()
        bb = bounds(o)
        mg = 0.16 * max(bb["size"])
        lo_, hi_ = np.array(bb["min"]) - mg, np.array(bb["max"]) + mg
        for j in range(0, K):
            q = np.where(ok & (P[:, j] > lo_).all(1) & (P[:, j] < hi_).all(1))[0]
            for i in q.tolist():
                h, nn, _, dd = tree.find_nearest(Vector(P[i, j]))
                if h is not None and (dd < (mg if j > 1 else 0.38 * mg) or (Vector(P[i, j]) - h).dot(nn) < 0):
                    ok[i] = False
    if _S["spec"] and _S["spec"]["ground"]:
        P[..., 2] = np.maximum(P[..., 2], np.minimum(root[:, 2:3], 0.0008))
    P, root, nor, tt, hd, ln = P[ok], root[ok], nor[ok], tt[ok], hd[ok], ln[ok]
    n = len(P)
    nm = name or objs[0].name + "_Fur"
    old = bpy.data.objects.get(nm)
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    cu = bpy.data.hair_curves.new(nm)
    cu.add_curves([K] * n)
    cu.position_data.foreach_set("vector", P.ravel())
    rad = width / 2 if width else float(np.clip(0.0040 * mean * fat, 0.00003, 0.0006))
    prof = np.array([0.8, 1.0, 1.0, 0.92, 0.75, 0.48, 0.1], np.float32) * rad
    prof = np.interp(np.linspace(0, 1, K), np.linspace(0, 1, 7), prof).astype(np.float32)
    rr = prof[None, :] * np.clip((ln / mean) ** 0.4, 0.55, 1.3)[:, None]
    cu.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", rr.astype(np.float32).ravel())
    # each stretch of a hair has the colour of the spot it lies on: patterns stay crisp
    cu.attributes.new("mk_p", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", (0.2 * root[:, None] + 0.8 * P).astype(np.float32).ravel())
    cu.attributes.new("mk_n", "FLOAT_VECTOR", "CURVE").data.foreach_set("vector", nor.astype(np.float32).ravel())
    cu.attributes.new("mk_hidden", "FLOAT", "CURVE").data.foreach_set("value", hd[:, 0].astype(np.float32).ravel())
    cu.attributes.new("mk_fill", "FLOAT_COLOR", "CURVE").data.foreach_set("color", hd[:, 1:5].astype(np.float32).ravel())
    cu.attributes.new("mk_fillw", "FLOAT", "CURVE").data.foreach_set("value", hd[:, 5].astype(np.float32).ravel())
    cu.attributes.new("mk_t", "FLOAT", "CURVE").data.foreach_set("value", tt.astype(np.float32).ravel())
    o = bpy.data.objects.new(nm, cu)
    o["mk"], o["mk_part"], o["mk_fur"], o["mk_furof"] = 1, _S["part"] or "", 1, objs[0].name
    _link(o)
    src = mat or next((s.material.name for x in objs for s in x.material_slots if s.material), None)
    src = src if isinstance(src, str) else getattr(src, "name", None)
    if src is None or src not in bpy.data.materials:
        raise KeyError(f"fur: no material {src!r}")
    ar_ = json.loads(bpy.data.materials[src].get("mk_args", "{}"))
    ar_["kind"] = "fur"
    cu.materials.append(globals()["mat"](src + "_hair", _hair=True, **ar_))
    return o


def _ear_tuft(o, amount=1.0, seed=5):
    """Long pale hairs that grow from both rims of an ear across its hollow. o comes from ear()."""
    n, R = 26, 40
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = _eval_mesh(o)
    m_ = len(me.vertices)
    co = np.empty(m_ * 3, np.float32)
    me.vertices.foreach_get("co", co)

    def attr(nm, k, key, d):
        a_, v_ = me.attributes.get(nm), np.full(m_ * k, d, np.float32)
        if a_ and a_.domain == "POINT":
            a_.data.foreach_get(key, v_)
        return v_.reshape(m_, k)

    hid, fil, fw = attr("mk_hidden", 1, "value", 0), attr("mk_fill", 4, "color", 0), attr("mk_fillw", 1, "value", 0)
    bpy.data.meshes.remove(me)
    if m_ < R * 2 * n:
        return None
    mw = np.array(o.matrix_world, float)
    V = (co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])[:R * 2 * n].reshape(R, 2 * n, 3)[:, n:]  # the hollow side, rim to rim
    idx = (np.arange(R * 2 * n).reshape(R, 2 * n)[:, n:])
    H = float(np.linalg.norm(V[-1].mean(0) - V[0].mean(0)))
    at = lambda s, k: V[np.clip((s * (R - 1)).astype(int), 0, R - 1), np.clip((k * (n - 1)).astype(int), 0, n - 1)]
    rng = np.random.default_rng(seed)
    c = int(1500 * amount)
    side = rng.random(c) < 0.5
    s = 0.03 + 0.62 * rng.random(c) ** 1.25
    k0 = 0.02 + 0.16 * rng.random(c) ** 1.5
    ln = H * amount * (0.40 - 0.28 * s) * rng.uniform(0.6, 1.15, c)
    k = np.where(side, k0, 1 - k0)
    A = at(s, k)
    open_ = 0.5 * (V[:, 0] + V[:, -1]) - V[:, n // 2]  # from the bottom of the hollow to its mouth
    mouth = open_[np.clip((s * (R - 1)).astype(int), 0, R - 1)]
    mouth = mouth / (np.linalg.norm(mouth, axis=1, keepdims=True) + 1e-12)
    up = at(np.minimum(s + 0.25, 1.0), k) - A
    up /= np.linalg.norm(up, axis=1, keepdims=True) + 1e-12
    over = at(s, 1 - k) - A
    over /= np.linalg.norm(over, axis=1, keepdims=True) + 1e-12
    jit = rng.normal(0, 0.10, (c, 3))
    d0 = 0.55 * up + 0.30 * over + 0.45 * mouth + jit
    d1 = 0.75 * up + 0.62 * over - 0.05 * mouth + jit
    d0, d1 = (d / np.linalg.norm(d, axis=1, keepdims=True) for d in (d0, d1))
    K = 7
    P = np.empty((c, K, 3), np.float32)
    P[:, 0] = A
    for j in range(1, K):
        t = j / (K - 1)
        d = d0 * (1 - t) + d1 * t
        P[:, j] = P[:, j - 1] + d / np.linalg.norm(d, axis=1, keepdims=True) * (ln / (K - 1))[:, None]
    nm = o.name + "_Tuft"
    if nm in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[nm], do_unlink=True)
    cu = bpy.data.hair_curves.new(nm)
    cu.add_curves([K] * c)
    cu.position_data.foreach_set("vector", P.ravel())
    rad = float(np.clip(0.0011 * H, 0.00004, 0.0003))
    prof = np.array([0.8, 1.0, 1.0, 0.9, 0.7, 0.45, 0.1], np.float32) * rad
    vi = idx[np.clip((s * (R - 1)).astype(int), 0, R - 1), np.clip((k * (n - 1)).astype(int), 0, n - 1)]
    root = np.repeat((0.55 * A + 0.45 * at(s, np.full(c, 0.5)))[:, None], K, 1)
    for a_, ty, dom, key, val in (("radius", "FLOAT", "POINT", "value", np.tile(prof, c)), ("mk_p", "FLOAT_VECTOR", "POINT", "vector", root), ("mk_n", "FLOAT_VECTOR", "CURVE", "vector", mouth),
                                  ("mk_hidden", "FLOAT", "CURVE", "value", hid[vi]), ("mk_fill", "FLOAT_COLOR", "CURVE", "color", fil[vi]), ("mk_fillw", "FLOAT", "CURVE", "value", fw[vi]),
                                  ("mk_t", "FLOAT", "CURVE", "value", s)):
        (cu.attributes.get(a_) or cu.attributes.new(a_, ty, dom)).data.foreach_set(key, np.asarray(val, np.float32).ravel())
    h = bpy.data.objects.new(nm, cu)
    h["mk"], h["mk_part"], h["mk_fur"] = 1, _S["part"] or "", 1
    _link(h)
    src = o.material_slots[-1].material
    ar_ = json.loads(src.get("mk_args", "{}"))
    ar_["kind"] = "fur"
    c_ = np.array(_rgb(ar_.get("color") or "#CDB79A"))
    pale = 0.45 * c_ + 0.55 * np.array(_rgb("#E9DDC8"))
    ar_["color"], ar_["fade"] = _hexof(_to_srgb(pale)), None
    cu.materials.append(globals()["mat"](o.name + "_tufthair", _hair=True, **ar_))
    return h


def eye(name, r, at, look=(0, -1, 0), iris="#A8651E", pupil="round", pupil_size=0.45, iris_size=0.80, white="#E9E2D6", lid=None, open=0.62, tilt=0, pair=False, skin=None):
    """A wet, living eyeball: iris with fibres and a dark outer ring, deep pupil, mirror-like cornea, and eyelids with an almond opening.
    r = radius of the ball. look = direction it looks. pupil = "round", "oval" (fox by day), "slit" (cat) or "bar" (goat). iris_size 0.8 = animal (hardly any white), 0.5 = human.
    lid = material of the eyelids (dark skin), skin = material of their outer side when it differs from the wet rim (the coat). open = 0.3 sleepy .. 1 wide open. tilt = degrees, positive lifts the outer corner.
    pair=True: at is the LEFT eye (x < 0) and the right one is mirrored; names get _L and _R."""
    if pair:
        at, look = _v3(at), _v3(look)
        return [eye(name + "_L", r, (-abs(at[0]), at[1], at[2]), (-abs(look[0]), look[1], look[2]), iris, pupil, pupil_size, iris_size, white, lid, open, tilt, False, skin),
                eye(name + "_R", r, (abs(at[0]), at[1], at[2]), (abs(look[0]), look[1], look[2]), iris, pupil, pupil_size, iris_size, white, lid, open, tilt, False, skin)]
    at = Vector(_v3(at))
    d = Vector(_v3(look)).normalized()
    left = at.x < 0
    q = d.to_track_quat("-Y", "Z")
    M = Matrix.Translation(at) @ q.to_matrix().to_4x4() @ Matrix.Rotation(math.radians(tilt if left else -tilt), 4, "Y")
    o = ball(name, (2 * r, 2 * r, 2 * r), (0, 0, 0), n=64)
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.node_tree.nodes.clear()
    g = _N(m)
    out = g.new("ShaderNodeOutputMaterial")
    co = g.new("ShaderNodeVectorMath", {0: g.new("ShaderNodeTexCoord").outputs["Object"], "Scale": 1 / r}, operation="SCALE").outputs[0]
    s = g.new("ShaderNodeSeparateXYZ", {0: co}).outputs
    x, z = s[0], s[2]
    rad = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", x, x), g.math("MULTIPLY", z, z)))
    if pupil == "round":
        pr = rad
    elif pupil == "oval":
        pr = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", g.math("MULTIPLY", x, x), 2.7), g.math("MULTIPLY", z, z)))
    else:
        a, b = (x, z) if pupil == "slit" else (z, x)
        # an upright lens: pupil_size sets how far it is open, its height hardly changes
        a, b = g.math("MULTIPLY", a, 2.4), g.math("MULTIPLY", b, float(pupil_size) / min(0.92, 0.55 + 0.5 * float(pupil_size)))
        pr = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", a, a), g.math("MULTIPLY", b, b)))
    ang = g.math("ARCTAN2", z, x)
    fib = g.new("ShaderNodeTexNoise", {"Vector": g.new("ShaderNodeCombineXYZ", {0: g.math("COSINE", ang), 1: g.math("SINE", ang), 2: g.math("MULTIPLY", rad, 0.25)}).outputs[0], "Scale": 9.0, "Detail": 4.0}).outputs[0]
    c = _rgb(iris)
    ri, rp = float(iris_size), float(iris_size) * float(pupil_size)
    base = g.ramp(g.math("DIVIDE", rad, ri), [(0.25, _shades(c, 1.15)), (0.62, _shades(c, 0.9)), (0.86, _shades(c, 0.5)), (0.99, _shades(c, 0.06))])
    base = g.mixc(g.remap(fib, 0.0, 0.75, 0.42, 0.68), base, _shades(c, 0.30))
    base = g.mixc(g.remap(rad, 0.0, 1.0, ri * 0.97, ri * 1.05), base, _rgb(white))
    base = g.mixc(g.remap(pr, 1.0, 0.0, rp * 0.93, rp * 1.04), base, (0.002, 0.002, 0.002))
    base = g.new("ShaderNodeVectorMath", {0: base, "Scale": g.remap(z, 1.0, 0.42, 0.05, 0.62)}, operation="SCALE").outputs[0]
    front = g.remap(s[1], 1.0, 0.0, -0.05, 0.05)
    base = g.mixc(front, (0.05, 0.03, 0.025), base)
    b = g.new("ShaderNodeBsdfPrincipled", {"Base Color": base, "Roughness": 0.32, "Coat Weight": 0.55, "Coat Roughness": 0.015, "Coat IOR": 1.45, "Specular IOR Level": 0.0})
    g.t.links.new(b.outputs[0], out.inputs[0])
    m["mk_args"] = json.dumps(dict(kind="eye"))
    m.diffuse_color = c + (1,)
    o.data.materials.clear()
    o.data.materials.append(m)
    o.matrix_world = M
    made = [o]
    if lid:
        for up in (1, -1):
            cols, rows = 41, 12
            v = []
            gap = math.radians(62) * open * (1.0 if up > 0 else 0.72)
            for j in range(rows):
                for i in range(cols):
                    u = -1 + 2 * i / (cols - 1)
                    az = math.radians(88) * u
                    # almond: the opening closes towards both corners, a little sooner on the inner side
                    e0 = gap * max(0.0, 1 - abs(u / 0.70) ** 2.2) ** 0.8
                    if j < 4:  # rounded, thick rim
                        w = j / 3 * math.pi / 2
                        el, rr = e0 + math.radians(5) * (1 - math.cos(w)), r * (1.005 + 0.045 * math.sin(w))
                    else:
                        t = (j - 3) / (rows - 4)
                        el, rr = e0 + math.radians(5) + (math.radians(97) - e0) * t, r * (1.05 + 0.03 * math.sin(math.pi * min(1.0, 2.2 * t)) - 0.06 * t ** 2)
                    el *= up
                    v.append((rr * math.sin(az) * math.cos(el), -rr * math.cos(az) * math.cos(el), rr * math.sin(el)))
            f = _ring_faces(rows, cols)
            f = [q_ for q_ in f if max(abs((a % cols) - (b_ % cols)) for a, b_ in zip(q_, q_[1:])) <= 1 and abs((q_[0] % cols) - (q_[-1] % cols)) <= 1]
            e = _finish(name + ("_LidTop" if up > 0 else "_LidLow"), v, f, (0, 0, 0), (0, 0, 0), "origin", lid, 0, angle=180)
            if skin:
                e.data.materials.append(bpy.data.materials[skin if isinstance(skin, str) else skin.name])
                for p in e.data.polygons:
                    if min(p.vertices) >= 4 * cols:
                        p.material_index = 1
            e.matrix_world = M
            made.append(e)
    for e in made:
        e["mk_rigid"] = name
    bpy.context.view_layer.update()
    return made


def ear(name, base, tip, width, mat=None, cup=0.45, thick=None, face=(0, -1, 0), point=1.7, pair=False, inner=None):
    """A real ear: a thin cupped shell, open towards `face`, wide at the base and closing to a tip. Animals, bats, masks, also petals and shells.
    base = middle of its root (sink it into the head), tip = end point, width = widest part. cup = 0 flat .. 0.9 deep funnel. point = 1.3 slim and pointed (fox) .. 3 round (bear).
    inner = material of the hollow side (pale or pink skin). pair=True: give the LEFT one (x < 0), the right one is mirrored; names get _L and _R."""
    b, t = np.array(_v3(base)), np.array(_v3(tip))
    if pair:
        F = np.array((-1.0, 1, 1))
        b, t, fc = b * (-1 if b[0] > 0 else 1, 1, 1), t * (-1 if b[0] > 0 else 1, 1, 1), np.array(_v3(face)) * (-1 if b[0] > 0 else 1, 1, 1)
        return [ear(name + "_L", b, t, width, mat, cup, thick, fc, point, False, inner), ear(name + "_R", b * F, t * F, width, mat, cup, thick, fc * F, point, False, inner)]
    up = t - b
    H = float(np.linalg.norm(up))
    up /= H
    fw = np.array(_v3(face))
    fw = fw - up * (fw @ up)
    fw /= np.linalg.norm(fw) + 1e-12
    sd = np.cross(up, fw)
    th = thick or 0.045 * width
    rings, n = [], 26
    for s in np.linspace(0, 1, 40):
        w = width / 2 * max(1e-3, (0.80 + 0.55 * s - 0.35 * s * s) * (1 - s ** point) ** 0.72)
        half = math.radians(18 + 95 * cup * (1 - 0.35 * s))
        R = w / math.sin(min(half, math.pi / 2)) if half < math.pi / 2 else w
        k = max(0.12, (1 - s ** 6)) * th
        a = np.linspace(-half, half, n)
        lean = -0.10 * H * s * (1 - s)
        c = b + up * H * s + fw * (R * math.cos(half) + lean)
        out = [c + sd * (R * math.sin(q)) - fw * (R * math.cos(q)) for q in a]
        inn = [c + sd * ((R - k) * math.sin(q)) - fw * ((R - k) * math.cos(q)) for q in a[::-1]]
        rings.append([tuple(p) for p in out + inn])
    o = skin(name, rings, mat, angle=80)
    if inner:
        q = bpy.data.materials.get(inner if isinstance(inner, str) else inner.name)
        if q is None:
            raise KeyError(f"ear: no material {inner!r}")
        o.data.materials.append(q)
        for p in o.data.polygons:
            if len(p.vertices) == 4 and all(v % (2 * n) >= n for v in p.vertices):
                p.material_index = len(o.data.materials) - 1
        o["mk_barein"] = 1
    return o


# --------------------------------------------------------------------------
# instruments: optics, knurling
# --------------------------------------------------------------------------


def _glass(name, film=0.0, tint="#FFFFFF"):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.node_tree.nodes.clear()
    g = _N(m)
    out = g.new("ShaderNodeOutputMaterial")
    b = g.new("ShaderNodeBsdfPrincipled", {"Base Color": _rgb(tint) + (1,), "Roughness": 0.0, "Transmission Weight": 1.0, "IOR": 1.52})
    if film:
        for k, v in (("Thin Film Thickness", film), ("Thin Film IOR", 1.7)):
            if k in b.inputs:
                b.inputs[k].default_value = v
    g.t.links.new(b.outputs[0], out.inputs[0])
    out.target = "CYCLES"
    ev = g.new("ShaderNodeOutputMaterial")
    ev.target = "EEVEE"
    cl = {309.0: (0.45, 0.30, 0.75), 260.0: (0.85, 0.55, 0.25), 234.0: (0.35, 0.70, 0.45), 198.0: (0.35, 0.50, 0.85)}.get(film, (0.8, 0.8, 0.8))
    fr = g.new("ShaderNodeLayerWeight", {0: 0.25}).outputs[1]
    mx = g.new("ShaderNodeMixShader", {0: g.remap(fr, 0.10, 0.65, 0.0, 1.0), 1: g.new("ShaderNodeBsdfTransparent", {0: (0.86, 0.84, 0.90, 1)}).outputs[0],
                                       2: g.new("ShaderNodeBsdfAnisotropic", {0: tuple(0.22 * c_ for c_ in cl) + (1,), 1: 0.06}).outputs[0]})
    g.t.links.new(mx.outputs[0], ev.inputs[0])
    m.surface_render_method = "DITHERED"
    m["mk_args"] = json.dumps(dict(kind="glass"))
    return m


def window(name, w, h, at, mat, face="front", r=None, frame=None, proud=None, tint="#121417", bulge=0.09):
    """A small framed glass window: viewfinder and rangefinder windows, gauges, displays, lamps, watch faces. Needs no hole in the body.
    w, h = outer size of the frame, at = centre of it ON the surface, mat = material of the frame. face = front, back, left, right, top, bottom.
    r = corner radius, frame = width of the frame, proud = how far it stands out. tint = colour of the dark behind the glass. The pane is slightly domed, so it shows a soft lamp streak, not a white card."""
    m_ = {"front": ((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)), "back": ((-1, 0, 0, 0), (0, 0, 1, 0), (0, 1, 0, 0), (0, 0, 0, 1)),
          "right": ((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)), "left": ((0, 0, -1, 0), (-1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)),
          "top": ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), "bottom": ((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1))}
    if face not in m_:
        raise ValueError(f"window face must be one of {list(m_)}")
    X = Matrix(m_[face])
    q = min(w, h)
    fr = 0.10 * q if frame is None else float(frame)
    pr = 0.10 * q if proud is None else float(proud)
    r = 0.16 * q if r is None else float(r)
    if 2 * fr >= 0.8 * q:
        raise ValueError(f"window {name}: frame={fr:.3g} leaves no glass in a window of {w:.3g} x {h:.3g}")
    n = 9
    lo, sink = -max(0.6 * pr, 0.12 * q), 0.55 * pr
    # frame: outer wall, rounded lip, sloping inner wall down to the glass
    prof = [(0.0, lo), (0.0, pr - 0.25 * fr), (0.08 * fr, pr - 0.08 * fr), (0.25 * fr, pr), (0.72 * fr, pr), (0.92 * fr, pr - 0.10 * fr), (fr, pr - 0.30 * fr), (1.12 * fr, pr - sink), (1.12 * fr, lo)]
    v = []
    for i_, z in prof:
        v += [(x, y, z) for x, y in rrect(w - 2 * i_, h - 2 * i_, max(r - i_, 0.02 * q), n=n)]
    k = len(v) // len(prof)
    f = [(a * k + i, a * k + (i + 1) % k, (a + 1) * k + (i + 1) % k, (a + 1) * k + i) for a in range(len(prof) - 1) for i in range(k)]
    f += [((len(prof) - 1) * k + i, (len(prof) - 1) * k + (i + 1) % k, (i + 1) % k, i) for i in range(k)]
    made = [_finish(name + "_Frame", v, f, at, (0, 0, 0), "origin", mat, 0, angle=28, xform=X)]
    nm = "mk_window_" + tint.lstrip("#").lower()
    if nm not in bpy.data.materials:
        g_ = bpy.data.materials.new(nm)
        b = next(n_ for n_ in g_.node_tree.nodes if n_.type == "BSDF_PRINCIPLED")
        b.inputs["Base Color"].default_value = _rgb(tint) + (1,)
        b.inputs["Roughness"].default_value = 0.03
        b.inputs["Specular IOR Level"].default_value = 0.42
        g_.diffuse_color = _rgb(tint) + (1,)
        g_["mk_args"] = json.dumps(dict(kind="glass"))
    gw, gh, z0, rise = w - 2.2 * fr, h - 2.2 * fr, pr - sink - 0.02 * q, bulge * q
    nx, ny = 25, 17
    t = [(2 * i / (nx - 1) - 1, 2 * j / (ny - 1) - 1) for j in range(ny) for i in range(nx)]
    v = [(x * gw / 2, y * gh / 2, z0 + rise * (1 - 0.5 * (x * x + y * y))) for x, y in t]
    f = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx - 1)]
    made.append(_finish(name + "_Glass", v, f, at, (0, 0, 0), "origin", nm, 0, angle=60, xform=X))
    return made


def optic(name, r, at, axis="-Y", depth=None, mat=None, coating="violet", iris=0.55, bulge=0.36):
    """A real lens you can look into: curved coated front glass, black stepped barrel, aperture blades, a second glass behind them.
    For camera and scope lenses, projectors, binoculars, headlights, phone cameras. at = centre of the front rim, axis = where it looks.
    r = radius of the glass. depth = how deep you can see (default 1.3 r). iris = opening of the aperture blades 0..1 (0 = none).
    coating = violet, amber, green, blue or none. mat = barrel material (default matte black). Put your own outer rings around it."""
    dp = 1.3 * r if depth is None else float(depth)
    film = {"violet": 309.0, "amber": 260.0, "green": 234.0, "blue": 198.0, "none": 0.0}
    if coating not in film:
        raise ValueError(f"coating must be one of {list(film)}")
    if mat is None:
        mat = "mk_optic_black"
        if mat not in bpy.data.materials:
            globals()["mat"](mat, "rubber", "#0C0C0D", rough=0.5, bump=0, dirt=0)
    A = _axis(axis).to_3x3()
    pos = lambda z: tuple(Vector(_v3(at)) + A @ Vector((0, 0, z)))
    made = []
    # barrel with light-trap steps, open to the front
    prof = [(r * 1.10, -dp * 1.12), (r * 1.10, 0.0), (r * 1.0, 0.0), (r * 0.985, -0.05 * r)]
    n = 7
    for i in range(n):
        z0, z1 = -0.12 * r - (dp - 0.12 * r) * i / n, -0.12 * r - (dp - 0.12 * r) * (i + 1) / n
        w = r * (0.97 - 0.34 * i / n)
        prof += [(w, z0), (w, z1 + 0.012 * r), (w - 0.045 * r, z1 + 0.012 * r)]
    prof += [(0.0, -dp), (0.0, -dp * 1.12)]
    made.append(lathe(name + "_Barrel", prof, at, mat, axis, round=0.004 * r, sides=96))
    g1, g2 = _glass(f"mk_glass_{coating}", film[coating]), _glass("mk_glass_inner_" + coating, {"none": 0.0, "violet": 260.0}.get(coating, 309.0))
    N = 18

    def element(nm, rr, front, back, thick, z, gl):
        q = [(rr * math.sin(t * math.pi / 2), z + front * rr * (math.cos(t * math.pi / 2) - 1 + 1)) for t in np.linspace(1, 0, N)]
        p = [(rr * math.sin(t * math.pi / 2), z - thick - back * rr * math.cos(t * math.pi / 2)) for t in np.linspace(0, 1, N)]
        return lathe(nm, p + q, at, gl, axis, round=0, smooth=False, sides=96)

    made.append(element(name + "_GlassFront", 0.992 * r, bulge, 0.0, 0.05 * r, -(0.10 + max(0.0, bulge - 0.16)) * r, g1))
    if iris > 0:
        zi, k, ro = -0.62 * dp, 10, r * 0.80
        ri = ro * float(iris) * 0.9
        v, f = [], []
        for i in range(k):
            a0, a1 = 2 * math.pi * i / k, 2 * math.pi * (i + 1) / k
            z = zi + 0.012 * r * (i % 2)
            b_ = len(v)
            v += [(ro * math.cos(a0 - 0.1), ro * math.sin(a0 - 0.1), z), (ro * math.cos((a0 + a1) / 2), ro * math.sin((a0 + a1) / 2), z), (ro * math.cos(a1 + 0.1), ro * math.sin(a1 + 0.1), z),
                  (ri * math.cos(a1), ri * math.sin(a1), z), (ri * math.cos(a0), ri * math.sin(a0), z)]
            f.append(tuple(range(b_, b_ + 5)))
        if "mk_optic_blade" not in bpy.data.materials:
            globals()["mat"]("mk_optic_blade", "steel", "#2B2B2E", rough=0.45, dirt=0)
        o = _finish(name + "_Iris", v, f, at, (0, 0, 0), "origin", "mk_optic_blade", 0, xform=_axis(axis))
        s = o.modifiers.new("Thickness", "SOLIDIFY")
        s.thickness = 0.008 * r
        made.append(o)
    made.append(element(name + "_GlassRear", 0.679 * r, 0.30, 0.0, 0.04 * r, -0.90 * dp, g2))
    return made


def knurl(name, r, h, at=(0, 0, 0), mat=None, axis="Z", teeth=None, depth=None, kind="straight", hole=0.0):
    """Grip ring with real ridges. kind = straight (camera and dial rings), diamond (tool handles) or scallop (wide finger grooves).
    r = outer radius, h = height, teeth = number of ridges, depth = how deep. hole = inner radius for a ring that goes around something."""
    if kind not in ("straight", "diamond", "scallop"):
        raise ValueError("knurl kind must be straight, diamond or scallop")
    teeth = int(teeth or {"straight": np.clip(2 * math.pi * r / 0.00058, 48, 220), "diamond": np.clip(2 * math.pi * r / 0.0012, 36, 90), "scallop": 12}[kind])
    depth = depth or {"straight": 0.26, "diamond": 0.28, "scallop": 0.25}[kind] * 2 * math.pi * r / teeth * (1 if kind != "scallop" else 0.5)
    n = teeth * (8 if kind != "scallop" else 24)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    c = min(0.12 * h, 1.2 * depth)
    if kind == "diamond":
        z = np.linspace(-h / 2 + c, h / 2 - c, int(np.clip(8 * h / (2 * math.pi * r / teeth), 8, 160)))
    else:
        z = np.array([-h / 2 + c, h / 2 - c])
    zs = np.concatenate([[-h / 2, -h / 2 + 0.35 * c], z, [h / 2 - 0.35 * c, h / 2]])
    ins = np.concatenate([[1.0, 0.35], np.zeros(len(z)), [0.35, 1.0]]) * c
    v = []
    for zz, i in zip(zs, ins):
        ph = a * teeth / (2 * math.pi)
        if kind == "straight":
            q = np.abs((ph % 1) - 0.5) * 2
            low = np.clip((0.62 - q) / 0.34, 0, 1)
        elif kind == "scallop":
            low = np.clip(np.cos(ph * 2 * math.pi) * 0.5 + 0.5, 0, 1) ** 2.2
        else:
            s = zz * teeth / (2 * math.pi * r)
            tri = lambda t: np.abs((t % 1) - 0.5) * 2
            low = 1 - np.minimum(tri(ph + s), tri(ph - s)) * 1.0
            low = np.clip(low, 0, 1)
        rr = r - i - depth * low * (1 if i < c * 0.9 else 0.3)
        v += [(q_ * math.cos(t), q_ * math.sin(t), zz) for q_, t in zip(rr, a)]
    rows = len(zs)
    f = _ring_faces(rows, n)
    if hole > 0:
        b0 = len(v)
        for zz in (-h / 2, h / 2):
            v += [(hole * math.cos(t), hole * math.sin(t), zz) for t in a]
        top = (rows - 1) * n
        for i in range(n):
            j = (i + 1) % n
            f += [(i, b0 + i, b0 + j, j), (top + i, top + j, b0 + n + j, b0 + n + i), (b0 + i, b0 + n + i, b0 + n + j, b0 + j)]
    else:
        f += [tuple(reversed(range(n))), tuple(range((rows - 1) * n, rows * n))]
    return _finish(name, v, f, at, (0, 0, 0), "origin", mat, 0, angle=24, xform=_axis(axis))


# --------------------------------------------------------------------------
# picture helper: cut-outs, depth, and pulling a body onto the photo
# --------------------------------------------------------------------------


def _vision(*args):
    """Run vision.py in its own Python. Raises RuntimeError with a readable reason."""
    import subprocess
    home = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache"), "BlenderMcp", "vision")
    exe = next((p for p in (os.path.join(home, ".venv", "Scripts", "python.exe"), os.path.join(home, ".venv", "bin", "python")) if os.path.exists(p)), None)
    if not exe:
        raise RuntimeError("the picture helper is not installed")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    q = subprocess.run([exe, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision.py"), *[str(a) for a in args]], capture_output=True, text=True,
                       timeout=240, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if q.returncode:
        raise RuntimeError((q.stderr.strip().splitlines() or ["failed"])[-1][:200])
    return q.stdout


def _beside(image, tag):
    """Cache file next to a photo; the name changes when the photo changes."""
    st = os.stat(image)
    b, _ = os.path.splitext(image)
    return f"{b}_{tag}_{hashlib.sha1(f'{st.st_size}{int(st.st_mtime)}'.encode()).hexdigest()[:6]}"


def _auto_cut(image, box=None):
    """Object mask of any photo, or (None, reason)."""
    try:
        p = _beside(image, "cut" + ("" if not box else "_" + "_".join(str(int(v)) for v in box))) + ".png"
        if not os.path.exists(p):
            _vision("cut", image, p, *([] if not box else [float(v) for v in box]))
        al = _read_png(p)[..., 3] > 0.5
        return (_clean(al), p) if al.any() else (None, "nothing found")
    except Exception as e:
        return None, str(e)


def _nearness(r):
    """Depth map of the reference photo, 0 far .. 1 near, or None."""
    if "near" not in r:
        r["near"] = None
        try:
            p = _beside(r["image"], "depth") + ".npy"
            if not os.path.exists(p):
                _vision("depth", r["image"], p)
            r["near"] = np.load(p)
        except Exception as e:
            _S["notes"].append(f"no depth map: {e}")
    return r["near"]


def _blur(a, s):
    if s < 0.3:
        return a
    k = np.exp(-0.5 * (np.arange(-math.ceil(3 * s), math.ceil(3 * s) + 1) / s) ** 2).astype(np.float32)
    k /= k.sum()
    n = len(k) // 2
    for ax in (0, 1):
        q = np.pad(a, [(n, n) if i == ax else (0, 0) for i in (0, 1)], mode="edge")
        c = np.zeros_like(a, dtype=np.float32)
        for i, w in enumerate(k):
            c += w * (q[i:i + a.shape[0]] if ax == 0 else q[:, i:i + a.shape[1]])
        a = c
    return a


def _spread(v, w, sizes):
    """Fill a map outwards from where the weight w is known."""
    out, have = np.zeros_like(v), np.zeros_like(v)
    for s in sizes:
        b = _blur(w, s)
        q = _blur(v * w, s) / np.maximum(b, 1e-6)
        k = np.clip(b / 0.25, 0, 1) * (1 - have)
        out += q * k
        have += k
    return out / np.maximum(have, 1e-6) * (have > 1e-4)


def fit(parts="*", pins=None, relief=0.6, fur=0.0, limit=0.10):
    """Pull a finished body onto the reference photo: first its outline, then (relief) the depth of everything the photo shows: face, chest, legs, muscles.
    Animals, people, plush toys, statues, fruit: build all skins first, roughly in the right place and pose, then call this once, before fur().
    pins = {"Head_Eye_L": (x, z), ...}: part -> where its centre lies in the photo (head() sets its own). relief = 0 outline only .. 1 full depth.
    A face made by head() keeps its features; only the rim of that head is moved.
    fur = hair that will be added later, per part: {"Torso_Skin": 0.03, "Leg_*": 0.008}; each value a number or the same [((x,y,z), length), ...] list as for fur().
    The skin stays that much inside the photo's outline. Heads made by head() know their hair. Bare skin, plush and statues: leave it out.
    limit = largest move as a share of the size. Not for machines: their straight edges come from follow() and cutout()."""
    r = _need_mask("fit()")
    objs = [o for o in _objs(parts) if o.type == "MESH" and not o.get("mk_studio")]
    if not objs:
        raise ValueError(f"fit: no parts match {parts!r}")
    ax, up, sg = r["ax"], r["up"], r["sg"]
    dep = 3 - ax - up
    near = {"front": -1.0, "back": 1.0, "right": 1.0, "left": -1.0, "top": 1.0}[r["view"]]
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    W3, F3, own, base = [], [], [], 0
    for i, o in enumerate(objs):
        if o.modifiers:  # the warp needs the real surface
            me = _eval_mesh(o)
            for m in list(o.modifiers):
                o.modifiers.remove(m)
            o.data = me
        if o.data.users > 1:
            o.data = o.data.copy()
        n = len(o.data.vertices)
        co = np.empty(n * 3, np.float32)
        o.data.vertices.foreach_get("co", co)
        mw = np.array(o.matrix_world, np.float32)
        q = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        W3.append((q @ r["M"][:3, :3].T + r["M"][:3, 3]).astype(np.float32))
        o.data.calc_loop_triangles()
        t = np.empty(len(o.data.loop_triangles) * 3, np.int32)
        o.data.loop_triangles.foreach_get("vertices", t)
        F3.append(t.reshape(-1, 3) + base)
        own += [i] * (len(t) // 3)
        base += n
    own = np.array(own)
    V, F = np.concatenate(W3), np.concatenate(F3)
    # common picture grid
    e = sorted((r["left"], r["left"] + sg * r["size"][0]))
    lo = [min(V[:, ax].min(), e[0]), min(V[:, up].min(), r["bottom"])]
    hi = [max(V[:, ax].max(), e[1]), max(V[:, up].max(), r["bottom"] + r["size"][1])]
    size = max(r["size"])
    pad = 0.10 * size
    u0, u1, v0, v1 = lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad
    px = max(u1 - u0, v1 - v0) / 420
    W, H = int((u1 - u0) / px) + 1, int((v1 - v0) / px) + 1
    gu, gv = u0 + np.arange(W) * px, v1 - np.arange(H) * px
    X, Y = np.meshgrid(r["box"][0] + (gu - r["left"]) * sg * r["ppm"], r["box"][3] - (gv - r["bottom"]) * r["ppm"])
    photo = _sample(r["mask"].astype(np.float32), X, Y, 0.0) > 0.5

    def look(verts):
        """What the photo camera sees of the model: nearness and part number per pixel."""
        tree = BVHTree.FromPolygons(verts.tolist(), F.tolist())
        N, who = np.full((H, W), np.nan, np.float32), np.full((H, W), -1, np.int32)
        top = float((verts[:, dep] * near).max()) + 1.0
        d = Vector([0, 0, 0])
        d[dep] = -near
        o = Vector([0, 0, 0])
        o[dep] = top * near
        c0, c1 = int(max(0, (verts[:, ax].min() - u0) / px - 1)), int(min(W, (verts[:, ax].max() - u0) / px + 2))
        r0, r1 = int(max(0, (v1 - verts[:, up].max()) / px - 1)), int(min(H, (v1 - verts[:, up].min()) / px + 2))
        for j in range(r0, r1):
            o[up] = gv[j]
            for i in range(c0, c1):
                o[ax] = gu[i]
                h = tree.ray_cast(o, d)
                if h[0] is not None:
                    N[j, i], who[j, i] = h[0][dep] * near, own[h[2]]
        return N, who

    N, who = look(V)
    model = who >= 0
    target = photo
    plan = [json.loads(o["mk_hair"])["length"] if o.get("mk_hair") else 0.0 for o in objs]
    for k, v in (fur.items() if isinstance(fur, dict) else [("*", fur)]):
        for i, o in enumerate(objs):
            if fnmatch.fnmatchcase(o.name, k) and not o.get("mk_hair") and not o.get("mk_rigid") and not o.get("mk_headof"):
                plan[i] = v
    if any(hasattr(q, "__len__") or q > 0 for q in plan):
        # the hair will stand out over the skin by roughly 0.4 of its length
        G = np.zeros((H * W, 3), np.float32)
        G[:, ax], G[:, up] = np.tile(gu, H), np.repeat(gv, W)
        val, got = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        for i, q in enumerate(plan):
            k = who == i
            if k.any():
                q = [(tuple(0.0 if a_ == dep else float(c) for a_, c in enumerate(p)), l) for p, l in q] if hasattr(q, "__len__") else q
                val[k] = _field(q, G, 1).reshape(H, W)[k] * (0.28 if objs[i].get("mk_headof") else 0.38) / px
                got[k] = 1
        grow = _spread(val, got, (1.5, 4, 10, 25))
        d, m, left = np.zeros((H, W), np.float32), photo.copy(), int(math.ceil(float(grow.max()))) + 1
        for _ in range(left):
            d += m
            m = _shift_sum(m) >= 9
        target = photo & (d > grow)
    tmp = os.path.join(bpy.app.tempdir, "mk_warp")
    np.savez(tmp + "_in.npz", src=model, dst=target, limit=limit * size / px, boxes=len(objs) > 0)
    _vision("warp", tmp + "_in.npz", tmp + "_out.npz")
    z = np.load(tmp + "_out.npz")
    w, score, before = z["w"].astype(np.float32), float(z["match"]), float(z["before"])
    wu, wv = w[1] * px, -w[0] * px
    at = lambda A, P: _sample(A, (P[:, ax] - u0) / px, (v1 - P[:, up]) / px, 0.0).astype(np.float32)
    # rigid groups: eyeballs with their lids move as one piece
    groups = {}
    for i, o in enumerate(objs):
        k = o.get("mk_rigid")
        groups.setdefault(k if k else f"#{i}", []).append(i)

    def middle(g, verts):
        """The point that decides how a rigid piece moves: its root if it has one, else its centre."""
        q = objs[g[0]].get("mk_root")
        P = verts[g[0]]
        return P[int(q)][None] if q is not None else (P.min(0) + P.max(0))[None] / 2

    want = dict(_S["pins"])
    want.update(pins or {})
    src, off = [], []
    for k, p in want.items():
        hit = [i for i, o in enumerate(objs) if o.name == k] or [i for i, o in enumerate(objs) if o.name.startswith(k)]
        if hit:
            c = (W3[hit[0]].min(0) + W3[hit[0]].max(0)) / 2
            c = c if objs[hit[0]].get("mk_pin") is None else (r["M"] @ np.array([*objs[hit[0]]["mk_pin"][:], 1.0]))[:3].astype(np.float32)
            src.append((c[ax], c[up]))
            off.append((p[0] - c[ax] - at(wu, c[None])[0], p[1] - c[up] - at(wv, c[None])[0]))
    if src:
        S_, O_ = np.array(src, np.float32), np.array(off, np.float32)
        D = np.linalg.norm(S_[:, None] - S_[None], axis=2)
        s = float(np.clip(0.9 * np.median(D[D > 0]) if len(S_) > 1 else 0.06 * size, 0.02 * size, 0.12 * size))
        K = np.exp(-(D / s) ** 2) + 1e-3 * np.eye(len(S_))
        C = np.linalg.solve(K, O_)
        gu_, gv_ = np.meshgrid(gu, gv)
        for c, k in zip(S_, C):
            g = np.exp(-((gu_ - c[0]) ** 2 + (gv_ - c[1]) ** 2) / s ** 2)
            wu, wv = wu + g * k[0], wv + g * k[1]
    hair_ = [float(np.mean([l for _, l in q])) if hasattr(q, "__len__") else float(q) for q in plan]
    zone = {}
    for o in objs:
        if o.get("mk_face"):
            a0, a1, b0, b1, r0, r1 = o["mk_face"][:]
            U_, V_ = np.meshgrid(gu, gv)
            t = np.clip(((U_ - a0) * (b0 - a0) + (V_ - a1) * (b1 - a1)) / max((b0 - a0) ** 2 + (b1 - a1) ** 2, 1e-12), 0, 1)
            q = np.clip((np.hypot(U_ - a0 - t * (b0 - a0), V_ - a1 - t * (b1 - a1)) - r0) / (r1 - r0), 0, 1).astype(np.float32)
            zone[o["mk_headof"]] = q * q * (3 - 2 * q)
    new = []
    for i, P in enumerate(W3):
        wu_, wv_ = (wu * zone[objs[i]["mk_headof"]], wv * zone[objs[i]["mk_headof"]]) if objs[i].get("mk_headof") in zone else (wu, wv)
        thin = hair_[i] / max(1e-6, float(np.sort(np.ptp(P, 0))[0]))
        if thin > 0.18 and not objs[i].get("mk_headof") and not objs[i].get("mk_rigid"):
            k_, s_ = min(1.0, (thin - 0.18) / 0.2), 1.3 * hair_[i] / px
            wu_, wv_ = (a_ * (1 - k_) + _blur(a_.astype(np.float32), s_) * k_ for a_ in (wu, wv))
        Q = P.copy()
        g = next(v for v in groups.values() if i in v)
        if objs[i].get("mk_rigid"):
            c = middle(g, W3)
            Q[:, ax] += at(wu_, c)[0]
            Q[:, up] += at(wv_, c)[0]
        else:
            Q[:, ax] += at(wu_, P)
            Q[:, up] += at(wv_, P)
        new.append(Q)
    res = dict(outline_before=round(100 * before, 1), outline_after=round(100 * score, 1), largest_move_mm=round(1000 * float(np.hypot(wu, wv)[model].max()), 1))
    D = _nearness(r) if relief > 0 else None
    if D is not None:
        k = D.shape[1] / r["a"].shape[1]
        Z = _sample(D, X * k, Y * k, 0.0).astype(np.float32)
        N, who = look(np.concatenate(new))
        soft = [i for i, o in enumerate(objs) if not o.get("mk_rigid") and not o.get("mk_soft") and o.get("mk_headof") not in zone]
        ok = (who >= 0) & photo
        for _ in range(max(2, round(0.010 * size / px))):  # the depth map is unsure at the rim
            ok = _shift_sum(ok) >= 9
        ok &= np.isin(who, soft)
        jj, ii = np.where(ok)
        if len(jj) > 400:
            B = np.stack([Z[jj, ii], np.ones(len(jj)), gu[ii] - gu.mean(), gv[jj] - gv.mean()], 1).astype(float)
            y, wt = N[jj, ii].astype(float), np.ones(len(jj))
            for _ in range(15):
                c = np.linalg.lstsq(B * wt[:, None], y * wt, rcond=None)[0]
                q = np.abs(y - B @ c)
                wt = 1 / np.sqrt(1 + (q / (1.5 * np.median(q) + 1e-9)) ** 2)
            like = float(np.corrcoef(B @ c, y)[0, 1])
            res["depth_likeness"] = round(like, 2)
            if c[0] <= 0 or like < 0.35:
                res["relief"] = "skipped: the pose of the model does not agree with the depth in the photo. Check which parts are in front."
            else:
                E = np.zeros((H, W), np.float32)
                E[jj, ii] = np.clip(B @ c - y, -0.05 * size, 0.05 * size) * relief
                for i, P in enumerate(new):
                    if i not in soft:
                        continue
                    kk = (ok & (who == i)).astype(np.float32)
                    if kk.sum() < 30:
                        continue
                    a_, b_ = np.where(kk > 0)
                    A_ = np.stack([np.ones(len(a_)), (b_ - b_.mean()) / W, (a_ - a_.mean()) / H], 1)
                    pl = np.linalg.lstsq(A_, E[a_, b_], rcond=None)[0]
                    E[a_, b_] -= 0.8 * (A_ @ pl)
                    e_ = _spread(E, kk, (4, 9, 20, 40))
                    # only the front moves, the back stays where it is
                    n_ = P[:, dep] * near
                    hh, ww = H // 3 + 2, W // 3 + 2
                    ci, cj = np.clip(((P[:, ax] - u0) / px / 3).astype(int), 0, ww - 1), np.clip(((v1 - P[:, up]) / px / 3).astype(int), 0, hh - 1)
                    f_, b_ = np.full((hh, ww), -1e9, np.float32), np.full((hh, ww), 1e9, np.float32)
                    np.maximum.at(f_, (cj, ci), n_)
                    np.minimum.at(b_, (cj, ci), n_)
                    k_ = (f_ > -1e8).astype(np.float32)
                    f_, b_ = _spread(np.where(k_ > 0, f_, 0), k_, (1, 2, 5)), _spread(np.where(k_ > 0, b_, 0), k_, (1, 2, 5))
                    ff, bb = (_sample(q_, (P[:, ax] - u0) / px / 3 - 0.5, (v1 - P[:, up]) / px / 3 - 0.5, 0.0) for q_ in (f_, b_))
                    th = np.maximum(ff - bb, 1e-5)
                    t = np.clip((ff - n_) / (0.62 * th), 0, 1)
                    m_ = np.maximum(at(e_, P), -0.45 * th) * (1 - t * t * (3 - 2 * t))
                    P[:, dep] += near * m_
                # eyes follow the skin around them
                q = np.isin(who, soft) & ok
                e_ = _spread(E, q.astype(np.float32), (5, 12, 30))
                mv = {k_: at(e_, middle(g, new))[0] for k_, g in groups.items() if objs[g[0]].get("mk_rigid")}
                for k_, g in groups.items():
                    if k_ in mv and objs[g[0]].get("mk_headof") not in zone:
                        tw = _flip_name(k_, "")
                        for i in g:  # a pair of eyes stays level
                            new[i][:, dep] += near * (mv[k_] + mv[tw]) / 2 if tw in mv else near * mv[k_]
                for i, P in enumerate(new):
                    if objs[i].get("mk_soft") and objs[i].get("mk_headof") not in zone:
                        P[:, dep] += near * at(e_, P)
                res["largest_depth_move_mm"] = round(1000 * float(np.abs(E).max()), 1)
    N, who = look(np.concatenate(new))
    N = np.where(who >= 0, N, -1e9)
    for o, P in zip(objs, new):
        i_, j_ = np.clip(((P[:, ax] - u0) / px).round().astype(int), 0, W - 1), np.clip(((v1 - P[:, up]) / px).round().astype(int), 0, H - 1)
        h_ = np.clip((N[j_, i_] - P[:, dep] * near - 0.020 * size) / (0.030 * size), 0, 1).astype(np.float32)
        at_ = o.data.attributes.get("mk_hidden") or o.data.attributes.new("mk_hidden", "FLOAT", "POINT")
        at_.data.foreach_set("value", h_)
    ground = _S["spec"] and _S["spec"]["ground"]
    if ground and up == 2:  # nothing sinks into the floor, and what stood on it before still does
        Mi = np.linalg.inv(r["M"])
        for i, (P, P0) in enumerate(zip(new, W3)):
            q0, z_ = P0 @ Mi[:3, :3].T + Mi[:3, 3], P @ Mi[2, :3] + Mi[2, 3]
            lift = max(0.0, float(q0[:, 2].min()) - 0.25 * hair_[i]) if hair_[i] >= 0.012 * size / 0.6 and float(q0[:, 2].min()) < 0.15 * size else 0.0  # a rump that was read too high off the photo
            low = q0[:, 2] < (float(q0[:, 2].min()) + 0.030 * size if lift else min(0.020 * size + 0.38 * hair_[i], float(q0[:, 2].min()) + 0.030 * size))
            free = not objs[i].get("mk_rigid") and not objs[i].get("mk_headof")
            e0 = np.ptp(q0, 0)
            sits = free and hair_[i] >= 0.012 * size / 0.6 and -0.02 * size < float(q0[:, 2].min()) < 0.15 * size
            lying = sits and hair_[i] / max(1e-6, float(np.sort(e0)[0])) > 0.18 and e0[2] < 0.45 * max(e0[0], e0[1]) and q0[:, 2].max() < 0.26 * size
            if lying:
                cell = 0.03 * size
                ci = np.floor((q0[:, :2] - q0[:, :2].min(0)) / cell).astype(int)
                un, inv = np.unique(ci[:, 0] * 10000 + ci[:, 1], return_inverse=True)
                bot, tip = np.full(len(un), 1e9), np.full(len(un), -1e9)
                np.minimum.at(bot, inv, z_)
                np.maximum.at(tip, inv, z_)
                cen = np.stack([np.bincount(inv, q0[:, a_]) / np.bincount(inv) for a_ in (0, 1)], 1)
                wt = np.exp(-(bot - np.array([bot[((cen - c_) ** 2).sum(1) < (2.2 * cell) ** 2].min() for c_ in cen])) / (0.01 * size))
                g = (np.exp(-(((q0[:, None, :2] - cen[None]) ** 2).sum(2)) / (2 * (0.05 * size) ** 2)) + 1e-12) * wt[None]
                lo_, th_ = (g @ bot) / g.sum(1), np.maximum((g @ (tip - bot)) / g.sum(1), 0.02 * size)
                dz = np.minimum(0.25 * hair_[i] - lo_, 0.0)  # the underside goes down to the floor, the top follows only as far as it must
                top_ = np.maximum(0.08, 1 - 0.8 * th_ / np.maximum(np.abs(dz), 1e-6))
                dz = dz * (1 - (1 - top_) * np.clip((z_ - lo_) / th_, 0, 1))
                P += (dz[:, None] * r["M"][:3, 2][None]).astype(np.float32)
                z_ = z_ + dz
            elif low.any() and free:
                c = np.where(low)[0]
                c = c[np.linspace(0, len(c) - 1, min(500, len(c))).astype(int)]
                A2, B2 = q0[:, :2].astype(np.float32), q0[c, :2].astype(np.float32)
                d2 = np.maximum((A2 ** 2).sum(1)[:, None] + (B2 ** 2).sum(1)[None] - 2 * A2 @ B2.T, 0)
                g = np.exp(-d2 / (2 * (0.035 * size) ** 2)) + 1e-12
                dz = (g @ (q0[c, 2] - lift - z_[c])) / g.sum(1) * np.exp(-d2.min(1) / (0.10 * size) ** 2)
                dz *= np.exp(-np.maximum(q0[:, 2], 0) / np.maximum(0.06 * size, 1.8 * np.abs(dz)))
                P += (dz[:, None] * r["M"][:3, 2][None]).astype(np.float32)
                z_ = z_ + dz
            P += (max(0.0, 0.0006 - float(z_.min())) * np.exp(-(z_ - z_.min()) / (0.06 * size))[:, None] * r["M"][:3, 2][None]).astype(np.float32)
    for o, P in zip(objs, new):
        im = np.linalg.inv(r["M"] @ np.array(o.matrix_world, float))
        q = P.astype(float) @ im[:3, :3].T + im[:3, 3]
        o.data.vertices.foreach_set("co", q.astype(np.float32).ravel())
        o.data.update()
        o["mk_turned"] = 1
    bpy.context.view_layer.update()
    _fill_unseen(r, objs, who, (ax, up, dep, near), (u0, v1, px))
    _S["fit"] = res
    return res


def _fill_alone(o):
    """Colours for the unseen sides of a skin that did not go through fit()."""
    r = _S["ref"]
    ax, up = r["ax"], r["up"]
    dep, near = 3 - ax - up, {"front": -1.0, "back": 1.0, "right": 1.0, "left": -1.0, "top": 1.0}[r["view"]]
    if o.modifiers:
        me = _eval_mesh(o)
        for m in list(o.modifiers):
            o.modifiers.remove(m)
        o.data = me
    me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    M = r["M"] @ np.array(o.matrix_world, float)
    P = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    tree = BVHTree.FromPolygons(P.tolist(), t.reshape(-1, 3).tolist())
    px = max(np.ptp(P[:, ax]), np.ptp(P[:, up])) / 160
    u0, v1 = float(P[:, ax].min()) - 2 * px, float(P[:, up].max()) + 2 * px
    W, H = int(np.ptp(P[:, ax]) / px) + 5, int(np.ptp(P[:, up]) / px) + 5
    who, front = np.full((H, W), -1, np.int32), np.full((H, W), -1e9)
    top = float((P[:, dep] * near).max()) + 1.0
    for j in range(H):
        for i in range(W):
            a = [0, 0, 0]
            a[ax], a[up], a[dep] = u0 + i * px, v1 - j * px, top * near
            d = [0, 0, 0]
            d[dep] = -near
            h = tree.ray_cast(Vector(a), Vector(d))
            if h[0] is not None:
                who[j, i], front[j, i] = 0, h[0][dep] * near
    i_, j_ = np.clip(((P[:, ax] - u0) / px).round().astype(int), 0, W - 1), np.clip(((v1 - P[:, up]) / px).round().astype(int), 0, H - 1)
    size = max(r["size"])
    hid = np.clip((front[j_, i_] - P[:, dep] * near - 0.020 * size) / (0.030 * size), 0, 1).astype(np.float32)
    at_ = me.attributes.get("mk_hidden") or me.attributes.new("mk_hidden", "FLOAT", "POINT")
    at_.data.foreach_set("value", hid)
    _fill_unseen(r, [o], who, (ax, up, dep, near), (u0, v1, px))


def _fill_unseen(r, objs, who, axes, grid_):
    """Skin the photo cannot see gets the colours of the closest skin it can see; on heads also those of the other half of the face."""
    ax, up, dep, near = axes
    u0, v1, px = grid_
    H, W = who.shape
    im = _photo_image(r, max([int(s_.material.get("mk_warm") or 0) for o in objs for s_ in o.material_slots if s_.material] or [0]))
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(h, w, 4)[::-1, :, :3]
    k = max(1, max(w, h) // 500)
    a = _to_lin(a[:h // k * k, :w // k * k].reshape(h // k, k, w // k, k, 3).mean((1, 3)))
    rng = np.random.default_rng(1)
    for i, o in enumerate(objs):
        me = o.data
        if o.get("mk_rigid") or o.type != "MESH" or not len(me.vertices):
            continue
        n_ = len(me.vertices)
        co, no, hid = np.empty(n_ * 3, np.float32), np.empty(n_ * 3, np.float32), np.zeros(n_, np.float32)
        me.vertices.foreach_get("co", co)
        me.vertex_normals.foreach_get("vector", no)
        me.attributes["mk_hidden"].data.foreach_get("value", hid)
        mw = np.array(o.matrix_world, float)
        Pw = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        Nw = no.reshape(-1, 3) @ np.linalg.inv(mw[:3, :3])
        Np = Nw @ r["M"][:3, :3].T
        P = Pw @ r["M"][:3, :3].T + r["M"][:3, 3]
        face = Np[:, dep] * near / (np.linalg.norm(Np, axis=1) + 1e-12)
        i_, j_ = np.clip(((P[:, ax] - u0) / px).round().astype(int), 0, W - 1), np.clip(((v1 - P[:, up]) / px).round().astype(int), 0, H - 1)
        src = np.where((hid < 0.05) & (face > 0.40) & (who[j_, i_] == i))[0]
        if len(src) < 20:
            continue
        src = rng.choice(src, min(1400, len(src)), replace=False)
        u, v = (P[src, ax] - r["left"]) / (r["sg"] * r["size"][0]), (P[src, up] - r["bottom"]) / r["size"][1]
        C = a[np.clip(((1 - v) * a.shape[0]).astype(int), 0, a.shape[0] - 1), np.clip((u * a.shape[1]).astype(int), 0, a.shape[1] - 1)]
        S, g_ = Pw[src], np.ones(len(src))
        if o.get("mk_plane"):
            m_ = np.array(list(o["mk_plane"]), float).reshape(4, 4)
            if abs(np.linalg.det(m_)) < 1e-12:
                raise ValueError(f"{o.name}: mk_plane is not a valid 4x4 matrix. Leave it out, head() sets it by itself.")
            m_ = m_ @ np.diag((-1.0, 1, 1, 1)) @ np.linalg.inv(m_)
            S, C, g_ = np.concatenate([S, S @ m_[:3, :3].T + m_[:3, 3]]), np.concatenate([C, C]), np.concatenate([g_, 0.7 * g_])
        size = max(r["size"])
        todo = np.where((hid > 0.01) | (face < 0.45))[0]
        want = next((json.loads(s_.material.get("mk_args", "{}")).get("color") for s_ in o.material_slots if s_.material), None)
        away = np.clip((0.15 - face) / 0.6, 0, 1).astype(np.float32)
        alike = np.zeros(len(S), np.float32)
        if want:
            dc_ = _to_srgb(C) - _to_srgb(np.array(_rgb(want)))
            dl_ = dc_.mean(1, keepdims=True)
            alike = np.maximum(-(2.0 * ((dc_ - dl_) ** 2).sum(1) + 0.5 * dl_[:, 0] ** 2) / 0.12 ** 2, -7.0).astype(np.float32)
        F_, w_ = np.zeros((n_, 4), np.float32), np.zeros(n_, np.float32)
        S, C, g_ = S.astype(np.float32), C.astype(np.float32), g_.astype(np.float32)
        for c in range(0, len(todo), 8000):
            t = todo[c:c + 8000]
            Q = Pw[t].astype(np.float32)
            d2 = np.maximum((Q ** 2).sum(1)[:, None] + (S ** 2).sum(1)[None] - 2 * Q @ S.T, 0)
            q = g_ / (d2 + (0.006 * size) ** 2) ** 2 * np.exp(away[t][:, None] * alike[None])
            F_[t, :3] = (q @ C) / q.sum(1, keepdims=True)
            if want:
                k_ = 0.5 * away[t][:, None]
                F_[t, :3] = F_[t, :3] * (1 - k_) + np.array(_rgb(want), np.float32) * k_
            if o.get("mk_backcol") is not None:
                k_ = np.clip((0.05 - face[t]) / 0.3, 0, 1)[:, None]
                F_[t, :3] = F_[t, :3] * (1 - k_) + np.array(o["mk_backcol"][:], np.float32) * k_
            w_[t] = 1.0
        F_[:, 3] = 1
        for nm, ty, key, val in (("mk_fill", "FLOAT_COLOR", "color", F_), ("mk_fillw", "FLOAT", "value", w_)):
            at_ = me.attributes.get(nm) or me.attributes.new(nm, ty, "POINT")
            at_.data.foreach_set(key, val.ravel())


# --------------------------------------------------------------------------
# ready-made animal heads
# --------------------------------------------------------------------------

# measured in metres for a grown animal, looking to -Y, origin in the middle of the skull. eye = (x, y, z, radius), nose = tip
_HEADS = {
    "cat": dict(eye=(0.0198, -0.0340, 0.0040, 0.0087), nose=(0, -0.0640, -0.0150), pupil="slit", iris="#9AA04A", open=0.76, tilt=9, lid="#15100E", leather="#8E5A4E", fur=1.0),
    "fox": dict(eye=(0.0305, -0.0445, 0.0010, 0.0112), nose=(0, -0.1310, -0.0410), pupil="oval", iris="#8A6428", open=0.46, tilt=14, lid="#1A1310", leather="#141213", fur=1.0),
    "dog": dict(eye=(0.0310, -0.0490, 0.0080, 0.0112), nose=(0, -0.1420, -0.0330), pupil="round", iris="#5E3819", open=0.56, tilt=6, lid="#1A1310", leather="#141213", fur=1.0),
}


def _head_shapes(kind, m, wide):
    """Shapes of the skin. m = muzzle length factor, wide = width factor."""
    if kind == "cat":
        e, n = -0.035, lambda y: -0.035 + (y + 0.035) * m
        S = [blob((0, 0.012, 0.010), (0.080, 0.088, 0.066)), blob((0, -0.014, 0.018), (0.058, 0.054, 0.042)),
             blob((0.026, -0.006, -0.018), (0.044, 0.060, 0.046), pair=True),
             limb((0, -0.026, 0.012, 0.0130), (0, n(-0.044), 0.0005, 0.0098), (0, n(-0.054), -0.0085, 0.0082), blend=0.010),      # bridge of the nose
             blob((0, n(-0.045), -0.020), (0.036, 0.032, 0.026), blend=0.010),                                                       # muzzle
             blob((0.0082, n(-0.0535), -0.0225), (0.0205, 0.0205, 0.0165), pair=True, blend=0.0035),                                 # whisker pads
             limb((0, -0.012, -0.030, 0.019), (0, n(-0.043), -0.0345, 0.0095), blend=0.008), blob((0, n(-0.0505), -0.0355), (0.0175, 0.0165, 0.0115), blend=0.004),
             blob((0.0200, -0.0310, 0.0160), (0.025, 0.022, 0.0105), rot=(0, 16, 0), pair=True, blend=0.009),
             blob((0.0190, -0.0270, -0.0130), (0.034, 0.036, 0.028), pair=True, blend=0.012),                         # brows
             limb((0, 0.018, -0.012, 0.036), (0, 0.032, -0.060, 0.036)),
             carve(limb((0.0002, n(-0.0665), -0.019, 0.0007), (0.0002, n(-0.0655), -0.0265, 0.0009)), blend=0.0015),
             carve(limb((0.0004, n(-0.0655), -0.0268, 0.0009), (0.0080, n(-0.0610), -0.0315, 0.0010), (0.0160, n(-0.0500), -0.0305, 0.0009), pair=True), blend=0.0015),
             carve(blob((0.0203, -0.0450, 0.0040), (0.0205, 0.0170, 0.0178), pair=True), blend=0.0025)]
        nose = [blob((0, n(-0.0630), -0.0118), (0.0135, 0.0080, 0.0070)), blob((0, n(-0.0635), -0.0160), (0.0062, 0.0066, 0.0080), blend=0.003),
                carve(blob((0.0036, n(-0.0675), -0.0148), (0.0034, 0.0050, 0.0024), rot=(0, 30, 20), pair=True), blend=0.001)]
        return S, nose, 0.017, 0.00075, 0.00024
    if kind == "fox":
        n = lambda y: -0.040 + (y + 0.040) * m
        S = [blob((0, 0.015, 0.012), (0.106, 0.125, 0.092)), blob((0, -0.034, 0.006), (0.072, 0.075, 0.056)),
             blob((0.036, -0.004, -0.022), (0.062, 0.085, 0.064), pair=True),
             limb((0, -0.040, -0.016, 0.030), (0, n(-0.082), -0.036, 0.0185), (0, n(-0.112), -0.046, 0.0125), blend=0.018),
             blob((0.0085, n(-0.098), -0.052), (0.021, 0.040, 0.020), pair=True, blend=0.008),
             limb((0, -0.030, -0.052, 0.021), (0, n(-0.075), -0.0585, 0.0105), (0, n(-0.101), -0.0600, 0.0060), blend=0.008),
             blob((0.030, -0.040, 0.021), (0.034, 0.030, 0.014), rot=(0, 14, 0), pair=True, blend=0.012),
             limb((0, 0.03, -0.02, 0.055), (0, 0.045, -0.09, 0.055)),
             carve(limb((0.0004, n(-0.118), -0.0565, 0.0014), (0.009, n(-0.104), -0.0575, 0.0014), (0.017, n(-0.080), -0.0545, 0.0012), pair=True), blend=0.002),
             carve(blob((0.031, -0.056, 0.001), (0.027, 0.022, 0.019), pair=True), blend=0.006)]
        nose = [blob((0, n(-0.1245), -0.040), (0.0225, 0.015, 0.0165)), blob((0, n(-0.121), -0.048), (0.011, 0.012, 0.012), blend=0.006),
                carve(blob((0.0062, n(-0.131), -0.042), (0.0062, 0.009, 0.005), rot=(0, 25, 20), pair=True), blend=0.002)]
        return S, nose, 0.028, 0.0012, 0.0004
    n = lambda y: -0.050 + (y + 0.050) * m
    S = [blob((0, 0.012, 0.022), (0.112, 0.130, 0.092)), blob((0, -0.030, 0.030), (0.086, 0.070, 0.050)),
         blob((0.036, 0.000, -0.018), (0.056, 0.090, 0.070), pair=True),
         limb((0, -0.046, -0.010, 0.033), (0, n(-0.085), -0.026, 0.0265), (0, n(-0.120), -0.036, 0.0215), blend=0.016),
         blob((0.0145, n(-0.112), -0.046), (0.030, 0.052, 0.034), pair=True, blend=0.008),
         limb((0, -0.030, -0.052, 0.026), (0, n(-0.080), -0.066, 0.0170), (0, n(-0.116), -0.068, 0.0120), blend=0.008),
         blob((0.029, -0.046, 0.030), (0.036, 0.030, 0.016), rot=(0, 10, 0), pair=True, blend=0.012),
         limb((0, 0.03, -0.02, 0.058), (0, 0.055, -0.09, 0.060)),
         carve(limb((0.0004, n(-0.1385), -0.050, 0.0013), (0.0004, n(-0.1350), -0.060, 0.0014)), blend=0.002),
         carve(limb((0.0004, n(-0.1350), -0.0605, 0.0014), (0.014, n(-0.122), -0.0640, 0.0015), (0.027, n(-0.088), -0.0560, 0.0014), pair=True), blend=0.002),
         carve(blob((0.032, -0.061, 0.008), (0.028, 0.022, 0.021), pair=True), blend=0.006)]
    nose = [blob((0, n(-0.1350), -0.0300), (0.0330, 0.0190, 0.0200)), blob((0, n(-0.1330), -0.0400), (0.0170, 0.0140, 0.0150), blend=0.006),
            carve(blob((0.0088, n(-0.1430), -0.0320), (0.0080, 0.0110, 0.0060), rot=(0, 25, 20), pair=True), blend=0.002)]
    return S, nose, 0.028, 0.0013, 0.0005


# hair on the head: (point, length, direction), left half only where x is not 0
_HEAD_FUR = {
    "cat": [((0, -0.058, -0.004), .0025, (0, .7, .7)), ((.010, -.060, -.022), .0040, (.8, .6, -.1)), ((0, -.052, -.038), .0050, (0, .5, -.8)), ((0, -.036, .022), .0050, (0, .6, .8)), ((0, 0, .045), .0085, (0, 1, .15)),
            ((.019, -.042, .018), .0040, (.4, .7, .5)), ((.024, -.038, -.012), .0060, (.8, .6, -.3)), ((.046, -.004, -.018), .0140, (.55, .5, -.65)), ((.040, .010, .020), .0100, (.4, .9, 0)),
            ((0, .050, .010), .0130, (0, .6, -.8)), ((0, -.010, -.055), .0160, (0, .2, -1)), ((0, .030, -.060), .0170, (0, .3, -1))],
    "fox": [((0, -.12, -.045), .0035, (0, 1, .15)), ((.01, -.08, -.03), .0065, (.3, 1, 0)), ((0, -.05, .03), .009, (0, .6, .8)), ((0, 0, .06), .014, (0, 1, .1)), ((0, -.09, -.07), .008, (0, .6, -.6)),
            ((.062, 0, -.03), .022, (.5, .55, -.7)), ((0, 0, -.09), .030, (0, .3, -1)), ((0, .08, 0), .026, (0, .5, -1)), ((.030, -.05, 0), .006, (.6, .7, .1)),
            ((.056, .004, .030), .021, (.85, .45, -.45)), ((.058, 0, .002), .024, (.8, .5, -.6))],
    "dog": [((0, -.13, -.030), .0030, (0, 1, .3)), ((.015, -.10, -.045), .0060, (.3, 1, -.1)), ((0, -.045, .045), .0075, (0, .6, .8)), ((0, .01, .068), .011, (0, 1, .1)), ((0, -.10, -.075), .0080, (0, .7, -.6)),
            ((.060, 0, -.02), .018, (.5, .6, -.6)), ((0, 0, -.09), .024, (0, .3, -1)), ((0, .08, 0), .022, (0, .5, -1)), ((.030, -.055, .005), .0050, (.6, .7, .1))],
}


def _iris_of(r, pts, rad, usual):
    """Colour of the iris in the photo: the middle tones around the pupil, mixed with the usual colour of the kind."""
    got = []
    for u, v in pts:
        q = np.linspace(-0.62, 0.62, 25) * rad
        U, V_ = np.meshgrid(u + q, v + q)
        k = np.hypot(U - u, V_ - v)
        xs, ys = r["box"][0] + (U.ravel() - r["left"]) * r["sg"] * r["ppm"], r["box"][3] - (V_.ravel() - r["bottom"]) * r["ppm"]
        p = _to_lin(_sample(r["a"], xs, ys))[(k.ravel() < 0.62 * rad) & (k.ravel() > 0.18 * rad)]
        l = p @ (0.3, 0.6, 0.1)
        got.append(p[(l >= np.percentile(l, 45)) & (l <= np.percentile(l, 85))].mean(0))
    c, base = np.mean(got, 0), np.array(_rgb(usual))
    c = np.clip(0.4 * c * np.clip((base @ (0.3, 0.6, 0.1)) / max(c @ np.array((0.3, 0.6, 0.1)), 1e-4), 0.5, 1.8) + 0.6 * base, 0.002, 0.8)
    return _hexof(_to_srgb(c))


def head(name="Head", kind="cat", eyes=None, nose=None, ears=True, y=0.0, coat="HeadCoat", iris=None, muzzle=1.0, wide=1.0, eye_size=1.0, open=None, pupil=None, pupil_size=None, ear_coat=None,
         ear_inner=None, ear_back=None, whiskers="Whisker", nose_mat=None, lid=None, extra=(), scale=None, ruff=1.0):
    """A complete animal head, placed and turned by three points of the photo: skull, cheeks, muzzle, jaw, eyes with lids, nose, ears, whiskers.
    kind = cat (also lynx, lion, tiger), fox (also wolf, jackal), dog (also bear, otter, seal). Read these off mk.grid of a photo with view="front":
    eyes = ((x,z) of the eye on the left of the picture, (x,z) of the one on the right), nose = (x,z) of the nose tip. Size, turn, tilt and nod follow from them.
    ears = ((x,z), (x,z)) of the two ear tips in the photo (left, right in the picture): recommended, ears make the silhouette. False: none, you add your own ear() parts.
    y = how far back the eyes are in the model. muzzle = length of the snout (1.2 longer), wide = width of the skull, eye_size, open = 0.3 sleepy .. 1 wide, pupil_size 0.2 thin .. 0.9 big.
    iris = "#hex", default: read from the photo. ear_back = "#hex" for ears that are dark behind (foxes have that by themselves).
    extra = more blob()/limb()/carve() shapes (skull centre = 0,0,0, face to -Y, before turning).
    ruff = length of the hair on cheeks and throat only: 0.7 summer coat, 1 normal, 2 thick winter ruff.
    Then add neck and body, run fit(), and fur(name + "_Skin") without a length: the right hair for a head is built in."""
    if kind not in _HEADS:
        raise ValueError(f"head kind must be one of {list(_HEADS)}")
    T = _HEADS[kind]
    ex, ey, ez, er = T["eye"]
    nx, ny, nz = T["nose"]
    ny = ey + (ny - ey) * muzzle
    ex *= 1 + 0.6 * (wide - 1)
    yaw = pitch = roll = 0.0
    s = float(scale or 1.0)
    mid = (0.0, 0.0)
    if eyes is not None:
        a, b = sorted((tuple(map(float, eyes[0][:2])), tuple(map(float, eyes[1][:2]))))
        if math.dist(a, b) < 1e-6:
            raise ValueError("head: both eyes are at the same point")
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        roll = math.atan2(b[1] - a[1], b[0] - a[0])
        sep = math.dist(a, b)
        L, D = ey - ny, ez - nz
        dx, dz = 0.0, None
        if nose is not None:
            q = (float(nose[0]) - mid[0], float(nose[1]) - mid[1])
            dx, dz = q[0] * math.cos(roll) + q[1] * math.sin(roll), -q[0] * math.sin(roll) + q[1] * math.cos(roll)
        for _ in range(6):
            Lp = max(0.25 * L, L * math.cos(pitch) - D * math.sin(pitch))
            yaw = max(-1.05, min(1.05, math.atan2(dx / Lp, sep / (2 * ex))))
            if scale is None:
                s = math.hypot(sep / (2 * ex), dx / Lp)
            if dz is not None:
                q = max(-0.98, min(0.98, -dz / s / math.hypot(L, D)))
                pitch = max(-0.6, min(0.6, math.asin(q) - math.atan2(D, L)))
    R = Matrix.Rotation(-roll, 4, "Y") @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(pitch, 4, "X")
    mid0 = mid
    rf = _S["ref"]
    if rf and eyes is not None:
        if rf["view"] != "front":
            raise ValueError('head: use reference(..., view="front") and turn the animal in the model, not the camera')
        m_ = rf["M"]
        R = Matrix(np.linalg.inv(m_)[:3, :3].tolist()).to_4x4() @ R
        mid = (mid[0], (mid[1] - m_[2, 1] * y - m_[2, 3]) / m_[2, 2])
    M = Matrix.Translation((mid[0], y, mid[1])) @ R @ Matrix.Scale(s, 4) @ Matrix.Translation((0, -ey, -ez))

    def need(m, make):
        if m is None:
            m = make[0]
            if m not in bpy.data.materials:
                globals()["mat"](*make[:3], **make[3])
        return m

    S, ns, bl, dt, dn = _head_shapes(kind, muzzle, wide)
    if wide != 1.0:
        for q in S:
            if q["kind"] == "blob":
                q["c"], q["s"] = q["c"] * (wide, 1, 1), q["s"] * (wide, 1, 1)
            else:
                q["P"] = q["P"] * (wide, 1, 1, 1)
    before = set(bpy.data.objects)
    sk = body(name + "_Skin", S + list(extra), coat, blend=bl, detail=dt)
    lid = need(lid, (f"{name}_LidSkin", "skin", "#080605", dict(rough=0.75)))
    if iris is None and eyes is not None and rf and rf["mask"] is not None:
        iris = _iris_of(rf, [tuple(map(float, e_[:2])) for e_ in eyes], er * eye_size * s, T["iris"])
    eye(name + "_Eye", er * eye_size, (-ex, ey, ez), look=(-0.22 if kind != "cat" else -0.05, -1, 0), iris=iris or T["iris"], pupil=pupil or T["pupil"], pupil_size=pupil_size or 0.5, iris_size=1.02, lid=lid,
        open=open or T["open"], tilt=T["tilt"], pair=True, skin=coat)
    nm = need(nose_mat, (f"{name}_NoseSkin", "rubber", T["leather"], dict(rough=0.42, photo=0.75, photo_side="near")))
    no = body(name + "_Nose", ns, nm, blend=0.002 if kind == "cat" else 0.005, detail=dn)
    no["mk_soft"] = 1
    ec = ear_coat or coat
    if ear_inner and rf and rf["mask"] is not None:  # a plain material looks like a sheet of card
        q = bpy.data.materials.get(ear_inner if isinstance(ear_inner, str) else ear_inner.name)
        a_ = json.loads(q.get("mk_args", "{}")) if q else {}
        if a_ and not a_.get("photo"):
            globals()["mat"](q.name, "skin", a_.get("color"), rough=0.7, photo=1, photo_rest=None)
    if ears:
        if kind == "cat":
            L_ = ((-0.0270 * wide, 0.010, 0.030), (-0.0440 * wide, 0.006, 0.083), 0.055, 0.52, (-0.42, -1, 0.05), 1.45)
        elif kind == "fox":
            L_ = ((-0.050 * wide, 0.020, 0.022), (-0.103 * wide, 0.022, 0.128), 0.086, 0.52, (-0.25, -1, 0.1), 1.45)
        else:
            L_ = ((-0.046 * wide, 0.020, 0.045), (-0.064 * wide, 0.016, 0.135), 0.070, 0.50, (-0.35, -1, 0.1), 1.5)
        want = sorted((tuple(map(float, p[:2])) for p in ears)) if hasattr(ears, "__len__") else [None, None]
        Mi_ = M.inverted()
        for sd, tg, w0 in ((1, "L", want[0]), (-1, "R", want[1])):
            b_, t_, fc_ = (Vector((p[0] * sd, p[1], p[2])) for p in (L_[0], L_[1], L_[4]))
            l0 = (t_ - b_).length
            if w0 is not None:
                q = M @ t_  # same depth, moved to where the photo shows the tip
                m_ = rf["M"] if rf else np.eye(4)
                q.x, q.z = w0[0], (w0[1] - m_[2, 1] * q.y - m_[2, 3]) / m_[2, 2]
                q = Mi_ @ q
                b_ += (q - t_) * 0.18
                t_ = q
            l1 = (t_ - b_).length
            e = ear(f"{name}_Ear_{tg}", tuple(b_), tuple(t_), L_[2] * min(1.35, max(0.8, (l1 / l0) ** 0.6)), ec, cup=L_[3], face=tuple(fc_), point=L_[5], inner=ear_inner)
            e["mk_soft"] = 1
            if ear_back or kind == "fox":
                e["mk_backcol"] = [float(c_) for c_ in _rgb(ear_back or "#2A1C16")]
            e["mk_furlen"] = 0.0042 if kind == "cat" else 0.006
            e["mk_tuft"] = 0.75 if kind == "cat" else 1.0
    if whiskers:
        w_ = need(whiskers if whiskers in bpy.data.materials else None, (whiskers, "plastic", "#E8E2D6" if kind == "cat" else "#1A1614", dict(rough=0.35)))
        rng = np.random.default_rng(3)
        root = {"cat": (0.0125, -0.0570, -0.0205, 0.068, 9), "fox": (0.0150, -0.0980, -0.0500, 0.062, 5), "dog": (0.0260, -0.1080, -0.0440, 0.042, 5)}[kind]
        for i in range(root[4]):
            row = i % 3
            f_ = (i // 3) / max(1, (root[4] - 1) // 3)
            ln = root[3] * float(rng.uniform(0.72, 1.12))
            p0 = np.array((root[0] + 0.004 * f_, ey + (root[1] - ey) * muzzle + 0.010 * f_, root[2] + 0.0036 * (1 - row)))
            up_ = 0.30 - 0.32 * row + float(rng.normal(0, 0.06))
            d = np.array((1.0, -0.10 + 0.50 * f_, up_))
            d /= np.linalg.norm(d)
            P = [p0 - d * 0.002] + [p0 + d * ln * t + np.array((0, 0.22 * ln * t * t, -0.20 * ln * t * t)) for t in (0.3, 0.6, 1.0)]
            rr = 0.00013 * (1 if kind == "cat" else 1.4)
            for sd, tg in ((-1, "L"), (1, "R")):
                t_ = tube(f"{name}_Whisker{i + 1}_{tg}", [tuple(p * (sd, 1, 1)) for p in P], [rr, rr * 0.95, rr * 0.7, rr * 0.2], w_, sides=6)
                q_ = np.array([v.co for v in t_.data.vertices]) - P[1] * (sd, 1, 1)
                t_["mk_root"], t_["mk_rigid"] = int((q_ ** 2).sum(1).argmin()), t_.name
    made = [o for o in bpy.data.objects if o not in before]
    for o in made:
        o["mk_headof"] = name
        o.matrix_world = M @ o.matrix_world
        o["mk_turned"] = 1
    bpy.context.view_layer.update()
    pt = lambda p: tuple(round(float(c), 5) for c in M @ Vector(p))
    dr = lambda d: tuple(round(float(c), 4) for c in R.to_3x3() @ Vector(d))
    pts = [q for p, l, d in _HEAD_FUR[kind] for q in ([(p, l, d)] if p[0] == 0 else [(p, l, d), ((-p[0], p[1], p[2]), l, (-d[0], d[1], d[2]))])]
    lm_ = float(np.median([l for _, l, _ in pts]))
    pts = [(p, l * (1 + (float(ruff) - 1) * float(np.clip((l / lm_ - 0.9) / 0.8, 0, 1)) * float(np.clip((0.5 * ez + 0.004 - p[2]) / 0.02, 0, 1))), d) for p, l, d in pts]
    sk["mk_hair"] = json.dumps(dict(length=[[pt(p), l * s] for p, l, _ in pts], comb=[[pt(p), dr(d)] for p, _, d in pts], bare=[[pt((sd * ex, ey - 0.4 * er, ez)), er * s * (0.92 if kind == "cat" else 0.84)] for sd in (-1, 1)] + [[pt((0, ny, nz)), 0.0075 * s * (1 if kind == "cat" else 2)]]))
    for o in made:
        if o.get("mk_furlen"):
            o["mk_hair"] = json.dumps(dict(length=o["mk_furlen"] * s, comb=dr((0, 0.1, 1)), bare=[]))
    if eyes is not None:
        a, b = sorted((tuple(map(float, eyes[0][:2])), tuple(map(float, eyes[1][:2]))))
        _S["pins"].update({name + "_Eye_L": a, name + "_Eye_R": b})
        fx = 1.45 if kind == "cat" else 1.35
        e_ = tuple(map(float, nose[:2])) if nose is not None else (mid0[0], mid0[1] - (ez - nz) * s)
        sk["mk_face"] = [float(c) for c in (*mid0, *e_, fx * ex * s, (2.45 if kind == "cat" else 2.2) * ex * s)]
        sk["mk_plane"] = [float(c) for row in M for c in row]
        if nose is not None:
            tip = M @ Vector((0, ny, nz))
            no["mk_pin"] = [float(c) for c in tip]
            _S["pins"][name + "_Nose"] = tuple(map(float, nose[:2]))
    ear_top = max((o.matrix_world @ v.co).z for o in made if o.type == "MESH" for v in o.data.vertices)
    return dict(center=pt((0, 0, 0)), neck=pt((0, 0.032, -0.060) if kind == "cat" else (0, 0.045, -0.09)), scale=round(s, 3), turn=round(math.degrees(yaw), 1), nod=round(math.degrees(pitch), 1),
                tilt=round(math.degrees(roll), 1), top=round(ear_top, 4))


# --------------------------------------------------------------------------
# extra pictures
# --------------------------------------------------------------------------


def _spent():
    """Seconds since the first kit call of this tool call."""
    f = sys._getframe(1)
    while f.f_back and f.f_globals is globals():
        f = f.f_back
    return time.time() - f.f_globals.setdefault("__mk_t0", time.time())


def shot(script, az=90, el=5, close=None, final=False, lens=None, aspect=None, name=None, margin=None):
    """One extra picture of the last build of a script from any side: shot("main.py", az=90) = right side, az=180 = back, el=80 = top.
    close = a part name (or list) to fill the frame, margin = air around it (1.3 tight, 3 wide). final=True renders in final quality: only one per tool call."""
    script = os.path.abspath(os.path.expanduser(script))
    out = _out(script)
    blend = os.path.join(out, os.path.splitext(os.path.basename(script))[0] + ".blend")
    if not os.path.exists(blend):
        return dict(ok=False, error=f"no build yet: {blend}")
    if _spent() > 110 and final:
        return dict(ok=False, error="NOT RENDERED: this tool call has already used most of its 300 seconds. Make every final picture in a tool call of its own.")
    bpy.ops.wm.open_mainfile(filepath=blend)
    _reset_state()
    st = json.loads(bpy.context.scene.get("mk_state", "{}"))
    for k in ("view", "studio", "spec"):
        if st.get(k):
            _S[k] = st[k]
    v = _S["view"]
    cyc, rig, cam, _ = _setup_studio()
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    objs = _model_objects() if close is None else [o for c in ([close] if isinstance(close, str) else close) for o in _objs(c if c in bpy.data.objects else c.rstrip("*") + "*") if o.type != "CURVES"]
    pts = np.concatenate([p for p in (_world_pts(o, dg) for o in objs) if len(p)])
    asp = aspect or (v["aspect"] if close is None else 4 / 3)
    _aim(cam, pts, az, el, lens or v["lens"], False, asp, margin or (1.15 if close is None else min(8.0, max(1.3, 0.10 * float(np.ptp(np.concatenate([p for p in (_world_pts(o, dg) for o in _model_objects()) if len(p)]), 0).max()) / max(1e-6, float(np.ptp(pts, 0).max()))))))
    _turn(rig, cyc, az, el)
    if el < -12 and not cyc.get("mk_flat"):  # the lamps stand above: one more for the underside
        R_ = 0.5 * float(np.linalg.norm(np.ptp(pts, 0)))
        l_ = bpy.data.lights.new("mk_under", "AREA")
        l_.shape, l_.size, l_.size_y, l_.energy = "RECTANGLE", 4.5 * R_, 2.5 * R_, 480 * R_ * R_
        o_ = _tag(bpy.data.objects.new("mk_under", l_))
        q_ = Vector((-1.6 * math.cos(math.radians(az)) + 1.5 * math.sin(math.radians(az)), -1.6 * math.sin(math.radians(az)) - 1.5 * math.cos(math.radians(az)), -3.2)) * R_
        o_.location = Vector(((pts.min(0) + pts.max(0)) / 2).tolist()) + q_
        o_.rotation_euler = (-q_).to_track_quat("-Z", "Y").to_euler()
        bpy.context.scene.collection.objects.link(o_)
    if el < -2:  # seen from below: no floor in the way
        cyc.hide_render = True
    w, h = int((1386 if final else 1100) * asp ** 0.5), int((1386 if final else 1100) / asp ** 0.5)
    name = re.sub(r"\.png$", "", name) if name else None
    p = os.path.join(out, (name or f"shot_az{az:g}_el{el:g}" + ("_" + re.sub(r"\W", "", str(close)) if close else "")) + ".png")
    if final:
        _final_render(p, w, h, 160)
    else:
        _render(p, w, h, "BLENDER_EEVEE", 48)
    return dict(ok=True, image=p.replace("\\", "/"))


_ALIAS = dict(torus=ring, cylinder=cyl, cube=box, sphere=ball, ellipsoid=ball, sweep=tube, pipe=tube, revolve=lathe, extrude=plate, material=mat, subtract=cut, boolean_cut=cut, array_radial=radial, duplicate=copies)
_PUBLIC = [n for n, f in list(globals().items()) if not n.startswith("_") and (inspect.isfunction(f) or inspect.isclass(f)) and getattr(f, "__module__", None) == __name__]
