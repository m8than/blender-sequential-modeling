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

VERSION = "3.9-sequential"
ROUNDS = 4  # builds with a changed script that one part may use
_S = {}


def _reset_state():
    _S.clear()
    _S.update(col=None, spec=None, view=dict(az=35, el=18, lens=70, aspect=4 / 3), studio=dict(), ref=None, part=None, solo=False, project=None, ns=None, pins={}, notes=[], fit=None, face=None, misfit=None, angles=[])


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
    if o.type == "CURVES":  # hair has points, no surface
        co = np.empty(len(o.data.points) * 3, dtype=np.float32)
        o.data.position_data.foreach_get("vector", co)
        m = np.array(o.matrix_world)
        return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    m = np.array(o.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def _coat_pts(on=None):
    """Points on the visible hair, without the few strands that stick out furthest."""
    out = [np.zeros((0, 3), np.float32)]
    for x in bpy.context.scene.objects if on is None else on:
        if x.type == "CURVES" and x.get("mk_fur") and not x.hide_render and len(x.data.points):
            a = np.empty(len(x.data.points) * 3, np.float32)
            x.data.points.foreach_get("position", a)
            m = np.array(x.matrix_world)
            a = a.reshape(-1, 3)[np.random.default_rng(0).integers(0, len(a) // 3, min(len(a) // 3, 60000))] @ m[:3, :3].T + m[:3, 3]
            lo, hi = np.percentile(a, 0.2, 0), np.percentile(a, 99.8, 0)
            out.append(np.clip(a[:: max(1, len(a) // 4000)], lo, hi))
    return np.concatenate(out).astype(np.float32)


def bounds(obj=None, hair=False):
    """World bounding box -> dict(min, max, size, center). No argument = whole model. hair=True counts the fur too."""
    objs = [o for o in _objs(obj) if o.type != "CURVES"] if obj is not None else _model_objects()  # hair has no surface to measure
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    pts = [p for p in (_world_pts(o, dg) for o in objs) if len(p)]
    if hair:
        n_ = {o.name for o in objs}
        q = _coat_pts([x for x in bpy.context.scene.objects if x.get("mk_furof") in n_ or obj is not None and x.type == "CURVES" and x in _objs(obj)])
        pts += [q] if len(q) else []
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
        l0, l1, l2 = (float(np.linalg.norm(q)) for q in (p1 - p0, p2 - p1, p3 - p2))
        m1, m2 = (m * min(1.0, 2.5 * max(l_, 1e-9) / max(float(np.linalg.norm(m)), 1e-12)) for m, l_ in ((m1, l0), (m2, l2)))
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
        lid = P[-1, 0] < 1e-6  # a lid or bell: closed at the top, open below
        inner[0] = (0, P[0, 1] + wall) if P[0, 0] < 1e-6 else (max(P[0, 0] - wall, 0), P[0, 1])
        inner[:, 0] = np.maximum(inner[:, 0], 0)
        inner[-1] = (0, P[-1, 1] - wall) if lid else (max(P[-1, 0] - wall, 0), P[-1, 1])
        p = [tuple(q) for q in P] + [tuple(q) for q in inner[::-1]]
        closed = P[0, 0] > 1e-6
        if closed and not lid:
            _S["notes"].append(f"lathe {name}: with wall= and a profile that starts at radius {P[0, 0]:.4g} it is a pipe, open at both ends. For a vessel with a floor start the profile at (0, z).")
        if not smooth:
            p = fillet(p, min(rnd, wall * 0.45), closed=closed, n=4)
        if closed:
            p = p + p[:1]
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
    band = float(np.median(rad.min(1) / np.maximum(rad.max(1), 1e-9))) < 0.5  # straps and ribbons have flat faces and narrow round edges
    sides = max(5, sides // 4 + 1) * 4 if band else sides
    for c, t, nn, rr, sc in rings:
        bi = np.cross(t, nn)
        if band:
            e_ = 0.85 * min(rr) * sc
            for k in range(4):
                a_, b_ = ((1, 1), (-1, 1), (-1, -1), (1, -1))[k]
                for w in np.linspace(0, math.pi / 2, sides // 4) + k * math.pi / 2:
                    v.append(c + bi * (a_ * (rr[0] * sc - e_) + e_ * math.cos(w)) + nn * (b_ * (rr[1] * sc - e_) + e_ * math.sin(w)))
            continue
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


def skin(name, rings, mat=None, closed=False, cap=True, at=(0, 0, 0), rot=(0, 0, 0), angle=60, smooth=True):
    """Stretch a surface over your own cross-sections: rings = list of equally long lists of (x,y,z) points.
    The most general tool: compute any outline per ring (ears, hulls, shells, blades, stocks, petals).
    Few points are rounded into a smooth surface through them, real corners stay. smooth=False: flat facets."""
    n = len(rings[0])
    bad = [i for i, q in enumerate(rings) if len(q) != n]
    if bad:
        raise ValueError(f"skin {name}: every ring needs {n} points; rings {bad[:5]} differ")
    if smooth and n >= 8:
        rings = _ease(rings, closed)
        n = len(rings[0])
    v = [_v3(p) for q in rings for p in q]
    f = _ring_faces(len(rings), n, close_rows=closed)
    if cap and not closed:
        f += [tuple(reversed(range(n))), tuple(range((len(rings) - 1) * n, len(rings) * n))]
    return _along(_finish(name, v, f, at, rot, "origin", mat, 0, angle=angle), len(rings), n)


def trace(name, edge_a, edge_b, depth, mat=None, view="front", power=4.0, at=0.0, smooth=True, round=None, n=64, sides=48,
          press=(), side="both", ends="round", fair=True):
    """Solid between two edges read off a reference grid. Best tool for every part whose side view shows in the photo.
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
    o = skin(name, rings, mat, angle=45, smooth=False)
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



def _in_loop(Q, L):
    """Which of the points Q lie inside the closed line L (even-odd rule)."""
    r = np.zeros(len(Q), bool)
    for a, b in zip(np.roll(L, 1, 0), L):
        if a[1] != b[1]:
            r ^= ((a[1] > Q[:, 1]) != (b[1] > Q[:, 1])) & (Q[:, 0] < (b[0] - a[0]) * (Q[:, 1] - a[1]) / (b[1] - a[1]) + a[0])
    return r


def _room(loops, bev):
    """The rounding of an edge may not be longer than the short steps between two corners."""
    for l in loops:
        l = np.array(l, float)
        d = np.roll(l, -1, 0) - l
        n = np.linalg.norm(d, axis=1)
        u = d / n[:, None]
        turn = np.degrees(np.arccos(np.clip((u * np.roll(u, 1, 0)).sum(1), -1, 1)))  # at the start of every step
        sharp = turn > 30
        if sharp.any():
            k = sharp & np.roll(sharp, -1)
            lim = min([0.42 * float(n[k].min())] if k.any() else [bev]) if bev else 0
            lim = min(lim, *(0.85 * float(q.min()) for q in (n[sharp], np.roll(n, 1)[sharp])))
            bev = min(bev, lim)
    return bev


def _to_loop(Q, L):
    """Distance of the points Q from the closed line L."""
    a, d = np.roll(L, 1, 0), L - np.roll(L, 1, 0)
    best = np.full(len(Q), 1e9)
    for i in range(0, len(Q), 4000):
        q = Q[i:i + 4000, None] - a[None]
        t = np.clip((q * d).sum(2) / ((d ** 2).sum(1) + 1e-18), 0, 1)
        best[i:i + 4000] = np.sqrt(((q - t[..., None] * d) ** 2).sum(2).min(1))
    return best


def _arched(name, loops, depth, arch, run, rim, bev):
    """One even mesh over the outline; its height solves a stretched-membrane equation, so there are no ridges, seams or steps."""
    from mathutils.geometry import delaunay_2d_cdt
    af, ab = (float(q) for q in (arch if hasattr(arch, "__len__") else (arch, 0.0)))
    L0 = np.array(loops[0], float)
    size, org = float(np.ptp(L0, 0).max()), L0.min(0)
    thin = float(depth) + ab * (ab < 0) + af * (af < 0)
    if ab < 0 and af + ab < 0 and depth + af + ab <= 0 or af < 0 and ab < 0 and thin <= 0:
        raise ValueError(f"plate {name}: arch={arch} hollows it deeper than it is thick (depth={depth:g})")
    step = max(size / (130 if af or ab else 45), 2.4 * bev)
    Ls = []
    for l in loops:
        l, q = np.array(l, float), []
        for a, b in zip(l, np.roll(l, -1, 0)):
            n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
            q += [a + (b - a) * k / n for k in range(n)]
        Ls.append(np.array(q))
    e = np.ptp(L0, 0)
    ny = int(e[1] / (0.866 * step)) + 2
    G = np.concatenate([np.stack([np.arange(0, e[0] + step, step) + (0.5 * step if j % 2 else 0) + org[0], np.full(int(np.ceil((e[0] + step) / step)), org[1] + j * 0.866 * step)], 1) for j in range(ny)])
    ok = _in_loop(G, L0)
    for l in Ls[1:]:
        ok &= ~_in_loop(G, l)
    G = G[ok]
    for l in Ls:
        G = G[_to_loop(G, l) > max(0.55 * step, 1.7 * bev)]
    P, E, k = np.concatenate(Ls + [G]), [], 0
    for l in Ls:
        E += [(k + i, k + (i + 1) % len(l)) for i in range(len(l))]
        k += len(l)
    vs, _, fs, *_ = delaunay_2d_cdt([Vector(((x - org[0]) / size, (y - org[1]) / size)) for x, y in P], E, [], 0, 1e-7)
    V, F = np.array([tuple(v) for v in vs]) * size + org, np.array([tuple(f) for f in fs], int)
    c = V[F].mean(1)
    ok = _in_loop(c, L0)
    for l in Ls[1:]:
        ok &= ~_in_loop(c, l)
    F = F[ok]
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    ar = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2
    F[ar < 0] = F[ar < 0][:, ::-1]
    ar, long_ = np.abs(ar), np.max([((b - a) ** 2).sum(1), ((c - b) ** 2).sum(1), ((a - c) ** 2).sum(1)], 0)
    ok = ar > 1e-4 * long_  # three points in one line make a triangle without area
    F, ar = F[ok], ar[ok]
    use = np.unique(F)
    new = np.full(len(V), -1)
    new[use] = np.arange(len(use))
    V, F = V[use], new[F]
    n, h = len(V), np.zeros(len(V))
    if af or ab:
        h = _membrane(V, F, ar, _to_loop(V, np.array(Ls[0])), size, run, rim)
    v = [(x, y, -depth / 2 - ab * q) for (x, y), q in zip(V, h)] + [(x, y, depth / 2 + af * q) for (x, y), q in zip(V, h)]
    f = [(c, b, a) for a, b, c in F.tolist()] + [(a + n, b + n, c + n) for a, b, c in F.tolist()]
    seen = {(a, b) for t in F.tolist() for a, b in zip(t, t[1:] + t[:1])}
    f += [(a, b, b + n, a + n) for a, b in seen if (b, a) not in seen]
    return v, f


def _membrane(V, F, ar, away, size, run, rim):
    """Height 0..1 of a skin that is held at the outline and blown up."""
    n = len(V)
    lam = (float(run) if run else 0.9 * float(away.max())) / 2.2
    # K u + M/lam^2 u = M/lam^2, u = 0 on the outline
    I, J, W = [], [], []
    for q in range(3):
        i, j, o = F[:, q], F[:, (q + 1) % 3], F[:, (q + 2) % 3]
        x, y = V[i] - V[o], V[j] - V[o]
        w = np.clip((x * y).sum(1) / (4 * ar), -2, 20)
        I, J, W = I + [i, j], J + [j, i], W + [w, w]
    I, J, W = np.concatenate(I), np.concatenate(J), np.concatenate(W)
    M = np.bincount(F.ravel(), np.repeat(ar / 3, 3), n) / lam ** 2
    D = np.bincount(I, W, n) + M
    free = away > 1e-6 * size
    A = lambda u: (D * u - np.bincount(I, W * u[J], n)) * free
    u, r = np.zeros(n), M * free
    z = r / D
    p, rz = z.copy(), float(r @ z)
    for _ in range(1500):
        q = A(p)
        al = rz / max(float(p @ q), 1e-30)
        u, r = u + al * p, r - al * q
        z = r / D
        r2 = float(r @ z)
        if r2 < 1e-16 * max(1e-30, float((M * free) @ (M * free / D))):
            break
        p, rz = z + p * r2 / rz, r2
    h = np.clip(u / max(u.max(), 1e-12), 0, 1)
    if rim:
        s = np.clip((away - 0.7 * rim) / (1.6 * rim), 0, 1)
        h = h ** 1.35 * s * s * (3 - 2 * s)
    return h




def _round_loop(P):
    # closed outline: where it bends gently (below 28 degrees per point) a smooth curve runs through the same points
    n = len(P)
    if n < 10 or n > 1500:
        return P
    A = np.array(P, float)
    d = np.roll(A, -1, 0) - A
    l = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)
    u = d / l[:, None]
    u0, l0 = np.roll(u, 1, 0), np.roll(l, 1)
    turn = np.arctan2(u0[:, 0] * u[:, 1] - u0[:, 1] * u[:, 0], (u0 * u).sum(1))
    ok = np.abs(turn) < math.radians(28)
    size = float(max(np.ptp(A[:, 0]), np.ptp(A[:, 1])))
    t = u0 / l0[:, None] + u / l[:, None]
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-12)[:, None]
    t = np.where((l0 > 2.5 * l)[:, None], u0, np.where((l > 2.5 * l0)[:, None], u, t))  # a long line stays straight, the short one next to it bends
    out = []
    for i in range(n):
        j = (i + 1) % n
        out.append(P[i])
        if not (ok[i] or ok[j]):
            continue
        a, b = t[i] if ok[i] else u[i], t[j] if ok[j] else u[i]
        if not ok[i]:  # one end is a corner: a plain bow
            a = 2 * (b @ u[i]) * u[i] - b
        elif not ok[j]:
            b = 2 * (a @ u[i]) * u[i] - a
        s_ = max(abs(float(u[i][0] * a[1] - u[i][1] * a[0])), abs(float(u[i][0] * b[1] - u[i][1] * b[0]))) * l[i] / 4
        k = min(8, math.ceil(math.sqrt(s_ / (0.00025 * size)))) if s_ > 0.00025 * size else 1
        for q in range(1, k):
            h = q / k
            c = (2 * h ** 3 - 3 * h * h + 1) * A[i] + (h ** 3 - 2 * h * h + h) * l[i] * a + (3 * h * h - 2 * h ** 3) * A[j] + (h ** 3 - h * h) * l[i] * b
            out.append((float(c[0]), float(c[1])))
    return out


def plate(name, outline, depth, at=(0, 0, 0), mat=None, plane="XY", holes=(), bevel=None, rot=(0, 0, 0), arch=None, run=None, rim=0.0):
    """Extrude a 2D outline. plane XY: lies flat, depth along Z. XZ: faces front, depth along Y. YZ: faces side, depth along X.
    Outline coordinates are relative to at; depth is centred on at. holes = list of outlines.
    arch = 0.015: the face towards you (front, right, top) swells by that much in the middle; (0.015, 0.01) = the other face too; (0.015, -0.015) = a bent sheet of even thickness.
    depth is then the thickness at the edge. run = how far from the edge it climbs (default: to the middle), rim = width of a flat border, from which it rises gently."""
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
    loops = [_round_loop(l) for l in loops]
    flat2 = [p for l in loops for p in l]
    n = len(flat2)
    v = [(x, y, -depth / 2) for x, y in flat2] + [(x, y, depth / 2) for x, y in flat2]
    f, k = [], 0
    caps_ = False
    for l in loops:
        for i in range(len(l)):
            j = (i + 1) % len(l)
            f.append((k + i, k + j, k + j + n, k + i + n))
        k += len(l)
    L0 = np.array(loops[0])
    e1, e2 = np.roll(L0, -1, 0) - L0, np.roll(L0, -2, 0) - np.roll(L0, -1, 0)
    if len(loops) == 1 and (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] > -1e-14).all():
        f += [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    elif not arch:
        caps_ = True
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
    if arch:
        bv = _room(loops, float(bv or 0))
        v, f = _arched(name, loops, float(depth), arch, run, float(rim or 0), float(bv or 0))
        return _finish(name, v, f, at, rot, "origin", mat, bv, 3, angle=50, xform=m)
    if not caps_ or not bv:
        return _finish(name, v, f, at, rot, "origin", mat, bv, 3, xform=m)
    bv = _room(loops, float(bv))
    v, f = _arched(name, loops, float(depth), 0.0, None, 0.0, float(bv))  # the rounded edge breaks on long thin triangles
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
_FONTS = {"sans": "arial.ttf", "bold": "arialbd.ttf", "serif": "times.ttf", "script": "segoesc.ttf", "mono": "consola.ttf", "din": "bahnschrift.ttf", "medium": "seguisb.ttf", "light": "segoeuil.ttf"}


def text(name, string, size, depth, at=(0, 0, 0), mat=None, rot=None, face="front", arc=None, start=90, font=None, spacing=1.0, on=None):
    """3D lettering, centred on at. size = height of a capital, depth = thickness (0.00005 = printed or engraved and filled; sink it half into the surface).
    face = front | back | left | right | top | bottom: the side it is read from (rot overrides it).
    arc = radius: letters run clockwise round a circle whose centre is at, for lens rings and dials; start = angle of the text's middle (90 top, 0 right).
    A negative arc runs the other way, readable at the bottom of the ring (start=-90).
    on = "Part": the letters are laid onto this curved or sloping part (cone, barrel, bottle), seen from `face`; the depth of at does not matter then. font = sans | light | medium | bold | serif | script | mono | din or a .ttf path."""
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
                if len(me.polygons) and op == "DIFFERENCE":
                    b_ = bounds(c)
                    lo_, hi_ = np.array(b_["min"]) - 1e-6, np.array(b_["max"]) + 1e-6
                    out_ = lambda q: int((((q := (np.array([x.co for x in q.vertices]) @ np.array(t.matrix_world)[:3, :3].T + np.array(t.matrix_world)[:3, 3])) < lo_) | (q > hi_)).any(1).sum())
                    if sv_ != "FLOAT" and out_(me) < 0.6 * out_(t.data):  # what lies beside the cutter must still be there
                        bpy.data.meshes.remove(me)
                        continue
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
    if isinstance(obj, str) and "*" in obj and re.search(r"_[FB]?[LR]$", obj):
        obj = [o.name for o in bpy.data.objects if not o.get("mk_studio") and (fnmatch.fnmatchcase(o.name, obj) or fnmatch.fnmatchcase(o.name, obj + "_*") or fnmatch.fnmatchcase(o.name, obj + "[0-9]*"))] or obj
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
    res, beside_ = [], 0.0
    for p in points:
        p = Vector(_v3(p))
        start = p - out * (p - c).dot(out) + out * far
        hit, nrm, _, _ = tree.ray_cast(start, -out)
        if hit is None:
            q = p - out * (p - c).dot(out)
            for _ in range(4):
                h_ = tree.find_nearest(q)
                q += out * (h_[0] - q).dot(out)
            off_ = (h_[0] - q) - out * (h_[0] - q).dot(out)
            if off_.length < 0.04 * max(b["size"]):
                hit, nrm = h_[0], h_[1]
                beside_ = max(beside_, off_.length)
        if hit is None:
            bm.free()
            raise ValueError(f"point {tuple(round(x, 4) for x in p)} misses {to!r} seen from the {side}. {to!r} spans {b['min']} to {b['max']}")
        res.append((hit, nrm if nrm.dot(out) > 0 else -nrm))
    bm.free()
    if beside_ > 0.004 * max(b["size"]):
        _S["notes"].append(f"points on {to!r}: some lay up to {1000 * beside_:.0f} mm beside it, seen from the {side}, and were put on its edge")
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


def drape(points, to, side="front", lift=0.0, n=None):
    """Project path points onto a surface; feed the result to tube(). For smiles, brows, trims, cables, laces. Points as (x, z) seen from the front, (x, y) from the top, or (x, y, z).
    n = 24: that many points along the path, so that it hugs a bumpy surface. lift = radius of the tube: it lies on top. Thread: stitch(). Flat pieces: patch()."""
    P = _flat_pts(points, side)
    if n and len(P) > 1:  # n = number of points: a path that hugs the surface all the way
        P = _catmull(P, int(n), False)[0]
    return [tuple(h + q * lift) for h, q in _project([tuple(q) for q in P], to, side)]


def _flat_pts(points, side):
    """Path points may be given in the plane you look at: (x, z) for front and back, (y, z) for left and right, (x, y) for top and bottom."""
    a, b = {"front": (0, 2), "back": (0, 2), "left": (1, 2), "right": (1, 2), "top": (0, 1), "bottom": (0, 1)}[side]
    res = []
    for p in points:
        p = [float(c) for c in p]
        if len(p) == 2:
            q = [0.0, 0.0, 0.0]
            q[a], q[b] = p
            p = q
        res.append(p)
    return np.array(res, float)


def _lay(P, on, side):
    """Points laid onto a surface, seen from one side -> (places, directions away from the surface). Points beside the outline take the nearest place."""
    if side not in _SIDES:
        raise ValueError(f"side must be one of {list(_SIDES)}, got {side!r}")
    out = Vector(_SIDES[side])
    bm = bmesh.new()
    for t in _objs(on):
        if t.type != "MESH":
            continue
        me = _eval_mesh(t)
        me.transform(t.matrix_world)
        bm.from_mesh(me)
        bpy.data.meshes.remove(me)
    if not len(bm.faces):
        bm.free()
        raise ValueError(f"no surface matches {on!r}")
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    b = bounds(on)
    far, c = 2 * max(b["size"]) + 1e-3, Vector(b["center"])
    H, N, miss = np.zeros((len(P), 3)), np.zeros((len(P), 3)), np.zeros(len(P), bool)
    for i, p in enumerate(P):
        p = Vector(p)
        h, n, _, _ = tree.ray_cast(p - out * (p - c).dot(out) + out * far, -out)
        if h is None:
            miss[i] = True
        else:
            H[i], N[i] = h, n if n.dot(out) > 0 else -n
    if miss.all():
        raise ValueError(f"no point lies over {on!r} seen from the {side}. It spans {b['min']} to {b['max']}")
    for i in np.flatnonzero(miss):  # past the outline: over the edge, at the depth of the nearest point that hit
        j = np.flatnonzero(~miss)[np.linalg.norm((P[~miss] - P[i]) * (1 - np.abs(np.array(out))), axis=1).argmin()]
        q = Vector(P[i])
        q += out * (Vector(H[j]) - q).dot(out)
        h, n, _, _ = tree.find_nearest(q)
        H[i], N[i] = h, n if n.dot(out) > -0.2 else -n
    return H, N, miss


def _even_path(P, step, closed=False):
    """Points at even distances along a path."""
    Q = np.vstack([P, P[:1]]) if closed else P
    c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    n = max(2, int(round(c[-1] / step)) + (0 if closed else 1))
    s = np.linspace(0, c[-1], n + 1)[:-1] if closed else np.linspace(0, c[-1], n)
    return np.stack([np.interp(s, c, Q[:, i]) for i in range(Q.shape[1])], 1), s


def patch(name, outline, on, thick=0.0015, mat=None, side="front", holes=(), step=None):
    """A layer that lies on a curved surface and follows it: leather piece, pocket, collar, toe cap, label, plate, moulded panel, bandage, icing.
    outline = closed outline in the plane you look at: (x, z) for side="front"/"back", (y, z) for "left"/"right", (x, y) for "top"/"bottom", clockwise or not. follow() and cutout() outlines work.
    on = part (or list) it lies on, finished and in place. thick = how far it stands up, with a rounded edge. holes = list of closed outlines.
    side="both" = the same piece on the near and the far side (names get _Near and _Far). It is a real edge that catches light: never draw such a piece as a line."""
    if side in ("both", "sides", "ends"):
        a, b = dict(both=("front", "back"), sides=("left", "right"), ends=("top", "bottom"))[side]
        return [patch(name + "_Near", outline, on, thick, mat, a, holes, step), patch(name + "_Far", outline, on, thick, mat, b, holes, step)]
    from mathutils.geometry import delaunay_2d_cdt
    ia, ib = {"front": (0, 2), "back": (0, 2), "left": (1, 2), "right": (1, 2), "top": (0, 1), "bottom": (0, 1)}[side]
    loops = []
    for q in [outline] + list(holes):
        q = _flat_pts(q, side)[:, (ia, ib)]
        if len(q) > 2 and np.linalg.norm(q[0] - q[-1]) < 1e-9:
            q = q[:-1]
        if len(q) < 3:
            raise ValueError(f"patch {name}: an outline needs at least 3 points")
        loops.append(q)
    area = lambda q: 0.5 * float((q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum())
    A0 = abs(area(loops[0]))
    if A0 < 1e-10:
        raise ValueError(f"patch {name}: the outline has no area. Give the points in order around the piece.")
    st = float(step or max(math.sqrt(A0) / 34, 0.6 * thick))
    e = min(0.55 * thick, 0.3 * st)

    def inside(p, q):
        x, y, r = p[:, 0], p[:, 1], np.zeros(len(p), bool)
        for (xa, ya), (xb, yb) in zip(q, np.roll(q, -1, 0)):
            if ya != yb:
                r ^= ((ya > y) != (yb > y)) & (x < (xb - xa) * (y - ya) / (yb - ya) + xa)
        return r

    V, E, rim, lift = [], [], [], []
    n = 0
    for k, q in enumerate(loops):
        if (area(q) < 0) != (k > 0):  # outer loop left-handed, holes the other way: the piece lies to the left of every edge
            q = q[::-1]
        fine = []
        for a, b in zip(q, np.roll(q, -1, 0)):  # corners stay, long edges get points in between
            m = max(1, int(math.ceil(np.linalg.norm(b - a) / st)))
            fine += [a + (b - a) * j / m for j in range(m)]
        q = np.array(fine)
        keep = np.linalg.norm(q - np.roll(q, 1, 0), axis=1) > 0.02 * st
        q = q[keep]
        t = np.roll(q, -1, 0) - np.roll(q, 1, 0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
        nn = np.stack([-t[:, 1], t[:, 0]], 1)
        for ring_, h_ in ((q, 0.45), (q + nn * e, 0.86), (q + nn * 2.4 * e, 1.0)):
            i0 = n
            V += ring_.tolist()
            lift += [h_] * len(ring_)
            n += len(ring_)
            if h_ == 0.45:
                rim.append((i0, n))
                E += [(i0 + j, i0 + (j + 1) % len(q)) for j in range(len(q))]
    lo, hi = loops[0].min(0), loops[0].max(0)
    G = np.stack(np.meshgrid(np.arange(lo[0] + st / 2, hi[0], st), np.arange(lo[1] + st / 2, hi[1], st * 0.866)), -1)
    G[1::2, :, 0] += st / 2
    G = G.reshape(-1, 2)
    ok = inside(G, loops[0])
    for q in loops[1:]:
        ok &= ~inside(G, q)
    G = G[ok]
    if len(G):
        R = np.array(V)
        ok = np.array([np.linalg.norm(R - g, axis=1).min() > 0.45 * st for g in G])
        G = G[ok]
    V += G.tolist()
    lift += [1.0] * len(G)
    vo, _eo, fo, ov, _oe, _of = delaunay_2d_cdt([Vector(v) for v in V], E, [], 0, 1e-9)
    vo = np.array([tuple(v) for v in vo])
    hv = np.array([max([lift[j] for j in o] or [1.0]) if not any(lift[j] < 0.5 for j in o) else 0.45 for o in ov])
    F = np.array([f for f in fo if len(f) == 3], int)
    cen = vo[F].mean(1)
    ok = inside(cen, loops[0])
    for q in loops[1:]:
        ok &= ~inside(cen, q)
    F = F[ok]
    P = np.zeros((len(vo), 3))
    P[:, ia], P[:, ib] = vo[:, 0], vo[:, 1]
    H, N, miss = _lay(P, on, side)
    if miss.mean() > 0.25:
        _S["notes"].append(f"patch {name}: {100 * miss.mean():.0f} % of the outline lies beside {on!r}, seen from the {side}. Those points were pulled onto its edge: check the outline.")
    # even out the directions, so that the layer does not copy every small bump
    nb = np.concatenate([F[:, (0, 1)], F[:, (1, 2)], F[:, (2, 0)]])
    for _ in range(3):
        s_ = N.copy()
        np.add.at(s_, nb[:, 0], N[nb[:, 1]])
        np.add.at(s_, nb[:, 1], N[nb[:, 0]])
        N = s_ / (np.linalg.norm(s_, axis=1, keepdims=True) + 1e-12)
    top = H + N * (thick * hv)[:, None]
    v, f = top.tolist(), []
    o_ = np.array(_SIDES[side], float)
    a, b, c = top[F[:, 0]], top[F[:, 1]], top[F[:, 2]]
    turn = (np.cross(b - a, c - a) * N[F].mean(1)).sum(1) < 0
    F[turn] = F[turn][:, ::-1]
    f = [tuple(q) for q in F.tolist()]
    edge = {}
    for q in f:
        for i in range(3):
            edge[(q[i], q[(i + 1) % 3])] = 1
    down = {}
    sink = max(0.5 * thick, 0.0004 * max(bounds(on)["size"]))
    for (i, j) in list(edge):
        if (j, i) not in edge:  # border: walls go down into the surface below
            for k in (i, j):
                if k not in down:
                    down[k] = len(v)
                    v.append((H[k] - N[k] * sink).tolist())
            f.append((j, i, down[i], down[j]))
    o = _finish(name, v, f, (0, 0, 0), (0, 0, 0), "origin", mat, 0, angle=50)
    return o


def stitch(name, points, on, mat=None, side="front", length=0.003, gap=0.0012, r=0.0004, rows=1, apart=0.002, closed=False, seed=1):
    """A row of real thread stitches along a path on a surface: leather, clothes, bags, upholstery, balls, sails, books. points as for patch(): (x, z) seen from the front, and so on.
    length = one stitch, gap = the space between two, r = half the thickness of the thread: measure them on a close photo. rows=2, apart= : double seam. side="both" = near and far side.
    The path runs a few mm INSIDE the edge of the piece it holds; on = [that piece, the part below it]."""
    if side in ("both", "sides", "ends"):
        a, b = dict(both=("front", "back"), sides=("left", "right"), ends=("top", "bottom"))[side]
        return [stitch(name + "_Near", points, on, mat, a, length, gap, r, rows, apart, closed, seed), stitch(name + "_Far", points, on, mat, b, length, gap, r, rows, apart, closed, seed + 1)]
    P = _flat_pts(points, side)
    if len(P) < 2:
        raise ValueError(f"stitch {name}: a path needs at least 2 points")
    cur = _catmull(P, max(60, 12 * len(P)), closed)[0] if len(P) > 2 else P
    total = float(np.linalg.norm(np.diff(cur, axis=0), axis=1).sum())
    if total / (length + gap) * rows > 4000:
        raise ValueError(f"stitch {name}: {total / (length + gap) * rows:.0f} stitches. length= and gap= are metres: 0.003 is 3 mm")
    H, N, miss = _lay(_even_path(cur, min(length / 3, total / 40), closed)[0], on, side)
    for _ in range(2):  # small bumps do not make a thread jump
        N[1:-1] = N[1:-1] + N[:-2] + N[2:]
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    if closed:
        H, N = np.vstack([H, H[:1]]), np.vstack([N, N[:1]])
    rng = np.random.default_rng(seed)
    v, f = [], []
    K, S = 6, 7
    for row in range(rows):
        T = np.gradient(H, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        C = H + np.cross(N, T) * ((row - (rows - 1) / 2) * apart)
        c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
        n = max(1, int(round(c[-1] / (length + gap))))
        pitch = c[-1] / n
        for i in range(n):
            ln = length * pitch / (length + gap) * rng.uniform(0.92, 1.06)
            s0 = i * pitch + (pitch - ln) / 2 + rng.normal(0, 0.02) * length
            s = s0 + ln * np.linspace(0, 1, S)
            at = lambda A: np.stack([np.interp(s, c, A[:, q]) for q in range(3)], 1)
            c_, n_ = at(C), at(N)
            t_ = np.gradient(c_, axis=0)
            t_ /= np.linalg.norm(t_, axis=1, keepdims=True) + 1e-12
            b_ = np.cross(t_, n_)
            u = np.linspace(-1, 1, S)
            c_ = c_ + n_ * (r * (1.25 - 2.4 * np.abs(u) ** 3))[:, None] + b_ * (r * rng.normal(0, 0.25) * u)[:, None]  # both ends dive into their holes
            w = r * (1 - 0.35 * np.abs(u) ** 4)
            base = len(v)
            for j in range(S):
                for k in range(K):
                    a = 2 * math.pi * k / K
                    v.append((c_[j] + (n_[j] * math.cos(a) * 0.85 + b_[j] * math.sin(a)) * w[j]).tolist())
            f += [tuple(base + q for q in g_) for g_ in _ring_faces(S, K)] + [tuple(base + k for k in reversed(range(K))), tuple(base + (S - 1) * K + k for k in range(K))]
    o = _finish(name, v, f, (0, 0, 0), (0, 0, 0), "origin", mat, 0, angle=70)
    o["mk_fine"] = 1
    return o


def _ease(rings, closed):
    """Few hand-typed cross-sections become a smooth surface through the same points. Real corners stay corners."""
    A = np.array([[_v3(p) for p in q] for q in rings], float)

    def refine(A, loop, k, corner):
        m = len(A)
        nx = lambda i: (i + 1) % m if loop else min(i + 1, m - 1)
        seg = m if loop else m - 1
        d = np.stack([A[nx(i)] - A[i] for i in range(seg)])
        h = np.linalg.norm(d, axis=-1) + 1e-12
        u = d / h[..., None]
        T0, T1 = d.copy(), d.copy()  # straight pieces unless both sides agree
        for i in range(m):
            if not loop and i in (0, m - 1):
                continue
            a, b = (i - 1) % seg, i % seg
            cosv = (u[a] * u[b]).sum(-1)
            t = (d[a] + d[b]) / (h[a] + h[b])[..., None]
            ok = ((cosv > math.cos(math.radians(corner))) & (h[a] > 1e-9) & (h[b] > 1e-9))[..., None]
            T1[a] = np.where(ok, t * h[a][..., None], T1[a])
            T0[b] = np.where(ok, t * h[b][..., None], T0[b])
        if not loop and seg > 1:  # free ends: the curve runs on
            T0[0] = 1.5 * d[0] - 0.5 * T1[0]
            T1[-1] = 1.5 * d[-1] - 0.5 * T0[-1]
        out = []
        for i in range(seg):
            for j in range(k):
                s = j / k
                p, q = A[i], A[nx(i)]
                out.append((2 * s ** 3 - 3 * s ** 2 + 1) * p + (s ** 3 - 2 * s ** 2 + s) * T0[i] + (3 * s ** 2 - 2 * s ** 3) * q + (s ** 3 - s ** 2) * T1[i])
        if not loop:
            out.append(A[-1])
        return np.stack(out)

    n = A.shape[1]
    if 8 <= n <= 40:
        A = refine(A.transpose(1, 0, 2), True, 2 if n > 26 else 3 if n > 16 else 4, 52).transpose(1, 0, 2)
    if (4 if not closed else 8) <= len(rings) <= 36:
        A = refine(A, closed, 2 if len(rings) > 24 else 3 if len(rings) > 14 else 5, 38)
    return [[tuple(p) for p in q] for q in A.tolist()]


def hollow(obj, wall, inside=None, side="top", at=None, slope=50, rim=None):
    """Opens a closed soft body on one side and gives it an even wall: shoe, bag, glove, sleeve, hat, basket, pumpkin, bowl of dough. After fit(), before patches and seams.
    wall = thickness of the material. inside = material of the lining. side = where the opening looks to.
    at = (x, y, z) near the opening, when the highest place on that side is another one. slope = degrees: what faces the side closer than this is taken away. rim = radius of the rounded edge (default half the wall)."""
    if side not in _SIDES:
        raise ValueError(f"hollow: side must be one of {list(_SIDES)}, got {side!r}")
    o = _objs(obj)[0]
    me = _eval_mesh(o)
    for m in list(o.modifiers):
        o.modifiers.remove(m)
    R3 = o.matrix_world.to_3x3()
    out = (R3.inverted() @ Vector(_SIDES[side])).normalized()
    bm = bmesh.new()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)
    bm.normal_update()
    size = max(o.dimensions)
    # small bumps must not decide where the edge runs
    N = {f: f.normal.copy() for f in bm.faces}
    for _ in range(6):
        N = {f: sum((N[g] for e in f.edges for g in e.link_faces if g is not f), N[f] * 1.0).normalized() for f in bm.faces}
    lim = math.cos(math.radians(slope))
    ok = {f for f in bm.faces if N[f].dot(out) > lim}
    if not ok:
        bm.free()
        raise ValueError(f"hollow {o.name}: no surface faces {side}")
    if at is None:
        first = max(ok, key=lambda f: f.calc_center_median().dot(out))
    else:
        p = o.matrix_world.inverted() @ Vector(_v3(at))
        first = min(ok, key=lambda f: (f.calc_center_median() - p).length)
    gone, todo = {first}, [first]
    while todo:
        for e in todo.pop().edges:
            for g in e.link_faces:
                if g in ok and g not in gone:
                    gone.add(g)
                    todo.append(g)
    if len(gone) > 0.6 * len(bm.faces):
        bm.free()
        raise ValueError(f"hollow {o.name}: nearly everything faces {side}. Lower slope= (now {slope}).")
    # islands inside the opening go too
    left = set(bm.faces) - gone
    seen = set()
    comps = []
    for f in left:
        if f not in seen:
            c, todo = [f], [f]
            seen.add(f)
            while todo:
                for e in todo.pop().edges:
                    for g in e.link_faces:
                        if g in left and g not in seen:
                            seen.add(g)
                            c.append(g)
                            todo.append(g)
            comps.append(c)
    main = max(comps, key=len)
    gone |= {f for c in comps if c is not main for f in c}
    bmesh.ops.delete(bm, geom=list(gone), context="FACES")
    edge = [v for v in bm.verts if v.is_boundary]
    for _ in range(14):  # the edge runs smoothly, not along the facets
        new = {v: sum((e.other_vert(v).co for e in v.link_edges if e.is_boundary), Vector()) / max(1, sum(e.is_boundary for e in v.link_edges)) for v in edge}
        for v in edge:
            v.co = v.co.lerp(new[v], 0.5)
    near = {e.other_vert(v) for v in edge for e in v.link_edges} - set(edge)
    for _ in range(3):
        for v in near:
            q = [e.other_vert(v).co for e in v.link_edges]
            v.co = v.co.lerp(sum(q, Vector()) / len(q), 0.4)
    bm.normal_update()
    if not bm.faces or not edge:
        bm.free()
        raise ValueError(f"hollow {o.name}: nothing was opened")
    k = len(o.material_slots)
    old = o.data
    me = bpy.data.meshes.new(old.name)
    bm.to_mesh(me)
    bm.free()
    for q in old.materials:
        me.materials.append(q)
    q = inside if inside is not None else (old.materials[0] if len(old.materials) else None)
    q = bpy.data.materials.get(q) if isinstance(q, str) else q
    if inside is not None and q is None:
        raise KeyError(f"hollow: no material called {inside!r}. Make it with mat() first.")
    if q:
        me.materials.append(q)
    o.data = me
    if old.users == 0:
        bpy.data.meshes.remove(old)
    # inner wall: in tight folds it comes closer or is left out, so that the lining never shows outside
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm)
    vs, fs = list(bm.verts), list(bm.faces)
    off, bad = {}, set()
    rimv = {v for v in vs if v.is_boundary}
    ring1 = rimv | {e.other_vert(v) for v in rimv for e in v.link_edges}
    for v in vs:
        t_, n_ = float(wall), v.normal
        h = tree.ray_cast(v.co - n_ * (0.02 * wall), -n_)
        if h[0] is not None:
            t_ = min(t_, 0.42 * h[3])
        for _ in range(4):
            q_ = v.co - n_ * t_
            h = tree.find_nearest(q_)
            if h[0] is None or (q_ - h[0]).dot(h[1]) < 0 and h[3] > 0.55 * t_:
                break
            t_ *= 0.6
        else:
            bad.add(v)
        off[v] = t_
    for _ in range(2):
        off = {v: min(off[v], sum(off[e.other_vert(v)] for e in v.link_edges) / max(1, len(v.link_edges)) * 1.15) for v in vs}
    bad |= {v for v in vs if off[v] < 0.30 * wall}
    bad -= ring1
    twin = {v: bm.verts.new(v.co - v.normal * off[v]) for v in vs}
    k_ = max(1, k) if q else 0
    cand = [f for f in fs if not any(v in bad for v in f.verts)]
    in_ = BVHTree.FromPolygons([twin[v].co for f in cand for v in f.verts], [list(range(s_, s_ + n_)) for s_, n_ in zip(np.cumsum([0] + [len(f.verts) for f in cand[:-1]]).tolist(), [len(f.verts) for f in cand])]) if cand else None
    cross = {i for i, _j in in_.overlap(tree)} if in_ else set()
    # only what can be seen through the opening is built: anything else could only show where it must not
    mid_ = sum((v.co for v in rimv), Vector()) / max(1, len(rimv))
    r_ = list(rimv)[:: max(1, len(rimv) // 10)]
    eyes_ = [mid_] + [mid_.lerp(twin[v].co, 0.6) for v in r_] + [mid_ + out * (0.8 * (r_[0].co - mid_).length)]

    def seen_(f):
        c_ = sum((twin[v].co for v in f.verts), Vector()) / len(f.verts)
        for e_ in eyes_:
            d_ = c_ - e_
            if d_.length < 1e-9 or tree.ray_cast(e_, d_.normalized(), d_.length * 0.995)[0] is None:
                return True
        return False

    for i, f in enumerate(cand):
        if any(v in rimv for v in f.verts) or i not in cross and seen_(f):
            g = bm.faces.new([twin[v] for v in reversed(f.verts)])
            g.material_index = k_
    for e in [e for e in bm.edges if e.is_boundary and e.verts[0] in rimv and e.verts[1] in rimv]:
        u, w = (e.link_loops[0].vert, e.link_loops[0].link_loop_next.vert)
        try:
            bm.faces.new([w, u, twin[u], twin[w]]).material_index = 0
        except ValueError:
            pass
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(o.data)
    bm.free()
    for p in o.data.polygons:
        p.use_smooth = True
    b = o.modifiers.new("mk_rim", "BEVEL")
    b.width, b.segments, b.limit_method, b.angle_limit = float(rim or 0.45 * wall), 3, "ANGLE", math.radians(55)
    bpy.context.view_layer.update()
    return o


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
        while subdiv and len(o.data.polygons) * 4 ** subdiv > 50000:
            subdiv -= 1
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


HSAT_, HGAM_, HMIX_, HBAL_ = 1.08, 1.08, 0.70, 0.0  # hair in Cycles: saturation, gamma, share of plain diffuse light, how much weak channels are lifted


_LOOK = ("color", "metal", "rough", "lacquer", "clear", "soft", "fuzz", "glow", "hair", "swatch", "layers", "wear", "under", "under_metal", "dirt", "fade", "photo", "photo_side", "photo_rest", "ior", "bump", "vary", "along")
_SHAPES = ("cloud", "streak", "cell", "tile", "dot")


def _look(m):
    """What mat() was told about a material (empty for materials made elsewhere)."""
    return json.loads(m.get("mk_args", "{}")) if m else {}


def _size_hint():
    """Largest dimension of the subject as far as common.py has said it: wear, clouds and stains are sized by it."""
    q = [float(v) for v in _S["ref"]["size"]] if _S["ref"] else []
    if _S["spec"] and _S["spec"].get("size"):
        q += [float(v) for v in _S["spec"]["size"] if v]
    return max(q) if q else 0.4


def layer(shape, size, color=None, amount=0.6, relief=0.0, rough=0.0, cover=0.4, soft=0.5, along="long", gap=None, shift=0.5, vary=0.0, metal=None):
    """One layer of structure for mat(layers=[...]), described the way you see it. All sizes in metres, measured on a photo.
    shape: "cloud" soft irregular patches, size = their width | "dot" round spots or pits, size = diameter | "streak" fibres, grain, brushing: size = (length, width)
           "cell" pebbles, scales, cracks: closed cells with lines between, size = width of a cell, gap = width of the lines | "tile" a regular pattern: size = (width, height), gap = width of the joints.
    color = "#hex" of the patches / fibres / lines / joints, amount = how strongly it covers 0..1, cover = share of the surface they take 0..1 (cloud, dot, streak), soft = 0 sharp .. 1 blurred edge.
    relief = height in metres: positive stands out, negative is sunk. rough = added there (negative: shinier). metal = 0 or 1 where the layer lies, when it differs.
    along = "X", "Y", "Z" or "long" (the longest side of each part). shift = offset of every second row of tiles (0 = straight). vary = how much single cells or tiles differ in tone 0..1."""
    if shape not in _SHAPES:
        raise ValueError(f"layer: shape must be one of {', '.join(_SHAPES)}, got {shape!r}")
    two = hasattr(size, "__len__")
    if shape in ("streak", "tile") and not two:
        raise ValueError(f'layer("{shape}"): size needs two numbers: ' + ("(length, width) of the fibres" if shape == "streak" else "(width, height) of one tile"))
    if two and shape not in ("streak", "tile"):
        size = max(size)
    if along not in ("X", "Y", "Z", "long"):
        raise ValueError('layer: along must be "X", "Y", "Z" or "long"')
    if color is not None:
        _rgb(color)
    return dict(shape=shape, size=[float(v) for v in size] if hasattr(size, "__len__") else float(size), color=color, amount=float(amount), relief=float(relief), rough=float(rough), cover=float(cover), soft=float(soft),
                along=along, gap=gap, shift=float(shift), vary=float(vary), metal=metal)


def _roomiest(q):
    """Largest upright rectangle of True in a mask -> (x0, y0, x1, y1) or None."""
    k = max(1, max(q.shape) // 220)
    h, w = q.shape[0] // k, q.shape[1] // k
    if not h or not w:
        return None
    q = q[:h * k, :w * k].reshape(h, k, w, k).all((1, 3))
    best, hi = (0, None), np.zeros(w + 1, int)
    for y in range(h):
        hi[:w] = np.where(q[y], hi[:w] + 1, 0)
        st = []
        for x in range(w + 1):
            x0 = x
            while st and st[-1][1] >= hi[x]:
                x0, t = st.pop()
                if t * (x - x0) > best[0]:
                    best = (t * (x - x0), (x0 * k, (y - t + 1) * k, x * k, (y + 1) * k))
            st.append((x0, int(hi[x])))
    return best[1]


def _patch_of(sw):
    """The piece of a photo that swatch= names -> linear RGB, metres per pixel, share of it that lies on the object."""
    if hasattr(sw, "__len__") and len(sw) == 4 and all(isinstance(v, (int, float)) for v in sw):
        r = _S["ref"]
        if not r:
            raise ValueError('swatch=(left, bottom, right, top) is a piece of the main photo: call reference(...) first. A piece of another photo: swatch=("refs/other.jpg", (x0, y0, x1, y1) in pixels, width of that piece in metres)')
        (xa, xb), (ya, yb) = _metric_px(r, (sw[0], sw[1]), (sw[2], sw[3]))
        a, m, mpp = r["a"], r["mask"], 1.0 / r["ppm"]
        box, src = (min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)), r["image"]
    elif hasattr(sw, "__len__") and len(sw) == 3 and isinstance(sw[0], str) and hasattr(sw[1], "__len__") and len(sw[1]) == 4:
        src = sw[0] if os.path.isabs(sw[0]) else os.path.join(_S["project"] or os.getcwd(), sw[0])
        if not os.path.exists(src):
            raise FileNotFoundError(f"swatch: photo not found: {src}")
        a, m = _photo(src)
        box = (min(sw[1][0], sw[1][2]), min(sw[1][1], sw[1][3]), max(sw[1][0], sw[1][2]), max(sw[1][1], sw[1][3]))
        mpp = float(sw[2]) / max(1.0, box[2] - box[0])
    else:
        raise ValueError('swatch must be (left, bottom, right, top) in metres on the main photo, or ("refs/other.jpg", (x0, y0, x1, y1) in pixels, width of that piece in metres)')
    x0, y0, x1, y1 = max(0, int(box[0])), max(0, int(box[1])), min(a.shape[1], int(math.ceil(box[2]))), min(a.shape[0], int(math.ceil(box[3])))
    if x1 - x0 < 32 or y1 - y0 < 32:
        raise ValueError(f"swatch: this piece is only {max(0, x1 - x0)} x {max(0, y1 - y0)} pixels of the photo. It needs at least 32, better 200 and more: take a larger piece or a closer photo.")
    on = float(m[y0:y1, x0:x1].mean()) if m is not None else 1.0
    if on < 0.99:  # background in the piece would come back as a row of patches: keep the largest clean rectangle
        g = _roomiest(_grow(m, -max(1, int(0.003 * max(m.shape))))[y0:y1, x0:x1])
        if g and g[2] - g[0] >= 32 and g[3] - g[1] >= 32 and (g[2] - g[0]) * (g[3] - g[1]) > 0.15 * (x1 - x0) * (y1 - y0):
            x0, y0, x1, y1, on = x0 + g[0], y0 + g[1], x0 + g[2], y0 + g[3], 1.0
    g = _between_edges(_to_lin(a[y0:y1, x0:x1]).astype(np.float32)) if not os.environ.get("MK_NOEDGE") else [0, 0, x1 - x0, y1 - y0]
    if g != [0, 0, x1 - x0, y1 - y0]:
        t_ = f"swatch {os.path.basename(src)}: a joint, rim or seam runs through this piece. Only the plain part of it was used: pixels ({x0 + g[0]}, {y0 + g[1]}, {x0 + g[2]}, {y0 + g[3]}). A larger plain piece gives a better surface."
        if t_ not in _S["notes"]:
            _S["notes"].append(t_)
        x0, y0, x1, y1 = x0 + g[0], y0 + g[1], x0 + g[2], y0 + g[3]
    return _to_lin(a[y0:y1, x0:x1]).astype(np.float32), mpp, on, f"{src}|{x0},{y0},{x1},{y1}"


def _between_edges(p):
    # (x0, y0, x1, y1) of the largest part of a photo piece that no straight edge runs through
    L = np.log(np.maximum(p, 1e-4) + 0.01).astype(np.float32)
    box = [0, 0, p.shape[1], p.shape[0]]
    for _ in range(2):
        for ax in (0, 1):  # 0 = edges that run across, 1 = upright ones
            q = L[box[1]:box[3], box[0]:box[2]]
            q = q if ax == 0 else q.transpose(1, 0, 2)
            n = len(q)
            w = max(3, int(0.045 * n))
            if n < 40 or q.shape[1] < 16:
                continue
            thirds = np.array_split(np.arange(q.shape[1]), 4)
            V = np.stack([np.median(q[:, t], 1) for t in thirds])  # an edge runs through all four strips, a knot or a stain does not
            C = np.concatenate([np.zeros((4, 1, 3)), np.cumsum(V, 1)], 1)
            y = np.arange(w, n - w)
            J = (C[:, y + w] - C[:, y]) / w - (C[:, y] - C[:, y - w]) / w
            J = np.where((np.sign(J.sum(0)) == np.sign(J)).all(0)[None], np.abs(J), 0).min(0).mean(1)
            peaks = []
            for i_ in np.argsort(-J):
                if J[i_] > 0 and all(abs(i_ - k_) > 1.5 * w for k_ in peaks):
                    peaks.append(int(i_))
                if len(peaks) == 9:
                    break
            if len(peaks) < 2:
                continue
            usual = float(np.median(J[peaks[2:]])) if len(peaks) > 4 else 0.0
            cut = [int(y[k_]) for k_ in peaks if J[k_] > max(0.22, 2.4 * usual)]
            if not cut or len(cut) > 4:  # many alike: that is the pattern itself
                continue
            e = [0] + sorted(cut) + [n]
            a_, b_ = max(((c0 + (w if c0 else 0), c1 - (w if c1 < n else 0)) for c0, c1 in zip(e, e[1:])), key=lambda v: v[1] - v[0])
            if b_ - a_ < max(24, 0.25 * n):
                continue
            if ax == 0:
                box[1], box[3] = box[1] + a_, box[1] + b_
            else:
                box[0], box[2] = box[0] + a_, box[0] + b_
    return box


def _shrink(a, k):
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k, *a.shape[2:]).mean((1, 3)) if k > 1 else a


def _even_light(p):
    """Takes the broad light and shadow out of a patch, so that only the surface itself is left."""
    L = np.maximum(p @ np.array((0.3, 0.6, 0.1), np.float32), 1e-4)
    k = max(1, min(L.shape) // 40)
    q = _shrink(L, k)
    lo = _blur(q.astype(np.float32), 0.22 * min(q.shape))
    Y, X = np.meshgrid(np.linspace(0, lo.shape[0] - 1.001, L.shape[0]), np.linspace(0, lo.shape[1] - 1.001, L.shape[1]), indexing="ij")
    lo = _sample(np.pad(lo, ((0, 1), (0, 1)), mode="edge"), X, Y).astype(np.float32)
    p = p * np.clip(float(np.median(L)) / np.maximum(lo, 1e-4), 0.35, 2.8)[..., None]
    L = np.maximum(p @ np.array((0.3, 0.6, 0.1), np.float32), 1e-5)
    top = 1.25 * float(np.percentile(L, 97))  # burnt-out glints are light, not surface
    return p * np.minimum(1.0, top / L)[..., None]


def _seam(E):
    """1 on the right of the cheapest path from top to bottom."""
    C = E.copy()
    for y in range(1, len(C)):
        q = np.pad(C[y - 1], 1, constant_values=1e9)
        C[y] += np.minimum(np.minimum(q[:-2], q[1:-1]), q[2:])
    x, M = int(C[-1].argmin()), np.zeros_like(E)
    for y in range(len(C) - 1, -1, -1):
        if y < len(C) - 1:
            a = max(0, x - 1)
            x = a + int(C[y, a:x + 2].argmin())
        M[y] = np.clip((np.arange(E.shape[1]) - x) / 3.0 + 0.5, 0, 1)
    return M


def _fibres(L):
    """(how clearly the structure runs one way, 0..1; its direction in degrees, 0 = across, 90 = upright, counted downwards)."""
    gy, gx = np.gradient(np.log(np.maximum(_blur(L.astype(np.float32), 1.0), 1e-4)))
    a, b, c = float((gx * gx).mean()), float((gx * gy).mean()), float((gy * gy).mean())
    return math.hypot(a - c, 2 * b) / max(1e-12, a + c), (math.degrees(0.5 * math.atan2(2 * b, a - c)) + 90) % 180


def _straighten(p, deg):
    """Turns a patch so that what ran at `deg` runs across, without empty corners."""
    if abs(deg) < 0.7:
        return p
    h, w = p.shape[:2]
    t = math.radians(deg)
    c, s = math.cos(t), abs(math.sin(t))
    f = min(1.0, w / (w * c + h * s), h / (w * s + h * c))
    W, H = max(8, int(f * w)), max(8, int(f * h))
    Y, X = np.meshgrid(np.arange(H) - H / 2, np.arange(W) - W / 2, indexing="ij")
    return _sample(p, (X * c - Y * math.sin(t) + w / 2).clip(0, w - 1.01), (X * math.sin(t) + Y * c + h / 2).clip(0, h - 1.01)).astype(np.float32)


def _quilt_fibres(p, rng):
    """The same for wood grain, brushed metal, cloth ribs, hair: fibres run across and are never cut. Rows of full length, joined only between the fibres."""
    h, w = p.shape[:2]
    P = np.concatenate([p, p[:, ::-1]], 1)  # mirrored at its ends every fibre goes on
    N = P.shape[1]
    sh = max(6, min(int(0.30 * h), N // 3))
    ky = max(3, round(N / sh))
    sh = max(5, min(round(N / ky), int(0.74 * h)))
    ky = max(3, round(N / sh))
    oh = max(4, min(sh // 2, h - sh - 1))
    bh, M_ = sh + oh, ky * sh
    out = np.zeros((M_ + oh, N, 3), np.float32)
    for j in range(ky + 1):
        n = 60
        ys, xs = rng.integers(0, h - bh + 1, n), rng.integers(0, N, n)
        T = out[j * sh:j * sh + bh]
        if j == ky:
            T = out[M_:M_ + oh]
        B = [np.roll(P[y:y + bh][: len(T)], x, 1) for y, x in zip(ys, xs)]
        if j:
            e = np.array([((b[:oh] - T[:oh]) ** 2).sum() for b in B])
            b = B[int(rng.choice(np.where(e <= 1.05 * e.min() + 1e-12)[0]))]
            if j == ky:
                break
            M = np.ones((len(T), N), np.float32)
            M[:oh] = _seam(((b[:oh] - T[:oh]) ** 2).sum(2).T).T
            out[j * sh:j * sh + bh] = T * (1 - M[..., None]) + b * M[..., None]
        else:
            out[:bh] = B[0]
    a, z = out[:oh], out[M_:M_ + oh]  # what follows the last row continues at the first one
    M = _seam(((a - z) ** 2).sum(2).T).T[..., None]
    return np.concatenate([z * (1 - M) + a * M, out[oh:M_]], 0)


def _quilt(p, n, bh, bw, rng):
    """A larger square piece with the same structure that repeats without an edge: overlapping blocks, joined where the seam shows least."""
    h, w = p.shape[:2]
    oh, ow = max(4, bh // 4), max(4, bw // 4)
    sh, sw = bh - oh, bw - ow
    kx = max(2, math.ceil(n / sw))
    N = kx * sw
    ky = max(2, round(N / sh))
    M_ = ky * sh
    out = np.zeros((M_ + bh, N + bw, 3), np.float32)
    ih, iw = np.arange(bh), np.arange(bw)

    for j in range(ky + 1):
        for i in range(kx + 1):
            T = out[j * sh:j * sh + bh, i * sw:i * sw + bw]
            ys, xs = rng.integers(0, h - bh + 1, 90), rng.integers(0, w - bw + 1, 90)
            e = np.zeros(90)
            if i:
                e += ((p[ys[:, None, None] + ih[None, :, None], xs[:, None, None] + iw[None, None, :ow]] - T[None, :, :ow]) ** 2).sum((1, 2, 3))
            if j:
                e += ((p[ys[:, None, None] + ih[None, :oh, None], xs[:, None, None] + iw[None, None, :]] - T[None, :oh]) ** 2).sum((1, 2, 3))
            c = rng.choice(np.where(e <= 1.12 * e.min() + 1e-12)[0])
            B = p[ys[c]:ys[c] + bh, xs[c]:xs[c] + bw]
            M = np.ones((bh, bw), np.float32)
            if i:
                M[:, :ow] = _seam(((B[:, :ow] - T[:, :ow]) ** 2).sum(2))
            if j:
                M[:oh] = np.minimum(M[:oh], _seam(((B[:oh] - T[:oh]) ** 2).sum(2).T).T)
            out[j * sh:j * sh + bh, i * sw:i * sw + bw] = T * (1 - M[..., None]) + B * M[..., None]
    for L_, o in ((N, ow), (M_, oh)):  # what follows the last column continues at the first one
        a, z = out[:, :o], out[:, L_:L_ + o]
        M = _seam(((a - z) ** 2).sum(2))[..., None]
        out = np.concatenate([z * (1 - M) + a * M, out[:, o:L_]], 1).transpose(1, 0, 2)
    return out


def _tile_of(sw):
    """Endless texture from a piece of photo -> (image, width of one repeat in metres, median colour, fibres: 0 none, 1 across, 2 upright in the photo). 0.4 in the image = the median colour."""
    import hashlib
    p, mpp, on, key = _patch_of(sw)
    k = max(1, min(p.shape[:2]) // 420, math.ceil(max(p.shape[:2]) / 1000))
    p, mpp = _shrink(p, k), mpp * k
    p = _even_light(p)
    med = np.maximum(np.median(p.reshape(-1, 3), 0), 1e-4)
    # broad patches would show as a pattern when the piece repeats: keep a third of them
    q = max(1, min(p.shape[:2]) // 60)
    lo = np.stack([_blur(_shrink(p[..., i_], q).astype(np.float32), 0.09 * min(p.shape[:2]) / q) for i_ in range(3)], 2)
    Y, X = np.meshgrid(np.linspace(0, lo.shape[0] - 1.001, p.shape[0]), np.linspace(0, lo.shape[1] - 1.001, p.shape[1]), indexing="ij")
    lo = _sample(np.pad(lo, ((0, 1), (0, 1), (0, 0)), mode="edge"), X, Y)
    p = (p * np.clip(med / np.maximum(lo, 1e-4), 0.25, 4.0) ** 0.67).astype(np.float32)
    L = p @ np.array((0.3, 0.6, 0.1), np.float32)
    dev = float(np.std(L) / max(1e-4, L.mean()))
    coh, deg = _fibres(L)
    deg = (deg + 45) % 180 - 45  # -45 .. 45 runs across, 45 .. 135 upright
    run_ = 0 if coh <= 0.28 else 1 if abs(deg) < 28 else 2 if abs(deg - 90) < 28 else 0  # fibres: always stored running across
    hs = hashlib.md5((key + "|9").encode()).hexdigest()[:12]
    nm = "mk_tile_" + hs
    im = bpy.data.images.get(nm)
    f = os.path.join(os.path.dirname(key.split("|")[0]), "tiles", hs + ".npy")
    if im is None:
        if os.path.exists(f):
            t = np.load(f).astype(np.float32)
        else:
            h_, w_ = p.shape[:2]
            if run_:
                t = _quilt_fibres(_straighten(p.transpose(1, 0, 2) if run_ == 2 else p, 90 - deg if run_ == 2 else deg), np.random.default_rng(3))
            else:
                t = _quilt(p, min(1300, max(2.1 * min(h_, w_), 1.25 * max(h_, w_), min(620, 5.5 * min(h_, w_)))), min(h_, max(16, int(0.38 * h_))), min(w_, max(16, int(0.38 * w_))), np.random.default_rng(3))
            t = t / med
            lt_ = np.maximum(t @ np.array((0.3, 0.6, 0.1), np.float32), 1e-3)[..., None]
            k_ = float(np.interp(float(med @ (0.3, 0.6, 0.1)), (0.01, 0.05, 0.25), (1.10, 1.22, 1.8)))  # in dark places a photo has coloured specks that are not there
            t = np.clip(np.clip(t / lt_, 1 / k_, k_) * lt_ * 0.4, 0, 1)
            try:
                os.makedirs(os.path.dirname(f), exist_ok=True)
                np.save(f, t.astype(np.float16))
            except OSError:
                pass
        im = bpy.data.images.new(nm, t.shape[1], t.shape[0], alpha=False)
        px = np.ones(t.shape[:2] + (4,), np.float32)
        px[..., :3] = _to_srgb(t)
        im.pixels.foreach_set(px[::-1].ravel())
        im.update()
        im.pack()
    if on < 0.9:
        _S["notes"].append(f"swatch {tuple(sw) if not isinstance(sw[0], str) else sw[0]}: {100 * (1 - on):.0f} % of this piece is not on the object but background. Take a piece inside the green line.")
    return im, im.size[0] * mpp, tuple(float(v) for v in med), run_


_HELP = ('mat("NAME", "#hex", metal=0 or 1, rough=0 mirror .. 1 chalk). Say what you SEE: metal=1 only for bare metal; rough = how blurred lamps and windows look in it; '
         'lacquer= clear gloss on top; clear= see-through; soft= light glows inside; fuzz= fine fibres; glow= shines itself; hair=True for coats; '
         'swatch=(left, bottom, right, top) takes the real structure from that piece of the main photo; layers=[layer(...)] builds a structure you describe. mk.swatch(project, crop=(left, bottom, right, top)) measures all this for you.')


def mat(name, color=None, metal=0.0, rough=0.5, lacquer=0.0, clear=0.0, soft=0.0, fuzz=0.0, glow=0.0, hair=False, swatch=None, layers=(), wear=0.0, under=None, under_metal=0.0, dirt=0.25, fade=None,
        photo=0.0, photo_side="near", photo_rest="auto", ior=1.5, bump=1.0, vary=1.0, along=None, _ax=None, _dir=None, _edge=False, _hair=False, **other):
    """A material, described by what you see on the real thing. There are no ready-made ones.
    color = "#hex" of the clean surface in even light (leave it out with swatch=: it is measured). metal = 1 bare metal (mirrors in its own colour), 0 everything else, painted metal too.
    rough = how blurred lamps and windows look in the surface: 0.03 perfect mirror, 0.2 outline still clear, 0.35 soft blob, 0.5 only a sheen, 0.8 none. lacquer 0..1 = clear gloss on top of the colour (varnish, glaze).
    clear 0..1 = see-through, with ior = 1.33 .. 2.4. soft 0..1 = light enters and glows inside. fuzz 0..1 = pale rim of tiny fibres. glow = shines by itself, strength. hair=True = surface under fur().
    swatch = (left, bottom, right, top) in metres on the main photo, or ("refs/other.jpg", (x0, y0, x1, y1) pixels, width in metres): the real structure of that piece, without its light and shadow, continued without
    end over every side of the part. Give a plain piece without edges or details. along = "long": grain and lines run along the longest side of each part; "X", "Y", "Z"; None: as in the photo. Where fibres are cut across, their ends show by themselves.
    layers = [layer(...), ...]: structure you describe yourself, when no photo shows it closely enough.
    wear 0..1 = rubbed edges, scratches, uneven sheen: 0.2 light use, 0.5 old tool. under = "#hex" that shows where it is rubbed off, under_metal=1 when that is bare metal. dirt 0..1 = dark crevices.
    fade = (axis, "#hex", start, end) or a list of them: blends to another colour between two positions. axis X/Y/Z = world metres, T = 0..1 along a tube/loft/skin.
    photo = 0..1: the main photo itself laid straight onto the part, spot by spot: the part must lie exactly on the photo. photo_side = "near", or "both" when the far side looks the same: mirrored onto it.
    photo_rest = (left, bottom, right, top): a plain patch repeated over all sides the photo does not show; "auto" finds one for hair, skin and cloth; None = plain colour.
    bump = strength of all relief, vary = natural unevenness 0..1."""
    if other or (isinstance(color, str) and not re.fullmatch(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", color.strip())):
        bad = ", ".join(f"{k_}=" for k_ in other) or repr(color)
        raise ValueError(f"mat {name!r}: {bad} is not known. There are no ready-made materials. " + _HELP)
    if isinstance(metal, str) or isinstance(rough, str):
        raise ValueError(f"mat {name!r}: metal and rough are numbers. " + _HELP)
    if color is None and swatch is None:
        raise ValueError(f"mat {name!r}: give color= or swatch=. " + _HELP)
    layers = [layers] if isinstance(layers, dict) else list(layers or [])
    if any(not isinstance(q, dict) or "shape" not in q for q in layers):
        raise ValueError(f'mat {name!r}: layers must be a list of layer(...) calls, for instance layers=[layer("streak", (0.08, 0.002), "#hex", relief=-0.0001)]')
    for k_, v_ in (("metal", metal), ("rough", rough), ("lacquer", lacquer), ("clear", clear), ("soft", soft), ("fuzz", fuzz), ("wear", wear), ("dirt", dirt or 0), ("photo", photo or 0)):
        if not 0 <= float(v_) <= 1:
            raise ValueError(f"mat {name!r}: {k_}={v_} must lie between 0 and 1")
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.node_tree.nodes.clear()
    tile = _tile_of(swatch) if swatch is not None else None
    if color is None:
        color = _metal_colour(swatch) if float(metal) > 0.5 else _hexof(_to_srgb(np.array(tile[2])))
    args = dict(color=color, metal=metal, rough=rough, lacquer=lacquer, clear=clear, soft=soft, fuzz=fuzz, glow=glow, hair=bool(hair or _hair), swatch=swatch, layers=layers, wear=wear, under=under, under_metal=under_metal, dirt=dirt,
                fade=fade, photo=photo, photo_side=photo_side, photo_rest=photo_rest, ior=ior, bump=bump, vary=vary, along=along)
    m["mk_args"] = json.dumps(args)
    hair, dm, r, S_ = bool(hair or _hair), float(metal), float(rough), _size_hint()
    organic = hair or soft >= 0.1
    c = _rgb(color)
    g = _N(m)
    out = g.new("ShaderNodeOutputMaterial")
    out.location = (300, 200)
    b = g.new("ShaderNodeBsdfPrincipled", {"Base Color": c + (1,), "Roughness": r, "Metallic": dm, "IOR": float(ior)})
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

    def times(v, k):
        return g.new("ShaderNodeVectorMath", {0: v if isinstance(v, bpy.types.NodeSocket) else tuple(v)[:3], "Scale": k}, operation="SCALE").outputs[0]

    # object coordinates in metres, shifted per object so repeated parts differ
    own = lambda v: v if not _dir else g.new("ShaderNodeVectorRotate", {"Vector": v, "Rotation": tuple(Vector(_dir).rotation_difference(Vector((1, 0, 0))).to_euler())}, rotation_type="EULER_XYZ").outputs[0]
    co = own(g.new("ShaderNodeTexCoord").outputs["Object"])  # _dir = the long direction of a slanting part: it becomes X
    rnd = g.new("ShaderNodeObjectInfo").outputs["Random"]
    vec = g.new("ShaderNodeVectorMath", {0: co, 1: g.new("ShaderNodeVectorMath", {0: (37.1, 17.3, 51.7), "Scale": rnd}, operation="SCALE").outputs[0]}, operation="ADD").outputs[0]
    f = 0.4 / S_  # 1 for something 40 cm large
    H = []  # relief, in metres

    def axis_of(q):
        return "XYZ".index((_ax or "X") if q == "long" else q or "X")

    # nothing real is perfectly even
    if hair:
        setin("Base Color", g.ramp(g.noise(vec, 18 * f, 5), [(0.3, _shades(c, 1 - 0.18 * vary)), (0.7, _shades(c, 1 + 0.08 * vary))]))
    elif vary and clear < 0.3 and not glow:
        k_ = (0.5 if tile else 1.0) * vary * (1.6 if dm > 0.5 and r >= 0.3 else 1.0)
        setin("Base Color", times(c, g.remap(g.noise(vec, 14 * f, 7, 0.68), 1 - 0.07 * k_, 1 + 0.06 * k_)))
        if r > 0.02:
            setin("Roughness", g.remap(g.noise(vec, 10 * f, 4), max(0.0, r - 0.05 * vary * min(1.0, r / 0.3)), min(1.0, r + 0.05 * vary * min(1.0, r / 0.3))))
        if r > 0.15:
            H.append(g.math("MULTIPLY", g.noise(vec, 1300 * f, 2), 1.5e-5 / f))
    if tile:
        im_, wide_, med_, run_ = tile
        r_ = _S["ref"] if swatch is not None and not isinstance(swatch[0], str) else None
        F = axis_of(along) if along else (r_["up"] if r_ else 2) if run_ == 2 else r_["ax"] if r_ else 0  # what runs across in the picture runs along this axis
        sep_, nor_ = g.new("ShaderNodeSeparateXYZ", {0: vec}).outputs, g.new("ShaderNodeSeparateXYZ", {0: own(g.new("ShaderNodeTexCoord").outputs["Normal"])}).outputs
        pw_ = [g.math("POWER", g.math("ABSOLUTE", nor_[i_]), 9.0) for i_ in range(3)]
        sum_ = g.math("ADD", g.math("ADD", pw_[0], pw_[1]), g.math("ADD", pw_[2], 1e-6))
        tex_ = swap_ = None
        for i_ in range(3):  # one flat picture for each pair of sides
            u_, v_ = (F, 3 - F - i_) if i_ != F else [q for q in range(3) if q != F]
            # fibres cut across show their ends: dots instead of lines
            uv_ = g.new("ShaderNodeCombineXYZ", {0: g.math("MULTIPLY", sep_[u_], (7.0 if run_ and i_ == F else 1.0) / wide_), 1: g.math("MULTIPLY", sep_[v_], 1.0 / wide_)}).outputs[0]
            tx = g.new("ShaderNodeTexImage", {0: uv_}, interpolation="Cubic")
            tx.image = im_
            t2_ = g.new("ShaderNodeTexImage", {0: g.new("ShaderNodeVectorMath", {0: g.new("ShaderNodeVectorMath", {0: uv_, 1: (-1.0, 1.0, 1.0)}, operation="MULTIPLY").outputs[0], 1: (0.37, 0.61, 0.0)}, operation="ADD").outputs[0]}, interpolation="Cubic", extension="REPEAT")
            t2_.image = im_
            if swap_ is None:
                swap_ = g.new("ShaderNodeMapRange", {0: g.noise(vec, 1.7 / wide_, 4, 0.6), 1: 0.47, 2: 0.53, 3: 0.0, 4: 1.0}, interpolation_type="SMOOTHSTEP").outputs[0]
            part_ = times(tx.outputs["Color"] if run_ else g.mixc(swap_, tx.outputs["Color"], t2_.outputs["Color"]), g.math("DIVIDE", pw_[i_], sum_))
            tex_ = part_ if tex_ is None else g.new("ShaderNodeVectorMath", {0: tex_, 1: part_}, operation="ADD").outputs[0]
        lum_ = g.math("MULTIPLY", g.new("ShaderNodeVectorMath", {0: tex_, 1: (0.3, 0.6, 0.1)}, operation="DOT_PRODUCT").outputs["Value"], 1.0 / 0.4)
        if dm > 0.5:  # on metal the light and dark of a photo is mostly mirrored: keep only its fine part
            setin("Base Color", times(socket("Base Color"), g.math("MINIMUM", g.math("MAXIMUM", g.math("POWER", lum_, 0.5), 0.55), 1.35)))
        else:
            tint_ = times(g.new("ShaderNodeVectorMath", {0: socket("Base Color"), 1: tex_}, operation="MULTIPLY").outputs[0], 1.0 / 0.4)
            e_ = float(np.interp(0.3 * c[0] + 0.6 * c[1] + 0.1 * c[2], (0.02, 0.10), (0.55, 1.0)))
            if e_ < 0.98:
                tint_ = times(tint_, g.math("POWER", g.math("MINIMUM", g.math("MAXIMUM", lum_, 0.15), 4.0), e_ - 1.0))
            setin("Base Color", tint_)
        flat_ = g.math("MINIMUM", g.math("MAXIMUM", lum_, 0.2), 1.8)
        setin("Roughness", g.math("MINIMUM", g.math("MAXIMUM", g.math("ADD", socket("Roughness"), g.math("MULTIPLY", g.math("SUBTRACT", 1.0, flat_), 0.16)), 0.02), 1.0))
        calm_ = 0.35 if dm > 0.5 else float(np.interp(r, (0.10, 0.30, 0.42, 0.60), (0.12, 0.45, 0.80, 1.0))) * (1 - 0.6 * min(1.0, float(lacquer)))
        H.append(g.math("MULTIPLY", flat_, float(np.clip(0.0010 * wide_, 1e-5, 4e-3)) * calm_))
    for q in layers:
        sh_, sz, ax, sf = q["shape"], q["size"], axis_of(q["along"]), float(np.clip(q["soft"], 0.0, 1.0))
        each = None
        if sh_ in ("cloud", "dot", "streak"):
            wd, ln = (sz[1], sz[0]) if sh_ == "streak" else (sz, sz)
            s_ = [0.55 / wd] * 3
            s_[ax] = 0.55 / ln if sh_ == "streak" else s_[ax]
            n = g.noise(g.new("ShaderNodeVectorMath", {0: vec, 1: tuple(s_)}, operation="MULTIPLY").outputs[0], 1.0, {"cloud": 6.0, "streak": 3.0, "dot": 0.0}[sh_], 0.6, 0.5 if sh_ == "cloud" else 0.0)
            sp_ = {"cloud": 0.10, "streak": 0.11, "dot": 0.15}[sh_]
            t_ = 0.5 + sp_ * __import__("statistics").NormalDist().inv_cdf(float(np.clip(1 - q["cover"], 0.01, 0.99)))
            w_ = sp_ * (0.06 + 1.5 * sf)
            on_ = g.new("ShaderNodeMapRange", {0: n, 1: t_ - w_, 2: t_ + w_, 3: 0.0, 4: 1.0}, interpolation_type="SMOOTHSTEP").outputs[0]
        elif sh_ == "cell":
            gp = float(q["gap"] or 0.12 * sz)
            d_ = g.new("ShaderNodeTexVoronoi", {"Vector": vec, "Scale": 1.0 / sz}, feature="DISTANCE_TO_EDGE").outputs[0]
            on_ = g.new("ShaderNodeMapRange", {0: d_, 1: 0.5 * gp / sz * (1 - sf), 2: 0.5 * gp / sz * (1 + 2 * sf) + 1e-4, 3: 1.0, 4: 0.0}, interpolation_type="SMOOTHSTEP").outputs[0]
            if q["vary"]:
                each = g.new("ShaderNodeSeparateColor", {0: g.new("ShaderNodeTexVoronoi", {"Vector": vec, "Scale": 1.0 / sz}).outputs["Color"]}).outputs[0]
        else:  # u = x + y works on any upright wall; floors use x, y directly
            gp = float(q["gap"] if q["gap"] is not None else 0.03 * min(sz))
            sep = g.new("ShaderNodeSeparateXYZ", {0: co}).outputs
            up_ = g.math("GREATER_THAN", g.math("ABSOLUTE", g.new("ShaderNodeSeparateXYZ", {0: g.new("ShaderNodeNewGeometry").outputs["Normal"]}).outputs[2]), 0.7)
            no_ = g.math("SUBTRACT", 1.0, up_)
            uv = g.new("ShaderNodeCombineXYZ", {0: g.math("ADD", sep[0], g.math("MULTIPLY", sep[1], no_)), 1: g.math("ADD", g.math("MULTIPLY", sep[2], no_), g.math("MULTIPLY", sep[1], up_))}).outputs[0]
            br = g.new("ShaderNodeTexBrick", {"Vector": uv, "Color1": (0, 0, 0, 1), "Color2": (1, 1, 1, 1), "Mortar": (0.5, 0.5, 0.5, 1), "Scale": 1.0, "Mortar Size": gp / 2, "Mortar Smooth": sf, "Brick Width": sz[0] + gp, "Row Height": sz[1] + gp})
            br.offset = q["shift"]
            on_ = br.outputs[1]
            if q["vary"]:
                each = g.new("ShaderNodeSeparateColor", {0: br.outputs[0]}).outputs[0]
        if each is not None:
            setin("Base Color", times(socket("Base Color"), g.new("ShaderNodeMapRange", {0: each, 1: 0.0, 2: 1.0, 3: 1 - 0.5 * q["vary"], 4: 1 + 0.4 * q["vary"]}).outputs[0]))
        if q["color"]:
            setin("Base Color", g.mixc(g.math("MULTIPLY", on_, min(1.0, q["amount"])), socket("Base Color"), _rgb(q["color"])))
        if q["rough"]:
            setin("Roughness", g.math("MINIMUM", g.math("MAXIMUM", g.math("ADD", socket("Roughness"), g.math("MULTIPLY", on_, q["rough"])), 0.02), 1.0))
        if q["metal"] is not None:
            m0 = socket("Metallic")
            setin("Metallic", g.math("ADD", g.math("MULTIPLY", m0, g.math("SUBTRACT", 1.0, on_)), g.math("MULTIPLY", on_, float(q["metal"]))))
        if q["relief"]:
            H.append(g.math("MULTIPLY", on_, q["relief"]))
    if dm > 0.5 and wear > 0:
        k_ = min(1.0, wear / 0.2) * (0.5 if photo else 1.0)
        H.append(g.math("MULTIPLY", g.noise(vec, 13 * f, 2, 0.4), 4e-4 / f * min(1.0, wear / 0.3)))  # used sheet metal is never quite flat: what it mirrors wobbles a little
        # hairline scratches in two directions, broken up so that they do not cover everything
        m1 = 0.0
        for a_, b_ in (((90.0, 1500.0, 260.0), 0.0), ((520.0, 900.0, 70.0), 7.7)):
            q = g.new("ShaderNodeVectorMath", {0: g.new("ShaderNodeVectorRotate", {"Vector": vec, "Angle": 0.35 + b_}, rotation_type="AXIS_ANGLE").outputs[0], 1: tuple(x * f for x in a_)}, operation="MULTIPLY").outputs[0]
            m1 = g.math("MAXIMUM", g.remap(g.noise(q, 1.0, 1), 0.0, 1.0, 0.70, 0.76), m1)
        scr = g.math("MULTIPLY", m1, g.remap(g.noise(vec, 22 * f, 3), 0.0, 0.5 * min(1.0, 0.4 + wear), 0.45, 0.65))
        setin("Base Color", g.mixc(scr, socket("Base Color"), tuple(min(1.0, 0.30 + 0.55 * x) for x in c)))
        # fine stains and fingerprints
        greasy, spots = g.noise(vec, 30 * f, 9, 0.74), g.noise(vec, 210 * f, 4, 0.6)
        setin("Roughness", g.math("ADD", socket("Roughness"), g.math("ADD", g.remap(greasy, -0.05 * k_, 0.08 * k_), g.remap(spots, 0.0, 0.07 * k_, 0.56, 0.70))))
    if lacquer:
        setin("Coat Weight", float(lacquer))
        setin("Coat Roughness", 0.05 + 0.12 * min(1.0, wear))
    if clear:
        setin("Transmission Weight", float(clear))
        m.surface_render_method = "DITHERED"
        if hasattr(m, "use_raytrace_refraction"):
            m.use_raytrace_refraction = True
    if fuzz:
        setin("Sheen Weight", float(fuzz))
        setin("Sheen Roughness", 0.5)
        setin("Sheen Tint", tuple(0.5 + 0.5 * v for v in c) + (1,))
    if glow:
        setin("Emission Color", c + (1,))
        setin("Emission Strength", float(glow))
    if soft and not hair:
        setin("Subsurface Weight", float(soft))
        setin("Subsurface Scale", float(np.clip(0.02 * S_, 0.0005, 0.02)))
        setin("Subsurface Radius", tuple(0.25 + 0.75 * v / max(c) for v in c))
    if hair and _hair:
        hi = g.new("ShaderNodeHairInfo").outputs
        # every strand slightly different, dark at the root, paler at the tip
        sh = g.math("MULTIPLY", g.remap(hi["Random"], 0.88, 1.40, 0.0, 1.0), g.remap(hi["Intercept"], 0.62, 1.22, 0.0, 0.80))
        setin("Sheen Weight", 0.0)
        setin("Specular IOR Level", 0.35)
        setin("Roughness", 0.42)
    elif hair:
        H.append(g.math("MULTIPLY", g.noise(g.new("ShaderNodeVectorMath", {0: vec, 1: (420 * f, 420 * f, 60 * f)}, operation="MULTIPLY").outputs[0], 1.0, 3), 0.0028 / f))
        setin("Sheen Weight", 0.25)
        setin("Sheen Tint", c + (1,))
    if H and bump > 0 and not _hair:
        h_ = H[0]
        for q in H[1:]:
            h_ = g.math("ADD", h_, q)
        setin("Normal", g.new("ShaderNodeBump", {"Strength": 1.0, "Distance": float(bump), "Height": h_}).outputs[0])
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
        if _misfit_rule(args, c):  # mk_fold = (from, width, 1 across | 2 up): only this stretch of the photo shows the right material
            fo_ = g.new("ShaderNodeSeparateXYZ", {0: g.new("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="mk_fold").outputs["Vector"]}).outputs
            fold = lambda q, n: g.math("ADD", g.math("MULTIPLY", q, g.math("SUBTRACT", 1.0, n)), g.math("MULTIPLY", g.math("ADD", fo_[0], g.math("PINGPONG", g.math("SUBTRACT", q, fo_[0]), fo_[1])), n))
            u_, v_ = (fold(q, g.math("SUBTRACT", 1.0, g.math("MINIMUM", g.math("ABSOLUTE", g.math("SUBTRACT", fo_[2], w)), 1.0))) for q, w in ((u_, 1.0), (v_, 2.0)))
        ti = g.new("ShaderNodeTexImage", {0: g.new("ShaderNodeCombineXYZ", {0: u_, 1: v_}).outputs[0]}, interpolation="Cubic", extension="EXTEND")
        hi_, lo_ = max(c), min(c)
        own_cast = hi_ > 0.012 and hi_ - lo_ > 0.3 * hi_ and max(c[1], c[2]) > 1.05 * c[0]  # a coat that really is blue or green
        warm_ = (organic or dm < 0.5 and hi_ < 0.06) and not own_cast
        warm_ = (2 if hair else 1) if warm_ else 0
        shiny = dm > 0.5 and hi_ > 0.10 and r < 0.5
        warm_ = 3 if shiny else warm_
        m["mk_warm"] = warm_
        ti.image = _photo_image(rf, warm_)
        nn = g.new("ShaderNodeAttribute", attribute_name="mk_n").outputs["Vector"] if _hair else g.new("ShaderNodeNewGeometry").outputs["Normal"]
        dep = 3 - rf["ax"] - rf["up"]
        face_ = g.new("ShaderNodeSeparateXYZ", {0: nn}).outputs[dep]
        near_ = photo_side != "both"
        if photo_rest == "auto" and (tile or not (organic or fuzz > 0)):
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
        if not organic:
            if shiny:
                sp_ = g.new("ShaderNodeSeparateColor", {0: pic_}).outputs[0]
                setin("Roughness", g.math("MINIMUM", g.math("MAXIMUM", g.math("ADD", socket("Roughness"), g.math("MULTIPLY", amt, g.math("MULTIPLY", g.math("SUBTRACT", 1.0, g.math("MULTIPLY", sp_, 2.0)), 0.30))), 0.03), 0.9))
                pic_ = g.new("ShaderNodeVectorMath", {0: pic_, 1: tuple(2 * v for v in c)}, operation="MULTIPLY").outputs[0]
                if bump > 0:  # scratches and stamped marks catch the light
                    nb_ = {"Strength": 0.35 * min(1.0, bump), "Distance": 0.0004, "Height": g.math("MULTIPLY", sp_, amt)}
                    if b.inputs["Normal"].is_linked:
                        nb_["Normal"] = b.inputs["Normal"].links[0].from_socket
                    setin("Normal", g.new("ShaderNodeBump", nb_).outputs[0])
            elif not (near_ and photo_rest):  # sides the photo does not show: same tone as the side it shows
                tn_ = g.new("ShaderNodeVectorMath", {0: g.new("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="mk_tone").outputs["Vector"], 1: (1, 1, 1)}, operation="ADD").outputs[0]
                own_ = socket("Base Color")
                setin("Base Color", g.new("ShaderNodeVectorMath", {0: own_ if isinstance(own_, bpy.types.NodeSocket) else tuple(own_)[:3], 1: tn_}, operation="MULTIPLY").outputs[0])
            rule = _misfit_rule(args, c)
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
            if dm > 0.5 and not shiny and c[2] < 1.25 * max(c[0], c[1]):  # steel mirrors the blue sky; that is not its colour
                sp_ = g.new("ShaderNodeSeparateColor", {0: pic_}).outputs
                gr_ = g.math("MINIMUM", sp_[1], g.math("MULTIPLY", sp_[0], 1.05))
                pic_ = g.new("ShaderNodeCombineColor", {0: sp_[0], 1: gr_, 2: g.math("MINIMUM", sp_[2], g.math("MULTIPLY", g.math("MAXIMUM", sp_[0], gr_), 1.09))}).outputs[0]
            fine_ = float(np.clip(1.25 - rf["ppm"] / 7000.0, 0.3, 1.0))
            if r > 0.25 and not lacquer and not shiny:  # the photo has fewer pixels than the picture: fine grain in between
                e_ = (0.16 if dm > 0.5 else 0.10) * fine_
                pic_ = times(pic_, g.remap(g.noise(vec, 2300 * f, 4, 0.75), 1 - e_, 1 + e_))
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
    solid = clear < 0.3 and not glow and not (soft >= 0.3)
    if wear > 0 and solid:
        if under is not None:
            bare, br = _rgb(under), 0.30 if under_metal else 0.6
        elif dm > 0.5:
            bare, br = tuple(min(1.0, 0.45 + 0.4 * x) for x in c), 0.26
        else:
            bare, br = _shades(c, 1.45), 0.55
        # small sharp rubs, not soft clouds
        big, fine = g.noise(vec, 38 * f, 8, 0.74, 0.5), g.noise(vec, 320 * f, 5, 0.72)
        n = g.math("ADD", g.math("MULTIPLY", big, 0.55), g.math("MULTIPLY", fine, 0.45))
        # edges are mostly rubbed, open surfaces only in patches; crests of pressed ribs rub bare first
        n = g.math("ADD", n, g.math("MULTIPLY", g.math("MAXIMUM", g.new("ShaderNodeAttribute", attribute_name="mk_press").outputs["Fac"], 0.0), 0.10))
        cut0 = (0.55 - 0.22 * wear) if _edge else (0.70 - 0.13 * wear)
        w = g.math("MULTIPLY", g.remap(n, 0.0, 1.0, cut0, cut0 + (0.20 if _edge else 0.045)), 0.80 if _edge else 0.42)
        setin("Base Color", g.mixc(w, socket("Base Color"), bare))
        rs = socket("Roughness")
        setin("Roughness", g.math("ADD", g.math("MULTIPLY", rs, g.math("SUBTRACT", 1.0, w)), g.math("MULTIPLY", w, br)))
        if under is not None and float(under_metal) != dm:
            m0 = socket("Metallic")
            setin("Metallic", g.math("ADD", g.math("MULTIPLY", m0, g.math("SUBTRACT", 1.0, w)), g.math("MULTIPLY", w, float(under_metal))))
        if lacquer:
            setin("Coat Weight", g.math("MULTIPLY", float(lacquer), g.math("SUBTRACT", 1.0, w)))
    if dirt and solid and not hair:
        ao = g.new("ShaderNodeAmbientOcclusion", {"Distance": float(np.clip(0.03 * S_, 0.0004, 0.3))}).outputs["AO"]
        grime = g.math("MULTIPLY", g.remap(ao, 1.0, 0.0, 0.35, 0.95), float(dirt))
        setin("Base Color", g.mixc(grime, socket("Base Color"), tuple(x * 0.18 for x in c)))
    if dm < 0.5 and not hair and not _hair and clear < 0.3 and not glow:
        veil_ = float(os.environ.get("MK_VEIL") or 1) * (float(np.interp(r, (0.05, 0.2, 0.4, 0.6, 0.8, 0.95), (0.004, 0.010, 0.022, 0.025, 0.021, 0.016))) + 0.010 * float(lacquer) + 0.03 * float(fuzz)) * min(1.0, (float(ior) - 1) / 0.5)
        own_ = socket("Base Color")
        rich_ = float(np.clip((1 - min(c) / max(max(c), 1e-4) - 0.70) / 0.2, 0, 1)) * (1 - float(np.clip(min(c) / max(veil_, 1e-4), 0.30, 1.0)))
        if rich_ > 0.02:
            i_ = b.inputs["Specular IOR Level"]
            if not i_.is_linked:
                i_.default_value *= 1 - rich_
                veil_ *= 1 - 0.85 * rich_
        if isinstance(own_, bpy.types.NodeSocket):
            setin("Base Color", g.new("ShaderNodeVectorMath", {0: g.new("ShaderNodeVectorMath", {0: own_, 1: (veil_,) * 3}, operation="SUBTRACT").outputs[0], 1: times(own_, 0.18)}, operation="MAXIMUM").outputs[0])
        else:
            setin("Base Color", tuple(max(v - veil_, 0.18 * v) for v in tuple(own_)[:3]) + (1,))
    if clear > 0.3:  # Cycles finds hardly any light behind glass: shadow rays and scattered light pass straight through, less so near the edges
        lp_, tint_ = g.new("ShaderNodeLightPath"), tuple(max(v, 1e-4) ** 0.55 for v in c)
        if tile is None:
            setin("Base Color", tint_ + (1,))
        rim_ = g.remap(g.new("ShaderNodeLayerWeight", {0: 0.5}).outputs["Facing"], 0.97, 0.30, 0.45, 1.0)
        tr_ = g.new("ShaderNodeBsdfTransparent", {0: times(tuple(v ** 0.5 for v in tint_), rim_)})
        mx_ = g.new("ShaderNodeMixShader", {0: g.math("MULTIPLY", g.math("MAXIMUM", lp_.outputs["Is Shadow Ray"], lp_.outputs["Is Diffuse Ray"]), float(clear))})
        g.t.links.new(b.outputs[0], mx_.inputs[1])
        g.t.links.new(tr_.outputs[0], mx_.inputs[2])
        g.t.links.new(mx_.outputs[0], out.inputs[0])
    return m


def _glassy(o):
    # you can look through all of it
    ms = [m for m in getattr(o.data, "materials", None) or [] if m]
    return bool(ms) and all((_look(m) or {}).get("clear", 0) > 0.3 for m in ms)


def _holes(m):
    # openings: background that is closed in on all sides
    k = max(1, max(m.shape) // 420)
    h, w = m.shape[0] // k, m.shape[1] // k
    q = np.pad(m[:h * k, :w * k].reshape(h, k, w, k).mean((1, 3)) > 0.5, 1)
    free, todo = ~q, [(0, 0)]
    free[0, 0] = False
    out = np.ones_like(q)
    out[0, 0] = False
    while todo:
        y, x = todo.pop()
        for a, b in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= a < h + 2 and 0 <= b < w + 2 and free[a, b]:
                free[a, b] = out[a, b] = False
                todo.append((a, b))
    r = np.zeros_like(m)
    r[:h * k, :w * k] = np.repeat(np.repeat(out[1:-1, 1:-1], k, 0), k, 1)
    return r & ~m


def _through_glass(mm, rm, ray):
    # Behind a pane the photo may show background or something else: there the outline says nothing. Returns the model's mask with the photo's in those places.
    if not any(_glassy(o) for o in _model_objects()):
        return mm
    q = (_holes(rm) & mm) | (_holes(mm) & rm)
    if not q.any():
        return mm
    k, sc, dg, mm = 6, bpy.context.scene, bpy.context.evaluated_depsgraph_get(), mm.copy()
    for y in range(k // 2, q.shape[0], k):
        for x in range(k // 2, q.shape[1], k):
            t = (slice(max(0, y - k // 2), y + k - k // 2), slice(max(0, x - k // 2), x + k - k // 2))
            if not q[t].any():
                continue
            o_, d_ = ray(x, y)
            for _ in range(6):
                hit, loc, _n, _i, ob, _m = sc.ray_cast(dg, o_, d_)
                if not hit or not (ob.get("mk_ctx") or ob.get("mk_studio")):
                    break
                o_ = loc + d_ * 1e-5
            if hit and _glassy(ob):
                mm[t] = np.where(q[t], rm[t], mm[t])
    return mm


def _metal_colour(sw):
    p = _patch_of(sw)[0]
    p = _shrink(p, max(1, min(p.shape[:2]) // 90)).reshape(-1, 3)
    o = np.argsort(p @ np.array((0.3, 0.6, 0.1), np.float32))
    a = int(0.75 * len(o))
    return _hexof(_to_srgb(p[o[a:max(a + 1, int(0.92 * len(o)))]].mean(0)))


def pick(project, photos=None, show=12):
    """Judges ALL photos found so far (every refs* folder of the project, or photos=[files]) and shows the best ones large, side by side, with a green line round the object.
    Measured: size of the object in pixels, cut off at the edge, something in front of its feet, blur, blown-out light. Not measured: pose, viewing angle, mouth, missing parts. Those you judge on the picture."""
    root = os.path.abspath(os.path.expanduser(project))
    files, seen, small = [], set(), 0
    if photos:
        files = [q if os.path.isabs(q) else os.path.join(root, q) for q in photos]
    else:
        for d, sub_, names in os.walk(root):
            sub_[:] = [q for q in sub_ if q not in ("tiles", "swatches", "grids", "rounds") and not q.endswith("_out")]
            if os.path.relpath(d, root).lower().startswith("ref"):
                files += [os.path.join(d, q) for q in sorted(names) if re.search(r"\.(jpe?g|png|webp)$", q, re.I) and not re.search(r"^sheet_|_cut|_depth|_front|^pick_", q)]
    jobs = []
    for f in files:
        with open(f, "rb") as fh:
            h = hashlib.sha1(fh.read()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        try:
            im = bpy.data.images.load(f, check_existing=False)
            wh = tuple(im.size)
            bpy.data.images.remove(im)
        except Exception:
            continue
        if max(wh) < 700:
            small += 1
            continue
        jobs.append(dict(src=f, cut=_beside(f, "cut") + ".png", depth=_beside(f, "depth") + ".npy", front=_beside(f, "front") + ".npy", wh=wh))
    if not jobs:
        raise ValueError(f"pick: no photo of at least 700 pixels in the refs folders of {root}. Run mk.refs first.")
    jobs.sort(key=lambda j: -max(j["wh"]))
    known = [j for j in jobs if os.path.exists(j["cut"])]
    fresh = [j for j in jobs if j not in known]
    late, jobs = fresh[18:], known + fresh[:18]
    tmp = os.path.join(root, "pick_jobs.json")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(jobs, fh)
    try:
        _vision("judge", tmp, tmp)
        with open(tmp, encoding="utf-8") as fh:
            jobs = json.load(fh)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    for j in jobs:
        bad, s_ = [], 0.0
        if j.get("long"):
            s_ = min(1.0, j["long"] / 1500)
            if j["cut_off"]:
                bad.append("cut off at the " + " and ".join(j["cut_off"]))
                s_ -= 0.6
            if j.get("hidden", 0) > 0.06:
                bad.append(f"something in front of its lower edge ({100 * j['hidden']:.0f} %)")
                s_ -= min(0.6, 0.15 + 1.5 * j["hidden"])
            if j["pieces"] > 1:
                bad.append("several objects or pieces")
                s_ -= 0.15
            if j["long"] < 900:
                bad.append("object is small")
            if j["crisp"] < 0.30:
                bad.append("blurred")
                s_ -= 0.25
            if j["blown"] > 0.10:
                bad.append("blown-out light")
                s_ -= 0.15
            if j["black"] > 0.35:
                bad.append("large parts lost in black")
                s_ -= 0.15
            if j["grey"]:
                bad.append("no colour")
                s_ -= 0.4
        else:
            bad.append(j.get("fail") or "not looked at, out of time")
            s_ = -1.0
        j["score"], j["bad"] = s_, bad
    jobs.sort(key=lambda j: -j["score"])
    best = [j for j in jobs if j.get("long")][:int(show)]
    cols = 3 if len(best) > 4 else 2
    tw, th = 640, 470
    rows = max(1, math.ceil(len(best) / cols))
    sh = np.full((rows * (th + 30), cols * tw, 3), 0.13, np.float32)
    for n, j in enumerate(best):
        a = _read_png(j["src"])[..., :3]
        m = _read_png(j["cut"])[..., 3] > 0.5
        k = max(1, int(max(a.shape[0] / th, a.shape[1] / tw) + 0.999))
        a, q = a[::k, ::k].copy(), m[::k, ::k]
        a[_shift_sum(_edges(q)) > 0] = (0.1, 0.95, 0.2)
        y, x = divmod(n, cols)
        sh[y * (th + 30) + 30:(y + 1) * (th + 30), x * tw:(x + 1) * tw] = _fit(a, tw, th, 0.13)
        _label(sh, f"{n + 1}: {os.path.basename(os.path.dirname(j['src']))}/{os.path.basename(j['src'])}  {j['long']} px  " + ("no fault measured" if not j["bad"] else j["bad"][0][:34]), x * tw + 4, y * (th + 30) + 4, 2 if tw > 600 else 1)
    k = 1
    while os.path.exists(os.path.join(root, f"pick_{k}.png")):
        k += 1
    f = os.path.join(root, f"pick_{k}.png")
    _write_png(f, sh)
    rel = lambda q: os.path.relpath(q, root).replace(os.sep, "/")
    res = dict(ok=True, image=f.replace(os.sep, "/"), photos=[dict(nr=n + 1, file=rel(j["src"]), object_pixels=j["long"], faults=j["bad"] or "none measured") for n, j in enumerate(best)],
               left_out=[f"{rel(j['src'])}: {', '.join(j['bad']) or 'no fault, but fewer pixels'}" for j in jobs if j not in best][:12],
               next="Open the image and look at every picture in it. Main photo = the one that shows the WHOLE object in the pose or state you were asked for, every foot, wheel and handle visible, no fault. A pose that does not fit cannot be repaired later. "
                    "Nothing suitable? Then search again with other words (a zoo or museum name, the season, 'standing', 'side view') and call mk.pick again: photos already judged cost no time.")
    if late or small:
        res["not_judged"] = (f"{len(late)} more photos: call mk.pick again to judge them too. " if late else "") + (f"{small} photos are under 700 pixels." if small else "")
    if best and not any(not j["bad"] or j["score"] > 0.6 for j in best):
        res["problem"] = "No photo without a serious fault. Search again before you build anything: the main photo decides the quality of the whole model."
    return res


def swatch(src, crop=None, box=None, width=None, metal=None):
    """Measures a surface on a photo and shows it beside test pieces made of it, so that metal= and rough= can be chosen by eye.
    mk.swatch(project, crop=(left, bottom, right, top)): a piece of the main photo, in metres. mk.swatch("C:/.../refs/other.jpg", box=(x0, y0, x1, y1), width=0.05): pixels of any photo and the real width of that piece.
    Take a plain piece without edges, letters or screws, as large as possible. metal = 0 or 1 when you know it already."""
    return _apart("_swatch", src, crop=crop, box=box, width=width, metal=metal)


def _swatch(src, crop=None, box=None, width=None, metal=None):
    src = os.path.abspath(os.path.expanduser(src))
    if os.path.isdir(src):
        if crop is None:
            raise ValueError("swatch: crop=(left, bottom, right, top) in metres is missing: the piece of the main photo, read off the grid")
        _S["project"] = src
        c_ = os.path.join(src, "common.py")
        with open(c_, encoding="utf-8-sig") as fh:  # only the photo matters here; materials of common.py may still be missing
            call = re.search(r"^reference\((?:[^()]|\([^()]*\))*\)", fh.read(), re.M)
        if not call:
            raise ValueError('swatch: common.py has no reference(...) line. Give a photo instead: mk.swatch("C:/.../refs/<photo>.jpg", box=(x0, y0, x1, y1) in pixels, width=<real width of that piece in m>)')
        ns = {"reference": reference}
        exec(call[0], ns)
        sw, folder, said = tuple(crop), os.path.join(src, "refs", "swatches"), f"swatch=({', '.join(f'{v:g}' for v in crop)})"
    else:
        if box is None or not width:
            raise ValueError("swatch: for a single photo give box=(x0, y0, x1, y1) in pixels and width= the real width of that piece in metres")
        sw, folder = (src, tuple(box), float(width)), os.path.join(os.path.dirname(src), "swatches")
        said = f'swatch=("refs/{os.path.basename(src)}", ({", ".join(f"{v:g}" for v in box)}), {float(width):g})'
    p, mpp, on, _k = _patch_of(sw)
    raw, q = p, _even_light(_shrink(p, max(1, min(p.shape[:2]) // 420)))
    L = q @ np.array((0.3, 0.6, 0.1), np.float32)
    order = np.argsort(L.ravel())
    pick = lambda a, b: _hexof(_to_srgb(q.reshape(-1, 3)[order[int(a * len(order)):max(int(a * len(order)) + 1, int(b * len(order)))]].mean(0)))
    res = dict(color=_hexof(_to_srgb(np.median(q.reshape(-1, 3), 0))), color_if_bare_metal=pick(0.75, 0.92), darkest_tenth=pick(0.02, 0.10), lightest_tenth=pick(0.90, 0.98), pixels=[int(raw.shape[1]), int(raw.shape[0])])
    coh, deg = _fibres(L)
    res["structure"] = f"lines or fibres running {(180 - deg) % 180:.0f} degrees from the horizontal (0 = across, 90 = upright)" if coh > 0.28 else "no clear direction"
    if coh > 0.28 and 28 <= deg % 90 <= 62:
        res["problem"] = "the fibres run aslant through this piece and cannot be continued cleanly. Take a piece where they run level or upright."
    if on < 0.9:
        res["problem"] = f"{100 * (1 - on):.0f} % of this piece is background, not the object. Take a piece inside the green line."
    elif min(raw.shape[:2]) < 120:
        res["problem"] = f"only {min(raw.shape[:2])} pixels high or wide: the structure will look blurred. Take a larger piece or a closer photo."
    bpy.ops.wm.read_homefile(use_empty=True)
    keep = _S["ref"], _S["project"]
    _reset_state()
    _S["ref"], _S["project"] = keep
    wide = raw.shape[1] * mpp
    d = 1.15 * max(wide, raw.shape[0] * mpp)
    _S["spec"] = dict(size=(d, d, d), parts={}, ground=False)
    rs, ms = (0.05, 0.2, 0.35, 0.5, 0.65, 0.85), (0, 1) if metal is None else (int(metal > 0.5),)
    cells = [(me_, ro) for me_ in ms for ro in rs]
    nx = 6 if len(ms) > 1 else 3
    for n, (me_, ro) in enumerate(cells):
        mat(f"Test_{n}", swatch=sw, metal=me_, rough=ro, dirt=0)
        ball(f"Test_{n}", (d, d, d), (1.12 * d * (n % nx), 0, -1.12 * d * (n // nx)), f"Test_{n}", power=2.5)
    _S["ref"] = None
    cyc, rig, cam, _R = _setup_studio()
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    pts = np.concatenate([_world_pts(o, dg) for o in _model_objects()])
    ny = len(cells) // nx
    asp = nx / ny * 0.98
    _aim(cam, pts, 0, 4, 110, False, asp, 1.03)
    _turn(rig, cyc, 0, 4)
    w_ = 1500 if nx > 3 else 1100
    h_ = int(w_ / asp)
    os.makedirs(folder, exist_ok=True)
    k = 1
    while os.path.exists(os.path.join(folder, f"swatch_{k:02d}.png")):
        k += 1
    f = os.path.join(folder, f"swatch_{k:02d}.png")
    _render(f, w_, h_, "BLENDER_EEVEE", 48)
    img = _read_png(f)[..., :3].copy()
    for n, (me_, ro) in enumerate(cells):
        _label(img, f"METAL {me_} ROUGH {ro:g}", int(w_ * (n % nx) / nx) + 6, int(h_ * (n // nx) / ny) + 4, 2)
    t = min(620 / raw.shape[1], 620 / raw.shape[0])
    Y, X = np.meshgrid(np.linspace(0, raw.shape[0] - 1.001, int(raw.shape[0] * t)), np.linspace(0, raw.shape[1] - 1.001, int(raw.shape[1] * t)), indexing="ij")
    left = _to_srgb(_sample(raw, X, Y)).astype(np.float32)
    big = np.full((max(left.shape[0], h_), left.shape[1] + 12 + w_, 3), 0.12, np.float32)
    big[:left.shape[0], :left.shape[1]] = left
    big[:h_, left.shape[1] + 12:] = img
    _label(big, "PHOTO", 6, 4, 2)
    _write_png(f, big)
    res.update(ok=True, image=f.replace("\\", "/"), use=f'mat("NAME", {said}, metal=<0 or 1>, rough=<number>)',
               next="Open the image. Left: the piece of the photo. Right: test balls with exactly this surface. Which ball reflects light like the real thing? Look at how sharp the bright spots are, not at the colour. Take its metal and rough; values in between are fine.")
    return res


def _long_way(o):
    """Longest axis of a part, and its true long direction when it stands at a slant (else None)."""
    n = len(o.data.polygons)
    v = np.array([tuple(q.co) for q in o.data.vertices])
    d = np.ptp(v, 0)
    ax = "XYZ"[int(d.argmax())]
    if n < 4:
        return ax, None
    c, a = np.empty(3 * n, np.float32), np.empty(n, np.float32)
    o.data.polygons.foreach_get("center", c)
    o.data.polygons.foreach_get("area", a)
    c = c.reshape(-1, 3).astype(float)
    c -= (c * a[:, None]).sum(0) / max(1e-12, a.sum())
    w, V = np.linalg.eigh((c * a[:, None]).T @ c)
    way = V[:, 2] * np.sign(V[int(np.abs(V[:, 2]).argmax()), 2])
    if w[2] < 2.2 * max(w[1], 1e-18) or np.abs(way).max() > 0.985:
        return ax, None
    return "X", tuple(round(float(q) * 16) / 16 for q in way)


def paint(obj, material, faces=None):
    """Assign a material. faces = optional "top"|"bottom"|"front"|"back"|"left"|"right" to colour only those faces."""
    if isinstance(material, str):
        if material not in bpy.data.materials:
            raise KeyError(f"no material called {material!r}. Existing: {[m.name for m in bpy.data.materials]}")
        material = bpy.data.materials[material]
    for o in _objs(obj):
        m = material
        a = json.loads(m.get("mk_args", "{}"))
        if a.get("along") == "long" and a.get("swatch") or any(q["along"] == "long" and q["shape"] == "streak" for q in a.get("layers") or []):
            ax, way = _long_way(o)
            nm = f"{material.name}_D{abs(hash(way)) % 9999:04d}" if way else f"{material.name}_{ax}" if ax != "X" else material.name
            m = bpy.data.materials.get(nm) or mat(nm, _ax=ax, _dir=way, **a)
            a["_ax"], a["_dir"] = ax, way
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


def studio(floor=None, wall=None, contrast=0.5, warm=0.0, strength=1.0, key=None, lying=False, sun=False, **other):
    """Light and background, described by what you want to see. The lamps turn with the camera.
    floor = "#hex", or the name of one of your materials (a table top, a stone slab: best with swatch= from a photo). wall = "#hex" of the background behind; both together give a gradient.
    contrast = 0 soft light from everywhere, no dark sides (coats, faces, cloth) .. 0.5 large softboxes with dark gaps between them (metal, gloss, products) .. 1 one strong lamp, deep shadows.
    warm = -1 bluish .. 0 neutral .. 1 evening sun. strength = brightness, 0 = no lamps (you add your own). key = (az, el) where the main light comes from, seen from the camera: (-40, 45) = from the left and above.
    lying = True: the thing lies on the floor material and is seen from above. sun = True: open sky and one hard sun."""
    if other or (isinstance(floor, str) and not floor.startswith("#") and floor not in bpy.data.materials) or isinstance(wall, str) and not wall.startswith("#"):
        raise ValueError(f"studio: {', '.join(other) or floor if other or (isinstance(floor, str) and not floor.startswith('#')) else wall!r} is not known. There are no ready-made moods or surfaces: "
                         'studio(floor="#hex" or the name of a mat() made ABOVE this line, wall="#hex", contrast=0..1, warm=-1..1, lying=False, sun=False)')
    _S["studio"] = dict(floor=floor, wall=wall, contrast=float(np.clip(contrast, 0, 1)), warm=float(np.clip(warm, -1, 1)), strength=float(strength), key=list(key) if key else None, lying=bool(lying), sun=bool(sun))


def _core(objs):
    """Without the things that trail away (spec(loose=[...]))."""
    k = (_S["spec"] or {}).get("loose") or []
    r = [o for o in objs if not any(fnmatch.fnmatchcase(o.name, q) or o.name.startswith(q.rstrip("*")) for q in k)]
    return r or objs


def spec(size=None, parts=None, ground=True, loose=()):
    """Declare intended dimensions so check() can compare. size=(x,y,z) of the whole model.
    parts = {"Seat": (x,y,z), ...}; a key is the name of one object, or the beginning of several names that are measured together.
    loose = ["Cable*", ...]: what trails away from the object (cable, strap, lead). It does not count for size and may run out of the picture."""
    _S["spec"] = dict(size=size, parts=parts or {}, ground=ground, loose=[loose] if isinstance(loose, str) else list(loose))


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
    k, ct, wm = float(st.get("strength", 1.0)), float(st.get("contrast", 0.5)), float(st.get("warm", 0.0))
    flat, sun = bool(st.get("lying")), bool(st.get("sun"))
    fl, wl = st.get("floor"), st.get("wall")
    lying_on = fl if fl and not fl.startswith("#") else None
    srgb = lambda q: np.array([int(q.lstrip("#")[i_:i_ + 2], 16) / 255 for i_ in (0, 2, 4)])
    if lying_on:
        if lying_on not in bpy.data.materials:
            _S["notes"].append(f"studio: no material {lying_on!r}. Make it with mat() above studio() in common.py.")
        bg = _rgb(_look(bpy.data.materials.get(lying_on)).get("color") or "#85827C")
        lying_on = lying_on if lying_on in bpy.data.materials else None
    elif fl:
        bg = _rgb(fl)
    else:  # neutral grey, the darker the more contrast
        bg = _rgb(_hexof(srgb("#85827C") if flat or sun else [np.interp(ct, (0, 0.5, 1), q) for q in zip(srgb("#C9CCD0"), srgb("#77797B"), srgb("#26282C"))]))
    bg2 = _rgb(wl) if wl else tuple(v * float(np.interp(ct, (0.15, 0.5, 1), (1.0, 0.27, 0.27))) for v in bg) if not (fl or flat or sun) and ct > 0.15 else None
    col = sc.collection
    # ground + curved wall
    if "mk_backdrop" in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials["mk_backdrop"])
    m = bpy.data.materials.new("mk_backdrop")
    p = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    lit_ = 1.0 if lying_on or sun else 0.74  # a floor looks up into the lamps
    p.inputs["Base Color"].default_value = tuple(v * lit_ for v in bg) + (1,)
    p.inputs["Roughness"].default_value = 0.75
    p.inputs["Specular IOR Level"].default_value = 0.2
    if bg2:
        g = _N(m)
        z = g.new("ShaderNodeSeparateXYZ", {0: g.new("ShaderNodeNewGeometry").outputs["Position"]}).outputs[2]
        h = g.new("ShaderNodeMapRange", {0: z, 1: b["min"][2] - 0.3 * R, 2: b["min"][2] + 2.6 * R}, interpolation_type="SMOOTHERSTEP").outputs[0]
        far_ = h
        if wl:  # the lamps do not reach the distance: there the asked colour has to shine by itself
            d_ = g.new("ShaderNodeVectorMath", {0: g.new("ShaderNodeNewGeometry").outputs["Position"], 1: (c.x, c.y, b["min"][2])}, operation="DISTANCE").outputs["Value"]
            far_ = g.math("MAXIMUM", h, g.new("ShaderNodeMapRange", {0: d_, 1: 2.0 * R, 2: 7.5 * R}, interpolation_type="SMOOTHSTEP").outputs[0])
        see_ = far_
        if wl:
            up_ = g.new("ShaderNodeSeparateXYZ", {0: g.new("ShaderNodeNewGeometry").outputs["Incoming"]}).outputs[2]  # how steeply one looks down on that spot
            rise = g.new("ShaderNodeMapRange", {0: up_, 1: 0.15, 2: -0.19}, interpolation_type="SMOOTHSTEP")
            rise.name = "mk_rise"
            see_ = rise.outputs[0]
        gr = g.ramp(see_, [(0.0, tuple(v * lit_ for v in bg)), (1.0, bg2)])
        m.node_tree.links.new(gr, p.inputs["Base Color"])
        m.node_tree.links.new(gr, p.inputs["Emission Color"])  # keeps the sky colour true under coloured light
        g2 = g.ramp(far_, [(0.0, (0, 0, 0)), (1.0, (1.2, 1.2, 1.2) if wl else (0.6, 0.6, 0.6))])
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
        front_ = []
        for x_ in np.linspace(b["min"][0], b["max"][0], 50):
            for z_ in np.linspace(b["min"][2], b["max"][2], 30):
                h_ = sc.ray_cast(dg, Vector((x_, b["min"][1] - R, z_)), Vector((0, 1, 0)))
                if h_[0]:
                    front_.append(h_[1].y)
        cyc["mk_back"], cyc["mk_front"] = float(cyc.location.y), float(np.percentile(front_, 7)) - 2e-4 * R if front_ else float(b["min"][1])
    if lying_on:
        me.materials.clear()
        me.materials.append(bpy.data.materials[lying_on])
    col.objects.link(cyc)
    # light rig that follows the camera azimuth
    rig = _tag(bpy.data.objects.new("mk_rig", None))
    rig.location = c
    col.objects.link(rig)
    tint = lambda lo_, mid_, hi_: tuple(float(np.interp(wm, (-1, 0, 1), q)) for q in zip(lo_, mid_, hi_))
    warm, cool = tint((0.78, 0.88, 1), (1, 0.97, 0.92), (1, 0.74, 0.48)), tint((0.95, 0.97, 1), (0.90, 0.95, 1), (0.55, 0.75, 1))
    # soft light all around | large softboxes with dark gaps for metal to mirror | one strong lamp
    A_ = [(("key", (-2.6, -2.6, 3.2), (2.0, 2.0), 235), ("side", (3.4, -2.4, 1.2), (2.8, 2.8), 60), ("rim", (1.6, 3.4, 3.0), (1.4, 1.4), 200), ("front", (0.5, -4.6, 1.3), (3.7, 3.7), 95)),
          (("key", (-1.1, -1.7, 3.0), (3.4, 1.3), 250), ("side", (3.3, -1.3, 0.9), (0.5, 2.6), 90), ("rim", (-0.4, 3.2, 2.3), (3.6, 1.6), 115), ("front", (-1.6, -4.2, 0.9), (3.4, 2.2), 78)),
          (("key", (-2.8, -2.0, 3.0), (1.6, 1.6), 330), ("side", (3.4, -2.4, 1.0), (2.7, 2.7), 35), ("rim", (2.2, 3.2, 2.6), (1.25, 1.25), 520), ("front", (0.5, -4.6, 1.3), (3.7, 3.7), 35))]
    q0, q1, t_ = (A_[0], A_[1], ct / 0.5) if ct <= 0.5 else (A_[1], A_[2], (ct - 0.5) / 0.5)
    mix_ = lambda a_, b_: tuple(x_ * (1 - t_) + y_ * t_ for x_, y_ in zip(a_, b_))
    lights = [(a_[0], mix_(a_[1], b_[1]), mix_(a_[2], b_[2]), a_[3] * (1 - t_) + b_[3] * t_, {"key": warm, "front": (1, 0.99, 0.98)}.get(a_[0], cool)) for a_, b_ in zip(q0, q1)]
    if flat:
        lights = [("key", (-2.3, -2.4, 2.5), (1.5, 1.5), 340, warm), ("front", (1.6, -4.2, 0.2), (3.4, 3.0), 92, cool)]
    if st.get("key") and lights:
        a_, e_ = (math.radians(float(v)) for v in st["key"][:2])
        n_ = math.sqrt(sum(v * v for v in lights[0][1]))
        lights[0] = (lights[0][0], (n_ * math.sin(a_) * math.cos(e_), -n_ * math.cos(a_) * math.cos(e_), n_ * math.sin(e_))) + lights[0][2:]
    if sun and k > 0:
        l_ = bpy.data.lights.new("mk_sun", "SUN")
        l_.energy, l_.angle, l_.color = 3.6 * k, math.radians(1.5), warm
        o = _tag(bpy.data.objects.new("mk_sun", l_))
        o.parent = rig
        a_, e_ = (math.radians(float(v)) for v in (st.get("key") or (-38, 42))[:2])
        o.rotation_euler = Vector((-math.sin(a_) * math.cos(e_), math.cos(a_) * math.cos(e_), -math.sin(e_))).to_track_quat("-Z", "Y").to_euler()
        col.objects.link(o)
    if sun or k <= 0:
        lights = []
    for nm, pos, size, pw, colr in lights:
        l = bpy.data.lights.new("mk_" + nm, "AREA")
        if isinstance(size, tuple):
            l.shape, l.size, l.size_y = "RECTANGLE", size[0] * R, size[1] * R
        else:
            l.shape, l.size = "DISK", size * R
        l.energy, l.color = pw * R * R * k, colr
        if not os.environ.get("MK_HARDLAMP"):
            try:
                l.use_nodes = True
                nt_ = l.node_tree
                nt_.nodes.clear()
                gl_ = _N(l)
                uv_ = gl_.new("ShaderNodeSeparateXYZ", {0: gl_.new("ShaderNodeNewGeometry").outputs["Parametric"]}).outputs
                fall_ = None
                for q_ in (uv_[0], uv_[1]):
                    e_ = gl_.math("ABSOLUTE", gl_.math("SUBTRACT", gl_.math("MULTIPLY", q_, 2.0), 1.0))  # 0 middle .. 1 edge
                    e_ = gl_.new("ShaderNodeMapRange", {0: e_, 1: 0.55, 2: 1.0, 3: 1.0, 4: 0.0}, interpolation_type="SMOOTHERSTEP").outputs[0]
                    fall_ = e_ if fall_ is None else gl_.math("MULTIPLY", fall_, e_)
                em_ = gl_.new("ShaderNodeEmission", {0: (1, 1, 1, 1), 1: gl_.math("MULTIPLY", fall_, 1 / 0.60)})
                nt_.links.new(em_.outputs[0], nt_.nodes.new("ShaderNodeOutputLight").inputs[0])
            except Exception as e:
                _S["notes"].append(f"studio: lamps kept hard edges ({e})")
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
    amb = ((0.45, 0.65, 1.0), 0.9) if sun else (tint((0.62, 0.76, 1.0), (0.82, 0.85, 0.90), (1, 0.86, 0.70)), 0.32 if flat else float(np.interp(ct, (0, 0.5, 1), (0.55, 0.24, 0.12))))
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
    if not sun and k > 0:
        gw = _N(w)
        mp = gw.new("ShaderNodeMapping")
        mp.name, mp.vector_type = "mk_room", "POINT"
        nt.links.new(gw.new("ShaderNodeTexCoord").outputs["Generated"], mp.inputs[0])
        dx_, dy_, dz_ = gw.new("ShaderNodeSeparateXYZ", {0: mp.outputs[0]}).outputs
        wide_ = gw.math("ARCTAN2", dx_, gw.math("MULTIPLY", dy_, -1.0))  # 0 = behind the camera, + = to its right
        high_ = gw.math("ARCSINE", gw.math("MINIMUM", gw.math("MAXIMUM", dz_, -1.0), 1.0))

        def pane(a0, a1, e0, e1, soft=3.0):
            q = None
            soft = soft * (1.0 if os.environ.get("MK_HARDLAMP") or min(a1 - a0, e1 - e0) < 6 else 2.4)
            for v_, lo_, hi_ in ((wide_, a0, a1), (high_, e0, e1)):
                for at_, sg_ in ((lo_, 1), (hi_, -1)):
                    t_ = gw.new("ShaderNodeMapRange", {0: v_, 1: math.radians(at_ - sg_ * soft / 2), 2: math.radians(at_ + sg_ * soft / 2), 3: 0.0, 4: 1.0}, interpolation_type="SMOOTHSTEP").outputs[0]
                    q = t_ if q is None else gw.math("MULTIPLY", q, t_)
            return q

        lit = rp.outputs[0]
        dim_ = tuple(0.16 * v for v in amb[0])
        for box_, col_ in (((-26, 24, -40, 26, 5), dim_), ((62, 96, -30, 44, 5), dim_), ((-128, -98, -30, 60, 6), dim_), ((34, 52, -28, 34, 4), tuple(2.2 * v for v in (1.0, 0.93, 0.84))),
                           ((-78, -38, 2, 52, 2.5), (5.2, 5.6, 6.2)), ((-59.5, -56.5, 0, 54, 1.2), dim_), ((-80, -36, 26, 28.5, 1.2), dim_), ((104, 140, 8, 50, 3), (3.6, 3.8, 4.1)), ((-12, 18, 62, 74, 4), (5.0, 4.6, 4.0))):
            lit = gw.mixc(pane(*box_), lit, col_)
        floor_ = gw.new("ShaderNodeMapRange", {0: dz_, 1: -0.03, 2: -0.14, 3: 0.0, 4: 1.0}, interpolation_type="SMOOTHSTEP").outputs[0]
        nt.links.new(gw.mixc(floor_, lit, tuple(1.25 * v / amb[1] for v in bg)), bgn.inputs[0])
    bgn.inputs[1].default_value = amb[1] * k if k > 0 else 0.05
    cam = bpy.data.cameras.new("mk_camera")
    co = _tag(bpy.data.objects.new("mk_camera", cam))
    col.objects.link(co)
    sc.camera = co
    try:
        sc.view_settings.view_transform = "Khronos PBR Neutral"
        sc.view_settings.use_curve_mapping = True
        cm_ = sc.view_settings.curve_mapping
        cm_.use_clip = False
        cv_ = cm_.curves[3]
        E_ = float(os.environ.get("MK_E") or (0.66 if flat else 0.80 if sun else 0.66))  # measured: an upright matte face comes out in its own colour
        if not flat and not sun:  # a camera closes its iris before a bright wall: otherwise a pale floor makes the object itself paler than asked
            E_ /= float(np.clip(1 + float(os.environ.get("MK_BG") or 0.55) * (float(np.dot(bg[:3], (0.3, 0.6, 0.1))) - 0.24), 0.90, 1.35))
        sc.view_settings.exposure = math.log2(E_)
        want_ = [(0.0, 0.0)] + [(x_, 0.3 * math.sqrt(x_) + 0.25 * x_) for x_ in (0.004, 0.008, 0.016, 0.027)] + [(x_, x_ + 0.03) for x_ in (0.04, 0.1, 1.0)]
        want_ = [(x_ / E_, y_ / E_) for x_, y_ in want_]
        while len(cv_.points) < len(want_):
            cv_.points.new(0.5, 0.5)
        for pt_, q_ in zip(cv_.points, want_):
            pt_.location, pt_.handle_type = q_, "VECTOR"
        cm_.update()
    except TypeError:
        sc.view_settings.view_transform = "AgX"
    return cyc, rig, co, R


def _turn(rig, cyc, az, el=0, ortho=False):
    """Turn lights and backdrop with the camera. A flatlay surface stays put and is hidden from views that would look through it."""
    m_ = bpy.data.materials.get("mk_backdrop")
    if m_ and "mk_rise" in m_.node_tree.nodes:
        q = m_.node_tree.nodes["mk_rise"].inputs
        q[1].default_value, q[2].default_value = 0.92 * math.sin(math.radians(el)), 0.92 * math.sin(math.radians(el)) - 0.34
    w_ = bpy.context.scene.world
    if w_ and w_.node_tree and "mk_room" in w_.node_tree.nodes:
        w_.node_tree.nodes["mk_room"].inputs["Rotation"].default_value[2] = -math.radians(az)
    if cyc.get("mk_flat"):
        a = (az + 180) % 360 - 180
        behind = abs(a) > 110 and "mk_front" in cyc
        cyc.hide_render = ortho or abs(a) > 70 and not behind or el > 60
        rig.rotation_euler = (0, 0, math.radians(az) if cyc.hide_render or behind else 0)
        if "mk_front" in cyc:
            cyc.location.y = cyc["mk_front"] if behind else cyc["mk_back"]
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
    a = a.reshape(h, w, 4)
    if im.is_float:
        a[..., :3] = _to_srgb(a[..., :3])
    bpy.data.images.remove(im)
    return a[::-1]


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


def _thin_glass():
    # swaps the material of thin glass walls for a plain see-through one -> list to undo it. Previews only.
    undo, made = [], {}
    dg = bpy.context.evaluated_depsgraph_get()
    for o in list(bpy.context.scene.objects):
        if o.type != "MESH" or o.hide_render or o.get("mk_studio"):
            continue
        sl = [(k, m, json.loads(m.get("mk_args", "{}"))) for k, m in enumerate(o.data.materials) if m]
        sl = [(k, m, a) for k, m, a in sl if a.get("clear", 0) > 0.5 and not a.get("eye")]
        if not sl:
            continue
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        me.calc_loop_triangles()
        n = len(me.loop_triangles)
        ix, ar = np.empty(3 * n, np.int32), np.empty(n, np.float32)
        me.loop_triangles.foreach_get("vertices", ix)
        me.loop_triangles.foreach_get("area", ar)
        co = np.empty(3 * len(me.vertices), np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        P = co[ix.reshape(-1, 3)]
        vol = abs(float(np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])).sum())) / 6
        size = float(np.ptp(co, 0).max()) if len(co) else 0
        e.to_mesh_clear()
        if not n or 2 * vol / max(1e-12, float(ar.sum())) > 0.07 * size:
            continue
        for k, m, a in sl:
            if m.name not in made:
                t = made[m.name] = bpy.data.materials.new("mk_seethrough")
                t.node_tree.nodes.clear()
                g = _N(t)
                c = tuple(max(v, 1e-4) ** 0.28 for v in _rgb(a["color"])) if a.get("color") else (0.97,) * 3
                f_ = g.new("ShaderNodeLayerWeight", {0: 0.5}).outputs["Facing"]
                f_ = g.math("ADD", 0.04, g.math("MULTIPLY", 0.70, g.math("POWER", f_, 4.0)))
                mx = g.new("ShaderNodeMixShader", {0: f_})
                g.t.links.new(g.new("ShaderNodeBsdfTransparent", {0: c + (1,)}).outputs[0], mx.inputs[1])
                g.t.links.new(g.new("ShaderNodeBsdfAnisotropic", {"Color": (0.95, 0.95, 0.95, 1), "Roughness": float(a.get("rough", 0.03))}).outputs[0], mx.inputs[2])
                out = g.new("ShaderNodeOutputMaterial")
                g.t.links.new(mx.outputs[0], out.inputs[0])
                t.surface_render_method = "BLENDED"
                t.use_transparency_overlap = True
            undo.append((o.data, k, m))
            o.data.materials[k] = made[m.name]
    return undo, list(made.values())


def _render(path, w, h, engine, samples, transparent=False):
    undo, made = _thin_glass() if engine != "CYCLES" and not os.environ.get("MK_REALGLASS") else ([], [])
    if not undo:
        return _render_one(path, w, h, engine, samples, transparent)
    try:
        _render_one(path, w, h, engine, samples, transparent)
        look = _read_png(path) if transparent else None
    finally:
        for me, k, m in undo:
            me.materials[k] = m
        for m in made:
            bpy.data.materials.remove(m)
    if transparent:  # for the outline glass counts as solid
        _render_one(path, w, h, engine, 4, True)
        full = _read_png(path)
        al = np.maximum(full[..., 3:], look[..., 3:])
        rgb = look[..., :3] * look[..., 3:] + 0.93 * (1 - look[..., 3:])
        out = np.concatenate([np.where(al > 0.02, (rgb - 0.93 * (1 - al)) / np.maximum(al, 0.02), 0), al], 2).clip(0, 1).astype(np.float32)
        im = bpy.data.images.new("mk_look", out.shape[1], out.shape[0], alpha=True)
        im.alpha_mode = "STRAIGHT"
        im.pixels.foreach_set(out[::-1].ravel())
        im.filepath_raw, im.file_format = path, "PNG"
        im.save()
        bpy.data.images.remove(im)


def _render_one(path, w, h, engine, samples, transparent=False):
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

    def get(url, quick=False):
        quick = quick or time.time() - t0_ > 60
        keep_ = os.path.join(store, _sha(url))
        if os.path.exists(keep_):
            with open(keep_, "rb") as fh:
                return fh.read()
        for wait in (0,) if quick else (3, 9, 0):  # "too many requests": wait as long as the server says and try again
            if "wiki" in url:
                turn(url)
            try:
                with urllib.request.urlopen(urllib.request.Request(urllib.parse.quote(url, safe="%/:=&?~#+!$,;'@()*[]|"), headers=_UA), timeout=15 if quick else 30) as r:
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

    sizes_ = {}

    def rest(q, m):
        """Search of Commons through its other door, which is not overloaded."""
        j = json.loads(get("https://api.wikimedia.org/core/v1/commons/search/page?" + urllib.parse.urlencode(dict(q=q, limit=40))))
        L = [x for x in j.get("pages", []) if x.get("thumbnail") and re.search(r"^File:.*\.(jpe?g|png|webp)$", x.get("title", ""), re.I)]
        row_, few_ = {}, []
        for x in L:  # at most two pictures of one series
            k_ = re.sub(r"[^a-z]", "", x["title"][5:].lower())[:26]
            row_[k_] = row_.get(k_, 0) + 1
            if row_[k_] <= 2:
                few_.append(x)
        L = few_
        try:
            info = dict(action="query", format="json", prop="imageinfo", iiprop="url|size|extmetadata", iiextmetadatafilter="LicenseShortName|Artist", iiurlwidth=1920)
            P_ = json.loads(get("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(dict(info, titles="|".join(x["title"] for x in L[:40]))), quick=True)).get("query", {}).get("pages", {}).values()
            P_ = {x["title"]: x for x in P_ if x.get("imageinfo") and x["imageinfo"][0].get("width", 0) >= 900}
            return [dict(P_[x["title"]], index=k_) for k_, x in enumerate(L) if x["title"] in P_][:m]
        except Exception:  # blocked for now: the address can be read off the small picture
            R_ = []
            for k_, x in enumerate(L[:m]):
                w_ = re.match(r"https://[a-z]+\.wikimedia\.org/(wikipedia/\w+)/thumb/(\w/\w\w)/([^/?]+)/", x["thumbnail"]["url"])
                if w_:
                    R_.append(dict(title=x["title"], index=k_, imageinfo=[dict(url=f"https://upload.wikimedia.org/{w_[1]}/{w_[2]}/{w_[3]}", width=1500, extmetadata=dict(LicenseShortName=dict(value="licence: see the file page on Wikimedia Commons")))]))
            return R_

    def museum(q, m):
        """Studio photos of real objects from the V&A, with height, width and depth."""
        one = re.search(r"vam:\s*[A-Z]{1,3}\d+\s*$", q)
        q = q if one else q.replace("vam:", "").strip()
        if one:
            ids = [q.split("vam:")[1].strip()]
        else:
            j = json.loads(get("https://api.vam.ac.uk/v2/objects/search?" + urllib.parse.urlencode(dict(q=q, images_exist=1, page_size=30))))
            noun = re.sub(r"(es|s)$", "", q.lower().split()[-1])
            ids = [x["systemNumber"] for x in j.get("records", []) if noun in (x.get("objectType", "") + " " + x.get("_primaryTitle", "")).lower() and x.get("_primaryImageId")
                   and not re.search(r"photo|print|drawing|painting|poster|design|negative|etching|engraving|sketch|book|postcard|textile|advert|illustration|card|figure|toy|doll", x.get("objectType", ""), re.I)][:m]
        got = 0
        for id_ in ids:
            r_ = json.loads(get("https://api.vam.ac.uk/v2/object/" + id_)).get("record", {})
            im_ = r_.get("images") or []
            im_ = [im_] if isinstance(im_, str) else im_
            big = ", ".join(f"{d_.get('dimension', '').lower()} {d_.get('value')} {d_.get('unit')}" + (f" ({d_['part'] or d_['note']})" if d_.get("part") or d_.get("note") else "") for d_ in (r_.get("dimensions") or [])[:6] if d_.get("value"))
            for a_ in im_[: 12 if one else 1]:
                u_ = f"https://framemark.vam.ac.uk/collections/{a_}/full/!2400,2400/0/default.jpg"
                lic[u_] = "(c) Victoria and Albert Museum, London, non-commercial use only"
                sizes_[u_] = dict(real_size=big or None, more_views=f'mk.refs("vam:{id_}", ...) loads all {len(im_)} photos of this one object' if len(im_) > 1 and not one else None)
                found.append((u_, (r_.get("objectType", "") + " " + " ".join(t_.get("title", "") for t_ in (r_.get("titles") or [])[:1])).strip()[:80]))
                got += 1
        return got

    def wild(q, m):
        """Photos of animals and plants from iNaturalist, best rated first."""
        w_ = q.split()
        for n_ in range(len(w_), min(len(w_), 2) - 1, -1):
            name_ = " ".join(w_[:n_]).lower()
            j = json.loads(get("https://api.inaturalist.org/v1/taxa?" + urllib.parse.urlencode(dict(q=name_, per_page=5, is_active="true"))))
            hit = [x for x in j.get("results", []) if x.get("observations_count", 0) > 300 and name_ in ((x.get("preferred_common_name") or "").lower(), x["name"].lower(), (x.get("matched_term") or "").lower())]
            if not hit:
                continue
            j = json.loads(get("https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode(dict(taxon_id=hit[0]["id"], quality_grade="research", photos="true", photo_license="cc0,cc-by,cc-by-sa,cc-by-nc", order_by="votes", per_page=30))))
            got = 0
            for x in j.get("results", []):
                f_ = (x.get("photos") or [{}])[0]
                d_ = f_.get("original_dimensions") or {}
                if f_.get("url") and (d_.get("width") or 0) >= 1200 and got < m:
                    u_ = f_["url"].split("?")[0].replace("/square.", "/original.")
                    lic[u_] = (f_.get("attribution") or f_.get("license_code") or "")[:110]
                    found.append((u_, f"{hit[0].get('preferred_common_name') or hit[0]['name']} ({hit[0]['name']})"))
                    got += 1
            return got
        return 0

    for q in [queries] if isinstance(queries, str) else queries:
        if q.startswith("http"):
            found.append((q, q.rsplit("/", 1)[-1]))
            continue
        u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(dict(
            action="query", format="json", generator="search", gsrnamespace=6, gsrlimit=max(24, 3 * n), gsrsearch=q + " filetype:bitmap",
            prop="imageinfo", iiprop="url|size|extmetadata", iiextmetadatafilter="LicenseShortName|Artist", iiurlwidth=1920))
        pages, err, sure_ = [], None, 0
        for more_, m_ in ((wild, max(1, n // 2)), (museum, max(1, n // 3))):
            if not sure_ or "vam:" in q:
                try:
                    sure_ += more_(q, m_)
                except Exception as e:
                    notes.append(f"{q}: {more_.__name__} source: {e}")
        if "vam:" in q:
            continue
        try:
            pages = rest(q, max(3, n - sure_))
        except Exception as e:
            err = str(e)
        for _ in range(0 if len(pages) >= 3 else 1):
            err = None
            try:
                j = json.loads(get(u))
                err = j.get("error", {}).get("info")
                have = {x["title"] for x in pages}
                pages += [x for x in j.get("query", {}).get("pages", {}).values() if x["title"] not in have]
            except Exception as e:
                err = str(e)
            if not err:
                break
        extra, oerr = 0, None
        for other in (titled, listed):
            if len(pages) < max(3, n // 2) and time.time() - t0_ < 90:
                try:
                    have = {x["title"] for x in pages}
                    pages += [x for x in other(q, n) if x["title"] not in have]
                except Exception as e:
                    oerr = str(e)
        if len(pages) + sure_ < max(3, n // 2) and time.time() - t0_ < 90:
            try:
                extra = openverse(q, n - min(len(pages), n - 3))
            except Exception as e:
                oerr = str(e)
        if err and not extra and not pages and not sure_:
            notes.append(f"{q}: search failed ({err}; {oerr or 'second source found nothing'}). Find photos with a web search and pass direct image URLs.")
        if not err and not pages and not extra and not sure_:
            notes.append(f"{q}: nothing found, use fewer words")
        for p in sorted(pages, key=lambda p: (p["imageinfo"][0].get("width", 0) < 1400, p.get("index", 0)))[:max(3, n - sure_)]:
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
        files.append(dict(file=p.replace("\\", "/"), title=title, size=[a.shape[1], a.shape[0]], plain_background=am is not None or _mask(a) is not None, **({"licence": lic[url]} if lic.get(url) else {}), **{k_: v_ for k_, v_ in (sizes_.get(url) or {}).items() if v_}))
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
    (front paws, front bottom edge). Round things: down = asin(height / width) of the oval a level rim forms in the photo, y = -radius of the foot. Animals: you see it when hind feet or tail lie higher in the picture than the front feet: down = asin(height difference / distance between them). Animals: usually 5-15.
    without = [(x0, y0, x1, y1), ...] pixel rectangles of the photo to leave out: a leash, a hand, a stand. Also polygons [[(x, y), (x, y), (x, y), ...], ...]: a slanted shadow. mk.grid returns `pixels`, which converts grid readings to pixels."""
    if view not in _VIEWS:
        raise ValueError(f"view must be one of {list(_VIEWS)}")
    ask_box = box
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
            more_ = thick(plain & ~m)
            if int(more_.sum()) > 0.02 * int(m.sum()) and not os.environ.get("MK_OLDCUT"):  # the simple test takes spots of the background for the object: only the cut-out counts
                plain = fine = m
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
            if hasattr(b_[0], "__len__"):  # a polygon
                yy_, xx_ = np.mgrid[0:m.shape[0], 0:m.shape[1]]
                in_ = np.zeros_like(m, dtype=bool)
                for (xa, ya), (xb, yb) in zip(b_, list(b_[1:]) + [b_[0]]):
                    if ya != yb:
                        in_ ^= ((ya > yy_) != (yb > yy_)) & (xx_ < (xb - xa) * (yy_ - ya) / (yb - ya) + xa)
                m[in_] = False
                continue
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
    r["asked"] = dict(box=ask_box, without=without, tilt=tilt)
    if height:
        off = hgt / float(height) - 1
        if abs(off) > 0.06:
            r["bad"] = (f"WRONG MAIN PHOTO: scaled to {size:.3g} m width the object is {hgt:.3g} m high in this photo, but really {float(height):.3g} m ({100 * off:+.0f} %). "
                        "The camera looked from above or from a corner (or size/height are wrong). Everything measured from it will be wrong. Take another photo: camera level with the object, "
                        "you see neither its top nor its side, upright edges are upright. There is none? Then use this one with angle() and leave reference() out.")
    elif abs(tilt) > 3 and not down:
        r["bad"] = f"DOUBTFUL MAIN PHOTO: it needs {tilt:g} degrees of levelling. Such photos are nearly always taken from a corner or from above. Take another one, or prove it with height= (real height)."
    if m is not None and not r["bad"]:
        H_, W_ = m.shape
        n_ = max(box[2] - box[0], box[3] - box[1])
        off_ = [k_ for k_, e_ in (("top", m[:2]), ("bottom", m[-2:]), ("left", m[:, :2].T), ("right", m[:, -2:].T)) if int(e_.any(0).sum()) > 0.05 * n_]
        if off_ and not without:
            r["warn"] = f"CUT OFF: the object runs out of the photo at the {' and '.join(off_)}. What is missing there cannot be measured. Take a photo that shows all of it. Or is that a second object, a table, a hand? Then leave it out: without=[[(x, y), (x, y), ...]], a polygon in photo pixels around it. Never cut the object out by hand: the kit does it far more exactly."
        elif plain is None and view != "top":
            b_ = _blocked(r)
            if b_ and b_[0] > 0.06:
                u_ = sorted(r["left"] + (c_ * W_ - box[0]) / ppm * sg for c_ in b_[1:])
                r["warn"] = (f"SOMETHING STANDS IN FRONT: plants, a ridge or an edge seem to hide the lower part of the object between {'xyz'[ax]}={u_[0]:.3f} and {u_[1]:.3f}. "
                             "Open the photo. Are paws, wheels or feet hidden? Then take another photo: hidden parts come out as ugly stumps, and the plants get printed on the model.")
    if r.get("warn"):
        _S["notes"].append(r["warn"])
    try:
        rt_ = _S["project"] or ""
        if rt_ and os.path.isdir(rt_) and not any(re.match(r"pick_\d+\.png$", q) for q in os.listdir(rt_)):
            many = sum(len([q for q in os.listdir(os.path.join(rt_, d)) if re.match(r"ref_\d+\.", q)]) for d in os.listdir(rt_) if d.lower().startswith("ref") and os.path.isdir(os.path.join(rt_, d)))
            if many >= 4:
                _S["notes"].append(f"{many} photos were found but never compared. Before you build on this main photo: mk.pick(project) judges all of them and shows the best side by side. A better main photo improves the model more than anything else.")
    except OSError:
        pass
    if r["bad"]:
        _S["notes"].append(r["bad"])
    return dict(**({"problem": r["bad"] or r["warn"]} if r["bad"] or r.get("warn") else {}), width=round(size, 4), height=round(hgt, 4), box=list(box), outline_found=m is not None)


# --------------------------------------------------------------------------
# photos taken from any direction
# --------------------------------------------------------------------------


def angle(image, points=None, box=None, without=(), seen=None):
    """A photo taken from a corner or from above, any lens. The kit works out where its camera stood; every build is then also shown from exactly there, beside the photo.
    Easy way, enough to judge shape and proportions: angle("refs/photo.jpg", seen=(az, el)), no points. seen = your guess of where the camera stood: 0 = in front, 30 = you also see the right side of the object (+x), -30 = the left side; el = 0 level, 25 = you see its top.
    20 degrees off do not matter, the wrong side does. Each build of main.py then finds the exact camera from the outline of your model. The better the model, the better the camera.
    Exact way, to measure unknown lengths:
    points = at least 6, better 8-10 spots you can see in the photo AND know in the model: [((x, y, z), (px, py)), ...], metres and photo pixels. Corners, ends, centres of round things;
    spread over the whole object, left and right, near and far, high and low, never all in one plane.
    A coordinate you do not know gets a name, and the kit measures it. The same name = the same number, "-w" = its mirror image. Symmetrical things give the best points:
    (("-w", -0.10, "h"), (px, py)) and (("w", -0.10, "h"), (px, py)) are the left and right end of one edge. Two or three real lengths must be known (overall width, height, depth).
    Call spec(size=...) first: nothing can lie outside the known size, which rules out false solutions. seen = (az, el): your rough guess of where the camera stood, 0 = front, 90 = right side, -90 = left; el = degrees above.
    box, without: as in reference(). For things that do not change their pose. Open the check picture of mk.grid("<project>", photo=1) before you trust it."""
    if not os.path.isabs(image):
        image = os.path.join(_S["project"] or os.getcwd(), image)
    if not os.path.exists(image):
        raise FileNotFoundError(f"angle: photo not found: {image}")
    im = bpy.data.images.load(image, check_existing=False)
    w, h = im.size
    bpy.data.images.remove(im)
    if not points:
        if not seen:
            _S["notes"].append("angle: pass seen=(az, el), your guess of where the camera stood. Without it front and back can be mixed up.")
        _S.setdefault("angles", []).append(dict(auto=True, image=image, w=w, h=h, box=box, without=without, seen=tuple(float(v) for v in seen) if seen else None))
        return dict(camera="is found from the outline of the model at the next build of main.py")
    P, q = [], []
    for i, t in enumerate(points):
        try:
            (a, b) = t
            a = tuple(f"p{i + 1}{'xyz'[j]}" if c is None else c.strip() if isinstance(c, str) and re.fullmatch(r"\s*-?[A-Za-z]\w*\s*", c) else float(c) for j, c in enumerate(a))
            b = tuple(float(c) for c in b)
            assert len(a) == 3 and len(b) == 2
        except Exception:
            raise ValueError(f"angle: point {i + 1} must be ((x, y, z), (px, py)), got {t!r}")
        if not (-0.02 * w <= b[0] <= 1.02 * w and -0.02 * h <= b[1] <= 1.02 * h):
            raise ValueError(f"angle: point {i + 1} lies at pixel {b}, but the photo is only {w} x {h}. Read the pixels off mk.grid(photo, pixels=True).")
        P.append(a)
        q.append(b)
    free = len({c.lstrip("-") for a in P for c in a if isinstance(c, str)})
    if 2 * len(P) - free < 11:
        raise ValueError(f"angle: {len(P)} points{f' with {free} unknown numbers' if free else ''} are not enough. Every point gives 2 facts, the camera needs 7, every unknown 1, and 4 must be left over to check. Add {math.ceil((11 - 2 * len(P) + free) / 2)} more points, or points that share unknowns (left and right end of the same edge).")
    if not any(((_S["spec"] or {}).get("size") or (None,))):
        _S["notes"].append("angle: call spec(size=(width, depth, height)) above angle(). The known size rules out false solutions.")
    s = _solve_camera(P, np.array(q), w, h, seen)
    s.update(image=image, w=w, h=h, box=box, without=without, P=P, q=np.array(q))
    _S.setdefault("angles", []).append(s)
    n = len(_S["angles"])
    worst = [i for i in np.argsort(-s["err"]) if i not in s["left_out"]][:3]
    for i in s["left_out"]:
        t = f"angle photo {n}: point {i + 1} {tuple(c if isinstance(c, str) else round(c, 4) for c in P[i])} is wrong and was left out. All others fit to {s['rms']:.0f} px without it. By them it lies near pixel ({s['put'][i][0]:.0f}, {s['put'][i][1]:.0f}), not at ({q[i][0]:.0f}, {q[i][1]:.0f}): look there on mk.grid(photo, pixels=True, box=...) and correct the pixels, or correct its real position."
        s.setdefault("bad_points", []).append(t)
        _S["notes"].append(t)
    lim = 0.012 * max(w, h)
    if s["rms"] > lim:
        s["bad"] = (f"angle photo {n}: the points do not fit together, on average {s['rms']:.0f} px off. Most likely wrong: " +
                    ", ".join(f"point {i + 1} {tuple(c if isinstance(c, str) else round(c, 4) for c in P[i])} is {s['err'][i]:.0f} px away" for i in worst) + ". Read its pixels again on a zoomed mk.grid(photo, pixels=True, box=...), or its real position is wrong.")
        _S["notes"].append(s["bad"])
    if s["twins"]:
        s["unsure"] = (f"angle photo {n}: NOT CERTAIN. The camera at az {s['az']:.0f}, el {s['el']:.0f} fits, but so does " + " or ".join(f"az {a_}, el {e_}" for a_, e_ in s["twins"]) +
                       ". Look at the photo, decide roughly where its camera stood and pass seen=(az, el); and replace names in the points by real numbers wherever you know them (a point with an unknown depth AND an unknown height hardly helps).")
        _S["notes"].append(s["unsure"])
    K = s["X"]
    sv = np.linalg.svd(K - K.mean(0), compute_uv=False)
    if sv[2] < 0.06 * sv[0]:
        s["flat"] = f"angle photo {n}: all points lie in one plane. Add two that lie well above or behind the others, or the camera is a guess."
        _S["notes"].append(s["flat"])
    return {k: s[k] for k in ("az", "el", "lens", "measured") if k in s}


def _solve_camera(P, q, w, h, seen=None):
    """Camera place, turn and focal length from points, with unknown coordinates solved along the way."""
    big = max(w, h)
    names = list(dict.fromkeys(c.lstrip("-") for a in P for c in a if isinstance(c, str)))
    unk = [(i, k, names.index(c.lstrip("-")), -1.0 if c[0] == "-" else 1.0) for i, a in enumerate(P) for k, c in enumerate(a) if isinstance(c, str)]
    X0 = np.array([[np.nan if isinstance(c, str) else c for c in a] for a in P])
    sp = (_S["spec"] or {}).get("size") or (None, None, None)
    known = [X0[:, k][~np.isnan(X0[:, k])] for k in range(3)]
    mid = [float((k_.min() + k_.max()) / 2) if len(k_) else ((sp[i] or 0) / 2 if i == 2 else 0.0) for i, k_ in enumerate(known)]
    X0 = np.where(np.isnan(X0), np.array(mid), X0)
    ctr = X0.mean(0)
    ext = float(np.linalg.norm(np.ptp(X0, 0))) or 1.0
    start = np.zeros(len(names))  # where the unknowns begin: the middle of what is known, mirrored pairs a bit to their own side
    for i, k, j, sg_ in unk:
        start[j] = 0.25 * ext if any(q_[2] == j and q_[3] < 0 for q_ in unk) else mid[k]
    f0 = 1.7 * big
    dist = f0 * ext / max(1.0, float(np.linalg.norm(np.ptp(q, 0))))
    sig = 0.004 * big
    ground = (_S["spec"] or {}).get("ground", True)
    room = [(None, None) if not v else (0.0, float(v)) if i == 2 and ground else (-v / 2, v / 2) for i, v in enumerate(sp)]
    ga, ge = (math.radians(float(v)) for v in seen) if seen else (0.0, 0.0)
    gd = np.array([math.sin(ga) * math.cos(ge), -math.cos(ga) * math.cos(ge), math.sin(ge)])

    lens_ = [j for j in range(len(names)) if any(q_[2] == j and q_[3] < 0 for q_ in unk)]

    def rot(v):
        t = float(np.linalg.norm(v))
        if t < 1e-12:
            return np.eye(3)
        k = v / t
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K

    def proj(p, R0):
        X = X0.copy()
        for i, k, j, sg_ in unk:
            X[i, k] = sg_ * (start[j] + p[7 + j] * ext)
        R = R0 @ rot(p[3:6])
        c = (X - ctr) / ext @ R - p[:3]
        z = np.maximum(-c[:, 2], 0.05)
        f = f0 * math.exp(p[6])
        return np.stack([w / 2 + f * c[:, 0] / z, h / 2 - f * c[:, 1] / z], 1), R, X

    def res(p, R0):
        a, R, X = proj(p, R0)
        e = (a - q) / sig * use[:, None]
        n = np.linalg.norm(e, axis=1)
        e = e * np.sqrt(1 / np.maximum(1, n / 3))[:, None]  # one wrong point must not pull everything along
        roll = math.asin(max(-1, min(1, R[2, 0])))
        more = [p[6] / 0.35, roll / 0.10]
        if ground:  # nobody looks at a thing on the floor from below: this is the inside-out solution
            more.append(max(0.0, -0.02 - R[2, 2]) / 0.02)
        if seen:
            more.extend((R[:, 2] - gd) / 0.35)
        for i, k, j, _s in unk:  # nothing lies outside the known size
            lo_, hi_ = room[k]
            if lo_ is not None:
                t_ = 0.02 * (hi_ - lo_)
                more.append((max(0.0, X[i, k] - hi_ - t_) + max(0.0, lo_ - t_ - X[i, k])) / (0.01 * ext))
        for j in lens_:  # mirrored pairs: the plain name is the positive side
            more.append(max(0.0, -(start[j] + p[7 + j] * ext)) / (0.01 * ext))
        return np.concatenate([e.ravel(), more, 0.15 * p[7:]])

    use = np.ones(len(P))

    def descend(p, R0, stop=None, top=60):
        lam, r = 1e-2, res(p, R0)
        c = float(r @ r)
        for it in range(top):
            J = np.stack([(res(p + dp, R0) - r) / 1e-5 for dp in np.eye(len(p)) * 1e-5], 1)
            A, g = J.T @ J, J.T @ r
            for _ in range(6):
                st = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-6), -g)
                st *= min(1, 0.5 / max(1e-9, float(np.abs(st[3:7]).max())))
                r2 = res(p + st, R0)
                c2 = float(r2 @ r2)
                if c2 < c:
                    break
                lam = min(lam * 5, 1e6)
            else:
                break
            done = c - c2 < 1e-7 * c
            p, r, c, lam = p + st, r2, c2, max(lam / 5, 1e-7)
            if done or it == 12 and stop and c > 40 * stop:
                break
        return c, p, R0

    tries = []
    for el in (8, 30, 55, 80) + (() if ground else (-15, -45)):
        for az in range(0, 360, 30):
            a, e = math.radians(az), math.radians(el)
            d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
            R0 = np.array((-d).to_track_quat("-Z", "Y").to_matrix())
            p = np.zeros(7 + len(names))
            p[2] = dist / ext
            cx, cy = q.mean(0)
            p[0], p[1] = -(cx - w / 2) / f0 * p[2], (cy - h / 2) / f0 * p[2]
            tries.append(descend(p, R0, min((t_[0] for t_ in tries), default=None)))
    tries.sort(key=lambda t_: t_[0])
    best = tries[0]
    off = lambda t_: np.linalg.norm(proj(t_[1], t_[2])[0] - q, axis=1)
    left = []
    while len(left) < 2 and 2 * (len(P) - len(left) - 1) - len(names) >= 12:  # one wrong point tips the whole camera: which one is it?
        on = use > 0
        now = float(np.sqrt(np.mean(off(best)[on] ** 2)))
        if now < 0.005 * big:
            break
        seeds, cand = [], []
        for t_ in tries:
            d_ = (t_[2] @ rot(t_[1][3:6]))[:, 2]
            if all(float(d_ @ o_) < 0.97 for _t, o_ in seeds):
                seeds.append((t_, d_))
            if len(seeds) == 7:
                break
        for i in np.flatnonzero(on):
            use[i] = 0
            t_ = min((descend(s_[0][1], s_[0][2], top=25) for s_ in seeds), key=lambda v: v[0])
            cand.append((float(np.sqrt(np.mean(off(t_)[use > 0] ** 2))), i, t_))
            use[i] = 1
        cand.sort(key=lambda v: v[0])
        if cand[0][0] > 0.5 * now or len(cand) > 1 and cand[0][0] > 0.75 * cand[1][0]:  # no single culprit
            break
        left.append(int(cand[0][1]))
        use[left[-1]] = 0
        best = descend(cand[0][2][1], cand[0][2][2])
    c, p, R0 = best
    # does a camera somewhere else explain the points just as well?
    twin, d0 = [], (R0 @ rot(p[3:6]))[:, 2]
    for t_ in tries:
        if left:
            t_ = descend(t_[1], t_[2], top=25)
        d_ = (t_[2] @ rot(t_[1][3:6]))[:, 2]
        if t_[0] < 2.5 * c + 12 and float(d_ @ d0) < math.cos(math.radians(9)) and all(float(d_ @ o_) < 0.985 for o_ in twin):
            twin.append(d_)
    a, R, X = proj(p, R0)
    f = f0 * math.exp(p[6])
    C = ctr + ext * (R @ p[:3])
    d = R[:, 2]
    out = dict(R=R, C=C, f=f, X=X, err=np.linalg.norm(a - q, axis=1), az=round(math.degrees(math.atan2(d[0], -d[1])), 1), el=round(math.degrees(math.asin(max(-1, min(1, d[2])))), 1), lens=f"{36 * f / big:.0f} mm")
    out["rms"], out["left_out"], out["put"] = float(np.sqrt(np.mean(out["err"][use > 0] ** 2))), left, a
    out["twins"] = [(round(math.degrees(math.atan2(v[0], -v[1]))), round(math.degrees(math.asin(max(-1, min(1, v[2])))))) for v in twin[:3]]
    if names:
        r = res(p, R0)
        J = np.stack([(res(p + dp, R0) - r) / 1e-5 for dp in np.eye(len(p)) * 1e-5], 1)
        sd = np.sqrt(np.diag(np.linalg.pinv(J.T @ J))) * max(0.5, out["rms"] / sig) * ext
        out["measured"] = [f"{n_} = {start[j] + p[7 + j] * ext:.4f} (+- {sd[7 + j]:.4f})" + (" NOT RELIABLE: give more points near it" if sd[7 + j] > 0.05 * ext else "") for j, n_ in enumerate(names)]
        out["known"] = {n_: float(start[j] + p[7 + j] * ext) for j, n_ in enumerate(names)}
    return out



def _surface(objs, dg, n=20000):
    """Points spread evenly over the surface of these objects, world coordinates."""
    T = []
    for o in objs:
        if o.type not in ("MESH", "CURVE", "FONT", "SURFACE", "META") or o.get("mk_fur"):
            continue
        ev = o.evaluated_get(dg)
        try:
            me = ev.to_mesh()
        except RuntimeError:
            continue
        me.calc_loop_triangles()
        if len(me.loop_triangles):
            v, t = np.empty(3 * len(me.vertices), np.float32), np.empty(3 * len(me.loop_triangles), np.int32)
            me.vertices.foreach_get("co", v)
            me.loop_triangles.foreach_get("vertices", t)
            M = np.array(o.matrix_world)
            T.append((v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])[t.reshape(-1, 3)])
        ev.to_mesh_clear()
    if not T:
        raise ValueError("there is no surface to match")
    T = np.concatenate(T)
    ar = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    rng = np.random.default_rng(5)
    i = np.searchsorted(np.cumsum(ar), (np.arange(n) + rng.random(n)) / n * ar.sum()).clip(0, len(T) - 1)
    a, b = rng.random((2, n, 1))
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    T = T[i]
    return (T[:, 0] + a * (T[:, 1] - T[:, 0]) + b * (T[:, 2] - T[:, 0])).astype(np.float64)


def _crate(size, n=16000):
    # points on a box of the real size, standing on the floor
    w, d, h = size
    rng = np.random.default_rng(3)
    A = np.array([d * h, d * h, w * h, w * h, w * d, w * d], float)
    side, P = rng.choice(6, n, p=A / A.sum()), rng.random((n, 3))
    P[np.arange(n), side // 2] = side % 2
    return (P - (0.5, 0.5, 0.0)) * (w, d, h)


def _find_camera(s, objs, dg, crate=None):
    """Where did the camera of this photo stand? Turns and moves a camera until outline and depth of the model lie on the photo."""
    a, m, k = _angle_photo(s)
    if m is None or not m.any():
        raise ValueError("the object could not be cut out of this photo. Give box=(x0, y0, x1, y1) in pixels, or take another photo")
    if crate is not None:
        P, pane = _crate(crate), None
    else:
        solid_, clear_ = [o for o in objs if not _glassy(o)], [o for o in objs if _glassy(o)]
        if solid_ and clear_:
            P, G_ = _surface(solid_, dg), _surface(clear_, dg, 7000)
            pane, P = np.concatenate([np.zeros(len(P), bool), np.ones(len(G_), bool)]), np.concatenate([P, G_])
        else:
            P, pane = _surface(objs, dg), None
    lo3, hi3 = P.min(0), P.max(0)
    ctr, ext = (lo3 + hi3) / 2, float(np.linalg.norm(hi3 - lo3))
    P = (P - ctr) / ext
    ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
    x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
    G, pad = 104, 10
    sc = G / max(x1 - x0, y1 - y0)
    gw, gh = int((x1 - x0) * sc) + 2 * pad + 1, int((y1 - y0) * sc) + 2 * pad + 1
    gx, gy = np.meshgrid(x0 + (np.arange(gw) + 0.5 - pad) / sc - 0.5, y0 + (np.arange(gh) + 0.5 - pad) / sc - 0.5)
    r_ = max(1, int(0.5 / sc))
    M = _sample(_blur(m[::1].astype(np.float32), 0.4 * r_) if r_ > 1 else m.astype(np.float32), gx, gy, 0.0) > 0.5
    Mh = _holes(M) if pane is not None else None
    near = None
    try:
        q = _nearness(s)
        if q is not None:
            near = _sample(q.astype(np.float32), gx * q.shape[1] / a.shape[1], gy * q.shape[0] / a.shape[0], 0.0)
    except Exception:
        near = None
    # full photo pixels: principal point in the middle of the picture
    w, h, big = s["w"], s["h"], max(s["w"], s["h"])
    bx = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) * k
    bs = np.array([x1 - x0, y1 - y0]) * float(k)
    few = P[np.unique(np.concatenate([np.argsort(P @ d)[-6:] for d in np.random.default_rng(1).normal(size=(160, 3))]))]
    seen = s.get("seen")

    def turn(az, el, ro):
        az, el = math.radians(az), math.radians(el)
        d = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
        x = np.array([math.cos(az), math.sin(az), 0.0])
        y = np.cross(d, x)
        c, t = math.cos(math.radians(ro)), math.sin(math.radians(ro))
        return np.stack([x * c + y * t, y * c - x * t, d], 1)

    def place(R, f):
        """Moves the camera until the outer box of the model is the outer box of the object in the photo."""
        c = few @ R
        t = np.array([0.0, 0.0, f / max(1.0, float(bs.max()))])
        for _ in range(6):
            z = np.maximum(t[2] - c[:, 2], 0.05)
            u, v = w / 2 + f * (c[:, 0] - t[0]) / z, h / 2 - f * (c[:, 1] - t[1]) / z
            su, sv = np.ptp(u), np.ptp(v)
            t[2] = max(0.6, t[2] * float(math.sqrt(su * sv / (bs[0] * bs[1])) if crate is None else min(su / bs[0], sv / bs[1])))
            t[0] += ((u.min() + u.max()) / 2 - bx[0]) * t[2] / f
            t[1] -= ((v.min() + v.max()) / 2 - bx[1]) * t[2] / f
        return t

    def score(p, detail=False, S=None):
        R, f, t = turn(p[0], p[1], p[2]), 1.7 * big * math.exp(p[3]), p[4:7]
        c = (P * S if S is not None else P) @ R
        z = t[2] - c[:, 2]
        if z.min() < 0.05:
            return -1.0
        u, v = (w / 2 + f * (c[:, 0] - t[0]) / z) / k, (h / 2 - f * (c[:, 1] - t[1]) / z) / k
        i, j = np.floor((u - x0) * sc + pad).astype(int), np.floor((v - y0) * sc + pad).astype(int)
        ok = (i >= 0) & (i < gw) & (j >= 0) & (j < gh)
        n = j[ok] * gw + i[ok]

        def spread(n):
            B = np.bincount(n, minlength=gw * gh).reshape(gh, gw) > 0
            q = np.pad(B, 1)
            D = q[1:-1, 1:-1] | q[:-2, 1:-1] | q[2:, 1:-1] | q[1:-1, :-2] | q[1:-1, 2:]
            q = np.pad(D, 1, constant_values=True)
            return B | (q[1:-1, 1:-1] & q[:-2, 1:-1] & q[2:, 1:-1] & q[1:-1, :-2] & q[1:-1, 2:])
        B = spread(n)
        out_ = 1 - ok.mean()
        both = B & M
        un_ = B | M
        if pane is not None:
            un_ = un_ & ~(Mh & spread(n[pane[ok]]))
        iou = both.sum() / max(1, un_.sum()) - out_
        if crate is not None:
            iou -= 2.5 * (M & ~B).sum() / max(1, M.sum())
        g = iou
        if near is not None:
            Z = np.full(gw * gh, np.inf)
            np.minimum.at(Z, n, z[ok])
            Z = Z.reshape(gh, gw)
            q_ = both & np.isfinite(Z)
            if q_.sum() > 60:
                A_, B_ = 1 / Z[q_], near[q_]
                g += 0.15 * float(((A_ - A_.mean()) * (B_ - B_.mean())).mean() / max(1e-9, A_.std() * B_.std()))
        g -= 0.012 * (p[3] / 0.4) ** 2 + 0.010 * (p[2] / 4) ** 2 + (0.02 * max(0.0, -p[1] / 4) if ((_S["spec"] or {}).get("ground", True)) else 0)
        if seen:
            g -= 0.010 * (((p[0] - seen[0] + 180) % 360 - 180) / 20) ** 2 + (0.010 if crate is None else 0.10) * ((p[1] - seen[1]) / 15) ** 2
        return (iou, g) if detail else g

    def climb(p, st, its, S=False):
        """Nelder-Mead."""
        f_ = (lambda q: -score(q)) if not S else (lambda q: -score(q[:7], S=np.array([math.exp(q[7]), math.exp(q[8]), 1.0]) / math.exp((q[7] + q[8]) / 3)) + 0.01 * ((q[7] / 0.35) ** 2 + (q[8] / 0.35) ** 2))
        X = [np.array(p, float)] + [np.array(p, float) + d_ for d_ in np.diag(st)]
        F = [f_(q) for q in X]
        for _ in range(its):
            o = np.argsort(F)
            X, F = [X[i] for i in o], [F[i] for i in o]
            c = np.mean(X[:-1], 0)
            r = c + (c - X[-1])
            fr = f_(r)
            if fr < F[0]:
                e = c + 2 * (c - X[-1])
                fe = f_(e)
                X[-1], F[-1] = (e, fe) if fe < fr else (r, fr)
            elif fr < F[-2]:
                X[-1], F[-1] = r, fr
            else:
                q = c + 0.5 * (X[-1] - c)
                fq = f_(q)
                if fq < F[-1]:
                    X[-1], F[-1] = q, fq
                else:
                    X = [X[0]] + [X[0] + 0.5 * (x - X[0]) for x in X[1:]]
                    F = [F[0]] + [f_(x) for x in X[1:]]
        i = int(np.argmin(F))
        return X[i], -F[i]

    azs = [seen[0] + d for d in range(-40, 41, 8)] if seen else range(0, 360, 15)
    els = [seen[1] + d for d in range(-18, 19, 6)] if seen else (5, 18, 32, 48)
    first = []
    for az in azs:
        for el in els:
            for lf in (-0.25, 0.35):
                if el <= 88:
                    p = np.concatenate([[az, el, 0.0, lf], place(turn(az, el, 0.0), 1.7 * big * math.exp(lf))])
                    first.append((score(p), tuple(p)))
    first.sort(reverse=True)
    seeds = []
    for g, p in first:
        if all(abs((p[0] - q[0] + 180) % 360 - 180) > 12 or abs(p[1] - q[1]) > 9 for q in seeds):
            seeds.append(p)
        if len(seeds) == 5:
            break
    st = np.array([5.0, 4.0, 1.5, 0.15, 0.03, 0.03, 0.12])
    L = sorted((climb(p, st, 130)[::-1] for p in seeds), key=lambda q: -q[0])
    g, p = L[0]
    for f_ in (0.6, 0.3):
        p, g = climb(p, st * f_, 220)
    iou = score(p, True)[0]
    R, f = turn(p[0], p[1], p[2]), 1.7 * big * math.exp(p[3])
    s.update(R=R, C=ctr + ext * (R @ p[4:7]), f=f, az=round((p[0] + 180) % 360 - 180, 1), el=round(p[1], 1), lens=f"{36 * f / big:.0f} mm", match=round(100 * float(iou), 1))
    s["twins"] = [(round((q[0] + 180) % 360 - 180), round(q[1])) for g_, q in L[1:] if g_ > L[0][0] - 0.012 and (abs((q[0] - p[0] + 180) % 360 - 180) > 14 or abs(q[1] - p[1]) > 14)][:2]
    # would other proportions fit clearly better?
    if iou > 0.6 and crate is None:
        q, g2 = max((climb(np.concatenate([p, e_]), np.concatenate([st * 0.6, [0.10, 0.10]]), 260, True) for e_ in ([0.0, 0.0], [0.15, 0.25], [-0.15, -0.25], [0.2, -0.1])), key=lambda v: v[1])
        q, g2 = climb(q, np.concatenate([st * 0.3, [0.04, 0.04]]), 260, True)
        S = np.array([math.exp(q[7]), math.exp(q[8]), 1.0]) / math.exp((q[7] + q[8]) / 3)
        i2 = score(q[:7], True, S)[0]
        S = S / S[2]
        s["raw"] = (round(float(iou), 4), round(float(i2), 4), [round(float(v), 3) for v in S])
        if i2 > iou + 0.02 and max(abs(math.log(S[0])), abs(math.log(S[1]))) > 0.05:
            sz = (hi3 - lo3)
            s["proportions"] = (f"The photo fits better ({100 * iou:.0f} -> {100 * i2:.0f} %) if the model were {sz[0] * S[0]:.3f} wide and {sz[1] * S[1]:.3f} deep at its height of {sz[2]:.3f} "
                                f"(now {sz[0]:.3f} wide, {sz[1]:.3f} deep). A hint, not a measurement: check it on the photo, real sizes from spec() win.")
    X = np.array([[(lo3, hi3)[(n_ >> i_) & 1][i_] for i_ in range(3)] for n_ in range(8)])
    s.update(X=X, q=_to_photo(s, X)[0], P=[tuple(v) for v in X], err=np.zeros(8), rms=0.0, left_out=[], put=None)
    s["put"] = s["q"]
    if crate is not None:
        return
    try:
        with open(_beside(s["image"], "cam") + ".json", "w") as fh:
            json.dump(dict(R=R.tolist(), C=s["C"].tolist(), f=f, az=s["az"], el=s["el"], lens=s["lens"], X=X.tolist(), match=s["match"]), fh)
    except OSError:
        pass


def _not_level(r, match):
    """Was the main photo really taken straight from the front? Looks for a camera that explains its outline much better."""
    q = r["asked"]
    if match > 84 or r["down"] or q["tilt"] or r["view"] != "front" or r["mask"] is None or any(o.get("mk_headof") or o.get("mk_fur") for o in bpy.context.scene.objects):
        return None
    s = dict(auto=True, image=r["image"], w=r["a"].shape[1], h=r["a"].shape[0], box=q["box"], without=q["without"], seen=(0.0, 14.0))
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    _find_camera(s, [o for o in _model_objects() if not o.get("mk_ctx")], dg)
    if s["match"] < match + 9 or s["match"] < (45 if abs(s["az"]) < 13 and s["el"] < 15 else 60):
        return None
    if abs(s["az"]) < 13 and s["el"] < 15:
        _S["notes"].append(f"The main photo was taken from close by: with its real camera your model fits it to {s['match']:.0f} %, flat from the front only to {match:.0f} %. Add angle({os.path.relpath(r['image'], _S['project'] or os.getcwd())!r}, seen=({s['az']:.0f}, {s['el']:.0f})) below reference() and go by angle_image and angle_errors, not by compare_image.".replace("\\", "/"))
        return None
    return (f"WRONG USE OF THE MAIN PHOTO: it was not taken straight from the front. Seen from az {s['az']:.0f}, el {s['el']:.0f} your model fits it to {s['match']:.0f} %, from the front only to {match:.0f} %. Everything measured from it with reference() is wrong, "
            f"and photo= prints things in the wrong place. Take a level photo; if there is none, delete reference() and write angle({os.path.relpath(r['image'], _S['project'] or os.getcwd())!r}, seen=({s['az']:.0f}, {s['el']:.0f})) instead.").replace("\\\\", "/")


def _known_camera(s):
    """The camera found in the last build of the whole model."""
    try:
        with open(_beside(s["image"], "cam") + ".json") as fh:
            j = json.load(fh)
    except (OSError, ValueError):
        return False
    s.update({k_: np.array(v_) if isinstance(v_, list) else v_ for k_, v_ in j.items()})
    s.update(q=_to_photo(s, s["X"])[0], P=[tuple(v) for v in s["X"]], err=np.zeros(len(s["X"])), rms=0.0, left_out=[], twins=[])
    s["put"] = s["q"]
    return True




def _to_photo(s, X):
    c = (np.asarray(X, float).reshape(-1, 3) - s["C"]) @ s["R"]
    z = np.maximum(-c[:, 2], 1e-6)
    return np.stack([s["w"] / 2 + s["f"] * c[:, 0] / z, s["h"] / 2 - s["f"] * c[:, 1] / z], 1), z


def _angle_photo(s):
    """Pixels and object mask of an angled photo, at most about 2400 px."""
    if "a" not in s:
        a, m = _photo(s["image"])
        if m is None:
            m, s["why"] = _auto_cut(s["image"], s["box"])
            m = _mask(a) if m is None else m
        if m is not None:
            m = m.copy()
            yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
            for b in s["without"]:
                if hasattr(b[0], "__len__"):
                    q = np.zeros_like(m)
                    for (xa, ya), (xb, yb) in zip(b, list(b[1:]) + [b[0]]):
                        if ya != yb:
                            q ^= ((ya > yy) != (yb > yy)) & (xx < (xb - xa) * (yy - ya) / (yb - ya) + xa)
                    m[q] = False
                else:
                    m[(yy >= min(b[1], b[3])) & (yy < max(b[1], b[3])) & (xx >= min(b[0], b[2])) & (xx < max(b[0], b[2]))] = False
            if s["box"]:
                b = s["box"]
                m &= (yy >= b[1]) & (yy < b[3]) & (xx >= b[0]) & (xx < b[2])
            m = _clean(m) if m.any() else None
        k = math.ceil(max(a.shape[:2]) / 2400)
        s.update(a=_shrink(a, k).astype(np.float32), m=None if m is None else _shrink(m.astype(np.float32), k) > 0.5, k=k)
    return s["a"], s["m"], s["k"]


def _line(img, a, b, col, t=1):
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 2
    if not np.isfinite(n) or n > 60000:
        return
    x, y = np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)
    for dx in range(-t + 1, t):
        for dy in range(-t + 1, t):
            i, j = np.round(y + dy).astype(int), np.round(x + dx).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < img.shape[0]) & (j < img.shape[1])
            img[i[ok], j[ok]] = col


def _angle_sheet(s, path):
    """The photo with the given points, where the solved camera puts them, and a box in the real size."""
    a, m, k = _angle_photo(s)
    H0, W0 = a.shape[:2]
    z = 1500 / max(H0, W0)
    W, H = int(W0 * z), int(H0 * z)
    xs, ys = np.meshgrid(np.linspace(0, W0 - 1.01, W), np.linspace(0, H0 - 1.01, H))
    img = _sample(a, xs, ys).astype(np.float32) * 0.85
    at = lambda X: _to_photo(s, X)[0] * z / k
    sp = (_S["spec"] or {}).get("size") or (None,) * 3
    lo, hi = s["X"].min(0), s["X"].max(0)
    for i in range(3):
        if sp[i]:
            lo[i], hi[i] = (0, sp[i]) if i == 2 else (-sp[i] / 2, sp[i] / 2)
    c = np.array([[(lo, hi)[(n >> i) & 1][i] for i in range(3)] for n in range(8)])
    p = at(c)
    for n in range(8):
        for i in range(3):
            if not n >> i & 1:
                _line(img, p[n], p[n | 1 << i], (1.0, 0.55, 0.0) if i < 2 and not n >> 2 & 1 else (1.0, 0.85, 0.2), 2)
    given, got = s["q"] * z / k, at(s["X"])
    for i, (g, t) in enumerate(zip(given, got)):
        for d in ((9, 0), (0, 9)):
            _line(img, (g[0] - d[0], g[1] - d[1]), (g[0] + d[0], g[1] + d[1]), (0.1, 1.0, 0.3), 2)
        r_ = [(t[0] + 9 * math.cos(q), t[1] + 9 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 17)]
        for u, v in zip(r_, r_[1:]):
            _line(img, u, v, (1.0, 0.1, 0.1), 2)
        x, y = int(np.clip(g[0] + 10, 0, W - 30)), int(np.clip(g[1] - 24, 0, H - 24))
        _label(img, str(i + 1), x, y)
    _write_png(path, img)


def _pixel_sheet(image, box, path):
    """A photo with rulers in photo pixels."""
    a, m = _photo(image)
    h, w = a.shape[:2]
    x0, y0, x1, y1 = (0, 0, w, h) if box is None else (max(0, min(box[0], box[2])), max(0, min(box[1], box[3])), min(w, max(box[0], box[2])), min(h, max(box[1], box[3])))
    z = 1500 / max(x1 - x0, y1 - y0)
    W, H = int((x1 - x0) * z), int((y1 - y0) * z)
    xs, ys = np.meshgrid(np.linspace(x0, x1 - 1.01, W), np.linspace(y0, y1 - 1.01, H))
    img = _sample(a, xs, ys).astype(np.float32)
    raw = max(x1 - x0, y1 - y0) / 14
    e = 10 ** math.floor(math.log10(raw))
    step = max(1, int(next(q * e for q in (1, 2, 5, 10) if q * e >= raw * 0.99)))
    for sub, al in ((step / 5, 0.14), (step, 0.55)):
        for i in range(math.ceil(x0 / sub), math.floor((x1 - 1) / sub) + 1):
            x = min(W - 1, int(round((i * sub - x0) * z)))
            img[:, x] = img[:, x] * (1 - al) + np.array([0, 0.45, 0.9]) * al
        for i in range(math.ceil(y0 / sub), math.floor((y1 - 1) / sub) + 1):
            y = min(H - 1, int(round((i * sub - y0) * z)))
            img[y] = img[y] * (1 - al) + np.array([0, 0.45, 0.9]) * al
    for i in range(math.ceil(x0 / step), math.floor((x1 - 1) / step) + 1):
        _label(img, str(i * step), min(max(0, int((i * step - x0) * z) - 20), W - 66), 0)
    for i in range(math.ceil(y0 / step), math.floor((y1 - 1) / step) + 1):
        y = int((i * step - y0) * z)
        if 24 < y < H - 24:
            _label(img, str(i * step), 0, y - 11)
    _write_png(path, img)
    return step


def _straight(s, ax, at, crop):
    """A flat face of the object, seen squarely, cut out of an angled photo: a stand-in for reference() that grid() can draw on."""
    a, m, k = _angle_photo(s)
    right, up = ((1, 2), (0, 2), (0, 1))[ax]
    side = s["C"][ax] - at
    if abs(side) < 1e-6 or abs(s["R"][ax, 2]) < 0.12:
        raise ValueError(f"grid: this photo looks along the plane {'xyz'[ax]} = {at}, nothing can be read there. Take another plane or photo.")
    sg = 1 if ax == 2 or (side < 0) == (ax == 1) else -1
    sp = (_S["spec"] or {}).get("size") or (None,) * 3
    lo, hi = s["X"].min(0), s["X"].max(0)
    for i in range(3):
        if sp[i]:
            lo[i], hi[i] = (0, sp[i]) if i == 2 else (-sp[i] / 2, sp[i] / 2)
    r = [lo[right], lo[up], hi[right], hi[up]] if crop is None else [min(crop[0], crop[2]), min(crop[1], crop[3]), max(crop[0], crop[2]), max(crop[1], crop[3])]
    pad = 0.06 * max(r[2] - r[0], r[3] - r[1])
    r = [r[0] - pad, r[1] - pad, r[2] + pad, r[3] + pad]
    w, h = r[2] - r[0], r[3] - r[1]
    ppm = 1700 / max(w, h)
    W, H = int(w * ppm), int(h * ppm)
    U, V = np.meshgrid(np.linspace(r[0], r[2], W) if sg > 0 else np.linspace(r[2], r[0], W), np.linspace(r[3], r[1], H))
    X = np.empty((W * H, 3))
    X[:, ax], X[:, right], X[:, up] = at, U.ravel(), V.ravel()
    p = _to_photo(s, X)[0] / k
    img = _sample(a, p[:, 0].reshape(H, W), p[:, 1].reshape(H, W), 0.5).astype(np.float32)
    c = np.array([np.mean(s["X"], 0)] * 3)
    c[1, right] += 0.01 * w
    c[2, up] += 0.01 * w
    c[:, ax] = at
    t = _to_photo(s, c)[0]
    true = min(float(np.linalg.norm(t[1] - t[0])), float(np.linalg.norm(t[2] - t[0]))) / (0.01 * w)
    return dict(image=s["image"], a=img, mask=None, box=(0, 0, W, H), ppm=ppm, ax=right, sg=sg, up=up, left=r[0] if sg > 0 else r[2], bottom=r[1], size=(w, h), true=true)


def _compare_angle(path, s, solo):
    """The model seen by the camera of an angled photo: photo, model, overlay."""
    a, m, k = _angle_photo(s)
    if s.get("auto"):
        if not solo:
            dg = bpy.context.evaluated_depsgraph_get()
            dg.update()
            _find_camera(s, [o for o in _model_objects() if not o.get("mk_ctx")], dg)
        elif not _known_camera(s):
            raise ValueError("its camera is not known yet: build main.py once with all parts in rough shape")
    keep_studio, _S["studio"] = _S["studio"], dict(contrast=0.0)
    cyc, rig, cam, _ = _setup_studio()
    _S["studio"] = keep_studio
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    mine = [o for o in _model_objects() if not o.get("mk_ctx")]
    pts = np.concatenate([p for p in (_world_pts(o, dg) for o in mine) if len(p)])
    p, z = _to_photo(s, pts)
    p = p / k
    lo, hi = p.min(0), p.max(0)
    if not solo and m is not None:
        ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
        lo, hi = np.minimum(lo, (xs[0], ys[0])), np.maximum(hi, (xs[-1], ys[-1]))
    pad = (0.12 if solo else 0.05) * float(max(hi - lo))
    lo, hi = lo - pad, hi + pad
    if not solo:
        lo, hi = np.maximum(lo, 0), np.minimum(hi, (a.shape[1], a.shape[0]))
    cw, ch = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    if cw < 8 or ch < 8:
        raise ValueError("the model lies outside this photo: the points of angle() do not match the model")
    W = 1500 if cw > 1.25 * ch else int(min(860, 1200 * cw / ch))
    H = max(16, int(W * ch / cw))
    f, cx, cy = s["f"] / k, s["w"] / 2 / k, s["h"] / 2 / k
    d = cam.data
    d.type, d.sensor_fit, d.sensor_width = "PERSP", "HORIZONTAL", 36.0
    d.lens = 36.0 * f / cw
    d.shift_x = 0.5 - (cx - lo[0]) / cw
    d.shift_y = (0.5 - (1 - (cy - lo[1]) / ch)) * ch / cw
    d.clip_start, d.clip_end = float(z.min()) * 0.2, float(z.max()) * 5
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = Matrix(s["R"].tolist()).to_quaternion()
    cam.location = s["C"].tolist()
    rig.rotation_euler = (0, 0, math.radians(s["az"]))
    cyc.hide_render = True
    hidden = [o for o in bpy.context.scene.objects if o.get("mk_ctx")]
    for o in hidden:
        o.hide_render = True
    tmp = path + ".tile.png"
    _render(tmp, W, H, "BLENDER_EEVEE", 24, transparent=True)
    for o in hidden:
        o.hide_render = False
    cyc.hide_render = False
    d.sensor_fit, d.shift_x, d.shift_y = "AUTO", 0.0, 0.0
    t = _read_png(tmp)
    os.remove(tmp)
    mm = t[..., 3] > 0.5
    model = t[..., :3] * t[..., 3:] + 0.93 * (1 - t[..., 3:])
    xs, ys = np.meshgrid(lo[0] + (np.arange(W) + 0.5) * cw / W - 0.5, lo[1] + (np.arange(H) + 0.5) * ch / H - 0.5)
    photo = _sample(a, xs, ys).astype(np.float32)
    over = np.repeat(photo.mean(2, keepdims=True) * 0.55 + 0.42, 3, axis=2)
    over[_shift_sum(_edges(mm)) > 0] = (0.95, 0.05, 0.05)
    res = {}
    if m is not None:
        rm = _sample(m.astype(np.float32), xs, ys, 0.0) > 0.5
        if any(o.get("mk_headof") or o.get("mk_fur") for o in bpy.context.scene.objects):
            mm = _grow(_grow(mm, -2), 2) & mm
        g = max(2, int(0.004 * max(W, H)))
        R_ = s["R"]
        mm = _through_glass(mm, rm, lambda x, y: (Vector(s["C"].tolist()), Vector((R_ @ np.array([(lo[0] + (x + 0.5) * cw / W - cx) / f, -(lo[1] + (y + 0.5) * ch / H - cy) / f, -1.0])).tolist()).normalized()))
        if solo:
            res["outside_angle_photo_percent"] = round(100 * float((mm & ~rm).sum()) / max(1, int(mm.sum())), 1)
        else:
            res["angle_match_percent"] = round(100 * float((mm & rm).sum()) / max(1, int((mm | rm).sum())), 1)
            if s.get("auto"):
                res["angle_camera"] = f"az {s['az']:.0f}, el {s['el']:.0f}, {s['lens']}, found from the outline" + (". NOT CERTAIN, it could also be " + " or ".join(f"az {a_}, el {e_}" for a_, e_ in s["twins"]) + ": check seen=" if s.get("twins") else "")
                if s.get("proportions"):
                    res["angle_proportions"] = s["proportions"]
        org, found = Vector(s["C"].tolist()), []
        R = s["R"]
        hits = [(mm & ~_grow(rm, g), 1)] + ([] if solo else [(rm & ~_grow(mm, g), 0)])
        for q, much in hits:
            for n_, x_, y_, w_, h_ in sorted(_patches(q), reverse=True)[:6]:
                if n_ < 0.0008 * W * H:
                    continue
                yy, xx = np.where(mm[::4, ::4])  # the nearest spot of the model
                if not len(xx):
                    continue
                order = np.argsort((xx * 4 - x_) ** 2 + (yy * 4 - y_) ** 2)[:40:4]
                for i in order:
                    u, v = lo[0] + (xx[i] * 4 + 0.5) * cw / W, lo[1] + (yy[i] * 4 + 0.5) * ch / H
                    dr = Vector((R @ np.array([(u - cx) / f, -(v - cy) / f, -1.0])).tolist())
                    o_, ob = org.copy(), None
                    for _ in range(6):
                        hit, loc, _, _, ob, _ = bpy.context.scene.ray_cast(dg, o_, dr.normalized())
                        if not hit or not (ob.get("mk_ctx") or ob.get("mk_studio")):
                            break
                        o_ = loc + dr.normalized() * 1e-5
                    if hit and not ob.get("mk_ctx"):
                        break
                else:
                    continue
                mm_px = 1000 * float(-(R.T @ (np.array(loc) - s["C"]))[2]) / f * cw / W
                long_ = max(w_, h_)
                thick = n_ / long_
                where = ("top" if y_ < H / 3 else "bottom" if y_ > 2 * H / 3 else "middle") + " " + ("left" if x_ < W / 3 else "right" if x_ > 2 * W / 3 else "centre")
                txt = (f"{where} of the picture: " + (f"{ob.name} sticks out about {thick * mm_px:.0f} mm too far" if much else f"about {thick * mm_px:.0f} mm are missing beside {ob.name}") +
                       f", along {long_ * mm_px:.0f} mm, near x={loc[0]:.3f} y={loc[1]:.3f} z={loc[2]:.3f}")
                found.append((n_, txt))
        if found:
            res["angle_errors"] = [t_ for _, t_ in sorted(found, reverse=True)[:7]]
    if not _S["ref"]:
        try:
            far = lambda px, py: (Vector(s["C"].tolist()), Vector((R_ @ np.array([(lo[0] + (px + 0.5) * cw / W - cx) / f, -(lo[1] + (py + 0.5) * ch / H - cy) / f, -1.0])).tolist()).normalized())
            R_ = s["R"]
            tips = _colour_advice(dg, cam, 0, 0, model, photo, mm if m is None else mm & rm, far)
            if tips:
                res["colour_fixes"] = tips
        except Exception as e:
            res["colour_fixes_error"] = f"{type(e).__name__}: {e}"
    for t_, l in ((photo, "photo"), (model, "model"), (over, "overlay  red - model outline")):
        _label(t_, l, 6, 6)
    wide = W > H * 1.25
    gap = np.full((8, W, 3) if wide else (H, 8, 3), 0.1, dtype=np.float32)
    _write_png(path, np.concatenate([photo, gap, model, gap, over], axis=0 if wide else 1).astype(np.float32))
    return res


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


def _use_ref(src, need=True, **kw):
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
        if need and not _S["ref"]:
            raise ValueError("common.py does not call reference(...)" + (". It has angle() photos: use photo=1, or x=, y= or z= for a flat plane" if _S.get("angles") else ""))
    else:
        reference(os.path.abspath(src), **kw)
    return _S["ref"]


def grid(src, crop=None, step=None, out=None, pixels=False, photo=None, x=None, y=None, z=None, **kw):
    """Draw a metric grid over a reference photo so you can read model coordinates off it.
    src = project folder (uses reference() from its common.py) or an image path plus reference() arguments (view, size, ...).
    crop = (left, bottom, right, top) in model metres to zoom into one part. Returns the image and a measured outline.
    pixels=True: rulers in photo pixels, to read the points for angle(); box=(x0, y0, x1, y1) zooms in.
    With angle() photos in common.py: photo=1 shows the check picture of the first one; y=-0.10 (or x=, z=) straightens that flat plane of the object and lays the metric grid on it."""
    base = out or os.path.join(src if os.path.isdir(src) else os.path.dirname(os.path.abspath(src)), "grids")
    os.makedirs(base, exist_ok=True)
    k = 1
    while os.path.exists(os.path.join(base, f"grid_{k:02d}.png")):
        k += 1
    p = os.path.join(base, f"grid_{k:02d}.png")
    if pixels:
        if os.path.isdir(src):
            raise ValueError("grid(pixels=True) wants the path of a photo, not a project folder")
        st = _pixel_sheet(os.path.abspath(src), kw.get("box"), p)
        return dict(image=p.replace("\\", "/"), lines_every_px=st, next="Read the pixels of 8-10 spots whose place on the real thing you know. Zoom in with box=(x0, y0, x1, y1) for each corner of the object: 5 px matter.")
    flat = [(i_, float(v_)) for i_, v_ in enumerate((x, y, z)) if v_ is not None]
    if photo is not None or flat:
        _use_ref(src, need=False)
        A_ = _S.get("angles") or []
        n_ = int(photo or 1)
        if not 1 <= n_ <= len(A_):
            raise ValueError(f"grid: there is no angle() photo number {n_} in common.py ({len(A_)} there)")
        s_ = A_[n_ - 1]
        if s_.get("auto") and "R" not in s_ and not _known_camera(s_):
            z_ = (_S["spec"] or {}).get("size") or (None,) * 3
            if not all(z_):
                raise ValueError("grid: the camera of this photo is not known yet. Give spec(size=(width, depth, height)) before angle(), then a box of that size is used to find it. Or build main.py once with all parts in rough shape")
            _find_camera(s_, None, None, crate=[float(v_) for v_ in z_])
            s_["rough"] = f"The camera (az {s_['az']:.0f}, el {s_['el']:.0f}) was found with a plain box of the size from spec(). Good for heights and rough places (about 5 %). After the first build of main.py it is found from your model: run this again then."
        if not flat:
            _angle_sheet(s_, p)
            return dict(**({"problem": s_.get("bad") or s_.get("unsure") or s_["flat"]} if s_.get("bad") or s_.get("unsure") or s_.get("flat") else {}), **({"wrong_points": s_["bad_points"]} if s_.get("bad_points") else {}), image=p.replace("\\", "/"), camera=f"az {s_['az']}, el {s_['el']}, lens {s_['lens']}",
                        **({"note": s_["rough"]} if s_.get("rough") else {}), points_off_px=[round(float(e_)) for e_ in s_["err"]], **({"measured": s_["measured"]} if s_.get("measured") else {}),
                        next="Open the image. The orange box has the size from spec() and must stand around the object like a crate, its bottom on the ground. Red ring beside its green cross = that point is wrong: pixels or real position.")
        r = _straight(s_, *flat[0], crop)
        crop = crop or None
    else:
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
    _write_png(p, img)
    if "true" in r:
        nm_ = "xyz"[flat[0][0]]
        return dict(image=p.replace("\\", "/"), across=names[r["ax"]], up=names[r["up"]], lines_every_m=step, region=[round(q, 4) for q in reg], one_photo_pixel=f"{1000 / r['true']:.2g} mm",
                    next=f"Only what lies in the plane {nm_} = {flat[0][1]:g} is to scale here. Things in front of it or behind it are shifted: read those with their own {nm_}=.")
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


def _colour_advice(dg, cam, w, h, model, photo, ok, ray=None):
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
            if ray:
                o, fwd = ray(px, py)
            else:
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
            nm = re.sub(r"_(Y|Z|D\d{4})$", "", mt.name)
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
        if not a or a.get("eye") or a.get("clear", 0) > 0.3 or a.get("glow") or a.get("metal", 0) > 0.5 and a.get("rough", 0.5) < 0.15 or a.get("fade") or a.get("photo") or re.search("nose", part_, re.I):
            continue
        p, q = np.median(P, 0), np.median(M, 0)
        if float(np.abs(p - q).max()) < 0.09:
            continue
        lum_ = float(((_to_lin(p) + 0.004) @ (0.3, 0.6, 0.1)) / ((_to_lin(q) + 0.004) @ (0.3, 0.6, 0.1)))
        if not 0.2 < lum_ < 5:  # so far off that it is another part, or the background
            continue
        if a.get("color") and np.mean(_rgb(a["color"])) < 0.025 and lum_ > 1.6 and (a.get("rough", 0.5) < 0.5 or a.get("lacquer", 0) > 0.2):  # a black glossy surface mirrors the room
            continue
        if a.get("color") and np.mean(_rgb(a["color"])) < 0.025 and p.mean() < q.mean() and p.mean() < 0.3:  # nearly black already: what is lighter is a reflection
            continue
        if a.get("metal", 0) > 0.5:
            # bright metal shows the room, not its colour; dark metal may be made darker, never lighter
            far_ = float((_to_lin(p).mean() + 0.004) / (_to_lin(q).mean() + 0.004))
            hue_ = lambda c_: (np.asarray(c_, float) + 0.002) / float(np.sum(np.asarray(c_, float) + 0.002))
            if far_ > 1.8 and a.get("color") and float(np.abs(hue_(_to_lin(p)) - hue_(_rgb(a["color"]))).max()) > 0.12:
                continue
            if not a.get("color") or not (far_ < 1 and np.mean(_rgb(a["color"])) <= 0.16 or far_ > 1.8 and np.mean(_rgb(a["color"])) < 0.25):
                continue
        t = f"{part_} ({nm}): photo {_hexof(p)}, render {_hexof(q)}"
        if a.get("color"):
            base = np.array([int(a["color"].lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])
            ratio = np.clip((_to_lin(p) + 0.004) / (_to_lin(q) + 0.004), 0.2, 6.0) ** 0.9
            new = np.clip(_to_lin(base) * ratio, 0.002, 0.8)
            t += f". Change its colour from {a['color']} to {_hexof(_to_srgb(new))}"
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
    keep_studio, _S["studio"] = _S["studio"], dict(contrast=0.0)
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
    who_ = {}
    for o in _model_objects():
        if not o.get("mk_ctx"):
            q = _world_pts(o, dg)
            if len(q):
                q = q @ r["M"][:3, :3].T + r["M"][:3, 3]
                who_[o.name] = np.stack([(q[:, ax] - reg[0]) / (reg[2] - reg[0]) * (W - 1), (reg[3] - q[:, up]) / h * (H - 1)], 1)

    def blame(c0, side, y=None):
        """The part whose edge that is."""
        best = (1e9, "")
        for n_, q in who_.items():
            k_ = np.abs(q[:, 0] - c0) < 0.012 * W
            if k_.any():
                v_ = q[k_, 1]
                d_ = abs(float(v_.min() if side == "top" else v_.max()) - y)
                best = min(best, (d_, n_))
        return f" ({best[1]})" if best[1] and best[0] < 0.03 * H else ""
    if r["mask"] is not None:
        rm = _sample(r["mask"].astype(np.float32), xs, ys, 0.0) > 0.5
        bpy.context.view_layer.update()
        W_ = cam.matrix_world.copy()
        mm = _through_glass(mm, rm, lambda x, y: (W_ @ Vector((((x + 0.5) / W - 0.5) * w, (0.5 - (y + 0.5) / H) * h, 0.0)), (W_.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()))
        if solo:
            res["outside_photo_percent"] = round(100 * float((mm & ~rm).sum()) / max(1, int(mm.sum())), 1)
        else:
            res["outline_match_percent"] = round(100 * float((mm & rm).sum()) / max(1, int((mm | rm).sum())), 1)
            errs = []
            nm = "xyz"[ax]
            cols = np.linspace(4, W - 5, 90).astype(int)
            for n0, c0 in enumerate(cols):
                a1, b1 = np.where(mm[:, c0])[0], np.where(rm[:, c0])[0]
                u = reg[0] + c0 / (W - 1) * (reg[2] - reg[0])
                if len(a1) > 1 and len(b1) > 1:
                    for i_ in (0, -1):  # beside a steep edge any height between the neighbours is right
                        q = [np.where(rm[:, c_])[0] for c_ in range(max(0, c0 - 4), min(W, c0 + 5))]
                        q = [x_[i_] for x_ in q if len(x_)]
                        b1[i_] = min(max(int(a1[i_]), min(q)), max(q)) if max(q) - min(q) > 0.02 * H else b1[i_]
                    for side, da, y_ in (("top", (b1[0] - a1[0]) / (H - 1) * h, a1[0]), ("bottom", (a1[-1] - b1[-1]) / (H - 1) * h, a1[-1])):
                        errs.append((abs(da), n0, u, side, ("high" if side == "top" else "low") if da > 0 else ("low" if side == "top" else "high"), blame(c0, side, y_) if abs(da) > 0.004 * max(w, h) else ""))
                elif len(b1) > 1:
                    errs.append(((b1[-1] - b1[0]) / (H - 1) * h, n0, u, "none", "", ""))
                elif len(a1) > 1:
                    errs.append(((a1[-1] - a1[0]) / (H - 1) * h, n0, u, "extra", "", blame(c0, "top", a1[0])))
            errs = [e_ for e_ in errs if e_[0] > 0.004 * max(w, h)]
            runs = []
            for e_ in sorted(errs, key=lambda t: (t[3], t[4], t[5], t[1])):  # neighbouring places with the same fault are one line
                if runs and runs[-1][-1][3:] == e_[3:] and e_[1] - runs[-1][-1][1] <= 2:
                    runs[-1].append(e_)
                else:
                    runs.append([e_])
            runs.sort(key=lambda q: -sum(e_[0] for e_ in q))
            res["outline_errors"] = []
            for q in runs[:9]:
                lo_, hi_ = 1000 * min(e_[0] for e_ in q), 1000 * max(e_[0] for e_ in q)
                at_ = f"at {nm}={q[0][2]:.3f}" if len(q) == 1 else f"from {nm}={q[0][2]:.3f} to {q[-1][2]:.3f}"
                mm_ = f"{hi_:.0f} mm" if hi_ - lo_ < 1.5 else f"{lo_:.0f}-{hi_:.0f} mm"
                res["outline_errors"].append({"none": f"{at_} the photo has material but the model has none", "extra": f"{at_} the model{q[0][5]} has material but the photo has none"}.get(q[0][3], f"{at_} the {q[0][3]} edge{q[0][5]} is {mm_} too {q[0][4]}"))
    if r["mask"] is not None:
        # nothing real lies outside the outline of the photo, so this can be said of a single part too
        k_ = max(1, W // 500)
        m_ = _shrink(rm.astype(np.float32), k_) > 0.5
        far_, g_ = np.zeros(m_.shape, np.float32), m_.copy()
        for n_ in range(1, 70):
            g2 = _shift_sum(g_) > 0
            far_[g2 & ~g_] = n_
            g_ = g2
        far_[~g_] = 70
        mmpx = 1000 * w / W * k_
        out_ = []
        for n_, q in who_.items():
            o_ = bpy.data.objects[n_]
            if o_.get("mk_rigid") or o_.get("mk_scatter") or o_ not in _core(_model_objects()):
                continue
            x_, y_ = np.clip(q[:, 0] / k_, 0, m_.shape[1] - 1).astype(int), np.clip(q[:, 1] / k_, 0, m_.shape[0] - 1).astype(int)
            d_ = far_[y_, x_] * mmpx
            t_ = max(0.009 * 1000 * max(w, h), 2.5 * mmpx)
            if (d_ > t_).mean() > 0.004:
                j_ = int(d_.argmax())
                out_.append((float(np.percentile(d_, 99.5)) * (0.2 + float((d_ > t_).mean())), f"{n_}: up to {d_[j_]:.0f} mm past the outline of the photo, most at {'xyz'[ax]}={reg[0] + q[j_, 0] / (W - 1) * (reg[2] - reg[0]):.3f}, {'xyz'[up]}={reg[3] - q[j_, 1] / (H - 1) * h:.3f}"))
        if out_:
            res["sticks_out"] = [t for _, t in sorted(out_, reverse=True)[:6]]
        if out_ or res.get("outline_match_percent", 100) < 95:
            res["outline_cure"] = "Do not correct single numbers by eye, they stay wrong. Hard parts: trace(name, follow(START, END), follow(START, END), ...) or plate with cutout(), which take the edge from the photo. Soft ones (leather, cloth, food, plants, animals): build them roughly, then fit([names]) pulls them onto the outline."
            if res.get("outline_match_percent", 100) < 82 and not _S.get("angles"):
                res["outline_cure"] += " All parts right, but near things too small and far things too large? Then the photo was taken from close by: give the SAME photo to angle() too and go by angle_image."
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
    allp = np.concatenate([cloud(mine), _coat_pts([x for x in bpy.context.scene.objects if not x.get("mk_ctx")])])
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
            nm, *fixed = nm.split("@")
            if nm in ("WHOLE", "FAR SIDE"):
                shots.append((nm, allp, v["az"] + (180 if nm == "FAR SIDE" else 0), v["el"] + 6, False, False, tile, tile))
                continue
            objs = _objs(nm) if nm in bpy.data.objects else _objs(nm.rstrip("*") + "*")
            pts, el = cloud(objs), float(fixed[1]) if len(fixed) > 1 else max(v["el"], 25)
            az = float(fixed[0]) if fixed else _best_az(objs, pts, el, v["az"])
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
    pts = np.concatenate([pts, _coat_pts()])
    _aim(cam, pts, v["az"], v["el"], v["lens"], False, aspect, 1.18)
    _turn(rig, cyc, v["az"], v["el"])


def hero(path, samples=160):
    """Final-quality Cycles render from the hero camera."""
    a = _S["view"]["aspect"]
    w, h = (int(1760 * a ** 0.5), int(1760 / a ** 0.5))
    sz = bounds()["size"]
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    hang = bool(_S["spec"]) and not _S["spec"]["ground"]
    if not hang and sz[0] > 2.2 * sz[2] and sz[1] < 0.2 * sz[0]:  # a long flat thing: touches the floor only in a few spots
        q = np.concatenate([p for p in (_world_pts(o, dg) for o in _model_objects()) if len(p)])
        q = q[q[:, 2] < q[:, 2].min() + 0.03 * sz[2], 0]
        hang = len(np.unique((q / (0.02 * sz[0])).astype(int))) < 14
    if hang and not _S["studio"].get("lying") and not _S["studio"].get("sun") and sz[1] < 0.35 * max(sz) and abs(_S["view"]["az"]) <= 40:
        _S["studio"] = dict(_S["studio"], lying=True)
        _S["notes"].append('final picture: the object would hang in the air, so it was laid on a table: studio(lying=True). That is right for it: do not build a stand and do not turn it. Choose the table with floor=.')
    cyc, rig, cam, R = _setup_studio()
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    pts = np.concatenate([p for p in (_world_pts(o, dg) for o in _core(_model_objects())) if len(p)])
    _hero_cam(cam, rig, cyc, pts, w / h)
    _final_render(path, w, h, samples)
    try:
        _S["burnt"] = _burnt(path, cam)
    except Exception as e:
        _S["notes"].append(f"brightness was not checked: {type(e).__name__}: {e}")
    return path


def _burnt(path, cam):
    """Parts that are pure white in a finished picture although no lamp is there."""
    a = _read_png(path)[..., :3]
    H, W = a.shape[:2]
    sc, dg = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    dg.update()
    F, m = cam.data.view_frame(scene=sc), cam.matrix_world
    x0, x1, y0, y1, z = min(v.x for v in F), max(v.x for v in F), min(v.y for v in F), max(v.y for v in F), F[0].z
    got = {}
    for py in np.linspace(1, H - 2, max(20, int(150 * (H / W) ** 0.5))).astype(int):
        for px in np.linspace(1, W - 2, max(20, int(150 * (W / H) ** 0.5))).astype(int):
            d = m.to_3x3() @ Vector((x0 + (x1 - x0) * (px + 0.5) / W, y1 - (y1 - y0) * (py + 0.5) / H, z))
            hit, _l, _n, i, o, _m = sc.ray_cast(dg, m.translation, d.normalized())
            if hit and not o.get("mk_studio") and o.type == "MESH" and len(o.material_slots):
                mt = o.material_slots[min(o.data.polygons[i].material_index, len(o.material_slots) - 1) if i < len(o.data.polygons) else 0].material
                if mt and _look(mt) and not (_look(mt).get("glow") or _look(mt).get("eye") or _look(mt).get("clear", 0) > 0.3):
                    q = got.setdefault(o.name, [0, 0, mt.name])
                    q[0] += 1
                    q[1] += float(a[py, px].min()) > 0.975
    bad = sorted(((w_ / n, k, mt) for k, (n, w_, mt) in got.items() if n >= 8 and w_ / n > 0.30), reverse=True)
    return [f"{k} ({mt}): {100 * s_:.0f} % of it is pure white, no shape or material is left to see. Give it a darker colour or more rough=, or lower studio(strength=)." for s_, k, mt in bad[:4]]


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
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces, sc.cycles.time_limit = max(samples, 256), True, 12, 90
    sc.cycles.filter_width = 1.1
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
    try:  # every camera sharpens its pictures a little
        a = _read_png(path)[..., :3].astype(np.float32)
        d = a - np.stack([_blur(a[..., i_], 0.9) for i_ in range(3)], 2)
        _write_png(path, np.clip(a + 0.55 * np.clip(d, -0.12, 0.12), 0, 1).astype(np.float32))
    except Exception as e:
        _S["notes"].append(f"final picture was not sharpened: {type(e).__name__}: {e}")


# --------------------------------------------------------------------------
# QA
# --------------------------------------------------------------------------

_DEFAULT_NAME = re.compile(r"^(Cube|Sphere|Cylinder|Cone|Torus|Plane|Circle|Icosphere|Object|Mesh|Part|BezierCurve|Text)(\.\d+|_?\d+)?$")


def _surface_points(me_, w, n=5000, seed=0):
    """Points spread evenly over a mesh surface and the area each of them stands for. w = its corners in world space."""
    me_.calc_loop_triangles()
    t = np.empty(len(me_.loop_triangles) * 3, np.int32)
    me_.loop_triangles.foreach_get("vertices", t)
    q = w[t.reshape(-1, 3)].astype(float)
    ar = 0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
    if not len(ar) or ar.sum() <= 0:
        return np.zeros((0, 3)), 0.0
    r = np.random.default_rng(seed)
    i = np.searchsorted(np.cumsum(ar) / ar.sum(), r.random(n) * 0.999999)
    u, v = r.random((2, n))
    k = u + v > 1
    u[k], v[k] = 1 - u[k], 1 - v[k]
    return q[i, 0] + u[:, None] * (q[i, 1] - q[i, 0]) + v[:, None] * (q[i, 2] - q[i, 0]), float(ar.sum()) / n


def _holds(names, P, surf, tree, joined, lo, hi, diag, inside):
    """How parts are held. Returns gaps {(a, b): (metres, vector)} of neighbours that only nearly touch,
    and the narrow places: [(contact area / cross-section, contact width / part width, [parts on the small side], part, neighbour, contact area)]."""
    eps = 0.0005 * diag
    r = np.random.default_rng(1)
    links, gaps = {}, {}
    for a, b in sorted({tuple(sorted(q)) for q in joined}):
        l_, h_ = np.maximum(lo[a], lo[b]) - 3 * eps, np.minimum(hi[a], hi[b]) + 3 * eps
        got, pts, near = 0.0, [], (1e9, None)
        for x, y, sg in ((a, b, 1), (b, a, -1)):
            S, one = surf[x]
            S = S[np.all((S >= l_) & (S <= h_), 1)]
            V = P[x][np.all((P[x] >= l_ - 0.004 * diag) & (P[x] <= h_ + 0.004 * diag), 1)]
            k, hit = min(len(S), 260), 0
            for c in (S[r.permutation(len(S))[:k]] if k else S).tolist():
                p = Vector(c)
                q, nr, _, d = tree[y].find_nearest(p)
                if q is None:
                    continue
                if d < near[0]:
                    near = (d, (q - p) * sg)
                if d < eps or ((p - q).dot(nr) < 0 and inside(p, tree[y])):
                    hit += 1
                    pts.append(c)
            if k:
                got = max(got, hit / k * len(S) * one)
            if not hit and len(V):
                for c in V[r.permutation(len(V))[:400]].tolist():
                    q, nr, _, d = tree[y].find_nearest(Vector(c), near[0])
                    if q is not None and d < near[0]:
                        near = (d, (q - Vector(c)) * sg)
        if got <= 0 and near[0] > eps and not tree[a].overlap(tree[b]):
            gaps[(a, b)] = near
        else:
            links[(a, b)] = (max(got, eps * eps), np.array(pts) if pts else np.zeros((0, 3)))
    par = {k: k for k in names}

    def find(q):
        while par[q] != q:
            q = par[q]
        return q
    tree_ = []
    for (a, b), (v, _) in sorted(links.items(), key=lambda q: -q[1][0]):
        if find(a) != find(b):
            par[find(a)] = find(b)
            tree_.append((a, b))
    narrow = []
    few = {k: P[k][r.permutation(len(P[k]))[:max(60, 6000 // max(1, len(names)))]] for k in names}
    nb, group = {k: set() for k in names}, {}
    for a, b in tree_:
        nb[a].add(b)
        nb[b].add(a)
    for k in names:
        group.setdefault(find(k), set()).add(k)
    for a, b in tree_:  # cut the model at its weakest joints: how wide is what holds the smaller side?
        side, todo = {a}, [a]
        while todo:
            q = todo.pop()
            for o in nb[q]:
                if o not in side and not (q == a and o == b):
                    side.add(o)
                    todo.append(o)
        whole = group[find(a)]
        box_ = lambda S_: float(np.prod(np.max([hi[k] for k in S_], 0) - np.min([lo[k] for k in S_], 0) + eps))
        if box_(side) > box_(whole - side):
            side = whole - side
        cut_ = [(v, q, pt) for q, (v, pt) in links.items() if (q[0] in side) != (q[1] in side)]
        S_ = np.concatenate([few[k] for k in side])
        c = S_ - S_.mean(0)
        e = np.sort(np.ptp(c @ np.linalg.eigh(np.cov(c.T))[1], 0)) if len(c) > 3 else np.ones(3)
        J = np.concatenate([q[2] for q in cut_])
        w = float(np.linalg.norm(np.percentile(J, 95, 0) - np.percentile(J, 5, 0))) if len(J) > 3 else 0.0
        v, q, _ = max(cut_, key=lambda q: q[0])
        inn = q if q[0] in side else q[::-1]
        narrow.append((sum(q[0] for q in cut_) / max(1e-12, float(e[0] * e[1])), w / max(1e-9, float(e[1])), sorted(side), inn[0], inn[1], sum(q[0] for q in cut_)))
    return gaps, sorted(narrow, key=lambda q: q[0])

def _hold_notes(names, P, surf, tree, joined, lo, hi, diag, inside, solo):
    keep = set(names)
    gaps, narrow = _holds(names, P, surf, tree, {q for q in joined if q[0] in keep and q[1] in keep}, lo, hi, diag, inside)
    f3 = lambda a: "(" + ", ".join(f"{float(x):.3g}" for x in a) + ")"
    loose = [k for k in names if (_S["spec"] or {}).get("loose") and any(fnmatch.fnmatchcase(k, q_) or k.startswith(q_.rstrip("*")) for q_ in _S["spec"]["loose"])]
    out, par = [], {k: k for k in names}

    def find(q):
        while par[q] != q:
            q = par[q]
        return q
    for a, b in {tuple(sorted(q)) for q in joined if q[0] in keep and q[1] in keep}:
        if (a, b) not in gaps:
            par[find(a)] = find(b)
    said = set()
    for (a, b), (d, v) in sorted(gaps.items(), key=lambda q: q[1][0]):
        if find(a) == find(b) or v is None or d < 0.0008 * diag:
            continue
        par[find(a)] = find(b)
        if float(np.prod(hi[a] - lo[a] + 1e-6)) > float(np.prod(hi[b] - lo[b] + 1e-6)):
            a, b, v = b, a, -v
        said.add(a)
        v = np.array(v) * (1 + 0.0015 * diag / max(d, 1e-9))
        out.append(f"GAP: {a} stands {1000 * d:.1f} mm off {b} and touches nothing else, close up you see through between them. Move it by {f3(v)} so that it sits in {b}.")
    n = 0
    for k, w, side, a, b, area in narrow:
        if k > 0.10 or w > 0.75 or n >= 4 or a in said or set(side) & set(loose) or max(float(np.ptp(P[q], 0).max()) for q in side) < 0.02 * diag:
            continue
        n += 1
        more = f" (+{len(side) - 1} parts on it)" if len(side) > 1 else ""
        out.append(f"BARELY HELD: {a}{more} touches {b} on a spot of only {1e6 * area:.0f} mm2, {100 * k:.0f} % of its own thickness. In the picture it looks balanced there or come off. Look at the joint in the photo: let {a} run into {b} at full thickness, or build the piece that joins them (neck, socket, collar, bracket). See it with mk.shot(project, close=[{a!r}, {b!r}])." + (" Fine if a neighbouring part joins them." if solo else ""))
    return out[:8]


def _near_box(P_, T_, l_, h_, n, seed=0):
    """Points spread evenly over the piece of a surface that lies in a box."""
    q = P_[T_].astype(float)
    q = q[np.all(q.max(1) >= l_, 1) & np.all(q.min(1) <= h_, 1)]
    if not len(q):
        return np.zeros((0, 3))
    r = np.random.default_rng(seed)
    q0 = np.clip(q, l_, h_)  # a long triangle counts only with about the part inside the box
    ar = np.linalg.norm(np.cross(q0[:, 1] - q0[:, 0], q0[:, 2] - q0[:, 0]), axis=1) + 0.02 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) + 1e-18
    i = np.searchsorted(np.cumsum(ar) / ar.sum(), r.random(12 * n) * 0.999999)
    u, v = r.random((2, 12 * n))
    k = u + v > 1
    u[k], v[k] = 1 - u[k], 1 - v[k]
    s = q[i, 0] + u[:, None] * (q[i, 1] - q[i, 0]) + v[:, None] * (q[i, 2] - q[i, 0])
    return s[np.all((s >= l_) & (s <= h_), 1)][:n]


def _crossings(names, P, T, tree, joined, lo, hi, diag, inside, n=220):
    """Places where part a runs through solid b and comes out on the other side.
    [(a, b, where, direction, a's thickness, length inside b, how far a goes on (shorter side), covered on one / other flank, a's width there, width inside b, share)]"""
    e, out = 1e-5 * diag, []
    L_, H_, K_ = np.array([lo[k] for k in tree]), np.array([hi[k] for k in tree]), list(tree)
    fan = [Vector(q).normalized() for q in ((x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)) if any(q)]

    def open_(p, nr):
        """Share of the directions in front of a surface point from which it can be seen."""
        o, ok, al = np.array(p), 0, 0
        for d in fan:
            if d.dot(nr) < 0.2:
                continue
            al += 1
            v = np.where(np.abs(np.array(d)) < 1e-9, 1e-9, np.array(d))
            t1, t2 = (L_ - o) / v, (H_ - o) / v
            near, away = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
            ok += not any(tree[K_[i]].ray_cast(p, d)[0] is not None for i in np.flatnonzero((away >= np.maximum(near, 0))))
        return ok / max(1, al)

    def seen(a, m, d, t):
        """Is part a in plain view at m + d, on one of its faces?"""
        p = m + d
        q, nr, _, _ = tree[a].find_nearest(p)
        if q is None:
            return 0.0
        back = tree[a].ray_cast(q - nr * e, -nr)
        r = open_(q + nr * (20 * e), nr)
        if back[0] is not None:
            r = max(r, open_(back[0] - nr * (20 * e), -nr))
        return r

    def reach(t, p, d):
        h = t.ray_cast(p, d)
        return h[3] if h[0] is not None else 0.0
    for a, b in sorted(joined):
        if a not in T or b not in T:
            continue
        l_, h_ = np.maximum(lo[a], lo[b]) - e, np.minimum(hi[a], hi[b]) + e
        if np.any(h_ <= l_):
            continue
        S, got = _near_box(P[a], T[a], l_, h_, n), []
        if len(S) < 8:
            continue
        for c in S.tolist():
            c = Vector(c)
            _, nr, _, _ = tree[a].find_nearest(c)
            if nr is None or not inside(c, tree[b]):
                continue
            h = tree[a].ray_cast(c - nr * e, -nr)
            if h[0] is None or not inside(h[0], tree[b]):
                continue
            t, m = h[3], (c + h[0]) / 2
            if t < 4 * e or not inside(m, tree[b]):
                continue
            u = nr.orthogonal().normalized()
            v, best = nr.cross(u), None
            for k in range(12):
                w = k * math.pi / 12
                d = u * math.cos(w) + v * math.sin(w)
                a1, a2, b1, b2 = reach(tree[a], m, d), reach(tree[a], m, -d), reach(tree[b], m, d), reach(tree[b], m, -d)
                go = min(a1 - b1, a2 - b2)
                if min(b1, b2) > 0 and go > 0.3 * t and (best is None or go > best[0]):
                    best = (go, d, b1 + b2)
            if best is None:
                got.append(None)
                continue
            go, d, ln = best
            w = nr.cross(d)
            a1, a2, b1, b2 = reach(tree[a], m, w), reach(tree[a], m, -w), reach(tree[b], m, w), reach(tree[b], m, -w)
            got.append((go, d, ln, t, m, b1 >= a1 - 0.02 * t, b2 >= a2 - 0.02 * t, a1 + a2, min(a1, b1) + min(a2, b2), nr))
        yes = [g for g in got if g]
        if len(yes) >= max(4, 0.15 * len(got)):
            r_ = np.random.default_rng(2)
            vis, even, visb, big, mid, w0 = [], [], [], [], [], P[b][:: max(1, len(P[b]) // 3000)]
            for i in r_.permutation(len(yes))[:5]:
                go, d, ln, t, m, _, _, _, _, nr = yes[i]
                b1, b2 = reach(tree[b], m, d), reach(tree[b], m, -d)
                k = min(0.5 * t, 0.6 * go)
                vis.append(min(seen(a, m, d * (b1 + k), t), seen(a, m, -d * (b2 + k), t)))
                w, size = nr.cross(d), []
                two = []
                for sg in (-1, 1):  # does b show on both faces of a?
                    p = m + nr * (sg * (0.5 * t + 20 * e))
                    far = max((reach(tree[b], p, nr * sg), 0.0))
                    if not inside(p, tree[b]):
                        two.append(0.0)
                        continue
                    q, nb, _, _ = tree[b].find_nearest(p + nr * (sg * far))
                    best = open_(q + nb * (20 * e), nb) if q is not None else 0.0
                    for u in (d, -d, w, -w):
                        f_ = reach(tree[b], p, u)
                        q, nb, _, _ = tree[b].find_nearest(p + u * f_)
                        if q is not None and nb is not None:
                            best = max(best, open_(q + nb * (20 * e), nb))
                    two.append(best)
                visb.append(min(two))
                for sg in (-0.45, 0.45):  # how big is b where it goes in and where it comes out of a?
                    p = m + nr * (sg * t)
                    size.append((reach(tree[b], p, d) + reach(tree[b], p, -d)) * (reach(tree[b], p, w) + reach(tree[b], p, -w)) if inside(p, tree[b]) else 0.0)
                u_ = tree[b].find_nearest(m + d * b1)[1]  # measured along the face that a comes out of, also when a runs through at an angle
                u_ = nr - u_ * nr.dot(u_) if u_ is not None else nr
                u_ = u_.normalized() if u_.length > 0.2 else nr
                q_ = sorted((reach(tree[b], m, u_), reach(tree[b], m, -u_)))
                mid.append(q_[0] / max(q_[1], 1e-9))
                big.append(max(float(np.ptp(w0 @ np.array(q_))) / max(f_, 1e-9) for q_, f_ in ((w, reach(tree[b], m, w) + reach(tree[b], m, -w)), (d, ln))))
                even.append(min(size) / max(max(size), 1e-18))
            med = lambda f: float(np.median([f(g) for g in yes]))
            one = float(np.mean([g[5] != g[6] for g in yes]))
            both = float(np.mean([g[5] and g[6] for g in yes]))
            out_ = None  # the shortest way out of b for the stretch that is inside it
            g0 = yes[len(yes) // 2]
            w = g0[9].cross(g0[1])
            for u in (g0[9], -g0[9], w, -w):
                q_ = max(reach(tree[b], g[4], u) + reach(tree[a], g[4], -u) for g in yes)
                if out_ is None or q_ < out_[0]:
                    out_ = (q_, np.array(u) * q_ * 1.05)
            out.append(dict(a=a, b=b, at=np.median([list(g[4]) for g in yes], 0), t=med(lambda g: g[3]), ln=med(lambda g: g[2]), go=med(lambda g: g[0]), one=one, both=both, wide=med(lambda g: g[7]), cut=med(lambda g: g[8]), n=len(yes), of=len(got), pts=len(S), vis=float(np.median(vis)), even=float(np.median(even)), visb=float(np.sort(visb)[-2:][0]), big=float(np.median(big)), mid=float(np.median(mid)), out=out_))
    return out


def _clip_notes(names, P, T, tree, joined, lo, hi, diag, inside, own):
    """Warnings for parts that run through a neighbour and come out again in plain view."""
    skip = lambda k: re.search("whisker|hair|lash|bristle|thread|stitch|claw|soot|glow|flame|grime|dirt|weld|solder|glue|seam|groove|line$", k, re.I)
    ok = {k for k in names if k in T and not skip(k)}
    near = {(a, b) for a, b in joined if a in ok and b in ok and (a in own or b in own)}
    found = []
    for r in _crossings(names, P, T, tree, near, lo, hi, diag, inside):
        size = (r["ln"] * r["cut"]) ** 0.5
        same = r["a"].split("_")[0] == r["b"].split("_")[0]
        pin = r["one"] < 0.5 and r["even"] > 0.75 and r["big"] < 3
        if r["both"] >= 0.5 and not same and r["wide"] > 3 * r["t"] and r["mid"] < 0.2:  # a flat strap through the rim of something: no axle, no bolt, no rail in a post
            r["visb"] = 1.0
        elif r["both"] >= 0.5:
            continue
        if pin or r["vis"] < 0.12 or r["visb"] < 0.1 or size < 0.015 * diag or (same and r["go"] < 1.2 * r["t"]):
            continue
        found.append((size, r))
    out, said = [], set()
    kin = lambda k: re.sub(r"(_(L|R|FL|FR|BL|BR|F|B|\d+))+$", "", k)
    f3 = lambda a: "(" + ", ".join(f"{float(x):.3g}" for x in a) + ")"
    for size, r in sorted(found, key=lambda q: -q[0]):
        a, b = r["a"], r["b"]
        if frozenset((kin(a), kin(b))) in said:
            continue
        said.add(frozenset((kin(a), kin(b))))
        v = r["out"][1]
        out.append(f"CLIPPING: {a} and {b} cut through each other at {f3(r['at'])}: {1000 * r['ln']:.0f} mm of {a} vanish inside {b} and come out again. Two solid things cannot be in the same place. Look at that spot in the photo, then lead the thinner or looser one (strap, wire, handle, lever, rim) past the other, "
                   f"lying on its surface. Moving only that stretch by about {f3(v)} for {a}, or {f3(-v)} for {b}, gets it clear. Leave it only if the photo shows a real slot, notch or lap joint there. See it with mk.shot(project, close=[{a!r}, {b!r}]).")
    return out[:4]


def check():
    """Measure the model and list problems with the fix for each one."""
    objs = _model_objects()
    if not objs:
        return dict(verdict="FAIL", problems=["the scene has no visible objects"])
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    P, tree, tris, surf, T3 = {}, {}, 0, {}, {}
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
                me.calc_loop_triangles()
                t_ = np.empty(len(me.loop_triangles) * 3, np.int32)
                me.loop_triangles.foreach_get("vertices", t_)
                T3[o.name] = t_.reshape(-1, 3)
                if not o.get("mk_ctx"):
                    surf[o.name] = _surface_points(me, w)
        ev.to_mesh_clear()
    problems, warnings = [], []
    empty = [o.name for o in objs if o.name not in P]
    if empty:
        problems.append(f"objects with no faces: {empty[:6]}. Delete or rebuild them.")
    lo = {k: p.min(0) for k, p in P.items()}
    hi = {k: p.max(0) for k, p in P.items()}
    LO, HI = np.min(list(lo.values()), 0), np.max(list(hi.values()), 0)
    core_ = [o.name for o in _core(objs) if o.name in lo]
    size = HI - LO if not core_ else np.max([hi[k] for k in core_], 0) - np.min([lo[k] for k in core_], 0)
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
                    q_.append(a_.reshape(-1, 3)[np.random.default_rng(0).integers(0, len(a_) // 3, min(len(a_) // 3, 60000))])
            q_ = np.concatenate(q_) if q_ else None
            coat = np.maximum(np.percentile(q_, 99.7, 0), HI) - np.minimum(np.percentile(q_, 0.3, 0), LO) if q_ is not None and len(q_) else size
            for i, ax in enumerate("xyz"):
                want = sp["size"][i]
                if want and abs(size[i] - want) > 0.08 * want and abs(coat[i] - want) > 0.08 * want and not size[i] < want < coat[i]:
                    problems.append(f"overall {ax} size is {size[i]:.3g} m" + (f" ({coat[i]:.3g} m with fur)" if q_ is not None else "") + f" but the spec says {want:.3g} m.")
        for key, want in sp["parts"].items():
            ks = [key] if key in P else [k for k in P if k.startswith(key)]
            if not ks:
                problems.append(f"spec part {key!r} does not exist. Build it (object names must start with {key!r}).")
                continue
            if want is None or not hasattr(want, "__len__"):
                continue
            off = lambda g_: any(w and abs(g - w) > max(0.12 * w, tol) for g, w in zip(g_, want))
            got = np.max([hi[k] for k in ks], 0) - np.min([lo[k] for k in ks], 0)
            hairs_ = [x for x in bpy.context.scene.objects if x.get("mk_fur") and str(x.get("mk_furof", "")).startswith(key)]
            if hairs_ and all(not w or 0.88 * w <= g + 2 * tol + 0.25 * max(got) and g <= 1.12 * w for g, w in zip(got, want)):
                continue
            if off(got) and all(off(hi[k] - lo[k]) for k in ks):
                problems.append(f"{key} ({len(ks)} objects together) measures {f3(got)} but the spec says {f3(want)}.")

    if ground:
        if LO[2] < -tol:
            k = min(lo, key=lambda k: lo[k][2])
            problems.append(f"{k} goes {-LO[2]:.3g} m below the ground. Raise it.")
        if LO[2] > (max(tol, 0.005 * float(max(size))) if _S["fit"] else tol):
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
    joined = set()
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
                        if not re.search("Whisker|Claw|Nail|Finger|Toe", x) and not any(_look(m).get("clear", 0) > 0.3 for m in ms):
                            buried.append((x, y))
                        hit = True
            if hit:
                joined |= {(a, b), (b, a)}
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

    if len(surf) > 1 and len(surf) < 700:
        warnings += _hold_notes([k for k in names if k in surf and len(surf[k][0]) and not re.search("whisker|hair|lash|bristle|thread|stitch|claw|soot|glow|flame", k, re.I)], P, surf, tree, joined, lo, hi, diag, inside, solo)

    if 1 < len(names) < 700:
        coat_ = {str(x.get("mk_furof", "")) for x in bpy.context.scene.objects if x.get("mk_fur")}
        warnings += _clip_notes([k for k in names if k not in coat_], P, T3, tree, joined, lo, hi, diag, inside, set(surf))

    short = []
    for a in names:  # a rail that reaches past a post it touches is an overhang, not a mistake
        q = P[a]
        c_ = q.mean(0)
        ev, vec = np.linalg.eigh(np.cov((q - c_).T)) if len(q) > 8 else (np.ones(3), np.eye(3))
        if bpy.data.objects[a].type != "MESH" or bpy.data.objects[a].get("mk_headof") or bpy.data.objects[a].get("mk_rigid") or ev[2] < 22 * max(ev[1], 1e-12):
            continue
        t_ = (q - c_) @ vec[:, 2]
        L_ = float(np.ptp(t_))
        for sg_ in (1, -1):
            e_ = q[sg_ * t_ > (sg_ * t_).max() - 0.015 * L_]
            if not len(e_) or ground and e_[:, 2].min() < max(LO[2], 0.0) + 0.02 * L_ + tol:
                continue
            e_ = e_[np.linspace(0, len(e_) - 1, min(24, len(e_))).astype(int)]
            r_ = 0.5 * float(np.linalg.norm(np.ptp(e_, 0)))
            if r_ < 0.002 * diag:  # hairs, threads
                continue
            best = (1e9, None, None)
            if any((a, b) in joined and (tree[b].find_nearest(Vector(p), 2 * tol)[0] is not None or inside(p, tree[b])) for b in names if b != a for p in e_[::5].tolist()):
                continue  # that end sits in its joint
            kin = lambda n_: re.sub(r"(_[FB]?[LR])?[0-9_]*(_mirror[XY])?$", "", n_)
            for b in names:
                if b != a and (a, b) not in joined and kin(a) != kin(b) and not np.any(e_.min(0) - 0.05 * diag > hi[b]) and not np.any(e_.max(0) + 0.05 * diag < lo[b]):
                    if any(inside(p, tree[b]) for p in e_[::6].tolist()):
                        best = (0.0, b, None)
                        break
                    for p in e_.tolist():
                        h = tree[b].find_nearest(Vector(p), best[0])
                        if h[0] is not None and h[3] < best[0]:
                            best = (h[3], b, h[0] - Vector(p))
            if best[1] and any((a, b) in joined and any(tree[b].find_nearest(Vector(p), min(best[0], 2 * r_))[0] is not None for p in e_[::4].tolist()) for b in names if b != a):
                continue  # it has gone through a wall it touches and ends just behind it
            if best[1] and best[0] > max(2 * tol, 0.35 * r_) and best[0] < min(0.045 * diag, max(5 * r_, 0.02 * diag)):
                w_ = e_.mean(0)
                short.append((best[0], f"{a}: its end at {f3(w_)} stops {1000 * best[0]:.0f} mm beside {best[1]}. If it belongs in there, move that end by {f3(best[2])} and a few mm further in"))
    if short:
        warnings.append("ENDS IN THE AIR: " + "; ".join(t for _, t in sorted(short)[:6]) + ". A loose end is seen at once in the final picture.")

    # left/right symmetry
    lone, askew = [], []
    for k in names:
        m = re.search(r"_([FB]?)L\d*$", k)
        if not m or bpy.data.objects[k].get("mk_turned") or re.search("whisker|hair|lash|bristle|thread", k, re.I):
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
    mats = {re.sub(r"_(Y|Z|D\d{4})$", "", n) for n in mats}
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
    """Go back to an earlier round: keep("parts/NAME.py", 2), or keep("main.py", 3) for the whole project. Nothing is lost."""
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


_CHILD = '''import sys
sys.path.insert(0, {0!r})
import modelkit
modelkit._child({1!r})
'''


def _child(folder):
    import contextlib, io, sys
    with open(os.path.join(folder, "ask.json"), encoding="utf-8") as fh:
        q = json.load(fh)
    sys._getframe(1).f_globals["__mk_t0"] = time.time() - q["spent"]
    said = io.StringIO()
    try:
        with contextlib.redirect_stdout(said):
            r = globals()[q["do"]](*q["a"], **q["k"])
    except Exception as e:
        r = dict(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc().splitlines()[-4:])
    keep_ = [l for l in said.getvalue().splitlines() if l.strip() and not re.match(r"(Fra:|Saved|Time:|Info:|Blender|Read |Warning:|\\d\\d:\\d\\d)", l.strip())]
    if keep_:
        r["printed"] = "\n".join(keep_)[-1500:]
    with open(os.path.join(folder, "answer.json"), "w", encoding="utf-8") as fh:
        json.dump(r, fh, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))


def _apart(do, *a, **k):
    """Runs a build or picture in a Blender of its own that closes afterwards: graphics memory only comes back when a Blender ends."""
    import subprocess, tempfile
    if os.environ.get("MK_CHILD") or not bpy.app.background:
        return globals()[do](*a, **k)
    left = 288 - _spent()
    if left < 45:
        return dict(ok=False, error="NOT STARTED: this tool call has used up its 300 seconds. Send this line again in a tool call of its own.")
    d = tempfile.mkdtemp(prefix="mk_")
    try:
        with open(os.path.join(d, "ask.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(do=do, a=a, k=k, spent=_spent()), fh, default=str)
        try:
            q = subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", "--python-expr", _CHILD.format(os.path.dirname(os.path.abspath(__file__)), d)], capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=left, env=dict(os.environ, MK_CHILD="1"), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            return dict(ok=False, error=f"TOO SLOW: not finished after {left:.0f} s, stopped. Nothing is lost. Build with fewer close= views, without final=True, or make the slow part simpler (detail= larger).")
        f = os.path.join(d, "answer.json")
        if not os.path.exists(f):
            return dict(ok=False, error="Blender crashed during this build. Nothing is lost; the scripts are untouched. Send the same call once more. Crashed again? The last thing you changed causes it.",
                        trace=[l for l in ((q.stdout or "") + "\n" + (q.stderr or "")).splitlines() if l.strip()][-6:])
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def build(script, close=None, final=False, ref=None, export=None, base=None, review=True, context=(), rounds=ROUNDS):
    """Fresh scene -> run the script -> check() -> contact sheet -> save .blend. Everything goes to <script>_out/.
    A file inside a parts/ folder is built on its own, using ../common.py; context=["OTHER_PART"] also loads neighbouring parts to test the fit.
    close=["Handle"] adds a close-up sheet. final=True adds a Cycles render and saves the .blend with all hairs; quick builds have thinned hair. ref="photo.png" is shown above the views.
    export="glb" writes a GLB. base="file.blend" starts from an existing file (which is never overwritten).
    Every build of a changed script is a round. A part gets ROUNDS rounds; crashes and repeated builds do not count. keep() restores a round."""
    _spent()
    script = os.path.abspath(os.path.expanduser(script))
    r = _apart("_build", script, close=close, final=final, ref=ref, export=export, base=base, review=review, context=context, rounds=rounds)
    if r.get("blend") and not os.environ.get("MK_CHILD") and bpy.app.background:
        try:  # the finished model is here to be measured
            solo = os.path.basename(os.path.dirname(script)) == "parts"
            bpy.ops.wm.read_homefile(use_empty=True)
            _reset_state()
            _S.update(solo=solo, project=os.path.dirname(os.path.dirname(script)) if solo else os.path.dirname(script), ns=_namespace(script))
            common = os.path.join(_S["project"], "common.py")
            if os.path.exists(common):
                _run(common)
            bpy.ops.wm.open_mainfile(filepath=r["blend"])
            _S["col"] = None
        except Exception:
            pass
    return r


def _build(script, close=None, final=False, ref=None, export=None, base=None, review=True, context=(), rounds=ROUNDS, full=False):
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
    judged_ = any(os.path.exists(os.path.join(q, "before_critic.png")) for q in (folder, out))
    if not solo and known is None and not judged_ and len(rows) >= max(rounds, 14) and os.path.isdir(os.path.join(folder, "parts")):
        return dict(ok=False, error=f"BUILD LIMIT: {stem} has been built {len(rows)} times before the critic. More builds without a fresh look make a model worse.", rounds_image=_rounds_image(rows, os.path.join(out, "rounds.png")),
                    next=f"Open rounds_image, choose the build that looks most like the photo, run mk.keep(script, N) and build that one with final=True (known states can always be built). Copy its final image to {os.path.join(out, 'before_critic.png')} and call the critic. After that there are 8 more builds for its list.")
    if not solo and known is None and len(rows) >= max(rounds, 22) and os.path.isdir(os.path.join(folder, "parts")):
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
    _S["draft"] = not (final or full)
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
            wait_ = []
            for n in [context] if isinstance(context, str) else context:
                if not os.path.exists(os.path.join(folder, n + ".py")):  # an object name was given instead of the part file
                    n = next((q[:-3] for q in sorted(os.listdir(folder), key=len, reverse=True) if q.endswith(".py") and n.lower().startswith(q[:-3].lower())), n)
                if n != stem and not os.path.exists(os.path.join(folder, n + ".py")):
                    _S["notes"].append(f"context part {n} does not exist yet and was left out.")
                elif n != stem:
                    wait_.append(n)

            def neighbours(last=False):
                for _ in range(3):  # a neighbour may stand on another neighbour: try again when that one is there
                    for n in list(wait_):
                        had = set(bpy.data.objects.keys())
                        try:
                            part(n)
                            wait_.remove(n)
                        except (KeyError, ValueError) as e:
                            if last and _ == 2:
                                _S["notes"].append(f"context part {n} was left out: {str(e)[:160]}")
                            for q in [o for o in bpy.data.objects if o.name not in had]:
                                bpy.data.objects.remove(q)
                            continue
                        for q in bpy.context.scene.objects:
                            if q.name not in had and not q.get("mk_studio"):
                                q["mk_ctx"] = 1
                    if not wait_:
                        break

            neighbours()
            _run(script, stem, share=False)
            if wait_:
                neighbours(True)
        else:
            _run(script, share=False)
        bpy.context.view_layer.update()
    except Exception:
        return _error(script, src)
    _declutter()
    if not _S["ref"]:
        for q_ in _S.get("angles") or []:
            w_ = q_.get("seen") or ((q_["az"], q_["el"]) if "az" in q_ else None)
            if w_ and abs(w_[0]) <= 12 and 0 <= w_[1] <= 24:
                _S["notes"].append(f"{os.path.basename(q_['image'])} shows the subject almost straight from the front and only a little from above. Such a photo can be the MAIN photo, and that gives far more than angle(): add reference({('refs/' + os.path.basename(q_['image']))!r}, size=WIDTH, down=({max(w_[1], 1):.0f}, FRONT_Y)) with FRONT_Y = y of the front bottom edge. Then photo_lathe, photo_tube, photo_holes, follow, swatch and photo= measure the shape and the real surface straight off it. Round thing: down = asin(height / width) of the oval that its rim forms in the photo.")
                break
    try:
        misfit = _tone_parts()
    except Exception as e:
        misfit = []
        _S["notes"].append(f"photo tones were not measured: {type(e).__name__}: {e}")
    rep = dict(ok=True, check=check())
    try:
        lazy = _photo_unused()
        if lazy:
            rep["photo_unused"] = lazy
    except Exception as e:
        _S["notes"].append(f"photo use was not checked: {type(e).__name__}: {e}")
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
    try:
        if _S.get("face") and _face_sheet(os.path.join(out, "face_measured.png")):
            rep["face_image"] = fwd(os.path.join(out, "face_measured.png"))
    except Exception as e:
        _S["notes"].append(f"face_image was not drawn: {type(e).__name__}: {e}")
    there = [o.name for o in bpy.context.scene.objects if not o.get("mk_studio")]
    want, close = [close] if isinstance(close, str) else list(close or []), []
    for q_ in list(want):
        c_ = q_.split("@")[0].strip("*_")
        if not any(fnmatch.fnmatch(n_, q_.split("@")[0]) or n_.startswith(q_.split("@")[0]) for n_ in there):
            k_ = next((k for k in bpy.data.collections if k.name.lower() == c_.lower()), None)
            of_ = sorted({o.name for o in k_.all_objects if o.name in there}) if k_ else []
            pre_ = os.path.commonprefix(of_)
            if len(pre_) >= 2:
                want[want.index(q_)] = pre_ + q_[len(q_.split("@")[0]):]
    for q_ in want:
        q = q_.split("@")[0]
        if q in ("WHOLE", "FAR SIDE") or any(fnmatch.fnmatch(n_, q) or n_.startswith(q) for n_ in there):
            close.append(q_)
        else:
            _S["notes"].append(f"close={q!r}: there is no such part, so there is no close-up of it. Parts: {sorted({n_.split('.')[0] for n_ in there})[:12]}")

    def fresh(kind):
        n = known["round"] if review and known else len(rows) + 1 if review else 1
        while not review and os.path.exists(os.path.join(out, f"{kind}_{n:02d}.png")):
            n += 1
        return os.path.join(out, f"{kind}_{n:02d}.png")

    try:
        if review and not _S["draft"]:
            _thin_out(True)
        if _S["ref"] and review:
            p = fresh("compare")
            rep.update(_compare(p, _S["ref"], solo))
            rep["compare_image"] = fwd(p)
            try:
                t_ = [] if rep.get("outline_match_percent", 100) < 80 else _misplaced(_S["ref"], path=fresh("move"))
                if t_:
                    rep["move_parts"], rep["move_image"] = t_, fwd(fresh("move"))
            except Exception as e:
                _S["notes"].append(f"places of the parts were not checked: {type(e).__name__}: {e}")
            try:
                t_ = None if solo else _not_level(_S["ref"], rep.get("outline_match_percent", 100))
                if t_:
                    rep["photo_problem"] = t_
            except Exception as e:
                _S["notes"].append(f"camera of the main photo was not checked: {type(e).__name__}: {e}")
        for i_, s_ in enumerate((_S.get("angles") or [])[:2] if review else []):
            p = fresh("angle" + ("b" if i_ else ""))
            try:
                q_ = _compare_angle(p, s_, solo)
            except Exception as e:
                _S["notes"].append(f"angle photo {i_ + 1} was not compared: {type(e).__name__}: {e}")
                continue
            rep.update({k_ + ("_2" if i_ else ""): v_ for k_, v_ in q_.items()})
            try:
                p_ = fresh("move_angle" + ("b" if i_ else ""))
                t_ = _misplaced(None, 5, s_, p_) if q_.get("angle_match_percent", 0) >= 86 else []
                if t_:
                    rep["move_parts_angle" + ("_2" if i_ else "")], rep["move_image_angle" + ("_2" if i_ else "")] = t_, fwd(p_)
            except Exception as e:
                _S["notes"].append(f"places of the parts were not checked on the angle photo: {type(e).__name__}: {e}")
            rep["angle_image" + ("_2" if i_ else "")] = fwd(p)
        if solo and review:
            near = [close] if isinstance(close, str) else list(close or [])
            rep["closeup_image"] = fwd(sheet(fresh("close"), close=(near[:4] or ["WHOLE"]) + ["FAR SIDE"]))
        elif close:
            rep["closeup_image"] = fwd(sheet(fresh("close"), close=close))
        if review and (not solo or not _S["ref"]):
            rep["review_image"] = fwd(sheet(fresh("review"), ref=ref))
        _thin_out(False)
        if final and _spent() > 170:
            rep["final_error"] = "NOT RENDERED: the time of this tool call was used up. Run build(main, final=True) alone in a tool call of its own, without close=."
        elif final:
            rep["final_image"] = fwd(hero(os.path.join(out, stem + "_final.png")))
            if _S.get("burnt"):
                rep["too_bright"] = _S["burnt"]
    except Exception as e:
        _thin_out(False)
        rep["render_error"] = f"{type(e).__name__}: {e}"
        rep["trace"] = traceback.format_exc().splitlines()[-4:]
    blend = os.path.join(out, stem + ".blend")
    bpy.context.scene["mk_state"] = json.dumps({k: _S[k] for k in ("view", "studio", "spec")})
    if _S["draft"] and any(o.get("mk_fur") for o in bpy.context.scene.objects):
        bpy.context.scene["mk_draft"] = 1
        rep["hair"] = "quick build: one hair in five, thicker. final=True shows and saves all of them."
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
        known = dict(round=len(rows) + 1, state=state, compare_image=rep.get("compare_image") or rep.get("angle_image") or rep.get("review_image"), problems=len(rep["check"]["problems"]))
        known.update({k: rep[k] for k in ("outside_photo_percent", "outline_match_percent", "angle_match_percent") if k in rep})
        _store(script, f"{known['round']:02d}")
        rows.append(known)
        _log(script, rows)
    n = known["round"]
    rep["next"] = "Open the images with the read tool (compare_image and angle_image first), list the worst differences from the photo and the brief, fix them, rebuild."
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


def _face_sheet(path):
    r, q = _S["ref"], _S.get("face")
    if not r or not q:
        return None
    xs = [p[0] for p in q["eyes"] + [q["nose"]] + q["ears"]] + [q["x"] - q["width"] / 2, q["x"] + q["width"] / 2]
    zs = [p[1] for p in q["eyes"] + [q["nose"]] + q["ears"]] + [q["eye_z"] + q["crown"], q["eye_z"] - q["chin"]]
    pad = 0.45 * q["E"]
    (x0, x1), (y0, y1) = (sorted(v) for v in _metric_px(r, (min(xs) - pad, min(zs) - pad), (max(xs) + pad, max(zs) + pad)))
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(r["a"].shape[1] - 1, x1), min(r["a"].shape[0] - 1, y1)
    k = 1000 / max(x1 - x0, y1 - y0)
    W_, H_ = int((x1 - x0) * k), int((y1 - y0) * k)
    X, Y = np.meshgrid(np.linspace(x0, x1, W_), np.linspace(y0, y1, H_))
    a = np.clip(_sample(r["a"], X, Y), 0, 1).astype(np.float32)
    jj, ii = np.mgrid[0:H_, 0:W_]
    at = lambda u, v: ((_metric_px(r, (u, v), (u, v))[0][0] - x0) * k, (_metric_px(r, (u, v), (u, v))[1][0] - y0) * k)

    def put(mask, col):
        a[mask] = a[mask] * 0.15 + 0.85 * np.array(col, np.float32)

    def ring(p, rad, col):
        cx, cy = at(*p)
        d = np.hypot(ii - cx, jj - cy)
        put(np.abs(d - rad * r["ppm"] * k) < 1.6, col)
        put((np.abs(ii - cx) < 1.1) & (np.abs(jj - cy) < 9) | (np.abs(jj - cy) < 1.1) & (np.abs(ii - cx) < 9), col)

    def bar(p0, p1, col):
        (a0, b0), (a1, b1) = at(*p0), at(*p1)
        put((np.abs(jj - b0) < 1.4) & (ii > min(a0, a1)) & (ii < max(a0, a1)), col)

    for e in q["eyes"]:
        ring(e, q["r"], (0.1, 1.0, 0.2))
    ring(q["nose"], q["nw"] / 2, (1.0, 0.15, 0.1))
    for e in q["ears"]:
        ring(e, 0.04 * q["E"], (0.1, 0.7, 1.0))
    h_ = 0.6 * q["E"]
    if q["crown"]:
        bar((q["x"] - h_, q["eye_z"] + q["crown"]), (q["x"] + h_, q["eye_z"] + q["crown"]), (1.0, 0.8, 0.0))
    if q["chin"]:
        bar((q["nose"][0] - h_, q["eye_z"] - q["chin"]), (q["nose"][0] + h_, q["eye_z"] - q["chin"]), (1.0, 0.8, 0.0))
    if q["width"] and len(q["eyes"]) > 1:
        z_ = 0.5 * (q["eye_z"] + q["nose"][1])
        bar((q["x"] - q["width"] / 2, z_), (q["x"] + q["width"] / 2, z_), (1.0, 0.2, 1.0))
    if q["mw"] and len(q["eyes"]) > 1:
        z_ = q["nose"][1] - 0.7 * q["nw"]
        bar((q["nose"][0] - q["mw"] / 2, z_), (q["nose"][0] + q["mw"] / 2, z_), (1.0, 1.0, 1.0))
    cap = np.full((30, W_, 3), 0.12, np.float32)
    _label(cap, "GREEN EYES  RED NOSE  BLUE EAR TIPS  YELLOW CROWN, CHIN  PINK WIDTH"[:max(8, W_ // 13)], 8, 8)
    _write_png(path, np.concatenate([cap, a], 0))
    return path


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
            al_ = (S - q.mean(0)) @ np.linalg.eigh(np.cov((q - q.mean(0)).T))[1][:, 2]
            in_ = np.array([(lambda r_: r_[0] is not None and (Vector(p_) - r_[0]).dot(r_[1]) < 0)(t.find_nearest(Vector(p_))) for p_ in S.tolist()])
            if in_.any() and n / len(S) < 0.5 and np.ptp(np.percentile(al_[in_], (3, 97))) < 0.5 * np.ptp(al_):  # joined at one end only
                continue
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


_round = round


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
        raise ValueError(f"{fn} needs reference(...) in common.py, a level photo. With angle() photos read the points off mk.grid(project, y=...)")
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
    trace(NAME, follow(TOP_START, TOP_END), follow(BOTTOM_START, BOTTOM_END), THICKNESS, MATERIAL)"""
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
    o, h = cutout((LEFT, BOTTOM, RIGHT, TOP), holes=True); plate("NAME_Body", o, THICKNESS, (0, Y, 0), "SURFACE", plane="XZ", holes=h)"""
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


def _to_model(r, u, v, y=0.0):
    """Photo metres (across, up) at depth y -> model point."""
    p = [0.0, 0.0, 0.0]
    dep = 3 - r["ax"] - r["up"]
    m = r["M"]
    p[r["ax"]], p[dep] = float(u), float(y)
    p[r["up"]] = float((v - m[r["up"], dep] * y - m[r["up"], 3]) / m[r["up"], r["up"]])
    return p


def _mode(q):
    """Where most of the values lie together (half-sample mode)."""
    q = np.sort(np.asarray(q, float))
    while len(q) > 3:
        n = (len(q) + 1) // 2
        w = q[n - 1:] - q[:len(q) - n + 1]
        i = int(w.argmin())
        q = q[i:i + n]
    return float(q.mean())


def _calm(P, limit=0.8):
    """Takes the pixel steps out of a measured line (points in pixels, 1 apart) and keeps its real corners."""
    c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(8, int(c[-1]) + 1)
    t = np.linspace(0, c[-1], n)
    Q = np.stack([np.interp(t, c, P[:, 0]), np.interp(t, c, P[:, 1])], 1)

    def g(A, s):
        h = int(min(math.ceil(3 * s), len(A) - 1))
        k = np.exp(-0.5 * (np.arange(-h, h + 1) / s) ** 2)
        k /= k.sum()
        B = np.concatenate([2 * A[:1] - A[h:0:-1], A, 2 * A[-1:] - A[-2:-h - 2:-1]])
        return np.stack([np.convolve(B[:, i], k, "valid") for i in range(A.shape[1])], 1)

    out = Q.copy()
    for s in (1.2, 2.5, 5, 10, 18):
        if 3 * s > n / 2:
            break
        S = g(Q, s)
        bad = (np.linalg.norm(S - Q, axis=1) > limit).astype(float)
        h = int(3 * s)
        near = np.convolve(np.pad(bad, h, mode="edge"), np.ones(2 * h + 1), "valid") > 0.5
        wt = g(1.0 - near[:, None].astype(float), s)
        wt = np.clip((wt - 0.5) * 2, 0, 1)
        out = out * (1 - wt) + S * wt
    return out


def photo_lathe(name, bottom=None, top=None, mat=None, x=None, y=0.0, axis="Z", side=None, wall=0.0, deep=1.0, skip=(), closed=None, round=None):
    """Anything round (turned, thrown, blown, spun) with its real profile MEASURED on the main photo: every bead, curve and step of the outline, no numbers to read. Needs reference(...).
    bottom, top = where this part begins and ends, in model metres off the grid (left out: the whole object). x = its middle line (left out: found by itself).
    Handles and spouts beside it are left out: at every height the side that is free counts. side="left" | "right": only this side is free. skip=[(z0, z1)] = heights where both sides are covered; bridged smoothly.
    axis="X": a round thing that lies across the picture (rolling pin, telescope); bottom, top = its left and right end, x = height of its middle line.
    wall = thickness: hollow. closed = "both" | "bottom" (a pot, open above; default with wall) | "top" (a lid, a bell) | "none". deep = 0.9: only 0.9 x as deep as wide (oval).
    Rings, bands and trims on it: radius_at(name, z) is its radius at any height. y = depth of its middle line."""
    r = _need_mask("photo_lathe()")
    X_ = str(axis).upper() == "X"
    m = (r["mask"] > 0.5)
    ppm, M, dep = r["ppm"], r["M"], 3 - r["ax"] - r["up"]
    s_, c_ = (0.0, 1.0) if X_ else (abs(float(M[r["up"], dep])), float(M[r["up"], r["up"]]))
    # rows run along the axis, row 0 = lowest z (or the left end)
    if X_:
        g = m.T
        row0 = lambda t: r["box"][0] + (t - r["left"]) * r["sg"] * ppm
        t_of = lambda i: r["left"] + r["sg"] * (i - r["box"][0]) / ppm
        col = lambda t: r["box"][3] - (t - r["bottom"]) * ppm
        of_col = lambda c: r["bottom"] + (r["box"][3] - c) / ppm
    else:
        g = m[::-1]
        h_ = m.shape[0]
        off = float(M[r["up"], dep]) * y + float(M[r["up"], 3])
        row0 = lambda t: h_ - r["box"][3] + (c_ * t + off - r["bottom"]) * ppm
        t_of = lambda i: ((i - h_ + r["box"][3]) / ppm + r["bottom"] - off) / c_
        col = lambda t: r["box"][0] + (t - r["left"]) * r["sg"] * ppm
        of_col = lambda c: r["left"] + r["sg"] * (c - r["box"][0]) / ppm
    on = np.where(g.any(1))[0]
    lo, hi = (t_of(q) for q in (int(on[0]), int(on[-1]) + 1))
    lo, hi = min(lo, hi), max(lo, hi)
    a, b = (lo if bottom is None else float(bottom)), (hi if top is None else float(top))
    if bottom is None and not X_ and _S["spec"] and _S["spec"].get("ground") and abs(lo) < 0.05 * (hi - lo):
        a = 0.0
    if a > b:
        a, b = b, a
    i0, i1 = sorted((row0(a), row0(b)))
    if b - a < 4 / ppm or i1 < 0 or i0 > g.shape[0]:
        raise ValueError(f"photo_lathe {name}: bottom={a:.4f} and top={b:.4f} do not lie on the object, which reaches from {lo:.4f} to {hi:.4f} in the photo.")
    ext = int(s_ * 0.6 * max(r["size"]) * ppm) + 6
    j0, j1 = max(0, int(i0) - ext), min(g.shape[0], int(math.ceil(i1)) + ext)
    A = g[j0:j1].copy()
    inside = np.arange(j0, j1) + 0.5
    inside = (inside >= i0) & (inside <= i1)
    W = A.shape[1]

    def runs(c):
        """Free width to both sides of the middle line, in pixels."""
        L_, R_ = np.zeros(len(A)), np.zeros(len(A))
        line_ = np.broadcast_to(np.asarray(c, float), (len(A),))
        for n, q in enumerate(A):
            c = float(line_[n])
            k = int(np.clip(c, 0, W - 1))
            if not q[k]:
                near = np.where(q[max(0, k - 3):k + 4])[0]
                if not len(near):
                    continue
            bg = ~q & (np.append(~q[1:], True) | np.append(True, ~q[:-1]))
            w_ = np.where(bg)[0]
            l_, r_ = w_[w_ < k], w_[w_ > k]
            L_[n], R_[n] = c - ((l_[-1] + 1) if len(l_) else 0), (r_[0] if len(r_) else W) - c
        return np.maximum(L_, 0), np.maximum(R_, 0)

    if x is None:
        mid = []
        for q in A[inside]:
            e = np.diff(np.concatenate([[0], q.astype(np.int8), [0]]))
            st, en = np.where(e == 1)[0], np.where(e == -1)[0]
            if len(st):
                k = int((en - st).argmax())
                mid.append((st[k] + en[k]) / 2)
        c0 = _mode(mid)
    else:
        c0 = float(col(float(x)))
    given = c0
    for _ in range(3):
        L_, R_ = runs(c0)
        ok = inside & (L_ > 1) & (R_ > 1)
        if ok.sum() < 4:
            raise ValueError(f"photo_lathe {name}: the middle line {'z' if X_ else 'xy'[min(1, r['ax'])]}={float(of_col(c0)):.4f} does not lie on the object between {a:.4f} and {b:.4f}. Give x= off the grid.")
        if side:
            break
        d = _mode((R_[ok] - L_[ok]) / 2)
        if abs(d) > 0.35 * np.median(np.minimum(L_, R_)[ok]):
            break
        c0 += d
    if x is not None and abs(c0 - given) > 0.02 * max(r["size"]) * ppm:
        _S["notes"].append(f"photo_lathe {name}: the middle line is at {float(of_col(c0)):.4f}, not {float(x):.4f}. The measured one was used.")
    lean, axis_ = 0.0, c0
    if not side and not os.environ.get("MK_NOLEAN"):  # things rarely stand perfectly upright in a photo: a middle line that is off by a few pixels at one end spoils the whole profile
        L_, R_ = runs(c0)
        full_ = float(np.percentile(np.minimum(L_, R_)[inside], 92))
        ok = inside & (L_ > 0.15 * full_) & (R_ > 0.15 * full_)
        n_, off_ = np.where(ok)[0].astype(float), ((R_ - L_) / 2)[ok]
        if len(n_) > 30:
            nm, tol_ = float(np.where(inside)[0].mean()), max(0.8, 0.006 * full_)
            best = {}
            for sl in np.linspace(-0.045, 0.045, 181):  # up to 2.6 degrees
                d = np.sort(off_ - sl * (n_ - nm))
                m_ = np.searchsorted(d, d + 2 * tol_, side="right") - np.arange(len(d))  # most rows on one line
                j_ = int(m_.argmax())
                best[float(sl)] = (int(m_[j_]), float(d[j_:j_ + m_[j_]].mean()))
            k_ = max(best, key=lambda q: (best[q][0], -abs(q)))
            flat = best[min(best, key=abs)][0]
            if best[k_][0] > 0.45 * len(n_) and best[k_][0] > 1.12 * flat and abs(k_) * len(n_) > 2 * tol_:
                on_ = np.abs(off_ - k_ * (n_ - nm) - best[k_][1]) <= tol_
                lean, d0 = (float(q) for q in np.polyfit(n_[on_] - nm, off_[on_], 1))
                c0 += d0
                axis_ = c0 + lean * (np.arange(len(A)) - nm)
                if abs(lean) > 0.010:
                    _S["notes"].append(f"photo_lathe {name}: it leans {abs(math.degrees(math.atan(lean))):.1f} degrees in the photo. It was measured along its own middle line and built upright.")
    L_, R_ = runs(axis_)
    if (r["sg"] < 0) and not X_:
        L_, R_ = R_, L_
    if side:
        w = (L_ if str(side).lower().startswith(("l", "u", "t")) else R_).copy()
    else:
        w = np.minimum(L_, R_)
        full, away = float(np.percentile(w[inside], 92)), np.abs(L_ - R_) > 0.05 * max(1.0, float(np.percentile(w[inside], 92)))
        uneven = np.abs(L_ - R_ - (np.median((L_ - R_)[inside & ~away]) if (inside & ~away).any() else 0.0))
        # a handle on one side and a spout on the other at the same height: from the sharp corner between handle and body on, the wall goes straight on below it
        for way in (1, -1):
            q, aw = w[::way], away[::way]
            for i in range(14, len(q) - 4):
                if q[i + 2] - q[i] > 0.05 * full and q[i] > 0.1 * full and aw[min(len(q) - 1, i + 4)] and aw[i - 8:i].all():
                    n_ = np.arange(max(0, i - 40), i - 1)
                    n_ = n_[q[n_] > 0]
                    if len(n_) < 8:
                        continue
                    sl_, c_0 = np.polyfit(n_, q[n_], 1)
                    line = sl_ * np.arange(len(q)) + c_0
                    if np.abs(q[n_] - line[n_]).max() > 0.04 * full:
                        continue
                    free = np.where(~aw[i + 4:])[0]  # further on one side is free again
                    k = i + 6 + int(free[0]) if len(free) else None
                    for e in range(k or len(q), min(len(q) - 12, i + int(0.45 * inside.sum()))):  # and both sides are really the same again
                        if uneven[::way][e:e + 6].max() < 0.006 * full:
                            k = e
                            break
                    if k is None or k - i > 0.45 * inside.sum() or k + 12 >= len(q):
                        back = np.where(q[i + 3:] <= line[i + 3:] + 0.012 * full)[0]
                        k = i + 3 + int(back[0]) if len(back) else None
                        if k is None or k - i > 0.3 * inside.sum() or k + 12 >= len(q):
                            continue
                    s2_ = float(np.polyfit(np.arange(10), q[k:k + 10], 1)[0])
                    t_, hh_ = np.linspace(0, 1, k - i + 2), k - i + 1
                    q[i - 1:k + 1] = ((1 + 2 * t_) * (1 - t_) ** 2 * line[i - 1] + t_ * (1 - t_) ** 2 * hh_ * sl_ + t_ * t_ * (3 - 2 * t_) * q[k] + t_ * t_ * (t_ - 1) * hh_ * s2_)
    for q0, q1 in ([skip] if len(skip) == 2 and not hasattr(skip[0], "__len__") else skip):
        k0, k1 = (int(np.clip(_round(v) - j0, 0, len(w) - 1)) for v in sorted((row0(float(q0)), row0(float(q1)))))
        if k1 > k0 + 1:
            n_ = np.arange(len(w))
            fit_ = (n_ < k0) & (n_ > k0 - 12) | (n_ > k1) & (n_ < k1 + 12)
            t_ = (n_[k0:k1 + 1] - k0) / (k1 - k0)
            w[k0:k1 + 1] = w[k0] * (1 - t_) + w[k1] * t_ if fit_.sum() < 6 else np.interp(n_[k0:k1 + 1], n_[fit_], w[fit_])
    k = np.exp(-0.5 * (np.arange(-4, 5) / 1.1) ** 2)
    sm = np.convolve(np.pad(w, 4, mode="edge"), k / k.sum(), "valid")
    w = np.where(w > 0, sm, 0)
    v = np.arange(j0, j1) + 0.5
    n = int(np.clip(i1 - i0, 24, 700))
    T = np.linspace(i0, i1, n)
    if s_ > 0.02:  # seen from above, a round rim is an ellipse: the largest circle whose ellipse fits into the outline
        rad = np.zeros(n)
        for q in range(n):
            lo_, hi_ = 0.0, float(np.interp(T[q], v, w))
            for _ in range(13):
                rr = (lo_ + hi_) / 2
                near = np.abs(v - T[q]) < rr * s_ - 0.5
                if not near.any() or (w[near] + 0.3 >= rr * np.sqrt(1 - ((v[near] - T[q]) / (rr * s_)) ** 2)).all():
                    lo_ = rr
                else:
                    hi_ = rr
            rad[q] = lo_
    else:
        rad = np.interp(T, v, w)
    P = np.stack([rad / ppm, [float(t_of(t)) for t in T]], 1)
    if P[0, 1] > P[-1, 1]:
        P = P[::-1]
    P = P[P[:, 0] > 0.6 / ppm]
    if len(P) > 3:
        P = _calm(P * ppm) / ppm
        P[:, 0] = np.maximum(P[:, 0], 0.2 / ppm)
    if len(P) < 4:
        raise ValueError(f"photo_lathe {name}: nothing to measure between {a:.4f} and {b:.4f}.")
    P = _simplify(P, 0.10 / ppm)
    if len(P) > 220:
        P = _simplify(P, 0.25 / ppm)
    prof = [(float(p), float(q)) for p, q in P]
    closed = closed or ("bottom" if wall else "both")
    if closed in ("both", "bottom") and prof[0][0] > 1e-6:
        prof = [(0.0, prof[0][1])] + prof
    if closed in ("both", "top") and prof[-1][0] > 1e-6:
        prof = prof + [(0.0, prof[-1][1])]
    at = [0.0, 0.0, 0.0]
    at[dep] = float(y)
    at[r["up"] if X_ else r["ax"]] = float(of_col(c0))
    o = lathe(name, prof, tuple(at), mat, axis="XYZ"[r["ax"]] if X_ else "Z", wall=wall, round=0.0 if round is None else round)
    if deep != 1:
        i_ = o.matrix_world.inverted()
        mw = o.matrix_world.copy()
        for q in o.data.vertices:
            p = mw @ q.co
            p[dep] = y + (p[dep] - y) * float(deep)
            q.co = i_ @ p
        o.data.update()
    o["mk_prof"] = json.dumps([[_round(p, 6), _round(q, 6)] for p, q in P.tolist()])
    o["mk_axis"] = json.dumps(dict(at=at, axis="XYZ"[r["ax"]] if X_ else "Z", dep=dep, deep=float(deep)))
    o["mk_measured"] = f"middle line {float(of_col(c0)):.4f}, widest radius {P[:, 0].max():.4f} at {P[P[:, 0].argmax(), 1]:.4f}, from {P[0, 1]:.4f} to {P[-1, 1]:.4f}"
    return o


def radius_at(name, z):
    """Radius of a photo_lathe() part at height z: for rings, bands and trims that sit on it."""
    o = bpy.data.objects.get(name)
    if o is None or not o.get("mk_prof"):
        raise ValueError(f"radius_at: {name!r} is no part made with photo_lathe()")
    q = np.array(json.loads(o["mk_prof"]))
    return float(np.interp(float(z), q[:, 1], q[:, 0]))


def band(name, on, z, height, mat=None, lift=None):
    """A painted line, trim, hoop or label all round a photo_lathe() part: follows its shape from height z to z + height. lift = how far it stands out in metres (left out: just enough for paint)."""
    o = bpy.data.objects.get(on)
    if o is None or not o.get("mk_axis"):
        raise ValueError(f"band: {on!r} is no part made with photo_lathe()")
    q, a = np.array(json.loads(o["mk_prof"])), json.loads(o["mk_axis"])
    z0, z1 = sorted((float(z), float(z) + float(height)))
    if z1 < q[0, 1] or z0 > q[-1, 1]:
        raise ValueError(f"band {name}: {on} reaches from {q[0, 1]:.4f} to {q[-1, 1]:.4f}, not to {z0:.4f}.")
    zs = np.unique(np.concatenate([[z0, z1], q[(q[:, 1] > z0) & (q[:, 1] < z1), 1]]))
    rs = np.interp(zs, q[:, 1], q[:, 0])
    up = 0.0012 * float(q[:, 0].max()) if lift is None else float(lift)
    deep_ = max(2 * up, 0.01 * float(q[:, 0].max()))
    out = [(float(r_ + up), float(z_)) for r_, z_ in zip(rs, zs)] + [(float(max(1e-5, r_ - deep_)), float(z_)) for r_, z_ in zip(rs[::-1], zs[::-1])]
    b = lathe(name, out, tuple(a["at"]), mat, axis=a["axis"], closed=True, round=min(0.4 * up, 0.2 * (z1 - z0)))
    if a["deep"] != 1:
        mw, d = b.matrix_world.copy(), a["dep"]
        i_ = mw.inverted()
        for v in b.data.vertices:
            c = mw @ v.co
            c[d] = a["at"][d] + (c[d] - a["at"][d]) * a["deep"]
            v.co = i_ @ c
        b.data.update()
    return b


def photo_tube(name, start, end=None, mat=None, via=(), thick=None, y=0.0, mouth=None, wall=0.0, inside=None, cap="round", sides=40):
    """Anything long that the photo shows from its side, with its real path and thickness MEASURED on the main photo: spouts, handles, pipes, branches, horns, legs of furniture. Needs reference(...).
    start, end = (across, up) in model metres off the grid, in the MIDDLE of its thickness: where it leaves the body, and its tip or other end. They need not be exact.
    via = one or more points on its middle, for a loop: photo_tube("NAME_Handle", UPPER_ROOT, LOWER_ROOT, "SURFACE", via=[OUTERMOST_POINT]).
    thick = its size towards the camera in metres (a flat strap handle: 0.012); left out: round. y = depth where it runs.
    mouth = ((x, z), (x, z)): both ends of its opening as the photo shows them from the side (spouts, pipes, funnels, sleeves), instead of end: a real open end cut in that direction. wall = how thick the rim is, inside = material in there.
    cap = "round" | "flat": the closed ends."""
    if mouth is not None:
        mouth = [tuple(float(c) for c in q[:2]) for q in mouth]
        r = _need_mask("photo_tube()")
        if "loops" not in r:
            r["loops"] = [_metric(r, _smooth_loop(L)) for L in _loops_px(r["mask"])]
        q_ = np.concatenate(r["loops"])
        for i, v in enumerate(mouth):  # both ends of the rim lie on the outline
            g = np.linalg.norm(q_ - (v[0], r["M"][r["up"], 3 - r["ax"] - r["up"]] * y + r["M"][r["up"], r["up"]] * v[1] + r["M"][r["up"], 3]), axis=1)
            if g.min() < 0.04 * max(r["size"]):
                v = _to_model(r, *q_[int(g.argmin())], y)
                mouth[i] = (float(v[r["ax"]]), float(v[r["up"]]))
        end = tuple((a_ + b_) / 2 for a_, b_ in zip(*mouth))
    if end is None:
        raise ValueError(f"photo_tube {name}: end=(across, up) is missing, or mouth=((x, z), (x, z)) for an open end")
    import heapq
    r = _need_mask("photo_tube()")
    m = (r["mask"] > 0.5)
    k = max(1, int(math.ceil(max(m.shape) / 420)))
    H, W = m.shape
    q = m[:H // k * k, :W // k * k].reshape(H // k, k, W // k, k).mean((1, 3)) > 0.5
    d, e, n = np.zeros(q.shape, np.float32), q.copy(), 0
    while e.any() and n < 90:
        d += e
        e = _shift_sum(e) >= (9 if n % 2 else 8)
        n += 1
    via = [via] if len(via) == 2 and not hasattr(via[0], "__len__") else list(via)
    zp = lambda p: float(r["M"][r["up"], 3 - r["ax"] - r["up"]] * y + r["M"][r["up"], r["up"]] * p[1] + r["M"][r["up"], 3])
    px = lambda p: (r["box"][0] + (float(p[0]) - r["left"]) * r["sg"] * r["ppm"], r["box"][3] - (zp(p) - r["bottom"]) * r["ppm"])
    cells = []
    for w_, p in zip(["start"] + ["via"] * len(via) + ["end"], [start] + via + [end]):
        X, Y = px(p)
        yy, xx = np.where(q)
        g = np.hypot((xx + 0.5) * k - X, (yy + 0.5) * k - Y)
        i = int(g.argmin())
        if g[i] > 0.04 * max(r["size"]) * r["ppm"]:
            u, v = _metric(r, [((xx[i] + 0.5) * k, (yy[i] + 0.5) * k)])[0]
            raise ValueError(f"photo_tube {name}: {w_} {tuple(p)} lies {g[i] / r['ppm'] * 1000:.0f} mm beside the object. The nearest point on it is ({u:.4f}, {v:.4f}). Read it off mk.grid again.")
        near = g < max(g[i] + 0.1, 0.5 * k)
        j = i if not near.any() else int(np.where(near)[0][d[yy[near], xx[near]].argmax()])
        cells.append((int(yy[j]), int(xx[j])))
    if via:  # never through the body: only what is about as thin as the loop itself
        dv = max(float(d[max(0, c[0] - 2):c[0] + 3, max(0, c[1] - 2):c[1] + 3].max()) for c in cells[1:-1])
        jj, ii = np.mgrid[0:q.shape[0], 0:q.shape[1]]
        free = q & (d <= 1.7 * dv + 1)
        for c in (cells[0], cells[-1]):
            free |= q & (np.hypot(jj - c[0], ii - c[1]) < 2.5 * dv + 2)
    else:
        free = q
    path = [cells[0]]
    for s, t in zip(cells[:-1], cells[1:]):
        best, prev, heap, found = {s: 0.0}, {}, [(0.0, s)], False
        while heap:
            c, p = heapq.heappop(heap)
            if p == t:
                found = True
                break
            if c > best[p]:
                continue
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    a, b = p[0] + dy, p[1] + dx
                    if (dy or dx) and 0 <= a < q.shape[0] and 0 <= b < q.shape[1] and free[a, b]:
                        c2 = c + math.hypot(dy, dx) * (1 + 5 / d[a, b])
                        if c2 < best.get((a, b), 1e18):
                            best[(a, b)], prev[(a, b)] = c2, p
                            heapq.heappush(heap, (c2, (a, b)))
        if not found:
            raise ValueError(f"photo_tube {name}: there is no way from start to end on the object in the photo. Give via= points on its middle, or build it from two pieces.")
        leg = [t]
        while leg[-1] != s:
            leg.append(prev[leg[-1]])
        path += leg[::-1][1:]
    P = np.array([((c[1] + 0.5) * k, (c[0] + 0.5) * k) for c in path], float)
    P[0], P[-1] = px(start), px(end)

    def even(Q, n):
        c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
        t = np.linspace(0, c[-1], n)
        return np.stack([np.interp(t, c, Q[:, 0]), np.interp(t, c, Q[:, 1])], 1), c[-1]

    def soft(Q, times):
        for _ in range(times):
            Q = np.concatenate([Q[:1], (Q[:-2] + 2 * Q[1:-1] + Q[2:]) / 4, Q[-1:]])
        return Q

    thin = max(2.0, 2 * k * float(np.median([d[c] for c in path])))  # whole thickness in pixels, roughly
    if not via and thin > 0.25 * max(r["size"]) * r["ppm"]:
        _S["notes"].append(f"photo_tube {name}: the way from start to end runs through something {thin / r['ppm'] * 1000:.0f} mm thick, probably the body. A loop needs via=[its outermost point].")
    P, ln = even(P, 160)
    P = soft(P, 25)
    n = int(np.clip(ln / (0.45 * thin), 12, 56))
    P, ln = even(P, n)
    reach = np.arange(0, 3.2 * thin + 4, 0.5)

    def cross(P):
        T = np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
        N = np.stack([-T[:, 1], T[:, 0]], 1)
        out = []
        for sg in (-1, 1):
            Q = P[:, None] + sg * N[:, None] * reach[None, :, None]
            xi, yi = Q[..., 0].astype(int), Q[..., 1].astype(int)
            in_ = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            on = np.zeros(in_.shape, bool)
            on[in_] = m[yi[in_], xi[in_]]
            off = ~on & np.concatenate([~on[:, 1:], np.ones((len(P), 1), bool)], 1)
            off[:, -1] = True
            out.append(reach[off.argmax(1)])
        return T, N, out[0], out[1]

    def good(w, ds):
        """Where it runs into something else its thickness jumps: those places do not count."""
        n = len(w)
        ok = np.ones(n, bool)
        mid = n // 4 + int(w[n // 4:n - n // 4].argmin())
        for way in (range(mid + 1, n), range(mid - 1, -1, -1)):
            last, miss = w[mid], 0
            for i in way:
                miss += 1
                if w[i] > last + 0.85 * ds * miss + 1.5 or w[i] >= 2 * reach[-1] - 1:
                    ok[i] = False
                else:
                    last, miss = w[i], 0
        return ok

    for turn in range(9):
        T, N, a, b = cross(P)
        w = a + b
        ds = ln / (n - 1)
        ok = good(w, ds)
        mv = np.where(ok, np.clip((b - a) / 2, -0.5 * thin, 0.5 * thin), 0.0)
        mv[[0, -1]] *= 1.0 if turn > 2 else 0.0
        if turn > 1:  # bends stay where the photo has them: only the correction is smoothed
            mv = np.concatenate([mv[:1], (mv[:-2] + 2 * mv[1:-1] + mv[2:]) / 4, mv[-1:]])
        P = P + N * mv[:, None]
        if turn < 2:
            P = soft(P, 2)
        P, ln = even(P, n)
    free_ = [True, True]
    for e_, i_ in ((0, 1), (-1, -2)):  # a free end reaches exactly to the outline
        t = P[e_] - P[i_]
        t /= np.linalg.norm(t) + 1e-9
        run = 0.0
        while run < 1.3 * thin:
            x_, y_ = P[e_] + t * (run + 0.5)
            if not (0 <= x_ < W and 0 <= y_ < H) or not m[int(y_), int(x_)]:
                break
            run += 0.5
        free_[e_] = run < 1.3 * thin
        if mouth is None or e_ == 0:  # or it runs into the body: a little further in, so that no gap stays
            P[e_] = P[e_] + t * (run if free_[e_] else 0.25 * thin)
    if mouth is not None:
        P[-1] = np.mean([px(q) for q in mouth], 0)
    P, ln = even(P, n)
    T, N, a, b = cross(P)
    w = a + b
    ok = good(w, ln / (n - 1))
    s = np.linspace(0, ln, n)
    for e_, at_ in ((0, s), (-1, ln - s)):  # at the very tip the width across says nothing
        if free_[e_]:
            ok &= at_ > 0.30 * thin
    if ok.sum() < 3:
        raise ValueError(f"photo_tube {name}: its edges cannot be seen on the photo between start and end. Use tube() with radii.")
    i = np.arange(n)
    w = np.interp(i, i[ok], w[ok])
    w = np.concatenate([w[:1], (w[:-2] + 2 * w[1:-1] + w[2:]) / 4, w[-1:]])
    # stations: fine enough for a smooth skin
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    fine, par = _catmull(np.column_stack([P, np.zeros(n)]), 4 * n, False)
    C, h_ = fine[:, :2], _pchip(np.arange(n), w / 2, par)
    T = np.gradient(C, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
    N = np.stack([-T[:, 1], T[:, 0]], 1)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    ln = float(s[-1])
    dirs, hu, hd = N.copy(), h_.copy(), h_.copy()
    if mouth is not None:
        q = np.array([px(v) for v in mouth], float)
        md, mh = q[1] - q[0], 0.5 * float(np.linalg.norm(q[1] - q[0]))
        md /= np.linalg.norm(md) + 1e-9
        md = md if md @ N[-1] > 0 else -md
        t = np.clip(1 - (ln - s) / max(2.2 * mh, 1.4 * thin), 0, 1) ** 1.5
        dirs = N * (1 - t)[:, None] + md[None] * t[:, None]
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        lean = np.clip((dirs * N).sum(1), 0.25, 1)
        # the slanted cuts reach to the outline as well
        far = np.arange(0, 2.4 * max(mh, thin), 0.5)
        got = []
        for sg in (-1, 1):
            Q = C[:, None] + sg * dirs[:, None] * far[None, :, None]
            xi, yi = Q[..., 0].astype(int), Q[..., 1].astype(int)
            in_ = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            on = np.zeros(in_.shape, bool)
            on[in_] = m[yi[in_], xi[in_]]
            off = ~on & np.concatenate([~on[:, 1:], np.ones((len(C), 1), bool)], 1)
            off[:, -1] = True
            got.append(far[off.argmax(1)])
        a, b = got
        use = (t > 0.02) & (t < 0.80)
        a_, b_ = np.where(use, a, h_ / lean), np.where(use, b, h_ / lean)
        last = np.where(use)[0]
        if len(last):
            i = np.arange(len(C))
            tail = i > last[-1]
            f_ = (i[tail] - last[-1]) / max(1, len(C) - 1 - last[-1])
            a_[tail], b_[tail] = a_[last[-1]] * (1 - f_) + mh * f_, b_[last[-1]] * (1 - f_) + mh * f_
        k_ = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
        k_ /= k_.sum()
        sm = lambda v: np.convolve(np.concatenate([np.full(6, v[0]), v, np.full(6, v[-1])]), k_, "valid")
        a_, b_ = sm(a_), sm(b_)
        C, hu = C + dirs * ((b_ - a_) / 2)[:, None], (a_ + b_) / 2
        hd = hu * lean
        C[-1] = q.mean(0)
    ppm = r["ppm"]
    mid = float(np.median(hd))
    Rd = hd / ppm if thick is None else 0.5 * float(thick) * np.clip(hd / mid, 0.35, 1.0)
    Ru = hu / ppm
    dep = 3 - r["ax"] - r["up"]
    dv = np.zeros(3)
    dv[dep] = 1.0
    th = np.linspace(0, 2 * math.pi, int(sides), endpoint=False)

    def ring(c, d, ru, rd):
        o_ = np.array(_to_model(r, *_metric(r, [c])[0], y))
        x_ = np.array(_to_model(r, *_metric(r, [c + d * 10])[0], y)) - o_
        x_ /= np.linalg.norm(x_) + 1e-12
        return o_ + np.outer(np.cos(th), x_) * ru + np.outer(np.sin(th), dv) * rd

    rows = [ring(c, d, u, v) for c, d, u, v in zip(C, dirs, Ru, Rd)]
    if cap == "round":  # the closed ends close in a half circle
        for e_ in (0, -1):
            if free_[e_] and not (mouth is not None and e_ == -1):
                at_ = s if e_ == 0 else ln - s
                rr = float(h_[e_])
                f_ = np.sqrt(np.clip(1 - np.clip(1 - at_ / rr, 0, 1) ** 2, 0.0025, 1))
                rows = [c.mean(0) + (c - c.mean(0)) * f for c, f in zip(rows, f_)]
    o = skin(name, [[tuple(p) for p in c] for c in rows], mat, angle=60)
    if mouth is not None:
        wl = float(wall) or max(0.05 * mh / ppm, 0.6 / ppm)
        j = int(np.searchsorted(s, ln - max(3.2 * mh, 2.5 * thin)))
        inner = [c.mean(0) + (c - c.mean(0)) * np.maximum(0.3, 1 - wl / np.maximum(np.linalg.norm(c - c.mean(0), axis=1), 1e-9))[:, None] for c in rows[max(0, j):]]
        t = np.array(_to_model(r, *_metric(r, [C[-1] + T[-1] * 10])[0], y)) - np.array(_to_model(r, *_metric(r, [C[-1]])[0], y))
        inner.append(inner[-1] + t / (np.linalg.norm(t) + 1e-12) * 0.8 * mh / ppm)
        c = skin(name + "_Inside", [[tuple(p) for p in q] for q in inner], inside or mat, angle=60)
        cut(o, c)
    R = np.minimum(Ru, Rd) if thick is None else Ru
    o["mk_measured"] = f"length {ln / ppm:.4f}, thickness {2000 * float(R.min()):.1f} to {2000 * float(R.max()):.1f} mm, half way {2000 * float(R[len(R) // 2]):.1f} mm"
    return o


def _thin_lines(r, thin, host, size):
    """Strings, wires, cables, rails in front of a part that takes its colours from the photo: where does the photo show them?
    thin = [(name, points as (across, up), front of each point)]. Returns [{i, u, c, h}] = the line in model metres, h = half width, and notes."""
    rows, notes = [], []
    for nm, Q, fr in thin:
        i = int(np.ptp(Q[:, 1]) >= np.ptp(Q[:, 0]))  # 1 = runs upwards
        u0, u1 = float(Q[:, i].min()), float(Q[:, i].max())
        n = int(np.clip((u1 - u0) / (0.006 * size), 12, 90))
        k = np.clip(((Q[:, i] - u0) / (u1 - u0) * n).astype(int), 0, n - 1)
        have = [j for j in range(n) if (k == j).any()]
        if len(have) < 2:
            continue
        c = np.array([(Q[k == j, 1 - i].min() + Q[k == j, 1 - i].max()) / 2 for j in have])
        w = float(np.median([np.ptp(Q[k == j, 1 - i]) for j in have]))
        f = np.array([fr[k == j].max() for j in have])
        if not 0 < w < 0.014 * size or u1 - u0 < 12 * w:
            continue
        us = np.array([Q[k == j, i].mean() for j in have])
        U = u0 + (np.arange(n) + 0.5) / n * (u1 - u0)
        rows.append([nm, i, U, np.interp(U, us, c), w, np.interp(U, us, f)])
    out = []
    for nm, i, U, C, w, F in rows:
        ok = np.array([any(a[i] < u < b[i] and a[1 - i] < c < b[1 - i] and f > (f1 + f0) / 2 for a, b, f1, f0 in host) for u, c, f in zip(U, C, F)])
        if ok.sum() < 6:
            continue
        s = 0.013 * size  # how far beside the model the line may lie in the photo
        for q in rows:
            if q[0] != nm and q[1] == i:
                d = np.abs(np.interp(U, q[2], q[3], left=9e9, right=9e9) - C)
                s = min(s, max(0.8 * w, 0.45 * float(np.median(d[ok])))) if np.median(d[ok]) > 0.5 * w else s
        ppm = r["ppm"]
        hw = max(1.0, 0.5 * w * ppm)
        nd = int(np.clip(s * ppm, 6, 60))
        off = np.linspace(-s, s, 2 * nd + 1)
        step = 2 * s / (2 * nd)
        pad = int(math.ceil(3.2 * hw / (step * ppm)))
        wide = np.arange(-nd - pad, nd + pad + 1) * step
        sub = np.linspace(-0.4, 0.4, 5) * (U[1] - U[0])
        X = (C[:, None, None] + wide[None, :, None]) + np.zeros((1, 1, 5))
        Y = U[:, None, None] + sub[None, None, :] + np.zeros((1, len(wide), 1))
        a_, b_ = (X, Y) if i else (Y, X)
        px = r["box"][0] + (a_ - r["left"]) * r["sg"] * ppm
        py = r["box"][3] - (b_ - r["bottom"]) * ppm
        V = _sample(r["a"][..., :3], px, py).mean(2)  # bin, offset, colour
        S = np.concatenate([np.zeros((len(U), 1, 3)), np.cumsum(V, 1)], 1)
        g = max(1, int(round(hw / (step * ppm))))
        j = np.arange(2 * nd + 1) + pad
        box_ = lambda lo_, hi_: (S[:, np.clip(j + hi_ + 1, 0, S.shape[1] - 1)] - S[:, np.clip(j + lo_, 0, S.shape[1] - 1)]) / (hi_ - lo_ + 1)
        m_ = box_(-max(0, g // 2), max(0, g // 2))
        l_, h_ = m_ - box_(-3 * g, -2 * g), m_ - box_(2 * g, 3 * g)
        R = np.minimum(np.linalg.norm(l_, axis=2), np.linalg.norm(h_, axis=2)) * ((l_ * h_).sum(2) > 0)
        R[~ok] = 0
        jump = (off[:, None] - off[None, :]) / (0.12 * (U[1] - U[0]))
        cost, back = R[0] - 0.02 * np.abs(off) / s, []
        for q in range(1, len(U)):  # best continuous track through all bins
            t = cost[None, :] - 0.02 * jump ** 2
            back.append(t.argmax(1))
            cost = t.max(1) + R[q] - 0.02 * np.abs(off) / s
        p = [int(cost.argmax())]
        for b in back[::-1]:
            p.append(int(b[p[-1]]))
        p = np.array(p[::-1])
        got = R[np.arange(len(U)), p][ok]
        if float(np.median(got)) < 0.05 or float(np.median(got)) < 2.2 * float(np.median(R[ok])):
            continue
        seen = C + off[p]
        e = np.where(ok)[0]
        out.append(dict(i=i, u=[round(float(q), 5) for q in U[e[0]:e[-1] + 1]], c=[round(float(q), 5) for q in seen[e[0]:e[-1] + 1]], h=float(0.8 * w + 1.5 / ppm)))
        far = np.abs(off[p])[ok]
        if float(np.percentile(far, 80)) > max(0.004 * size, 1.2 * w):
            z = e[np.linspace(0, len(e) - 1, 4).astype(int)]
            notes.append(f"{nm} runs up to {1000 * far.max():.0f} mm beside the thin line that the photo shows there. In the photo it goes through (across, up): " + ", ".join(f"({seen[q]:.4f}, {U[q]:.4f})" if i else f"({U[q]:.4f}, {seen[q]:.4f})" for q in z) + ".")
    return out, notes


def _erase_lines(a, m, r, x0, y0, lines):
    """Paints thin lines out of a linear photo: the colours of both sides grow over them."""
    for q in lines:
        u, c = np.array(q["u"]), np.array(q["c"])
        px = r["box"][0] + ((c if q["i"] else u) - r["left"]) * r["sg"] * r["ppm"] - x0
        py = r["box"][3] - ((u if q["i"] else c) - r["bottom"]) * r["ppm"] - y0
        A, M = (a, m) if q["i"] else (a.transpose(1, 0, 2), m.T)
        along, over = (py, px) if q["i"] else (px, py)
        o = np.argsort(along)
        along, over = along[o], over[o]
        H, st = q["h"] * r["ppm"], abs(float(along[1] - along[0])) / 2
        for y in range(max(0, int(along[0] - st)), min(A.shape[0], int(along[-1] + st) + 1)):
            x = float(np.interp(y, along, over))
            k = np.arange(max(0, math.ceil(x - H)), min(A.shape[1] - 1, math.floor(x + H)) + 1)
            if not len(k):
                continue
            t = (k - (x - H)) / (2 * H)
            t = np.clip(t * t * (3 - 2 * t), 0, 1)
            l, g = np.round(2 * (x - H) - k).astype(int), np.round(2 * (x + H) - k).astype(int)
            wl = (1 - t) * ((l >= 0) & M[y, np.clip(l, 0, A.shape[1] - 1)]) + 1e-6
            wg = t * ((g < A.shape[1]) & M[y, np.clip(g, 0, A.shape[1] - 1)]) + 1e-6
            v = (A[y, np.clip(l, 0, A.shape[1] - 1)] * wl[:, None] + A[y, np.clip(g, 0, A.shape[1] - 1)] * wg[:, None]) / (wl + wg)[:, None]
            keep = (wl + wg) > 1e-3
            A[y, k[keep]] = v[keep]


def photo_holes(left, bottom, right, top, n=1, light=False, grow=0.0):
    """The n largest openings the main photo shows inside this box, MEASURED: sound holes, vents, slots, windows, keyholes, cut-outs of any shape. Needs reference(...).
    Box in model metres off the grid, a little larger than the opening. Returns a list of outlines in model metres for plate(holes=...), or for cut() with a plate as cutter:
    HOLES = photo_holes(LEFT, BOTTOM, RIGHT, TOP); plate("NAME_Front", OUTLINE, DEPTH, AT, "SURFACE", plane="XZ", holes=HOLES).
    light=True = the opening is lighter than the surface round it. grow = metres larger all round."""
    r = _S["ref"]
    if not r:
        raise ValueError("photo_holes: call reference(...) first")
    X, Y = _metric_px(r, (min(left, right), min(bottom, top)), (max(left, right), max(bottom, top)))
    (x0, x1), (y0, y1) = sorted(X), sorted(Y)
    h_, w_ = r["a"].shape[:2]
    x0, x1, y0, y1 = max(0, int(x0)), min(w_, int(math.ceil(x1))), max(0, int(y0)), min(h_, int(math.ceil(y1)))
    if x1 - x0 < 12 or y1 - y0 < 12:
        raise ValueError(f"photo_holes: this box is only {x1 - x0} x {y1 - y0} pixels of the photo. Give (left, bottom, right, top) in metres as on the grid.")
    k = max(1, int(math.ceil(500 / max(x1 - x0, y1 - y0))))  # fine steps, so that the edge runs between the pixels
    gx, gy = np.meshgrid(x0 + (np.arange((x1 - x0 - 1) * k) + 0.5) / k, y0 + (np.arange((y1 - y0 - 1) * k) + 0.5) / k)
    L = _sample(r["a"][..., :3], gx, gy) @ np.array((0.3, 0.6, 0.1))
    L = _blur(L.astype(np.float32), 0.7 * k)
    if light:
        L = 1 - L
    lo_, mid = float(np.percentile(L, 1.5)), float(np.percentile(L, 75))
    G = np.hypot(np.gradient(L, axis=1), np.gradient(L, axis=0))
    best = (-1, None)
    for t in np.linspace(lo_ + 0.15 * (mid - lo_), lo_ + 0.7 * (mid - lo_), 12):  # the level at which the edge is sharpest all round
        m = L < t
        rim = m ^ _grow(m, -1)
        if rim.sum() > 20 and m.mean() < 0.8:
            g = float(np.mean(G[rim]))
            if g > best[0]:
                best = (g, t)
    if best[1] is None or mid - lo_ < 0.05:
        raise ValueError("photo_holes: no opening stands out in this box. Look at the grid and take a box that holds the opening and a little of the surface round it.")
    m = L < best[1]
    m = _grow(_grow(m, max(1, k // 2)), -max(1, k // 2))
    H, W = m.shape
    m[[0, -1]] = m[:, [0, -1]] = False
    todo, out = m.copy(), []
    seeds = []
    while todo.any() and len(seeds) < 60:
        j, i = np.unravel_index(int(np.argmax(todo)), todo.shape)
        part = np.zeros_like(m)
        stack = [(int(j), int(i))]
        todo[j, i] = False
        while stack:  # fill row by row
            j, i = stack.pop()
            a = b = i
            while a > 0 and m[j, a - 1] and not part[j, a - 1]:
                a -= 1
            while b < W - 1 and m[j, b + 1] and not part[j, b + 1]:
                b += 1
            part[j, a:b + 1] = True
            todo[j, a:b + 1] = False
            for q in (j - 1, j + 1):
                if 0 <= q < H:
                    row = m[q, a:b + 1] & ~part[q, a:b + 1]
                    e = np.flatnonzero(row & ~np.concatenate([[False], row[:-1]]))
                    stack += [(q, a + int(c)) for c in e]
        seeds.append((int(part.sum()), part))
    seeds = sorted(seeds, key=lambda q: -q[0])[:int(n)]
    step = 1 / k / r["ppm"]
    for size_, part in seeds:
        if size_ < 25 * k:
            continue
        g = int(round(grow / step))
        if g:
            part = _grow(part, g)
        cut_off = part[1].any() or part[-2].any() or part[:, 1].any() or part[:, -2].any()
        q = np.pad(part, 1)
        j, i = np.unravel_index(int(np.argmax(q)), q.shape)
        turn = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
        path, at, d = [(j, i)], (int(j), int(i)), 7
        for _ in range(8 * int(q.sum()) + 8):  # walk round the edge
            for s in range(8):
                e = (d + 6 + s) % 8
                p = (at[0] + turn[e][0], at[1] + turn[e][1])
                if q[p]:
                    at, d = p, e
                    break
            else:
                break
            if at == path[0] and len(path) > 2:
                break
            path.append(at)
        P = np.array(path, float)[:, ::-1] - 1
        for _ in range(2 * k):
            P = (np.roll(P, 1, 0) + 2 * P + np.roll(P, -1, 0)) / 4
        c = P.mean(0)
        px, py = x0 + (P[:, 0] + 0.5) / k, y0 + (P[:, 1] + 0.5) / k
        M = np.stack([(px - r["box"][0]) / r["ppm"] * r["sg"] + r["left"], (r["box"][3] - py) / r["ppm"] + r["bottom"]], 1)
        far = int(np.argmax(np.linalg.norm(M - M[0], axis=1)))
        M = np.concatenate([_simplify(M[:far + 1], 0.35 / r["ppm"])[:-1], _simplify(np.concatenate([M[far:], M[:1]]), 0.35 / r["ppm"])[:-1]])
        out.append([(float(a), float(b)) for a, b in M])
        if cut_off:
            _S["notes"].append(f"photo_holes: the opening at ({M[:, 0].mean():.3f}, {M[:, 1].mean():.3f}) reaches over the edge of the box and is cut off there. Take a larger box.")
    if len(out) < n:
        _S["notes"].append(f"photo_holes: only {len(out)} of {n} openings found in this box.")
    if not out:
        raise ValueError("photo_holes: nothing large enough found in this box.")
    return out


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


def _close_hole(a, m, box, detail=None, dark=False):
    """Fills an oval hole in a linear picture: colours grow in from the rim on every side, fine structure comes from a piece of the surroundings."""
    i0, i1, j0, j1 = box
    pw, ph = int(0.3 * (i1 - i0)) + 3, int(0.3 * (j1 - j0)) + 3
    I0, I1, J0, J1 = max(0, i0 - pw), min(m.shape[1], i1 + pw), max(0, j0 - ph), min(m.shape[0], j1 + ph)
    A, ok = a[J0:J1, I0:I1], m[J0:J1, I0:I1]
    yy, xx = np.mgrid[J0:J1, I0:I1]
    e = ((xx - (i0 + i1) / 2) / ((i1 - i0) / 2)) ** 2 + ((yy - (j0 + j1) / 2) / ((j1 - j0) / 2)) ** 2
    k = max(1, max(A.shape[:2]) // 64)
    if min(A.shape[:2]) < 3 * k:
        return
    rim = ok & (e >= 1)
    if dark and rim.any():  # what is left of a dark nose does not belong to the muzzle around it
        g_ = _blur(A.mean(2).astype(np.float32), 1.5)
        rim &= g_ > 0.45 * float(np.percentile(g_[rim], 70))
    w = rim.astype(np.float32)
    n = _shrink(w, k)
    c = _shrink(A * w[..., None], k) / np.maximum(n, 1e-6)[..., None]
    known = n > 0.25
    if known.sum() < 12:
        return
    v = np.where(known[..., None], c, c[known].mean(0))
    for _ in range(900):
        q = np.pad(v, ((1, 1), (1, 1), (0, 0)), mode="edge")
        v = np.where(known[..., None], c, (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:]) / 4)
    Y, X = np.meshgrid(((np.arange(A.shape[0]) + 0.5) / k - 0.5).clip(0, v.shape[0] - 1), ((np.arange(A.shape[1]) + 0.5) / k - 0.5).clip(0, v.shape[1] - 1), indexing="ij")
    f = _sample(np.pad(v, ((0, 1), (0, 1), (0, 0)), mode="edge"), X, Y)
    if detail is not None:  # hair structure without its own colour
        g = detail.mean(2)
        lo = _blur(g.astype(np.float32), max(1.0, 0.06 * max(g.shape)))
        d = np.ones(A.shape[:2], np.float32)
        d[j0 - J0:j0 - J0 + g.shape[0], i0 - I0:i0 - I0 + g.shape[1]] = np.clip(g / np.maximum(lo, 1e-4), 0.55, 1.7)
        f = f * d[..., None]
    t = (np.clip((1.0 - e) / 0.3, 0, 1) * ok)[..., None]
    a[J0:J1, I0:I1] = (A * (1 - t) + f * t).astype(np.float32)


def _photo_image(r, warm=False):
    """The reference photo as a colour map: background replaced by the nearest object colours, broad light and shadow evened out.
    warm = 1, 2: without the blue of shade and the green of grass (coats, skin, leather). 3 = only how much lighter or darker each spot is (0.5 = as the material), for shiny metal."""
    nm_ = f"mk_photo_w{int(warm)}" if warm else "mk_photo"
    im = bpy.data.images.get(nm_)
    gone = r.get("hide_eyes", []) + (r.get("hide", []) if warm != 2 else r.get("hide_nose", []))
    lines_ = r.get("hide_lines", []) if warm != 2 else []
    key = r["image"] + json.dumps([[round(c, 4) for c in q] for q in gone]) + json.dumps(lines_)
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
    _erase_lines(a, m, r, x0, y0, lines_)
    busy = np.zeros(m.shape, bool)
    for i0, i1, j0, j1 in hide_:
        busy[j0:max(j0, j1), i0:max(i0, i1)] = True
    for nth_, (i0, i1, j0, j1) in enumerate(hide_):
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
            if warm == 2 or nth_ < len(r.get("hide_eyes", [])):
                _close_hole(a, m, (i0, i1, j0, j1), best[1], dark=nth_ >= len(r.get("hide_eyes", [])))
            elif best[1] is not None:
                t_ = (np.clip((1.0 - e_) / 0.55, 0, 1) * need_)[..., None].astype(np.float32)
                a[j0:j1, i0:i1] = a[j0:j1, i0:i1] * (1 - t_) + best[1] * t_
            else:
                m[j0:j1, i0:i1] &= e_ > 1
    k = max(1, math.ceil(max(a.shape[:2]) / 2400))
    a, m = a[::k, ::k], m[::k, ::k].astype(np.float32)
    if warm == 2 and min(m.shape) > 80:
        s_ = max(1.0, 0.005 * max(m.shape))
        w_ = _blur(m, s_) + 1e-4
        q_ = [_blur(a[..., c_] * m, s_) / w_ + 0.0015 for c_ in range(3)]
        green = (q_[1] > 0.90 * q_[0]) & (q_[2] < 0.68 * q_[1]) & (m > 0.5)
        if 0.002 < green.sum() / max(1.0, float(m.sum())) < 0.35:
            m *= ~_grow(green, max(1, int(s_)))
    if warm == 2 and min(m.shape) > 80 and not os.environ.get("MK_RIM"):
        n_ = max(m.shape)
        q_ = max(1, n_ // 500)
        L_ = _shrink((a @ np.array((0.3, 0.6, 0.1), np.float32)) * m, q_).astype(np.float32)
        w_ = _shrink(m, q_).astype(np.float32)
        inn = _grow(w_ > 0.5, -max(2, int(0.035 * n_ / q_))).astype(np.float32)
        if inn.sum() > 200:
            soft_ = _blur(L_, 1.2) / np.maximum(_blur(w_, 1.2), 1e-3)
            base = _spread(soft_, inn, [0.008 * n_ / q_ * 2 ** j_ for j_ in range(5)])
            r_ = max(2, int(0.011 * n_ / q_))
            wide_ = _grow(_grow((soft_ > 0.30) & (w_ > 0.5), -r_), r_ + 2)  # a glowing rim is thin, a white belly is not
            rim_ = (inn < 0.5) & (w_ > 0.02) & (base > 1e-4) & (soft_ > 0.34) & (soft_ > 1.9 * base) & ~wide_
            if rim_.any():
                rim_ = np.repeat(np.repeat(_grow(rim_, 2), q_, 0), q_, 1)
                m[:rim_.shape[0], :rim_.shape[1]] *= ~rim_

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
    cur0 = cur
    if warm == 3:  # broad reflections softly, stains and scratches fully
        L_ = (cur @ np.array((0.3, 0.6, 0.1), np.float32)).astype(np.float32)
        q = L_[:L_.shape[0] // 4 * 4, :L_.shape[1] // 4 * 4].reshape(L_.shape[0] // 4, 4, L_.shape[1] // 4, 4).mean((1, 3))
        lo_ = np.maximum(up(_blur(q, 0.0035 * max(L_.shape))[..., None], L_.shape)[..., 0], 1e-4)
        med_ = float(np.median(lo_[m > 0]))
        cur = np.repeat((0.5 * np.clip((lo_ / med_) ** 0.70, 0.45, 1.55) * np.clip(L_ / lo_, 0.45, 1.30))[..., None], 3, 2).astype(np.float32)
    elif warm:  # red >= green >= blue, same brightness
        w_ = np.array((0.3, 0.6, 0.1), np.float32)
        q = cur.copy()
        q[..., 1] = np.minimum(q[..., 1], q[..., 0])
        q[..., 2] = np.minimum(q[..., 2], q[..., 1])
        if warm == 2:  # hair: between orange and cream, neither pink nor yellow-green
            lim_ = np.interp(cur @ w_, (0.015, 0.11), (0.46, 0.60)).astype(np.float32) if not os.environ.get("MK_OLIVE") else 0.60
            q[..., 1] = np.minimum(q[..., 1], q[..., 2] + lim_ * (q[..., 0] - q[..., 2]))
            q[..., 2] = np.clip((q[..., 1] - 0.33 * q[..., 0]) / 0.67, 0.75 * q[..., 2], q[..., 2])
            if not os.environ.get("MK_OLIVE"):  # grass and leaves shine onto the edge of a coat: nothing there is more colourful than the coat itself
                full_ = (q[..., 0] - q[..., 2]) / np.maximum(q[..., 0], 1e-4)
                far_ = _grow(m > 0.5, -max(3, int(0.03 * max(m.shape))))
                if far_.sum() > 0.10 * float((m > 0.5).sum()):
                    a_, b_ = np.percentile(full_[far_], (82, 97))
                    lim_ = np.where(far_, b_ * 1.03, a_ * 1.03)
                    lim_ = _blur(lim_.astype(np.float32), 0.008 * max(m.shape))
                    full_ = np.minimum(full_, lim_)
                    k_ = (q[..., 1] - q[..., 2]) / np.maximum(q[..., 0] - q[..., 2], 1e-5)
                    q[..., 2] = q[..., 0] * (1 - full_)
                    q[..., 1] = q[..., 2] + k_ * (q[..., 0] - q[..., 2])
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
    q = cur0[:h // n_ * n_, :w // n_ * n_].reshape(h // n_, n_, w // n_, n_, 3).mean((1, 3)) if warm == 3 else cur[:h // n_ * n_, :w // n_ * n_].reshape(h // n_, n_, w // n_, n_, 3).mean((1, 3))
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


def _misfit_rule(a, c):
    """Which photo colours cannot belong to this material: ("warm" | "cold" | "lum", from, to) or None. warm = red/green must be above, cold = below, lum = brightness below."""
    if a.get("hair") or a.get("soft", 0) >= 0.1 or a.get("clear", 0) > 0.3:
        return None
    rg, lum = (c[0] + 0.006) / (c[1] + 0.006), 0.3 * c[0] + 0.6 * c[1] + 0.1 * c[2]
    if a.get("metal", 0) > 0.5:  # grey metal does not turn brown
        if rg > 1.6:
            return None
        hi = max(1.75, 1.5 * (c[0] + 0.01) / (c[1] + 0.01))
        return ("cold", hi, 1.25 * hi)
    if 1.45 < rg < 4.5 and c[2] < c[1] and a.get("rough", 0.5) >= 0.25 and a.get("lacquer", 0) < 0.3:  # brown is nowhere grey
        return ("warm", 1.10, 1.30)
    if lum < 0.05 and a.get("rough", 0.5) >= 0.4 and a.get("lacquer", 0) < 0.3:  # dark and dull is nowhere bright
        return ("lum", 0.15, 0.32)
    return None



def _misplaced(r, most=7, cam=None, path=None):
    """Compares the visible edges of every part with the edges in the photo and says how far a part has to move to lie on them. cam = an angle() photo instead of the main photo."""
    if cam:
        a_, m_, k_ = _angle_photo(cam)
        if m_ is None:
            return []
        ys, xs = np.where(m_.any(1))[0], np.where(m_.any(0))[0]
        r = dict(a=a_, mask=m_, ppm=1.0, box=(int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1), left=0.0, bottom=0.0, sg=1.0, ax=0, up=2, view="front", down=0, size=(float(xs[-1] + 1 - xs[0]), float(ys[-1] + 1 - ys[0])))
        C_, R_, f_ = Vector(cam["C"].tolist()), cam["R"], cam["f"] / k_
        cx_, cy_ = cam["w"] / 2 / k_, cam["h"] / 2 / k_
    if r["mask"] is None or r.get("bad") or r["down"]:
        return []
    ax, up, sg = r["ax"], r["up"], r["sg"]
    dep = 3 - ax - up
    near = {"front": -1.0, "back": 1.0, "right": 1.0, "left": -1.0, "top": 1.0}[r["view"]]
    W, H = r["size"][:2]
    size = max(W, H)
    st = size / 320
    nu, nv = int(W / st) + 1, int(H / st) + 1
    dg, sc = bpy.context.evaluated_depsgraph_get(), bpy.context.scene
    dg.update()
    who, dist, names, spots = np.full((nv, nu), -1, int), np.full((nv, nu), 1e9), {}, {}
    fwd = Vector((0.0, 0.0, 0.0))
    fwd[dep] = -near
    far = near * 8 * size
    for j in range(nv):
        for i in range(nu):
            p = Vector((0.0, 0.0, 0.0))
            p[ax], p[up], p[dep] = r["left"] + sg * (i + 0.5) * st, r["bottom"] + (j + 0.5) * st, far
            if cam:
                p = C_.copy()
                fwd = Vector((R_ @ np.array([(r["box"][0] + (i + 0.5) * st - cx_) / f_, -(r["box"][3] - (j + 0.5) * st - cy_) / f_, -1.0])).tolist()).normalized()
            for _ in range(5):
                hit, loc, _n, _k, ob, _m = sc.ray_cast(dg, p, fwd)
                if not hit or not (ob.get("mk_studio") or ob.hide_render):
                    break
                p = loc + fwd * 1e-5 * (1.0 if cam else size)
            if hit:
                who[j, i] = names.setdefault(ob.name, len(names))
                dist[j, i] = (loc - C_).length if cam else abs(loc[dep] - far)
                if cam:
                    q_ = spots.setdefault(ob.name, [0, np.zeros(3), np.zeros(3)])
                    q_[0] += 1
                    q_[1] += np.array(loc)
                    q_[2] += np.abs(np.array(_n))
    # the photo on the same grid, twice as fine: how strongly does its colour change, and in which direction?
    q = 2
    uu, vv = (np.arange(nu * q) + 0.5) / q * st * r["ppm"] + r["box"][0], r["box"][3] - (np.arange(nv * q) + 0.5) / q * st * r["ppm"]
    X, Y = np.meshgrid(uu, vv)
    k = max(1, int(st * r["ppm"] / q))
    small = _shrink(r["a"], k) if k > 1 else r["a"]
    img = _sample(small, X / k - 0.5 + 0.5 / k, Y / k - 0.5 + 0.5 / k).astype(np.float32)
    img = np.stack([_blur(img[..., c], 1.3) for c in range(3)], 2)
    gy, gx = np.gradient(img, axis=(0, 1))
    in_ = _sample(_shrink(r["mask"].astype(np.float32), k) if k > 1 else r["mask"].astype(np.float32), X / k, Y / k, 0.0) > 0.5
    cap = float(np.percentile(np.linalg.norm(np.hypot(gx, gy), axis=2)[in_], 93)) + 1e-6
    out = []
    for nm, n in names.items():
        o = bpy.data.objects.get(nm)
        if o is None or o.get("mk_ctx") or o.get("mk_fur") or o.get("mk_headof") or o.get("mk_face"):
            continue
        m = who == n
        ys, xs = np.where(m)
        if len(xs) < 40 or m.sum() > 0.30 * (who >= 0).sum() or cam and max(np.ptp(xs), np.ptp(ys)) > 0.36 * max(nu, nv):
            continue
        E, rim_ = [], 0  # edges where this part ends in front of something farther away
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = np.clip(xs + dx, 0, nu - 1), np.clip(ys + dy, 0, nv - 1)
            ok = (who[b, a] != n) & (dist[b, a] > dist[ys, xs] - 1e-6) & (who[b, a] >= 0)
            rim_ += int((who[b, a] != n).sum())
            E += [((x + 0.5 + 0.5 * dx) * q - 0.5, (y + 0.5 + 0.5 * dy) * q - 0.5, dx, dy) for x, y in zip(xs[ok], ys[ok])]
        if len(E) < max(24, 0.4 * rim_):  # mostly against the background: that is the job of the outline
            continue
        E = np.array(E, float)
        P, N = E[:, :2], E[:, 2:]
        # direction of the edge, smoothed over its neighbours
        D = np.linalg.norm(P[:, None] - P[None], axis=2) if len(P) < 1500 else None
        if D is None:
            keep = np.random.default_rng(0).permutation(len(P))[:1500]
            P, N = P[keep], N[keep]
            D = np.linalg.norm(P[:, None] - P[None], axis=2)
        w = np.exp(-(D / (3.0 * q)) ** 2)
        N = w @ N
        N /= np.linalg.norm(N, axis=1)[:, None] + 1e-9
        ext = min(np.ptp(xs), np.ptp(ys)) + 1
        R = int(min(0.075 * size / st, 0.8 * ext, 26) * q)
        if R < 4:
            continue
        S = np.arange(-R, R + 1)
        A = np.empty((len(S), len(S)), np.float32)
        for a_, sy in enumerate(S):
            for b_, sx in enumerate(S):
                x, y = np.round(P[:, 0] + sx).astype(int), np.round(P[:, 1] + sy).astype(int)
                ok = (x >= 0) & (x < nu * q) & (y >= 0) & (y < nv * q)
                if ok.mean() < 0.9:
                    A[a_, b_] = 0
                    continue
                g = np.abs(gx[y[ok], x[ok]] * N[ok, :1] + gy[y[ok], x[ok]] * N[ok, 1:])
                A[a_, b_] = float(np.minimum(np.linalg.norm(g, axis=1), cap).mean()) / cap
        A = _blur(A, 0.8)
        rad = np.hypot(*np.meshgrid(S, S))
        A2 = A * (1 - 0.12 * (rad / R) ** 2)  # nearer is likelier
        i_, j_ = np.unravel_index(int(A2.argmax()), A2.shape)
        best, here = float(A[i_, j_]), float(A[R - 1:R + 2, R - 1:R + 2].max())
        other = A2[np.hypot(S[:, None] - S[i_], S[None] - S[j_]) > 0.45 * R]
        dx, dy = S[j_] * st / q * sg, S[i_] * st / q
        mv = math.hypot(dx, dy)
        out.append(dict(P=P.copy(), sh=(S[j_], S[i_]), name=nm, dx=dx, dy=dy, mv=mv, best=best, here=here, other=float(other.max()) if other.size else 0.0, edge=max(abs(S[i_]), abs(S[j_])) >= R - 1, area=float(m.sum()) / max(1, (who >= 0).sum())))
    _S["shifts"] = out
    ax_, up_ = "xyz"[ax], "xyz"[up]
    if cam:
        if len(out) > 5:  # what all parts have in common is the camera, not the parts
            for key_ in ("dx", "dy"):
                c_ = float(np.median([d[key_] for d in out]))
                if abs(c_) < 0.02 * size:
                    for d in out:
                        d[key_] -= c_
            for d in out:
                d["mv"] = math.hypot(d["dx"], d["dy"])
    L = [d for d in out if not d["edge"] and d["mv"] > max((0.018 if cam else 0.010) * size, 2.0 * st) and d["best"] > (1.5 if cam else 1.35) * d["here"] and d["best"] > 1.10 * d["other"] and d["best"] > 0.30]
    L.sort(key=lambda d: -d["area"] ** 0.5 * d["mv"])
    say, drawn = [], []
    for d in L[:most]:
        if cam:  # turn the way in the picture into a way along the side the part lies on
            n_, c_, q_ = spots[d["name"]]
            c_ = c_ / n_
            A = [i_ for i_ in range(3) if i_ != int(np.argmax(q_))]
            h_ = 0.01 * float(np.linalg.norm(c_ - np.array(C_)))
            o_ = _to_photo(cam, c_[None])[0][0]
            J = np.stack([(_to_photo(cam, (c_ + h_ * np.eye(3)[i_])[None])[0][0] - o_) / h_ / k_ for i_ in A], 1)
            if abs(np.linalg.det(J)) < 0.05 * float(np.linalg.norm(J[:, 0]) * np.linalg.norm(J[:, 1])):
                continue
            w_ = np.linalg.solve(J, np.array([d["dx"], -d["dy"]]))
            if np.linalg.norm(w_) > 1.7 * d["mv"] * float(np.linalg.norm(c_ - np.array(C_))) / f_:
                continue
            drawn.append(d)
            say.append(f"{d['name']}: the photo shows it " + " and ".join(f"{1000 * abs(v_):.0f} mm to {'+' if v_ > 0 else '-'}{'xyz'[i_]}" for v_, i_ in zip(w_, A) if abs(v_) > 0.25 * float(np.abs(w_).max())) + " (" + ", ".join(f"d{'xyz'[i_]}={v_:+.4f}" for v_, i_ in zip(w_, A)) + ")")
            continue
        w = [f"{1000 * abs(d['dx']):.0f} mm to {'+' if d['dx'] > 0 else '-'}{ax_}"] if abs(d["dx"]) > st else []
        w += [f"{1000 * abs(d['dy']):.0f} mm {'up' if d['dy'] > 0 else 'down'}"] if abs(d["dy"]) > st else []
        drawn.append(d)
        say.append(f"{d['name']}: the photo shows it {' and '.join(w)} (d{ax_}={d['dx']:+.4f}, d{up_}={d['dy']:+.4f})")
    if path and drawn:  # red = where the part is, green = where the photo shows it
        z = 1300 / max(nu, nv) / q
        w_, h_ = int(nu * q * z), int(nv * q * z)
        xs, ys = np.meshgrid(r["box"][0] + (np.arange(w_) + 0.5) / z / q * st * r["ppm"], r["box"][1] + (np.arange(h_) + 0.5) / z / q * st * r["ppm"])
        pic = _sample(r["a"], xs, ys).astype(np.float32)
        pic = np.repeat(pic.mean(2, keepdims=True) * 0.6 + 0.3, 3, axis=2)
        top = r["size"][1] / st * q  # rows count upwards in the grid, downwards in the picture
        for k_, d in enumerate(drawn):
            for off, col in (((0, 0), (0.95, 0.1, 0.1)), (d["sh"], (0.0, 0.75, 0.2))):
                for x, y in d["P"]:
                    a, b = int((x + off[0] + 0.5) * z), int((top - (y + off[1] + 0.5)) * z)
                    if 1 < a < w_ - 2 and 1 < b < h_ - 2:
                        pic[b - 1:b + 2, a - 1:a + 2] = col
            x, y = d["P"].mean(0)
            _label(pic, str(k_ + 1), int(np.clip(x * z, 4, w_ - 40)), int(np.clip((top - y) * z, 4, h_ - 30)))
        _write_png(path, pic)
    return [f"{k_ + 1}. {t_}" for k_, t_ in enumerate(say)]




def _photo_unused():
    """Dull parts that lie on the main photo while their material does not use it."""
    r = _S["ref"]
    if not r or r["mask"] is None or r["down"] or r.get("bad"):
        return []
    ax, up, dep = r["ax"], r["up"], 3 - r["ax"] - r["up"]
    near = {"front": -1.0, "back": 1.0, "right": 1.0, "left": -1.0, "top": 1.0}[r["view"]]
    dg, sc = bpy.context.evaluated_depsgraph_get(), bpy.context.scene
    dg.update()
    W, H = r["size"][:2]
    st, got, n_all = max(W, H) / 130, {}, 0
    fwd = Vector([0.0, 0.0, 0.0])
    fwd[dep] = -near
    lo_ = min(r["left"], r["left"] + r["sg"] * W)
    for i in range(int(W / st)):
        for j in range(int(H / st)):
            u, v = lo_ + (i + 0.5) * st, r["bottom"] + (j + 0.5) * st
            p = Vector((0.0, 0.0, 0.0))
            p[ax], p[up], p[dep] = u, v, near * 8 * max(W, H)
            for _ in range(5):
                hit, loc, _n, k, ob, _m = sc.ray_cast(dg, p, fwd)
                if not hit or not (ob.get("mk_studio") or ob.hide_render):
                    break
                p = loc + fwd * 1e-5 * max(W, H)
            x_, y_ = int(r["box"][0] + (u - r["left"]) * r["sg"] * r["ppm"]), int(r["box"][3] - (v - r["bottom"]) * r["ppm"])
            on = 0 <= y_ < r["mask"].shape[0] and 0 <= x_ < r["mask"].shape[1] and bool(r["mask"][y_, x_])
            n_all += on
            if hit and not ob.get("mk_ctx"):
                got.setdefault(ob.name, []).append(on)
    out = []
    for nm, L in sorted(got.items(), key=lambda t: -len(t[1])):
        a = _look(bpy.data.objects[nm].active_material)
        if not a or len(L) < 0.03 * max(1, n_all) or np.mean(L) < 0.93 or a.get("photo") or a.get("hair") or a.get("glow") or a.get("clear", 0) > 0.3 or a.get("lacquer", 0) > 0.5 or a.get("metal", 0) > 0.5 or a.get("rough", 0.5) < 0.33:
            continue
        nm_ = re.sub(r"_(Y|Z|D\d{4})$", "", bpy.data.objects[nm].active_material.name)
        out.append(f"{nm} lies on the photo ({100 * np.mean(L):.0f} % of it) and fills {100 * len(L) / n_all:.0f} % of the picture, but its material {nm_} does not use the photo. Add photo=0.9 to {nm_}: its real stains, colours and grain are what makes it look real.")
    return out[:3]


def _tone_parts():
    """Every hard part gets the middle tone of the photo under it for the sides the photo does not show.
    Returns parts that lie on another material of the photo."""
    r = _S["ref"]
    if not r or r["mask"] is None or r["down"]:
        return []
    todo, pics = {}, {}
    for o in _model_objects():
        A = [(json.loads(s_.material.get("mk_args", "{}")), int(s_.material.get("mk_warm") or 0)) for s_ in o.material_slots if s_.material]
        A = [q for q in A if q[0].get("photo") and not q[0].get("hair") and q[0].get("soft", 0) < 0.1 and q[0].get("color")]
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
        rule = _misfit_rule(a, tuple(c))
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
            metal = a.get("metal", 0) > 0.5
            w3 = np.array((0.3, 0.6, 0.1))
            f_ = (t + 0.003) / (c + 0.003)
            l_ = float((t @ w3 + 0.003) / (c @ w3 + 0.003))
            if w_ == 3:
                f_ = np.ones(3) * l_
            f_ = np.clip(f_ / l_, 0.4, 3.0) ** (0.3 if metal else 0.7) * np.clip(l_ * (0.80 if rule and rule[0] == "warm" else 1.0), 0.35, 1.4 if metal else 2.6)
            o["mk_tone"] = [float(x) for x in f_ - 1.0]
        n = int(bad.sum())
        if o.get("mk_ctx") or n < 14 or n < 0.12 * len(L) or any(fnmatch.fnmatchcase(o.name, q_) or o.name.startswith(q_.rstrip("*")) for q_ in (_S["spec"] or {}).get("loose") or []):
            continue
        what = {"warm": "something grey (metal, background), not this brown material", "cold": "something brown, not this grey metal", "lum": "something bright, not this dark material"}[rule[0]]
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
    size, host, small, thin = max(r["size"]), [], [], []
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
            if not A[0].get("hair") and A[0].get("soft", 0) < 0.1:
                host.append((lo, hi, front, float((P[:, dep] * near).min())))
        elif not A[0].get("glow") and A[0].get("clear", 0) <= 0.3:
            w, h = hi[ax] - lo[ax], hi[up] - lo[up]
            if 0 < max(w, h) < 0.17 * size and max(w, h) < 6 * max(min(w, h), 1e-6):
                small.append((lo, hi, front))
            elif max(w, h) > 0.06 * size:
                thin.append((o.name, P[:, [ax, up]], P[:, dep] * near))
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
    lines_, beside = _thin_lines(r, thin[:40], [(a[[ax, up]], b[[ax, up]], f1, f0) for a, b, f1, f0 in host], size) if thin and host and not os.environ.get("MK_OLDLINE") else ([], [])
    _S["notes"] += beside[:4]
    if out or eyes_ or nose_ or lines_:
        r["hide"], r["hide_eyes"], r["hide_nose"], r["hide_lines"] = out, eyes_, nose_, lines_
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
    pair=True adds the one mirrored across x=0 (body faces the front), pair="Y" across y=0 (body lies along X, seen from its side). wide=1.3 makes it 30 % wider than deep (in x)."""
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


def paw(at, length, width, to=(0, -1, 0), toes=4, height=None, up=(0, 0, 1)):
    """For body(): the shapes of a foot, paw or hand with toes: body("Leg_L", [limb(...)] + paw(...), mat, detail=width / 34).
    at = middle of the heel (or wrist) on its underside, length = heel to tip of the longest toe, width = across the toes, to = direction the toes point, up = direction of its back."""
    if isinstance(at, str):
        raise TypeError("paw() gives shapes for body(), not an object of its own: body(name, [limb(...)] + paw(at, length, width), mat)")
    f, u = Vector(_v3(to)).normalized(), Vector(_v3(up)).normalized()
    u = (u - f * u.dot(f)).normalized()
    if u.length < 0.5:
        raise ValueError("paw: to and up must not point the same way")
    s_ = (-f).cross(u)
    R_, a_, L, W = np.array(Matrix((s_, -f, u)).transposed()), Vector(_v3(at)), float(length), float(width)
    n, h = max(1, int(toes)), float(height or 0.62 * width)
    t = min(max(0.45 * L, 0.5 * W), 1.0 * W)
    b_ = min(0.95 * W, L - 0.42 * t)  # the ball of the foot ends where the toes begin

    def egg(side, ahead, z, size, blend=None):
        return dict(kind="blob", c=np.array(a_ + s_ * side + f * ahead + u * z), s=np.array(size, float) / 2, R=R_, pair=False, blend=blend, neg=False)

    out = [egg(0, (L - 0.45 * t) / 2, 0.48 * h, (0.80 * W, L - 0.45 * t, 0.95 * h), 0.28 * W), egg(0, L - 0.42 * t - 0.5 * b_, 0.52 * h, (0.98 * W, b_, 1.04 * h), 0.22 * W)]
    for k in range(n):
        d = (k - (n - 1) / 2) * W / n
        q = egg(d, L - 0.5 * t - 0.35 * abs(d), 0.42 * h, (1.24 * W / n, t, 0.74 * h), 0.06 * W)
        q["toe"] = [np.array(a_ + s_ * d + f * (L - 0.35 * abs(d) - x_ * t) + u * (z_ * h)) for x_, z_ in ((0.0, 0.42), (0.5, 0.79), (0.5, 0.05))] + [0.62 * W / n]
        out.append(q)
    return out


def claws(on, length=None, mat=None, thick=0.32, bend=0.5):
    """Claws or nails on every toe made by paw(). Call it after fit() and before fur(): claws("Leg_*", 0.006, "Claw"). They sit on the toes by themselves, also on mirrored and fitted paws.
    length = the visible part in metres, measured on the photo (left out: short). thick = width at the root as a share of the toe's width, bend = 0 straight .. 1 strongly hooked."""
    out, dg = [], bpy.context.evaluated_depsgraph_get()
    dg.update()
    objs = [o for o in _objs(on) if o.type == "MESH" and o.get("mk_toes")]
    if not objs:
        raise ValueError(f"claws: {on!r} has no toes. They come from body(name, [limb(...)] + paw(...), mat)")
    if mat is None:
        mat = "mk_claw_dark"
        if mat not in bpy.data.materials:
            globals()["mat"](mat, "#2A2420", rough=0.42)
    for o in objs:
        co, inv = np.array([tuple(o.matrix_world @ v.co) for v in o.data.vertices]), None
        for k, (tip, top, low, r_) in enumerate(json.loads(o["mk_toes"])):
            T_, A_, B_ = co[int(tip)], co[int(top)], co[int(low)]
            u = (A_ - B_) / (np.linalg.norm(A_ - B_) + 1e-12)
            f = T_ - (A_ + B_) / 2
            f = f - u * (f @ u)
            f /= np.linalg.norm(f) + 1e-12
            L_ = float(length) if length else 1.15 * r_
            w_ = min(float(thick) * r_, 0.26 * L_ + 0.10 * r_)
            S_ = T_ - f * 0.9 * r_ + u * 0.30 * r_
            P_ = [S_, T_ + u * 0.22 * r_, T_ + f * 0.55 * L_ + u * (0.16 * r_ - 0.10 * bend * L_), T_ + f * L_ + u * (0.05 * r_ - 0.55 * bend * L_)]
            if _S["spec"] and _S["spec"]["ground"]:
                P_ = [np.array((p_[0], p_[1], max(p_[2], 0.25 * w_))) for p_ in P_]
            c = tube(f"{o.name}_Claw_{k + 1}", [tuple(float(v) for v in p_) for p_ in P_], [w_ * 0.9, w_, w_ * 0.60, w_ * 0.08], mat, sides=10)
            c["mk_nofur"] = 1
            out.append(c)
    return out


def body(name, shapes, mat=None, blend=None, detail=None):
    """One smooth living body from overlapping limb(), blob() and carve() shapes that flow into each other like muscles under skin.
    blend = how far joins flow together (metres, default 5 % of the size; each shape can have its own). detail = smallest feature (default 1/170 of the size).
    Shapes are added in order. Everything that belongs to one skin goes into ONE body call."""
    todo = []
    for q in shapes:
        todo.append(q)
        if q["pair"]:
            w = dict(q)
            f_ = np.array((1.0, -1.0, 1.0) if str(q["pair"]).upper() == "Y" else (-1.0, 1.0, 1.0))
            if q["kind"] == "limb":
                w["P"] = q["P"] * (*f_, 1)
            else:
                F = np.diag(f_)
                w["c"], w["R"] = q["c"] * f_, F @ q["R"] @ F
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
    made = _finish(name, v.tolist(), np.asarray(f).tolist(), (0, 0, 0), (0, 0, 0), "origin", mat, 0, angle=180)
    toes_ = [q["toe"] for q in todo if q.get("toe")]
    if toes_:
        co = np.array([tuple(made.matrix_world @ w.co) for w in made.data.vertices])
        made["mk_toes"] = json.dumps([[int(((co - p_) ** 2).sum(1).argmin()) for p_ in t_[:3]] + [float(t_[3])] for t_ in toes_])
    return made



def _side_on(r):
    """Does the main photo show the animal from its side? Then its far side has the same coat."""
    if not r or abs(r.get("down") or 0) > 15 or r["view"] == "top":
        return False
    ax, up = r["ax"], r["up"]
    dep = 3 - ax - up
    B, plane = [], []
    for o in bpy.context.scene.objects:
        if o.type != "MESH" or o.get("mk_studio") or o.get("mk_rigid") or not any(s_.material and _look(s_.material).get("hair") for s_ in o.material_slots):
            continue
        if o.get("mk_plane"):
            plane.append(abs(np.array(list(o["mk_plane"]), float).reshape(4, 4)[dep, 0]))
        else:
            b = bounds(o)
            B.append((b["min"], b["max"]))
    if not B:
        return False
    e = np.max([q[1] for q in B], 0) - np.min([q[0] for q in B], 0)
    return bool(e[ax] > 1.3 * e[dep] and e[ax] > 0.6 * e[up] and (not plane or max(plane) > 0.6))


def _hair_flow(r):
    """Which way the hair lies on the photo: (direction to the right, direction up, how clear it is) on a coarse grid over the photo's box."""
    if "flow" in r:
        return r["flow"]
    x0, y0, x1, y1 = (int(v) for v in r["box"])
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(r["a"].shape[1], x1), min(r["a"].shape[0], y1)
    k = max(1, round(max(x1 - x0, y1 - y0) / 1500))
    a = _shrink(r["a"][y0:y1, x0:x1].astype(np.float32), k)
    m = (_shrink(r["mask"][y0:y1, x0:x1].astype(np.float32), k) > 0.9) if r["mask"] is not None else np.ones(a.shape[:2], bool)
    for _ in range(3):  # the rim of the animal is an edge, not hair
        m = _shift_sum(m) >= 9
    size = max(a.shape[:2])
    L = np.log(a @ np.array((0.3, 0.6, 0.1), np.float32) + 0.03)
    L = _blur(L, 0.8) - _blur(L, 0.006 * size)
    gy, gx = np.gradient(L)
    g = np.hypot(gx, gy)
    top = float(np.percentile(g[m], 80)) + 1e-6 if m.any() else 1.0
    f = np.minimum(1.0, top / np.maximum(g, 1e-6)) * m  # borders of markings must not outvote the strands
    gx, gy = gx * f, gy * f
    s = 0.016 * size
    xx, yy, xy = _blur(gx * gx, s), _blur(gy * gy, s), _blur(gx * gy, s)
    clear = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy + 1e-3 * top ** 2)
    t = 0.5 * np.arctan2(2 * xy, xx - yy) + math.pi / 2
    n = max(1, size // 110)
    pick = (slice(n // 2, None, n), slice(n // 2, None, n))
    r["flow"] = (np.cos(t)[pick], -np.sin(t)[pick], (clear * (_blur(m.astype(np.float32), s) > 0.5))[pick].astype(np.float32))
    return r["flow"]


def _comb_like_photo(r, root, nor, cd, hidden, strength=1.0):
    """Turns the combing of every hair into the direction the strands have on the photo at that spot. Which end is the tip is taken from comb=."""
    dx, dy, clear = _hair_flow(r)
    ax, up, sg = r["ax"], r["up"], r["sg"]
    dep, near = 3 - ax - up, {"front": -1.0, "back": 1.0, "right": 1.0, "left": -1.0}[r["view"]]
    R = r["M"][:3, :3]
    P, N, D = root @ R.T + r["M"][:3, 3], nor @ R.T, cd @ R.T
    N = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
    h, w = dx.shape
    gx, gy = (P[:, ax] - r["left"]) / (sg * r["size"][0]) * w - 0.5, (1 - (P[:, up] - r["bottom"]) / r["size"][1]) * h - 0.5
    face = N[:, dep] * near
    seen = np.clip((face - 0.15) / 0.35, 0, 1) * (1 - np.clip(hidden, 0, 1))
    if _side_on(r):
        seen = np.where(face < 0, np.clip((-face - 0.15) / 0.35, 0, 1), seen)
    ok = seen > 0
    if not ok.any():
        return cd
    # the wanted direction, averaged for every cell, tells which way along the strands is the tip
    i, j = np.clip(gx.round().astype(int), 0, w - 1), np.clip(gy.round().astype(int), 0, h - 1)
    c = j[ok] * w + i[ok]
    cx = np.bincount(c, D[ok, ax] * sg, w * h).reshape(h, w)
    cy = np.bincount(c, D[ok, up], w * h).reshape(h, w)
    have = np.bincount(c, minlength=w * h).reshape(h, w) > 0
    ln = np.hypot(cx, cy) + 1e-9
    cos = (dx * cx + dy * cy) / ln
    sign = np.where(have & (np.abs(cos) > 0.45), np.sign(cos), 0.0)
    for _ in range(w + h):  # hair lying across the wanted direction goes with its neighbours
        todo = have & (sign == 0)
        if not todo.any():
            break
        vx, vy = (sum(p_[1 + b:h + 1 + b, 1 + a_:w + 1 + a_] for a_ in (-1, 0, 1) for b in (-1, 0, 1)) for p_ in (np.pad(sign * q, 1) for q in (dx, dy)))
        q = dx * vx + dy * vy
        new = np.where(todo & (np.abs(q) > 1e-6), np.sign(q), 0.0)
        if not new.any():
            sign = np.where(todo, np.where(cos >= 0, 1.0, -1.0), sign)
            break
        sign = sign + new
    wgt = np.clip((clear - 0.10) / 0.22, 0, 1) * (sign != 0)
    den = _blur(wgt.astype(np.float32), 0.9) + 1e-6
    fx, fy = _blur((dx * sign * wgt).astype(np.float32), 0.9) / den, _blur((dy * sign * wgt).astype(np.float32), 0.9) / den
    sx, sy, sw = (_sample(q.astype(np.float32), gx, gy, 0.0) for q in (fx, fy, np.minimum(den, 1.0)))
    t = np.zeros_like(D)
    t[:, ax], t[:, up] = sx * sg, sy
    t[:, dep] = -(t * N).sum(1) / np.where(np.abs(N[:, dep]) < 0.15, 0.15 * np.where(N[:, dep] < 0, -1, 1), N[:, dep])  # lies on the skin and still looks like that from the camera
    q = np.linalg.norm(t, axis=1)
    k = (seen * sw * np.clip(q / 0.5, 0, 1) * strength)[:, None]
    base = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
    out = base * (1 - k) + t / (q[:, None] + 1e-9) * k
    return (out @ np.linalg.inv(R).T).astype(np.float32)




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


_DRAFT = (0.20, 2.0)  # share of the hairs in previews, how much thicker they are


def _thin_out(on):
    """Previews of a full build show a fifth of the hairs too: all of them would take 5 GB of graphics memory."""
    if on:
        for o in [x for x in bpy.context.scene.objects if x.get("mk_fur") and x.type == "CURVES" and not x.hide_render and len(x.data.curves) > 2000]:
            cu = o.data.copy()
            n = len(cu.curves)
            cu.remove_curves(indices=np.where(np.random.default_rng(1).random(n) > _DRAFT[0])[0].tolist())
            a = cu.attributes.get("radius")
            if a:
                q = np.empty(len(cu.points), np.float32)
                a.data.foreach_get("value", q)
                a.data.foreach_set("value", q * _DRAFT[1])
            t = bpy.data.objects.new(o.name + "__thin", cu)
            for k in ("mk", "mk_part", "mk_fur", "mk_furof", "mk_ctx"):
                if k in o:
                    t[k] = o[k]
            t["mk_thin"] = o.name
            t.matrix_world = o.matrix_world
            bpy.context.scene.collection.objects.link(t)
            o.hide_render = True
    else:
        for t in [x for x in bpy.data.objects if x.get("mk_thin")]:
            if t["mk_thin"] in bpy.data.objects:
                bpy.data.objects[t["mk_thin"]].hide_render = False
            cu = t.data
            bpy.data.objects.remove(t)
            bpy.data.hair_curves.remove(cu)


def fur(on, length=None, mat=None, comb=(0, 0.15, -1), lie=0.7, clump=0.45, mess=0.12, count=None, width=None, bare=(), avoid=(), seed=1, name=None):
    """Real hair strands on finished parts. Do this last, when the body under it is right: fur does not hide a wrong shape.
    Skins made by head() know their own hair: fur("Head_Skin"), fur("Head_Ear*") need nothing else (length = a number then scales it, 1.3 = 30 % longer).
    length = metres, or [((x,y,z), length), ...]: control points on the body, blended in between. Measure them on the photo, region by region.
    comb = direction the hair points to, or [((x,y,z), (dx,dy,dz)), ...]. lie = 0 stands up, 1 lies flat. clump = locks 0..1, mess = disorder 0..1.
    mat = a material with hair=True (default: the one on the body); its fade and photo colours are used for every strand.
    bare = [((x,y,z), radius), ...] areas without hair. avoid = parts the hair must not cover (eyes, nose, claws)."""
    objs = [o for o in _objs(on) if o.type == "MESH" and not o.get("mk_nofur")]
    own_ = [o for o in objs if o.get("mk_hair")]
    if own_ and (length is None or (not hasattr(length, "__len__") and length > 0.3)):
        k_, made = float(length or 1.0), []
        for o in own_:
            q = json.loads(o["mk_hair"])
            L_ = q["length"] * k_ if not hasattr(q["length"], "__len__") else [(p, v * k_) for p, v in q["length"]]
            _S["own_hair"] = 1
            made.append(fur(o, L_, mat, q["comb"], 0.80, min(clump, 0.35), mess, count, width, list(q["bare"]) + list(bare), avoid or [x.name for x in bpy.data.objects if x.get("mk_rigid") and "mk_root" not in x], seed))
        _S["own_hair"] = 0
        for o in own_:
            if o.get("mk_tuft"):
                made.append(_ear_tuft(o, float(o["mk_tuft"]) * min(1.3, k_)))
        rest = [o for o in objs if o not in own_]
        return made + ([fur(rest, 0.03 if length is None else length, mat, comb, lie, clump, mess, count, width, bare, avoid, seed, name)] if rest else [])
    if not _S.get("own_hair") and any(json.loads(o["mk_hair"]).get("bare") for o in own_):
        _S["notes"].append(f"fur: {own_[0].name} has its own hair, which looked better than every hand-made list so far. Use fur({own_[0].name!r}) without length, comb and bare; for longer cheeks head(..., ruff=1.5).")
    length = 0.03 if length is None else length
    if hasattr(length, "__len__"):  # (x, y, z, length) is understood too
        length = [((q[0], q[1], q[2]), q[3]) if len(q) == 4 else q for q in length]
    if comb is not None and len(comb) and hasattr(comb[0], "__len__"):
        comb = [((q[0], q[1], q[2]), tuple(q[3:])) if len(q) == 6 else q for q in comb]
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
        furry_ = sum(p_.area for x in _model_objects() if x.type == "MESH" and x not in objs and not x.get("mk_nofur") and not x.get("mk_ctx") and any(_look(s_.material).get("hair") for s_ in x.material_slots) for p_ in x.data.polygons)
        share_ = 1500000 * max(0.02, float(ar.sum()) / max(1e-9, float(ar.sum()) + furry_))
        count = int(np.clip(want_, 4000, max(24000, min(260000, share_, 2000000 - used_))))
        fat = float(np.clip(gap_ / (0.040 * mean) * math.sqrt(max(1.0, want_ / count)), 1.0, 2.2))
    count = int(min(count, 400000))
    if _S.get("draft"):  # quick builds: a fifth of the hairs, each one thicker. The final picture has them all
        count = max(1500, int(count * _DRAFT[0]))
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
    rf_ = _S["ref"]
    if rf_ and rf_["mask"] is not None and abs(rf_.get("down") or 0) <= 15 and rf_["view"] != "top" and not os.environ.get("MK_NOFLOW") and any(s_.material and _look(s_.material).get("photo") and _look(s_.material).get("hair") for o in objs for s_ in o.material_slots):
        try:
            cd = _comb_like_photo(rf_, root, nor, cd, hd[:, 0])
        except Exception as e:
            _S["notes"].append(f"fur on {objs[0].name}: the direction of the hair could not be read off the photo: {type(e).__name__}: {e}")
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
    if lie >= 0.45 and n and not os.environ.get("MK_NOHUG"):
        tree_ = BVHTree.FromPolygons(V.tolist(), F.tolist())
        cap_, push_ = ln * min(1.0, 0.27 + 1.0 * (1 - lie)) * (0.80 + 0.75 * np.random.default_rng(seed + 77).random(n) ** 3), {}  # most lie close, a few stray hairs stand off
        for j, f_ in ((K // 2, 0.80), (K - 1, 1.0)):
            pt_ = P[:, j].astype(float)
            hit_ = [tree_.find_nearest(p_) for p_ in pt_.tolist()]
            c_ = np.array([tuple(h_[0]) if h_[0] is not None else p_ for h_, p_ in zip(hit_, pt_.tolist())])
            s_ = np.array([tuple(h_[1]) if h_[0] is not None else (0, 0, 1) for h_ in hit_])
            v_ = pt_ - c_
            d_ = np.linalg.norm(v_, axis=1)
            l_ = np.maximum(f_ * cap_, 1e-6)
            to_ = np.where(d_ > 0.6 * l_, 0.6 * l_ + 0.4 * l_ * (1 - np.exp(-(d_ - 0.6 * l_) / (0.4 * l_))), d_)
            push_[j] = np.where(((v_ * s_).sum(1) > 0)[:, None], v_ / np.maximum(d_, 1e-9)[:, None] * (to_ - d_)[:, None], 0.0)
        m_, e_ = K // 2, K - 1
        for j in range(1, K):
            P[:, j] += (push_[m_] * (j / m_) ** 1.6 if j <= m_ else push_[m_] + (push_[e_] - push_[m_]) * ((j - m_) / (e_ - m_))).astype(np.float32)
    ok = np.ones(n, bool)
    there_ = []
    for q_ in ([avoid] if isinstance(avoid, (str, bpy.types.Object)) else avoid or []):
        try:
            there_ += _objs(q_)
        except KeyError:
            _S["notes"].append(f"fur(avoid=): nothing is called {q_!r}, it was skipped")
    for o in [x for x in there_ if x.type == "MESH" and x not in objs] if avoid else []:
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
    for x in [x for x in bpy.data.objects if x.type == "MESH" and x.material_slots and x.material_slots[0].material and json.loads(x.material_slots[0].material.get("mk_args", "{}")).get("eye")]:
        mw = np.array(x.matrix_world)
        r_ = 0.5 * float(np.linalg.norm(mw[:3, 0])) * x.dimensions[0] / max(1e-9, float(x.scale[0]))
        d_ = -mw[:3, 1] / np.linalg.norm(mw[:3, 1])
        q = P - mw[:3, 3]
        al = q @ d_
        hit = (al > 0.45 * r_) & (al < 7 * r_) & (np.linalg.norm(q - al[..., None] * d_, axis=2) < 0.92 * r_)
        for i in np.flatnonzero(hit.any(1) & ok):
            j = int(hit[i].argmax())
            if j < 2:
                ok[i] = False
                continue
            s_ = np.linspace(0, j - 1, K)
            P[i] = np.stack([np.interp(s_, np.arange(K), P[i, :, a_]) for a_ in range(3)], 1)
            ln[i] *= (j - 1) / (K - 1)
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
    rad = (width / 2 if width else float(np.clip(0.0040 * mean * fat, 0.00003, 0.0006))) * (_DRAFT[1] if _S.get("draft") else 1.0)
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
    ar_.update(hair=True, metal=0.0, clear=0.0, glow=0.0, swatch=None, layers=[])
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
    ar_.update(hair=True, metal=0.0, clear=0.0, glow=0.0, swatch=None, layers=[])
    c_ = np.array(_rgb(ar_.get("color") or "#CDB79A"))
    pale = 0.45 * c_ + 0.55 * np.array(_rgb("#E9DDC8"))
    ar_["color"], ar_["fade"] = _hexof(_to_srgb(pale)), None
    cu.materials.append(globals()["mat"](o.name + "_tufthair", _hair=True, **ar_))
    return h


def eye(name, r, at, look=(0, -1, 0), iris=None, pupil="round", pupil_size=0.45, iris_size=0.80, white="#E9E2D6", lid=None, open=0.62, tilt=0, pair=False, skin=None):
    """A wet, living eyeball: iris with fibres and a dark outer ring, deep pupil, mirror-like cornea, and eyelids with an almond opening.
    r = radius of the ball. look = direction it looks. pupil = "round", "oval" (upright oval), "slit" (upright slit) or "bar" (lying slit): look at the photo. iris_size 0.8 = animal (hardly any white), 0.5 = human.
    lid = material of the eyelids (dark skin), skin = material of their outer side when it differs from the wet rim (the coat). open = 0.3 sleepy .. 1 wide open. tilt = degrees, positive lifts the outer corner.
    pair=True: at is the LEFT eye (x < 0) and the right one is mirrored; names get _L and _R. In head(), _L is the eye further left in the photo."""
    if str(pair).upper() == "Y":
        raise ValueError('eye: pair="Y" only works in limb() and blob(). For a head seen from its side use head(..., turn=90), or make two eyes with their own at= and look=.')
    if pair:
        at, look = _v3(at), _v3(look)
        return [eye(name + "_L", r, (-abs(at[0]), at[1], at[2]), (-abs(look[0]), look[1], look[2]), iris, pupil, pupil_size, iris_size, white, lid, open, tilt, False, skin),
                eye(name + "_R", r, (abs(at[0]), at[1], at[2]), (abs(look[0]), look[1], look[2]), iris, pupil, pupil_size, iris_size, white, lid, open, tilt, False, skin)]
    if iris is None:
        iris = "#5A4632"
        _S["notes"].append(f"eye {name}: iris= was not given, a middle brown was taken. Read the colour off the photo.")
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
    m["mk_args"] = json.dumps(dict(eye=1))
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
    base = middle of its root (sink it into the head), tip = end point, width = widest part. cup = 0 flat .. 0.9 deep funnel. point = 1.3 slim and pointed .. 3 round.
    inner = material of the hollow side (pale or pink skin). pair=True: give the LEFT one (x < 0), the right one is mirrored; names get _L and _R. In head(), _L is the eye further left in the photo."""
    b, t = np.array(_v3(base)), np.array(_v3(tip))
    if str(pair).upper() == "Y":
        raise ValueError('ear: pair="Y" only works in limb() and blob(). For a head seen from its side use head(..., turn=90), or make two ears with their own base= and tip=.')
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
    o = skin(name, rings, mat, angle=80, smooth=False)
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


def _glass(name, film=0.0, tint="#FFFFFF", cl=None):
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
    cl = tuple(0.75 * v / max(cl) for v in cl) if cl and film else (0.8, 0.8, 0.8)
    fr = g.new("ShaderNodeLayerWeight", {0: 0.25}).outputs[1]
    mx = g.new("ShaderNodeMixShader", {0: g.remap(fr, 0.10, 0.65, 0.0, 1.0), 1: g.new("ShaderNodeBsdfTransparent", {0: (0.86, 0.84, 0.90, 1)}).outputs[0],
                                       2: g.new("ShaderNodeBsdfAnisotropic", {0: tuple(0.22 * c_ for c_ in cl) + (1,), 1: 0.06}).outputs[0]})
    g.t.links.new(mx.outputs[0], ev.inputs[0])
    m.surface_render_method = "DITHERED"
    m["mk_args"] = json.dumps(dict(clear=1.0))
    return m


def window(name, w, h, at, mat, face="front", r=None, frame=None, proud=None, tint="#121417", bulge=0.09):
    """A small framed glass window: gauges, displays, lamps, watch faces, sight glasses. Needs no hole in the body.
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
        g_["mk_args"] = json.dumps(dict(clear=1.0))
    gw, gh, z0, rise = w - 2.2 * fr, h - 2.2 * fr, pr - sink - 0.02 * q, bulge * q
    nx, ny = 25, 17
    t = [(2 * i / (nx - 1) - 1, 2 * j / (ny - 1) - 1) for j in range(ny) for i in range(nx)]
    v = [(x * gw / 2, y * gh / 2, z0 + rise * (1 - 0.5 * (x * x + y * y))) for x, y in t]
    f = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx - 1)]
    made.append(_finish(name + "_Glass", v, f, at, (0, 0, 0), "origin", nm, 0, angle=60, xform=X))
    return made


def optic(name, r, at, axis="-Y", depth=None, mat=None, coating=None, iris=0.55, bulge=0.36):
    """A real lens you can look into: curved coated front glass, black stepped barrel, aperture blades, a second glass behind them.
    For camera and scope lenses, projectors, binoculars, headlights, phone cameras. at = centre of the front rim, axis = where it looks.
    r = radius of the glass. depth = how deep you can see (default 1.3 r). iris = opening of the aperture blades 0..1 (0 = none).
    coating = "#hex" of the coloured reflections in the photo, None = plain glass. mat = barrel material (default matte black). Put your own outer rings around it."""
    dp = 1.3 * r if depth is None else float(depth)
    film, cl_ = 0.0, None
    if coating:
        if not str(coating).startswith("#"):
            raise ValueError('optic: coating is the "#hex" of the coloured reflections in the photo, or None')
        q_ = __import__("colorsys").rgb_to_hsv(*(int(coating.lstrip("#")[i_:i_ + 2], 16) / 255 for i_ in (0, 2, 4)))
        if q_[1] > 0.12:  # a thicker film turns blue, green, amber, violet
            h_ = q_[0] * 360 - (360 if q_[0] * 360 > 243 else 0)
            film, cl_ = float(np.interp(h_, (-95, 33, 137, 222), (309, 260, 234, 198))), _rgb(coating)
    tag_ = (coating or "plain").lstrip("#").lower()
    if mat is None:
        mat = "mk_optic_black"
        if mat not in bpy.data.materials:
            globals()["mat"](mat, "#0C0C0D", rough=0.5, bump=0, dirt=0)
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
    g1, g2 = _glass("mk_glass_" + tag_, film, cl=cl_), _glass("mk_glass_inner_" + tag_, 0.0 if not film else 260.0 if film > 285 else 309.0, cl=cl_)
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
            globals()["mat"]("mk_optic_blade", "#2B2B2E", metal=1, rough=0.45, dirt=0)
        o = _finish(name + "_Iris", v, f, at, (0, 0, 0), "origin", "mk_optic_blade", 0, xform=_axis(axis))
        s = o.modifiers.new("Thickness", "SOLIDIFY")
        s.thickness = 0.008 * r
        made.append(o)
    made.append(element(name + "_GlassRear", 0.679 * r, 0.30, 0.0, 0.04 * r, -0.90 * dp, g2))
    return made


def knurl(name, r, h, at=(0, 0, 0), mat=None, axis="Z", teeth=None, depth=None, kind="straight", hole=0.0):
    """Grip ring with real ridges. kind = straight (dials, fine rings), diamond (tool handles) or scallop (wide finger grooves).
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


def fit(parts="*", pins=None, relief=0.6, fur=0.0, limit=0.10, fixed=()):
    """Pull a finished body onto the reference photo: first its outline, then (relief) the depth of everything the photo shows: face, chest, legs, muscles.
    Animals, people, plush toys, statues, fruit: build all skins first, roughly in the right place and pose, then call this once, before fur().
    pins = {"Head_Eye_L": (x, z), ...}: part -> where its centre lies in the photo (head() sets its own). relief = 0 outline only .. 1 full depth.
    A face made by head() keeps its features; only the rim of that head is moved.
    fur = hair that will be added later, per part: {"Torso_Skin": 0.03, "Leg_*": 0.008}; each value a number or the same [((x,y,z), length), ...] list as for fur().
    The skin stays that much inside the photo's outline. Heads made by head() know their hair. Bare skin, plush and statues: leave it out.
    limit = largest move as a share of the size. fixed = ["Leg_Front*", ...]: parts that fill the outline but stay exactly where you built them (a lifted leg, a hand that holds something).
    Always fit the whole body at once: one skin alone is pulled over the outline of everything. Not for machines: their straight edges come from follow() and cutout()."""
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
    still = [any(fnmatch.fnmatchcase(o.name, k) or o.name.startswith(k) for k in ([fixed] if isinstance(fixed, str) else fixed)) for o in objs]
    for i, P in enumerate(W3):
        wu_, wv_ = (wu * zone[objs[i]["mk_headof"]], wv * zone[objs[i]["mk_headof"]]) if objs[i].get("mk_headof") in zone else (wu, wv)
        thin = hair_[i] / max(1e-6, float(np.sort(np.ptp(P, 0))[0]))
        if thin > 0.18 and not objs[i].get("mk_headof") and not objs[i].get("mk_rigid"):
            k_, s_ = min(1.0, (thin - 0.18) / 0.2), 1.3 * hair_[i] / px
            wu_, wv_ = (a_ * (1 - k_) + _blur(a_.astype(np.float32), s_) * k_ for a_ in (wu, wv))
        if objs[i].get("mk_even"):
            wu_, wv_ = (_blur(a_.astype(np.float32), float(objs[i]["mk_even"]) / px) for a_ in (wu_, wv_))
        if objs[i].get("mk_cap"):
            k_ = 1 / np.sqrt(1 + (np.hypot(wu_, wv_) / float(objs[i]["mk_cap"])) ** 2)
            wu_, wv_ = wu_ * k_, wv_ * k_
        neck_ = None
        if objs[i].get("mk_plane") and objs[i].get("mk_headof") and objs[i].get("mk_even") and not os.environ.get("MK_OLDNECK"):
            e_ = float(objs[i]["mk_even"]) / 0.40
            q = np.linalg.inv(r["M"] @ np.array(list(objs[i]["mk_plane"]), float).reshape(4, 4))
            q = (P @ q[:3, :3].T + q[:3, 3]) / e_
            s_ = lambda x_: x_ * x_ * (3 - 2 * x_)
            neck_ = s_(np.clip((-q[:, 2] - 0.70) / 0.65, 0, 1)) * s_(np.clip((q[:, 1] - 0.20) / 0.60, 0, 1))
        Q = P.copy()
        if still[i]:
            new.append(Q)
            continue
        g = next(v for v in groups.values() if i in v)
        if objs[i].get("mk_rigid"):
            c = middle(g, W3)
            Q[:, ax] += at(wu_, c)[0]
            Q[:, up] += at(wv_, c)[0]
        elif neck_ is not None:
            s_ = 0.5 * float(objs[i]["mk_even"]) / px
            Q[:, ax] += at(wu_, P) * (1 - neck_) + at(_blur(wu.astype(np.float32), s_), P) * neck_
            Q[:, up] += at(wv_, P) * (1 - neck_) + at(_blur(wv.astype(np.float32), s_), P) * neck_
        else:
            Q[:, ax] += at(wu_, P)
            Q[:, up] += at(wv_, P)
        new.append(Q)
    res = dict(outline_before=round(100 * before, 1), outline_after=round(100 * score, 1), largest_move_mm=round(1000 * float(np.hypot(wu, wv)[model].max()), 1))
    far_ = np.hypot(wu, wv) * model
    if float(far_.max()) > 0.12 * size:
        j_, i_ = np.unravel_index(int(far_.argmax()), far_.shape)
        a_, b_ = float(gu[i_]), float(gv[j_])
        near_ = sorted((float(np.min(np.hypot(P_[:, ax] - a_, P_[:, up] - b_))), o_.name) for P_, o_ in zip(W3, objs) if len(P_))[:4]
        res["too_far"] = (f"the surface near {'xyz'[ax]}={a_:.3f} {'xyz'[up]}={b_:.3f} was pulled {1000 * float(far_.max()):.0f} mm to ({a_ + float(wu[j_, i_]):.3f}, {b_ + float(wv[j_, i_]):.3f}). So much means: a part that the photo shows there is missing, too small or in the wrong place "
                          f"(parts around it: {', '.join(n_ for _, n_ in near_)}" + (f"; kept still by fixed=: {', '.join(o_.name for o_, q_ in zip(objs, still) if q_)[:160]}" if any(still) else "") + "). Correct that part first, on the grid of the photo, then fit again.")
    D = _nearness(r) if relief > 0 else None
    if D is not None:
        k = D.shape[1] / r["a"].shape[1]
        Z = _sample(D, X * k, Y * k, 0.0).astype(np.float32)
        N, who = look(np.concatenate(new))
        soft = [i for i, o in enumerate(objs) if not still[i] and not o.get("mk_rigid") and not o.get("mk_soft") and o.get("mk_headof") not in zone]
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
            sure = min(1.0, max(0.0, (like - 0.22) / 0.26))
            if c[0] <= 0 or sure <= 0:
                res["relief"] = "skipped: the pose of the model does not agree with the depth in the photo. Check which parts are in front."
            else:
                E = np.zeros((H, W), np.float32)
                E[jj, ii] = np.clip(B @ c - y, -0.05 * size, 0.05 * size) * relief * sure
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
    eyes_ = [i for i, o in enumerate(objs) if o.get("mk_rigid") and any(s_.material and _look(s_.material).get("eye") for s_ in o.material_slots)]
    if eyes_:
        skin_ = np.array([not o.get("mk_rigid") for o in objs])[own]
        if skin_.any():
            t0_, t1_ = (BVHTree.FromPolygons(np.concatenate(q).tolist(), F[skin_].tolist()) for q in (W3, new))
            done_ = set()
            for i in eyes_:
                if objs[i]["mk_rigid"] in done_:
                    continue
                done_.add(objs[i]["mk_rigid"])
                c0, c1 = Vector(W3[i].mean(0).tolist()), Vector(new[i].mean(0).tolist())
                rad_ = float(np.linalg.norm(W3[i] - W3[i].mean(0), axis=1).max())
                near_ = t0_.find_nearest(c0)
                if near_[0] is None or near_[3] > 4 * rad_:
                    continue
                n_ = near_[1] if near_[1].dot(near_[0] - c0) >= 0 else -near_[1]
                h0, h1 = t0_.ray_cast(c0 + n_ * 8 * rad_, -n_), t1_.ray_cast(c1 + n_ * 8 * rad_, -n_)
                if h0[0] is None or h1[0] is None:
                    continue
                deep_ = float((h1[0] - c1).dot(n_) - (h0[0] - c0).dot(n_))  # how much more skin lies over it now
                if 0.03 * rad_ < deep_ < 6 * rad_:
                    for k, o in enumerate(objs):
                        if o.get("mk_rigid") == objs[i]["mk_rigid"]:
                            new[k] += (np.array(n_) * deep_).astype(np.float32)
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
        Z0, Z1 = [float((P0 @ Mi[2, :3] + Mi[2, 3]).min()) for P0 in W3], [float((P @ Mi[2, :3] + Mi[2, 3]).min()) for P in new]
        if min(Z0) < 0.01 * size and 0.0006 < min(Z1) < 0.04 * size:  # it stood on the floor before, so it does now
            for P, a0, a1 in zip(new, Z0, Z1):
                if a0 < min(Z0) + 0.012 * size and a1 > 0.0006:
                    z_ = P @ Mi[2, :3] + Mi[2, 3]
                    P -= (min(a1, 0.04 * size) * np.exp(-(z_ - a1) / (0.08 * size))[:, None] * r["M"][:3, 2][None]).astype(np.float32)
    big_ = [float(np.linalg.norm(np.ptp(P_, 0))) for P_ in W3]
    tri_, at0_ = [], 0
    for i, P_ in enumerate(W3):
        tri_.append(F[own == i] - at0_)
        at0_ += len(P_)
    small_ = [i for i, o in enumerate(objs) if big_[i] < 0.12 * size and not hair_[i] and not still[i] and not o.get("mk_rigid") and not o.get("mk_headof") and len(tri_[i])]
    hosts_ = [i for i, o in enumerate(objs) if i not in small_ and not o.get("mk_rigid") and len(tri_[i])]
    if small_ and hosts_:
        trees_ = {}
        for i in small_:
            best_ = None
            for h_ in hosts_:
                if big_[h_] < 2.5 * big_[i] or ((W3[h_].min(0) - 0.3 * big_[i]) > W3[i].max(0)).any() or ((W3[h_].max(0) + 0.3 * big_[i]) < W3[i].min(0)).any():
                    continue
                if h_ not in trees_:
                    trees_[h_] = BVHTree.FromPolygons(W3[h_].tolist(), tri_[h_].tolist())
                q = W3[i][:: max(1, len(W3[i]) // 200)]
                hit_ = [trees_[h_].find_nearest(p_) for p_ in q.tolist()]
                sg_ = np.array([(Vector(p_) - t_[0]).dot(t_[1]) for p_, t_ in zip(q.tolist(), hit_)])
                ds_ = np.array([t_[3] for t_ in hit_])
                if (sg_ < 0).any() or ds_.min() < 0.12 * big_[i]:
                    score_ = float(np.where(sg_ < 0, -ds_, ds_).min())
                    if best_ is None or score_ < best_[0]:
                        best_ = (score_, h_, np.argsort(np.where(sg_ < 0, -ds_, ds_))[:max(3, len(q) // 6)], hit_)
            if best_ is None:
                continue
            _, h_, near_, hit_ = best_
            mv_ = []
            for k in near_:
                t_ = tri_[h_][hit_[k][2]]
                A_, c_ = W3[h_][t_].astype(float), np.array(hit_[k][0])
                w_ = np.linalg.lstsq(np.vstack([A_.T, 1000 * size * np.ones(3)]), np.append(c_, 1000 * size), rcond=None)[0]
                mv_.append((new[h_][t_] * w_[:, None]).sum(0) - c_)
            new[i] = (W3[i] + np.median(mv_, 0)).astype(np.float32)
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
    im = _photo_image(r, max([int(s_.material.get("mk_warm") or 0) % 3 for o in objs for s_ in o.material_slots if s_.material] or [0]))
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(h, w, 4)[::-1, :, :3]
    k = max(1, max(w, h) // 500)
    a = _to_lin(a[:h // k * k, :w // k * k].reshape(h // k, k, w // k, k, 3).mean((1, 3)))
    rng = np.random.default_rng(1)
    twin_ = []  # seen from its side, an animal has the same coat on the far side: the seen colours, mirrored through the middle of the body
    if _side_on(r):
        big_ = max((o for o in objs if o.type == "MESH" and not o.get("mk_rigid") and not o.get("mk_headof") and len(o.data.vertices)), key=lambda o: max(bounds(o)["size"]), default=None)
        for i, o in enumerate(objs if big_ is not None else []):
            me = o.data
            if o.get("mk_rigid") or o.get("mk_plane") or o.type != "MESH" or not len(me.vertices) or not any(s_.material and _look(s_.material).get("hair") for s_ in o.material_slots):
                continue
            n_ = len(me.vertices)
            co, no, hid = np.empty(n_ * 3, np.float32), np.empty(n_ * 3, np.float32), np.zeros(n_, np.float32)
            me.vertices.foreach_get("co", co)
            me.vertex_normals.foreach_get("vector", no)
            me.attributes["mk_hidden"].data.foreach_get("value", hid)
            mw = np.array(o.matrix_world, float)
            P = (co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]) @ r["M"][:3, :3].T + r["M"][:3, 3]
            Np = no.reshape(-1, 3) @ np.linalg.inv(mw[:3, :3]) @ r["M"][:3, :3].T
            if o is big_:
                b_ = bounds(o)
                mid_ = (b_["min"][dep] + b_["max"][dep]) / 2
            i_, j_ = np.clip(((P[:, ax] - u0) / px).round().astype(int), 0, W - 1), np.clip(((v1 - P[:, up]) / px).round().astype(int), 0, H - 1)
            q_ = np.where((hid < 0.05) & (Np[:, dep] * near / (np.linalg.norm(Np, axis=1) + 1e-12) > 0.30) & (who[j_, i_] == i))[0]
            if len(q_) > 20:
                q_ = rng.choice(q_, min(1600, len(q_)), replace=False)
                u, v = (P[q_, ax] - r["left"]) / (r["sg"] * r["size"][0]), (P[q_, up] - r["bottom"]) / r["size"][1]
                twin_.append((P[q_], a[np.clip(((1 - v) * a.shape[0]).astype(int), 0, a.shape[0] - 1), np.clip((u * a.shape[1]).astype(int), 0, a.shape[1] - 1)]))
        if twin_:
            Tp, Tc = np.concatenate([q[0] for q in twin_]), np.concatenate([q[1] for q in twin_])
            Mi_ = np.linalg.inv(r["M"])
            Tp = Tp @ Mi_[:3, :3].T + Mi_[:3, 3]
            Tp[:, dep] = 2 * mid_ - Tp[:, dep]
    for i, o in enumerate(objs):
        me = o.data
        if o.get("mk_rigid") or o.type != "MESH" or not len(me.vertices):
            continue
        both_ = bool(twin_) and not o.get("mk_plane") and any(s_.material and _look(s_.material).get("hair") for s_ in o.material_slots)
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
        if len(src) < 20 and not both_:
            continue
        src = rng.choice(src, min(1400, len(src)), replace=False) if len(src) else src
        u, v = (P[src, ax] - r["left"]) / (r["sg"] * r["size"][0]), (P[src, up] - r["bottom"]) / r["size"][1]
        C = a[np.clip(((1 - v) * a.shape[0]).astype(int), 0, a.shape[0] - 1), np.clip((u * a.shape[1]).astype(int), 0, a.shape[1] - 1)]
        S, g_ = Pw[src], np.ones(len(src))
        hairy_ = any(s_.material and _look(s_.material).get("hair") for s_ in o.material_slots) and not os.environ.get("MK_FLATFILL")
        if hairy_ and len(src):
            g_ = 0.12 + 0.88 * np.clip((face[src] - 0.45) / 0.35, 0, 1) ** 2
        if both_:
            S, C, g_ = np.concatenate([S, Tp]), np.concatenate([C, Tc]), np.concatenate([0.15 * g_, np.ones(len(Tp))])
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
            alike = (0.3 if both_ else 1.0) * np.maximum(-(2.0 * ((dc_ - dl_) ** 2).sum(1) + 0.5 * dl_[:, 0] ** 2) / 0.12 ** 2, -7.0).astype(np.float32)
        F_, w_ = np.zeros((n_, 4), np.float32), np.zeros(n_, np.float32)
        S, C, g_ = S.astype(np.float32), C.astype(np.float32), g_.astype(np.float32)
        for c in range(0, len(todo), 8000):
            t = todo[c:c + 8000]
            Q = Pw[t].astype(np.float32)
            d2 = np.maximum((Q ** 2).sum(1)[:, None] + (S ** 2).sum(1)[None] - 2 * Q @ S.T, 0)
            q = g_ / (d2 + (0.006 * size) ** 2) ** 2 * np.exp(away[t][:, None] * alike[None])
            F_[t, :3] = (q @ C) / q.sum(1, keepdims=True)
            if hairy_:
                q = np.cumsum(q / q.sum(1, keepdims=True), 1)
                one_ = C[np.minimum((q < rng.random(len(t), dtype=np.float32)[:, None]).sum(1), len(C) - 1)]
                F_[t, :3] = F_[t, :3] * 0.25 + one_ * 0.75
            if want:
                k_ = (0.1 if both_ else 0.5) * away[t][:, None]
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
def _head_shapes(E, L, D, hw, cr, ch, mw, nw, er, gaze, ex=0.5):
    """Skin and nose of a head. Everything is in units of E, the distance between the eyes; the middle between the eyes is 0,0,0 and the face looks to -Y.
    L, D = how far the nose tip lies in front of and below the eyes, hw = half width at the cheeks, cr = crown above, ch = chin below the eyes, mw = width of the muzzle, nw = of the nose."""
    B = lambda c, s, blend=None, **k: blob(tuple(E * q for q in c), tuple(E * q for q in s), **({} if blend is None else dict(blend=blend * E)), **k)
    P = lambda *p, blend=None, **k: limb(*(tuple(E * q for q in w) for w in p), **({} if blend is None else dict(blend=blend * E)), **k)
    flat = float(np.clip((1.1 - L) / 0.5, 0, 1))  # short faces have more cheek under the eyes
    ox, oy = math.sin(gaze), math.cos(gaze)
    half = 0.5 * (0.30 + 0.25 * L)
    lip = min(0.65 * L, L - 0.26 * nw - half)  # the nose stands in front of the lips
    pad, tip = lip + half, max(0.45 * L, L - 0.26 - 0.26 * nw)
    wide_, brow = float(np.clip(mw / 0.78, 0.55, 1.5)), float(np.clip((48 - math.degrees(gaze)) / 28, 0, 1))
    side = float(np.clip((math.degrees(gaze) - 20) / 40, 0, 1))  # eyes at the sides lie in the middle of the skull, not at its front
    hs_ = max(1.55, cr + 0.60)
    S = [B((0, 1.0 - 0.2 * side, cr - hs_ / 2), (1.66 * hw, 2.1, hs_)), B((0, 0.28 - 0.16 * side, 0.20 * cr), (max(1.18 * hw, 0.94 * side), 1.2 + 0.5 * side, 0.92 + 0.45 * side)),   # skull, forehead
         B((hw - 0.5, 0.78, -0.38), (1.0, 1.42, 1.08), pair=True),                                                              # cheeks
         P((0, 0.08, -0.22 + 0.2 * flat, 0.50 - 0.14 * flat), (0, -0.43 * L, -0.86 * D, 0.36), (0, -tip, -1.10 * D, 0.26), blend=0.28, wide=wide_),   # bridge and muzzle
         B((0.23 * mw, -lip, -D - 0.25 * mw), (0.54 * mw, 0.30 + 0.25 * L, 0.52 * mw), pair=True, blend=0.11),                  # lips
         P((0, 0.30, -0.80 * ch, 0.38), (0, -0.36 * L, -ch + 0.27 * mw, 0.27 * mw), (0, -0.68 * L, -ch + 0.19 * mw, 0.19 * mw), blend=0.16),              # lower jaw
         P((0, 1.20, -0.35, 0.90 * hw / 1.1), (0, 1.50, -1.55, 0.92 * hw / 1.1)),                                              # neck
         carve(P((0.007, -pad, -D - 0.32 * mw, 0.022), (0.24 * mw, -0.69 * L, -D - 0.355 * mw, 0.023), (0.45 * mw, -0.41 * L, -D - 0.28 * mw, 0.020), pair=True), blend=0.035 * E),   # mouth
         carve(P((0.006, -pad, -D - 0.06, 0.016), (0.006, -pad, -D - 0.32 * mw, 0.018)), blend=0.03 * E),                                # groove under the nose
         carve(B((ex + 1.1 * er * ox, -1.1 * er * oy, 0), (2.4 * er, 1.95 * er, 1.85 * er), pair=True), blend=0.09 * E)]       # eye sockets
    if brow > 0.05:
        S.insert(6, B((0.49, 0.07, 1.75 * er), (0.58 * (0.5 + 0.5 * brow), 0.50, 0.24 * brow), rot=(0, 13, 0), pair=True, blend=0.20))
    if flat > 0:
        S.insert(6, B((0.48, 0.18, -0.43), (0.50 + 0.36 * flat, 0.6 + 0.3 * flat, 0.4 + 0.3 * flat), pair=True, blend=0.30))
    nose = [B((0, -L + 0.27 * nw, -D), (nw, 0.62 * nw, 0.66 * nw)), B((0, -L + 0.36 * nw, -D - 0.27 * nw), (0.5 * nw, 0.48 * nw, 0.52 * nw), blend=0.10),
            carve(B((0.27 * nw, -L, -D - 0.02 * nw), (0.27 * nw, 0.40 * nw, 0.21 * nw), rot=(0, 25, 20), pair=True), blend=0.03 * E)]
    return S, nose


def _head_fur(L, D, hw, cr, ch):
    """Hair on a head: (point, length, direction) in units of the distance between the eyes; left half only where x is not 0."""
    return [((0, -0.80 * L, -0.85 * D), 0.06, (0, 1, 0.2)), ((0.16, -0.58 * L, -D - 0.05), 0.10, (0.4, 0.9, -0.05)), ((0, -0.05, 0.50 * cr), 0.14, (0, 0.6, 0.8)), ((0, 0.75, cr), 0.22, (0, 1, 0.1)),
            ((0, -0.62 * L, -ch), 0.13, (0, 0.6, -0.7)), ((0.48, -0.10, 0.02), 0.10, (0.6, 0.7, 0.1)), ((0.60, -0.02, -0.30), 0.15, (0.75, 0.6, -0.3)),
            ((hw, 0.75, -0.48), 0.36, (0.5, 0.55, -0.7)), ((0.90 * hw, 0.80, 0.48 * cr), 0.29, (0.75, 0.55, -0.35)), ((0.95 * hw, 0.75, 0.02), 0.34, (0.75, 0.5, -0.5)),
            ((0, 0.60, -1.45), 0.45, (0, 0.3, -1)), ((0, 2.05, 0.05), 0.40, (0, 0.55, -1))]


def _iris_of(r, pts, rad):
    """Colour of the iris in the photo: the middle tones around the pupil."""
    got = []
    for u, v in pts:
        q = np.linspace(-0.62, 0.62, 25) * rad
        U, V_ = np.meshgrid(u + q, v + q)
        k = np.hypot(U - u, V_ - v)
        xs, ys = r["box"][0] + (U.ravel() - r["left"]) * r["sg"] * r["ppm"], r["box"][3] - (V_.ravel() - r["bottom"]) * r["ppm"]
        p = _to_lin(_sample(r["a"], xs, ys))[(k.ravel() < 0.62 * rad) & (k.ravel() > 0.18 * rad)]
        l = p @ (0.3, 0.6, 0.1)
        got.append(p[(l >= np.percentile(l, 45)) & (l <= np.percentile(l, 85))].mean(0))
    c = np.mean(got, 0)
    if float(c @ np.array((0.3, 0.6, 0.1))) < 0.055:  # a black eye: what is measured there is the sky in it
        return "#24160E"
    l = float(c @ np.array((0.3, 0.6, 0.1)))
    c = np.clip(l + (c - l) * 1.35, 0.001, 1) * float(np.clip(1.5 * l, 0.030, 0.30)) / max(l, 1e-4)  # reflections wash it out, the lids shade it
    return _hexof(_to_srgb(np.clip(c, 0.002, 0.8)))


def head(name="Head", eyes=None, nose=None, ears=True, y=0.0, coat="HeadCoat", snout=None, width=None, crown=None, chin=None, muzzle_width=None, nose_width=None, eye_size=None, gaze=14, turn=None, eye_gap=None,
         open=0.55, tilt=9, iris=None, pupil="round", pupil_size=0.5, ear_width=None, ear_point=1.6, ear_coat=None, ear_inner=None, ear_back=None, tuft=0.9, ruff=1.0, hair=1.0,
         whiskers="Whisker", whisker_color="#CFC8BA", nose_mat=None, nose_color="#2A2220", lid=None, extra=()):
    """The head of any furry animal, built from measurements of YOUR photo: skull, cheeks, muzzle, jaw, eyes with lids, nose, ears, whiskers. It knows no kinds of animals: what you do not measure looks average.
    Read these off mk.grid crops of the photo (view="front"), all in metres:
    eyes = ((x,z), (x,z)) centres of both eyes. Only one eye visible (side view)? eyes=((x,z),) and turn=.  nose = (x,z) of the nose tip. Size, turn, tilt and nod of the head follow from them.
    ears = ((x,z), (x,z)) tips of both ears in the photo, or one tip. False: none.  y = how far back the eyes are in the model.
    width = whole width of the head at the cheeks with its hair, crown = height of the top of the head above the eyes, chin = how far the chin lies below the eyes,
    muzzle_width = width of the snout just behind the nose, nose_width, eye_size = diameter of one eye, ear_width = widest part of an ear.
    snout = how far the nose tip lies in FRONT of the eyes: from a second photo from the side. Flat face about 0.6 x the distance between the eyes, long snout 1.5 x and more.
    turn = degrees the head is turned to the right of the picture (negative: left), 90 = pure side view. Needed with one eye; with two eyes it is worked out.
    eye_gap = distance between both eyes, only for a side view: read it off another photo from the front (compare it with the height of the head).
    gaze = degrees the eyes point outwards: 5 hunters that look ahead .. 60 prey with eyes at the sides.  pupil = round | oval | slit | bar, pupil_size, open 0.3 sleepy .. 1 wide, tilt = outer corners up.
    ear_point = 1.4 pointed .. 3 round, ear_back = "#hex" when the backs of the ears have another colour, tuft = long hair inside the ears (0 none).  iris is read from the photo.
    hair = length of all hair on the head, ruff = only on cheeks and throat (0.7 short .. 2 thick winter coat).
    extra = more blob()/limb()/carve() shapes in metres (middle between the eyes = 0,0,0, face to -Y, before turning).
    Then add neck and body, run fit(), and fur(name + "_Skin") without a length: the hair of the head is built in."""
    if isinstance(eyes, str):
        raise ValueError("head: there are no kinds of animals any more. Give measurements of your photo: head('Head', eyes=((x,z),(x,z)), nose=(x,z), ears=((x,z),(x,z)), snout=, width=, crown=, chin=, muzzle_width=, nose_width=, eye_size=, ear_width=, pupil=)")
    if eyes is None or nose is None:
        raise ValueError("head: eyes=((x,z), (x,z)) and nose=(x,z) are needed: read them off a mk.grid crop of the face")
    eyes = [tuple(map(float, q[:2])) for q in (eyes if hasattr(eyes[0], "__len__") else [eyes])]
    nose = tuple(map(float, nose[:2]))
    one = len(eyes) == 1
    if one and turn is None:
        raise ValueError("head: only one eye given, so turn= is needed: 90 = pure side view looking to the right of the picture, -90 to the left, 45 = half turned")
    drop = lambda E, L: float(np.clip(0.48 * L, 0.38 * E, 0.70 * E))
    pitch = roll = 0.0
    nod_ = None
    if one:
        yaw = math.radians(max(-90.0, min(90.0, float(turn))))
        far_ = abs(nose[0] - eyes[0][0])
        L = float(snout or max(0.3 * far_, far_ / max(0.35, abs(math.sin(yaw))) - (0.0 if abs(turn) > 70 else 0.2 * far_)))
        E = float(eye_gap or L / 1.15)
        mid = (eyes[0][0] + math.copysign(0.5 * E * math.cos(yaw), yaw), eyes[0][1])
        dz = nose[1] - mid[1]
        D = drop(E, L)
        if abs(math.degrees(yaw)) >= 55 and not os.environ.get("MK_OLDNOD"):
            given_ = L if snout else None
            for _ in range(20):
                mid = (eyes[0][0] + math.copysign(0.5 * E * math.cos(yaw), yaw), eyes[0][1])
                ahead_ = (nose[0] - mid[0]) * math.copysign(1, yaw) / abs(math.sin(yaw))
                rho_ = math.hypot(ahead_, dz)
                D = min(drop(E, L), 0.75 * rho_)
                L = math.sqrt(rho_ * rho_ - D * D)
                E = float(eye_gap or L / 1.15)
            nod_ = math.atan2(-dz, ahead_) - math.atan2(D, L)
            if given_ and abs(given_ / L - 1) > 0.25:
                _S["notes"].append(f"head: from the eye to the nose the photo shows a snout of {L:.4f} m along the face, not snout={given_:.4f}. The photo was used. In a side view leave snout= out.")
    else:
        a, b = sorted(eyes)
        if math.dist(a, b) < 1e-6:
            raise ValueError("head: both eyes are at the same point")
        mid, roll, sep = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), math.atan2(b[1] - a[1], b[0] - a[0]), math.dist(a, b)
        q = (nose[0] - mid[0], nose[1] - mid[1])
        dx, dz = q[0] * math.cos(roll) + q[1] * math.sin(roll), -q[0] * math.sin(roll) + q[1] * math.cos(roll)
        yaw = 0.0 if turn is None else math.radians(float(turn))
        E, L = sep, float(snout or 1.1 * sep)
    for _ in range(12):
        if not one:
            E = sep / max(0.35, math.cos(yaw))
            L = float(snout or 1.1 * E)
            D = drop(E, L)
        pitch = max(-0.6, min(0.6, math.asin(max(-0.98, min(0.98, -dz / math.hypot(L, D)))) - math.atan2(D, L)))
        if not one and turn is None:
            yaw = math.asin(max(-0.87, min(0.87, dx / max(0.25 * L, L * math.cos(pitch) - D * math.sin(pitch)))))
    if one and nod_ is not None:
        pitch = max(-1.3, min(1.3, nod_))
    hw = max(0.62, (float(width) / E / 2 - 0.16 * ruff * hair) if width else 1.10)
    cr, ch = float(crown) / E - 0.06 * hair if crown else 0.95, float(chin) / E - 0.04 * hair if chin else 1.15
    mw, nw, er = float(muzzle_width) / E if muzzle_width else 0.76, float(nose_width) / E if nose_width else 0.38, float(eye_size) / E / 2 if eye_size else 0.19
    odd = [f"{n_}={v_:.2f} x the distance between the eyes (usual {lo_}-{hi_})" for n_, v_, lo_, hi_ in (("snout", L / E, 0.5, 2.6), ("half width", hw, 0.62, 1.9), ("crown", cr, 0.4, 1.8), ("chin", ch, 0.6, 2.4),
           ("muzzle_width", mw, 0.35, 1.5), ("nose_width", nw, 0.10, 0.9), ("eye radius", er, 0.09, 0.42)) if not lo_ <= v_ <= hi_]
    none_ = [n_ for n_, v_ in (("snout", snout or nod_ is not None), ("width", width), ("crown", crown), ("chin", chin), ("muzzle_width", muzzle_width), ("nose_width", nose_width), ("eye_size", eye_size), ("ear_width", ear_width or not ears)) if not v_]
    if none_:
        _S["notes"].append("head: not measured, so only an average was used: " + ", ".join(none_) + ". An average head looks like no animal in particular. Measure them on the photo.")
    if odd:
        _S["notes"].append("head: measured again? " + "; ".join(odd) + ". The distance between the eyes is " + f"{E:.4f} m.")
    ch = max(ch, D / E + 0.28)
    R = Matrix.Rotation(-roll, 4, "Y") @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(pitch, 4, "X")
    mid0, rf = mid, _S["ref"]
    if rf:
        if rf["view"] != "front":
            raise ValueError('head: use reference(..., view="front") and turn the animal in the model, not the camera')
        m_ = rf["M"]
        R = Matrix(np.linalg.inv(m_)[:3, :3].tolist()).to_4x4() @ R
        mid = (mid[0], (mid[1] - m_[2, 1] * y - m_[2, 3]) / m_[2, 2])
    M = Matrix.Translation((mid[0], y, mid[1])) @ R
    if rf and rf["mask"] is not None and abs(yaw) > math.radians(55):
        def edge(y_, up):  # from the height of the eyes to the outline, in units of E
            t_ = np.arange(0.05, 3.2, 0.02)
            q = np.array([M @ Vector((0, y_ * E, up * k_ * E)) for k_ in t_])
            m_ = rf["M"]
            u_, v_ = q[:, 0], m_[2, 1] * q[:, 1] + m_[2, 2] * q[:, 2] + m_[2, 3]
            xs, ys = rf["box"][0] + (u_ - rf["left"]) * rf["sg"] * rf["ppm"], rf["box"][3] - (v_ - rf["bottom"]) * rf["ppm"]
            H_, W_ = rf["mask"].shape[:2]
            in_m = (xs >= 0) & (xs < W_ - 1) & (ys >= 0) & (ys < H_ - 1)
            on_ = np.zeros(len(t_), bool)
            on_[in_m] = rf["mask"][ys[in_m].astype(int), xs[in_m].astype(int)] > 0.5
            return float(t_[np.argmin(on_)]) if on_[0] and not on_.all() else None
        fixed = []
        for n_, given, at_, up, lo_, hi_ in (("crown", crown, (0.35, 0.5, 0.65, 0.8), 1, 0.30, 1.7), ("chin", chin, (-0.28 * L / E, -0.36 * L / E, -0.45 * L / E), -1, 0.45, 2.4)):
            got = [g for g in (edge(a_, up) for a_ in at_) if g]
            if len(got) < len(at_) or max(got) > 1.6 * min(got):
                continue
            g = float(np.median(got))
            if not lo_ <= g <= hi_ or given and abs(float(given) / E / g - 1) < 0.30:
                continue
            if n_ == "crown":
                crown, cr = g * E, g - 0.06 * hair
            else:
                chin, ch = g * E, max(g - 0.04 * hair, D / E + 0.28)
            fixed.append(f"{n_}={g * E:.4f}" + (f" instead of {float(given):.4f}" if given else ""))
        if fixed:
            _S["notes"].append("head: the outline of the photo shows " + ", ".join(fixed) + ". The measured value was used. crown = straight above the EYE to the top of the head, not the neck or the back; chin = from the eye down to the jaw.")
    _S["face"] = dict(eyes=eyes, r=er * E, nose=nose, nw=nw * E, mw=float(muzzle_width or 0), ears=[tuple(map(float, q[:2])) for q in (ears if hasattr(ears[0], "__len__") else [ears])] if hasattr(ears, "__len__") else [],
                      eye_z=mid0[1], x=mid0[0], width=float(width or 0), crown=float(crown or 0), chin=float(chin or 0), E=E)
    Lu, Du, g_ = L / E, D / E, math.radians(float(gaze))

    def need(m, make):
        if m is None:
            m = make[0]
            if m not in bpy.data.materials:
                globals()["mat"](make[0], make[1], **make[2])
        return m

    ex_ = 0.5
    S, ns = _head_shapes(E, Lu, Du, hw, cr, ch, mw, nw, er, g_)
    if one and g_ > math.radians(24) and not os.environ.get("MK_OLDNOD"):
        for _ in range(3):  # the distance between the eyes is a guess in a side view: the eyes go where the skull ends
            q = body(name + "_Try", S + list(extra), coat, blend=0.44 * E, detail=0.05 * E)
            t_ = BVHTree.FromPolygons([tuple(v.co) for v in q.data.vertices], [tuple(f.vertices) for f in q.data.polygons])
            me_ = q.data
            bpy.data.objects.remove(q)
            bpy.data.meshes.remove(me_)
            lk_, sd_ = Vector((math.sin(g_), -math.cos(g_), 0)), Vector((math.cos(g_), math.sin(g_), 0))
            c_ = Vector((ex_ * E, 0, 0)) - lk_ * (0.25 * er * E * float(np.clip((float(gaze) - 20) / 40, 0, 1)))
            h_ = []
            for a_ in np.linspace(0, 2 * math.pi, 16, endpoint=False):
                o_ = c_ + (sd_ * math.cos(a_) + Vector((0, 0, 1)) * math.sin(a_)) * (1.75 * er * E)
                hit_ = t_.ray_cast(o_ + lk_ * 4 * E, -lk_)
                if hit_[0] is not None:
                    h_.append((hit_[0] - c_).dot(lk_))
            if len(h_) < 8:
                break
            off_ = float(np.median(h_)) / E - 0.45 * er
            _S["seat"] = _S.get("seat", []) + [round(off_ / er, 2)]
            if abs(off_) < 0.12 * er:
                break
            ex_ = float(np.clip(ex_ + off_ / max(0.5, math.sin(g_)), 0.36, 1.3))
            S, ns = _head_shapes(E, Lu, Du, hw, cr, ch, mw, nw, er, g_, ex_)
    before = set(bpy.data.objects)
    sk = body(name + "_Skin", S + list(extra), coat, blend=0.44 * E, detail=0.0195 * E)
    lid = need(lid, (f"{name}_LidSkin", "#080605", dict(rough=0.75, soft=0.2)))
    if iris is None:
        iris = _iris_of(rf, eyes, er * E) if rf and rf["mask"] is not None else "#4A2E18"
    in_ = 0.25 * er * E * float(np.clip((float(gaze) - 20) / 40, 0, 1))  # sunk into the skull
    eye(name + "_Eye", er * E, (-ex_ * E + in_ * math.sin(g_), in_ * math.cos(g_), 0), look=(-math.sin(g_), -math.cos(g_), 0), iris=iris, pupil=pupil, pupil_size=pupil_size, iris_size=1.02, white="#2B1C14", lid=lid, open=open, tilt=tilt, pair=True, skin=coat)
    nm = need(nose_mat, (f"{name}_NoseSkin", nose_color, dict(rough=0.42, photo=0.75)))
    no = body(name + "_Nose", ns, nm, blend=0.07 * E, detail=0.0063 * E)
    no["mk_soft"] = 1
    if isinstance(ear_coat, str) and ear_coat.startswith("#"):
        mat(name + "_EarCoat", ear_coat, hair=True, photo=float(_look(bpy.data.materials.get(coat)).get("photo") or 0) if isinstance(coat, str) else 0)
        ear_coat = name + "_EarCoat"
    ec = ear_coat or coat
    if ear_inner and rf and rf["mask"] is not None:  # a plain material looks like a sheet of card
        q = bpy.data.materials.get(ear_inner if isinstance(ear_inner, str) else ear_inner.name)
        a_ = json.loads(q.get("mk_args", "{}")) if q else {}
        if a_ and not a_.get("photo"):
            globals()["mat"](q.name, a_.get("color"), rough=0.7, soft=0.25, photo=1, photo_rest=None)
    if ears:
        b0, t0 = Vector((-0.70 * hw * E, 1.08 * E, 0.48 * cr * E)), Vector((-1.05 * hw * E, 1.06 * E, (cr + 1.05) * E))
        want = sorted(tuple(map(float, p[:2])) for p in (ears if hasattr(ears[0], "__len__") else [ears])) if hasattr(ears, "__len__") else [None, None]
        Mi_, near_ = M.inverted(), (1 if yaw >= 0 else -1)
        spots = {}
        for sd, w0 in ((1, want[0]), (-1, want[-1])) if len(want) > 1 else ((near_, want[0]),):
            b_, t_ = Vector((b0.x * sd, b0.y, b0.z)), Vector((t0.x * sd, t0.y, t0.z))
            if w0 is not None:
                q = M @ t_  # same depth, moved to where the photo shows the tip
                m_ = rf["M"] if rf else np.eye(4)
                q.x, q.z = w0[0], (w0[1] - m_[2, 1] * q.y - m_[2, 3]) / m_[2, 2]
                q = Mi_ @ q
                b_ += (q - t_) * 0.18
                t_ = q
            spots[sd] = (b_, t_)
        for sd in (1, -1):
            if sd not in spots:  # the hidden ear is the mirror image
                spots[sd] = tuple(Vector((-v.x, v.y, v.z)) for v in spots[-sd])
        for sd, tg in ((1, "L"), (-1, "R")):
            b_, t_ = spots[sd]
            ln_ = (t_ - b_).length
            e = ear(f"{name}_Ear_{tg}", tuple(b_), tuple(t_), float(ear_width) if ear_width else min(1.4 * E, 0.78 * ln_), ec, cup=0.52, face=(-(0.25 + 2.2 * math.sin(g_) ** 2) * sd, -1, 0.1), point=ear_point, inner=ear_inner)
            e["mk_soft"] = 1
            if ear_back:
                e["mk_backcol"] = [float(c_) for c_ in _rgb(ear_back)]
            e["mk_furlen"] = 0.10 * E * hair
            e["mk_tuft"] = float(tuft)
    if whiskers:
        w_ = need(whiskers if whiskers in bpy.data.materials else None, (whiskers, whisker_color, dict(rough=0.35)))
        rng = np.random.default_rng(3)
        for i in range(7):
            row, f_ = i % 3, (i // 3) / 2
            ln = 1.25 * E * float(rng.uniform(0.72, 1.12))
            p0 = np.array((0.30 * mw + 0.07 * f_, -0.62 * Lu + 0.18 * f_, -Du - 0.21 * mw + 0.065 * (1 - row))) * E
            d = np.array((1.0, -0.10 + 0.50 * f_, 0.30 - 0.32 * row + float(rng.normal(0, 0.06))))
            d /= np.linalg.norm(d)
            P = [p0 - d * 0.04 * E] + [p0 + d * ln * t + np.array((0, 0.22 * ln * t * t, -0.20 * ln * t * t)) for t in (0.3, 0.6, 1.0)]
            rr = 0.0032 * E
            for sd, tg in ((-1, "L"), (1, "R")):
                t_ = tube(f"{name}_Whisker{i + 1}_{tg}", [tuple(p * (sd, 1, 1)) for p in P], [rr, rr * 0.95, rr * 0.7, rr * 0.2], w_, sides=6)
                q_ = np.array([v.co for v in t_.data.vertices]) - P[1] * (sd, 1, 1)
                t_["mk_root"], t_["mk_rigid"] = int((q_ ** 2).sum(1).argmin()), t_.name
    made = [o for o in bpy.data.objects if o not in before]
    for o in made:
        o["mk_headof"] = name
        o["mk_cap"] = (0.16 if one else 0.45) * E  # fit corrects the measured head, it does not reshape it
        if one:
            o["mk_even"] = 0.40 * E
        o.matrix_world = M @ o.matrix_world
        o["mk_turned"] = 1
    bpy.context.view_layer.update()
    pt = lambda p: tuple(round(float(c), 5) for c in M @ (Vector(p) * E))
    dr = lambda d: tuple(round(float(c), 4) for c in R.to_3x3() @ Vector(d))
    tab = [(p, l * hair * (ruff if l > 0.27 else 1.0), d) for p, l, d in _head_fur(Lu, Du, hw, cr, ch)]
    pts = [q for p, l, d in tab for q in ([(p, l, d)] if p[0] == 0 else [(p, l, d), ((-p[0], p[1], p[2]), l, (-d[0], d[1], d[2]))])]
    sk["mk_hair"] = json.dumps(dict(length=[[pt(p), l * E] for p, l, _ in pts], comb=[[pt(p), dr(d)] for p, _, d in pts],
                                    bare=[[pt((sd * ex_, -0.4 * er * math.cos(g_), 0)), er * E * 0.90] for sd in (-1, 1)] + [[pt((0, -Lu, -Du)), 0.6 * nw * E]]))
    for o in made:
        if o.get("mk_furlen"):
            o["mk_hair"] = json.dumps(dict(length=o["mk_furlen"], comb=dr((0, 0.1, 1)), bare=[]))
    if one:
        _S["pins"][name + ("_Eye_L" if yaw >= 0 else "_Eye_R")] = eyes[0]
    else:
        _S["pins"].update({name + "_Eye_L": a, name + "_Eye_R": b})
    zone_ = (*mid0, *nose, 0.70 * E, 1.15 * E)
    if one:  # side view: forehead, crown and throat may follow the photo a little, the nose is already in its place
        zone_ = (*nose, *nose, 0.45 * E, 1.05 * E)
    sk["mk_face"] = [float(c) for c in zone_]
    sk["mk_plane"] = [float(c) for row in M for c in row]
    no["mk_pin"] = [float(c) for c in M @ Vector((0, -L, -D))]
    _S["pins"][name + "_Nose"] = nose
    ear_top = max((o.matrix_world @ v.co).z for o in made if o.type == "MESH" for v in o.data.vertices)
    return dict(center=pt((0, 0.95, 0)), neck=pt((0, 1.45, -1.5)), eye_distance=round(E, 4), turn=round(math.degrees(yaw), 1), nod=round(math.degrees(pitch), 1), tilt=round(math.degrees(roll), 1), top=round(ear_top, 4))


# --------------------------------------------------------------------------
# extra pictures
# --------------------------------------------------------------------------


def _spent():
    """Seconds since the first kit call of this tool call."""
    f = sys._getframe(1)
    while f.f_back and f.f_globals is globals():
        f = f.f_back
    return time.time() - f.f_globals.setdefault("__mk_t0", time.time())


def shot(script, az=90, el=5, close=None, final=False, lens=None, aspect=None, name=None, margin=None, alone=False):
    """One extra picture of the last build of a script from any side: shot("main.py", az=90) = right side, az=180 = back, el=80 = top.
    close = a part name (or list) to fill the frame, margin = air around it (1.3 tight, 3 wide), alone=True hides everything else. final=True renders in final quality: only one per tool call."""
    _spent()
    one = close[0] if isinstance(close, (list, tuple)) and len(close) == 1 else close
    if isinstance(one, str) and "@" in one:
        one, *q = one.split("@")
        az, el = float(q[0]), float(q[1]) if len(q) > 1 else el
    close = one
    return _apart("_shot", os.path.abspath(os.path.expanduser(script)), az=az, el=el, close=close, final=final, lens=lens, aspect=aspect, name=name, margin=margin, alone=alone)


def _shot(script, az=90, el=5, close=None, final=False, lens=None, aspect=None, name=None, margin=None, alone=False):
    script = os.path.abspath(os.path.expanduser(script))
    out = _out(script)
    blend = os.path.join(out, os.path.splitext(os.path.basename(script))[0] + ".blend")
    if not os.path.exists(blend):
        return dict(ok=False, error=f"no build yet: {blend}")
    if _spent() > 110 and final:
        return dict(ok=False, error="NOT RENDERED: this tool call has already used most of its 300 seconds. Make every final picture in a tool call of its own.")
    bpy.ops.wm.open_mainfile(filepath=blend)
    if final and bpy.context.scene.get("mk_draft"):  # the last build was a quick one: once more with all hairs
        r = _build(script, review=False, full=True, rounds=999)
        if not r.get("ok"):
            return r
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
    objs = _core(_model_objects()) if close is None else [o for c in ([close] if isinstance(close, str) else close) for o in _objs(c if c in bpy.data.objects else c.rstrip("*") + "*") if o.type != "CURVES"]
    pts = np.concatenate([p for p in (_world_pts(o, dg) for o in objs) if len(p)])
    if close is None:
        pts = np.concatenate([pts, _coat_pts()])
    elif alone:
        with_ = {o.name for o in objs}
        for o in bpy.context.scene.objects:
            if not o.get("mk_studio") and o.name not in with_ and o.get("mk_furof") not in with_ and o.type != "LIGHT":
                o.hide_render = True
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
    w, h = int((1760 if final else 1100) * asp ** 0.5), int((1760 if final else 1100) / asp ** 0.5)
    name = re.sub(r"\.png$", "", name) if name else None
    p = os.path.join(out, (name or f"shot_az{az:g}_el{el:g}" + ("_" + re.sub(r"\W", "", str(close)) if close else "")) + ".png")
    was_ = p[:-4] + "_before.png"
    if os.path.exists(p):
        os.replace(p, was_)
    if final:
        _final_render(p, w, h, 160)
    else:
        _render(p, w, h, "BLENDER_EEVEE", 48)
    res = dict(ok=True, image=p.replace("\\", "/"), **({"before": was_.replace("\\", "/")} if os.path.exists(was_) else {}))
    if final:
        try:
            q = _burnt(p, cam)
            if q:
                res["too_bright"] = q
        except Exception:
            pass
    return res


_ALIAS = dict(torus=ring, cylinder=cyl, cube=box, sphere=ball, ellipsoid=ball, sweep=tube, pipe=tube, revolve=lathe, extrude=plate, material=mat, subtract=cut, boolean_cut=cut, array_radial=radial, duplicate=copies)
_PUBLIC = [n for n, f in list(globals().items()) if not n.startswith("_") and (inspect.isfunction(f) or inspect.isclass(f)) and getattr(f, "__module__", None) == __name__]
