# SPDX-License-Identifier: GPL-3.0-or-later
"""Reads the marked areas, and finds the voxels they touch"""
import math, time
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..jobs import on_main
from ..simulation.elements import CORNERS
from ..words import ROLES
from .clearance import update_clearances
from .lookup import grams, role_objects, unit, world


GRAVITY = 9.81                                            # N per kg


def weigh(obj, me):
    """(grams, center of mass in the world) of a solid object, or None if its shape has gaps."""
    sides = np.zeros(len(me.loops), int)
    me.loops.foreach_get("edge_index", sides)
    if not len(sides) or (np.bincount(sides, minlength=len(me.edges)) != 2).any():
        return None
    v, t = np.zeros(len(me.vertices) * 3), np.zeros(len(me.loop_triangles) * 3, int)
    me.vertices.foreach_get("co", v)
    me.loop_triangles.foreach_get("vertices", t)
    turn = np.array(world(obj))
    v = v.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
    mid = v.mean(0)
    a, b, c = (v - mid)[t.reshape(-1, 3)].transpose(1, 0, 2)
    part = (a * np.cross(b, c)).sum(1) / 6
    size = part.sum()
    if abs(size) < 1e-9:
        return None
    return abs(size) / 1000 * obj.to_density, mid + ((a + b + c) / 4 * part[:, None]).sum(0) / size


def weight_label(obj):
    """Weight for the panel, measured at most once a second."""
    key, now = (obj.name_full, obj.to_density, unit(), tuple(map(tuple, obj.matrix_world))), time.time()
    if weight_label.last[0] != key or now - weight_label.last[1] > 1:
        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        w = weigh(obj, ev.to_mesh())
        ev.to_mesh_clear()
        weight_label.last = (key, now, f"= {grams(w[0])}, pulls down with {w[0] * GRAVITY / 1000:.3g} N" if w
                             else "The shape has gaps: close it to weigh it")
    return weight_label.last[2]

weight_label.last = (None, 0, "")


class Area:
    """A copy of one object's shape, safe to use while Blender carries on."""
    def __init__(self, obj):
        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = ev.to_mesh()
        self.name, self.to_force = obj.name, tuple(obj.to_force)
        self.to_push, self.to_pressure, self.to_heat = obj.to_push, obj.to_pressure, obj.to_heat
        self.to_foot, self.weight = obj.to_foot, None
        self.no_weight = False
        if obj.to_push == 'WEIGHT':                       # from here on, a normal downward force
            self.weight = weigh(obj, me)
            self.no_weight = self.weight is None
            self.to_push = 'DIRECTION'
            self.to_force = (0, 0, -self.weight[0] * GRAVITY / 1000 if self.weight else -1)
        place = world(obj)
        self.verts = [place @ v.co for v in me.vertices]
        self.faces = [tuple(p.vertices) for p in me.polygons]
        ev.to_mesh_clear()


@on_main
def read_areas(s):
    """Everything the job needs from the scene: areas per role, each load's keep-clear
    area, and the corners of the design space."""
    if not role_objects('DESIGN'):
        raise ValueError("Add a design space first")
    clear, made = update_clearances(s), {}
    areas = {role: [made.setdefault(o, Area(o)) for o in role_objects(role)] for role in ROLES}
    corners = np.array([world(o) @ Vector(c) for o in role_objects('DESIGN') for c in o.bound_box])
    return areas, {made[load]: made[area] for load, area in clear.items()}, corners


class Lattice:
    """Evenly spaced points: origin + (i, j, k) * h."""
    def __init__(self, origin, dims, h):
        self.origin, self.dims, self.h = np.array(origin, float), tuple(int(d) for d in dims), h

    def shifted(self, by):
        return Lattice(self.origin + by, self.dims, self.h)

    def points(self, index):
        return np.column_stack(np.unravel_index(index, self.dims)) * self.h + self.origin

    def span(self, lo, hi):
        """Slices of the lattice between two corners."""
        a = np.clip(np.ceil((lo - self.origin) / self.h), 0, self.dims).astype(int)
        b = np.clip(np.floor((hi - self.origin) / self.h) + 1, 0, self.dims).astype(int)
        return a, np.maximum(a, b)


def touching(obj, lat, strict=False):
    """Which lattice points lie inside obj? Open or very thin meshes grab the nearest
    layer, unless strict."""
    area = obj if isinstance(obj, Area) else Area(obj)
    h, faces, inside = lat.h, area.faces, np.zeros(lat.dims, bool)
    if not faces:
        return inside.ravel()
    count = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            e = (min(a, b), max(a, b))
            count[e] = count.get(e, 0) + 1
    closed = all(c == 2 for c in count.values())
    v = np.array(area.verts)
    tree, close = BVHTree.FromPolygons(area.verts, faces), np.zeros(lat.dims, bool)
    if closed:
        # One ray up each column of points: between hits 1 and 2, 3 and 4... it is inside.
        (i0, j0, k0), (i1, j1, k1) = lat.span(v.min(0), v.max(0))
        up, floor, z0 = Vector((0, 0, 1)), float(v[:, 2].min()) - h, lat.origin[2]
        for i in range(i0, i1):
            X = lat.origin[0] + (i + 3.1e-5) * h          # nudged, so no ray runs along an edge
            for j in range(j0, j1):
                q, hits = Vector((X, lat.origin[1] + (j + 1.7e-5) * h, floor)), []
                while len(hits) < 1000:
                    hit = tree.ray_cast(q, up)[0]
                    if hit is None:
                        break
                    hits.append(hit.z)
                    q.z = hit.z + h * 1e-4
                for a, b in zip(hits[::2], hits[1::2]):
                    inside[i, j, max(0, math.ceil((a - z0) / h)):max(0, math.ceil((b - z0) / h))] = True
        # Points lying on the surface also count, so note any that are on a face.
        t = v[np.array([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)])]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
        lo, hi = lat.span(t.min(1) - 0.01 * h, t.max(1) + 0.01 * h)
        level = np.einsum('ij,ij->i', n, t[:, 0] - lat.origin) / h
        for f in np.flatnonzero((hi > lo).all(1)):
            (a, b, c), (d, e, g), (nx, ny, nz) = lo[f].tolist(), hi[f].tolist(), n[f].tolist()
            off = np.arange(a, d)[:, None, None] * nx + np.arange(b, e)[None, :, None] * ny
            off = off + np.arange(c, g)[None, None] * nz - level[f]
            close[a:d, b:e, c:g] |= np.abs(off) < 0.01
    reach = 0.01 * h
    if not closed or (not inside.any() and not close.any()):
        reach = 0.51 * h
        if strict:
            return inside.ravel()
        lo, hi = lat.span(v.min(0) - h, v.max(0) + h)
        close[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    todo = np.flatnonzero(close & ~inside)
    inside = inside.ravel()
    for i, q in zip(todo.tolist(), lat.points(todo).tolist()):
        inside[i] = tree.find_nearest(q)[3] < reach
    if not inside.any() and not strict and reach < 0.5 * h:
        lo, hi = lat.span(v.min(0) - h, v.max(0) + h)
        close[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
        todo = np.flatnonzero(close)
        for i, q in zip(todo.tolist(), lat.points(todo).tolist()):
            inside[i] = tree.find_nearest(q)[3] <= 0.51 * h
    return inside


def layer_under(load, lat):
    """Points in a layer just below the surface the load presses on: one voxel thick when
    flat, more when tilted, so that the stepped layer has no gaps."""
    area = load if isinstance(load, Area) else Area(load)
    tree = BVHTree.FromPolygons(area.verts, area.faces)
    v, h, back = np.array(area.verts), lat.h, -Vector(load.to_force).normalized()
    near = np.zeros(lat.dims, bool)
    lo, hi = lat.span(v.min(0) - 2 * h, v.max(0) + 2 * h)
    near[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    out, near = np.zeros(near.size, bool), np.flatnonzero(near)
    for i, point in zip(near.tolist(), lat.points(near).tolist()):
        start = Vector(point)
        q, far = start, None
        while True:                                       # last surface on the way back
            hit, n = tree.ray_cast(q, back)[:2]
            if hit is None:
                break
            far, normal, q = hit, n, hit + back * (h * 1e-4)
        if far is not None:
            along = (far - start).length
            out[i] = (along <= 2 * h and along * abs(normal.dot(back))
                      <= h * (abs(normal.x) + abs(normal.y) + abs(normal.z)) * 1.0001)
    return out


def surface_push(area, nodes, usable):
    """Pressure on an object's faces, as a force on each node. It pushes against the way
    the faces point. 'OUTSIDE' leaves out faces that look at another part of the object."""
    v, h = np.array(area.verts), nodes.h
    t = v[np.array([(f[0], f[i], f[i + 1]) for f in area.faces for i in range(1, len(f) - 1)])]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) / 2
    size = np.linalg.norm(n, axis=1)
    keep = size > 1e-12
    if area.to_push == 'OUTSIDE':
        tree = BVHTree.FromPolygons(area.verts, area.faces)
        for i in np.flatnonzero(keep):
            way = Vector(n[i] / size[i])
            keep[i] = tree.ray_cast(Vector(t[i].mean(0)) + way * h * 1e-3, way)[0] is None
    out = np.zeros((int(np.prod(nodes.dims)), 3))
    for (a, b, c), nn, ss in zip(t[keep], n[keep], size[keep]):
        m = max(1, math.ceil(2 * max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / h))
        i, j = (g.ravel() for g in np.meshgrid(np.arange(m), np.arange(m), indexing='ij'))
        low, high = i + j < m, i + j < m - 1              # m x m little triangles: their middles
        uv = np.concatenate([np.stack([i, j], 1)[low] + 1 / 3, np.stack([i, j], 1)[high] + 2 / 3]) / m
        at = (a + uv[:, :1] * (b - a) + uv[:, 1:] * (c - a) - nodes.origin) / h
        left = np.ones(len(at), bool)
        for depth in (0.02, 0.5):                         # further in only if that finds nothing
            q = at[left] - nn / ss * depth
            base = np.floor(q).astype(int)
            index, share = [], []
            for corner in CORNERS:
                k = base + corner
                ok = ((k >= 0) & (k < nodes.dims)).all(1)
                k = np.ravel_multi_index(np.where(ok[:, None], k, 0).T, nodes.dims)
                index.append(k)
                share.append(np.prod(np.where(corner, q - base, 1 - q + base), axis=1) * (ok & usable[k]))
            index, share = np.array(index), np.array(share)
            total = share.sum(0)
            share = np.where(total > 1e-6, share / np.maximum(total, 1e-6), 0) / m ** 2
            weight = np.bincount(index.ravel(), share.ravel())
            hit = np.flatnonzero(weight)
            out[hit] -= weight[hit, None] * nn * area.to_pressure
            left[np.flatnonzero(left)[total > 1e-6]] = False
            if not left.any():
                break
    return out


def balanced(f, nodes):
    """Take out any leftover overall push or twist (small, from rounding to voxels)."""
    on = np.flatnonzero(f.any(1))
    p = nodes.points(on)
    p = p - p.mean(0)
    modes = np.zeros((6, len(on), 3))
    for a in range(3):
        modes[a, :, a] = 1
        modes[3 + a] = np.cross(np.eye(3)[a], p)
    M = modes.reshape(6, -1)
    left = M @ f[on].ravel()
    if np.linalg.norm(left[:3]) > 0.1 * np.abs(f).sum():
        raise ValueError("The pressure pushes the part one way: add a fixed area, or push on it from all sides")
    f = f.copy()
    f[on] -= (np.linalg.pinv(M @ M.T) @ left @ M).reshape(-1, 3)
    return f
