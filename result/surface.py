# SPDX-License-Identifier: GPL-3.0-or-later
"""Turns densities into the part you see"""
import bpy
import numpy as np
import openvdb

from ..jobs import on_main, Running, this_job
from ..scene.lookup import unit
from ..simulation.voxels import connected
from ..words import goal_key
from .looks import freeze_shapes, show_areas, show_cuts, show_view
from .meshes import block_faces, fill_mesh
from .paint import Paint
from .saved import result_object


def fresh_stress(prob, h, final=False):
    """The stress in every voxel if the next picture needs it, or None. Ask before the next step begins."""
    if prob.stress is None:                               # airflow: nothing to color
        return None
    view, live = on_main(lambda: (bpy.context.scene.topo.view, Running.busy))()
    if final or view == 'STRESS' and (not live or this_job()):
        old = Paint.latest
        if final or not (old and old.prob() is prob and old.age < 4):
            return prob.stress(h)
        old.age += 1
    return None


def show_result(prob, x, origin, h, holes, final, stress=None):
    """Turn the voxel densities into a surface. Returns the names of areas left hanging."""
    grid = np.zeros(prob.shape, np.float32)
    skin = getattr(prob, "skin", None)                   # airflow knows its surface more exactly
    grid[prob.active] = x if skin is None else skin
    loose = []
    if final:                                             # drop floating crumbs
        seed = np.zeros(prob.shape, bool)
        seed[prob.active] = prob.solid
        spots = {n: c[seed.ravel()[c]] for n, c in prob.places}
        first = np.zeros_like(seed)
        first.ravel()[next((c for c in spots.values() if len(c)), np.flatnonzero(seed))[:1]] = True
        body = connected(grid >= 0.5, first, diagonal=True).ravel()
        loose = [n for n, c in spots.items() if len(c) and not body[c].any()]
        grid[(grid >= 0.5) & ~connected(grid >= 0.5, seed, diagonal=getattr(prob, "printer", None) is not None)] = 0
    # Fill screw holes from their surroundings; the Boolean modifier then cuts them cleanly.
    wide = np.pad(grid, 1)
    todo = np.flatnonzero(np.pad(holes, 1))
    flat, known = wide.ravel(), np.pad(prob.active, 1).ravel() if len(todo) else None
    step = np.array([wide.shape[1] * wide.shape[2], wide.shape[2], 1])
    beside = np.concatenate([step, -step])
    while len(todo):
        near = todo[:, None] + beside
        k = known[near]
        n = k.sum(1)
        if not n.any():
            break
        flat[todo[n > 0]] = ((flat[near] * k).sum(1)[n > 0]) / n[n > 0]
        known[todo[n > 0]] = True
        todo = todo[n == 0]
    vdb = openvdb.FloatGrid()
    vdb.copyFromArray(wide)
    pts, quads = vdb.convertToQuads(0.5)
    pts = (np.asarray(pts, float) - 0.5) * h + origin
    quads = np.asarray(quads)
    if len(quads):                                        # make normals point outward
        if show_result.flip is None:                      # always the same way, so look once
            a, b, c, d = (pts[quads[:, i]] for i in range(4))
            show_result.flip = np.einsum('ij,ij->', a, np.cross(b - a, c - a) + np.cross(c - a, d - a)) < 0
        if show_result.flip:
            quads = quads[:, ::-1]
    view, scene, k, way = on_main(lambda: (bpy.context.scene.topo.view, bpy.context.scene.name,
                                           unit(), goal_key(bpy.context.scene.topo)))()
    if prob.stress is None:                               # airflow: nothing to color
        Paint.latest, view = None, 'SMOOTH' if view == 'STRESS' else view
    elif stress is not None:
        Paint.latest = Paint(prob, x, stress, origin, h, scene, k, way, not final)
    mark_balance(prob, x, origin, h)
    paint, pts = Paint.latest if final or view == 'STRESS' else None, pts / k
    place_surface(pts, quads, final, paint, paint and paint.colors(pts))
    if view == 'VOXELS':
        full = np.zeros(prob.shape, bool)
        full[prob.active] = x >= 0.5
        show_view(block_faces(full, [*origin, h]))
    return loose

show_result.flip = None


@on_main
def mark_balance(prob, x, origin, h):
    """Note where the center of mass is, for the line in the 3D view."""
    ob, b = result_object(), getattr(prob, "balance", None)
    if b:
        body = (x >= 0.5).astype(np.float32)
        full = np.zeros(prob.shape, np.float32)
        full[prob.active] = body
        up = float(full.sum((0, 1)) @ (np.arange(prob.shape[2]) + 0.5) / max(full.sum(), 1))
        ob["topo_middle"] = [float(v) / unit() for v in (*(b.middle(body) * h + origin[:2]), up * h + origin[2], origin[2])]
        ob["topo_lean"] = [*map(float, (*b.kept, *b.lean, *b.pull))]
        ob["topo_balanced"] = bool(np.linalg.norm(b.outside(body)) * h < 0.01)
    elif "topo_middle" in ob:
        del ob["topo_middle"]


@on_main
def place_surface(pts, quads, final, paint, colors):
    ob = result_object()
    ob.matrix_world.identity()
    me = ob.data
    me.clear_geometry()
    fill_mesh(me, pts, quads)
    me.shade_smooth()
    me.update()
    if paint:
        paint.on(me, colors)
        ob["topo_stress"], ob["topo_way"] = paint.top, paint.way
    elif "Stress" in me.color_attributes:
        me.color_attributes.remove(me.color_attributes["Stress"])
    ob["topo_finished"] = final
    if final:
        freeze_shapes()
    show_cuts(bpy.context.scene.topo, final)
    show_areas(bpy.context.scene.topo)
