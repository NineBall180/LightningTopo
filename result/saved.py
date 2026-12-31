# SPDX-License-Identifier: GPL-3.0-or-later
"""The densities kept on the part, so a run can be continued"""
import base64, zlib
import bpy
import numpy as np

from ..jobs import on_main
from ..scene.lookup import in_scene, solid_volume, unit
from ..words import RESULT


def result_object():
    ob = in_scene(RESULT)
    if ob is None:
        ob = bpy.data.objects.new(RESULT, bpy.data.meshes.new(RESULT))
        ob.color = (0.8, 0.82, 0.85, 1)
        m = ob.modifiers.new("Smooth", 'SMOOTH')
        m.factor, m.iterations = 0.5, 6
    if not ob.users_collection:
        bpy.context.scene.collection.objects.link(ob)
    return ob


def remember(prob, x, origin, h, steps):
    """Keep the densities on the part (saved in the .blend) so it can be continued."""
    grid = np.zeros(prob.shape, np.float32)
    grid[prob.active] = x
    packed = base64.b64encode(zlib.compress(grid.tobytes(), 1)).decode()

    @on_main
    def store():
        ob = result_object()
        ob["topo_density"], ob["topo_steps"] = packed, steps
        ob["topo_shape"], ob["topo_place"] = list(prob.shape), [*map(float, origin), h]
    store()


def carry_over(grid, place, prob, origin, h):
    """Read an earlier shape (its densities, and [x, y, z, voxel size]) onto prob's voxels."""
    total, inside = np.pad(grid.astype(np.float32), 1, mode='edge'), np.ones(prob.shape, bool)
    for ax in range(3):
        at = ((np.arange(prob.shape[ax]) + 0.5) * h + origin[ax] - place[ax]) / place[3] + 0.5
        shape = [-1 if a == ax else 1 for a in range(3)]
        inside &= ((at > -0.01) & (at < grid.shape[ax] + 1.01)).reshape(shape)
        i = np.clip(np.floor(at).astype(int), 0, grid.shape[ax])
        part = np.clip(at - i, 0, 1).reshape(shape).astype(np.float32)
        total = total.take(i, ax) * (1 - part) + total.take(i + 1, ax) * part
    return np.maximum(np.where(inside, total, 0)[prob.active], 1e-3)


@on_main
def recall():
    """The shape kept on the part: densities, place, steps done."""
    ob = in_scene(RESULT)
    if ob is None or "topo_density" not in ob:
        raise ValueError("Nothing to continue yet: press Optimize first")
    grid = np.frombuffer(zlib.decompress(base64.b64decode(ob["topo_density"])), np.float32)
    return grid.reshape(tuple(ob["topo_shape"])), list(ob["topo_place"]), ob["topo_steps"]


@on_main
def finished_volume():
    """The real, smoothed and cut part, in cm3."""
    ob = result_object()
    hidden, ob.hide_viewport = ob.hide_viewport, False    # hidden objects are not worked out
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    size = solid_volume(ev.to_mesh()) * unit() ** 3 / 1000
    ev.to_mesh_clear()
    ob.hide_viewport = hidden
    return size
