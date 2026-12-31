# SPDX-License-Identifier: GPL-3.0-or-later
"""Finds this scene's areas and part, and turns its units into millimeters"""
import bpy
import numpy as np
from mathutils import Matrix

from ..words import ROLES


# Every scene has its own areas and part. Blender adds .001 to a name that is already used
# in another scene, so that ending is ignored here.
def same_name(thing, name):
    end = thing.name[len(name):]
    return thing.name.startswith(name) and (not end or end[0] == "." and end[1:].isdigit())


def in_scene(name):
    """This scene's own object with that name, or None."""
    return next((o for o in bpy.context.scene.objects if same_name(o, name)), None)


def role_collection(role, make=False):
    top, name = bpy.context.scene.collection, ROLES[role][0]
    col = next((c for c in top.children_recursive if same_name(c, name)), None)
    if col is None and make:
        col = bpy.data.collections.new(name)
        top.children.link(col)
    return col


def role_objects(role):
    col = role_collection(role)
    return [o for o in col.all_objects if o.type == 'MESH'] if col else []


# Everything is worked out in real millimeters, whatever the scene's units are. Meshes are
# scaled on the way in (world) and on the way out (unit).
def unit():
    """Millimeters per Blender unit: 1000 in a new file, 1 in a scene set up in millimeters."""
    u = bpy.context.scene.unit_settings
    return 1.0 if u.system == 'NONE' else float(f"{u.scale_length * 1000:.6g}")


def roomy():
    """In a file measured in meters, new things are as big as the cube it starts with."""
    return unit() >= 100


def world(ob):
    """Where an object is, in millimeters."""
    k = unit()
    return ob.matrix_world if k == 1 else Matrix.Scale(k, 4) @ ob.matrix_world


def cm3(v):
    return f"{v:.2g} cm3" if v < 10 else f"{v:,.0f} cm3" if v < 1e5 else f"{v / 1000:,.0f} liters"


def grams(g):
    return f"{g:.2g} g" if g < 10 else f"{g:.0f} g" if g < 1000 else f"{g / 1000:,.3g} kg" if g < 1e6 else f"{g / 1e6:,.3g} metric tons"


def solid_volume(me, matrix=None):
    me.calc_loop_triangles()
    pts, tris = np.empty(3 * len(me.vertices), np.float32), np.empty(3 * len(me.loop_triangles), np.int32)
    me.vertices.foreach_get("co", pts)
    me.loop_triangles.foreach_get("vertices", tris)
    a, b, c = pts.reshape(-1, 3).astype(float)[tris.reshape(-1, 3)].transpose(1, 0, 2)
    size = abs(np.einsum('ij,ij->', a, np.cross(b, c))) / 6
    return size * abs(matrix.determinant()) if matrix else size
