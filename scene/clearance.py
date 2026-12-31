# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep-empty space on the side a force comes from"""
import bpy, bmesh
from mathutils import Vector

from ..words import ROLES
from .lookup import role_collection, role_objects, unit
from .sizes import sizes


def push_way(load):
    """The force typed in for a load, or straight down for its own weight."""
    return Vector((0, 0, -1)) if load.to_push == 'WEIGHT' else Vector(load.to_force)


def clearance_mesh(load, length):
    """The load's back surface swept against its force: the space to keep clear."""
    push = push_way(load).normalized()
    ev = load.evaluated_get(bpy.context.evaluated_depsgraph_get())
    bm = bmesh.new()
    bm.from_mesh(ev.to_mesh())
    ev.to_mesh_clear()
    bm.transform(load.matrix_world)
    if all(e.is_manifold for e in bm.edges):              # closed: only faces the force enters by
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        spare = [f for f in bm.faces if f.normal.dot(push) > -1e-3]
        bmesh.ops.delete(bm, geom=spare, context='FACES')
    swept = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:], use_keep_orig=True)["geom"]
    bmesh.ops.translate(bm, vec=-push * length,
                        verts=[g for g in swept if isinstance(g, bmesh.types.BMVert)])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Keep clear")
    bm.to_mesh(me)
    bm.free()
    return me


def update_clearances(s):
    """Make the yellow keep-clear areas match the loads. Returns {load: area}."""
    loads = [o for o in role_objects('LOAD') if o.to_clear and o.to_push in ('DIRECTION', 'WEIGHT')
             and s.goal == 'STIFF' and push_way(o).length > 0]
    areas = {}
    for o in [o for o in bpy.context.scene.objects if "topo_load" in o]:
        if o["topo_load"] in loads and o["topo_load"] not in areas:
            areas[o["topo_load"]] = o
        else:
            bpy.data.objects.remove(o)
    colour = ROLES['EMPTY'][2]
    for load in loads:
        push = push_way(load).normalized()                # reach just past the design space
        ends = [-(o.matrix_world @ Vector(c)).dot(push) for o in role_objects('DESIGN') for c in o.bound_box]
        start = min(-(load.matrix_world @ Vector(c)).dot(push) for c in load.bound_box)
        length = max([e - start for e in ends] + [0]) + 3 * sizes(s)[0] / unit()
        me, ob = clearance_mesh(load, length), areas.get(load)
        if ob is None:
            ob = areas[load] = bpy.data.objects.new(f"Keep clear: {load.name}", me)
            ob["topo_load"] = load
            role_collection('EMPTY', True).objects.link(ob)
            ob.color, ob.hide_render, ob.hide_select = colour, True, True
        else:
            old, ob.data = ob.data, me
            bpy.data.meshes.remove(old)
        ob.parent = load                                  # follows the load when it is moved
        ob.matrix_parent_inverse = load.matrix_world.inverted_safe()
        ob.matrix_basis.identity()
    bpy.context.view_layer.update()
    return areas


def clear_changed(load, context):
    update_clearances(context.scene.topo)
