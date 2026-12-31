# SPDX-License-Identifier: GPL-3.0-or-later
"""How the areas and the part look in the 3D view"""
import bpy, bmesh

from ..jobs import on_main
from ..scene.lookup import in_scene, role_objects, unit
from ..words import BLOCKS, goal_key, RESULT, role_colour, ROLES
from .meshes import block_faces, fill_mesh, watertight
from .paint import Paint
from .saved import recall, result_object


AREA_LOOK = "TO See-through "


def tint(ob, colour, name):
    """Stress view shows vertex colours, and there only a material can make an area see-through.
    It is set on the object, so the mesh keeps its own. False: it would hide what is behind it."""
    if ob.data.color_attributes:
        return False
    m = bpy.data.materials.get(AREA_LOOK + name) or bpy.data.materials.new(AREA_LOOK + name)
    if any(abs(a - b) > 1e-4 for a, b in zip(m.diffuse_color, colour)):
        m.diffuse_color = colour
    try:
        if not ob.material_slots:
            ob.data.materials.append(None)
        for slot in ob.material_slots:
            if slot.link == 'OBJECT' and slot.material and not slot.material.name.startswith(AREA_LOOK):
                return False                              # your own choice for this object
            if slot.material != m:
                slot.link, slot.material = 'OBJECT', m
    except (AttributeError, RuntimeError, TypeError):     # linked from another file: not ours to change
        return False
    return True


def show_areas(s):
    """Areas are see-through. Loads and fixed areas turn to wireframe while their exact shapes are
    on the part, or its stress colours are on show."""
    if s.id_data != bpy.context.scene:
        return
    stress, part = s.view == 'STRESS', in_scene(RESULT)
    for role in ('FIXED', 'LOAD', 'SOLID', 'EMPTY'):
        look = {'FIXED': 'LOAD', 'LOAD': 'FIXED'}.get(role, role) if goal_key(s) == 'HEAT' else role
        for o in role_objects(role):
            clear = tint(o, role_colour(s, role), ROLES[look][1])
            wire = stress and not clear
            if role in ('FIXED', 'LOAD'):
                wire = wire or s.exact or stress and part is not None
            elif not wire and "topo_wire" not in o:       # wireframe by your own choice stays
                continue
            else:
                o["topo_wire"] = 1
                if not wire:
                    del o["topo_wire"]
            if o.display_type != ('WIRE' if wire else 'TEXTURED'):
                o.display_type = 'WIRE' if wire else 'TEXTURED'


def freeze_shapes():
    """Give the part its own copies of the areas it was made from. Moving an area later
    then costs nothing, and the part does not change until the next run."""
    ob = result_object()
    for title, how, roles in (("Add Exact Areas", 'UNION', ('LOAD', 'FIXED') + (('SOLID',) if bpy.context.scene.topo.goal == 'AIR' else ())),
                              ("Cut Keep Empty", 'DIFFERENCE', ('EMPTY',))):
        mod = ob.modifiers.get(title)
        col = mod and mod.collection
        if col is None or not col.name.startswith("Part: "):   # never empty one of your own collections
            col = bpy.data.collections.get("Part: " + title)
        if col is None or any(m.type == 'BOOLEAN' and m.collection == col
                              for o in bpy.data.objects if o != ob for m in o.modifiers):
            col = bpy.data.collections.new("Part: " + title)   # another scene's part has that one
        for o in list(col.objects):
            bpy.data.meshes.remove(o.data)                # removes the copy with it
        for o in [o for role in roles for o in role_objects(role)]:
            me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
            me.transform(o.matrix_world)
            me.materials.clear()
            bm = bmesh.new()
            bm.from_mesh(me)
            closed = bool(bm.faces) and all(e.is_manifold for e in bm.edges)
            if closed:
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
                bm.to_mesh(me)
                if Paint.latest and Paint.latest.scene == bpy.context.scene.name:
                    Paint.latest.on(me)
            bm.free()
            if closed:                                    # flat planes have no inside
                col.objects.link(bpy.data.objects.new("Part: " + o.name, me))
            else:
                bpy.data.meshes.remove(me)
        if mod is None:
            mod = ob.modifiers.new(title, 'BOOLEAN')
        mod.operation, mod.operand_type = how, 'COLLECTION'
        mod.solver = 'MANIFOLD' if watertight(ob.data) else 'EXACT'   # 50x faster if allowed
        mod.collection = col
        ob.modifiers.move(ob.modifiers.find(title), len(ob.modifiers) - 1)


def show_cuts(s, visible=True):
    """The joins and cuts are slow, so they are only on when no job is running."""
    ob = in_scene(RESULT)
    visible = visible and bool(ob and ob.get("topo_finished", True))
    for title, on in (("Add Exact Areas", s.exact), ("Cut Keep Empty", True)):
        mod = ob.modifiers.get(title) if ob else None
        if mod:
            mod.show_viewport = mod.show_render = bool(on and visible and mod.collection
                                                       and len(mod.collection.objects))


@on_main
def show_view(blocks=None):
    """Voxel view: a stand-in object made of blocks, with the real part hidden behind it."""
    part, old = in_scene(RESULT), in_scene(BLOCKS)
    want = bool(part) and "topo_density" in part and bpy.context.scene.topo.view == 'VOXELS'
    if want:
        if blocks is None:
            grid, place, _ = recall()
            blocks = block_faces(grid >= 0.5, place)
        if old is None:
            old = bpy.data.objects.new(BLOCKS, bpy.data.meshes.new(BLOCKS))
            old.color, old.hide_render = part.color, True
            bpy.context.scene.collection.objects.link(old)
        old.data.clear_geometry()
        fill_mesh(old.data, blocks[0] / unit(), blocks[1])
        old.data.shade_flat()                             # sharp blocks; the real part stays smooth
        old.data.update()
    elif old:
        bpy.data.meshes.remove(old.data)                  # removes the object with it
    if part and part.hide_viewport != want and (want or old):
        part.hide_viewport = want
