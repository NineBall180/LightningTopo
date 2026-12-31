# SPDX-License-Identifier: GPL-3.0-or-later
"""Earlier shapes, kept in a collection"""
import bpy

from ..jobs import on_main
from ..scene.lookup import in_scene, same_name
from ..words import BLOCKS, RESULT
from .meshes import watertight


HISTORY = "TO History"


def history():
    """Earlier shapes of this scene, newest first."""
    col = next((c for c in bpy.context.scene.collection.children_recursive if same_name(c, HISTORY)), None)
    return sorted(col.objects, key=lambda o: -o.get("topo_number", 0)) if col else []


def show_past(ob=None):
    """Show one earlier shape in place of the part, or the part itself again."""
    for o in history():
        o.hide_set(o != ob)
    for name in (RESULT, BLOCKS):
        part = in_scene(name)
        if part:
            part.hide_set(ob is not None)


@on_main
def keep_old_shape():
    """Before a new run replaces the part, put a copy of it in the history collection."""
    part = in_scene(RESULT)
    show_past()
    if part is None or not len(part.data.polygons):
        return
    hidden, part.hide_viewport = part.hide_viewport, False    # hidden objects are not worked out
    for mod in part.modifiers:                            # parts from early versions cut their holes the slow way
        if (mod.type == 'BOOLEAN' and mod.solver == 'EXACT' and mod.collection and watertight(part.data)
                and all(o.type == 'MESH' and watertight(o.data) for o in mod.collection.all_objects)):
            mod.solver = 'MANIFOLD'
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    me = bpy.data.meshes.new_from_object(part.evaluated_get(deps), depsgraph=deps)   # with its holes cut
    part.hide_viewport = hidden
    col = next((c for c in bpy.context.scene.collection.children_recursive if same_name(c, HISTORY)), None)
    if col is None:
        col = bpy.data.collections.new(HISTORY)
        bpy.context.scene.collection.children.link(col)
    n = max((o.get("topo_number", 0) for o in col.objects), default=0) + 1
    old = bpy.data.objects.new(f"Shape {n}: {part.get('topo_note', 'not finished')}", me)
    me.name, old["topo_number"], old.color, old.hide_render = old.name, n, part.color, True
    old.matrix_world = part.matrix_world
    col.objects.link(old)
    bpy.context.view_layer.update()
    old.hide_set(True)
    if "topo_note" in part:
        del part["topo_note"]
