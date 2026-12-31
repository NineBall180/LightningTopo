# SPDX-License-Identifier: GPL-3.0-or-later
"""Adds areas to the scene"""
import math
import bpy, bmesh
import numpy as np
from bpy.props import BoolProperty, EnumProperty
from mathutils import Matrix, Vector

from ..result.looks import show_areas
from ..scene.lookup import role_collection, role_objects, roomy, same_name, unit
from ..words import RESULT, role_colour, role_help, role_word, ROLES
from .settings import match_shading


def give_role(ob, role):
    col, scene = role_collection(role, True), bpy.context.scene
    for c in list(ob.users_collection):
        c.objects.unlink(ob)
    col.objects.link(ob)
    ob.color, ob.hide_render = role_colour(scene.topo, role), True
    ob.display_type = 'WIRE' if role == 'DESIGN' else 'TEXTURED'
    show_areas(scene.topo)
    if not scene.topo.is_property_set("auto"):            # now saved, so this is a new-style scene
        scene.topo.auto, scene.topo.heat_way = scene.topo.auto, scene.topo.heat_way


def new_shape(name, role, lo, hi, shape='BOX', path=(), thick=0):
    """A box, a ball, a bowl or a cylinder along X, Y or Z, between two corners given in Blender units.
    A bowl's wall is as thick as you say.
    With a path of (x, z) points: a bent strip that thick, as wide as the corners are apart along Y."""
    lo, hi = Vector(lo), Vector(hi)
    me, bm = bpy.data.meshes.new(name), bmesh.new()
    if path:
        line = [Vector((x, 0, z)) for x, z in path]
        rows = []
        for i, p in enumerate(line):
            way = (line[min(i + 1, len(line) - 1)] - line[max(i - 1, 0)]).normalized()
            out = Vector((-way.z, 0, way.x)) * thick / 2
            rows.append([bm.verts.new(q) for q in (p - out + Vector((0, lo.y, 0)), p + out + Vector((0, lo.y, 0)),
                                                   p + out + Vector((0, hi.y, 0)), p - out + Vector((0, hi.y, 0)))])
        for a, b in zip(rows, rows[1:]):
            for i in range(4):
                bm.faces.new((a[i], a[(i + 1) % 4], b[(i + 1) % 4], b[i]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        lo = hi = Vector()
    elif shape == 'BALL':
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=0.5)
    elif shape == 'BOWL':                                 # its outline, turned around Z
        wall, turns = thick / (hi.x - lo.x), [math.pi / 2 * i / 16 for i in range(17)]
        line = [(0.5 * math.sin(t), 0.5 - math.cos(t)) for t in turns]
        line += [((0.5 - wall) * math.sin(t), 0.5 - (1 - 2 * wall) * math.cos(t)) for t in reversed(turns)]
        dots = [bm.verts.new((x, 0, z)) for x, z in line]
        edges = [bm.edges.new(pair) for pair in zip(dots, dots[1:])]
        bmesh.ops.spin(bm, geom=dots + edges, axis=(0, 0, 1), steps=48, angle=math.tau)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    elif shape in "XYZ":
        turn = Matrix.Rotation(math.pi / 2, 4, {'X': 'Y', 'Y': 'X', 'Z': 'Z'}[shape])
        bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=0.5, radius2=0.5, depth=1, matrix=turn)
    else:
        bmesh.ops.create_cube(bm, size=1)
    if not path:
        bmesh.ops.scale(bm, vec=hi - lo, verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = (lo + hi) / 2
    bpy.context.scene.collection.objects.link(ob)
    give_role(ob, role)
    return ob


def pick(context, ob):
    for o in context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    context.view_layer.objects.active = ob


def clear_the_view(context, show):
    """Hide the cube every new file starts with (it would swallow the part), and look at the design."""
    cube = context.scene.objects.get("Cube")
    if (cube and cube.type == 'MESH' and len(cube.data.vertices) == 8 and cube.matrix_world == Matrix()
            and max(abs(d - 2) for d in cube.dimensions) < 1e-5 and not cube.modifiers
            and not any(cube in role_objects(r) for r in ROLES)):
        cube.hide_set(True)
    context.view_layer.update()
    active = context.view_layer.objects.active
    pick(context, show)
    for area in context.screen.areas if context.screen and not bpy.app.background else ():
        if area.type == 'VIEW_3D':
            view = area.spaces.active.region_3d
            pts = np.array([show.matrix_world @ Vector(c) for c in show.bound_box])
            view.view_perspective = 'PERSP'
            view.view_location = Vector((pts.min(0) + pts.max(0)) / 2)
            view.view_distance = 3.2 * float(np.ptp(pts, axis=0).max())
    if active and active.visible_get():
        pick(context, active)


class TOPO_OT_area(bpy.types.Operator):
    """Mark an area"""
    bl_idname, bl_label = "topo.area", "Set Area"
    bl_options = {'REGISTER', 'UNDO'}
    role: EnumProperty(items=[(k, v[1], "") for k, v in ROLES.items()])
    selected: BoolProperty()

    @classmethod
    def description(cls, context, props):
        s = context.scene.topo
        word = role_word(s, props.role) or ROLES[props.role][1]
        return (f"Use the objects you have selected as: {word}" if props.selected else
                f"Add a box as: {word}. Move and scale it into place. It appears at the 3D cursor if you moved that"
                ) + f".\n{role_help(s, props.role)}"

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        label = role_word(context.scene.topo, self.role) or ROLES[self.role][1]
        if self.selected:
            objs = [o for o in context.selected_objects if o.type == 'MESH' and not same_name(o, RESULT)]
            if not objs:
                self.report({'WARNING'}, "Select a mesh object first")
                return {'CANCELLED'}
            for o in objs:
                give_role(o, self.role)
        else:
            design, at = role_objects('DESIGN'), context.scene.cursor.location.copy()
            if self.role == 'DESIGN' or not design:
                half = Vector((1, 1, 1)) * (0.02 if roomy() else 1 / unit()) * (50 if self.role == 'DESIGN' else 10)
            else:
                pts = np.array([o.matrix_world @ Vector(c) for o in design for c in o.bound_box])
                lo, hi = Vector(pts.min(0)), Vector(pts.max(0))
                side = max(hi - lo) * 0.15
                half = Vector((side, side, side)) / 2
                if self.role in ('FIXED', 'LOAD'):        # a pad on the floor, or on the top
                    half.z = min(half.z / 2, (hi.z - lo.z) / 4)
                if at.length < 1e-9:
                    # Somewhere useful: the middle first, then towards the corners.
                    x, y = ((0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1))[len(role_objects(self.role)) % 5]
                    at, room = (lo + hi) / 2, (hi - lo) / 2 - half
                    at.x, at.y = at.x + x * 0.9 * max(room.x, 0), at.y + y * 0.9 * max(room.y, 0)
                    if self.role in ('FIXED', 'LOAD'):
                        at.z = lo.z + half.z if self.role == 'FIXED' else hi.z - half.z
            ob = new_shape(label, self.role, at - half, at + half)
            pick(context, ob)
            if self.role == 'DESIGN' and not design:
                clear_the_view(context, ob)
        context.view_layer.update()
        match_shading(True)                               # so each kind of area shows its colour
        return {'FINISHED'}
