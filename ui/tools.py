# SPDX-License-Identifier: GPL-3.0-or-later
"""Buttons for earlier shapes, export and fitting the design space"""
import re
import bpy, bmesh
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from mathutils import Matrix

from ..jobs import Running
from ..result.history import history, show_past
from ..result.material import add_stress, remove_stress, stress_node
from ..scene.lookup import cm3, in_scene, role_objects, solid_volume, unit, world
from ..simulation.elements import CORNERS
from ..words import RESULT
from .shapes import pick


class TOPO_OT_past(bpy.types.Operator):
    """Earlier shapes"""
    bl_idname, bl_label = "topo.past", "Earlier Shape"
    bl_options = {'REGISTER', 'UNDO'}
    name: StringProperty()
    action: EnumProperty(items=[('SHOW', "Show", ""), ('DELETE', "Delete", ""), ('CLEAR', "Delete all", "")])

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and not Running.busy

    @classmethod
    def description(cls, context, props):
        return {'SHOW': "Look at this shape instead of the newest one. Click again to go back",
                'DELETE': "Delete this earlier shape", 'CLEAR': "Delete every earlier shape in this scene"}[props.action]

    def execute(self, context):
        for o in history():
            if self.action == 'CLEAR' or o.name == self.name:
                if self.action == 'SHOW':
                    show_past(None if not o.hide_get() else o)
                    break
                if not o.hide_get():
                    show_past()
                bpy.data.meshes.remove(o.data)            # removes the object with it
        return {'FINISHED'}


class TOPO_OT_colour(bpy.types.Operator):
    """Use the stress colours as the Base Color of the part's material, so they show in renders. The rest of your material stays as it is. Click again to undo"""
    bl_idname, bl_label = "topo.colour", "Use in Material"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        part = in_scene(RESULT)
        return not Running.busy and part is not None and "Stress" in part.data.color_attributes

    def execute(self, context):
        part = in_scene(RESULT)
        try:
            (remove_stress if stress_node(part) else add_stress)(part)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        return {'FINISHED'}


class TOPO_OT_export(bpy.types.Operator):
    """Save the finished part as an STL file at its real size, for your 3D printing program"""
    bl_idname, bl_label = "topo.export", "Export for 3D printing"
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.stl", options={'HIDDEN'})
    check_existing: BoolProperty(default=True, options={'HIDDEN'})
    longest: FloatProperty(name="Longest side (mm)", default=0, min=0, precision=1,
        description="Change this to print the part larger or smaller. It is filled in with the real size")

    @staticmethod
    def shown():
        return next((o for o in history() if not o.hide_get()), None) or in_scene(RESULT)

    def draw(self, context):
        self.layout.prop(self, "longest")

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and not Running.busy and in_scene(RESULT) is not None

    def invoke(self, context, event):
        self.longest = max(self.shown().dimensions) * unit()
        name = re.sub(r"[^\w -]", "", context.scene.name if context.scene.name != "Scene" else "") or "Optimized part"
        self.filepath = bpy.path.abspath("//" if bpy.data.filepath else "") + name + ".stl"
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        part, chosen, active = self.shown(), context.selected_objects, context.view_layer.objects.active
        hidden = part.hide_viewport, part.hide_get()
        part.hide_viewport = False                        # it is hidden in the Voxels view
        part.hide_set(False)
        pick(context, part)
        context.view_layer.update()
        real = max(part.dimensions) * unit()
        scale = unit() * (self.longest / real if self.longest and real else 1)
        path = bpy.path.ensure_ext(bpy.path.abspath(self.filepath), ".stl")
        try:                                              # printing programs read STL as millimetres
            secret, part.hide_render = part.hide_render, False    # the exporter skips what renders skip
            try:
                bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True, apply_modifiers=True,
                                      use_scene_unit=False, global_scale=scale)
            finally:
                part.hide_render = secret
        finally:
            size = part.dimensions * scale
            part.select_set(False)
            part.hide_set(hidden[1])
            part.hide_viewport = hidden[0]
            for o in chosen:
                o.select_set(True)
            context.view_layer.objects.active = active
        self.report({'INFO'}, f"Saved {path}: {' x '.join(f'{v:.4g}' for v in size)} mm")
        return {'FINISHED'}


def fitted_mesh(pts, shape, margin, voxel):
    """Smallest box or convex hull around pts, grown by margin on every side."""
    lo, hi = pts.min(0), pts.max(0)
    mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2 + margin, voxel / 2)
    if shape == 'BOX':
        pts = mid + (CORNERS * 2 - 1) * half
    else:
        # Half a voxel extra, so the stepped voxel edge does not nibble at the areas,
        # but never past the box: both shapes then use exactly the same voxel grid.
        ball = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                         if i or j or k], float)
        ball *= (margin + voxel / 2) / np.linalg.norm(ball, axis=1)[:, None]
        pts = (pts[:, None] + ball[None]).reshape(-1, 3)
        pts = np.clip(pts, mid - half, mid + half)
    bm = bmesh.new()
    for p in pts:
        bm.verts.new(p)
    out = bmesh.ops.convex_hull(bm, input=bm.verts)
    bmesh.ops.delete(bm, geom=list({v for k in ("geom_interior", "geom_unused") for v in out[k]
                                    if isinstance(v, bmesh.types.BMVert)}), context='VERTS')
    bmesh.ops.dissolve_limit(bm, angle_limit=0.001, verts=bm.verts, edges=bm.edges)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Design space")
    bm.to_mesh(me)
    bm.free()
    return me


class TOPO_OT_fit(bpy.types.Operator):
    """Shrink the design space around every load and fixed area, plus the margin"""
    bl_idname, bl_label = "topo.fit", "Fit Design Space"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and not Running.busy

    def execute(self, context):
        if not role_objects('LOAD') or not role_objects('FIXED'):
            self.report({'WARNING'}, "Add at least one load and one fixed area first")
            return {'CANCELLED'}
        design = role_objects('DESIGN')
        if len(design) > 1:
            self.report({'WARNING'}, "There are several design spaces: keep just one, then try again")
            return {'CANCELLED'}
        deps, pts = context.evaluated_depsgraph_get(), []
        for o in role_objects('LOAD') + role_objects('FIXED'):
            ev = o.evaluated_get(deps)                    # real corners, so rotation is exact
            place = world(o)
            pts += [place @ v.co for v in ev.to_mesh().vertices]
            ev.to_mesh_clear()
        s = context.scene.topo
        pts = np.array(pts)
        new = fitted_mesh(pts, s.fit_shape, s.margin, np.ptp(pts, axis=0).max() / 60 if s.auto else s.voxel)
        after = solid_volume(new)
        new.transform(Matrix.Scale(1 / unit(), 4))
        before = sum(solid_volume(o.data, world(o)) for o in design)
        if not design:
            active, chosen = context.view_layer.objects.active, context.selected_objects
            bpy.ops.topo.area(role='DESIGN', selected=False)
            design = role_objects('DESIGN')
            design[0].select_set(False)
            for o in chosen:
                o.select_set(True)
            context.view_layer.objects.active = active
        ob = design[0]
        old, ob.data = ob.data, new
        if not old.users:
            bpy.data.meshes.remove(old)
        ob.matrix_world.identity()
        self.report({'INFO'}, f"Design space {cm3(after / 1000)} (was {cm3(before / 1000)})")
        return {'FINISHED'}
