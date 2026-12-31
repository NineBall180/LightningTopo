# SPDX-License-Identifier: GPL-3.0-or-later
"""The LightningTopo tab"""
import textwrap
import bpy

from ..forecast import forecast
from ..jobs import Running
from ..result.history import history
from ..result.material import stress_node
from ..scene.areas import weight_label
from ..scene.lookup import cm3, grams, in_scene, role_objects, unit
from ..scene.memory import voxel_limit
from ..scene.sizes import sizes
from ..words import GOAL_HELP, RESULT, role_help, role_word, ROLES
from .examples import EXAMPLES


def spell(secs):
    return (f"{secs:.1f} seconds" if secs < 60 else f"{int(secs // 60)} min {int(secs % 60)} s" if secs < 3600
            else f"{int(secs // 3600)} h {int(secs % 3600 // 60)} min")


def note(lay, context, text, icon='NONE'):
    """Small gray text, wrapped to the width of the sidebar."""
    room = max(18, int(context.region.width / (6.6 * context.preferences.system.ui_scale)) - 7 - 3 * (icon != 'NONE'))
    col, first = lay.column(align=True), True
    col.scale_y = 0.75
    for part in textwrap.wrap(text, room):
        col.label(text=part, icon=icon if first else 'BLANK1' if icon != 'NONE' else 'NONE')
        first = False


def section(lay, name, text, icon='NONE', closed=False):
    head, body = lay.panel("topo_" + name, default_closed=closed)
    head.label(text=text, icon=icon)
    return body


class TOPO_PT_panel(bpy.types.Panel):
    bl_label, bl_idname = "LightningTopo", "TOPO_PT_panel"
    bl_space_type, bl_region_type, bl_category = 'VIEW_3D', 'UI', "LightningTopo"

    def draw(self, context):
        s, lay = context.scene.topo, self.layout
        used, part = any(role_objects(r) for r in ROLES), in_scene(RESULT)
        row = lay.row()
        row.scale_y = 1.2
        for goal, icon in (('STIFF', 'MODIFIER'), ('HEAT', 'LIGHT_SUN'), ('AIR', 'FORCE_WIND')):
            row.prop_enum(s, "goal", goal, icon=icon)
        note(lay, context, GOAL_HELP[s.goal])

        body = section(lay, "examples", "More examples", 'PRESET', True) if used else lay.box()
        if body:
            if not used:
                body.label(text="New here? Open an example", icon='LIGHT')
            col = body.column(align=True)
            for k, v in EXAMPLES[s.goal].items():
                col.operator("topo.example", text=v[0], icon='SCENE_DATA').kind = k
            note(body, context, "Each opens in its own new scene" if used else "Or make your own in 3 steps:")

        need = [r for r in {'STIFF': ('DESIGN', 'FIXED', 'LOAD'), 'HEAT': ('DESIGN', 'FIXED'), 'AIR': ('SOLID', 'DESIGN')}[s.goal]]
        loads = role_objects('LOAD')
        afloat = s.goal == 'STIFF' and loads and all(o.to_push in ('OUTSIDE', 'ALL') for o in loads)
        missing = [r for r in need if not role_objects(r) and not (r == 'FIXED' and afloat)]
        body = section(lay, "areas", "1. Mark the areas")
        if body:
            self.draw_areas(context, body, s, need, missing)
        body = section(lay, "material", "2. Choose the material")
        if body:
            self.draw_material(context, body, s)

        head, body = lay.panel("topo_go", default_closed=False)
        head.label(text="3. Grow the part")
        if body:
            if missing:
                word = role_word(s, missing[0])
                note(body, context, f"First add {'an' if word[0] in 'AEIOU' else 'a'} {word.lower()} in step 1", 'INFO')
            job = Running.job
            col = body.column()
            col.scale_y = 1.6
            if job:
                col.progress(factor=job.progress, text="Finishing..." if job.finishing else f"{job.progress:.0%}")
                col.operator("topo.stop", icon='CANCEL')
            else:
                col.enabled = not missing
                col.operator("topo.run", text="Optimize", icon='PLAY')
            if not missing and not job:
                count, grid, secs = forecast(s)
                if grid > voxel_limit(s):
                    note(body, context, f"Too detailed: {grid / 1e6:.1f} million voxels, and there is room for "
                         f"{voxel_limit(s) / 1e6:.1f} million. Use a larger voxel size", 'ERROR')
                elif count:
                    note(body, context, "Takes up to " + (f"{secs:.0f} seconds" if secs < 90 else f"{secs / 60:.0f} minutes"
                         if secs < 5400 else f"{secs / 3600:.1f} hours"))
            if not s.live and Running.busy:
                body.operator("topo.show", icon='FILE_REFRESH')
            if s.status != "Ready":
                note(body.box(), context, s.status)

        if part and "topo_density" in part:
            body = section(lay, "result", "Result")
            if body:
                self.draw_result(context, body, s, part)
        past = history()
        if past:
            body = section(lay, "history", f"Earlier shapes ({len(past)})", 'RECOVER_LAST', closed=True)
            if body:
                note(body, context, "Each Optimize keeps the shape before it. Click an eye to look at one")
                col = body.column(align=True)
                for o in past:
                    row, seen = col.row(align=True), not o.hide_get()
                    for action, icon in (('SHOW', 'HIDE_OFF' if seen else 'HIDE_ON'), (None, None), ('DELETE', 'X')):
                        if action is None:
                            row.prop(o, "name", text="")
                            continue
                        op = row.operator("topo.past", text="", icon=icon, depress=seen and action == 'SHOW')
                        op.name, op.action = o.name, action
                body.operator("topo.past", text="Delete all", icon='TRASH').action = 'CLEAR'
        body = section(lay, "display", "Show in the 3D view", 'RESTRICT_VIEW_OFF', closed=True)
        if body:
            if s.goal != 'HEAT':
                body.prop(s, "show_force", text="Wind arrows" if s.goal == 'AIR' else "Force arrows", icon='EMPTY_SINGLE_ARROW')
            body.prop(s, "show_material", icon='CUBE')

    def draw_areas(self, context, lay, s, need, missing):
        def area(lay, role):
            count, word = len(role_objects(role)), role_word(s, role)
            row = lay.split(factor=0.46, align=True)
            row.label(text=f"{word} ({count})" if count > 1 else word, icon='CHECKMARK' if count else 'LAYER_USED')
            row = row.row(align=True)
            for text, picked, icon in (("New", False, 'ADD'), ("Selected", True, 'NONE')):
                op = row.operator("topo.area", text=text, icon=icon)
                op.role, op.selected = role, picked
            if not count:
                note(lay, context, role_help(s, role), 'BLANK1')

        if s.goal == 'HEAT':
            lay.label(text="Where should the heat go?")
            col = lay.column(align=True)
            col.prop_enum(s, "heat_way", 'SPREAD', icon='FULLSCREEN_ENTER')
            col.prop_enum(s, "heat_way", 'DRAIN', icon='FULLSCREEN_EXIT')
        if missing:
            note(lay, context, "New adds a box for you to move and scale. Selected uses objects you already made.")
        for role in need:
            area(lay, role)
        if s.goal == 'AIR':
            lay.label(text="The wind blows toward")
            col = lay.column(align=True)
            for i, axis in enumerate("XYZ"):
                col.prop(s, "wind", index=i, text=axis)
        ob = context.object
        if s.goal != 'AIR' and ob and ob in role_objects('LOAD'):
            self.draw_load(context, lay.box(), s, ob)
        elif s.goal == 'STIFF' and role_objects('LOAD'):
            note(lay, context, "Click a load in the 3D view to set how hard it pushes", 'INFO')
        body = section(lay, "optional", "Optional areas", closed=True)
        if body:
            for role in ROLES:
                if role not in need and role_word(s, role):
                    area(body, role)
            if s.goal != 'AIR' and role_objects('LOAD') and role_objects('FIXED'):
                body.separator()
                body.label(text="Resize the design space to fit")
                body.row().prop(s, "fit_shape", expand=True)
                body.prop(s, "margin", slider=True)
                body.operator("topo.fit", text="Fit around the areas", icon='FULLSCREEN_EXIT')

    def draw_load(self, context, box, s, ob):
        box.label(text=ob.name, icon='OBJECT_DATA')
        if s.goal == 'HEAT':
            box.prop(ob, "to_heat")
            return
        box.prop(ob, "to_push", text="")
        if ob.to_push == 'WEIGHT':
            box.prop(ob, "to_density")
            note(box, context, weight_label(ob))
        elif ob.to_push == 'DIRECTION':
            box.label(text="Force in newtons")
            col = box.column(align=True)
            for i, axis in enumerate("XYZ"):
                col.prop(ob, "to_force", index=i, text=axis)
            note(box, context, "10 N is the weight of about 1 kg. A minus on Z pushes down")
        else:
            box.prop(ob, "to_pressure")
            note(box, context, "0.1 MPa is 1 bar, or 10 m of water"
                 + ("" if role_objects('FIXED') else ". Nothing is fixed, so it must push from all sides"))
        if ob.to_push in ('DIRECTION', 'WEIGHT'):
            box.prop(ob, "to_clear")

    def draw_material(self, context, lay, s):
        voxel, amount, radius = sizes(s)
        design = role_objects('DESIGN')
        if s.auto:
            lay.prop(s, "fill", slider=True)
            if design:
                note(lay, context, f"Up to {cm3(amount)} ({grams(amount * s.density)}), plus the solid areas")
            lay.label(text="Detail")
            lay.row().prop(s, "detail", expand=True)
            if s.goal != 'AIR':
                lay.prop(s, "strut", slider=True)
                if design and s.detail == 'DRAFT' and s.strut < 2.3 and radius < 1.51 * voxel:
                    note(lay, context, "Draft voxels are too big for struts this thin. Pick Normal or Fine", 'INFO')
        else:
            lay.prop(s, "amount")
            note(lay, context, f"Up to {grams(amount * s.density)}, plus the solid areas")
            row = lay.row(align=True)
            row.prop(s, "voxel")
            row.operator("topo.most_voxels", icon='MEMORY')
            if s.goal != 'AIR':
                lay.prop(s, "min_radius")
        if s.goal == 'HEAT':
            if not role_objects('LOAD'):
                lay.prop(s, "heat")
            lay.prop(s, "conduct")
        if s.goal == 'STIFF' and len(role_objects('LOAD')) > 1:
            lay.prop(s, "separate")
        if s.goal != 'AIR':
            lay.prop(s, "printable")
            if s.printable:
                lay.prop(s, "overhang", slider=True)
        if s.goal == 'STIFF':
            lay.prop(s, "balance")
            if s.balance:
                box = lay.box()
                box.prop(s, "balance_strength", slider=True)
                loads, feet = role_objects('LOAD'), role_objects('FIXED')
                own = sum(o.to_push == 'WEIGHT' for o in loads)
                if own < len(loads) or not own:
                    box.prop(s, "balance_loads")
                if own:
                    note(box, context, f"Includes {own} load{'s' if own > 1 else ''} by weight")
                if context.object in feet:
                    box.prop(context.object, "to_foot", text=f"'{context.object.name}' is a foot")
                feet = [o for o in feet if o.to_foot] or feet
                note(box, context, f"Stands on: {feet[0].name if len(feet) == 1 else f'{len(feet)} fixed areas'}" if feet
                     else "Add a fixed area for it to stand on")
        more = section(lay, "more_options", "Advanced", closed=True)
        if more:
            more.prop(s, "auto")
            if s.auto and design:
                note(more, context, f"Voxels {voxel:.3g} mm" + (f", struts {radius:.3g} mm" if s.goal != 'AIR' else ""))
            for p in ("density", "iterations", "exact", "use_gpu", "coarse", "live", "auto_finish"):
                if s.goal != 'AIR' or p not in ("use_gpu", "coarse"):
                    more.prop(s, p)
            if design:
                note(more, context, f"{forecast(s)[0]:,} voxels. Your computer has room for {voxel_limit(s) / 1e6:.1f} million")

    def draw_result(self, context, lay, s, part):
        heat, painted = s.goal == 'HEAT', "Stress" in part.data.color_attributes
        if "topo_seconds" in part and not Running.busy:
            lay.label(text="Made in " + spell(part["topo_seconds"]), icon='TIME')
        row = lay.row(align=True)
        for v, text, icon in (('SMOOTH', "Smooth", 'MESH_UVSPHERE'), ('VOXELS', "Voxels", 'MESH_GRID'), ('STRESS', "Heat" if heat else "Stress", 'COLOR')):
            if v != 'STRESS' or s.goal != 'AIR':
                row.prop_enum(s, "view", v, text=text, icon=icon)
        if s.view == 'STRESS' and s.goal != 'AIR':
            top = f"{part.get('topo_stress', 0):.2g}"
            note(lay, context, "Press Finish part to work out the colors" if not painted else
                 f"Red is the hot part. Blue is {top} degrees cooler" if heat and part.get("topo_way") == 'HEAT' else
                 f"Blue is the cold side. Red is {top} degrees warmer" if heat else
                 f"Blue works least, red works hardest ({top} MPa or more)")
            if painted:
                on = stress_node(part) is not None
                lay.operator("topo.color", text="Used in material" if on else "Use in material", icon='MATERIAL', depress=on)
                if on:
                    note(lay, context, "Shows in Material Preview, Rendered view and renders")
        if not part.get("topo_finished", True) or not painted and s.goal != 'AIR':
            lay.operator("topo.run", text="Finish part", icon='CHECKMARK').more = -1
        note(lay, context, "Not quite right yet? Keep going from here:")
        row = lay.row(align=True)
        row.prop(s, "more")
        row.operator("topo.run", text="Improve", icon='FF').more = s.more
        if part.get("topo_finished"):
            col = lay.column()
            col.scale_y = 1.2
            col.operator("topo.export", icon='EXPORT')
            note(lay, context, "Size " + " x ".join(f"{v * unit():.4g}" for v in part.dimensions) + " mm")
