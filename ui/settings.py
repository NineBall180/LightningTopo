# SPDX-License-Identifier: GPL-3.0-or-later
"""The settings kept with each scene, and what happens when one changes"""
import math
import bpy
from bpy.props import (
    BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty)

from ..jobs import Running
from ..result.looks import freeze_shapes, show_areas, show_cuts, show_view
from ..scene.clearance import update_clearances
from ..scene.lookup import in_scene, role_objects
from ..scene.sizes import auto_sizes
from ..words import RESULT, role_color, ROLES


def view_changed(s, context):
    if s.id_data != bpy.context.scene:                    # another scene: it is put right when you go there
        return
    show_view()
    show_areas(s)
    for screen in bpy.data.screens:
        for space in (a.spaces.active for a in screen.areas if a.type == 'VIEW_3D'):
            space.shading.color_type = 'VERTEX' if s.view == 'STRESS' else 'OBJECT'


def fit_view(s):
    """Airflow has no stress to show, so it uses the smooth view."""
    if s.goal == 'AIR' and s.view == 'STRESS':
        s.was_stress, s.view = True, 'SMOOTH'
    elif s.goal != 'AIR' and s.was_stress:
        s.was_stress = False
        if s.view == 'SMOOTH':
            s.view = 'STRESS'


def goal_changed(s, context):
    if s.id_data != bpy.context.scene:                    # another scene, set from a script
        return
    for role in ('FIXED', 'LOAD'):                        # hot is red and cold is blue
        for o in role_objects(role):
            o.color = role_color(s, role)
    fit_view(s)
    show_areas(s)
    update_clearances(s)
    redraw_views()


def match_shading(setup=False):
    """After switching scenes: show stress colors only where the Stress view is on. Scenes without
    a part or areas are left alone. With setup, also change the look a new file starts with."""
    for w in bpy.context.window_manager.windows:
        with bpy.context.temp_override(window=w, scene=w.scene):
            if not in_scene(RESULT) and not any(role_objects(r) for r in ROLES):
                continue
            show_areas(w.scene.topo)
        want = 'VERTEX' if w.scene.topo.view == 'STRESS' else 'OBJECT'
        for space in (a.spaces.active for a in w.screen.areas if a.type == 'VIEW_3D'):
            if space.shading.color_type != want and space.shading.color_type in ('VERTEX', 'OBJECT', 'MATERIAL')[:3 if setup else 2]:
                space.shading.color_type = want


def redraw_views():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == 'VIEW_3D':
                a.tag_redraw()


def exact_changed(s, context):
    show_areas(s)
    ob = in_scene(RESULT)
    if ob and "Add Exact Areas" not in ob.modifiers and not Running.busy:
        freeze_shapes()
    show_cuts(s, not Running.busy)


def auto_changed(s, context):
    """Switched off: carry on from the sizes that were chosen."""
    found = not s.auto and auto_sizes(s)
    if found:
        s.voxel, s.amount, s.min_radius = found
    redraw_views()


class TopoSettings(bpy.types.PropertyGroup):
    auto: BoolProperty(name="Choose sizes for me", default=True, update=auto_changed,
        description="Pick the voxel size, strut radius and amount of material to suit the design space, "
                    "however big it is. Uncheck to set them yourself")
    detail: EnumProperty(name="Detail", default='NORMAL', items=[
        ('DRAFT', "Draft", "A quick look: 50,000 voxels"),
        ('NORMAL', "Normal", "Good for most parts: 200,000 voxels"),
        ('FINE', "Fine", "Smoother, with finer detail, but slower: 1 million voxels")])
    fill: FloatProperty(name="Material", default=15, min=0.1, max=90, precision=2, step=10, subtype='PERCENTAGE',
        update=lambda self, context: redraw_views(),
        description="Material to spend on the struts, as a share of the design space. Fixed, load and Keep "
                    "solid areas come on top. Lower is lighter, higher is stiffer.")
    strut: FloatProperty(name="Strut radius (x)", default=2.34, min=1.5, max=10, precision=1, step=10,
        update=lambda self, context: redraw_views(),
        description="How thick the branches are. Lower = many thin struts, higher = fewer, thicker ones, which need more material. Counted in "
                    "voxels of the Normal detail, so that the part looks alike at every detail")
    goal: EnumProperty(name="Goal", default='STIFF', update=lambda self, context: goal_changed(self, context), items=[
        ('STIFF', "Strong", "Carry the loads with as little bending as possible"),
        ('HEAT', "Heat", "Carry heat away through tree-like branches"),
        ('AIR', "Airflow", "Cover an object with a shape that slips through the air more easily")])
    balance: BoolProperty(name="Balance over the foot", default=False,
        description="Place the material so that the part's center of mass is straight above the foot, so it "
                    "stands by itself. The foot is every fixed area, unless you mark some of them")
    balance_loads: BoolProperty(name="Count the loads' weight too", default=False,
        description="Treat downward forces as weights resting on the part, so it also balances while loaded. "
                    "Heavy loads far from the foot may be impossible to balance")
    printable: BoolProperty(name="Printable without supports", default=False,
        description="Only shapes a 3D printer can build upward (Z) with nothing in the air: no overhang is "
                    "flatter than the steepness you set. With balancing on, the bed touches only the foot. Costs some stiffness")
    overhang: FloatProperty(name="Min. steepness", default=math.radians(45), min=math.radians(30),
        max=math.radians(80), subtype='ANGLE', precision=0, step=100,
        description="The flattest overhang your printer can manage, measured from the bed: 90 is straight up. Lower "
                    "gives the shape more freedom, higher prints more safely. Most printers manage 45")
    balance_strength: FloatProperty(name="Balance strength", default=0.5, min=0, max=1, subtype='FACTOR',
        description="How strongly the body may swell toward the light side, and how close to the middle of the foot the center "
                    "of mass must be. Higher grows further out and stands more safely, but costs stiffness. "
                    "0 only shifts the material that is there, without growing extra weight")
    heat_way: EnumProperty(name="Heat goes", default='SPREAD', update=lambda self, context: goal_changed(self, context), items=[
        ('SPREAD', "Away from a hot part", "Like a chip cooler: the heat starts at the hot part and spreads out through the branches"),
        ('DRAIN', "To a cold side", "Like parts bolted to a cold plate: heat from the sources, or from everywhere, runs to the cold side")])
    heat: FloatProperty(name="Heat (W)", default=10, min=0.001, soft_max=1000,
        description="How much heat has to be carried. A laptop chip makes about 15 W, a desktop chip about 100 W. "
                    "It changes the temperatures, not the shape")
    show_force: BoolProperty(name="Force and wind arrows", default=True, update=lambda self, context: redraw_views(),
        description="Red arrows show which way each load pushes. In Airflow, blue arrows show the wind")
    show_material: BoolProperty(name="Material cube", default=False, update=lambda self, context: redraw_views(),
        description="A green cube holding exactly as much material as the part may use, to compare sizes")
    conduct: FloatProperty(name="Conductivity (W/mK)", default=200, min=0.01, soft_max=400,
        description="How well the material carries heat. Aluminum 200, copper 390, steel 45, PLA 0.13")
    wind: FloatVectorProperty(name="Wind", default=(1, 0, 0), size=3, update=lambda self, context: redraw_views(),
        description="The way the air moves, in world X, Y, Z. Only the direction counts")
    voxel: FloatProperty(name="Voxel size (mm)", default=4, min=0.02, soft_max=20,
        description="Smaller = finer detail. Halving it makes 8x the voxels")
    amount: FloatProperty(name="Material (cm3)", default=150, min=0.001, soft_max=10000, precision=2,
        update=lambda self, context: redraw_views(),
        description="Material to spend on the struts. Fixed, load and Keep solid areas come on top")
    density: FloatProperty(name="Density (g/cm3)", default=1.24, min=0.01, soft_max=20,
        description="How heavy your material is. Only used to show grams. PLA 1.24, PETG 1.27, ABS 1.04, aluminum 2.7, steel 7.85")
    min_radius: FloatProperty(name="Strut radius (mm)", default=6, min=0.1, soft_max=50,
        description="How thick the branches are. Larger = fewer, thicker struts. Keep it at 1.5x the voxel size or more")
    iterations: IntProperty(name="Max steps", default=120, min=1, max=500,
        description="A run stops sooner once the part has settled: when hardly any of it still moves")
    separate: BoolProperty(name="Loads act one at a time", default=False,
        description="On: the part must resist each load on its own. Off: all push at once")
    more: IntProperty(name="Steps", default=20, min=1, max=500,
        description="How many extra steps to run from the current shape")
    fit_shape: EnumProperty(name="Fit shape", default='BOX', items=[
        ('BOX', "Box", "Smallest upright box around the loads and fixed areas"),
        ('HULL', "Convex hull", "Shrink-wrap around them: fewer voxels, but less room for deep struts")])
    margin: FloatProperty(name="Margin (mm)", default=0, min=0, soft_max=100,
        description="Extra space on every side when fitting the design space, wall side included")
    exact: BoolProperty(name="Keep exact loads and fixed", default=False,
        update=exact_changed,
        description="Join the original load and fixed shapes onto the part, so thin ones "
                    "survive big voxels. Flat planes have no thickness to add")
    use_gpu: BoolProperty(name="Use graphics card", default=True,
        description="Much faster. The processor is only used when this is unchecked")
    coarse: BoolProperty(name="Start with bigger voxels", default=True,
        description="Find the shape with double-size voxels and extra material, then refine it. "
                    "Much faster. Off: full detail from the first step")
    view: EnumProperty(name="View", default='STRESS', update=view_changed, items=[
        ('SMOOTH', "Smoothed", "The real part, with its smooth surface"),
        ('VOXELS', "Voxels", "The raw blocks the solver works with. The real part is only hidden"),
        ('STRESS', "Stress", "The real part, colored by stress: blue = none, red = most. Solid view only")])
    was_stress: BoolProperty()                             # airflow has no stress to show: go back to it after
    auto_finish: BoolProperty(name="Automatically finish part after run", default=True,
        description="Off: a run ends with its last step, so you can keep iterating. Press "
                    "Finish part when you like the shape")
    live: BoolProperty(name="Update shape every step", default=True,
        description="Off: the part only changes when the run ends or you press Update shape")
    speed_gpu: FloatProperty(default=1)                    # measured / typical step time
    speed_cpu: FloatProperty(default=1)
    speed_air: FloatProperty(default=0)                    # measured airflow voxels per second, 0 = not yet
    status: StringProperty(default="Ready")
