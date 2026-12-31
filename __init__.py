# SPDX-License-Identifier: GPL-3.0-or-later
"""
LIGHTNINGTOPO  -  3D View > press N > "Topology" tab

New here? Press one of the examples at the top of the tab, then Optimize.

An object's COLLECTION decides what it does:
    TO Design Space   the block of space the part may occupy
    TO Fixed          held still (screws, welds, glued faces)
    TO Loads          pushed on; each object has its own Force in newtons
    TO Keep Solid     always material
    TO Keep Empty     never material (screw holes, tool access)

Areas can be any closed mesh, moved / rotated / scaled freely, or a flat plane.
Only the part that overlaps the design space counts. Fixed and load areas are
automatically kept solid. Any scene units work: sizes are shown in real millimetres.

Not happy with the shape? "Improve" continues from where it stopped. You can
change Material, Strut radius, forces or areas first; it adapts the current shape.

GOALS (top of the panel)
    Strong    carry the loads. A load can push one way, or press on its whole surface.
              Balance over the foot keeps the centre of mass above the fixed areas.
              Balance strength sets how strongly the body may swell towards the light side.
              Printable without supports keeps overhangs at least as steep as you set (45 degrees).
    Heat      grow branches that carry heat. From a hot part, such as a chip, out to everywhere
              around it; or from heat sources (or everywhere) to a cold side.
    Airflow   put the object in Keep Solid; it gets a nose and tail that lower its drag. Good for
              comparing shapes, not for exact drag numbers.

Method: SIMP. Every small cube (voxel) has a density x from 0 to 1 and stiffness
x^3. Each step: (1) solve K u = f for how the part bends, (2) measure how hard
each voxel works, (3) move material from idle voxels to busy ones.
"""
import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, PointerProperty

from .jobs import Running
from .old_files import keep_old_sizes, silence_old_scripts
from .scene.clearance import clear_changed
from .ui.examples import TOPO_OT_example
from .ui.overlay import draw_arrows
from .ui.panel import TOPO_PT_panel
from .ui.run_buttons import TOPO_OT_most, TOPO_OT_run, TOPO_OT_show, TOPO_OT_stop
from .ui.settings import TopoSettings
from .ui.shapes import TOPO_OT_area
from .ui.tools import TOPO_OT_export, TOPO_OT_fit, TOPO_OT_past


CLASSES = (TopoSettings, TOPO_OT_area, TOPO_OT_example, TOPO_OT_past, TOPO_OT_export, TOPO_OT_stop, TOPO_OT_fit, TOPO_OT_run, TOPO_OT_show, TOPO_OT_most, TOPO_PT_panel)
OBJECT_PROPS = ("to_force", "to_push", "to_pressure", "to_density", "to_foot", "to_heat", "to_clear")
drawing = []                                              # Blender forgets driver_namespace when a file opens


def clean_up():
    """Remove what this copy, or an older one that ran as a script, has registered."""
    names = bpy.app.driver_namespace
    old = names.pop("topo_arrows", None)
    for handle in {id(h): h for h in (old, *drawing) if h}.values():
        try:
            bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
        except ValueError:                                # already gone
            pass
    drawing.clear()
    for c in dict.fromkeys((*names.pop("topo_classes", ()), *CLASSES)):
        if getattr(c, "is_registered", False):
            bpy.utils.unregister_class(c)


@persistent
def file_opened(*_):
    """Older files carry the optimizer as a script that starts by itself: this one takes over."""
    names = bpy.app.driver_namespace
    if names.get("topo_classes", CLASSES) is not CLASSES or not all(c.is_registered for c in CLASSES):
        register()
    names["topo_classes"] = CLASSES
    if drawing:
        names["topo_arrows"] = drawing[0]
    silence_old_scripts()
    keep_old_sizes()
    draw_arrows.scene = ""                                # look at the shading of this file again


def unregister():
    if Running.job:
        Running.job.dead = True
    if file_opened in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(file_opened)
    clean_up()
    for owner, props in ((bpy.types.Scene, ("topo",)), (bpy.types.Object, OBJECT_PROPS)):
        for p in props:
            if hasattr(owner, p):
                delattr(owner, p)


def register():
    clean_up()
    silence_old_scripts()
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.app.driver_namespace["topo_classes"] = CLASSES
    bpy.types.Scene.topo = PointerProperty(type=TopoSettings)
    bpy.types.Object.to_force = FloatVectorProperty(name="Force", default=(0, 0, -100), size=3,
        update=clear_changed,
        description="Total push in newtons along world X, Y, Z. Negative Z is down")
    bpy.types.Object.to_push = EnumProperty(name="Push", default='DIRECTION', update=clear_changed, items=[
        ('DIRECTION', "One direction", "The whole force pushes one way"),
        ('WEIGHT', "Its own weight", "Gravity on this object: its volume x its density. Balancing counts it too"),
        ('OUTSIDE', "Pressure, outside", "Pushes straight onto every face that looks outwards, like deep water"),
        ('ALL', "Pressure, all faces", "Also on inner faces. For flat or open shapes, or the inside of a tank")])
    bpy.types.Object.to_pressure = FloatProperty(name="Pressure (MPa)", default=0.1, precision=3, update=clear_changed,
        description="Newtons per mm2. 0.1 is 1 bar, or 10 m of water. Negative pulls outwards")
    bpy.types.Object.to_density = FloatProperty(name="Density (g/cm3)", default=1.24, min=0.001, precision=2,
        description="What this object is made of. PLA plastic 1.24, water 1, wood 0.6, glass 2.5, "
                    "aluminium 2.7, steel 7.85. For a hollow object, use its average")
    bpy.types.Object.to_foot = BoolProperty(name="This is a foot", default=False,
        description="Balance over the marked fixed areas only. With none marked, all of them count")
    bpy.types.Object.to_heat = FloatProperty(name="Heat (W)", default=10, min=0, description="Total heat this area gives off")
    bpy.types.Object.to_clear = BoolProperty(name="Keep clear where force comes from", default=False,
        update=clear_changed,
        description="No material on the side the force comes from, such as above a shelf")
    if not bpy.app.background:
        drawing.append(bpy.types.SpaceView3D.draw_handler_add(draw_arrows, (), 'WINDOW', 'POST_VIEW'))
        bpy.app.driver_namespace["topo_arrows"] = drawing[0]
    if file_opened not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(file_opened)
    try:
        keep_old_sizes()
    except AttributeError:                                # Blender is still starting: just after
        bpy.app.timers.register(lambda: keep_old_sizes() if hasattr(bpy.types.Scene, "topo") else None, first_interval=0)
