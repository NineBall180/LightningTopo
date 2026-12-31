# SPDX-License-Identifier: GPL-3.0-or-later
"""The example library"""
import math
import bpy
from bpy.props import EnumProperty
from mathutils import Vector

from ..jobs import Running
from ..scene.lookup import in_scene, role_objects, roomy, unit
from ..words import RESULT, ROLES
from .settings import match_shading
from .shapes import clear_the_view, new_shape, pick


def ring_of_feet(n, far, size, high):
    at = [(far * math.cos(a), far * math.sin(a)) for a in (math.pi / 2 + i * 2 * math.pi / n for i in range(n))]
    return [('FIXED', f"Foot {i + 1}", (x - size, y - size, 0), (x + size, y + size, high), {'shape': 'Z'}) for i, (x, y) in enumerate(at)]


def arc(x, z, r, start, end, n=16):
    turn = [math.radians(start + (end - start) * i / n) for i in range(n + 1)]
    return [(x + r * math.cos(a), z + r * math.sin(a)) for a in turn]


# goal: {key: (name, tip, settings, [(role, name, corner, corner, extras)])}, in millimetres
ALUMINIUM = {'density': 2.7, 'conduct': 200}
EXAMPLES = {
    'STIFF': {
        'SHELF': ("Shelf bracket", "A shelf held to a wall by two screws, with room to reach them", {'fill': 10}, [
            ('DESIGN', "Design space", (0, -20, 0), (80, 20, 80), {}),
            ('FIXED', "Wall pad top", (0, -14, 58), (4, 14, 74), {}), ('FIXED', "Wall pad bottom", (0, -14, 4), (4, 14, 20), {}),
            *[(role, f"{name} {end}", (x0, -d, z - d), (x1, d, z + d), {'shape': 'X'}) for end, z in (("top", 66), ("bottom", 12))
              for role, name, d, x0, x1 in (('EMPTY', "Screw hole", 2.2, -4, 8), ('EMPTY', "Room for screwdriver", 5, 4, 84))],
            ('LOAD', "Shelf", (0, -20, 76), (80, 20, 80), {'to_force': (0, 0, -100)})]),
        'TABLE': ("Table", "A round tabletop on three feet", {'fill': 15}, [
            ('DESIGN', "Design space", (-45, -45, 0), (45, 45, 60), {'shape': 'Z'}), *ring_of_feet(3, 34, 6, 4),
            ('LOAD', "Tabletop", (-45, -45, 57), (45, 45, 60), {'shape': 'Z', 'to_force': (0, 0, -200)})]),
        'BRIDGE': ("Bridge", "A road between two banks, with room kept free for boats and traffic", {'fill': 5}, [
            ('DESIGN', "Design space", (-60, -15, 0), (60, 15, 50), {}),
            ('FIXED', "Left bank", (-60, -15, 0), (-53, 15, 4), {}), ('FIXED', "Right bank", (53, -15, 0), (60, 15, 4), {}),
            ('EMPTY', "Room for traffic", (-62, -10, 23), (62, 10, 52), {}), ('EMPTY', "Room for boats", (-32, -17, -2), (32, 17, 12), {}),
            ('LOAD', "Road", (-60, -15, 20), (60, 15, 23), {'to_force': (0, 0, -500)})]),
        'HOOK': ("Coat hook", "A hook with two screw holes. The coat hangs in the curve, and the tip stops it sliding off", {'fill': 6, 'separate': True}, [
            ('DESIGN', "Design space", (0, -12, 0), (58, 12, 104), {}),
            *[(role, f"{name} {end}", (x0, -d, z - d), (x1, d, z + d), {'shape': 'X'}) for end, z in (("top", 92), ("bottom", 12))
              for role, name, d, x0, x1 in (('FIXED', "Screw", 7, 0, 5), ('EMPTY', "Screw hole", 2.2, -4, 10), ('EMPTY', "Room for screwdriver", 5, 5, 66))],
            ('EMPTY', "Room for the coat", (19, -15, 27), (45, 15, 53), {'shape': 'Y'}),
            ('EMPTY', "Way in for the coat", (19, -15, 40), (45, 15, 108), {}),
            ('SOLID', "Back plate", (0, -6, 6), (4, 6, 98), {}),
            ('LOAD', "Pull on the tip", (47, -5.5, 58), (58, 5.5, 69), {'shape': 'BALL', 'to_force': (40, 0, -40)}),
            ('LOAD', "Coat", (0, -7, 0), (0, 7, 0), {'thick': 4, 'path': arc(32, 40, 15.2, 215, 325), 'to_force': (0, 0, -100)})]),
        'BOWL': ("Balancing bowl", "A bowl that floats to one side of a narrow foot, without tipping over", {'fill': 7, 'balance': True, 'balance_strength': 0.3}, [
            ('DESIGN', "Design space", (-50, -30, 0), (70, 30, 90), {}),
            ('FIXED', "Foot", (-10, -10, 0), (10, 10, 4), {'shape': 'Z'}),
            ('EMPTY', "Room in the bowl", (13, -25, 65), (63, 25, 115), {'shape': 'BALL'}),
            *[('EMPTY', f"Clear floor {i + 1}", (x0, -32, -2), (x1, 32, 12), {}) for i, (x0, x1) in enumerate(((-52, -11), (11, 72)))],
            ('LOAD', "Bowl", (10, -28, 62), (66, 28, 90), {'shape': 'BOWL', 'thick': 3, 'to_force': (0, 0, -20)})]),
    },
    'HEAT': {
        'CHIP': ("Chip cooler", "A hot computer chip at the bottom. Branches spread its heat into the air above",
                 {'fill': 13, 'heat_way': 'SPREAD', 'heat': 20, **ALUMINIUM}, [
            ('DESIGN', "Design space", (-40, -40, 0), (40, 40, 50), {}), ('FIXED', "Hot chip", (-10, -10, 0), (10, 10, 3), {})]),
        'SNOWFLAKE': ("Snowflake", "A flat disc that spreads heat from a hot centre", {'fill': 28, 'heat_way': 'SPREAD', 'heat': 10, **ALUMINIUM}, [
            ('DESIGN', "Design space", (-50, -50, 0), (50, 50, 6), {'shape': 'Z'}), ('FIXED', "Hot centre", (-7, -7, 0), (7, 7, 6), {'shape': 'Z'})]),
        'PARTS': ("Three hot parts", "Three parts, each with its own heat, joined to one cold edge", {'fill': 25, 'heat_way': 'DRAIN', **ALUMINIUM}, [
            ('DESIGN', "Design space", (-60, -40, 0), (60, 40, 10), {}), ('FIXED', "Cold edge", (-60, -40, 0), (60, -36, 10), {}),
            *[('LOAD', name, (x - 7, y - 7, 0), (x + 7, y + 7, 10), {'shape': 'Z', 'to_heat': w})
              for name, w, x, y in (("Small part", 5, -40, 22), ("Medium part", 10, 0, 5), ("Hot part", 20, 38, 25))]]),
    },
    'AIR': {
        'BALL': ("Ball", "Turns a ball into a teardrop", {'fill': 10, 'wind': (1, 0, 0)}, [
            ('DESIGN', "Design space", (-50, -32, -32), (120, 32, 32), {}), ('SOLID', "Ball", (-20, -20, -20), (20, 20, 20), {'shape': 'BALL'})]),
        'POLE': ("Pole", "A round pole across the wind becomes a wing shape", {'fill': 30, 'wind': (1, 0, 0)}, [
            ('DESIGN', "Design space", (-28, -35, -16), (75, 35, 16), {}), ('SOLID', "Pole", (-11, -35, -11), (11, 35, 11), {'shape': 'Y'})]),
        'CAMERA': ("Camera box", "A box with a lens. The view in front of the lens stays clear", {'fill': 17, 'wind': (1, 0, 0)}, [
            ('DESIGN', "Design space", (-60, -32, -26), (130, 32, 26), {}), ('SOLID', "Camera", (-20, -24, -16), (20, 24, 16), {}),
            ('EMPTY', "Lens view", (-72, -7, -7), (-22, 7, 7), {'shape': 'X'})]),
    },
}


class TOPO_OT_example(bpy.types.Operator):
    """Set up a small example, ready to optimize"""
    bl_idname, bl_label = "topo.example", "Open Example"
    bl_options = {'REGISTER', 'UNDO'}
    kind: EnumProperty(items=[(k, v[0], v[1]) for group in EXAMPLES.values() for k, v in group.items()])

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and not Running.busy

    @classmethod
    def description(cls, context, props):
        tip = next(g[props.kind][1] for g in EXAMPLES.values() if props.kind in g)
        used = any(role_objects(r) for r in ROLES)
        return tip + (".\nOpens in a new scene, so your own work stays as it is" if used else ".\nThen press Optimize")

    def execute(self, context):
        goal, (name, _, settings, shapes) = next((k, g[self.kind]) for k, g in EXAMPLES.items() if self.kind in g)
        if any(role_objects(r) for r in ROLES) or in_scene(RESULT):
            old, new = context.scene.unit_settings, bpy.data.scenes.new(name)
            for p in ("system", "scale_length", "length_unit"):
                setattr(new.unit_settings, p, getattr(old, p))
            context.window.scene = new
        # As big as the startup cube, or as listed (in mm) when the scene is set up in small units.
        corners = [c for role, _, lo, hi, _ in shapes if role == 'DESIGN' for c in (lo, hi)]
        k = 2 / max(b - a for a, b in zip(*corners)) if roomy() else 1 / unit()
        s, bigger = bpy.context.scene.topo, k * unit()
        s.goal = goal
        for p, v in settings.items():
            setattr(s, p, v * bigger if p == 'heat' else v)
        for role, title, lo, hi, extras in shapes:
            ob = new_shape(title, role, Vector(lo) * k, Vector(hi) * k, extras.get('shape', 'BOX'),
                           [(x * k, z * k) for x, z in extras.get('path', ())], extras.get('thick', 0) * k)
            if 'to_force' in extras:                      # ten times the load on the big ones
                ob.to_force = Vector(extras['to_force']) * (10 if roomy() else 1)
            if 'to_heat' in extras:
                ob.to_heat = extras['to_heat'] * bigger
        clear_the_view(bpy.context, role_objects('DESIGN')[0])
        pick(bpy.context, ob)                             # a load, if there is one: its force shows in the panel
        match_shading(True)
        s.status = "Example ready. Press Optimize to grow the part"
        return {'FINISHED'}
