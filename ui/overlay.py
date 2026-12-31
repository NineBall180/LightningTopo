# SPDX-License-Identifier: GPL-3.0-or-later
"""Arrows and the material cube, drawn in the 3D view"""
import bpy, gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from ..scene.clearance import push_way
from ..scene.lookup import in_scene, role_objects, unit
from ..scene.sizes import sizes
from ..simulation.elements import CORNERS
from ..words import RESULT
from .settings import match_shading


def draw_lines(lines, colour, width):
    if lines:
        sh = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
        sh.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        sh.uniform_float("lineWidth", width)
        sh.uniform_float("color", colour)
        batch_for_shader(sh, 'LINES', {"pos": lines}).draw(sh)


def material_cube(s):
    """Edges of a cube holding as much as Material, tucked in the design space's top corner."""
    pts = [o.matrix_world @ Vector(c) for o in role_objects('DESIGN') if o.visible_get() for c in o.bound_box]
    if not pts:
        return []
    top, side = Vector([max(p[a] for p in pts) for a in range(3)]), (sizes(s)[1] * 1000) ** (1 / 3) / unit()
    corners = [top - Vector(c) * side for c in CORNERS.tolist()]
    return [corners[k] for a in range(8) for b in (1, 2, 4) if not a & b for k in (a, a | b)]


def draw_arrows():
    """Red arrow at each load, pointing the way it pushes, and the green material cube."""
    lines, design = [], role_objects('DESIGN')
    size = max(design[0].dimensions) * 0.25 if design else 50 / unit()
    goal, show = bpy.context.scene.topo.goal, bpy.context.scene.topo.show_force

    def arrow(tip, d, size):
        side = d.orthogonal().normalized()
        lines.extend([tip - d * size, tip])
        for v in (side, -side, d.cross(side), -d.cross(side)):
            lines.extend([tip, tip - d * size * 0.25 + v * size * 0.12])

    for o in role_objects('LOAD') if goal == 'STIFF' and show else ():
        if not o.visible_get():
            continue
        if o.to_push in ('OUTSIDE', 'ALL'):               # a few dozen small ones, onto the faces
            turn, faces = o.matrix_world.to_3x3().inverted_safe().transposed(), o.data.polygons
            for f in faces[::max(1, len(faces) // 40)]:
                d, tip = -(turn @ f.normal).normalized(), o.matrix_world @ f.center
                if o.to_pressure and d.length:
                    arrow(tip if o.to_pressure > 0 else tip - d * size * 0.4, d if o.to_pressure > 0 else -d, size * 0.4)
        elif push_way(o).length:
            arrow(o.matrix_world @ (sum((Vector(c) for c in o.bound_box), Vector()) / 8), push_way(o).normalized(), size)
    part = in_scene(RESULT)
    if goal == 'STIFF' and bpy.context.scene.topo.balance and part and "topo_middle" in part:
        x, y, z, floor = part["topo_middle"]              # plumb line through the centre of mass
        mark = [Vector((x, y, z)), Vector((x, y, floor - size * 0.1))]
        for v in (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))):
            mark += [Vector((x, y, z)) - v * size * 0.1, Vector((x, y, z)) + v * size * 0.1]
        draw_lines(mark, (0.2, 1, 0.3, 1) if part.get("topo_balanced") else (1, 0.6, 0, 1), 3)
    if goal == 'AIR' and show and design and Vector(bpy.context.scene.topo.wind).length:
        d = Vector(bpy.context.scene.topo.wind).normalized()
        pts = [design[0].matrix_world @ Vector(c) for c in design[0].bound_box]
        mid, side = sum(pts, Vector()) / 8, d.orthogonal().normalized()
        front = mid + d * min((q - mid).dot(d) for q in pts)
        for v in (Vector(), side, -side, d.cross(side), -d.cross(side)):
            arrow(front + v * size * 0.6 - d * size * 0.1, d, size)
        draw_lines(lines, (0.2, 0.6, 1, 1), 3)
        lines = []
    draw_lines(lines, (1, 0.1, 0.05, 1), 4)
    if bpy.context.scene.topo.show_material:
        draw_lines(material_cube(bpy.context.scene.topo), (0.2, 0.9, 0.4, 1), 2)
    if draw_arrows.scene != bpy.context.scene.name:       # nothing may change while drawing
        draw_arrows.scene = bpy.context.scene.name
        bpy.app.timers.register(match_shading, first_interval=0)

draw_arrows.scene = ""
