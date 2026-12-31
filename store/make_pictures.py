# SPDX-License-Identifier: GPL-3.0-or-later
"""Makes the icon for the extension's page, from a real run. The featured picture was rendered by hand.

    blender -b --factory-startup -P store/make_pictures.py"""
import pathlib, sys
import bpy, bmesh
from mathutils import Vector

here = pathlib.Path(__file__).parent
sys.path.insert(0, str(here.parent / "tests"))
from helpers import close, new_file, optimize, part_of, result

BOLT = [(0.12, 2.0), (-0.62, 0.86), (-0.10, 0.86), (-0.30, 0.0), (0.62, 1.22), (0.08, 1.22), (0.52, 2.0)]


def finished(name):
    """A plain copy of the part, with its colours, that stays when the next example comes."""
    ev = result().evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = bpy.data.meshes.new_from_object(ev)
    me.materials.clear()
    me.transform(result().matrix_world)
    return bpy.data.objects.new(name, me)


def prism(name, role, outline, thick, inside=None):
    """An outline in X and Z made solid along Y, with a hole of the same outline if inside is given."""
    me, bm = bpy.data.meshes.new(name), bmesh.new()
    n = len(outline)
    rings = [[bm.verts.new((x, y, z)) for x, z in points] for points in (outline, inside or outline) for y in (-thick / 2, thick / 2)]
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((rings[0][i], rings[0][j], rings[1][j], rings[1][i]))
        if inside:
            bm.faces.new((rings[2][j], rings[2][i], rings[3][i], rings[3][j]))
            bm.faces.new((rings[0][j], rings[0][i], rings[2][i], rings[2][j]))
            bm.faces.new((rings[1][i], rings[1][j], rings[3][j], rings[3][i]))
    if not inside:
        bm.faces.new(rings[0])
        bm.faces.new(rings[1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    part_of("ui.shapes").give_role(ob, role)
    return ob


def inset(points, by):
    """The same outline, moved inwards."""
    out, n = [], len(points)
    area = sum(points[i][0] * points[(i + 1) % n][1] - points[(i + 1) % n][0] * points[i][1] for i in range(n))
    for i in range(n):
        a, b, c = (Vector(points[(i + k) % n]) for k in (-1, 0, 1))
        s, t = (b - a).normalized(), (c - b).normalized()
        side = [Vector((-v.y, v.x)) * (1 if area > 0 else -1) for v in (s, t)]
        half = (side[0] + side[1]).normalized()
        out.append(tuple(b + half * by / max(0.35, half.dot(side[0]))))
    return out


def shoot(path, w, h, location, target, lens=None, wide=None, clear=False, colour='VERTEX'):
    scene = bpy.context.scene
    cam = bpy.data.objects.new("Shot", bpy.data.cameras.new("Shot"))
    scene.collection.objects.link(cam)
    scene.camera, cam.location = cam, location
    cam.rotation_euler = (Vector(location) - Vector(target)).to_track_quat('Z', 'Y').to_euler()
    if wide:
        cam.data.type, cam.data.ortho_scale = 'ORTHO', wide
    else:
        cam.data.lens = lens
    r, look = scene.render, scene.display.shading
    r.engine, r.resolution_x, r.resolution_y, r.film_transparent = 'BLENDER_WORKBENCH', w, h, clear
    r.image_settings.file_format, r.image_settings.color_mode = 'PNG', 'RGBA' if clear else 'RGB'
    r.filepath, scene.view_settings.view_transform = str(path), 'Standard'
    scene.display.render_aa = '32'
    look.color_type, look.show_cavity, look.show_shadows = colour, True, False
    look.background_type, look.background_color = 'VIEWPORT', (0.03, 0.032, 0.038)
    bpy.ops.render.render(write_still=True)


def icon():
    s = new_file()
    s.detail, s.fill = 'FINE', 14
    prism("Design space", 'DESIGN', BOLT, 0.3)
    prism("Edge", 'SOLID', BOLT, 0.3, inset(BOLT, 0.075))
    tip = [(-0.30, 0.0), (-0.24, 0.26), (-0.06, 0.32)]
    prism("Tip", 'FIXED', tip, 0.3)
    top = prism("Top", 'LOAD', [(0.12, 2.0), (0.02, 1.85), (0.43, 1.85), (0.52, 2.0)], 0.3)
    top.to_force = (300, 0, -300)
    print("icon", optimize())
    bolt = finished("Bolt")
    for o in list(bpy.context.scene.objects):
        o.hide_render = True
    bolt.color = (1, 0.8, 0.12, 1)
    bpy.context.scene.collection.objects.link(bolt)
    shoot(here / "icon.png", 256, 256, (0.9, -6, 1.7), (0, 0, 1.0), wide=2.16, clear=True, colour='OBJECT')


icon()
close()
