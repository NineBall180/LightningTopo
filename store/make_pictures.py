# SPDX-License-Identifier: GPL-3.0-or-later
"""Makes the icon and the wide picture for the extension's page, from real runs:

    blender -b --factory-startup -P store/make_pictures.py -- icon featured"""
import math, pathlib, sys
import bpy, bmesh
from mathutils import Vector

here = pathlib.Path(__file__).parent
sys.path.insert(0, str(here.parent / "tests"))
from helpers import close, example, new_file, optimize, part_of, result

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


def featured():
    parts = []
    for kind, x, turn in (('SHELF', -2.5, -38), ('BRIDGE', -0.05, -28), ('CHIP', 2.45, 20)):
        new_file()
        example(kind, 'FINE')
        print(kind, optimize())
        part = finished(kind)
        path = str(pathlib.Path(bpy.app.tempdir) / f"{kind}.blend")
        bpy.data.libraries.write(path, {part})
        parts.append((path, kind, x, turn))
    new_file()
    scene = bpy.context.scene
    for o in list(scene.objects):
        bpy.data.objects.remove(o)
    for path, kind, x, turn in parts:
        with bpy.data.libraries.load(path) as (there, here_):
            here_.objects = [kind]
        ob = here_.objects[0]
        scene.collection.objects.link(ob)
        pts = [Vector(c) for c in ob.bound_box]
        low, high = (Vector([f(p[i] for p in pts) for i in range(3)]) for f in (min, max))
        ob.data.transform(__import__("mathutils").Matrix.Translation(-(low + high) / 2))
        ob.location, ob.rotation_euler.z = (x, 0, 0), math.radians(turn)
        if kind == 'BRIDGE':
            ob.scale = [1.15] * 3
    for words, size, z, colour in (("LightningTopo", 0.62, 1.62, (1, 1, 1, 1)),
                                   ("Grow light, organic parts on your graphics card", 0.21, 1.27, (0.55, 0.57, 0.62, 1))):
        text = bpy.data.objects.new(words, bpy.data.curves.new(words, 'FONT'))
        text.data.body, text.data.size, text.data.align_x = words, size, 'CENTER'
        me = bpy.data.meshes.new_from_object(text)
        me.color_attributes.new("Colour", 'BYTE_COLOR', 'CORNER').data.foreach_set("color_srgb", colour * len(me.loops))
        text = bpy.data.objects.new(words, me)
        text.location, text.rotation_euler.x = (0, 0, z), math.radians(73)
        scene.collection.objects.link(text)
    shoot(here / "featured.png", 1920, 1080, (0, -15, 4.6), (0, 0, 0.3), lens=72)


for name in sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else ("icon", "featured"):
    globals()[name]()
close()
