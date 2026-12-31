# SPDX-License-Identifier: GPL-3.0-or-later
"""Makes the GIFs in the README from real runs, one frame for each step:

    blender -b --factory-startup -P docs/make_gifs.py -- bracket heat-sink airflow"""
import math, os, pathlib, sys, tempfile
import bpy
import numpy as np
from mathutils import Vector

here = pathlib.Path(__file__).parent
sys.path[:0] = [str(here), str(here.parent / "tests")]
from gif import save_gif
from helpers import close, example, lookup, new_file, part_of, result

GIFS = {"bracket": ('SHELF', 35, 18), "heat-sink": ('CHIP', 40, 32), "airflow": ('BALL', 62, 20)}   # example, camera angles
SIZE = 480, 360


def camera(turn, up):
    scene, box = bpy.context.scene, lookup.role_objects('DESIGN')[0]
    pts = [box.matrix_world @ Vector(c) for c in box.bound_box]
    if scene.camera is None or scene.camera.name != "Gif":
        scene.camera = bpy.data.objects.new("Gif", bpy.data.cameras.new("Gif"))
        scene.collection.objects.link(scene.camera)
        scene.camera.data.lens = 70
    middle, far = sum(pts, Vector()) / 8, max((a - b).length for a in pts for b in pts)
    way = Vector((math.cos(up) * math.sin(turn), -math.cos(up) * math.cos(turn), math.sin(up)))
    scene.camera.location = middle + way * far * 2.35
    scene.camera.rotation_euler = way.to_track_quat('Z', 'Y').to_euler()


def picture(path, areas):
    """The part, and the marked areas too if wanted."""
    scene, part = bpy.context.scene, result()
    marked = {o for role in ('FIXED', 'LOAD', 'EMPTY', 'SOLID') for o in lookup.role_objects(role)}
    wind = {o for o in scene.objects if o.name.startswith("Wind arrow")}
    for o in scene.objects:
        o.hide_render = not (o == part or o in wind or o in marked and areas)
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.resolution_x, scene.render.resolution_y, scene.render.filepath = *SIZE, path
    scene.view_settings.view_transform = 'Standard'
    look = scene.display.shading
    look.color_type, look.show_cavity = 'VERTEX' if scene.topo.view == 'STRESS' else 'OBJECT', True
    look.background_type, look.background_color = 'VIEWPORT', (0.03, 0.032, 0.038)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(path)
    image.colorspace_settings.name = 'Non-Color'
    pixels = np.empty(SIZE[0] * SIZE[1] * 4, np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    return (pixels.reshape(SIZE[1], SIZE[0], 4)[::-1, :, :3] * 255 + 0.5).astype(np.uint8)


def wind_arrows(box):
    """Small arrows that drift along with the wind, so it is clear where it comes from."""
    way, pts = Vector(bpy.context.scene.topo.wind).normalized(), [box.matrix_world @ Vector(c) for c in box.bound_box]
    middle, size, side = sum(pts, Vector()) / 8, max(box.dimensions), way.orthogonal().normalized()
    made = []
    for i in range(12):
        bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=0.012 * size, radius2=0, depth=0.09 * size)
        ob = bpy.context.object
        ob.name, ob.color, ob.rotation_euler = "Wind arrow", (0.2, 0.6, 1, 1), way.to_track_quat('Z', 'Y').to_euler()
        out = side * math.cos(i * math.tau / 6) + way.cross(side) * math.sin(i * math.tau / 6)
        made.append((ob, middle + out * size * 0.24, i % 2 / 2 + i / 12))

    def drift(frame):
        for ob, start, shift in made:
            ob.location = start + way * size * (((frame / 24 + shift) % 1) * 1.3 - 0.65)
    return drift


def record(name):
    kind, turn, up = GIFS[name]
    new_file()
    s = example(kind, 'NORMAL')
    turn, up = math.radians(turn), math.radians(up)
    path, frames, times = os.path.join(tempfile.mkdtemp(), "frame.png"), [], []
    drift = wind_arrows(lookup.role_objects('DESIGN')[0]) if s.goal == 'AIR' else lambda frame: None

    def add(pause, areas=False, swing=0.0):
        camera(turn + swing, up)
        drift(len(frames))
        frames.append(picture(path, areas))
        times.append(pause)

    for _ in range(12 if s.goal == 'AIR' else 1):
        add(8 if s.goal == 'AIR' else 130, areas=True)
    for _ in part_of("run").run(bpy.context.scene):
        add(9)
    print(name, s.status)
    if s.goal != 'AIR':
        add(60)
    for i in range(1, 37):                                          # look at it from both sides
        add(8, swing=math.radians(32) * math.sin(i / 36 * math.tau))
    print(f"{name}.gif: {len(frames)} frames, {save_gif(here / f'{name}.gif', frames, times) / 1e6:.1f} MB", flush=True)


for name in sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else GIFS:
    record(name)
close()
