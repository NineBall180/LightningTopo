# SPDX-License-Identifier: GPL-3.0-or-later
"""Stress, smooth and voxel views, and see-through areas."""
import os, tempfile
import bpy
from helpers import example, lookup, optimize, part_of


def shading():
    return {a.spaces.active.shading.color_type for w in bpy.context.window_manager.windows
            for a in w.screen.areas if a.type == 'VIEW_3D'}


def see_through(ob):
    return ob.display_type == 'TEXTURED' and all(s.link == 'OBJECT' and s.material.diffuse_color[3] < 1 for s in ob.material_slots)


def test_other_files_are_left_alone():
    before = shading()
    part_of("ui.settings").match_shading()
    assert shading() == before and not any(m.name.startswith("TO ") for m in bpy.data.materials)


def test_starts_in_stress_view():
    s = example('BRIDGE')
    assert s.view == 'STRESS' and shading() == {'VERTEX'}
    optimize()
    assert all(map(see_through, lookup.role_objects('EMPTY')))
    assert all(o.display_type == 'WIRE' for o in lookup.role_objects('LOAD'))


def test_airflow_has_no_stress():
    s = example('BRIDGE')
    s.goal = 'AIR'
    assert s.view == 'SMOOTH' and shading() == {'OBJECT'}
    s.goal = 'STIFF'
    assert s.view == 'STRESS' and shading() == {'VERTEX'}


def test_your_own_meshes_keep_their_materials():
    bpy.ops.mesh.primitive_cube_add()
    plain, own = bpy.context.object, bpy.data.materials.new("Mine")
    plain.data.materials.append(own)
    bpy.ops.mesh.primitive_cube_add()
    painted = bpy.context.object
    painted.data.color_attributes.new("Paint", 'BYTE_COLOR', 'CORNER')
    plain.select_set(True)
    bpy.ops.topo.area(role='EMPTY', selected=True)
    assert see_through(plain) and plain.data.materials[0] == own
    assert painted.display_type == 'WIRE'
    bpy.context.scene.topo.view = 'SMOOTH'
    assert painted.display_type == 'TEXTURED'


def test_view_survives_saving():
    example('BRIDGE')
    path = os.path.join(tempfile.mkdtemp(), "view.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    assert bpy.context.scene.topo.view == 'STRESS' and all(map(see_through, lookup.role_objects('EMPTY')))
