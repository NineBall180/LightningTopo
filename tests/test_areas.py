# SPDX-License-Identifier: GPL-3.0-or-later
"""Your own setup: areas, units and typed sizes."""
import bpy
from helpers import example, lookup, new_file, optimize, result


def add(*roles):
    for role in roles:
        bpy.ops.topo.area(role=role, selected=False)


def test_three_new_areas_are_enough():
    add('DESIGN', 'FIXED', 'LOAD')
    optimize()
    assert result()


def test_startup_cube_as_the_design():
    cube = bpy.context.scene.objects["Cube"]
    cube.select_set(True)
    bpy.context.view_layer.objects.active = cube
    bpy.ops.topo.area(role='DESIGN', selected=True)
    add('FIXED', 'LOAD')
    optimize()


def test_scene_without_units():
    new_file('NONE')
    example('TABLE')
    optimize()


def test_typed_sizes_are_kept():
    s = example('TABLE')
    s.auto = False
    s.voxel, s.amount, s.min_radius = 40, 500000, 80
    add('EMPTY')
    bpy.ops.topo.fit()
    assert [round(v) for v in (s.voxel, s.amount, s.min_radius)] == [40, 500000, 80]
    bpy.ops.topo.most_voxels()
    assert s.voxel < 40 and [round(v) for v in (s.amount, s.min_radius)] == [500000, 80]


def test_fit_makes_the_design_space_smaller():
    add('DESIGN', 'FIXED', 'LOAD')
    before = lookup.solid_volume(lookup.role_objects('DESIGN')[0].data)
    bpy.ops.topo.fit()
    assert lookup.solid_volume(lookup.role_objects('DESIGN')[0].data) < before


def test_lots_of_material():
    """Big jobs start with twice the material. With no room for that, they once stopped with an error."""
    new_file()
    s = example('SHELF', 'NORMAL')
    s.fill, s.iterations = 60, 12
    optimize()
