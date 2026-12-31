# SPDX-License-Identifier: GPL-3.0-or-later
"""Your own setup: areas, units and typed sizes."""
import bpy
from helpers import example, lookup, new_file, optimize, part_of, result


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


def test_struts_are_alike_at_every_detail():
    s, sizes = example('SHELF'), part_of("scene.sizes").sizes
    radius = {}
    for s.strut in (3, 6):
        for s.detail in ('DRAFT', 'NORMAL', 'FINE'):
            radius.setdefault(round(s.strut), []).append(sizes(s)[2])
    assert max(radius[3]) < 1.01 * min(radius[3]) and abs(radius[6][0] / radius[3][0] - 2) < 0.01, radius


def test_thin_struts_have_more_skin():
    s = example('SHELF', 'NORMAL')
    skin = []
    for s.strut in (1.5, 6):
        optimize()
        skin.append(sum(p.area for p in result().data.polygons))
    assert skin[0] > 1.1 * skin[1], skin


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
