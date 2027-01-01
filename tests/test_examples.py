# SPDX-License-Identifier: GPL-3.0-or-later
"""Every example must grow into one connected part."""
import re
import numpy as np
from helpers import example, lookup, new_file, optimize, part_of, result


def grow(goal):
    for kind in part_of("ui.examples").EXAMPLES[goal]:
        new_file()
        s = example(kind)
        size = max(max(o.dimensions) for o in lookup.role_objects('DESIGN'))
        assert abs(size - 2) < 1e-4, f"{kind} should be as big as the startup cube, not {size}"
        status = optimize()
        assert "NOT ATTACHED" not in status, f"{kind}: {status}"
        assert result()["topo_seconds"] > 0
        s.view = 'VOXELS'
        blocks = lookup.in_scene("Voxel View").data
        assert not any(p.use_smooth for p in blocks.polygons), "voxels should be flat"


def test_strong():
    grow('STIFF')


def test_heat():
    grow('HEAT')


def test_hook_at_every_detail():
    s = example('HOOK')
    for s.detail in ('DRAFT', 'NORMAL', 'FINE'):
        status = optimize()
        assert "NOT ATTACHED" not in status, f"{s.detail}: {status}"


def test_improve_is_measured_the_same_way():
    """The first run once compared with a full block in bigger voxels, so improving seemed to make the part weaker."""
    example('SHELF', 'NORMAL')
    first, second = (float(re.search(r"([\d.]+)% as stiff", optimize(more=n))[1]) for n in (0, 5))
    assert abs(first - second) <= 1, (first, second)


def test_runs_until_it_settles():
    """It once stopped after 36 steps, while a fifth of the part was still moving. Not the shelf: that one stays so close
    to the limit that it stops anywhere from step 98 to 120."""
    example('HOOK', 'NORMAL')
    shapes, recall = [], part_of("result.saved").recall
    for more in (0, 20):
        optimize(more=more)
        grid, _, steps = recall()
        shapes.append(grid >= 0.5)
    moved = (shapes[0] ^ shapes[1]).sum() / shapes[0].sum()
    assert steps < 140 and moved < 0.06, (steps, moved)


def test_same_shape_in_millimeters():
    sizes = []
    for scale in (1.0, 0.001):
        new_file(scale=scale)
        example('SHELF')
        optimize()
        sizes.append(np.array(result().dimensions) / max(lookup.role_objects('DESIGN')[0].dimensions))
    assert np.allclose(*sizes, atol=0.02), sizes


def test_hot_is_red():
    example('CHIP')
    optimize()
    part, chip = result(), lookup.role_objects('FIXED')[0]
    middle = chip.matrix_world.translation
    spot = min(part.data.vertices, key=lambda v: (part.matrix_world @ v.co - middle).length).index
    corner = next(l.index for l in part.data.loops if l.vertex_index == spot)
    red, _, blue, _ = part.data.color_attributes["Stress"].data[corner].color_srgb
    assert red > 0.7 > 0.3 > blue, (red, blue)
