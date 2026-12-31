# SPDX-License-Identifier: GPL-3.0-or-later
"""Earlier shapes, improving, and export."""
import os, tempfile
import bmesh, bpy
from helpers import example, history, optimize, result, stl_size


def two_shapes():
    s = example('SHELF')
    for s.fill in (10, 12.35, 20):
        optimize()
    assert abs(s.fill - 20) < 1e-4
    return history.history()


def test_each_optimize_keeps_the_last_shape():
    kept = two_shapes()
    assert [o["topo_number"] for o in kept] == [2, 1] and all(o.hide_get() for o in kept)
    before = result()["topo_seconds"]
    bpy.ops.topo.run(more=3)
    assert len(history.history()) == 2 and result()["topo_seconds"] > before
    bpy.ops.topo.past(name=kept[0].name, action='DELETE')
    assert len(history.history()) == 1
    bpy.ops.topo.past(action='CLEAR')
    assert not history.history() and result()


def test_kept_shape_is_closed_and_has_its_holes():
    bm = bmesh.new()
    bm.from_mesh(two_shapes()[0].data)
    assert all(e.is_manifold for e in bm.edges)
    assert 2 - (len(bm.verts) - len(bm.edges) + len(bm.faces)) >= 4      # twice the number of tunnels


def test_export_at_a_chosen_size():
    old = two_shapes()[1]
    path = os.path.join(tempfile.mkdtemp(), "part.stl")
    bpy.ops.topo.export(filepath=path)
    assert abs(max(stl_size(path)) - 1000 * max(result().dimensions)) < 1
    bpy.ops.topo.past(name=old.name, action='SHOW')
    assert not old.hide_get() and result().hide_get()
    bpy.ops.topo.export(filepath=path, longest=80)
    assert abs(max(stl_size(path)) - 80) < 0.01
    bpy.ops.topo.past(name=old.name, action='SHOW')
    assert old.hide_get() and not result().hide_get()
