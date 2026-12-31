# SPDX-License-Identifier: GPL-3.0-or-later
"""The stress colors as the part's own material."""
import bpy
from helpers import example, optimize, part_of, result


def node():
    return part_of("result.material").stress_node(result())


def base(m):
    return part_of("result.material").base_color(m)


def part_with(m):
    example('BRIDGE')
    optimize()
    part = result()
    if not part.material_slots:
        part.data.materials.append(None)
    part.material_slots[0].material = m


def test_part_without_a_material():
    example('BRIDGE')
    assert not bpy.ops.topo.color.poll()
    optimize()
    bpy.ops.topo.color()
    m = result().material_slots[0].material
    assert base(m).links[0].from_node == node() and node().layer_name == "Stress"
    optimize()                                            # a new shape keeps the material
    assert result().material_slots[0].material == m and node()
    bpy.ops.topo.color()
    assert not node() and not base(m).links


def test_material_from_an_older_version():
    example('BRIDGE')
    optimize()
    bpy.ops.topo.color()
    node().name = "Stress colours"                        # its name up to 1.5.0
    assert node()
    bpy.ops.topo.color()
    assert not node() and not base(result().material_slots[0].material).links


def test_your_material_keeps_the_rest():
    m = bpy.data.materials.new("Steel")
    m.use_nodes = True
    base(m).node.inputs["Metallic"].default_value = 1
    noise = m.node_tree.nodes.new('ShaderNodeTexNoise')
    m.node_tree.links.new(noise.outputs["Color"], base(m))
    part_with(m)
    bpy.ops.mesh.primitive_cube_add()                     # shares it, and has no stress colors
    cube = bpy.context.object
    cube.data.materials.append(m)
    bpy.ops.topo.color()
    mine = result().material_slots[0].material
    assert mine != m and cube.material_slots[0].material == m and base(m).links[0].from_node == noise
    assert base(mine).node.inputs["Metallic"].default_value == 1 and base(mine).links[0].from_node == node()
    bpy.ops.topo.color()
    assert base(mine).links[0].from_node.type == 'TEX_NOISE'


def test_material_without_a_color():
    m = bpy.data.materials.new("Odd")
    m.use_nodes = True
    m.node_tree.nodes.clear()
    part_with(m)
    try:
        bpy.ops.topo.color()
    except RuntimeError as e:
        assert "Base Color" in str(e)
    else:
        raise AssertionError("no message")
