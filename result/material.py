# SPDX-License-Identifier: GPL-3.0-or-later
"""The stress colors as part of the object's own material, so they show in renders"""
import bpy

NODE = "Stress colors"
OLD_NODE = "Stress colours"                               # up to 1.5.0, still in saved files


def stress_node(part):
    """The node that brings the stress colors into the part's material, if it is there."""
    m = part.material_slots[0].material if part.material_slots else None
    nodes = m.node_tree.nodes if m and m.node_tree else {}
    return nodes.get(NODE) or nodes.get(OLD_NODE)


def base_color(m):
    """Where the color goes into the shader that this material shows, or None."""
    out = m.node_tree.get_output_node('ALL') if m.node_tree else None
    links = out.inputs["Surface"].links if out else ()
    shader = links[0].from_node if links else None
    return next((i for i in shader.inputs if i.type == 'RGBA' and i.name in ("Base Color", "Color")), None) if shader else None


def add_stress(part):
    """Plug the colors into the part's material and leave the rest of it as it is."""
    if not part.material_slots:
        part.data.materials.append(None)
    slot = part.material_slots[0]
    m = slot.material
    if m is None:
        m = slot.material = bpy.data.materials.new(NODE)
        m.use_nodes = True
    if base_color(m) is None:
        raise ValueError("This material has no Base Color to put the stress colors in. Give the part another one first")
    others = bpy.data.user_map(subset={m})[m] - {part, part.data}
    if m.library or any("Stress" not in getattr(getattr(o, "data", o), "color_attributes", ()) for o in others):
        m = slot.material = m.copy()                      # things without stress colors would turn black
    tree, color = m.node_tree, base_color(m)
    node = tree.nodes.new('ShaderNodeVertexColor')
    node.name = node.label = NODE
    node.layer_name = "Stress"
    node.location = color.node.location.x - 220, color.node.location.y
    if color.links:                                       # to put it back later
        node["was"] = [color.links[0].from_node.name, color.links[0].from_socket.identifier]
    tree.links.new(node.outputs["Color"], color)


def remove_stress(part):
    """Give the material the color it had before."""
    node = stress_node(part)
    tree = part.material_slots[0].material.node_tree
    ends = [link.to_socket for link in node.outputs["Color"].links]
    name, socket = node.get("was") or ("", "")
    old = tree.nodes.get(name)
    tree.nodes.remove(node)
    source = next((o for o in old.outputs if o.identifier == socket), None) if old else None
    for end in ends if source else ():
        tree.links.new(source, end)
