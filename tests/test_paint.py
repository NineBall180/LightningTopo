# SPDX-License-Identifier: GPL-3.0-or-later
"""The stress colors"""
from helpers import *

Paint, Problem = part_of("result.paint").Paint, part_of("simulation.problem").Problem


def test_even_stress_has_even_colors():
    """A slanted rod, pulled at one end, has the same stress all over. Its voxels have steps, so its colors had stripes."""
    shape, r, way = (64, 34, 34), 5.0, np.array((1, 0.25, 0.1))
    way, mid, nodes = way / np.linalg.norm(way), np.array(shape) / 2, tuple(n + 1 for n in shape)

    def off(p):                                           # how far from the rod's middle line
        return np.linalg.norm(p - mid - ((p - mid) @ way)[..., None] * way, axis=-1)

    x = np.clip(r - off(np.stack(np.indices(shape), -1) + 0.5) + 0.5, 1e-3, 1).ravel().astype(np.float32)
    fixed, force = np.zeros(nodes, bool), np.zeros((*nodes, 3))
    fixed[0] = True
    end = off(np.stack(np.indices(nodes), -1))[-1] < r - 0.5
    force[-1][end] = way / end.sum()
    prob = Problem(np.ones(shape, bool), np.zeros(shape, bool), fixed.ravel(), [force.ravel()], True, 0)
    prob.use_card()
    prob.compliance(x, 1e-4)
    side = np.cross(way, (0, 0, 1))
    side /= np.linalg.norm(side)
    along, turn = np.meshgrid(np.linspace(-12, 12, 120), np.linspace(0, 2 * np.pi, 24, endpoint=False))
    pts = mid + along.reshape(-1, 1) * way + r * (np.cos(turn).reshape(-1, 1) * side + np.sin(turn).reshape(-1, 1) * np.cross(way, side))
    me = bpy.data.meshes.new("Rod")
    me.from_pydata(pts.tolist(), [], np.arange(len(pts)).reshape(-1, 4).tolist())
    paint = Paint(prob, x, prob.stress(1.0), (0, 0, 0), 1.0, "", 1.0, 'STIFF')
    paint.top = 1 / (0.34 * np.pi * r * r)                # between blue and green, where the colors change the most
    paint.on(me)
    color = np.empty(4 * len(me.loops), np.float32)
    me.color_attributes["Stress"].data.foreach_get("color_srgb", color)
    varies = color.reshape(-1, 4).std(0).max()
    assert varies < 0.06, f"the colors vary by {varies:.3f}"
