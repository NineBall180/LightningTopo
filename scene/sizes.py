# SPDX-License-Identifier: GPL-3.0-or-later
"""Voxel size, material and strut width, chosen automatically or typed"""
import time
import numpy as np
from mathutils import Vector

from .lookup import role_objects, solid_volume, unit, world


DETAIL = {'DRAFT': 50_000, 'NORMAL': 200_000, 'FINE': 1_000_000}   # voxels in the design space


def auto_sizes(s):
    """(voxel size, material, strut radius) that suit the design space, or None without one."""
    design = role_objects('DESIGN')
    key = (s.goal, s.detail, s.fill, s.strut, unit(), tuple((o.name, len(o.data.vertices), *map(tuple, o.matrix_world)) for o in design))
    if key == auto_sizes.last[0] and time.time() - auto_sizes.last[1] < 1:
        return auto_sizes.last[2]
    out = None
    if design:
        pts = np.array([world(o) @ Vector(c) for o in design for c in o.bound_box])
        size = np.maximum(pts.max(0) - pts.min(0), 1e-6)
        block = float(size.prod())
        solid = min(block, sum(solid_volume(o.data, world(o)) for o in design))
        if solid < 1e-3 * block or s.goal == 'AIR':
            solid = block
        count = DETAIL[s.detail] * (0.4 if s.goal == 'AIR' else 1)
        h = (solid / count) ** (1 / 3)
        if s.goal != 'AIR':                               # a thin plate needs a few layers
            h = min(h, max(size.min() / 4, h / 4 ** (1 / 3)))
        h = max(h, (block / (450_000 if s.goal == 'AIR' else 3_500_000)) ** (1 / 3))
        # Struts are measured in Normal's voxels, so they are just as thick at every detail that can show them.
        radius = max(1.5 * h, s.strut * (solid / DETAIL['NORMAL']) ** (1 / 3))
        out = tuple(float(f"{v:.4g}") for v in (h, s.fill / 100 * solid / 1000, radius))
    auto_sizes.last = (key, time.time(), out)
    return out

auto_sizes.last = (None, 0, None)


def sizes(s):
    """(voxel size, material, strut radius): chosen automatically, or as typed in."""
    return (getattr(s, "auto", False) and auto_sizes(s)) or (s.voxel, s.amount, s.min_radius)
