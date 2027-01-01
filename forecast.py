# SPDX-License-Identifier: GPL-3.0-or-later
"""How long a run will take, and in which steps to refine it"""
import bpy
import numpy as np
from mathutils import Vector

from .jobs import on_main
from .scene.lookup import role_objects, solid_volume, world
from .scene.memory import check_size
from .scene.sizes import sizes
from .simulation.air import facing, Trial, tunnel, Wind


@on_main
def learn_pace(s, prob, seconds):
    pace = seconds / step_seconds(s, len(prob.solid))
    if prob.gpu:
        bpy.context.scene.topo.speed_gpu = pace
    else:
        bpy.context.scene.topo.speed_cpu = pace


@on_main
def learn_air():
    if Wind.spent > 1:                                    # shorter says little
        bpy.context.scene.topo.speed_air = Wind.moved / Wind.spent


def big_steps(s):
    """How many of the steps use double-size voxels. More than 24 would not find a better shape."""
    return round(0.4 * min(s.iterations, 60))


def step_seconds(s, voxels):
    """Typical time per step, before correcting for how fast this computer really is."""
    solves = max(1, len(role_objects('LOAD'))) if s.separate else 1
    part = 1 - 0.875 * big_steps(s) / s.iterations if s.coarse and voxels >= 60_000 else 1.0   # those cost little
    return part * ((0.03 + 1.1e-7 * voxels * solves) if s.use_gpu else (3 if s.goal == 'HEAT' else 1) * (0.15 + 5e-5 * voxels * solves))


def air_seconds(s, dims, h):
    """Typical time for all the tries. Wide objects are tried in voxels twice the size (see shape_air in run.py)."""
    way = np.array(s.wind) / max(np.linalg.norm(s.wind), 1e-9)
    moments = (np.dot(np.abs(way), dims) + 0.5 * dims.max()) / Wind.SPEED
    radius = max((np.ptp([facing(way)[1:] @ np.array(world(o) @ Vector(c)) for c in o.bound_box], axis=0).min() / 2 / h
                  for role in ('SOLID', 'LOAD', 'FIXED') for o in role_objects(role)), default=0) if way.any() else 0
    tries = min(s.iterations, 30)                         # it stops when nothing helps: usually 20 to 30
    work = tries * 1.6 + 2.5
    work = 3.2 + work / 16 if radius >= Trial.WIDE + 0.5 else work
    return float(np.prod(np.array(tunnel(dims, way)[1], float)) * moments * work / (getattr(s, "speed_air", 0) or Wind.USUAL)
                 + 0.15 * tries)


def forecast(s):
    """(voxels in the design space, voxels in its bounding grid, seconds for Max steps)"""
    design = role_objects('DESIGN')
    if not design:
        return 0, 0, 0
    h = sizes(s)[0]
    pts = np.array([world(o) @ Vector(c) for o in design for c in o.bound_box])
    grid = int(np.maximum(1, np.round((pts.max(0) - pts.min(0)) / h)).prod())
    if s.goal == 'AIR':
        dims = np.maximum(1, np.round((pts.max(0) - pts.min(0)) / h)).astype(int)
        return grid, grid, air_seconds(s, dims, h)
    count = min(grid, round(sum(solid_volume(o.data, world(o)) for o in design) / h ** 3))
    pace = getattr(s, "speed_gpu" if s.use_gpu else "speed_cpu", 1)
    return count, grid, step_seconds(s, count) * pace * s.iterations + 0.3 + 6e-7 * count


def plan_levels(s):
    """[(voxel size, steps, extra material)]. Big jobs find the shape with voxels twice the
    size and extra material, then only refine it at full detail."""
    grid = forecast_grid(s)
    check_size(s, grid)                                   # before the big-voxel stage, not after
    if not s.coarse or grid < 60_000 or s.iterations < 10:
        return [(s.voxel, s.iterations, 0.0)]
    first = big_steps(s)
    return [(2 * s.voxel, first, 1.0), (s.voxel, s.iterations - first, 0.5)]


@on_main
def forecast_grid(s):
    return forecast(s)[1]
