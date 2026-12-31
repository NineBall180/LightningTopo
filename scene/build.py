# SPDX-License-Identifier: GPL-3.0-or-later
"""Turns the scene into a problem to solve"""
import types
import numpy as np

from ..jobs import check_stop
from ..simulation.balance import Balance
from ..simulation.elements import CORNERS
from ..simulation.problem import Problem
from .areas import balanced, GRAVITY, Lattice, layer_under, read_areas, surface_push, touching
from .memory import check_size


def build_problem(s, read=None, card=True):
    """Read the scene. Returns (Problem, origin, voxel size, hole mask)."""
    areas, clear, corners = read or read_areas(s)
    h = s.voxel
    lo, hi = corners.min(0), corners.max(0)
    dims = np.maximum(1, np.round((hi - lo) / h)).astype(int)
    check_size(s, dims.prod())
    origin = (lo + hi) / 2 - dims * h / 2
    cells, nodes = Lattice(origin + h / 2, dims, h), Lattice(origin, dims + 1, h)
    ncells, nnodes = int(dims.prod()), int((dims + 1).prod())

    def cells_in(objs):
        m = np.zeros(ncells, bool)
        for o in objs:
            check_stop()
            m |= touching(o, cells)
        return m

    inside, holes = cells_in(areas['DESIGN']), np.zeros(ncells, bool)
    pads = np.zeros(ncells, bool)
    for load, area in clear.items():                      # the surface pressed on stays solid
        pads |= (touching(load, cells) | layer_under(load, cells)) & ~touching(area, cells, True)
    for o in areas['EMPTY']:                       # a voxel the cut would slice counts
        for corner in CORNERS - 0.5:                      # as empty, so the solver never
            check_stop()
            own = o in clear.values()                             # relies on it
            cut = touching(o, cells.shifted(corner * 0.7 * h), own)
            holes |= cut & ~pads if own else cut
    active = (inside & ~holes).reshape(dims)
    if not active.any():
        raise ValueError("The design space is empty")
    solid = pads | cells_in(areas['SOLID'] + areas['FIXED']
                            + [o for o in areas['LOAD'] if o not in clear])
    solid = solid.reshape(dims)
    # Screw holes through solid areas are filled in the mesh, then cut to their exact size.
    refill = solid & (holes & inside).reshape(dims)
    solid &= active
    bed = None
    if s.printable and s.goal != 'AIR':
        fixed = cells_in(areas['FIXED']).reshape(dims) & active
        if s.balance and s.goal == 'STIFF':               # it stands, and prints, on its foot
            fixed = cells_in([o for o in areas['FIXED'] if o.to_foot] or areas['FIXED']).reshape(dims) & active
        rows = np.flatnonzero(fixed.any((0, 1)))
        foot = bool(s.balance and s.goal == 'STIFF' and len(rows))
        level = rows[0] if len(rows) and (foot or rows[0] <= 3) else 0
        active[:, :, :level] &= solid[:, :, :level]       # nothing under the bed
        bed = np.zeros(dims, bool)
        bed[:, :, level] = fixed[:, :, level] if foot else active[:, :, level]
    used = np.zeros(dims + 1, bool)                       # nodes touching usable voxels
    for i, j, k in CORNERS:
        used[i:i+dims[0], j:j+dims[1], k:k+dims[2]] |= active
    used = used.ravel()

    if s.goal == 'AIR':
        if not solid.any():
            raise ValueError("Add the object that needs to slip through the air as Keep solid")
        prob = types.SimpleNamespace(active=active, shape=active.shape, solid=solid[active], gpu=None, conduct=0, stress=None)
        prob.places = [(o.name, np.flatnonzero(touching(o, cells))) for r in ('SOLID', 'LOAD', 'FIXED') for o in areas[r]]
        return prob, origin, h, refill
    heat = s.goal == 'HEAT'
    # Pressure from all round holds the part in place by itself.
    afloat = not heat and not areas['FIXED'] and areas['LOAD'] and all(o.to_push != 'DIRECTION' for o in areas['LOAD'])
    if not areas['FIXED'] and not afloat:
        raise ValueError("Add the hot part or cold side first" if heat else "Add at least one fixed area")
    fixed = np.zeros(nnodes, bool)
    for o in areas['FIXED']:
        m = touching(o, nodes) & used
        if not m.any():
            raise ValueError(f"Fixed area '{o.name}' does not touch the design space, or the voxels are too big for it")
        fixed |= m
    cases = []
    for o in areas['LOAD']:
        m = touching(o, nodes) & used & ~fixed
        if not m.any():
            raise ValueError(f"Load '{o.name}' does not touch free material in the design space")
        f = np.zeros((nnodes, 3))
        if heat:
            f[m, 0] = o.to_heat / m.sum()
        elif o.to_push != 'DIRECTION':
            f = surface_push(o, nodes, used & ~fixed)
        else:
            if o.no_weight:
                raise ValueError(f"'{o.name}' cannot be weighed: its shape has gaps. Close it, or type in a force instead")
            f[m] = np.array(o.to_force) / m.sum()         # total force shared evenly
            if o.weight:                                  # tilted, so it acts through the centre of mass
                at = nodes.points(np.flatnonzero(m))[:, :2]
                mid = at.mean(0)
                at = at - mid
                f[m, 2] += o.to_force[2] * (at @ (np.linalg.pinv(at.T @ at) @ (o.weight[1][:2] - mid)))
        if not f.any():
            raise ValueError(f"Load '{o.name}' has zero {'heat' if heat else 'force'}")
        cases.append(f.ravel())
    if heat and not cases:                                # the whole space gives off heat
        f, m = np.zeros((nnodes, 3)), used & ~fixed
        f[m, 0] = s.heat / m.sum()
        cases = [f.ravel()]
    if afloat:
        cases = [balanced(f.reshape(-1, 3), nodes).ravel() for f in cases]
        i, j, k = np.argwhere(solid)[0]                   # three corners of one voxel stop it
        for a, b, c in ((0, 0, 0), (1, 0, 0), (0, 1, 0)): # drifting; they carry no force
            fixed[np.ravel_multi_index((i + a, j + b, k + c), dims + 1)] = True
    if not cases:
        raise ValueError("Add at least one load")
    if not s.separate:
        cases = [sum(cases)]
    balance = None
    if s.balance and s.goal == 'STIFF':
        feet = [o for o in areas['FIXED'] if o.to_foot] or areas['FIXED']
        if not feet:
            raise ValueError("Balancing needs a foot: add a fixed area where the part stands")
        foot = np.concatenate([np.column_stack(np.unravel_index(np.flatnonzero(touching(o, cells) & active.ravel()), dims))
                               for o in feet])
        if not len(foot):
            raise ValueError("The foot does not touch the design space")
        foot = foot[:, :2]
        loads, voxel = [], s.density * h ** 3 / 1000      # grams in one voxel
        for o in areas['LOAD']:                           # weighed objects: their real weight, in place of
            if o.weight:                                  # the voxels that stand for them in the part
                loads.append((o.weight[0] / voxel, *((o.weight[1][:2] - origin[:2]) / h)))
                spot = np.column_stack(np.unravel_index(np.flatnonzero(touching(o, cells) & solid.ravel()), dims))[:, :2]
                if len(spot):
                    loads.append((-len(spot), *(spot.mean(0) + 0.5)))
        if s.balance_loads:                               # a downward push is a weight
            for o in areas['LOAD']:
                if not o.weight and o.to_push == 'DIRECTION' and o.to_force[2] < 0:
                    spot = np.column_stack(np.unravel_index(np.flatnonzero(touching(o, cells)), dims))[:, :2]
                    if len(spot):
                        grams = -o.to_force[2] / GRAVITY * 1000
                        loads.append((grams / voxel, *(spot.mean(0) + 0.5)))
        amount = s.amount * 1000 / h ** 3
        balance = Balance(active, solid, foot, loads, s.balance_strength)
        balance.check(amount)
    prob = Problem(active, solid, fixed, cases, s.use_gpu, s.conduct / 1000 if heat else 0, bed,
                   s.overhang)
    prob.places = [(o.name, np.flatnonzero(touching(o, cells))) for o in areas['LOAD'] + areas['FIXED']]
    if balance:
        prob.balance = balance
    if s.use_gpu and card:
        prob.use_card()
    return prob, origin, h, refill
