# SPDX-License-Identifier: GPL-3.0-or-later
"""Small helpers for grids of voxels"""
import numpy as np


def connected(mask, seed, diagonal=False):
    """Flood fill: the part of mask reachable from seed."""
    todo, found = np.pad(mask, 1), np.pad(seed & mask, 1)
    shape, todo, found = found.shape, (todo & ~found).ravel(), found.ravel()
    steps = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                      if (i or j or k) and (diagonal or abs(i) + abs(j) + abs(k) == 1)])
    steps = steps @ (shape[1] * shape[2], shape[2], 1)
    edge = np.flatnonzero(found)
    while len(edge):                                      # only look around what was just added
        near = (edge[:, None] + steps).ravel()
        near = near[todo[near]]
        todo[near] = False
        found[near] = True
        edge = np.unique(near)
    return found.reshape(shape)[1:-1, 1:-1, 1:-1]


def whole(prob, x):
    """The solid voxels that will be left: not loose ones."""
    grid, seed = np.zeros(prob.shape, bool), np.zeros(prob.shape, bool)
    grid[prob.active], seed[prob.active] = x >= 0.5, prob.solid
    return connected(grid, seed, diagonal=prob.printer is not None)[prob.active]
