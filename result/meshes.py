# SPDX-License-Identifier: GPL-3.0-or-later
"""Fast ways to fill and check meshes"""
import numpy as np


def fill_mesh(me, pts, quads):
    """Same as from_pydata, but many times faster: attributes are copied in one go."""
    if not len(quads):
        return
    me.vertices.add(len(pts))
    me.loops.add(4 * len(quads))
    me.polygons.add(len(quads))
    me.attributes["position"].data.foreach_set("vector", np.ascontiguousarray(pts, np.float32).ravel())
    me.attributes[".corner_vert"].data.foreach_set("value", np.ascontiguousarray(quads, np.intc).ravel())
    me.polygons.foreach_set("loop_start", np.arange(len(quads), dtype=np.intc) * 4)
    me.update(calc_edges=True)


def watertight(me):
    """Is every edge shared by exactly two faces?"""
    ends = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("edge_index", ends)
    return len(ends) > 0 and bool((np.bincount(ends, minlength=len(me.edges)) == 2).all())


def block_faces(full, place):
    """Outside faces of every filled voxel, as corner points and quads."""
    ns, solid, quads = [n + 1 for n in full.shape], np.pad(full, 1), []
    for ax in range(3):
        u, v = np.eye(3, dtype=int)[(ax + 1) % 3], np.eye(3, dtype=int)[(ax + 2) % 3]
        for side in (0, 1):
            beside = np.roll(solid, 1 - 2 * side, ax)[1:-1, 1:-1, 1:-1]
            a = np.argwhere(full & ~beside) + side * np.eye(3, dtype=int)[ax]
            ring = [a, a + u, a + u + v, a + v]           # turned so that it faces outwards
            quads.append(np.stack([np.ravel_multi_index(c.T, ns) for c in (ring if side else ring[::-1])], 1))
    used, quads = np.unique(np.concatenate(quads), return_inverse=True)
    pts = np.column_stack(np.unravel_index(used, ns)) * place[3] + np.array(place[:3])
    return pts, quads.reshape(-1, 4)
