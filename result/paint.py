# SPDX-License-Identifier: GPL-3.0-or-later
"""Colors by stress or temperature"""
import weakref
import numpy as np

from ..simulation.elements import CORNERS


def spread(v, times=4):
    """Share each voxel's value with its neighbors, once more for each time."""
    for _ in range(times):
        for ax in range(3):
            low, high = (tuple(cut if i == ax else slice(None) for i in range(3)) for cut in (slice(None, -1), slice(1, None)))
            wide = v * 2
            wide[high] += v[low]
            wide[low] += v[high]
            v = wide * np.float32(0.25)
    return v


class Paint:
    """Colors by stress: blue = none, green = half, red = the top 1% and above."""
    latest = None

    def __init__(self, prob, x, stress, origin, h, scene, unit, way, quick=False):
        self.scene, self.way, self.prob, self.age = scene, way, weakref.ref(prob), 0
        weight, x = np.zeros(prob.shape, np.float32), x.astype(np.float32)
        weight[prob.active] = np.where(x > 0.3, x * x * x, 0)
        filled = stress[weight > 0.125]
        self.top = float(np.percentile(filled, 99)) if len(filled) else 0.0
        self.weight, self.total = (np.pad(v, 1) for v in (weight, weight * stress))
        self.origin, self.h = np.array(origin) / unit, h / unit     # it colors Blender meshes
        self.quick = None
        if quick:                                         # while it grows: one level between each 8 voxels
            w, t = self.weight, self.total
            for ax in range(3):
                a, b = (tuple(cut if i == ax else slice(None) for i in range(3)) for cut in (slice(None, -1), slice(1, None)))
                w, t = w[a] + w[b], t[a] + t[b]
            self.quick = (t / np.maximum(w, 1e-9) * (w > 1e-9)).ravel()
        else:                                             # the steps between voxels show as stripes otherwise
            self.weight, self.total = spread(self.weight), spread(self.total)

    def colors(self, pts):
        """A color for each point, given in Blender's units."""
        at = (pts.astype(np.float32) - self.origin.astype(np.float32)) / np.float32(self.h) + np.float32(0.5)
        low = np.clip(np.floor(at).astype(np.int32), 0, np.array(self.weight.shape, np.int32) - 2)
        if self.quick is not None:
            _, m, n = self.weight.shape
            level = self.quick[low @ np.array(((m - 1) * (n - 1), n - 1, 1), np.int32)]
        else:
            part, w, t = np.clip(at - low, 0, 1), 0, 0
            ends = [(1 - part[:, i], part[:, i]) for i in range(3)]
            strides = self.weight.shape[1] * self.weight.shape[2], self.weight.shape[2], 1
            first, weight, total = low @ np.array(strides, np.int64), self.weight.ravel(), self.total.ravel()
            for c in CORNERS.astype(int):
                share = ends[0][c[0]] * ends[1][c[1]] * ends[2][c[2]]
                i = first + int(c @ strides)
                w, t = w + share * weight[i], t + share * total[i]
            level = np.where(w > 1e-9, t / np.maximum(w, 1e-9), 0)
        level = np.clip(level / max(self.top, 1e-12), 0, 1)
        if self.way == 'HEAT':                            # measured from the hot part, which is red
            level = 1 - level
        ramp = np.ones((1024, 4), np.float32)
        for i, stops in enumerate(((0.1, 0, 0.1, 1, 0.9), (0.2, 0.75, 0.8, 0.85, 0.1), (0.9, 0.85, 0.2, 0.1, 0.1))):
            ramp[:, i] = np.interp(np.linspace(0, 1, 1024), (0, 0.25, 0.5, 0.75, 1), stops)
        if self.quick is not None:                        # linear colors, one per point: Blender copies them as they are
            ramp[:, :3] = np.where(ramp[:, :3] <= 0.04045, ramp[:, :3] / 12.92, ((ramp[:, :3] + 0.055) / 1.055) ** 2.4)
        return ramp[(level * 1023 + 0.5).astype(np.int32)]

    def on(self, me, rgba=None):
        if rgba is None:
            pts = np.empty(3 * len(me.vertices), np.float32)
            me.vertices.foreach_get("co", pts)
            rgba = self.colors(pts.reshape(-1, 3))
        layer = me.color_attributes.get("Stress")
        if layer and layer.domain != ('CORNER' if self.quick is None else 'POINT'):
            me.color_attributes.remove(layer)
            layer = None
        if self.quick is not None:
            layer = layer or me.color_attributes.new("Stress", 'FLOAT_COLOR', 'POINT')
            layer.data.foreach_set("color", rgba.ravel())
            me.color_attributes.active_color = layer
            return
        corner = np.empty(len(me.loops), np.int32)        # per corner: survives the hole cutting
        me.loops.foreach_get("vertex_index", corner)
        layer = layer or me.color_attributes.new("Stress", 'BYTE_COLOR', 'CORNER')
        layer.data.foreach_set("color_srgb", rgba[corner].ravel())
        me.color_attributes.active_color = layer
