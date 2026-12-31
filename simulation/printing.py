# SPDX-License-Identifier: GPL-3.0-or-later
"""Shapes that print without supports"""
import math
import numpy as np


class Printer:
    """The no-supports rule: a voxel needs material in the layer below, straight under it or
    up to so far aside that overhangs are at least as steep as asked, on average over the layers.
    Reach 0 = straight under only, 1 = also the 4 beside, 2 = also diagonally, 3 = two aside.
    The same sums as the shaders above, for the processor, and the final check."""
    def __init__(self, active, bed, steep=math.pi / 4):
        self.active, self.bed = active, bed
        self.degrees = math.degrees(steep)
        aside = np.floor(np.arange(active.shape[2] + 1) / math.tan(steep) + 1e-3).astype(int)
        self.reach = [0] + [0 if b == a else 3 if b > a + 1 else 1 + b % 2
                            for a, b in zip(aside[:-1].tolist(), aside[1:].tolist())]
        self.asked = None

    def ask(self, target, x):
        """How much to plan so that the target is what gets printed."""
        if self.asked and x is not None:
            target = target * float(np.clip(self.asked / max(x.sum(), 1e-9), 0.8, 2.5))
        self.asked = target
        return target

    @staticmethod
    def spots(reach):
        return [(i, j) for i in range(-2, 3) for j in range(-2, 3)
                if max(abs(i), abs(j)) <= (reach + 1) // 2 and (reach == 2 or abs(i) + abs(j) <= reach)]

    @staticmethod
    def around(layer, reach):
        """That layer moved each way within reach."""
        pad, (n, m) = np.pad(layer, 2), layer.shape
        return [pad[2 + i:2 + i + n, 2 + j:2 + j + m] for i, j in Printer.spots(reach)]

    def below(self, layer, k):
        """The layer under layer k, moved each way a voxel of layer k may lean on it."""
        return self.around(layer, self.reach[k])

    def printed(self, plan):
        y, roof = np.zeros(self.active.shape), np.ones(self.active.shape)
        full = np.zeros(self.active.shape)
        full[self.active] = plan
        for k in range(y.shape[2]):
            if k:
                near = np.array(self.below(y[:, :, k - 1], k))
                m = np.maximum(near.max(0), 1e-9)
                roof[:, :, k] = np.maximum(1e-3, m * ((near / m) ** 40).sum(0) ** 0.025)
            else:
                roof[:, :, 0] = 1e-3
            roof[:, :, k][self.bed[:, :, k] | ~self.active[:, :, k]] = 1
            d = full[:, :, k] - roof[:, :, k]
            y[:, :, k] = np.clip(0.5 * (full[:, :, k] + roof[:, :, k] - np.sqrt(d * d + 2.5e-5) + 0.005), 1e-3, 1) * self.active[:, :, k]
        d = full - roof
        self.last = y, roof, 0.5 + 0.5 * d / np.sqrt(d * d + 2.5e-5)
        return y[self.active]

    def shared(self, worth):
        """Worth of each printed voxel -> worth and cost of each planned one."""
        y, roof, lean = self.last
        out = []
        for v in (worth, np.ones(len(worth))):
            g = np.zeros(y.shape)
            g[self.active] = v
            for k in range(y.shape[2] - 2, -1, -1):
                on = (self.active & ~self.bed)[:, :, k + 1]
                for a, top in zip(self.below(g[:, :, k + 1] * lean[:, :, k + 1] * on, k + 1), self.below(roof[:, :, k + 1], k + 1)):
                    g[:, :, k] += a * np.minimum(1, y[:, :, k] / np.maximum(top, 1e-3)) ** 39 * self.active[:, :, k]
            out.append((g * (1 - lean))[self.active])
        return out[0], np.maximum(out[1], 0.1)

    def supported(self, body, keep):
        """Build up from the bed, leaving out whatever would hang in the air. keep is always
        built. Returns (what is built, what hangs)."""
        out, hangs = np.zeros_like(body), np.zeros_like(body)
        for k in range(body.shape[2]):
            held = self.bed[:, :, k].copy()
            if k:
                held |= np.any(self.below(out[:, :, k - 1], k), axis=0)
            out[:, :, k] = body[:, :, k] & (held | keep[:, :, k])
            hangs[:, :, k] = out[:, :, k] & ~held
        return out, hangs

    def finish(self, x, solid):
        """Make the finished part obey the rule exactly: drop what hangs, and grow thin trees
        under solid areas that still need them. Returns (densities, voxels added, voxels that
        cannot be held up)."""
        keep, body = np.zeros(self.active.shape, bool), np.zeros(self.active.shape, bool)
        keep[self.active], body[self.active] = solid, (x >= 0.5) | solid
        built, hangs = self.supported(body, keep)
        far = 1e6
        steps = np.full(body.shape, far)                  # what it takes from here down to something held
        price = np.ones(body.shape)                       # half-formed material is the cheapest way
        price[self.active] = np.maximum(0.1, 1 - 1.8 * x)
        held = built & ~hangs
        for k in range(body.shape[2]):                    # held by something that itself hangs does not count
            if k:
                held[:, :, k] &= self.bed[:, :, k] | np.any(self.below(held[:, :, k - 1], k), axis=0)
                steps[:, :, k] = price[:, :, k] + np.min([np.where(a == 0, far, a - 1) for a in self.below(steps[:, :, k - 1] + 1, k)], axis=0)
            steps[:, :, k][self.bed[:, :, k]] = 0.1
            steps[:, :, k][~self.active[:, :, k]] = far
            steps[:, :, k][held[:, :, k]] = 0
        def rank(n):                                      # branches gather on ever rounder numbers
            i = np.arange(n) + 1024
            return sum((i % 2 ** b == 0).astype(float) for b in range(1, 6))
        rx, ry = rank(body.shape[0]), rank(body.shape[1])
        score = steps - 0.05 * (rx[:, None] + ry[None])[:, :, None]
        new, need = np.zeros_like(body), (built & ~held)
        stuck = 0
        for k in range(body.shape[2] - 1, 0, -1):
            i, j = np.nonzero((need | new)[:, :, k] & ~held[:, :, k] & ~self.bed[:, :, k])
            if not len(i):
                continue
            ways = self.spots(self.reach[k])
            near = np.pad(score[:, :, k - 1], 2, constant_values=far)
            pick = np.array([near[i + 2 + a, j + 2 + b] for a, b in ways])
            best = pick.argmin(0)
            ok = pick.min(0) < far / 2
            stuck += int((~ok).sum())
            ways = np.array(ways)[best[ok]]
            new[i[ok] + ways[:, 0], j[ok] + ways[:, 1], k - 1] = True
        new &= ~built
        thick = new.copy()                                # three voxels across, not one
        for k in range(body.shape[2]):
            thick[:, :, k] = np.any(self.around(new[:, :, k], 1), axis=0)
        done, _ = self.supported((built | thick) & self.active, keep)
        for k in range(1, body.shape[2]):                 # a step aside gets a shoulder, so no gaps
            if not self.reach[k]:
                continue
            low, here = done[:, :, k - 1], done[:, :, k]
            firm = here & (low | np.any(self.around(here & low, 1), axis=0))
            step = np.any(self.around(here & ~firm, max(2, self.reach[k])), axis=0) & self.active[:, :, k]
            over = step & low
            done[:, :, k] |= over | (step & np.any(self.around(over, 1), axis=0))
        x = x.copy()
        was, now = body[self.active], done[self.active]
        x[now & ~was], x[now & (x < 0.5)], x[~now & (x >= 0.5)] = 1, 1, 1e-3
        return x, int((done & ~body).sum()), stuck
