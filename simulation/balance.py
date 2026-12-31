# SPDX-License-Identifier: GPL-3.0-or-later
"""Keeps the center of mass above the foot"""
import numpy as np


class Balance:
    """Keeps the center of mass above the foot, in two ways. Material is made more expensive on the
    heavy side. And weight on the light side becomes worth something by itself, more so the
    further out, so the body swells that way. Both change after every step until it balances."""
    def __init__(self, active, solid, foot, loads, strength=0.0):
        self.strength, self.pull, self.extra = strength, np.zeros(2), []
        self.aim = 0.7 - 0.55 * strength                  # stronger = closer to the foot's middle
        at = np.argwhere(active)[:, :2].astype(np.float32)
        self.half = np.array(active.shape[:2]) / 2
        self.side = ((at + 0.5) / self.half - 1).T        # -1 ... 1 across the design space
        self.free = ~solid[active]
        self.loads = loads                                # [(weight in voxels, x, y)]
        spots = np.unique(foot, axis=0)
        self.hull = outline(np.concatenate([spots + c for c in ((0, 0), (1, 0), (0, 1), (1, 1))]))
        self.lean, self.kept, self.off = np.zeros(2), np.zeros(2), 1.0

    def counter(self):
        """What the shader needs: the foot's middle, way * worth per voxel out, worth."""
        worth = np.linalg.norm(self.pull)
        return *self.hull.mean(0), *(self.pull / self.half.max()), worth

    def counter_worth(self):
        """The same as in the shader, for the processor (per unit of material price)."""
        x, y, a, b, worth = self.counter()
        if not worth:
            return 0
        out = ((self.side.T + 1) * self.half - (x, y)) @ (a, b)
        return 2 ** (self.lean @ self.side) * np.where(out > 0, np.minimum(0.95, np.minimum(1, 5 * out / worth) * (0.5 * worth + out)), 0)

    def middle(self, x, extra=()):
        """Center of mass from above, in voxels."""
        total, moment = float(x.sum()), (self.side @ x + float(x.sum())) * self.half
        for w, a, b in [*self.loads, *extra]:
            total, moment = total + w, moment + w * np.array([a, b])
        return moment / total

    def outside(self, x, size=1.0, extra=()):
        """How far, and which way, the center of mass is from the foot (shrunk to size)."""
        c, mid = self.middle(x, extra), self.hull.mean(0)
        return c - nearest(mid + (self.hull - mid) * size, c)

    def check(self, amount):
        """Stop early if no shape could balance: not even with all material on the light side."""
        x = (~self.free).astype(np.float32)
        gap = self.outside(x)
        if np.linalg.norm(gap) > 0:
            way = gap / np.linalg.norm(gap)
            far = way @ (self.side * self.half[:, None])
            order = np.argsort(np.where(self.free, far, np.inf))
            x[order[:int(min(amount, self.free.sum()))]] = 1
            if self.outside(x) @ way > 1e-6:
                raise ValueError("This cannot balance, even with all the material on the light side. Raise Material, "
                                 "widen or move the foot, give more room opposite the load"
                                 + (", or uncheck Count the loads' weight too" if self.loads else ""))

    def expect(self, x, body):
        """Allow for what finishing will change: from densities x to solid voxels body."""
        n = float(body.sum() - x.sum())
        moment = ((self.side @ (body - x)) + n) * self.half
        n = n if abs(n) > 1 else 1.0
        self.extra = [(n, *(moment / n))]

    def steer(self, x):
        gap = self.outside(x, self.aim, self.extra) / self.half    # aim well inside, not at the edge
        self.off = float(np.linalg.norm(self.outside(x, 0.95, self.extra)))
        if self.strength:
            self.pull = self.pull * (1 if gap.any() else 0.98) - self.strength * 1.5 * gap
            self.pull *= min(1, 4 * self.strength / max(np.linalg.norm(self.pull), 1e-9))
        spread = (self.side[:, self.free] ** 2 @ x[self.free]) / (x.sum() + sum(w for w, _, _ in self.loads))
        need = np.clip(gap / (0.35 * np.maximum(spread, 1e-3)), -6, 6)
        self.kept = np.clip(self.kept * (1 if gap.any() else 0.95) + 0.15 * need, -8, 8)
        self.lean = np.clip(self.kept + 0.5 * need, -10, 10)


def outline(pts):
    """Convex outline of flat points, in order."""
    pts = sorted(set(map(tuple, np.asarray(pts, float).tolist())))
    def half(pts):
        out = []
        for q in pts:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (q[1] - out[-2][1])
                                    <= (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0])):
                out.pop()
            out.append(q)
        return out[:-1]
    return np.array(half(pts) + half(pts[::-1]))


def nearest(hull, q):
    """The point of a convex outline (inside included) closest to q."""
    a, b = hull, np.roll(hull, -1, 0)
    e, d = b - a, q - a
    if (e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0] >= 0).all():
        return q
    on = a + np.clip((e * d).sum(1) / np.maximum((e * e).sum(1), 1e-12), 0, 1)[:, None] * e
    return on[np.argmin(((on - q) ** 2).sum(1))]
