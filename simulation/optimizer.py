# SPDX-License-Identifier: GPL-3.0-or-later
"""The loop that moves material from idle voxels to busy ones (SIMP)"""
import math
from collections import deque
import numpy as np

from .voxels import whole


def cone_filter(active, radius):
    """Weighted neighbor average; stops struts getting thinner than the radius."""
    R = int(math.ceil(radius)) - 1
    offs = [(i, j, k, radius - math.sqrt(i*i + j*j + k*k))
            for i in range(-R, R+1) for j in range(-R, R+1) for k in range(-R, R+1)]
    offs = [o for o in offs if o[3] > 0]

    def spread(values):
        g = np.zeros(active.shape)
        g[active] = values
        g = np.pad(g, R)
        out = np.zeros(active.shape)
        nx, ny, nz = active.shape
        for i, j, k, w in offs:
            out += w * g[R+i:R+i+nx, R+j:R+j+ny, R+k:R+k+nz]
        return out[active]

    weight = spread(np.ones(int(active.sum())))
    return lambda v: spread(v) / weight


def optimize(prob, amount, radius, max_iter, x=None, extra=0.0, soft=3.0):
    """Generator: yields (iteration, densities, change) after every step.
    amount = how many voxels' worth of material to place, not counting solid areas.
    extra = 1.0 starts with twice that much and trims it away over the first half (or, when
    carrying on, the first 8 steps).
    Give it x to carry on from an earlier shape; it then runs all max_iter steps, and
    soft < 3 lets half-dense material back in for a while so struts can still move."""
    resume = x is not None
    smooth = None if prob.gpu else cone_filter(prob.active, radius)
    room = int((~prob.solid).sum())
    amount = min(max(amount, 0.002 * room), room)         # nearly nothing ... completely full
    x = x.copy() if resume else np.full(len(prob.solid), min(1, amount * (1 + extra) / max(room, 1)))
    x[prob.solid] = 1.0
    shapes = deque(maxlen=11)                             # which voxels were part of it, lately
    settled = 0.02 if prob.gpu else 0.1                   # the processor is too slow to be this strict
    late = 0                                              # supports that finishing will still add
    for it in range(1, max_iter + 1):
        penal = min(3.0, (soft if resume else 1.0) + (0.25 if resume else 0.15) * it)   # ease in: finds better shapes
        spare = extra * max(0, 1 - it / (8 if resume else 0.5 * max_iter))
        target = float(min((amount - late) * (1 + spare), room) + prob.solid.sum())
        if prob.gpu:
            x, change = prob.gpu_step(x, penal, radius, target, it == 1)
        else:
            made = x
            if prob.printer:
                x = x if it == 1 else plan
                made = prob.printer.printed(x)
                target = prob.printer.ask(target, None if it == 1 else made)
            E = prob.low + made ** penal * (1 - prob.low)
            gain, cost = penal * made ** (penal - 1) * prob.energies(E), 1
            if prob.balance:
                gain = gain + getattr(prob, "price", 0) * prob.balance.counter_worth()
            if prob.printer:
                gain, cost = prob.printer.shared(gain + 80 * getattr(prob, "price", 0) * (1 - made) * prob.solid)
            gain = smooth(x * gain) / np.maximum(x, 1e-3) / cost
            if prob.balance:
                gain = gain / 2 ** (prob.balance.lean @ prob.balance.side)
            lo, hi = 0.0, gain.max() * 1e4 + 1e-30
            least, most = np.maximum(x - 0.2, 1e-3), np.minimum(x + 0.2, 1)
            least[prob.solid] = most[prob.solid] = 1.0
            while hi - lo > 1e-9 * hi and hi > 1e-30:     # find the material "price"
                mid = 0.5 * (lo + hi)
                new = np.clip(x * np.sqrt(gain / mid), least, most)
                prob.price = mid
                lo, hi = (mid, hi) if new.sum() > target else (lo, mid)
            change = np.abs(new - x).max()
            x = plan = new
            if prob.printer:
                x = prob.printer.printed(plan)
        if penal == 3.0 and it % 5 == 0 and prob.printer:
            made = prob.printer.finish(x, prob.solid)[0]
            more = float((made >= 0.5).sum() - max(x.sum(), (x >= 0.5).sum()))
            late += 0.3 * (min(max(more, 0), 0.15 * amount) - late)    # gently, or it would starve the part
        if prob.balance:
            if penal == 3.0 and it % 5 == 0:
                body = whole(prob, made if prob.printer else x)
                loose = (x >= 0.5) & ~body
                if not prob.printer and loose.sum() > 0.002 * body.sum():      # clear away loose lumps
                    x = np.where(loose, 1e-3, x)
                    if prob.gpu:
                        prob.load(x)
                prob.balance.expect(x, body)
            prob.balance.steer(x)
        yield it, x, change
        shapes.append(x[~prob.solid] >= 0.5)
        if (not resume or soft < 3) and penal == 3.0 and spare == 0 and (
                not prob.balance or prob.balance.off == 0) and len(shapes) == 11 and (
                (shapes[0] ^ shapes[-1]).sum() < settled * shapes[-1].sum() or not room):
            return                                        # settled: hardly any of it moved in the last 10 steps
