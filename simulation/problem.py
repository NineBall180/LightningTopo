# SPDX-License-Identifier: GPL-3.0-or-later
"""The equations of one part, on the graphics card or the processor"""
import hashlib, math
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from ..jobs import Abandoned, check_stop, on_main
from .elements import CORNERS, E_MIN, H_MIN, KE, KH
from .mac_solver import gpu_solver
from .printing import Printer


HELPER = ThreadPoolExecutor(1)                           # one small job at a time, beside the solver
ALLOW_CPU = "To run on the processor instead (much slower), uncheck Use graphics card"


class Problem:
    """Voxel grid, supports and loads. Only voxels that may hold material are kept."""
    blocks_known = {}                                     # see full_block

    def __init__(self, active, solid, fixed_nodes, load_cases, use_gpu=True, conduct=0, bed=None, steep=math.pi / 4):
        self.balance = None
        self.printer = Printer(active, bed, steep) if bed is not None else None
        self.conduct = conduct                            # W/mm per degree; 0 = not about heat
        self.K, self.low = (KH, H_MIN) if conduct else (KE, E_MIN)
        self.active = active
        self.shape = active.shape
        ns = tuple(n + 1 for n in active.shape)
        self.nn = ns[0] * ns[1] * ns[2]
        self.solid = solid[active]
        used = np.zeros(ns, bool)
        for i, j, k in CORNERS:
            used[i:i+ns[0]-1, j:j+ns[1]-1, k:k+ns[2]-1] |= active
        self.used = used.ravel() & ~fixed_nodes
        self.free = np.repeat(self.used, 3)
        self.forces = [np.where(self.free, f, 0.0) for f in load_cases]
        self.sizes = [float(np.linalg.norm(f)) for f in self.forces]
        self.age, self.gpu, self.pending = 0, None, None
        self.band, self.band_age, self.full_matrix, self.ready = None, 0, None, False
        self.held, self.kind = fixed_nodes, active.astype(np.float32) + (solid & active)
        self.setup_coarse(ns, 700 if use_gpu else 1000)
        if not use_gpu:                                   # the processor needs every voxel's nodes
            nodes = np.ravel_multi_index((np.argwhere(active)[:, None] + CORNERS).reshape(-1, 3).T, ns)
            self.edof = (nodes[:, None] * 3 + np.arange(3)).reshape(-1, 24)
            self.u = [np.zeros(self.nn * 3) for _ in load_cases]

    def use_card(self):
        try:
            self.gpu = gpu_solver()(self.shape, self.coarse_shape, self.block, self.middle_grid(), self.kind, self.held, self.forces,
                                 bool(self.conduct), self.printer and self.printer.bed)
            self.gpu.reach = self.printer.reach if self.printer else None
        except Abandoned:
            raise
        except Exception as e:
            print("LightningTopo: graphics card error:", e)
            raise ValueError(f"The graphics card could not be used. {ALLOW_CPU}")

    def near_material(self, x):
        """Voxels worth solving: any with material, plus room around them to grow into."""
        if self.conduct:
            return self.active                            # empty space warms up too
        near = np.zeros(self.shape, bool)
        near[self.active] = (x > 0.01) | self.solid
        box = []
        for ax in range(3):
            at = np.flatnonzero(near.any(tuple(a for a in range(3) if a != ax)))
            box.append(slice(max(0, at[0] - 3), at[-1] + 4) if len(at) else slice(None))
        part = near[tuple(box)]
        for ax in range(3):                               # 1 + 2 = 3 voxels to every side
            for step in (1, 2):
                low, high = (tuple(cut if a == ax else slice(None) for a in range(3)) for cut in (slice(None, -step), slice(step, None)))
                old = part.copy()
                part[high] |= old[low]
                part[low] |= old[high]
        near &= self.active
        return self.active if near.sum() > 0.6 * self.active.sum() else near

    def solve_gpu(self, x, penal, whole=False, tol=0.3, reuse=False):
        """Bend the part under every load. x is only used to choose what to solve.
        30% accuracy steers the material just as well as 0.1%, in a fraction of the time."""
        g = self.gpu
        # There is room for two steps of growth, so the choice can serve twice.
        self.band_age += 1
        keep = reuse and self.band_age % 2 and self.band is not None
        first = self.active if whole else self.band if keep else self.near_material(x)
        for band in [first] if first is self.active else [first, self.active]:
            if band is not self.band:
                self.band, self.band_age = None, 0
                touched = np.zeros([n + 1 for n in self.shape], bool)
                a, b, c = self.shape
                for i, j, k in CORNERS:
                    touched[i:i+a, j:j+b, k:k+c] |= band
                g.use(band.ravel(), touched.ravel() & self.used)
                self.band, self.in_band = band, np.flatnonzero(band[self.active])
            g.set_stiffness(penal, whole)
            g.iterations = 0
            if all(g.solve(i, tol * f, max(tol, 0.02) * f) for i, f in enumerate(self.sizes)):
                return
            g.forget()                                    # perhaps a piece came loose: use all
        raise ValueError("The graphics card could not solve this shape: the part is barely held "
                         f"together. Raise Material or shrink the design space. {ALLOW_CPU}")

    def refresh_inverse(self, x, penal, wait):
        """The coarse grid only affects speed, not the answer, so an old one will do while
        the next is worked out in the background."""
        self.age += 1
        if self.pending is None and (wait or self.age % 3 == 0):
            self.pending = HELPER.submit(lambda: self.prepared(self.low + x ** penal * (1 - self.low)))
        if self.pending and (wait or self.pending.done()):
            self.gpu.send_matrix(self.pending.result())
            self.pending = None

    def load(self, x):
        grid = np.zeros(self.shape, np.float32)
        grid[self.active] = x
        self.gpu.send("x", np.resize(grid, max(4, grid.size)))

    def gpu_step(self, x, penal, radius, target, first):
        if first:
            self.load(x)
        self.refresh_inverse(x, penal, first)
        self.ready = True
        if self.printer:
            if first:
                on_main(self.gpu.begin_print)()
            target = self.printer.ask(target, None if first else x)
        self.solve_gpu(x, penal, reuse=not first)
        change = self.gpu.move_material(penal, radius, target, *((self.balance.lean, self.balance.counter()) if self.balance else ()))
        found = self.gpu.densities()
        if len(found) == len(self.solid):
            return found, change
        x = np.full(len(self.solid), 1e-3, np.float32)
        x[self.in_band] = found
        return x, change

    def stress(self, h):
        """Von Mises stress (N/mm2 = MPa) that solid material in each voxel would feel, or
        for heat, how many degrees it is warmer than the cold side."""
        if self.gpu:
            return self.gpu.stresses(1 / (self.conduct * h) if self.conduct else 1 / h ** 2)
        out = np.zeros(self.shape)
        if self.conduct:
            for u in self.u:
                out[self.active] = np.maximum(out[self.active], u[self.edof[:, ::3]].mean(1) / (self.conduct * h))
            return out
        for u in self.u:
            g = np.einsum('eni,nj->eij', u[self.edof].reshape(-1, 8, 3), (CORNERS * 2 - 1) * 0.25)
            g = (g + g.transpose(0, 2, 1)) / 2
            g -= np.einsum('eii->e', g)[:, None, None] / 3 * np.eye(3)
            out[self.active] = np.maximum(out[self.active], np.sqrt(1.5 * (g ** 2).sum((1, 2))) / 1.3 / h ** 2)
        return out

    def compliance(self, x, tol=1e-3):
        """How far the loads move the part (x = None: a completely full design space)."""
        if not self.gpu:
            E = np.ones(len(self.solid)) if x is None else self.low + x ** 3 * (1 - self.low)
            return E @ self.energies(E, True)
        if x is None and self.full_matrix:
            self.gpu.send_matrix(self.full_matrix.result())
            self.ready = False
        elif x is None or not self.ready:                 # after a run, its last one will do
            if self.pending:
                self.pending.result()
                self.pending = None
            self.refresh_inverse(np.ones(len(self.solid)) if x is None else x, 3.0, True)
            self.ready = x is not None
        if x is not None:
            self.load(x)
        self.solve_gpu(x, 3.0, x is None, tol)
        return sum(self.gpu.work_done(i) for i in range(len(self.forces)))

    def middle_grid(self):
        """A grid between the voxels and the coarse one: (nodes, voxels per block, how much a voxel adds to the
        stiffness of a node by where it is, 1 for each node that is not beside a support)."""
        m, ns = self.step, tuple(n + 1 for n in self.shape)
        at = (np.indices((2 * m,) * 3).reshape(3, -1).T - m)[:, None] + CORNERS
        w = np.maximum(0, 1 - np.abs(at) / m).prod(2)
        K = self.K.reshape(8, 3, 8, 3)
        table = np.stack([np.einsum('ea,ab,eb->e', w, K[:, d, :, d], w) for d in range(3)], 1)
        nodes = tuple(math.ceil((n - 1) / m) + 1 for n in ns)
        near = self.held.reshape(ns)
        for ax in range(3):                               # any held node less than m away?
            lines = np.moveaxis(near, ax, 0)
            lines = np.stack([lines[max(0, i * m - m + 1):i * m + m].any(0) for i in range(nodes[ax])])
            near = np.moveaxis(lines, 0, ax)
        return nodes, m, table.astype(np.float32), 1 - near.astype(np.float32)

    def full_block(self, tol):
        """compliance(None, tol), remembered while the design space, supports and loads stay the same."""
        key = hashlib.blake2b(repr((self.shape, self.conduct > 0, tol)).encode())
        for part in (self.active, self.held):
            key.update(np.packbits(part))
        for f in self.forces:
            at = np.flatnonzero(f)
            key.update(at)
            key.update(f[at])
        if key.digest() not in Problem.blocks_known:
            Problem.blocks_known = {key.digest(): self.compliance(None, tol)}
        return Problem.blocks_known[key.digest()]

    def setup_coarse(self, ns, limit):
        """A much coarser grid that quickly carries forces across the whole part."""
        c = 2
        while 3 * np.prod([math.ceil((n - 1) / c) + 1 for n in ns]) > limit:
            c += 1
        parts = 3 if c > 5 else 2                         # middle blocks along each side of a coarse one
        self.step = math.ceil(c / parts)
        c = parts * self.step
        cn = [math.ceil((n - 1) / c) + 1 for n in ns]
        self.coarse_shape, self.block = tuple(cn), c
        self.interp = []                                  # 1D linear interpolation per axis
        for n, m in zip(ns, cn):
            i = np.arange(n)
            self.interp.append(np.maximum(0, 1 - np.abs(i[:, None] / c - np.arange(m))))
        self.nblocks = int(np.prod(cn))
        # Voxels at the same place in a block share one matrix, and that is quadratic along
        # each axis, so 3 x 3 x 3 samples describe all of them.
        at = np.array([0, (c - 1) / 2, c - 1])
        self.line = np.array([np.prod([(np.arange(c) - b) / (a - b) for b in at if b != a], axis=0) for a in at])
        self.pos_K = self.reduced(np.stack(np.meshgrid(at, at, at, indexing='ij'), -1).reshape(-1, 3), c, 1.0)
        self.blocks = tuple(m - 1 for m in cn)
        self.cdof = self.coarse_dofs(np.indices(self.blocks).reshape(3, -1).T, cn)
        # ...except beside supports, where the held corners must be left out.
        held, beside = self.held.reshape(ns), np.zeros(self.shape, bool)
        for i, j, k in CORNERS:
            beside |= held[i:i+ns[0]-1, j:j+ns[1]-1, k:k+ns[2]-1]
        cells = np.argwhere(beside & self.active)
        nodes = np.ravel_multi_index((cells[:, None] + CORNERS).reshape(-1, 3).T, ns).reshape(-1, 8)
        # Many of these look the same too: equally placed in their block, with the same corners held.
        spot, block = (np.ravel_multi_index(v.T, n) for v, n in ((cells % c, (c, c, c)), (cells // c, self.blocks)))
        look = spot * 256 + self.used[nodes] @ (1 << np.arange(8))
        _, one, kind = np.unique(look, return_index=True, return_inverse=True)
        free = np.repeat(self.used[nodes[one]], 3, axis=1)
        looks = self.reduced(cells[one] % c, c, free[:, :, None]).astype(np.float32)
        order = np.argsort(block, kind='stable')
        self.edge, block, kind = tuple(cells[order].T), block[order], kind[order]
        starts = np.flatnonzero(np.diff(block, prepend=-1))
        self.edge_dof = self.coarse_dofs(cells[order][starts] // c, cn)
        self.edge_blocks = [(slice(a, b), looks[kind[a:b]]) for a, b in zip(starts, [*starts[1:], len(block)])]

    @staticmethod
    def coarse_dofs(block, cn):
        nodes = np.ravel_multi_index((block[:, None] + CORNERS).reshape(-1, 3).T, cn).reshape(-1, 8)
        return (nodes[:, :, None] * 3 + np.arange(3)).reshape(-1, 24)

    def reduced(self, pos, c, mask):
        t = (pos[:, None] + CORNERS) / c                  # fine corners inside the block
        w = np.prod(np.where(CORNERS[None, None], t[:, :, None], 1 - t[:, :, None]), axis=3)
        T = np.einsum('eab,ij->eaibj', w, np.eye(3)).reshape(-1, 24, 24) * mask
        return (T.transpose(0, 2, 1) @ (self.K @ T)).reshape(-1, 576)

    def prepared(self, E):
        """The coarse grid's matrix, ready to send to the card."""
        return self.gpu.prepare(self.coarse_matrix(E))

    def coarse_matrix(self, E):
        n, c = 3 * self.nblocks, self.block
        grid = np.zeros([b * c for b in self.blocks])
        a, b, d = self.shape
        grid[:a, :b, :d][self.active] = E
        at_edge = grid[self.edge].astype(np.float32)
        grid[self.edge] = 0
        for blocks in self.blocks:                        # each pass blends one axis and rotates
            grid = np.moveaxis(grid, 0, -1)
            grid = grid.reshape(*grid.shape[:-1], blocks, c) @ self.line.T
            grid = grid.reshape(*grid.shape[:-2], blocks * 3)
        X, Y, Z = self.blocks
        w = grid.reshape(X, 3, Y, 3, Z, 3).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 27)
        rows = np.concatenate([self.cdof, self.edge_dof])
        edges = [np.einsum('e,ek->k', at_edge[part], K) for part, K in self.edge_blocks]
        blocks = np.concatenate([w @ self.pos_K, np.reshape(edges, (-1, 576))])
        idx = (rows[:, :, None] * n + rows[:, None, :]).ravel()
        A = np.bincount(idx, blocks.ravel(), n * n).reshape(n, n)
        diag = A.diagonal().copy()
        A[np.diag_indices(n)] += np.where(diag > 1e-12, diag * 1e-6, 1)
        return A

    def coarse_step(self, inverse, r):
        X, Y, Z = self.interp
        g = r.reshape(len(X), len(Y), len(Z), 3)
        for M in (X, Y, Z):                               # each pass rotates the axes
            g = np.tensordot(g, M, (0, 0))
        g = np.moveaxis(g, 0, 3)
        g = (inverse @ g.ravel()).reshape(g.shape)
        for M in (X, Y, Z):
            g = np.tensordot(g, M, (0, 1))
        return np.moveaxis(g, 0, 3).ravel() * self.free

    def solve(self, E, case, inverse, tol=1e-3, max_iter=3000):
        """Preconditioned conjugate gradients; never builds the big matrix."""
        n, flat, free, f = self.nn * 3, self.edof.ravel(), self.free, self.forces[case]
        diag = np.bincount(flat, (E[:, None] * np.diag(self.K)).ravel(), n)
        inv = np.where(free, 1 / np.where(diag > 0, diag, 1), 0)

        def K(v):
            return np.bincount(flat, ((v[self.edof] @ self.K) * E[:, None]).ravel(), n) * free

        u = self.u[case]                                  # start from the last answer
        r = f - K(u)
        z = inv * r + self.coarse_step(inverse, r)
        p, rz, goal = z.copy(), r @ z, tol * np.linalg.norm(f)
        for _ in range(max_iter):
            if np.linalg.norm(r) <= goal:
                break
            check_stop()
            Kp = K(p)
            a = rz / (p @ Kp)
            u = u + a * p
            r = r - a * Kp
            z = inv * r + self.coarse_step(inverse, r)
            rz, old = r @ z, rz
            p = z + (rz / old) * p
        self.u[case] = u
        return u

    def energies(self, E, refresh=False):
        """Strain energy per voxel at full stiffness, summed over load cases."""
        if refresh or self.age % 4 == 0:                  # slow to build, so reuse it; it
            self.inverse = np.linalg.inv(self.coarse_matrix(E))         # only affects speed, not the answer
        self.age += 1
        total = 0
        for case in range(len(self.forces)):
            ue = self.solve(E, case, self.inverse)[self.edof]
            total = total + np.einsum('ij,ij->i', ue @ self.K, ue)
        return total
