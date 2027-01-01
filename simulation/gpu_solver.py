# SPDX-License-Identifier: GPL-3.0-or-later
"""Solves K u = f on the graphics card, and updates the shape there too"""
import time
import bpy, gpu
import numpy as np

from ..jobs import check_stop, on_main
from .elements import E_MIN, H_MIN, KE, KH, MOVED_P, MOVED_U, write_bend
from .helper_grids import GLSL_COARSE, GLSL_DOWN, GLSL_GATHER, GLSL_INVERT, GLSL_MIDDLE, GLSL_UP, GLSL_WEIGH
from .metal import for_metal, on_metal
from .shaders import (
    GLSL_ADD_UP, GLSL_ADOPT, GLSL_APPLY, GLSL_BEGIN, GLSL_BELOW, GLSL_BLUR, GLSL_COUNTER, GLSL_DIAG,
    GLSL_ENERGY, GLSL_EVEN, GLSL_FALL, GLSL_HALF, GLSL_KEEP, GLSL_LIFT, GLSL_MARK, GLSL_MISS, GLSL_NARROW,
    GLSL_NEW, GLSL_PACK, GLSL_RISE, GLSL_SETTLE, GLSL_SHARE, GLSL_STIFF, GLSL_STRESS, GLSL_SUM, GLSL_TENT,
    GLSL_TRY, GLSL_TURN, GLSL_UPDATE, GLSL_VALUE, GLSL_WARMTH, GLSL_WORK, GLSL_WORTH, of_plan)


class GpuSolver:
    """Every part of a step on the graphics card, through Blender's own gpu module."""
    shaders = {}
    VECTORS, WIDTH = ("u", "p", "q", "r", "z", "inv"), 4  # the solver's own, and the numbers per node
    # Blender keeps pointers to these names, so they must never be freed.
    names = {b: b + "[]" for b in ("u p q r z inv E KE S sums slices rc zc Ainv lines spans cells list U L F "
                                   "band kind x plan roof cost bed gain w P bits f0 f1 wall speed drag looks tiny spare rm zm im table "
                                   "near rates").split()}
    KINDS = {**dict.fromkeys("E S band kind x plan roof cost bed gain w P wall speed drag tiny".split(), "float"),
             "sums": "vec2", "looks": "vec2", "cells": "uint", "spans": "uint", "list": "uint", "bits": "uint", "f0": "uint", "f1": "uint"}

    @on_main
    def __init__(self, shape, coarse, block, middle, kind, fixed, forces, heat=False, bed=None):
        if bpy.app.background:
            gpu.init()
        self.batch, self.shape, nodes = 4, shape, tuple(n + 1 for n in shape)
        self.nn, self.nc = int(np.prod(nodes)), int(np.prod(shape))
        self.nodes, self.voxels = (*nodes, self.nn), (*shape, self.nc)
        self.cell_groups = -(-self.nc // 256)
        if heat not in GpuSolver.shaders:
            up, bend = GLSL_ADD_UP, write_bend(KH if heat else KE)
            todo = {
                "apply": (up + MOVED_P + bend + GLSL_APPLY, "size count", "p q inv E KE sums list"),
                "miss": (up + MOVED_U + bend + GLSL_MISS, "size count", "U L F r inv E KE sums list"),
                "work": (up + GLSL_WORK, "size", "U F sums"),
                "adopt": (GLSL_ADOPT, "count", "U L u list"),
                "update": (GLSL_UPDATE, "count", "u r p q S list"),
                "turn": (GLSL_TURN, "count", "p z S list"),
                "down": (GLSL_DOWN, "size grid stage count", "r lines slices rm spans", 64),
                "gather": (GLSL_GATHER, "size grid", "rm rc", 32),
                "weigh": (GLSL_WEIGH, "size grid", "E table im", 32),
                "middle": (GLSL_MIDDLE, "size grid", "rm zc zm im", 64),
                "coarse": (GLSL_COARSE, "grid", "rc zc Ainv", 32),
                "invert": (GLSL_INVERT, "count stage", "Ainv spare"),
                "up": (up + GLSL_UP, "size grid count", "r z inv zm sums list"),
                "sum": (GLSL_SUM, "count stage", "S sums"),
                "stiff": (f"#define LOW {H_MIN if heat else E_MIN}\n" + GLSL_STIFF, "size stage penal", "E x band"),
                "diag": (GLSL_DIAG, "size", "E F KE inv"),
                "energy": (MOVED_U + GLSL_ENERGY, "size", "U L E KE gain"),
                "stress": (MOVED_U + (GLSL_WARMTH if heat else GLSL_STRESS), "size", "U L E w"),
                "half": (GLSL_HALF, "count stage penal", "w cells bits"),
                "worth": (GLSL_COUNTER + GLSL_WORTH, "size penal", "x gain w kind P"),
                "blur": (GLSL_BLUR, "size penal", "x gain w kind band"),
                "tent": (GLSL_TENT, "size stage penal", "x gain w kind band p q"),
                "tent plan": (of_plan(GLSL_TENT), "size stage penal", "plan gain w kind band p q"),
                "try": (up + GLSL_NEW + GLSL_TRY, "size", "x gain kind P sums"),
                "narrow": (GLSL_NARROW, "count stage penal", "P sums", 1),
                "settle": (GLSL_NEW + GLSL_SETTLE, "size", "x gain w kind P sums"),
                "keep": (GLSL_KEEP, "size count", "x w P sums"),
                "rise": (GLSL_BELOW + GLSL_RISE, "size stage reach", "x plan roof kind bed"),
                "value": (GLSL_COUNTER + GLSL_VALUE, "size penal", "x gain cost kind P"),
                "fall": (GLSL_BELOW + GLSL_FALL, "size stage reach", "x plan roof kind bed gain cost"),
                "share": (GLSL_BELOW + GLSL_SHARE, "size", "plan roof gain cost w"),
                "even": (GLSL_EVEN, "size", "gain cost"),
                "begin": (GLSL_BEGIN, "size", "x plan"),
                "blur plan": (of_plan(GLSL_BLUR), "size penal", "plan gain w kind band"),
                "try plan": (up + of_plan(GLSL_NEW + GLSL_TRY), "size", "plan gain kind P sums"),
                "settle plan": (of_plan(GLSL_NEW + GLSL_SETTLE), "size", "plan gain w kind P sums"),
                "keep plan": (of_plan(GLSL_KEEP), "size count", "plan w P sums"),
                "mark": (GLSL_MARK, "count", "band cells"),
                "pack": (GLSL_PACK, "count stage", "x cells bits")}
            todo.update(self.own(heat))
            GpuSolver.shaders[heat] = {name: self.build(*text) for name, text in todo.items() if text} | self.lift()
        self.shaders = GpuSolver.shaders[heat]
        blank = self.pack(np.zeros((self.nn, self.WIDTH), np.float32))
        self.buf = {k: self.upload(blank) for k in self.VECTORS}
        self.cases, self.priced = [], False
        for f in forces:                                  # w = 1 marks held nodes
            full = np.column_stack([f.reshape(-1, 3), fixed])
            self.cases.append({"U": self.upload(blank), "L": self.upload(blank), "F": self.upload(full)})
        mid, step, table, free = middle                   # nodes, voxels per block, stiffness by place, beside no support
        nm, nc = int(np.prod(mid)), int(np.prod(coarse))
        self.grid, self.middle, self.coarse = (*mid, step), (*mid, nm), (*coarse, block // step)
        lines, slices = nodes[0] * nodes[1] * mid[2], nodes[0] * mid[1] * mid[2]
        self.coarse_groups = [-(-n // 64) for n in (lines, slices, nm)], -(-nc // 32)
        self.buf["rm"], self.buf["zm"] = (self.upload(np.zeros((nm, 4), np.float32)) for _ in range(2))
        self.buf["im"] = self.upload(np.repeat(free.ravel(), 4))
        self.buf["table"] = self.upload(np.column_stack([table, table[:, :1]]))
        self.buf["lines"] = self.upload(np.zeros((lines, 4), np.float32))
        self.buf["spans"] = self.upload(np.zeros(4, np.uint32))
        self.buf["slices"] = self.upload(np.zeros((slices, 4), np.float32))
        self.buf["rc"], self.buf["zc"] = (self.upload(np.zeros((nc, 4), np.float32)) for _ in range(2))
        for name in ("Ainv", "spare"):
            self.buf[name] = self.upload(np.zeros((3 * nc * nc, 4), np.float32))
        k = np.zeros((8, 8, 3, 4), np.float32)
        k[..., :3] = (KH if heat else KE).reshape(8, 3, 8, 3).transpose(0, 2, 1, 3)
        self.buf["KE"] = self.upload(k)
        flat = np.zeros(max(4, self.nc), np.float32)
        for name in ("E", "band", "x", "gain", "w"):
            self.buf[name] = self.upload(flat)
        self.printing = bed is not None
        if self.printing:
            for name in ("plan", "roof", "cost"):
                self.buf[name] = self.upload(flat)
            self.buf["bed"] = self.upload(np.resize(bed.ravel().astype(np.float32), len(flat)))
        self.buf["kind"] = self.upload(np.resize(kind.ravel(), len(flat)))
        self.buf["list"] = self.upload(np.zeros(4, np.uint32))
        self.buf["cells"] = self.upload(np.zeros(4, np.uint32))
        self.piece = min(2 ** 20, 2048 * -(-max(self.nc, 4) // 4096))
        self.buf["bits"] = self.upload(np.zeros(self.piece, np.uint32))
        self.buf["sums"] = self.upload(np.zeros((max(self.nn, self.nc) // 256 + 2, 2), np.float32))
        self.buf["S"], self.buf["P"] = (self.upload(np.zeros(n, np.float32)) for n in (4, 16))

    @staticmethod
    @on_main
    def room(n):
        return gpu.types.Buffer('FLOAT', n)

    @staticmethod
    def pack(a):
        a = np.ascontiguousarray(a).ravel()
        a = a if a.dtype == np.uint32 else a.astype(np.float32)
        buf = GpuSolver.room(len(a))
        np.frombuffer(buf, a.dtype)[:] = a                # far quicker than passing a in
        return buf

    def upload(self, a):
        a = a if isinstance(a, gpu.types.Buffer) else self.pack(a)
        buf = gpu.types.GPUStorageBuf(a)
        if len(a) > 1_000_000:                            # reading anything back makes Blender finish
            gpu.types.GPUStorageBuf(gpu.types.Buffer('FLOAT', 4)).read()    # and let go of its copy
        return buf

    @classmethod
    def build(cls, source, constants, buffers, local=256):
        if on_metal():
            source = for_metal(source)
        info = gpu.types.GPUShaderCreateInfo()
        info.local_group_size(local)
        for c in constants.split():
            info.push_constant({"size": 'IVEC4', "grid": 'IVEC4', **dict.fromkeys(("penal", "windx", "windy", "windz"), 'FLOAT')}.get(c, 'INT'), c)
        for slot, b in enumerate(buffers.split()):
            info.storage_buf(slot, cls.KINDS.get(b, "vec4"), GpuSolver.names[b])
        if "part[" in source:
            info.typedef_source("shared vec2 part[256];\n")
        if "picture" in source:
            info.image(0, 'R32UI', 'UINT_2D', "picture", qualifiers={'WRITE'})
        info.compute_source(source)
        return gpu.shader.create_from_info(info), dict.fromkeys(buffers.split())

    def own(self, heat):
        """Shaders to use instead of the usual ones. See MacSolver."""
        return {}

    def lift(self):
        """The shader for read_back. Macs do without."""
        return {} if on_metal() else {"lift": self.build(GLSL_LIFT, "count", "bits")}

    def read_back(self, name, count):
        """The first numbers of a buffer. Reading a buffer directly takes 40 ms per MB with Vulkan. By way of a
        picture it takes 0.2 ms."""
        if on_metal():
            return np.array(np.frombuffer(self.buf[name].read(), np.uint32))[:count]
        rows = -(-count // 2048)
        picture = gpu.types.GPUTexture((2048, rows), format='R32UI')
        kept, self.buf["bits"] = self.buf.get("bits"), self.buf[name]
        self.go("lift", 8 * rows, picture=picture, count=count)
        self.buf["bits"] = kept
        return np.array(np.frombuffer(picture.read(), np.uint32))[:count]

    def go(self, name, groups, picture=None, **constants):
        shader, buffers = self.shaders[name]
        shader.bind()
        for b in buffers:
            name = buffers[b] or self.names[b]
            try:                                          # Blender lists some with the []
                shader.storage_block(name, self.buf[b])
            except BufferError:                           # and some without: remember which
                buffers[b] = b
                shader.storage_block(b, self.buf[b])
        if picture:
            shader.image("picture", picture)
        for k, v in constants.items():
            (shader.uniform_float if k in ("penal", "windx", "windy", "windz") else shader.uniform_int)(k, v)
        gpu.compute.dispatch(shader, groups, 1, 1)

    def send(self, name, a):
        packed = self.pack(a)                             # the slow part, off the main thread
        on_main(self.buf[name].update)(packed)

    def prepare(self, A):
        """What can be done with the coarse grid's matrix ahead of time, on another thread: nothing here."""
        return A

    def send_matrix(self, A):
        """Take the coarse grid's matrix, once prepared, and work out its inverse."""
        rows = np.zeros((len(A), len(A) // 3, 4), np.float32)
        rows[..., :3] = A.reshape(len(A), -1, 3)
        self.send("Ainv", rows)
        self.invert(len(A) // 3)

    @on_main
    def invert(self, n):
        """Blender's numpy has no fast routine for this: the card is 20 times quicker."""
        for k in range(n):
            self.go("invert", -(-n * n // 256), count=n, stage=k)
            self.buf["Ainv"], self.buf["spare"] = self.buf["spare"], self.buf["Ainv"]

    def use(self, band, touched):
        """Solve only these voxels and these nodes (true or false for each)."""
        nodes = np.flatnonzero(touched)
        self.count, self.groups = len(nodes), max(1, -(-len(nodes) // 256))
        self.replace("list", nodes)
        # Which pieces of each vertical line pass anything down to the coarse grid?
        X, Y, Z = self.nodes[:3]
        parts = np.logical_or.reduceat(touched.reshape(X * Y, Z), np.arange(0, Z, self.grid[3]), axis=1)
        near = np.zeros((X * Y, self.grid[2]), bool)
        near[:, :parts.shape[1]] = parts[:, :self.grid[2]]
        near[:, 1:] |= parts[:, :self.grid[2] - 1]
        spans = np.flatnonzero(near)
        self.spans = len(spans)
        self.replace("spans", spans)
        on_main(self.buf["lines"].clear_to_zero)()
        self.solved = np.flatnonzero(band)
        self.replace("cells", self.solved)
        self.mark_band()

    def replace(self, name, index):
        """Swap in a list that is only as long as it needs to be."""
        self.buf[name] = on_main(self.upload)(self.pack(np.resize(index, max(4, len(index))).astype(np.uint32)))

    @on_main
    def mark_band(self):
        self.buf["band"].clear_to_zero()
        self.go("mark", -(-len(self.solved) // 256), count=len(self.solved))

    @on_main
    def set_stiffness(self, penal, whole=False):
        self.go("stiff", self.cell_groups, size=self.voxels, penal=penal, stage=int(whole))
        self.buf.update(self.cases[0])
        self.go("diag", -(-self.nn // 256), size=self.nodes)
        self.go("weigh", -(-self.middle[3] // 32), size=self.voxels, grid=self.grid)

    def smooth(self, stage):
        """z = quick estimate of the answer for residual r: fine part plus coarse part."""
        a, b = self.coarse_groups
        for axis in range(3):
            groups = a[axis] if axis else -(-self.spans // 64)
            self.go("down", groups, size=self.nodes, grid=self.grid, stage=axis, count=self.spans)
        self.go("gather", b, size=self.middle, grid=self.coarse)
        self.go("coarse", b, grid=self.coarse)
        self.go("middle", a[2], size=self.middle, grid=self.coarse)
        self.go("up", self.groups, size=self.nodes, grid=self.grid, count=self.count)
        self.go("sum", 1, count=self.groups, stage=stage)

    def left(self):
        return float(np.frombuffer(self.buf["S"].read(), np.float32)[3])

    @on_main
    def begin(self, case):
        """Measure how far the current answer is off, and get ready to improve it."""
        self.buf.update(self.cases[case])
        for k in "rupqz":
            self.buf[k].clear_to_zero()
        self.go("miss", self.groups, size=self.nodes, count=self.count)
        self.go("sum", 1, count=self.groups, stage=3)
        left = self.left()
        self.smooth(2)
        return left

    @on_main
    def turns(self, stop):
        """A short burst of iterations, so that the screen can redraw in between."""
        g, began, done, left = self.groups, time.time(), 0, np.inf
        while left > stop and time.time() - began < 0.03:
            for _ in range(self.batch):
                self.go("turn", g, count=self.count)
                self.go("apply", g, size=self.nodes, count=self.count)
                self.go("sum", 1, count=g, stage=0)
                self.go("update", g, count=self.count)
                self.smooth(1)
            left, done = self.left(), done + self.batch
        self.batch = 4 if (time.time() - began) / done < 0.01 else 1
        return left, done

    @on_main
    def adopt(self):
        self.go("adopt", self.groups, count=self.count)

    def solve(self, case, goal, passable, max_iter=1500):
        """Improve this load case's answer until the unanswered force is below goal."""
        for tries in range(10):
            left = self.begin(case)
            if left <= goal ** 2 or (tries >= 5 and left <= passable ** 2):
                return True
            stop, done = max((0.8 * goal) ** 2, 1e-8 * left), 0
            while left > stop and done < max_iter:
                check_stop()
                left, count = self.turns(stop)
                done += count
            self.iterations += done
            if not np.isfinite(left):
                return False
            self.adopt()
        return False

    @on_main
    def forget(self):
        for case in self.cases:
            case["U"].clear_to_zero()
            case["L"].clear_to_zero()

    def layers(self, name, order):
        for k in order:
            self.go(name, -(-self.shape[0] * self.shape[1] // 256), size=self.voxels, stage=k,
                    reach=self.reach[k + (name == "fall")])

    @on_main
    def begin_print(self):
        self.go("begin", self.cell_groups, size=self.voxels)
        self.layers("rise", range(self.shape[2]))

    def blur(self, plan, radius):
        self.go("blur" + plan, self.cell_groups, size=self.voxels, penal=radius)

    def find_price(self, plan, target):
        """The material "price" at which the part has the right volume."""
        self.go("narrow", 1, count=self.cell_groups, stage=0, penal=target)
        for _ in range(16):
            self.go("try" + plan, self.cell_groups, size=self.voxels)
            self.go("narrow", 1, count=self.cell_groups, stage=1, penal=target)

    @on_main
    def move_material(self, penal, radius, target, lean=(0, 0), counter=(0,) * 5):
        """Energies -> filtered gains -> new densities. Returns the biggest change."""
        g, size = self.cell_groups, self.voxels
        self.buf["gain"].clear_to_zero()
        price = np.frombuffer(self.buf["P"].read(), np.float32)[:2] if self.priced else (0, 0)
        self.priced = True
        self.buf["P"].update(self.pack(np.array([*price, 0, 0, *lean, *(counter if price[0] else (0,) * 5), 0, 0, 0, 0, 0])))
        for case in self.cases:
            self.buf.update(case)
            self.go("energy", g, size=self.nodes)
        plan = " plan" if self.printing else ""
        if plan:
            self.go("value", g, size=size, penal=penal)
            self.layers("fall", range(self.shape[2] - 2, -1, -1))
            self.go("share", g, size=size)
        else:
            self.go("worth", g, size=size, penal=penal)
        if radius > 7:                                    # 0.894: just as wide as the round one
            for axis in range(3):
                self.go("tent" + plan, g, size=size, stage=axis, penal=0.894 * radius)
        else:
            self.blur(plan, radius)
        if plan:
            self.go("even", g, size=size)
        self.find_price(plan, target)
        self.go("settle" + plan, g, size=size)
        self.go("keep" + plan, g, size=size, count=g)
        if plan:
            self.layers("rise", range(self.shape[2]))
        return float(np.frombuffer(self.buf["P"].read(), np.float32)[2])

    @on_main
    def work_done(self, case):
        """Force times movement, where the loads are."""
        groups = -(-self.nn // 256)
        self.buf.update(self.cases[case])
        self.go("work", groups, size=self.nodes)
        self.go("sum", 1, count=groups, stage=3)
        return self.left()

    @on_main
    def fetch(self, start):
        self.go("pack", self.piece // 256, count=start, stage=len(self.solved))
        return self.read_back("bits", min(self.piece, -(-len(self.solved) // 2) - start)).view(np.uint16)

    @on_main
    def fetch_stress(self, start, scale):
        if start == 0:
            self.buf["w"].clear_to_zero()
            for case in self.cases:                       # the worst of the load cases
                self.buf.update(case)
                self.go("stress", self.cell_groups, size=self.nodes)
        self.go("half", self.piece // 256, count=start, stage=len(self.solved), penal=scale)
        return self.read_back("bits", min(self.piece, -(-len(self.solved) // 2) - start)).view(np.float16)

    def stresses(self, scale):
        n = len(self.solved)
        out = np.zeros(self.nc, np.float32)
        out[self.solved] = np.concatenate([self.fetch_stress(i, scale) for i in range(0, -(-n // 2), self.piece)])[:n]
        return out.reshape(self.shape)

    def densities(self):
        """Reading back is slow, so only solved voxels, in pieces, with 16 bits each. The
        rest are empty: they drop to the minimum."""
        n = len(self.solved)
        pieces = [self.fetch(i) for i in range(0, -(-n // 2), self.piece)]
        return np.concatenate(pieces)[:n].astype(np.float32) / 65535
