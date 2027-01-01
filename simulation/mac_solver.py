# SPDX-License-Identifier: GPL-3.0-or-later
"""The solver for Apple graphics: the same sums as GpuSolver, arranged so that far less goes in and out of memory"""
import math, re, time
import bpy, gpu
import numpy as np

from ..jobs import on_main
from .elements import CORNERS, KE, KH
from .gpu_solver import GpuSolver
from .helper_grids import GLSL_BETWEEN, GLSL_MIDDLE
from .metal import METAL_ADD_UP, on_metal
from .shaders import GLSL_DIAG, GLSL_TENT, of_plan


# An Apple chip shares its memory with the processor, and waiting for that memory is what takes the time. So
# vectors are 3 numbers here and not 4, and the steps of a turn are merged: "z" is never stored, and u catches up
# one turn later, when p is being read anyway.
def write_pull(numbers):
    """The same force as write_bend, but voxel by voxel: a quarter quicker here, though it has more to multiply."""
    K = numbers.reshape(8, 3, 8, 3)
    code = ["vec3 pull(int n) {",
            "  ivec3 c = ivec3(n / (size.y * size.z), (n / size.z) % size.y, n % size.z);",
            "  int sx = size.y * size.z, sy = size.z, last = size.w - 1; vec3 f = vec3(0);",
            "  int ty = size.z - 1, tx = (size.y - 1) * ty, o = c.x * tx + c.y * ty + c.z;",
            "  bvec3 low = greaterThan(c, ivec3(0)), high = lessThan(c, size.xyz - 1);"]
    for x, y, z in np.ndindex(3, 3, 3):
        if (x, y, z) != (1, 1, 1):                        # itself: no movement
            code.append(f"  vec3 v{x}{y}{z} = MOVED(clamp(n + ({x - 1}) * sx + ({y - 1}) * sy + ({z - 1}), 0, last), n);")
    for a, (x, y, z) in enumerate(CORNERS):
        rows = [" ".join(f"{K[a, i, b, j]:+.9f} * v{''.join(map(str, CORNERS[b] - CORNERS[a] + 1))}.{'xyz'[j]}"
                         for b in range(8) for j in range(3) if b != a and abs(K[a, i, b, j]) > 1e-12) for i in range(3)]
        there = " && ".join(("low." if side else "high.") + axis for side, axis in zip((x, y, z), "xyz"))
        code.append(f"  if ({there}) f += E[o - {x} * tx - {y} * ty - {z}] * vec3({', '.join(r or '0.0' for r in rows)});")
    return "\n".join(code + ["  return f;", "}", ""])


EACH = """  int i = int(gl_GlobalInvocationID.x); if (i < count) { int n = int(list[i]);
"""
MAC_APPLY = "void main() { float t = 0.0;                     // q = K p, and p.q\n" + EACH + """
    vec3 f = inv[n] > 0.0 ? pull(n) : vec3(0);             // held nodes do not move
    q[n] = f; t = dot(f, vec3(p[n])); }
  add_up(vec2(t, 0));
}"""
# r = force still unanswered. First for U, then for L: reading both at once takes twice as long.
MAC_MISS = "void main() {\n" + EACH + """
    r[n] = inv[n] > 0.0 ? F[n].xyz - pull(n) : vec3(0); u[n] = vec3(0); p[n] = vec3(0); }
}"""
MAC_REST = "void main() { vec2 t = vec2(0);\n" + EACH + """
    vec3 f = inv[n] > 0.0 ? vec3(r[n]) - pull(n) : vec3(0); float d = dot(f, f);
    r[n] = f; t = vec2(inv[n] * d, d); }
  add_up(t);
}"""
MAC_UPDATE = "void main() { vec2 t = vec2(0);                 // new residual\n" + EACH + """
    vec3 f = vec3(r[n]) - S[1] * vec3(q[n]); float d = dot(f, f);
    r[n] = f; t = vec2(inv[n] * d, d); }
  add_up(t);
}"""
MAC_TURN = GLSL_BETWEEN + "void main() {                     // move along p, then the next search direction\n" + EACH + """
    vec3 old = p[n], z = vec3(0); u[n] = vec3(u[n]) + S[1] * old;
    if (inv[n] > 0.0) {
      BETWEEN(ivec3(n / (size.y * size.z), (n / size.z) % size.y, n % size.z), zm)
      z = inv[n] * vec3(r[n]) + t.xyz; }
    p[n] = z + S[2] * old; }
}"""
MAC_ADOPT = """void main() {
#pragma clang fp reassociate(off) contract(off)
""" + EACH + """                                                           // U + L += u without losing digits: Metal must not
                                                           // tidy up these sums, which is what the line above is for
    vec3 a = U[n], d = vec3(u[n]) + S[1] * vec3(p[n]), t = a + d, b = t - a, lost = (a - (t - b)) + (d - b);
    vec3 l = vec3(L[n]) + lost, top = t + l, rest = l - (top - t);
    U[n] = top; L[n] = rest; }
}"""
# 32 threads share each row of the coarse grid's inverse.
MAC_COARSE = """void main() {
  int b = int(gl_WorkGroupID.x), n = grid.x * grid.y * grid.z; vec3 t = vec3(0);
  for (int k = int(gl_LocalInvocationIndex); k < n; k += 32) {
    int i = b * 3 * n + k; vec3 v = rc[k].xyz;
    t += vec3(dot(Ainv[i].xyz, v), dot(Ainv[i + n].xyz, v), dot(Ainv[i + 2 * n].xyz, v)); }
  t = simd_sum(t); if (simd_is_first()) zc[b] = vec4(t, 0);
}"""
# The middle grid's share of r.z goes behind the other totals.
MAC_MIDDLE = GLSL_MIDDLE.replace("if (n >= size.w) return;", "vec2 s = vec2(0); if (n < size.w) {").replace(
    "+ t.xyz, 0);\n}", """+ t.xyz, 0); s.x = dot(rm[n].xyz, zm[n].xyz); }
  s = simd_sum(s); if (simd_is_first()) sums[count + n / 32] = s;
}""")
# Adds up every 256 totals, and puts the results behind them. It leaves little for the next one to do.
MAC_FOLD = """void main() {
  int at = int(gl_GlobalInvocationID.x); vec2 t = vec2(0);
  for (int i = at * 8, end = min(i + 8, count); i < end; i++) t += sums[i];
  t = simd_sum(t); if (simd_is_first()) sums[count + at / 32] = t;
}"""
MAC_SUM = """void main() {                                 // totals -> step sizes
  vec2 t = vec2(0); for (int i = int(gl_LocalInvocationIndex); i < count; i += 32) t += sums[start + i];
  t = simd_sum(t); if (!simd_is_first()) return;
  if (stage == 3) S[3] = t.y;
  else if (stage == 0) S[1] = t.x > 0.0 ? S[0] / t.x : 0.0;
  else { S[2] = (stage == 1 && S[0] > 0.0) ? t.x / S[0] : 0.0; S[0] = t.x; S[3] = t.y; if (stage == 2) S[1] = 0.0; }
}"""
MAC_DIAG = GLSL_DIAG.replace("vec4(vec3(t > 0.0", "(t > 0.0").replace(": 0.0), 0);", ": 0.0);")
# It scribbles on u and not on p, which must stay 0 at the held nodes: their neighbors read it.
MAC_TENT = re.sub(r"\bp\[", "u[", GLSL_TENT.replace("= vec4(t, 0, 0);", "= vec3(t, 0);"))
# The sum of the blur's weights stays the same as long as the strut radius does, so "near" remembers it.
ROUND = """
#define EACH_NEAR(READ) int R = int(ceil(penal)) - 1; float t = 0.0; \\
    for (int i = max(-R, -e.x); i <= min(R, size.x - 1 - e.x); i++) for (int j = max(-R, -e.y); j <= min(R, size.y - 1 - e.y); j++) { \\
      float far = penal * penal - float(i * i + j * j); if (far <= 0.0) continue; \\
      int D = min(R, int(sqrt(far))), m = c + (i * size.y + j) * size.z; \\
      for (int k = max(-D, -e.z); k <= min(D, size.z - 1 - e.z); k++) \\
        t += max(0.0, penal - sqrt(float(i * i + j * j + k * k))) * READ; }
"""
MAC_NEAR = ROUND + """void main() {
  int c = int(gl_GlobalInvocationID.x); if (c >= size.w || kind[c] == 0.0) return;
  ivec3 e = ivec3(c / (size.y * size.z), (c / size.z) % size.y, c % size.z);
  EACH_NEAR(min(kind[m + k], 1.0)) near[c] = 1.0 / t;
}"""
MAC_BLUR = ROUND + """void main() {                          // stops struts getting too thin
  int c = int(gl_GlobalInvocationID.x); if (c >= size.w) return;
  gain[c] = 0.0; if (band[c] == 0.0) return;
  ivec3 e = ivec3(c / (size.y * size.z), (c / size.z) % size.y, c % size.z);
  EACH_NEAR(w[m + k]) gain[c] = t * near[c] / max(x[c], 1e-3);
}"""
# 16 prices at a time, for 8 voxels per thread. "rates" holds what each price does to the density.
MAC_TRY = """void main() {
  int at = int(gl_GlobalInvocationID.x); vec4 t[4] = { vec4(0), vec4(0), vec4(0), vec4(0) };
  for (int c = at * 8, end = min(c + 8, size.w); c < end; c++) {
    if (kind[c] == 0.0) continue;
    if (kind[c] == 2.0) { for (int k = 0; k < 4; k++) t[k] += 1.0; continue; }
    float lean = P[4] * (2.0 * (float(c / (size.y * size.z)) + 0.5) / float(size.x) - 1.0)
               + P[5] * (2.0 * (float((c / size.z) % size.y) + 0.5) / float(size.y) - 1.0);
    float free = x[c] * sqrt(gain[c] / exp2(lean)), low = max(x[c] - 0.2, 1e-3), high = min(x[c] + 0.2, 1.0);
    for (int k = 0; k < 4; k++) t[k] += clamp(free * rates[k], low, high); }
  for (int k = 0; k < 4; k++) { vec4 all_ = simd_sum(t[k]); if (simd_is_first()) {
    sums[at / 32 * 8 + k * 2] = all_.xy; sums[at / 32 * 8 + k * 2 + 1] = all_.zw; } }
}"""
MAC_NARROW = """void main() {                              // stage 0 begins the search, 1 narrows it
  vec4 t[4] = { vec4(0), vec4(0), vec4(0), vec4(0) };
  if (stage == 1) for (int i = int(gl_LocalInvocationIndex); i < count; i += 32)
    for (int k = 0; k < 4; k++) t[k] += vec4(sums[i * 8 + k * 2], sums[i * 8 + k * 2 + 1]);
  for (int k = 0; k < 4; k++) t[k] = simd_sum(t[k]);
  if (!simd_is_first()) return;
  float a = P[0], b = P[1];
  if (stage == 0) { a = -100.0; b = 100.0; P[2] = 0.0; }
  else { int k = 0; while (k < 16 && t[k / 4][k % 4] > penal) k++;     // the first price that is high enough
    float d = (b - a) / 17.0; a += float(k) * d; b = a + d; }
  P[0] = a; P[1] = b;
  for (int k = 0; k < 16; k++) rates[k / 4][k % 4] = exp2(-0.5 * mix(a, b, float(k + 1) / 17.0));
}"""


@on_main
def gpu_solver():
    """The right one for this computer."""
    if bpy.app.background:
        gpu.init()
    return MacSolver if on_metal() else GpuSolver


class MacSolver(GpuSolver):
    KINDS = {**GpuSolver.KINDS, **dict.fromkeys("u p q r U L".split(), "packed_float3"), "inv": "float", "near": "float"}
    VECTORS, WIDTH = ("u", "p", "q", "r", "inv"), 3

    @on_main
    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.buf["near"] = self.upload(np.zeros(max(4, self.nc), np.float32))
        self.buf["sums"] = self.upload(np.zeros((max(self.nn, self.nc) // 30 + self.middle[3] // 30 + 256, 2), np.float32))
        self.buf["rates"] = self.upload(np.zeros(16, np.float32))
        self.near = 0                                     # the radius that it was worked out for
        self.fresh, self.tape = False, None
        self.pace = 1e-3                                  # seconds per turn

    def own(self, heat):
        K = KE
        if heat:                                          # temperature is a single number
            K = np.zeros((8, 3, 8, 3))
            K[:, 0, :, 0] = KH.reshape(8, 3, 8, 3)[:, 0, :, 0]
        up, pull = METAL_ADD_UP, write_pull(K)
        moved = "#define MOVED(m, n) ({0}[m].xyz - {0}[n].xyz)\n".format
        tries = {"try": (MAC_TRY, "size", "x gain kind P sums rates"),
                 "blur": (MAC_BLUR, "size penal", "x gain w near band")}
        return {
            "apply": (up + moved("p") + pull + MAC_APPLY, "size count", "p q inv E sums list"),
            "miss": (moved("U") + pull + MAC_MISS, "size count", "U F r u p inv E list"),
            "rest": (up + moved("L") + pull + MAC_REST, "size count", "L r inv E sums list"),
            "fold": (MAC_FOLD, "count", "sums"),
            "update": (up + MAC_UPDATE, "count", "r q inv S sums list"),
            "turn": (MAC_TURN, "size grid count", "p r u inv zm S list"),
            "adopt": (MAC_ADOPT, "count", "U L u p S list"),
            "coarse": (MAC_COARSE, "grid", "rc zc Ainv", 32),
            "middle": (MAC_MIDDLE, "size grid count", "rm zc zm im sums", 64),
            "sum": (MAC_SUM, "count stage start", "S sums", 32),
            "diag": (MAC_DIAG, "size", "E F KE inv"),
            "tent": (MAC_TENT, "size stage penal", "x gain w kind band u q"),
            "tent plan": (of_plan(MAC_TENT), "size stage penal", "plan gain w kind band u q"),
            "near": (MAC_NEAR, "size penal", "kind near"),
            "narrow": (MAC_NARROW, "count stage penal", "P sums rates", 32),
            **tries, **{f"{k} plan": (of_plan(text), sizes, buffers.replace("x ", "plan ")) for k, (text, sizes, buffers) in tries.items()},
            "up": None, "invert": None}

    def prepare(self, A):
        """On a Mac, Blender's numpy does have a fast routine for this."""
        return np.linalg.inv(A)

    def invert(self, n):
        pass                                              # done already

    def use(self, band, touched):
        super().use(band, touched)
        on_main(self.buf["r"].clear_to_zero)()            # the helper grids also look beside the list

    def smooth(self, stage):
        a, b = self.coarse_groups
        for axis in range(3):
            groups = a[axis] if axis else -(-self.spans // 64)
            self.go("down", groups, size=self.nodes, grid=self.grid, stage=axis, count=self.spans)
        self.go("gather", b, size=self.middle, grid=self.coarse)
        self.go("coarse", int(np.prod(self.coarse[:3])), grid=self.coarse)
        self.go("middle", a[2], size=self.middle, grid=self.coarse, count=8 * self.groups)
        self.total(8 * self.groups + 2 * a[2], stage)

    def total(self, count, stage):
        start = 0
        if count > 1024:
            self.go("fold", -(-count // 2048), count=count)
            count, start = -(-count // 256), count
        self.go("sum", 1, count=count, stage=stage, start=start)

    @on_main
    def begin(self, case):
        self.buf.update(self.cases[case])
        self.go("miss", self.groups, size=self.nodes, count=self.count)
        self.go("rest", self.groups, size=self.nodes, count=self.count)
        self.total(8 * self.groups, 3)
        self.fresh, self.taped, self.done = True, None, 0   # most often this was the last look at it
        self.start = self.far = self.left()
        return self.far

    def go(self, name, groups, picture=None, **constants):
        super().go(name, groups, picture, **constants)
        if self.tape is not None:
            shader, buffers = self.shaders[name]
            self.tape.append((shader, [(b if seen == b else self.names[b], self.buf[b]) for b, seen in buffers.items()], groups, constants))

    def one_turn(self):
        self.go("turn", self.groups, size=self.nodes, grid=self.grid, count=self.count)
        self.go("apply", self.groups, size=self.nodes, count=self.count)
        self.total(8 * self.groups, 0)
        self.go("update", self.groups, count=self.count)
        self.smooth(1)

    def replay(self, times):
        """The same turn again. The card only starts once all is sent, so sending must be quick. A shader remembers
        its constants, so only those used more than once in a turn need them again."""
        often = [shader for shader, *_ in self.taped]
        tape = [(shader, blocks, groups, constants if often.count(shader) > 1 else {}) for shader, blocks, groups, constants in self.taped]
        for _ in range(times):
            for shader, blocks, groups, constants in tape:
                shader.bind()
                for name, buf in blocks:
                    shader.storage_block(name, buf)
                for name, value in constants.items():
                    shader.uniform_int(name, value)
                gpu.compute.dispatch(shader, groups, 1, 1)

    @on_main
    def turns(self, stop):
        """4 at a time, as usual. Once it is clear that it will take many more, half of those in one go: every look at
        how far it got costs a wait. Never too many: the next step would then find its answer good enough already."""
        began, count = time.time(), 4
        if self.done >= 12 and self.far < self.start:
            needed = math.log(self.far / stop) * self.done / math.log(self.start / self.far)
            count = 4 * max(1, int(min(0.5 * needed, 0.03 / self.pace, 100) / 4))
        if self.fresh:
            self.smooth(2)
            self.fresh = False
        rest = count
        if self.taped is None:
            self.tape = []
            self.one_turn()
            rest, self.taped, self.tape = count - 1, self.tape, None
        self.replay(rest)
        self.far, self.done, self.pace = self.left(), self.done + count, (time.time() - began) / count
        return self.far, count

    @on_main
    def work_done(self, case):
        groups = -(-self.nn // 256)
        self.buf.update(self.cases[case])
        self.go("work", groups, size=self.nodes)
        self.total(8 * groups, 3)
        return self.left()

    def blur(self, plan, radius):
        if self.near != radius:
            self.go("near", self.cell_groups, size=self.voxels, penal=radius)
            self.near = radius
        super().blur(plan, radius)

    def find_price(self, plan, target):
        groups = -(-self.nc // 2048)
        self.go("narrow", 1, count=0, stage=0, penal=target)
        for _ in range(6):
            self.go("try" + plan, groups, size=self.voxels)
            self.go("narrow", 1, count=8 * groups, stage=1, penal=target)
