# SPDX-License-Identifier: GPL-3.0-or-later
"""A wind tunnel on the graphics card, and shapes that lower drag"""
import math, sys, time
import bpy, gpu
import numpy as np

from ..jobs import check_stop, on_main
from .elements import CORNERS
from .gpu_solver import GpuSolver


GLSL_AIR = """
const ivec3 C[19] = ivec3[](ivec3(0), ivec3(1,0,0), ivec3(-1,0,0), ivec3(0,1,0), ivec3(0,-1,0), ivec3(0,0,1),
  ivec3(0,0,-1), ivec3(1,1,0), ivec3(-1,-1,0), ivec3(1,-1,0), ivec3(-1,1,0), ivec3(1,0,1), ivec3(-1,0,-1),
  ivec3(1,0,-1), ivec3(-1,0,1), ivec3(0,1,1), ivec3(0,-1,-1), ivec3(0,1,-1), ivec3(0,-1,1));
float W(int q) { return q == 0 ? 1.0 / 3.0 : q < 7 ? 1.0 / 18.0 : 1.0 / 36.0; }
float calm(int q, float rho, vec3 u) {
  float a = dot(vec3(C[q]), u); return W(q) * rho * (1.0 + 3.0 * a + 4.5 * a * a - 1.5 * dot(u, u)); }
#define RANGE 3.0
// Two numbers share each uint: moving them to and from memory is what takes the time. Only how far each is from
// still air is kept, so that 16 bits are plenty. Opposite ways go together.
#define KEEP(c, NEW) vec2 two = vec2(0); for (int q = 0; q < 19; q++) { two[(q + 1) & 1] = ((NEW) / W(q) - 1.0) / RANGE + 0.5; \\
    if ((q & 1) == 0) f1[((q + 1) >> 1) * size.w + c] = packUnorm2x16(two); }
"""
GLSL_BLOW = GLSL_AIR + """void main() {                 // one moment of moving air (lattice Boltzmann)
  int c = int(gl_GlobalInvocationID.x); if (c >= size.w) return;
  ivec3 e = ivec3(c / (size.y * size.z), (c / size.z) % size.y, c % size.z);
  vec3 wind = vec3(windx, windy, windz);
  if (stage == 1 || any(equal(e, ivec3(0))) || any(equal(e, size.xyz - 1))) {   // steady wind all round
    KEEP(c, calm(q, 1.0, wind))
    if (stage == 1) { speed[c] = 1.0; drag[c] = 0.0; } return; }
  float f[19]; float rho = 0.0; vec3 m = vec3(0);
  for (int q = 0; q < 19; q++) {
    uint two = f0[((q + 1) >> 1) * size.w + c - (C[q].x * size.y + C[q].y) * size.z - C[q].z];
    f[q] = W(q) * (1.0 + RANGE * (float((q & 1) == 1 ? two & 0xffffu : two >> 16) / 65535.0 - 0.5));
    rho += f[q]; m += f[q] * vec3(C[q]); }
  vec3 u = m / rho; mat3 P = mat3(0);
  for (int q = 0; q < 19; q++) { vec3 d = vec3(C[q]); P += (f[q] - calm(q, rho, u)) * outerProduct(d, d); }
  float turn = sqrt(dot(P[0], P[0]) + dot(P[1], P[1]) + dot(P[2], P[2]));   // small eddies thicken the air
  float tau = 0.5 * (0.505 + sqrt(0.505 * 0.505 + 0.5 * turn / rho));
  float block = wall[c]; vec3 v = u * (1.0 - block);     // material holds the air still
  for (int q = 0; q < 19; q++) { vec3 d = vec3(C[q]);
    float rest = dot(d, P * d) - (P[0][0] + P[1][1] + P[2][2]) / 3.0;
    f[q] = calm(q, rho, v) + (1.0 - block) * (1.0 - 1.0 / tau) * W(q) * 4.5 * rest; }
  KEEP(c, f[q])
  speed[c] = mix(speed[c], dot(v, v) / dot(wind, wind), penal);
  drag[c] = mix(drag[c], rho * block * dot(u, wind) / length(wind), penal);
}"""
GLSL_SET_WALL = """void main() {
  int i = int(gl_GlobalInvocationID.x); if (i < count) wall[cells[i]] = x[i];
}"""
GLSL_LOOK = """void main() {
  int i = int(gl_GlobalInvocationID.x); if (i < count) looks[i] = vec2(speed[cells[i]], drag[cells[i]]);
}"""


class Wind(GpuSolver):
    """A wind tunnel around the design space. Air is simulated on a grid of the same voxels."""
    own = None
    SPEED = 0.1                                           # voxels per moment
    USUAL = 2.4e9 if sys.platform != "darwin" else 3e8    # voxels per second, until it is measured. The Mac number is an M1's
    moved = spent = 0                                     # voxels and seconds in this run

    @on_main
    def __init__(self, shape, active, wind):
        if bpy.app.background:
            gpu.init()
        if Wind.own is None:
            b = self.build
            Wind.own = {"blow": b(GLSL_BLOW, "size stage penal windx windy windz", "f0 f1 wall speed drag"),
                        "wall": b(GLSL_SET_WALL, "count", "wall x cells"),
                        "look": b(GLSL_LOOK, "count", "looks speed drag cells"), **self.lift()}
        self.shaders, (before, self.grid) = Wind.own, tunnel(shape, wind)
        self.n, self.batch = int(np.prod(self.grid)), 4
        at = np.argwhere(active) + before
        self.count = len(at)
        self.buf = {k: self.upload(np.zeros(10 * self.n, np.uint32)) for k in ("f0", "f1")}
        for k in ("wall", "speed", "drag"):
            self.buf[k] = self.upload(np.zeros(self.n, np.float32))
        self.buf["x"] = self.upload(np.zeros(max(4, self.count), np.float32))
        self.buf["cells"] = self.upload(np.resize(np.ravel_multi_index(at.T, self.grid), max(4, self.count)).astype(np.uint32))
        self.buf["tiny"] = self.upload(np.zeros(4, np.float32))
        self.buf["looks"] = self.upload(np.zeros((max(4, self.count), 2), np.float32))
        self.wind = dict(zip(("windx", "windy", "windz"), (np.array(wind) * self.SPEED).tolist()))
        self.moment(1, 1.0)
        self.moment(1, 1.0)

    def moment(self, stage, rate):
        self.go("blow", -(-self.n // 256), size=(*self.grid, self.n), stage=stage, penal=rate, **self.wind)
        self.buf["f0"], self.buf["f1"] = self.buf["f1"], self.buf["f0"]

    def set_walls(self, x):
        self.send("x", np.resize(x ** 4, max(4, self.count)).astype(np.float32))
        on_main(self.go)("wall", -(-self.count // 256), count=self.count)

    @on_main
    def burst(self, count, rate):
        began = time.time()
        for _ in range(count):
            self.moment(0, rate)
        self.buf["tiny"].read()                           # wait for the card
        self.batch = int(min(100, max(2, count * min(2, 0.035 / max(time.time() - began, 1e-4)))))

    def blow(self, moments, rate):
        while moments > 0:
            check_stop()
            count, began = min(self.batch, moments), time.time()
            self.burst(count, rate)
            Wind.moved, Wind.spent = Wind.moved + count * self.n, Wind.spent + time.time() - began
            moments -= count

    @on_main
    def look(self):
        """Average speed squared (1 = open wind) and drag in every usable voxel."""
        self.go("look", -(-self.count // 256), count=self.count)
        both = self.read_back("looks", 2 * self.count).view(np.float32).reshape(-1, 2)
        if not np.isfinite(both).all():
            raise ValueError("The airflow became unstable. Try bigger voxels, or more room around the object")
        return both[:, 0], both[:, 1]


def tunnel(shape, wind):
    """(voxels of air before the design space, size of the whole tunnel): more room downwind."""
    shape, wind = np.array(shape), np.array(wind)
    size = shape.max()
    low = np.ceil(size * (0.4 + 0.6 * np.maximum(-wind, 0))).astype(int)
    high = np.ceil(size * (0.4 + 0.6 * np.maximum(wind, 0))).astype(int)
    return low, tuple(int(n) for n in shape + low + high)


def facing(way):
    """The wind's direction, and two directions across it."""
    side = np.cross(way, np.eye(3)[np.argmin(np.abs(way))])
    side /= np.linalg.norm(side)
    return np.stack([way, side, np.cross(way, side)])


class Fairing:
    """The object with a rounded nose upwind and a tapering tail downwind. Every slice of
    the object casts its own outline both ways, shrinking inward, so any shape works."""
    def __init__(self, prob, way):
        self.prob, self.active, self.solid = prob, prob.active, prob.solid
        turn = facing(way)
        middle = (np.array(prob.shape) - 1) / 2
        size = np.ceil(np.abs(turn) @ (np.array(prob.shape) - 1) - 1e-6).astype(int) + 1
        cells = np.stack(np.indices(size), -1).reshape(-1, 3)   # the same voxels, lined up with the wind
        at = np.rint((cells - (size - 1) / 2) @ turn + middle).astype(int)
        ok = ((at >= 0) & (at < prob.shape)).all(1)
        thing = np.zeros(prob.shape, bool)
        thing[prob.active] = prob.solid
        lined = np.zeros(len(cells), bool)
        lined[ok] = thing[tuple(at[ok].T)]
        self.size, self.lined, same = size, lined.reshape(size), {}
        for i in np.flatnonzero(self.lined.any((1, 2))):  # slices with the same outline go together
            same.setdefault(self.lined[i].tobytes(), []).append(i)
        self.outlines = [(np.array(at), inside_depth(self.lined[at[0]])) for at in same.values()]
        self.radius = max(depth.max() for _, depth in self.outlines)
        back = (np.argwhere(prob.active) - middle) @ turn.T + (size - 1) / 2
        low, self.back = np.floor(back + 1e-6).astype(int), []   # blend the 8 nearest, so slanted wind stays smooth
        for corner in CORNERS:
            share = np.prod(np.where(corner, back - low, 1 - back + low), axis=1)
            if share.max() > 1e-3:
                self.back.append((share.astype(np.float32), np.ravel_multi_index(np.clip(low + corner, 0, size - 1).T, size)))

    def shape(self, nose, tail, power):
        """Densities. Nose and tail lengths are in outline half-widths."""
        best, along = np.full(self.size, -1.0, np.float32), np.arange(self.size[0])
        for at, depth in self.outlines:
            r, after = depth.max(), np.searchsorted(at, along, 'right')
            for t, n in enumerate(after):                 # only the nearest slice on either side counts
                d = (t - at[n - 1]) / max(tail * r, 1e-6) if n else 1
                if d < 1:
                    np.maximum(best[t], depth - r * d ** power, out=best[t])
                d = (at[n] - t) / max(nose * r, 1e-6) if n < len(at) else 1
                if d < 1:
                    np.maximum(best[t], depth - r * (1 - math.sqrt(1 - d * d)), out=best[t])
        x = 0.5 + sum(share * best.ravel()[at] for share, at in self.back)
        x[self.solid] = np.maximum(x[self.solid], 1)
        self.prob.exact = x                               # not cut off at 0 and 1: gives a surface without ripples
        return np.clip(x, 0, 1)

    def with_volume(self, nose, power, voxels):
        """The tail as long as the material allows."""
        lo, hi = 0.0, 10.0
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if self.shape(nose, mid, power)[~self.solid].sum() > voxels else (mid, hi)
        return self.shape(nose, lo, power)


def inside_depth(mask):
    """How far each filled cell of a flat picture is from the nearest empty one."""
    m = np.pad(mask, 1)
    n, k = m.shape
    line = np.where(m, np.inf, 0.0)
    for a in range(1, k):
        line[:, a] = np.minimum(line[:, a], line[:, a - 1] + 1)
    for a in range(k - 2, -1, -1):
        line[:, a] = np.minimum(line[:, a], line[:, a + 1] + 1)
    gap = (np.arange(n)[:, None] - np.arange(n)) ** 2
    out = np.sqrt(np.stack([(gap[a][:, None] + line ** 2).min(0) for a in range(n)]))
    return np.where(m, out - 0.5, -0.5)[1:-1, 1:-1].astype(np.float32)


class Trial:
    """Measures drag at one voxel size."""
    WIDE = 6                                              # from this radius on, tries can use voxels twice the size
    def __init__(self, s, prob, h):
        way = np.array(s.wind) / np.linalg.norm(s.wind)
        self.air, self.fairing, self.h = Wind(prob.shape, prob.active, way), Fairing(prob, way), h
        self.across = int((np.dot(np.abs(way), prob.shape) + 0.5 * max(prob.shape)) / Wind.SPEED)
        self.goal = min(s.amount * 1000 / h ** 3, int((~prob.solid).sum()))

    def shape(self, v):
        return self.fairing.with_volume(v[0], v[1], v[2] * self.goal)

    def drag(self, x, wait, average):
        """Drag area in mm2: the size of a plate that catches the same wind."""
        self.air.set_walls(x)
        self.air.blow(int(wait * self.across), 1.0)
        self.air.blow(int(average * self.across), 2.5 / (average * self.across))
        return float(self.air.look()[1].sum()) / (0.5 * Wind.SPEED ** 2) * self.h ** 2
