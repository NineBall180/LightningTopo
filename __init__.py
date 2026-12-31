# SPDX-License-Identifier: GPL-3.0-or-later
"""
TOPOLOGY OPTIMIZER  -  3D View > press N > "Topology" tab

New here? Press one of the examples at the top of the tab, then Optimize.

An object's COLLECTION decides what it does:
    TO Design Space   the block of space the part may occupy
    TO Fixed          held still (screws, welds, glued faces)
    TO Loads          pushed on; each object has its own Force in newtons
    TO Keep Solid     always material
    TO Keep Empty     never material (screw holes, tool access)

Areas can be any closed mesh, moved / rotated / scaled freely, or a flat plane.
Only the part that overlaps the design space counts. Fixed and load areas are
automatically kept solid. Any scene units work: sizes are shown in real millimetres.

Not happy with the shape? "Improve" continues from where it stopped. You can
change Material, Strut radius, forces or areas first; it adapts the current shape.

GOALS (top of the panel)
    Strong    carry the loads. A load can push one way, or press on its whole surface.
              Balance over the foot keeps the centre of mass above the fixed areas.
              Balance strength sets how strongly the body may swell towards the light side.
              Printable without supports keeps overhangs at least as steep as you set (45 degrees).
    Heat      grow branches that carry heat. From a hot part, such as a chip, out to everywhere
              around it; or from heat sources (or everywhere) to a cold side.
    Airflow   put the object in Keep Solid; it gets a nose and tail that lower its drag. Good for
              comparing shapes, not for exact drag numbers.

Method: SIMP. Every small cube (voxel) has a density x from 0 to 1 and stiffness
x^3. Each step: (1) solve K u = f for how the part bends, (2) measure how hard
each voxel works, (3) move material from idle voxels to busy ones.
"""
import base64, functools, gc, math, queue, re, subprocess, textwrap, threading, time, traceback, types, zlib, weakref
from concurrent.futures import ThreadPoolExecutor
import sys
import bpy, bmesh, gpu
import numpy as np
import openvdb
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, EnumProperty, FloatProperty,
                       FloatVectorProperty, IntProperty, PointerProperty, StringProperty)
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROLES = {  # role: (collection, label, viewport colour)
    'DESIGN': ("TO Design Space", "Design space", (0.6, 0.6, 0.6, 1.0)),
    'FIXED':  ("TO Fixed",        "Fixed",        (0.1, 0.35, 1.0, 0.55)),
    'LOAD':   ("TO Loads",        "Load",         (1.0, 0.15, 0.1, 0.55)),
    'SOLID':  ("TO Keep Solid",   "Keep solid",   (0.2, 0.8, 0.3, 0.45)),
    'EMPTY':  ("TO Keep Empty",   "Keep empty",   (1.0, 0.75, 0.1, 0.35)),
}
ROLE_WORDS = {  # what an area is called for other goals; None = not used
    ('HEAT', 'FIXED'): "Hot part", ('HEAT', 'LOAD'): "Cool spot",
    ('DRAIN', 'FIXED'): "Cold side", ('DRAIN', 'LOAD'): "Heat source",
    ('AIR', 'SOLID'): "Object", ('AIR', 'FIXED'): None, ('AIR', 'LOAD'): None,
}
ROLE_HELP = {
    'DESIGN': "The block of space the part may grow in", 'FIXED': "Where it is held still: screws, a wall, the floor",
    'LOAD': "What pushes on it or rests on it", 'SOLID': "Always filled with material",
    'EMPTY': "Never filled: screw holes, room for tools",
    ('HEAT', 'FIXED'): "What gets hot, such as a computer chip",
    ('HEAT', 'LOAD'): "Where the heat should go. With none, it spreads everywhere",
    ('DRAIN', 'FIXED'): "Where the heat escapes, such as a cold wall",
    ('DRAIN', 'LOAD'): "What gets hot. With none, heat comes from everywhere",
    ('AIR', 'SOLID'): "The thing you want to streamline", ('AIR', 'DESIGN'): "Room for a nose and a tail around the object",
}
GOAL_HELP = {
    'STIFF': "Make a light part that holds a load, like a bracket or a table",
    'HEAT': "Grow branches that carry heat, like a heat sink",
    'AIR': "Give an object a nose and tail, so air slips past it",
}


def goal_key(s):
    """The goal, with the two directions heat can go told apart."""
    return 'DRAIN' if s.goal == 'HEAT' and s.heat_way == 'DRAIN' else s.goal


def role_word(s, role):
    return ROLE_WORDS.get((goal_key(s), role), ROLES[role][1])


def role_help(s, role):
    return ROLE_HELP.get((goal_key(s), role)) or ROLE_HELP[role]


def role_colour(s, role):
    """Blue is held still and red pushes; but with heat, red is always the hot end."""
    return ROLES[{'FIXED': 'LOAD', 'LOAD': 'FIXED'}.get(role, role) if goal_key(s) == 'HEAT' else role][2]


RESULT, BLOCKS = "Optimized Part", "Voxel View"
E_MIN = 1e-6      # tiny stiffness for empty voxels, so the equations stay solvable


# ------------------------------------------------------- keeping Blender responsive
# The job runs in a background thread. Only Blender's main thread may touch Blender's data
# or the graphics card, so functions marked @on_main are handed over to it in short pieces.

class Abandoned(Exception):
    """The job must end at once: its window or file was closed."""


class StopNow(Exception):
    """Esc was pressed: leave the current step unfinished."""


def on_main(f):
    @functools.wraps(f)
    def call(*args, **kwargs):
        job = threading.current_thread()
        if not isinstance(job, Job):
            return f(*args, **kwargs)
        done, box = threading.Event(), {}
        job.tasks.put((functools.partial(f, *args, **kwargs), box, done))
        while not done.wait(0.5):
            if job.dead:
                raise Abandoned
        if "error" in box:
            raise box["error"]
        return box["value"]
    return call


def check_stop():
    job = threading.current_thread()
    if isinstance(job, Job):
        if job.dead:
            raise Abandoned
        if job.stop and not job.finishing:
            raise StopNow


class Job(threading.Thread):
    def __init__(self, scene, more):
        super().__init__(daemon=True)
        self.work, self.tasks = run(scene, more), queue.SimpleQueue()
        self.stop = self.dead = self.finishing = False
        self.error, self.latest, self.scene = "", None, scene
        self.progress = 0.0                               # 0 to 1, for the bar in the panel

    def run(self):
        try:
            for _ in self.work:
                pass
        except Abandoned:
            pass
        except StopNow:                                   # before there was anything to show
            self.error = "Stopped before the first step finished"
        except ValueError as e:
            self.error = str(e)
        except Exception as e:
            traceback.print_exc()
            self.error = f"Something went wrong: {e}"

    def serve(self, seconds):
        """Main thread: do what the job asks for, but only for a moment."""
        with self.at_home():
            self.serve_tasks(time.time() + seconds)

    def at_home(self):
        """You may look at another scene meanwhile: the job keeps working on its own."""
        return bpy.context.temp_override(scene=self.scene, view_layer=self.scene.view_layers[0])

    def serve_tasks(self, end):
        while (rest := end - time.time()) > 0 and self.is_alive():
            try:
                task, box, done = self.tasks.get(timeout=min(rest, 0.015))
            except queue.Empty:
                return
            try:
                box["value"] = task()
            except Exception as e:
                box["error"] = e
            done.set()


# ------------------------------------------------------------------ the maths

def hex_stiffness(nu=0.3):
    """24x24 stiffness matrix of one cube element with E = 1, side = 1."""
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))
    C = np.diag([2 * mu] * 3 + [mu] * 3)
    C[:3, :3] += lam
    signs = CORNERS * 2 - 1
    K = np.zeros((24, 24))
    for gp in signs / math.sqrt(3):                       # 8 Gauss points
        t = 1 + signs * gp
        d = 0.25 * np.stack([signs[:, 0] * t[:, 1] * t[:, 2],
                             signs[:, 1] * t[:, 0] * t[:, 2],
                             signs[:, 2] * t[:, 0] * t[:, 1]])
        B = np.zeros((6, 24))
        for a in range(3):
            B[a, a::3] = d[a]
        B[3, 0::3], B[3, 1::3] = d[1], d[0]
        B[4, 1::3], B[4, 2::3] = d[2], d[1]
        B[5, 0::3], B[5, 2::3] = d[2], d[0]
        K += B.T @ C @ B / 8
    return K


def hex_conduction():
    """The same for heat: 24x24 so that it fits the same solver. Only x is used, as temperature."""
    K, signs = np.zeros((8, 8)), CORNERS * 2 - 1
    for gp in signs / math.sqrt(3):
        t = 1 + signs * gp
        d = 0.25 * np.stack([signs[:, 0] * t[:, 1] * t[:, 2],
                             signs[:, 1] * t[:, 0] * t[:, 2],
                             signs[:, 2] * t[:, 0] * t[:, 1]])
        K += d.T @ d / 8
    return np.kron(K, np.eye(3))


CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
KE, KH = hex_stiffness(), hex_conduction()
H_MIN = 1e-3      # empty space carries a little heat, so branches can find their way


# The whole step as compute shaders. Every graphics-card thread handles one node or voxel.
# "list" holds the nodes near material; the solver skips all others.
def write_bend(numbers):
    """Shader code for the force on node n from its 8 voxels. Written out in full, so that
    each of its 26 neighbours is read only once and equal stiffness numbers are shared."""
    code = ["vec3 pull(int n) {",
            "  ivec3 c = ivec3(n / (size.y * size.z), (n / size.z) % size.y, n % size.z), e;",
            "  int sx = size.y * size.z, sy = size.z, last = size.w - 1; vec3 f = vec3(0), v;"]
    for a in range(8):
        code.append(f"  e = c - ivec3({a >> 2}, {a >> 1 & 1}, {a & 1}); float s{a} = any(lessThan(e, ivec3(0))) || "
                    "any(greaterThanEqual(e, size.xyz - 1)) ? 0.0 : E[(e.x * (size.y - 1) + e.y) * (size.z - 1) + e.z];")
    K = numbers.reshape(8, 3, 8, 3)
    for step in np.ndindex(3, 3, 3):
        step = np.array(step) - 1
        if not step.any():
            continue                                      # itself: no movement
        rows = []
        for i in range(3):
            terms = []
            for j in range(3):
                sizes = {}                                # stiffness number -> voxels that use it
                for a in range(8):
                    b = CORNERS[a] + step
                    if (b >= 0).all() and (b <= 1).all():
                        k = K[a, i, b @ (4, 2, 1), j]
                        if abs(k) > 1e-12:
                            sizes.setdefault(f"{abs(k):.9f}", []).append(f"{'-' if k < 0 else '+'} s{a}")
                terms += [f"{k} * ({' '.join(v)}) * v.{'xyz'[j]}" for k, v in sizes.items()]
            rows.append(" + ".join(terms) or "0.0")
        x, y, z = step
        code.append(f"  v = MOVED(clamp(n + ({x}) * sx + ({y}) * sy + ({z}), 0, last), n);")
        code.append(f"  f += vec3({', '.join(rows)});")
    return "\n".join(code + ["  return f;", "}", ""])


# Movement relative to a neighbour. U + L together hold the answer in double-like precision.
MOVED_P = "#define MOVED(m, n) (p[m].xyz - p[n].xyz)\n"
MOVED_U = "#define MOVED(m, n) ((U[m].xyz - U[n].xyz) + (L[m].xyz - L[n].xyz))\n"
GLSL_APPLY = """void main() {                              // q = K p, and p.q
  int i = int(gl_GlobalInvocationID.x); vec4 f = vec4(0);
  if (i < count) {
    int n = int(list[i]);
    if (inv[n].x > 0.0) f.xyz = pull(n);                  // held nodes do not move
    q[n] = f; f *= p[n];
  }
  part[gl_LocalInvocationIndex] = vec2(f.x + f.y + f.z, 0); add_up();
}"""
GLSL_MISS = """void main() {                               // r = force still unanswered
  int i = int(gl_GlobalInvocationID.x); vec3 f = vec3(0);
  if (i < count) {
    int n = int(list[i]);
    if (inv[n].x > 0.0) f = F[n].xyz - pull(n);
    r[n] = vec4(f, 0);
  }
  part[gl_LocalInvocationIndex] = vec2(0, dot(f, f)); add_up();
}"""
GLSL_WORK = """void main() {                               // force times movement
  int n = int(gl_GlobalInvocationID.x);
  part[gl_LocalInvocationIndex] = vec2(0, n < size.w ? dot(F[n].xyz, U[n].xyz) : 0.0); add_up();
}"""
GLSL_ADOPT = """void main() {                              // U + L += u without losing digits
  int i = int(gl_GlobalInvocationID.x); if (i >= count) return;
  int n = int(list[i]);
  precise vec4 a = U[n], d = u[n], t = a + d, b = t - a, lost = (a - (t - b)) + (d - b);
  precise vec4 l = L[n] + lost, top = t + l, rest = l - (top - t);
  U[n] = top; L[n] = rest;
}"""
GLSL_STIFF = """void main() {                              // stiffness of every voxel
  int c = int(gl_GlobalInvocationID.x); if (c >= size.w) return;
  E[c] = band[c] == 0.0 ? 0.0 : stage == 1 ? 1.0 : LOW + pow(x[c], penal) * (1.0 - LOW);
}"""
GLSL_DIAG = """void main() {
  int n = int(gl_GlobalInvocationID.x); if (n >= size.w) return;
  ivec3 c = ivec3(n / (size.y * size.z), (n / size.z) % size.y, n % size.z); float t = 0.0;
  for (int a = 0; a < 8; a++) {
    ivec3 e = c - ivec3(a >> 2, (a >> 1) & 1, a & 1);
    if (any(lessThan(e, ivec3(0))) || any(greaterThanEqual(e, size.xyz - 1))) continue;
    t += E[(e.x * (size.y - 1) + e.y) * (size.z - 1) + e.z];
  }
  inv[n] = vec4(vec3(t > 0.0 && F[n].w == 0.0 ? 1.0 / (t * KE[0].x) : 0.0), 0);
}"""
GLSL_ENERGY = """void main() {                             // how hard each voxel works
  int c = int(gl_GlobalInvocationID.x); ivec3 d = size.xyz - 1;
  if (c >= d.x * d.y * d.z || E[c] == 0.0) return;
  ivec3 e = ivec3(c / (d.y * d.z), (c / d.z) % d.y, c % d.z); vec3 v[8]; float t = 0.0;
  int o = (e.x * size.y + e.y) * size.z + e.z;
  for (int b = 0; b < 8; b++) {
    ivec3 m = e + ivec3(b >> 2, (b >> 1) & 1, b & 1); v[b] = MOVED((m.x * size.y + m.y) * size.z + m.z, o); }
  for (int a = 0; a < 8; a++) for (int b = 0; b < 8; b++) {
    int k = (a * 8 + b) * 3;
    t += dot(v[a], vec3(dot(KE[k].xyz, v[b]), dot(KE[k + 1].xyz, v[b]), dot(KE[k + 2].xyz, v[b]))); }
  gain[c] += t;
}"""
GLSL_STRESS = """void main() {                             // von Mises stress in each voxel's middle
  int c = int(gl_GlobalInvocationID.x); ivec3 d = size.xyz - 1;
  if (c >= d.x * d.y * d.z || E[c] == 0.0) return;
  ivec3 e = ivec3(c / (d.y * d.z), (c / d.z) % d.y, c % d.z); mat3 g = mat3(0.0);
  int o = (e.x * size.y + e.y) * size.z + e.z;
  for (int b = 0; b < 8; b++) {
    ivec3 k = ivec3(b >> 2, (b >> 1) & 1, b & 1), m = e + k;
    g += outerProduct(MOVED((m.x * size.y + m.y) * size.z + m.z, o), (vec3(k) * 2.0 - 1.0) * 0.25); }
  g = 0.5 * (g + transpose(g)); g -= mat3((g[0][0] + g[1][1] + g[2][2]) / 3.0);
  w[c] = max(w[c], sqrt(1.5 * (dot(g[0], g[0]) + dot(g[1], g[1]) + dot(g[2], g[2]))) / 1.3);
}"""
GLSL_WARMTH = """void main() {                             // temperature in each voxel's middle
  int c = int(gl_GlobalInvocationID.x); ivec3 d = size.xyz - 1;
  if (c >= d.x * d.y * d.z || E[c] == 0.0) return;
  ivec3 e = ivec3(c / (d.y * d.z), (c / d.z) % d.y, c % d.z); float t = 0.0;
  for (int b = 0; b < 8; b++) {
    ivec3 m = e + ivec3(b >> 2, (b >> 1) & 1, b & 1); t += U[(m.x * size.y + m.y) * size.z + m.z].x; }
  w[c] = max(w[c], t / 8.0);
}"""
GLSL_HALF = """void main() {
  int i = int(gl_GlobalInvocationID.x), c = (count + i) * 2;
  if (c < stage) bits[i] = packHalf2x16(vec2(w[cells[c]], c + 1 < stage ? w[cells[c + 1]] : 0.0) * penal);
}"""
# Balancing: weight on the light side is worth something by itself, more so further out. P[6], P[7]
# = the foot's middle, P[8], P[9] = way * worth per voxel out, P[10] = worth. P[0], P[1] still hold the
# last material price. The blur then lets it spread only from material that is already there.
GLSL_COUNTER = """
float counter(int c) {
  if (P[10] == 0.0 || kind[c] == 0.0) return 0.0;
  vec2 e = vec2(c / (size.y * size.z), (c / size.z) % size.y) + 0.5 - vec2(P[6], P[7]);
  float out_ = dot(e, vec2(P[8], P[9])); if (out_ <= 0.0) return 0.0;
  e = (e + vec2(P[6], P[7])) * 2.0 / vec2(size.xy) - 1.0;                           // the price right here
  return exp2(0.5 * (P[0] + P[1]) + dot(e, vec2(P[4], P[5]))) * min(0.95, min(1.0, 5.0 * out_ / P[10]) * (0.5 * P[10] + out_));   // never quite its price:
  // it must also carry something, or loose lumps would grow
}
"""
GLSL_WORTH = """void main() {
  int c = int(gl_GlobalInvocationID.x);
  if (c < size.w) w[c] = penal * pow(x[c], penal) * gain[c] + x[c] * counter(c);
}"""
GLSL_BLUR = """void main() {                               // stops struts getting too thin
  int c = int(gl_GlobalInvocationID.x); if (c >= size.w) return;
  gain[c] = 0.0; if (band[c] == 0.0) return;
  ivec3 e = ivec3(c / (size.y * size.z), (c / size.z) % size.y, c % size.z);
  int R = int(ceil(penal)) - 1; vec2 t = vec2(0);
  for (int i = max(-R, -e.x); i <= min(R, size.x - 1 - e.x); i++)
    for (int j = max(-R, -e.y); j <= min(R, size.y - 1 - e.y); j++)
      for (int k = max(-R, -e.z); k <= min(R, size.z - 1 - e.z); k++) {
        float near = penal - sqrt(float(i * i + j * j + k * k)); int m = c + (i * size.y + j) * size.z + k;
        if (near > 0.0 && kind[m] > 0.0) t += near * vec2(w[m], 1); }
  gain[c] = t.x / t.y / max(x[c], 1e-3);
}"""
# For struts many voxels wide: the same smoothing done along one axis at a time, so that its cost
# grows with the width and not with its cube. p and q are free to scribble on between solves.
GLSL_TENT = """void main() {
  int c = int(gl_GlobalInvocationID.x); if (c >= size.w) return;
  int skip = stage == 0 ? size.y * size.z : stage == 1 ? size.z : 1, n = stage == 0 ? size.x : stage == 1 ? size.y : size.z;
  int at = (c / skip) % n, R = int(ceil(penal)) - 1; vec2 t = vec2(0);
  if (stage == 2) { gain[c] = 0.0; if (band[c] == 0.0) return; }
  for (int k = max(-R, -at); k <= min(R, n - 1 - at); k++) {
    int m = c + k * skip; float near = 1.0 - abs(float(k)) / penal;
    if (stage == 0) { if (kind[m] > 0.0) t += near * vec2(w[m], 1); }
    else t += near * (stage == 1 ? q[m].xy : p[m].xy); }
  if (stage == 0) q[c] = vec4(t, 0, 0);
  else if (stage == 1) p[c] = vec4(t, 0, 0);
  else gain[c] = t.x / max(t.y, 1e-9) / max(x[c], 1e-3);
}"""
GLSL_NEW = """
float fresh(int c, float price) {                        // density at this material price
  if (kind[c] == 0.0) return 0.0;
  if (kind[c] == 2.0) return 1.0;
  // Balancing: material costs more on the side that is too heavy (P[4], P[5] = lean in x, y).
  price += P[4] * (2.0 * (float(c / (size.y * size.z)) + 0.5) / float(size.x) - 1.0)
         + P[5] * (2.0 * (float((c / size.z) % size.y) + 0.5) / float(size.y) - 1.0);
  return clamp(x[c] * sqrt(gain[c] / exp2(price)), max(x[c] - 0.2, 1e-3), min(x[c] + 0.2, 1.0));
}
"""
GLSL_TRY = """void main() {
  int c = int(gl_GlobalInvocationID.x);
  part[gl_LocalInvocationIndex] = vec2(c < size.w ? fresh(c, 0.5 * (P[0] + P[1])) : 0.0, 0); add_up();
}"""
GLSL_HALVE = """void main() {                              // stage 0 begins the search, 1 narrows it
  if (stage == 0) { P[0] = -100.0; P[1] = 100.0; P[2] = 0.0; return; }
  float t = 0.0; for (int i = 0; i < count; i++) t += sums[i].x;
  if (t > penal) P[0] = 0.5 * (P[0] + P[1]); else P[1] = 0.5 * (P[0] + P[1]);
}"""
GLSL_SETTLE = """void main() {
  int c = int(gl_GlobalInvocationID.x); float change = 0.0;
  if (c < size.w) { float y = fresh(c, 0.5 * (P[0] + P[1])); change = abs(y - x[c]); w[c] = y; }
  part[gl_LocalInvocationIndex] = vec2(change); barrier();
  if (gl_LocalInvocationIndex == 0u) {
    float t = 0.0; for (int i = 0; i < 256; i++) t = max(t, part[i].x); sums[gl_WorkGroupID.x] = vec2(t); }
}"""
GLSL_KEEP = """void main() {
  int c = int(gl_GlobalInvocationID.x); if (c < size.w) x[c] = w[c];
  if (c == 0) { float t = 0.0; for (int i = 0; i < count; i++) t = max(t, sums[i].x); P[2] = t; }
}"""
GLSL_MARK = """void main() {
  int i = int(gl_GlobalInvocationID.x); if (i < count) band[cells[i]] = 1.0;
}"""
GLSL_PACK = """void main() {                               // densities for the processor, 2 per number
  int i = int(gl_GlobalInvocationID.x), c = (count + i) * 2;
  if (c < stage) bits[i] = packUnorm2x16(vec2(x[cells[c]], c + 1 < stage ? x[cells[c + 1]] : 0.0));
}"""
GLSL_UPDATE = """void main() {                             // move along p, new residual
  int i = int(gl_GlobalInvocationID.x);
  if (i < count) { int n = int(list[i]); u[n] += S[1] * p[n]; r[n] -= S[1] * q[n]; }
}"""
# The coarse grid passes forces across the whole part at once. Down to it, solve, back up.
GLSL_DOWN = """
#define SPREAD(at, last, READ) for (int k = max(0, at - grid.w + 1); k < min(last, at + grid.w); k++) \\
    t += READ.xyz * float(grid.w - abs(k - at)); t /= float(grid.w);
void main() {                                            // one axis at a time: z, then y, then x
  int id = int(gl_GlobalInvocationID.x); vec3 t = vec3(0);
  if (stage == 0) {
    if (id >= count) return;                             // only where there is material nearby
    int o = int(spans[id]), line = o / grid.z, at = (o % grid.z) * grid.w;
    SPREAD(at, size.z, r[line * size.z + k]) lines[o] = vec4(t, 0);
  } else if (stage == 1) {
    if (id >= size.x * grid.y * grid.z) return;
    int z = id % grid.z, at = ((id / grid.z) % grid.y) * grid.w, x = id / (grid.y * grid.z);
    SPREAD(at, size.y, lines[(x * size.y + k) * grid.z + z]) slices[id] = vec4(t, 0);
  } else {
    if (id >= grid.x * grid.y * grid.z) return;
    int yz = id % (grid.y * grid.z), at = (id / (grid.y * grid.z)) * grid.w;
    SPREAD(at, size.x, slices[k * grid.y * grid.z + yz]) rc[id] = vec4(t, 0);
  }
}"""
GLSL_COARSE = """void main() {
  int b = int(gl_GlobalInvocationID.x), n = grid.x * grid.y * grid.z; vec3 t = vec3(0);
  if (b >= n) return;
  for (int k = 0; k < n; k++) {
    int i = b * 3 * n + k; vec3 v = rc[k].xyz;
    t += vec3(dot(Ainv[i].xyz, v), dot(Ainv[i + n].xyz, v), dot(Ainv[i + 2 * n].xyz, v)); }
  zc[b] = vec4(t, 0);
}"""
GLSL_UP = """void main() {                                 // z = corrected residual, and r.z, r.r
  int i = int(gl_GlobalInvocationID.x); vec2 s = vec2(0);
  if (i < count) {
    int n = int(list[i]);
    ivec3 c = ivec3(n / (size.y * size.z), (n / size.z) % size.y, n % size.z);
    ivec3 m = c / grid.w; vec3 f = vec3(c % grid.w) / float(grid.w); vec4 t = vec4(0);
    for (int a = 0; a < 8; a++) {
      ivec3 e = ivec3(a >> 2, (a >> 1) & 1, a & 1), k = m + e; vec3 w = mix(1.0 - f, f, vec3(e));
      if (all(lessThan(k, grid.xyz))) t += w.x * w.y * w.z * zc[(k.x * grid.y + k.y) * grid.z + k.z]; }
    z[n] = inv[n] * r[n] + t * vec4(greaterThan(inv[n], vec4(0)));
    s = vec2(dot(z[n], r[n]), dot(r[n], r[n]));
  }
  part[gl_LocalInvocationIndex] = s; add_up();
}"""
GLSL_TURN = """void main() {                               // next search direction
  int i = int(gl_GlobalInvocationID.x);
  if (i < count) { int n = int(list[i]); p[n] = z[n] + S[2] * p[n]; }
}"""
GLSL_SUM = """void main() {                                // totals -> step sizes
  uint me = gl_LocalInvocationIndex; vec2 t = vec2(0);
  for (int i = int(me); i < count; i += 256) t += sums[i];
  part[me] = t; barrier(); if (me != 0u) return;
  t = vec2(0); for (int i = 0; i < 256; i++) t += part[i];
  if (stage == 3) S[3] = t.y;
  else if (stage == 0) S[1] = t.x > 0.0 ? S[0] / t.x : 0.0;
  else { S[2] = (stage == 1 && S[0] > 0.0) ? t.x / S[0] : 0.0; S[0] = t.x; S[3] = t.y; }
}"""
GLSL_ADD_UP = """void add_up() { barrier(); if (gl_LocalInvocationIndex == 0u) {
  vec2 t = vec2(0); for (int i = 0; i < 256; i++) t += part[i]; sums[gl_WorkGroupID.x] = t; } }
"""


# Printing without supports. "plan" is what the optimizer asks for; x is what a printer would
# get from it, layer by layer from the bed up: never denser than the densest voxel just below.
# "roof" is that limit. Going down again shares each voxel's worth with those that hold it up.
GLSL_BELOW = """
#define EACH_BELOW(e) for (int i = -2; i <= 2; i++) for (int j = -2; j <= 2; j++) \\
    if (max(abs(i), abs(j)) <= (reach + 1) / 2 && (reach == 2 || abs(i) + abs(j) <= reach) \\
        && e.x + i >= 0 && e.y + j >= 0 && e.x + i < size.x && e.y + j < size.y)
float lean(int c) { float d = plan[c] - roof[c]; return 0.5 + 0.5 * d / sqrt(d * d + 2.5e-5); }
"""
GLSL_RISE = """void main() {
  int id = int(gl_GlobalInvocationID.x); if (id >= size.x * size.y) return;
  ivec2 e = ivec2(id / size.y, id % size.y); int c = id * size.z + stage; float t = 0.0, m = 0.0;
  if (kind[c] == 0.0) { x[c] = 0.0; roof[c] = 1.0; return; }
  if (bed[c] > 0.0) roof[c] = 1.0;
  else if (stage == 0) roof[c] = 1e-3;
  else {
    EACH_BELOW(e) m = max(m, x[((e.x + i) * size.y + e.y + j) * size.z + stage - 1]);
    if (m > 0.0) EACH_BELOW(e) t += pow(x[((e.x + i) * size.y + e.y + j) * size.z + stage - 1] / m, 40.0);
    roof[c] = max(1e-3, m * pow(t, 0.025)); }
  float d = plan[c] - roof[c];
  x[c] = clamp(0.5 * (plan[c] + roof[c] - sqrt(d * d + 2.5e-5) + 0.005), 1e-3, 1.0);
}"""
GLSL_VALUE = """void main() {
  int c = int(gl_GlobalInvocationID.x); if (c >= size.w) return;
  gain[c] *= penal * pow(max(x[c], 1e-3), penal - 1.0); cost[c] = kind[c] > 0.0 ? 1.0 : 0.0;
  gain[c] += counter(c);
  if (kind[c] == 2.0 && P[0] != 0.0) gain[c] += 80.0 * exp2(0.5 * (P[0] + P[1])) * (1.0 - x[c]);   // must be printed
}"""
GLSL_FALL = """void main() {
  int id = int(gl_GlobalInvocationID.x); if (id >= size.x * size.y) return;
  ivec2 e = ivec2(id / size.y, id % size.y); int c = id * size.z + stage; if (kind[c] == 0.0) return;
  vec2 t = vec2(0);
  EACH_BELOW(e) {
    int m = ((e.x + i) * size.y + e.y + j) * size.z + stage + 1;
    if (kind[m] > 0.0 && bed[m] == 0.0) t += vec2(gain[m], cost[m]) * lean(m) * pow(min(1.0, x[c] / roof[m]), 39.0); }
  gain[c] += t.x; cost[c] += t.y;
}"""
GLSL_SHARE = """void main() {
  int c = int(gl_GlobalInvocationID.x); if (c >= size.w) return;
  float f = 1.0 - lean(c); w[c] = plan[c] * gain[c] * f; cost[c] = max(0.1, cost[c] * f);
}"""
GLSL_EVEN = """void main() { int c = int(gl_GlobalInvocationID.x); if (c < size.w) gain[c] /= cost[c]; }"""
GLSL_BEGIN = """void main() { int c = int(gl_GlobalInvocationID.x); if (c < size.w) plan[c] = x[c]; }"""


def of_plan(code):
    return re.sub(r"\bx\[", "plan[", code)


class GpuSolver:
    """Every part of a step on the graphics card, through Blender's own gpu module."""
    shaders = {}
    # Blender keeps pointers to these names, so they must never be freed.
    names = {b: b + "[]" for b in ("u p q r z inv E KE S sums slices rc zc Ainv lines spans cells list U L F "
                                   "band kind x plan roof cost bed gain w P bits f0 f1 wall speed drag looks tiny").split()}
    KINDS = {**dict.fromkeys("E S band kind x plan roof cost bed gain w P f0 f1 wall speed drag tiny".split(), "float"),
             "sums": "vec2", "looks": "vec2", "cells": "uint", "spans": "uint", "list": "uint", "bits": "uint"}

    @on_main
    def __init__(self, shape, coarse, block, kind, fixed, forces, heat=False, bed=None):
        if bpy.app.background:
            gpu.init()
        self.batch, self.shape, nodes = 8, shape, tuple(n + 1 for n in shape)
        self.nn, self.nc = int(np.prod(nodes)), int(np.prod(shape))
        self.nodes, self.voxels = (*nodes, self.nn), (*shape, self.nc)
        self.cell_groups = -(-self.nc // 256)
        if heat not in GpuSolver.shaders:
            b, up, bend = self.build, GLSL_ADD_UP, write_bend(KH if heat else KE)
            GpuSolver.shaders[heat] = {
                "apply": b(up + MOVED_P + bend + GLSL_APPLY, "size count", "p q inv E KE sums list"),
                "miss": b(up + MOVED_U + bend + GLSL_MISS, "size count", "U L F r inv E KE sums list"),
                "work": b(up + GLSL_WORK, "size", "U F sums"),
                "adopt": b(GLSL_ADOPT, "count", "U L u list"),
                "update": b(GLSL_UPDATE, "count", "u r p q S list"),
                "turn": b(GLSL_TURN, "count", "p z S list"),
                "down": b(GLSL_DOWN, "size grid stage count", "r lines slices rc spans", 64),
                "coarse": b(GLSL_COARSE, "grid", "rc zc Ainv", 32),
                "up": b(up + GLSL_UP, "size grid count", "r z inv zc sums list"),
                "sum": b(GLSL_SUM, "count stage", "S sums"),
                "stiff": b(f"#define LOW {H_MIN if heat else E_MIN}\n" + GLSL_STIFF, "size stage penal", "E x band"),
                "diag": b(GLSL_DIAG, "size", "E F KE inv"),
                "energy": b(MOVED_U + GLSL_ENERGY, "size", "U L E KE gain"),
                "stress": b(MOVED_U + (GLSL_WARMTH if heat else GLSL_STRESS), "size", "U L E w"),
                "half": b(GLSL_HALF, "count stage penal", "w cells bits"),
                "worth": b(GLSL_COUNTER + GLSL_WORTH, "size penal", "x gain w kind P"),
                "blur": b(GLSL_BLUR, "size penal", "x gain w kind band"),
                "tent": b(GLSL_TENT, "size stage penal", "x gain w kind band p q"),
                "tent plan": b(of_plan(GLSL_TENT), "size stage penal", "plan gain w kind band p q"),
                "try": b(up + GLSL_NEW + GLSL_TRY, "size", "x gain kind P sums"),
                "halve": b(GLSL_HALVE, "count stage penal", "P sums", 1),
                "settle": b(GLSL_NEW + GLSL_SETTLE, "size", "x gain w kind P sums"),
                "keep": b(GLSL_KEEP, "size count", "x w P sums"),
                "rise": b(GLSL_BELOW + GLSL_RISE, "size stage reach", "x plan roof kind bed"),
                "value": b(GLSL_COUNTER + GLSL_VALUE, "size penal", "x gain cost kind P"),
                "fall": b(GLSL_BELOW + GLSL_FALL, "size stage reach", "x plan roof kind bed gain cost"),
                "share": b(GLSL_BELOW + GLSL_SHARE, "size", "plan roof gain cost w"),
                "even": b(GLSL_EVEN, "size", "gain cost"),
                "begin": b(GLSL_BEGIN, "size", "x plan"),
                "blur plan": b(of_plan(GLSL_BLUR), "size penal", "plan gain w kind band"),
                "try plan": b(up + of_plan(GLSL_NEW + GLSL_TRY), "size", "plan gain kind P sums"),
                "settle plan": b(of_plan(GLSL_NEW + GLSL_SETTLE), "size", "plan gain w kind P sums"),
                "keep plan": b(of_plan(GLSL_KEEP), "size count", "plan w P sums"),
                "mark": b(GLSL_MARK, "count", "band cells"),
                "pack": b(GLSL_PACK, "count stage", "x cells bits")}
        self.shaders = GpuSolver.shaders[heat]
        blank = self.pack(np.zeros((self.nn, 4), np.float32))
        self.buf = {k: self.upload(blank) for k in ("u", "p", "q", "r", "z", "inv")}
        self.cases, self.priced = [], False
        for f in forces:                                  # w = 1 marks held nodes
            full = np.column_stack([f.reshape(-1, 3), fixed])
            self.cases.append({"U": self.upload(blank), "L": self.upload(blank), "F": self.upload(full)})
        self.grid, nc = (*coarse, block), int(np.prod(coarse))
        lines, slices = nodes[0] * nodes[1] * coarse[2], nodes[0] * coarse[1] * coarse[2]
        self.coarse_groups = [-(-n // 64) for n in (lines, slices, nc)], -(-nc // 32)
        self.buf["lines"] = self.upload(np.zeros((lines, 4), np.float32))
        self.buf["spans"] = self.upload(np.zeros(4, np.uint32))
        self.buf["slices"] = self.upload(np.zeros((slices, 4), np.float32))
        self.buf["rc"], self.buf["zc"] = (self.upload(np.zeros((nc, 4), np.float32)) for _ in range(2))
        self.buf["Ainv"] = self.upload(np.zeros((3 * nc * nc, 4), np.float32))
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
        self.buf["bits"] = self.upload(np.zeros(131072, np.uint32))
        self.buf["sums"] = self.upload(np.zeros((max(self.nn, self.nc) // 256 + 2, 2), np.float32))
        self.buf["S"], self.buf["P"] = (self.upload(np.zeros(n, np.float32)) for n in (4, 16))

    @staticmethod
    def pack(a):
        a = np.ascontiguousarray(a).ravel()
        a = a if a.dtype == np.uint32 else a.astype(np.float32)
        buf = gpu.types.Buffer('FLOAT', len(a))
        np.frombuffer(buf, a.dtype)[:] = a                # far quicker than passing a in
        return buf

    def upload(self, a):
        a = a if isinstance(a, gpu.types.Buffer) else self.pack(a)
        buf = gpu.types.GPUStorageBuf(a)
        if len(a) > 1_000_000:                            # reading anything back makes Blender finish
            gpu.types.GPUStorageBuf(gpu.types.Buffer('FLOAT', 4)).read()    # and let go of its copy
        return buf

    @staticmethod
    def build(source, constants, buffers, local=256):
        info = gpu.types.GPUShaderCreateInfo()
        info.local_group_size(local)
        for c in constants.split():
            info.push_constant({"size": 'IVEC4', "grid": 'IVEC4', **dict.fromkeys(("penal", "windx", "windy", "windz"), 'FLOAT')}.get(c, 'INT'), c)
        for slot, b in enumerate(buffers.split()):
            info.storage_buf(slot, GpuSolver.KINDS.get(b, "vec4"), GpuSolver.names[b])
        if "part[" in source:
            info.typedef_source("shared vec2 part[256];\n")
        info.compute_source(source)
        return gpu.shader.create_from_info(info), dict.fromkeys(buffers.split())

    def go(self, name, groups, **constants):
        shader, buffers = self.shaders[name]
        shader.bind()
        for b in buffers:
            name = buffers[b] or self.names[b]
            try:                                          # Blender lists some with the []
                shader.storage_block(name, self.buf[b])
            except BufferError:                           # and some without: remember which
                buffers[b] = b
                shader.storage_block(b, self.buf[b])
        for k, v in constants.items():
            (shader.uniform_float if k in ("penal", "windx", "windy", "windz") else shader.uniform_int)(k, v)
        gpu.compute.dispatch(shader, groups, 1, 1)

    def send(self, name, a):
        packed = self.pack(a)                             # the slow part, off the main thread
        on_main(self.buf[name].update)(packed)

    def send_inverse(self, A):
        rows = np.zeros((len(A), len(A) // 3, 4), np.float32)
        rows[..., :3] = A.reshape(len(A), -1, 3)
        self.send("Ainv", rows)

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

    def smooth(self, stage):
        """z = quick estimate of the answer for residual r: fine part plus coarse part."""
        a, b = self.coarse_groups
        for axis in range(3):
            groups = a[axis] if axis else -(-self.spans // 64)
            self.go("down", groups, size=self.nodes, grid=self.grid, stage=axis, count=self.spans)
        self.go("coarse", b, grid=self.grid)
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
    def turns(self):
        """A short burst of iterations, sized so the screen can redraw in between."""
        g, began, count = self.groups, time.time(), self.batch
        for _ in range(count):
            self.go("turn", g, count=self.count)
            self.go("apply", g, size=self.nodes, count=self.count)
            self.go("sum", 1, count=g, stage=0)
            self.go("update", g, count=self.count)
            self.smooth(1)
        left = self.left()
        took = max(time.time() - began, 1e-4)
        self.batch = int(min(16, max(2, count * min(2, 0.04 / took))))
        return left, count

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
                left, count = self.turns()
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
            self.go("blur" + plan, g, size=size, penal=radius)
        if plan:
            self.go("even", g, size=size)
        self.go("halve", 1, count=g, stage=0, penal=target)
        for _ in range(34):                               # find the material "price"
            self.go("try" + plan, g, size=size)
            self.go("halve", 1, count=g, stage=1, penal=target)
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
        self.go("pack", 512, count=start, stage=len(self.solved))
        return np.array(np.frombuffer(self.buf["bits"].read(), np.uint16))

    @on_main
    def fetch_stress(self, start, scale):
        if start == 0:
            self.buf["w"].clear_to_zero()
            for case in self.cases:                       # the worst of the load cases
                self.buf.update(case)
                self.go("stress", self.cell_groups, size=self.nodes)
        self.go("half", 512, count=start, stage=len(self.solved), penal=scale)
        return np.array(np.frombuffer(self.buf["bits"].read(), np.float16))

    def stresses(self, scale):
        n = len(self.solved)
        out = np.zeros(self.nc)
        out[self.solved] = np.concatenate([self.fetch_stress(i, scale) for i in range(0, -(-n // 2), 131072)])[:n]
        return out.reshape(self.shape)

    def densities(self):
        """Reading back is slow, so only solved voxels, in pieces, with 16 bits each. The
        rest are empty: they drop to the minimum."""
        n = len(self.solved)
        pieces = [self.fetch(i) for i in range(0, -(-n // 2), 131072)]
        return np.concatenate(pieces)[:n].astype(np.float32) / 65535


GLSL_AIR = """
const ivec3 C[19] = ivec3[](ivec3(0), ivec3(1,0,0), ivec3(-1,0,0), ivec3(0,1,0), ivec3(0,-1,0), ivec3(0,0,1),
  ivec3(0,0,-1), ivec3(1,1,0), ivec3(-1,-1,0), ivec3(1,-1,0), ivec3(-1,1,0), ivec3(1,0,1), ivec3(-1,0,-1),
  ivec3(1,0,-1), ivec3(-1,0,1), ivec3(0,1,1), ivec3(0,-1,-1), ivec3(0,1,-1), ivec3(0,-1,1));
float W(int q) { return q == 0 ? 1.0 / 3.0 : q < 7 ? 1.0 / 18.0 : 1.0 / 36.0; }
float calm(int q, float rho, vec3 u) {
  float a = dot(vec3(C[q]), u); return W(q) * rho * (1.0 + 3.0 * a + 4.5 * a * a - 1.5 * dot(u, u)); }
"""
GLSL_BLOW = GLSL_AIR + """void main() {                 // one moment of moving air (lattice Boltzmann)
  int c = int(gl_GlobalInvocationID.x); if (c >= size.w) return;
  ivec3 e = ivec3(c / (size.y * size.z), (c / size.z) % size.y, c % size.z);
  vec3 wind = vec3(windx, windy, windz);
  if (stage == 1 || any(equal(e, ivec3(0))) || any(equal(e, size.xyz - 1))) {   // steady wind all round
    for (int q = 0; q < 19; q++) f1[q * size.w + c] = calm(q, 1.0, wind);
    if (stage == 1) { speed[c] = 1.0; drag[c] = 0.0; } return; }
  float f[19]; float rho = 0.0; vec3 m = vec3(0);
  for (int q = 0; q < 19; q++) {
    f[q] = f0[q * size.w + c - (C[q].x * size.y + C[q].y) * size.z - C[q].z];
    rho += f[q]; m += f[q] * vec3(C[q]); }
  vec3 u = m / rho; mat3 P = mat3(0);
  for (int q = 0; q < 19; q++) { vec3 d = vec3(C[q]); P += (f[q] - calm(q, rho, u)) * outerProduct(d, d); }
  float turn = sqrt(dot(P[0], P[0]) + dot(P[1], P[1]) + dot(P[2], P[2]));   // small eddies thicken the air
  float tau = 0.5 * (0.505 + sqrt(0.505 * 0.505 + 0.5 * turn / rho));
  float block = wall[c]; vec3 v = u * (1.0 - block);     // material holds the air still
  for (int q = 0; q < 19; q++) { vec3 d = vec3(C[q]);
    float rest = dot(d, P * d) - (P[0][0] + P[1][1] + P[2][2]) / 3.0;
    f1[q * size.w + c] = calm(q, rho, v) + (1.0 - block) * (1.0 - 1.0 / tau) * W(q) * 4.5 * rest; }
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

    @on_main
    def __init__(self, shape, active, wind):
        if bpy.app.background:
            gpu.init()
        if Wind.own is None:
            b = self.build
            Wind.own = {"blow": b(GLSL_BLOW, "size stage penal windx windy windz", "f0 f1 wall speed drag"),
                        "wall": b(GLSL_SET_WALL, "count", "wall x cells"),
                        "look": b(GLSL_LOOK, "count", "looks speed drag cells")}
        self.shaders, (before, self.grid) = Wind.own, tunnel(shape, wind)
        self.n, self.batch = int(np.prod(self.grid)), 4
        at = np.argwhere(active) + before
        self.count = len(at)
        self.buf = {k: self.upload(np.zeros(19 * self.n, np.float32)) for k in ("f0", "f1")}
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
            count = min(self.batch, moments)
            self.burst(count, rate)
            moments -= count

    @on_main
    def look(self):
        """Average speed squared (1 = open wind) and drag in every usable voxel."""
        self.go("look", -(-self.count // 256), count=self.count)
        both = np.frombuffer(self.buf["looks"].read(), np.float32).reshape(-1, 2)[:self.count].copy()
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


class Fairing:
    """The object with a rounded nose upwind and a tapering tail downwind. Every slice of
    the object casts its own outline both ways, shrinking inwards, so any shape works."""
    def __init__(self, prob, way):
        self.active, self.solid = prob.active, prob.solid
        side = np.cross(way, np.eye(3)[np.argmin(np.abs(way))])
        side /= np.linalg.norm(side)
        turn = np.stack([way, side, np.cross(way, side)])
        middle = (np.array(prob.shape) - 1) / 2
        size = np.ceil(np.abs(turn) @ (np.array(prob.shape) - 1) - 1e-6).astype(int) + 1
        cells = np.stack(np.indices(size), -1).reshape(-1, 3)   # the same voxels, lined up with the wind
        at = np.rint((cells - (size - 1) / 2) @ turn + middle).astype(int)
        ok = ((at >= 0) & (at < prob.shape)).all(1)
        thing = np.zeros(prob.shape, bool)
        thing[prob.active] = prob.solid
        lined = np.zeros(len(cells), bool)
        lined[ok] = thing[tuple(at[ok].T)]
        self.size, self.lined, seen, self.slices = size, lined.reshape(size), {}, []
        for i in np.flatnonzero(self.lined.any((1, 2))):
            key = self.lined[i].tobytes()
            if key not in seen:
                seen[key] = inside_depth(self.lined[i])
            self.slices.append((i, seen[key], seen[key].max()))
        self.radius = max(r for _, _, r in self.slices)
        back = (np.argwhere(prob.active) - middle) @ turn.T + (size - 1) / 2
        low, self.back = np.floor(back + 1e-6).astype(int), []   # blend the 8 nearest, so slanted wind stays smooth
        for corner in CORNERS:
            share = np.prod(np.where(corner, back - low, 1 - back + low), axis=1)
            if share.max() > 1e-3:
                self.back.append((share.astype(np.float32), tuple(np.clip(low + corner, 0, size - 1).T)))

    def shape(self, nose, tail, power):
        """Densities. Nose and tail lengths are in outline half-widths."""
        best, along = np.full(self.size, -1.0, np.float32), np.arange(self.size[0])
        for i, depth, r in self.slices:
            for t in along:
                d = (i - t) / max(nose * r, 1e-6) if t < i else (t - i) / max(tail * r, 1e-6)
                if d < 1:
                    shrink = 1 - math.sqrt(1 - d * d) if t < i else d ** power
                    np.maximum(best[t], depth - r * shrink, out=best[t])
        x = np.clip(0.5 + sum(share * best[at] for share, at in self.back), 0, 1)
        x[self.solid] = 1
        return x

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


def shape_air(s, prob, start, tries, read):
    """Generator: (settings, densities or None if no better, drag, drag of the bare object).
    Tries nose length, tail curve and amount of material, and keeps whatever lowers the drag."""
    fine, h = Trial(s, prob, s.voxel), s.voxel
    test = fine
    if fine.fairing.radius >= 6:                          # tries are 16x quicker in big voxels
        big = types.SimpleNamespace(**{**vars(s), "voxel": 2 * h})
        test = Trial(big, build_problem(big, read)[0], 2 * h)
    say("Blowing air over the bare object...")
    bare = test.drag(test.fairing.solid.astype(np.float32), 1.5, 1.0)
    low, high = np.array([0.0, 1.0, 0.05]), np.array([3.0, 4.0, 1.0])
    v, step = np.array(start or (1.0, 1.8, 0.7)), np.array([0.6, 0.5, 0.3]) * (0.5 if start else 1)
    best, count, failed = test.drag(test.shape(v), 0.8, 0.8), 1, 0
    yield v, fine.shape(v), best, bare
    turn, sign = 0, 1
    while count < tries and step[0] > 0.1:
        new = np.clip(v + np.eye(3)[turn] * step * sign, low, high)
        better = False
        if np.abs(new - v).max() > 1e-6:
            drag = test.drag(test.shape(new), 0.8, 0.8)
            count, better = count + 1, drag < 0.995 * best
            if better:
                v, best = new, drag
            yield v, fine.shape(v) if better else None, best, bare
        if better:
            failed = 0
            continue                                      # keep going that way
        failed += 1
        sign = -sign
        if failed % 2 == 0:
            turn = (turn + 1) % 3
        if failed == 6:
            step, failed = step / 2, 0
    x = fine.shape(v)
    if test is not fine:                                  # the numbers you see: at full detail
        say("Measuring the drag at full detail...")
        bare = fine.drag(fine.fairing.solid.astype(np.float32), 1.0, 0.7)
        best = fine.drag(x, 0.8, 0.7)
    yield v, None, best, bare


HELPER, BUILDER = ThreadPoolExecutor(1), ThreadPoolExecutor(1)
ALLOW_CPU = "To run on the processor instead (much slower), untick Use graphics card"


class Problem:
    """Voxel grid, supports and loads. Only voxels that may hold material are kept."""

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
        self.age, self.gpu, self.pending = 0, None, None
        self.band, self.band_age, self.full_inverse, self.ready = None, 0, None, False
        self.held, self.kind = fixed_nodes, active.astype(np.float32) + (solid & active)
        self.setup_coarse(ns, 700 if use_gpu else 1000)
        if not use_gpu:                                   # the processor needs every voxel's nodes
            nodes = np.ravel_multi_index((np.argwhere(active)[:, None] + CORNERS).reshape(-1, 3).T, ns)
            self.edof = (nodes[:, None] * 3 + np.arange(3)).reshape(-1, 24)
            self.u = [np.zeros(self.nn * 3) for _ in load_cases]

    def use_card(self):
        try:
            self.gpu = GpuSolver(self.shape, self.coarse_shape, self.block, self.kind, self.held, self.forces,
                                 bool(self.conduct), self.printer and self.printer.bed)
            self.gpu.reach = self.printer.reach if self.printer else None
        except Exception as e:
            print("Topology: graphics card error:", e)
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
        for ax in range(3):
            a = np.moveaxis(part, ax, 0)
            for step in (1, 2):
                old = a.copy()
                a[step:] |= old[:-step]
                a[:-step] |= old[step:]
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
            if all(g.solve(i, tol * np.linalg.norm(f), max(tol, 0.02) * np.linalg.norm(f)) for i, f in enumerate(self.forces)):
                return
            g.forget()                                    # perhaps a piece came loose: use all
        raise ValueError("The graphics card could not solve this shape: the part is barely held "
                         f"together. Raise Material or shrink the design space. {ALLOW_CPU}")

    def refresh_inverse(self, x, penal, wait):
        """The coarse grid only affects speed, not the answer, so an old one will do while
        the next is worked out in the background."""
        self.age += 1
        if self.pending is None and (wait or self.age % 3 == 0):
            self.pending = HELPER.submit(lambda: self.coarse_inverse(self.low + x ** penal * (1 - self.low)))
        if self.pending and (wait or self.pending.done()):
            self.gpu.send_inverse(self.pending.result())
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
        x = np.full(len(self.solid), 1e-3, np.float32)
        x[self.in_band] = self.gpu.densities()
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
        if x is None and self.full_inverse:
            self.gpu.send_inverse(self.full_inverse.result())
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

    def setup_coarse(self, ns, limit):
        """A much coarser grid that quickly carries forces across the whole part."""
        c = 2
        while 3 * np.prod([math.ceil((n - 1) / c) + 1 for n in ns]) > limit:
            c += 1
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
        free = np.repeat(self.used[nodes], 3, axis=1)
        self.edge, self.edge_dof = tuple(cells.T), self.coarse_dofs(cells // c, cn)
        self.edge_K = self.reduced(cells % c, c, free[:, :, None])

    @staticmethod
    def coarse_dofs(block, cn):
        nodes = np.ravel_multi_index((block[:, None] + CORNERS).reshape(-1, 3).T, cn).reshape(-1, 8)
        return (nodes[:, :, None] * 3 + np.arange(3)).reshape(-1, 24)

    def reduced(self, pos, c, mask):
        t = (pos[:, None] + CORNERS) / c                  # fine corners inside the block
        w = np.prod(np.where(CORNERS[None, None], t[:, :, None], 1 - t[:, :, None]), axis=3)
        T = np.einsum('eab,ij->eaibj', w, np.eye(3)).reshape(-1, 24, 24) * mask
        return (T.transpose(0, 2, 1) @ (self.K @ T)).reshape(-1, 576)

    def coarse_inverse(self, E):
        n, c = 3 * self.nblocks, self.block
        grid = np.zeros([b * c for b in self.blocks])
        a, b, d = self.shape
        grid[:a, :b, :d][self.active] = E
        at_edge = grid[self.edge]
        grid[self.edge] = 0
        for blocks in self.blocks:                        # each pass blends one axis and rotates
            grid = np.moveaxis(grid, 0, -1)
            grid = grid.reshape(*grid.shape[:-1], blocks, c) @ self.line.T
            grid = grid.reshape(*grid.shape[:-2], blocks * 3)
        X, Y, Z = self.blocks
        w = grid.reshape(X, 3, Y, 3, Z, 3).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 27)
        rows = np.concatenate([self.cdof, self.edge_dof])
        blocks = np.concatenate([w @ self.pos_K, self.edge_K * at_edge[:, None]])
        idx = (rows[:, :, None] * n + rows[:, None, :]).ravel()
        A = np.bincount(idx, blocks.ravel(), n * n).reshape(n, n)
        diag = A.diagonal().copy()
        A[np.diag_indices(n)] += np.where(diag > 1e-12, diag * 1e-6, 1)
        return np.linalg.inv(A)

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
            self.inverse = self.coarse_inverse(E)         # only affects speed, not the answer
        self.age += 1
        total = 0
        for case in range(len(self.forces)):
            ue = self.solve(E, case, self.inverse)[self.edof]
            total = total + np.einsum('ij,ij->i', ue @ self.K, ue)
        return total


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


def cone_filter(active, radius):
    """Weighted neighbour average; stops struts getting thinner than the radius."""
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


class Balance:
    """Keeps the centre of mass above the foot, in two ways. Material is made dearer on the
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
        """Centre of mass from above, in voxels."""
        total, moment = float(x.sum()), (self.side @ x + float(x.sum())) * self.half
        for w, a, b in [*self.loads, *extra]:
            total, moment = total + w, moment + w * np.array([a, b])
        return moment / total

    def outside(self, x, size=1.0, extra=()):
        """How far, and which way, the centre of mass is from the foot (shrunk to size)."""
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
                                 + (", or untick Count the loads' weight too" if self.loads else ""))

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


def whole(prob, x):
    """The solid voxels that will be left: not loose ones."""
    grid, seed = np.zeros(prob.shape, bool), np.zeros(prob.shape, bool)
    grid[prob.active], seed[prob.active] = x >= 0.5, prob.solid
    return connected(grid, seed, diagonal=prob.printer is not None)[prob.active]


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
    late = 0                                              # supports that finishing will still add
    for it in range(1, max_iter + 1):
        before = x
        penal = min(3.0, (soft if resume else 1.0) + (0.25 if resume else 0.15) * it)   # ease in: finds better shapes
        spare = extra * max(0, 1 - it / (8 if resume else 0.5 * max_iter))
        target = min((amount - late) * (1 + spare), room) + prob.solid.sum()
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
        if (not resume or soft < 3) and penal == 3.0 and spare == 0 and (
                not prob.balance or prob.balance.off == 0) and (
                change < 0.03 or np.abs(x - before).sum() / x.sum() < 0.007):
            return                                        # settled: more steps gain a percent or so


# --------------------------------------------------- Blender objects -> voxels
# Everything is worked out in real millimetres, whatever the scene's units are. Meshes are
# scaled on the way in (world) and on the way out (unit).

def unit():
    """Millimetres per Blender unit: 1000 in a new file, 1 in a scene set up in millimetres."""
    u = bpy.context.scene.unit_settings
    return 1.0 if u.system == 'NONE' else float(f"{u.scale_length * 1000:.6g}")


def world(ob):
    """Where an object is, in millimetres."""
    k = unit()
    return ob.matrix_world if k == 1 else Matrix.Scale(k, 4) @ ob.matrix_world


def cm3(v):
    return f"{v:.2g} cm3" if v < 10 else f"{v:,.0f} cm3" if v < 1e5 else f"{v / 1000:,.0f} litres"


def grams(g):
    return f"{g:.2g} g" if g < 10 else f"{g:.0f} g" if g < 1000 else f"{g / 1000:,.3g} kg" if g < 1e6 else f"{g / 1e6:,.3g} tonnes"


DETAIL = {'DRAFT': 50_000, 'NORMAL': 200_000, 'FINE': 1_000_000}   # voxels in the design space


def auto_sizes(s):
    """(voxel size, material, strut radius) that suit the design space, or None without one."""
    design = role_objects('DESIGN')
    key = (s.goal, s.detail, s.fill, unit(), tuple((o.name, len(o.data.vertices), *map(tuple, o.matrix_world)) for o in design))
    if key == auto_sizes.last[0] and time.time() - auto_sizes.last[1] < 1:
        return auto_sizes.last[2]
    out = None
    if design:
        pts = np.array([world(o) @ Vector(c) for o in design for c in o.bound_box])
        size = np.maximum(pts.max(0) - pts.min(0), 1e-6)
        block = float(size.prod())
        solid = min(block, sum(solid_volume(o.data, world(o)) for o in design))
        if solid < 1e-3 * block or s.goal == 'AIR':
            solid = block
        count = DETAIL[s.detail] * (0.4 if s.goal == 'AIR' else 1)
        h = (solid / count) ** (1 / 3)
        if s.goal != 'AIR':                               # a thin plate needs a few layers
            h = min(h, max(size.min() / 4, h / 4 ** (1 / 3)))
        h = max(h, (block / (450_000 if s.goal == 'AIR' else 3_500_000)) ** (1 / 3))
        out = tuple(float(f"{v:.4g}") for v in (h, s.fill / 100 * solid / 1000, max(1.5 * h, 0.04 * solid ** (1 / 3))))
    auto_sizes.last = (key, time.time(), out)
    return out


auto_sizes.last = (None, 0, None)


def sizes(s):
    """(voxel size, material, strut radius): chosen automatically, or as typed in."""
    return (getattr(s, "auto", False) and auto_sizes(s)) or (s.voxel, s.amount, s.min_radius)


def weigh(obj, me):
    """(grams, centre of mass in the world) of a solid object, or None if its shape has gaps."""
    sides = np.zeros(len(me.loops), int)
    me.loops.foreach_get("edge_index", sides)
    if not len(sides) or (np.bincount(sides, minlength=len(me.edges)) != 2).any():
        return None
    v, t = np.zeros(len(me.vertices) * 3), np.zeros(len(me.loop_triangles) * 3, int)
    me.vertices.foreach_get("co", v)
    me.loop_triangles.foreach_get("vertices", t)
    turn = np.array(world(obj))
    v = v.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
    mid = v.mean(0)
    a, b, c = (v - mid)[t.reshape(-1, 3)].transpose(1, 0, 2)
    part = (a * np.cross(b, c)).sum(1) / 6
    size = part.sum()
    if abs(size) < 1e-9:
        return None
    return abs(size) / 1000 * obj.to_density, mid + ((a + b + c) / 4 * part[:, None]).sum(0) / size


def weight_label(obj):
    """Weight for the panel, measured at most once a second."""
    key, now = (obj.name_full, obj.to_density, unit(), tuple(map(tuple, obj.matrix_world))), time.time()
    if weight_label.last[0] != key or now - weight_label.last[1] > 1:
        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        w = weigh(obj, ev.to_mesh())
        ev.to_mesh_clear()
        weight_label.last = (key, now, f"= {grams(w[0])}, pulls down with {w[0] * GRAVITY / 1000:.3g} N" if w
                             else "The shape has gaps: close it to weigh it")
    return weight_label.last[2]


weight_label.last = (None, 0, "")
GRAVITY = 9.81                                            # N per kg


def push_way(load):
    """The force typed in for a load, or straight down for its own weight."""
    return Vector((0, 0, -1)) if load.to_push == 'WEIGHT' else Vector(load.to_force)


class Area:
    """A copy of one object's shape, safe to use while Blender carries on."""
    def __init__(self, obj):
        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = ev.to_mesh()
        self.name, self.to_force = obj.name, tuple(obj.to_force)
        self.to_push, self.to_pressure, self.to_heat = obj.to_push, obj.to_pressure, obj.to_heat
        self.to_foot, self.weight = obj.to_foot, None
        self.no_weight = False
        if obj.to_push == 'WEIGHT':                       # from here on, a normal downward force
            self.weight = weigh(obj, me)
            self.no_weight = self.weight is None
            self.to_push = 'DIRECTION'
            self.to_force = (0, 0, -self.weight[0] * GRAVITY / 1000 if self.weight else -1)
        place = world(obj)
        self.verts = [place @ v.co for v in me.vertices]
        self.faces = [tuple(p.vertices) for p in me.polygons]
        ev.to_mesh_clear()


@on_main
def read_areas(s):
    """Everything the job needs from the scene: areas per role, each load's keep-clear
    area, and the corners of the design space."""
    if not role_objects('DESIGN'):
        raise ValueError("Add a design space first")
    clear, made = update_clearances(s), {}
    areas = {role: [made.setdefault(o, Area(o)) for o in role_objects(role)] for role in ROLES}
    corners = np.array([world(o) @ Vector(c) for o in role_objects('DESIGN') for c in o.bound_box])
    return areas, {made[load]: made[area] for load, area in clear.items()}, corners


# Every scene has its own areas and part. Blender adds .001 to a name that is already used
# in another scene, so that ending is ignored here.

def same_name(thing, name):
    end = thing.name[len(name):]
    return thing.name.startswith(name) and (not end or end[0] == "." and end[1:].isdigit())


def in_scene(name):
    """This scene's own object with that name, or None."""
    return next((o for o in bpy.context.scene.objects if same_name(o, name)), None)


def role_collection(role, make=False):
    top, name = bpy.context.scene.collection, ROLES[role][0]
    col = next((c for c in top.children_recursive if same_name(c, name)), None)
    if col is None and make:
        col = bpy.data.collections.new(name)
        top.children.link(col)
    return col


def role_objects(role):
    col = role_collection(role)
    return [o for o in col.all_objects if o.type == 'MESH'] if col else []


class Lattice:
    """Evenly spaced points: origin + (i, j, k) * h."""
    def __init__(self, origin, dims, h):
        self.origin, self.dims, self.h = np.array(origin, float), tuple(int(d) for d in dims), h

    def shifted(self, by):
        return Lattice(self.origin + by, self.dims, self.h)

    def points(self, index):
        return np.column_stack(np.unravel_index(index, self.dims)) * self.h + self.origin

    def span(self, lo, hi):
        """Slices of the lattice between two corners."""
        a = np.clip(np.ceil((lo - self.origin) / self.h), 0, self.dims).astype(int)
        b = np.clip(np.floor((hi - self.origin) / self.h) + 1, 0, self.dims).astype(int)
        return a, np.maximum(a, b)


def touching(obj, lat, strict=False):
    """Which lattice points lie inside obj? Open or very thin meshes grab the nearest
    layer, unless strict."""
    area = obj if isinstance(obj, Area) else Area(obj)
    h, faces, inside = lat.h, area.faces, np.zeros(lat.dims, bool)
    if not faces:
        return inside.ravel()
    count = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            e = (min(a, b), max(a, b))
            count[e] = count.get(e, 0) + 1
    closed = all(c == 2 for c in count.values())
    v = np.array(area.verts)
    tree, close = BVHTree.FromPolygons(area.verts, faces), np.zeros(lat.dims, bool)
    if closed:
        # One ray up each column of points: between hits 1 and 2, 3 and 4... it is inside.
        (i0, j0, k0), (i1, j1, k1) = lat.span(v.min(0), v.max(0))
        up, floor, z0 = Vector((0, 0, 1)), float(v[:, 2].min()) - h, lat.origin[2]
        for i in range(i0, i1):
            X = lat.origin[0] + (i + 3.1e-5) * h          # nudged, so no ray runs along an edge
            for j in range(j0, j1):
                q, hits = Vector((X, lat.origin[1] + (j + 1.7e-5) * h, floor)), []
                while len(hits) < 1000:
                    hit = tree.ray_cast(q, up)[0]
                    if hit is None:
                        break
                    hits.append(hit.z)
                    q.z = hit.z + h * 1e-4
                for a, b in zip(hits[::2], hits[1::2]):
                    inside[i, j, max(0, math.ceil((a - z0) / h)):max(0, math.ceil((b - z0) / h))] = True
        # Points lying on the surface also count, so note any that are on a face.
        t = v[np.array([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)])]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
        lo, hi = lat.span(t.min(1) - 0.01 * h, t.max(1) + 0.01 * h)
        level = np.einsum('ij,ij->i', n, t[:, 0] - lat.origin) / h
        for f in np.flatnonzero((hi > lo).all(1)):
            (a, b, c), (d, e, g), (nx, ny, nz) = lo[f].tolist(), hi[f].tolist(), n[f].tolist()
            off = np.arange(a, d)[:, None, None] * nx + np.arange(b, e)[None, :, None] * ny
            off = off + np.arange(c, g)[None, None] * nz - level[f]
            close[a:d, b:e, c:g] |= np.abs(off) < 0.01
    reach = 0.01 * h
    if not closed or (not inside.any() and not close.any()):
        reach = 0.51 * h
        if strict:
            return inside.ravel()
        lo, hi = lat.span(v.min(0) - h, v.max(0) + h)
        close[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    todo = np.flatnonzero(close & ~inside)
    inside = inside.ravel()
    for i, q in zip(todo.tolist(), lat.points(todo).tolist()):
        inside[i] = tree.find_nearest(q)[3] < reach
    if not inside.any() and not strict and reach < 0.5 * h:
        lo, hi = lat.span(v.min(0) - h, v.max(0) + h)
        close[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
        todo = np.flatnonzero(close)
        for i, q in zip(todo.tolist(), lat.points(todo).tolist()):
            inside[i] = tree.find_nearest(q)[3] <= 0.51 * h
    return inside


def clearance_mesh(load, length):
    """The load's back surface swept against its force: the space to keep clear."""
    push = push_way(load).normalized()
    ev = load.evaluated_get(bpy.context.evaluated_depsgraph_get())
    bm = bmesh.new()
    bm.from_mesh(ev.to_mesh())
    ev.to_mesh_clear()
    bm.transform(load.matrix_world)
    if all(e.is_manifold for e in bm.edges):              # closed: only faces the force enters by
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        spare = [f for f in bm.faces if f.normal.dot(push) > -1e-3]
        bmesh.ops.delete(bm, geom=spare, context='FACES')
    swept = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:], use_keep_orig=True)["geom"]
    bmesh.ops.translate(bm, vec=-push * length,
                        verts=[g for g in swept if isinstance(g, bmesh.types.BMVert)])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Keep clear")
    bm.to_mesh(me)
    bm.free()
    return me


def update_clearances(s):
    """Make the yellow keep-clear areas match the loads. Returns {load: area}."""
    loads = [o for o in role_objects('LOAD') if o.to_clear and o.to_push in ('DIRECTION', 'WEIGHT')
             and s.goal == 'STIFF' and push_way(o).length > 0]
    areas = {}
    for o in [o for o in bpy.context.scene.objects if "topo_load" in o]:
        if o["topo_load"] in loads and o["topo_load"] not in areas:
            areas[o["topo_load"]] = o
        else:
            bpy.data.objects.remove(o)
    colour = ROLES['EMPTY'][2]
    for load in loads:
        push = push_way(load).normalized()                # reach just past the design space
        ends = [-(o.matrix_world @ Vector(c)).dot(push) for o in role_objects('DESIGN') for c in o.bound_box]
        start = min(-(load.matrix_world @ Vector(c)).dot(push) for c in load.bound_box)
        length = max([e - start for e in ends] + [0]) + 3 * sizes(s)[0] / unit()
        me, ob = clearance_mesh(load, length), areas.get(load)
        if ob is None:
            ob = areas[load] = bpy.data.objects.new(f"Keep clear: {load.name}", me)
            ob["topo_load"] = load
            role_collection('EMPTY', True).objects.link(ob)
            ob.color, ob.hide_render, ob.hide_select = colour, True, True
        else:
            old, ob.data = ob.data, me
            bpy.data.meshes.remove(old)
        ob.parent = load                                  # follows the load when it is moved
        ob.matrix_parent_inverse = load.matrix_world.inverted_safe()
        ob.matrix_basis.identity()
    bpy.context.view_layer.update()
    return areas


def clear_changed(load, context):
    update_clearances(context.scene.topo)


def layer_under(load, lat):
    """Points in a layer just below the surface the load presses on: one voxel thick when
    flat, more when tilted, so that the stepped layer has no gaps."""
    area = load if isinstance(load, Area) else Area(load)
    tree = BVHTree.FromPolygons(area.verts, area.faces)
    v, h, back = np.array(area.verts), lat.h, -Vector(load.to_force).normalized()
    near = np.zeros(lat.dims, bool)
    lo, hi = lat.span(v.min(0) - 2 * h, v.max(0) + 2 * h)
    near[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    out, near = np.zeros(near.size, bool), np.flatnonzero(near)
    for i, point in zip(near.tolist(), lat.points(near).tolist()):
        start = Vector(point)
        q, far = start, None
        while True:                                       # last surface on the way back
            hit, n = tree.ray_cast(q, back)[:2]
            if hit is None:
                break
            far, normal, q = hit, n, hit + back * (h * 1e-4)
        if far is not None:
            along = (far - start).length
            out[i] = (along <= 2 * h and along * abs(normal.dot(back))
                      <= h * (abs(normal.x) + abs(normal.y) + abs(normal.z)) * 1.0001)
    return out


def surface_push(area, nodes, usable):
    """Pressure on an object's faces, as a force on each node. It pushes against the way
    the faces point. 'OUTSIDE' leaves out faces that look at another part of the object."""
    v, h = np.array(area.verts), nodes.h
    t = v[np.array([(f[0], f[i], f[i + 1]) for f in area.faces for i in range(1, len(f) - 1)])]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) / 2
    size = np.linalg.norm(n, axis=1)
    keep = size > 1e-12
    if area.to_push == 'OUTSIDE':
        tree = BVHTree.FromPolygons(area.verts, area.faces)
        for i in np.flatnonzero(keep):
            way = Vector(n[i] / size[i])
            keep[i] = tree.ray_cast(Vector(t[i].mean(0)) + way * h * 1e-3, way)[0] is None
    out = np.zeros((int(np.prod(nodes.dims)), 3))
    for (a, b, c), nn, ss in zip(t[keep], n[keep], size[keep]):
        m = max(1, math.ceil(2 * max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / h))
        i, j = (g.ravel() for g in np.meshgrid(np.arange(m), np.arange(m), indexing='ij'))
        low, high = i + j < m, i + j < m - 1              # m x m little triangles: their middles
        uv = np.concatenate([np.stack([i, j], 1)[low] + 1 / 3, np.stack([i, j], 1)[high] + 2 / 3]) / m
        at = (a + uv[:, :1] * (b - a) + uv[:, 1:] * (c - a) - nodes.origin) / h
        left = np.ones(len(at), bool)
        for depth in (0.02, 0.5):                         # further in only if that finds nothing
            q = at[left] - nn / ss * depth
            base = np.floor(q).astype(int)
            index, share = [], []
            for corner in CORNERS:
                k = base + corner
                ok = ((k >= 0) & (k < nodes.dims)).all(1)
                k = np.ravel_multi_index(np.where(ok[:, None], k, 0).T, nodes.dims)
                index.append(k)
                share.append(np.prod(np.where(corner, q - base, 1 - q + base), axis=1) * (ok & usable[k]))
            index, share = np.array(index), np.array(share)
            total = share.sum(0)
            share = np.where(total > 1e-6, share / np.maximum(total, 1e-6), 0) / m ** 2
            weight = np.bincount(index.ravel(), share.ravel())
            hit = np.flatnonzero(weight)
            out[hit] -= weight[hit, None] * nn * area.to_pressure
            left[np.flatnonzero(left)[total > 1e-6]] = False
            if not left.any():
                break
    return out


def balanced(f, nodes):
    """Take out any leftover overall push or twist (small, from rounding to voxels)."""
    on = np.flatnonzero(f.any(1))
    p = nodes.points(on)
    p = p - p.mean(0)
    modes = np.zeros((6, len(on), 3))
    for a in range(3):
        modes[a, :, a] = 1
        modes[3 + a] = np.cross(np.eye(3)[a], p)
    M = modes.reshape(6, -1)
    left = M @ f[on].ravel()
    if np.linalg.norm(left[:3]) > 0.1 * np.abs(f).sum():
        raise ValueError("The pressure pushes the part one way: add a fixed area, or push on it from all sides")
    f = f.copy()
    f[on] -= (np.linalg.pinv(M @ M.T) @ left @ M).reshape(-1, 3)
    return f


def free_memory():
    """Free bytes: (normal memory, memory Windows can still promise, graphics card), None if unknown."""
    ram = promise = card = None
    try:
        import ctypes
        class Status(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in "total ram total_page page total_virtual virtual extra".split()]
        now = Status(size=ctypes.sizeof(Status))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(now)):
            ram, promise = now.ram, now.page
    except Exception:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], timeout=5,
                             capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        card = int(out.stdout.split()[0]) * 2 ** 20
    except Exception:
        pass
    return ram, promise, card


def memory_now(fresh=False):
    """free_memory, looked up in the background at most every 10 seconds, so the panel never waits."""
    m = memory_now
    if fresh:
        m.last, m.at = free_memory(), time.time()
    elif time.time() - m.at > 10:
        m.at = time.time()
        threading.Thread(target=lambda: setattr(m, "last", free_memory()), daemon=True).start()
    return m.last


memory_now.last, memory_now.at = (None, None, None), 0


def voxel_limit(s, fresh=False):
    """As many voxels as fit in the memory that is free, keeping some for everything else.
    Measured: 300 bytes of normal memory and 270 on the card for each voxel."""
    if s.goal == 'AIR':                                   # the tunnel around it is several times bigger
        return 500_000
    if not s.use_gpu:
        return 1_000_000
    ram, promise, card = memory_now(fresh)
    if None in (ram, promise, card):
        return 4_000_000
    cases = len(role_objects('LOAD')) if s.separate and s.goal == 'STIFF' else 1
    more = 60 * max(0, cases - 1)
    room = min((ram - 1.2e9) / (380 + more), (promise - 2e9) / (750 + 2 * more), (card - 0.6e9) / (270 + more))
    return int(min(max(room, 4_000_000), 30_000_000))


def check_size(s, voxels):
    limit = getattr(s, "limit", 0) or voxel_limit(s)
    if voxels > limit:
        raise ValueError(f"{voxels:,} voxels is too many for the free memory (limit {limit:,}). Use a larger voxel "
                         "size, press Max voxels, or close other programs")


def build_problem(s, read=None, card=True):
    """Read the scene. Returns (Problem, origin, voxel size, hole mask)."""
    areas, clear, corners = read or read_areas(s)
    h = s.voxel
    lo, hi = corners.min(0), corners.max(0)
    dims = np.maximum(1, np.round((hi - lo) / h)).astype(int)
    check_size(s, dims.prod())
    origin = (lo + hi) / 2 - dims * h / 2
    cells, nodes = Lattice(origin + h / 2, dims, h), Lattice(origin, dims + 1, h)
    ncells, nnodes = int(dims.prod()), int((dims + 1).prod())

    def cells_in(objs):
        m = np.zeros(ncells, bool)
        for o in objs:
            check_stop()
            m |= touching(o, cells)
        return m

    inside, holes = cells_in(areas['DESIGN']), np.zeros(ncells, bool)
    pads = np.zeros(ncells, bool)
    for load, area in clear.items():                      # the surface pressed on stays solid
        pads |= (touching(load, cells) | layer_under(load, cells)) & ~touching(area, cells, True)
    for o in areas['EMPTY']:                       # a voxel the cut would slice counts
        for corner in CORNERS - 0.5:                      # as empty, so the solver never
            check_stop()
            own = o in clear.values()                             # relies on it
            cut = touching(o, cells.shifted(corner * 0.7 * h), own)
            holes |= cut & ~pads if own else cut
    active = (inside & ~holes).reshape(dims)
    if not active.any():
        raise ValueError("The design space is empty")
    solid = pads | cells_in(areas['SOLID'] + areas['FIXED']
                            + [o for o in areas['LOAD'] if o not in clear])
    solid = solid.reshape(dims)
    # Screw holes through solid areas are filled in the mesh, then cut to their exact size.
    refill = solid & (holes & inside).reshape(dims)
    solid &= active
    bed = None
    if s.printable and s.goal != 'AIR':
        fixed = cells_in(areas['FIXED']).reshape(dims) & active
        if s.balance and s.goal == 'STIFF':               # it stands, and prints, on its foot
            fixed = cells_in([o for o in areas['FIXED'] if o.to_foot] or areas['FIXED']).reshape(dims) & active
        rows = np.flatnonzero(fixed.any((0, 1)))
        foot = bool(s.balance and s.goal == 'STIFF' and len(rows))
        level = rows[0] if len(rows) and (foot or rows[0] <= 3) else 0
        active[:, :, :level] &= solid[:, :, :level]       # nothing under the bed
        bed = np.zeros(dims, bool)
        bed[:, :, level] = fixed[:, :, level] if foot else active[:, :, level]
    used = np.zeros(dims + 1, bool)                       # nodes touching usable voxels
    for i, j, k in CORNERS:
        used[i:i+dims[0], j:j+dims[1], k:k+dims[2]] |= active
    used = used.ravel()

    if s.goal == 'AIR':
        if not solid.any():
            raise ValueError("Add the object that needs to slip through the air as Keep solid")
        prob = types.SimpleNamespace(active=active, shape=active.shape, solid=solid[active], gpu=None, conduct=0, stress=None)
        prob.places = [(o.name, np.flatnonzero(touching(o, cells))) for r in ('SOLID', 'LOAD', 'FIXED') for o in areas[r]]
        return prob, origin, h, refill
    heat = s.goal == 'HEAT'
    # Pressure from all round holds the part in place by itself.
    afloat = not heat and not areas['FIXED'] and areas['LOAD'] and all(o.to_push != 'DIRECTION' for o in areas['LOAD'])
    if not areas['FIXED'] and not afloat:
        raise ValueError("Add the hot part or cold side first" if heat else "Add at least one fixed area")
    fixed = np.zeros(nnodes, bool)
    for o in areas['FIXED']:
        m = touching(o, nodes) & used
        if not m.any():
            raise ValueError(f"Fixed area '{o.name}' does not touch the design space, or the voxels are too big for it")
        fixed |= m
    cases = []
    for o in areas['LOAD']:
        m = touching(o, nodes) & used & ~fixed
        if not m.any():
            raise ValueError(f"Load '{o.name}' does not touch free material in the design space")
        f = np.zeros((nnodes, 3))
        if heat:
            f[m, 0] = o.to_heat / m.sum()
        elif o.to_push != 'DIRECTION':
            f = surface_push(o, nodes, used & ~fixed)
        else:
            if o.no_weight:
                raise ValueError(f"'{o.name}' cannot be weighed: its shape has gaps. Close it, or type in a force instead")
            f[m] = np.array(o.to_force) / m.sum()         # total force shared evenly
            if o.weight:                                  # tilted, so it acts through the centre of mass
                at = nodes.points(np.flatnonzero(m))[:, :2]
                mid = at.mean(0)
                at = at - mid
                f[m, 2] += o.to_force[2] * (at @ (np.linalg.pinv(at.T @ at) @ (o.weight[1][:2] - mid)))
        if not f.any():
            raise ValueError(f"Load '{o.name}' has zero {'heat' if heat else 'force'}")
        cases.append(f.ravel())
    if heat and not cases:                                # the whole space gives off heat
        f, m = np.zeros((nnodes, 3)), used & ~fixed
        f[m, 0] = s.heat / m.sum()
        cases = [f.ravel()]
    if afloat:
        cases = [balanced(f.reshape(-1, 3), nodes).ravel() for f in cases]
        i, j, k = np.argwhere(solid)[0]                   # three corners of one voxel stop it
        for a, b, c in ((0, 0, 0), (1, 0, 0), (0, 1, 0)): # drifting; they carry no force
            fixed[np.ravel_multi_index((i + a, j + b, k + c), dims + 1)] = True
    if not cases:
        raise ValueError("Add at least one load")
    if not s.separate:
        cases = [sum(cases)]
    balance = None
    if s.balance and s.goal == 'STIFF':
        feet = [o for o in areas['FIXED'] if o.to_foot] or areas['FIXED']
        if not feet:
            raise ValueError("Balancing needs a foot: add a fixed area where the part stands")
        foot = np.concatenate([np.column_stack(np.unravel_index(np.flatnonzero(touching(o, cells) & active.ravel()), dims))
                               for o in feet])
        if not len(foot):
            raise ValueError("The foot does not touch the design space")
        foot = foot[:, :2]
        loads, voxel = [], s.density * h ** 3 / 1000      # grams in one voxel
        for o in areas['LOAD']:                           # weighed objects: their real weight, in place of
            if o.weight:                                  # the voxels that stand for them in the part
                loads.append((o.weight[0] / voxel, *((o.weight[1][:2] - origin[:2]) / h)))
                spot = np.column_stack(np.unravel_index(np.flatnonzero(touching(o, cells) & solid.ravel()), dims))[:, :2]
                if len(spot):
                    loads.append((-len(spot), *(spot.mean(0) + 0.5)))
        if s.balance_loads:                               # a downward push is a weight
            for o in areas['LOAD']:
                if not o.weight and o.to_push == 'DIRECTION' and o.to_force[2] < 0:
                    spot = np.column_stack(np.unravel_index(np.flatnonzero(touching(o, cells)), dims))[:, :2]
                    if len(spot):
                        grams = -o.to_force[2] / GRAVITY * 1000
                        loads.append((grams / voxel, *(spot.mean(0) + 0.5)))
        amount = s.amount * 1000 / h ** 3
        balance = Balance(active, solid, foot, loads, s.balance_strength)
        balance.check(amount)
    prob = Problem(active, solid, fixed, cases, s.use_gpu, s.conduct / 1000 if heat else 0, bed,
                   s.overhang)
    prob.places = [(o.name, np.flatnonzero(touching(o, cells))) for o in areas['LOAD'] + areas['FIXED']]
    if balance:
        prob.balance = balance
    if s.use_gpu and card:
        prob.use_card()
    return prob, origin, h, refill


# --------------------------------------------------- densities -> Blender mesh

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


def result_object():
    ob = in_scene(RESULT)
    if ob is None:
        ob = bpy.data.objects.new(RESULT, bpy.data.meshes.new(RESULT))
        ob.color = (0.8, 0.82, 0.85, 1)
        m = ob.modifiers.new("Smooth", 'SMOOTH')
        m.factor, m.iterations = 0.5, 6
    if not ob.users_collection:
        bpy.context.scene.collection.objects.link(ob)
    return ob


HISTORY = "TO History"


def history():
    """Earlier shapes of this scene, newest first."""
    col = next((c for c in bpy.context.scene.collection.children_recursive if same_name(c, HISTORY)), None)
    return sorted(col.objects, key=lambda o: -o.get("topo_number", 0)) if col else []


def show_past(ob=None):
    """Show one earlier shape in place of the part, or the part itself again."""
    for o in history():
        o.hide_set(o != ob)
    for name in (RESULT, BLOCKS):
        part = in_scene(name)
        if part:
            part.hide_set(ob is not None)


@on_main
def keep_old_shape():
    """Before a new run replaces the part, put a copy of it in the history collection."""
    part = in_scene(RESULT)
    show_past()
    if part is None or not len(part.data.polygons):
        return
    hidden, part.hide_viewport = part.hide_viewport, False    # hidden objects are not worked out
    for mod in part.modifiers:                            # parts from early versions cut their holes the slow way
        if (mod.type == 'BOOLEAN' and mod.solver == 'EXACT' and mod.collection and watertight(part.data)
                and all(o.type == 'MESH' and watertight(o.data) for o in mod.collection.all_objects)):
            mod.solver = 'MANIFOLD'
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    me = bpy.data.meshes.new_from_object(part.evaluated_get(deps), depsgraph=deps)   # with its holes cut
    part.hide_viewport = hidden
    col = next((c for c in bpy.context.scene.collection.children_recursive if same_name(c, HISTORY)), None)
    if col is None:
        col = bpy.data.collections.new(HISTORY)
        bpy.context.scene.collection.children.link(col)
    n = max((o.get("topo_number", 0) for o in col.objects), default=0) + 1
    old = bpy.data.objects.new(f"Shape {n}: {part.get('topo_note', 'not finished')}", me)
    me.name, old["topo_number"], old.color, old.hide_render = old.name, n, part.color, True
    old.matrix_world = part.matrix_world
    col.objects.link(old)
    bpy.context.view_layer.update()
    old.hide_set(True)
    if "topo_note" in part:
        del part["topo_note"]


class Paint:
    """Colours by stress: blue = none, green = half, red = the top 1% and above."""
    latest = None

    def __init__(self, prob, x, origin, h, scene, unit, way, quick=False):
        self.scene, self.way, self.prob, self.age = scene, way, weakref.ref(prob), 0
        weight = np.zeros(prob.shape)
        weight[prob.active] = np.where(x > 0.3, x ** 3, 0)
        stress = prob.stress(h)
        filled = stress[weight > 0.125]
        self.top = float(np.percentile(filled, 99)) if len(filled) else 0.0
        self.weight, self.total = (np.pad(v, 1).astype(np.float32) for v in (weight, weight * stress))
        self.origin, self.h = np.array(origin) / unit, h / unit     # it colours Blender meshes
        self.quick = None
        if quick:                                         # while it grows: one level between each 8 voxels
            w, t = self.weight, self.total
            for ax in range(3):
                a, b = (tuple(cut if i == ax else slice(None) for i in range(3)) for cut in (slice(None, -1), slice(1, None)))
                w, t = w[a] + w[b], t[a] + t[b]
            self.quick = (t / np.maximum(w, 1e-9) * (w > 1e-9)).ravel()

    def on(self, me):
        pts = np.empty(3 * len(me.vertices), np.float32)
        me.vertices.foreach_get("co", pts)
        at = (pts.reshape(-1, 3) - self.origin.astype(np.float32)) / np.float32(self.h) + np.float32(0.5)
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
        if self.quick is not None:                        # linear colours, one per point: Blender copies them as they are
            ramp[:, :3] = np.where(ramp[:, :3] <= 0.04045, ramp[:, :3] / 12.92, ((ramp[:, :3] + 0.055) / 1.055) ** 2.4)
        rgba = ramp[(level * 1023 + 0.5).astype(np.int32)]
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


def freeze_shapes():
    """Give the part its own copies of the areas it was made from. Moving an area later
    then costs nothing, and the part does not change until the next run."""
    ob = result_object()
    for title, how, roles in (("Add Exact Areas", 'UNION', ('LOAD', 'FIXED') + (('SOLID',) if bpy.context.scene.topo.goal == 'AIR' else ())),
                              ("Cut Keep Empty", 'DIFFERENCE', ('EMPTY',))):
        mod = ob.modifiers.get(title)
        col = mod and mod.collection
        if col is None or not col.name.startswith("Part: "):   # never empty one of your own collections
            col = bpy.data.collections.get("Part: " + title)
        if col is None or any(m.type == 'BOOLEAN' and m.collection == col
                              for o in bpy.data.objects if o != ob for m in o.modifiers):
            col = bpy.data.collections.new("Part: " + title)   # another scene's part has that one
        for o in list(col.objects):
            bpy.data.meshes.remove(o.data)                # removes the copy with it
        for o in [o for role in roles for o in role_objects(role)]:
            me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
            me.transform(o.matrix_world)
            me.materials.clear()
            bm = bmesh.new()
            bm.from_mesh(me)
            closed = bool(bm.faces) and all(e.is_manifold for e in bm.edges)
            if closed:
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
                bm.to_mesh(me)
                if Paint.latest and Paint.latest.scene == bpy.context.scene.name:
                    Paint.latest.on(me)
            bm.free()
            if closed:                                    # flat planes have no inside
                col.objects.link(bpy.data.objects.new("Part: " + o.name, me))
            else:
                bpy.data.meshes.remove(me)
        if mod is None:
            mod = ob.modifiers.new(title, 'BOOLEAN')
        mod.operation, mod.operand_type = how, 'COLLECTION'
        mod.solver = 'MANIFOLD' if watertight(ob.data) else 'EXACT'   # 50x faster if allowed
        mod.collection = col
        ob.modifiers.move(ob.modifiers.find(title), len(ob.modifiers) - 1)


def show_cuts(s, visible=True):
    """The joins and cuts are slow, so they are only on when no job is running."""
    ob = in_scene(RESULT)
    visible = visible and bool(ob and ob.get("topo_finished", True))
    for title, on in (("Add Exact Areas", s.exact), ("Cut Keep Empty", True)):
        mod = ob.modifiers.get(title) if ob else None
        if mod:
            mod.show_viewport = mod.show_render = bool(on and visible and mod.collection
                                                       and len(mod.collection.objects))


AREA_LOOK = "TO See-through "


def tint(ob, colour, name):
    """Stress view shows vertex colours, and there only a material can make an area see-through.
    It is set on the object, so the mesh keeps its own. False: it would hide what is behind it."""
    if ob.data.color_attributes:
        return False
    m = bpy.data.materials.get(AREA_LOOK + name) or bpy.data.materials.new(AREA_LOOK + name)
    if any(abs(a - b) > 1e-4 for a, b in zip(m.diffuse_color, colour)):
        m.diffuse_color = colour
    try:
        if not ob.material_slots:
            ob.data.materials.append(None)
        for slot in ob.material_slots:
            if slot.link == 'OBJECT' and slot.material and not slot.material.name.startswith(AREA_LOOK):
                return False                              # your own choice for this object
            if slot.material != m:
                slot.link, slot.material = 'OBJECT', m
    except (AttributeError, RuntimeError, TypeError):     # linked from another file: not ours to change
        return False
    return True


def show_areas(s):
    """Areas are see-through. Loads and fixed areas turn to wireframe while their exact shapes are
    on the part, or its stress colours are on show."""
    if s.id_data != bpy.context.scene:
        return
    stress, part = s.view == 'STRESS', in_scene(RESULT)
    for role in ('FIXED', 'LOAD', 'SOLID', 'EMPTY'):
        look = {'FIXED': 'LOAD', 'LOAD': 'FIXED'}.get(role, role) if goal_key(s) == 'HEAT' else role
        for o in role_objects(role):
            clear = tint(o, role_colour(s, role), ROLES[look][1])
            wire = stress and not clear
            if role in ('FIXED', 'LOAD'):
                wire = wire or s.exact or stress and part is not None
            elif not wire and "topo_wire" not in o:       # wireframe by your own choice stays
                continue
            else:
                o["topo_wire"] = 1
                if not wire:
                    del o["topo_wire"]
            if o.display_type != ('WIRE' if wire else 'TEXTURED'):
                o.display_type = 'WIRE' if wire else 'TEXTURED'


def exact_changed(s, context):
    show_areas(s)
    ob = in_scene(RESULT)
    if ob and "Add Exact Areas" not in ob.modifiers and not TOPO_OT_run.busy:
        freeze_shapes()
    show_cuts(s, not TOPO_OT_run.busy)


def show_result(prob, x, origin, h, holes, final):
    """Turn the voxel densities into a surface. Returns the names of areas left hanging."""
    grid = np.zeros(prob.shape, np.float32)
    grid[prob.active] = x
    loose = []
    if final:                                             # drop floating crumbs
        seed = np.zeros(prob.shape, bool)
        seed[prob.active] = prob.solid
        spots = {n: c[seed.ravel()[c]] for n, c in prob.places}
        first = np.zeros_like(seed)
        first.ravel()[next((c for c in spots.values() if len(c)), np.flatnonzero(seed))[:1]] = True
        body = connected(grid >= 0.5, first, diagonal=True).ravel()
        loose = [n for n, c in spots.items() if len(c) and not body[c].any()]
        grid[(grid >= 0.5) & ~connected(grid >= 0.5, seed, diagonal=getattr(prob, "printer", None) is not None)] = 0
    # Fill screw holes from their surroundings; the Boolean modifier then cuts them cleanly.
    wide = np.pad(grid, 1)
    todo = np.flatnonzero(np.pad(holes, 1))
    flat, known = wide.ravel(), np.pad(prob.active, 1).ravel() if len(todo) else None
    step = np.array([wide.shape[1] * wide.shape[2], wide.shape[2], 1])
    beside = np.concatenate([step, -step])
    while len(todo):
        near = todo[:, None] + beside
        k = known[near]
        n = k.sum(1)
        if not n.any():
            break
        flat[todo[n > 0]] = ((flat[near] * k).sum(1)[n > 0]) / n[n > 0]
        known[todo[n > 0]] = True
        todo = todo[n == 0]
    vdb = openvdb.FloatGrid()
    vdb.copyFromArray(wide)
    pts, quads = vdb.convertToQuads(0.5)
    pts = (np.asarray(pts, float) - 0.5) * h + origin
    quads = np.asarray(quads)
    if len(quads):                                        # make normals point outwards
        if show_result.flip is None:                      # always the same way, so look once
            a, b, c, d = (pts[quads[:, i]] for i in range(4))
            show_result.flip = np.einsum('ij,ij->', a, np.cross(b - a, c - a) + np.cross(c - a, d - a)) < 0
        if show_result.flip:
            quads = quads[:, ::-1]
    view, live, scene, k, way = on_main(lambda: (bpy.context.scene.topo.view, TOPO_OT_run.busy, bpy.context.scene.name,
                                                 unit(), goal_key(bpy.context.scene.topo)))()
    if prob.stress is None:                               # airflow: nothing to colour
        Paint.latest, view = None, 'SMOOTH' if view == 'STRESS' else view
    elif final or (view == 'STRESS' and (not live or isinstance(threading.current_thread(), Job))):
        old = Paint.latest
        if final or not (old and old.prob() is prob and old.age < 4):
            Paint.latest = Paint(prob, x, origin, h, scene, k, way, not final)   # reading it from the card is slow
        else:
            old.age += 1
    mark_balance(prob, x, origin, h)
    place_surface(pts, quads, final, Paint.latest if final or view == 'STRESS' else None)
    if view == 'VOXELS':
        full = np.zeros(prob.shape, bool)
        full[prob.active] = x >= 0.5
        show_view(block_faces(full, [*origin, h]))
    return loose


show_result.flip = None


@on_main
def mark_balance(prob, x, origin, h):
    """Note where the centre of mass is, for the line in the 3D view."""
    ob, b = result_object(), getattr(prob, "balance", None)
    if b:
        body = (x >= 0.5).astype(np.float32)
        full = np.zeros(prob.shape, np.float32)
        full[prob.active] = body
        up = float(full.sum((0, 1)) @ (np.arange(prob.shape[2]) + 0.5) / max(full.sum(), 1))
        ob["topo_middle"] = [float(v) / unit() for v in (*(b.middle(body) * h + origin[:2]), up * h + origin[2], origin[2])]
        ob["topo_lean"] = [*map(float, (*b.kept, *b.lean, *b.pull))]
        ob["topo_balanced"] = bool(np.linalg.norm(b.outside(body)) * h < 0.01)
    elif "topo_middle" in ob:
        del ob["topo_middle"]


@on_main
def place_surface(pts, quads, final, paint):
    ob = result_object()
    ob.matrix_world.identity()
    me = ob.data
    me.clear_geometry()
    fill_mesh(me, pts / unit(), quads)
    me.shade_smooth()
    me.update()
    if paint:
        paint.on(me)
        ob["topo_stress"], ob["topo_way"] = paint.top, paint.way
    elif "Stress" in me.color_attributes:
        me.color_attributes.remove(me.color_attributes["Stress"])
    ob["topo_finished"] = final
    if final:
        freeze_shapes()
    show_cuts(bpy.context.scene.topo, final)
    show_areas(bpy.context.scene.topo)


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


@on_main
def show_view(blocks=None):
    """Voxel view: a stand-in object made of blocks, with the real part hidden behind it."""
    part, old = in_scene(RESULT), in_scene(BLOCKS)
    want = bool(part) and "topo_density" in part and bpy.context.scene.topo.view == 'VOXELS'
    if want:
        if blocks is None:
            grid, place, _ = recall()
            blocks = block_faces(grid >= 0.5, place)
        if old is None:
            old = bpy.data.objects.new(BLOCKS, bpy.data.meshes.new(BLOCKS))
            old.color, old.hide_render = part.color, True
            bpy.context.scene.collection.objects.link(old)
        old.data.clear_geometry()
        fill_mesh(old.data, blocks[0] / unit(), blocks[1])
        old.data.shade_flat()                             # sharp blocks; the real part stays smooth
        old.data.update()
    elif old:
        bpy.data.meshes.remove(old.data)                  # removes the object with it
    if part and part.hide_viewport != want and (want or old):
        part.hide_viewport = want


def remember(prob, x, origin, h, steps):
    """Keep the densities on the part (saved in the .blend) so it can be continued."""
    grid = np.zeros(prob.shape, np.float32)
    grid[prob.active] = x
    packed = base64.b64encode(zlib.compress(grid.tobytes(), 1)).decode()

    @on_main
    def store():
        ob = result_object()
        ob["topo_density"], ob["topo_steps"] = packed, steps
        ob["topo_shape"], ob["topo_place"] = list(prob.shape), [*map(float, origin), h]
    store()


def carry_over(grid, place, prob, origin, h):
    """Read an earlier shape (its densities, and [x, y, z, voxel size]) onto prob's voxels."""
    total, inside = np.pad(grid.astype(np.float32), 1, mode='edge'), np.ones(prob.shape, bool)
    for ax in range(3):
        at = ((np.arange(prob.shape[ax]) + 0.5) * h + origin[ax] - place[ax]) / place[3] + 0.5
        shape = [-1 if a == ax else 1 for a in range(3)]
        inside &= ((at > -0.01) & (at < grid.shape[ax] + 1.01)).reshape(shape)
        i = np.clip(np.floor(at).astype(int), 0, grid.shape[ax])
        part = np.clip(at - i, 0, 1).reshape(shape).astype(np.float32)
        total = total.take(i, ax) * (1 - part) + total.take(i + 1, ax) * part
    return np.maximum(np.where(inside, total, 0)[prob.active], 1e-3)


@on_main
def recall():
    """The shape kept on the part: densities, place, steps done."""
    ob = in_scene(RESULT)
    if ob is None or "topo_density" not in ob:
        raise ValueError("Nothing to continue yet: press Optimize first")
    grid = np.frombuffer(zlib.decompress(base64.b64decode(ob["topo_density"])), np.float32)
    return grid.reshape(tuple(ob["topo_shape"])), list(ob["topo_place"]), ob["topo_steps"]


def progress(part):
    """How far the job is, from 0 to 1."""
    job = threading.current_thread()
    if isinstance(job, Job):
        job.progress = min(1.0, max(job.progress, part))


@on_main
def say(text):
    bpy.context.scene.topo.status = text


@on_main
def finished_volume():
    """The real, smoothed and cut part, in cm3."""
    ob = result_object()
    hidden, ob.hide_viewport = ob.hide_viewport, False    # hidden objects are not worked out
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    size = solid_volume(ev.to_mesh()) * unit() ** 3 / 1000
    ev.to_mesh_clear()
    ob.hide_viewport = hidden
    return size


@on_main
def learn_pace(s, prob, seconds):
    pace = seconds / step_seconds(s, len(prob.solid))
    if prob.gpu:
        bpy.context.scene.topo.speed_gpu = pace
    else:
        bpy.context.scene.topo.speed_cpu = pace


def step_seconds(s, voxels):
    """Typical time per step, before correcting for how fast this computer really is."""
    solves = max(1, len(role_objects('LOAD'))) if s.separate else 1
    part = 0.65 if s.coarse and voxels >= 60_000 else 1.0 # big voxels do the first steps
    return (3 if s.goal == 'HEAT' else 1) * part * ((0.05 + 4e-7 * voxels * solves) if s.use_gpu else (0.15 + 5e-5 * voxels * solves))


def forecast(s):
    """(voxels in the design space, voxels in its bounding grid, seconds for Max steps)"""
    design = role_objects('DESIGN')
    if not design:
        return 0, 0, 0
    h = sizes(s)[0]
    pts = np.array([world(o) @ Vector(c) for o in design for c in o.bound_box])
    grid = int(np.maximum(1, np.round((pts.max(0) - pts.min(0)) / h)).prod())
    if s.goal == 'AIR':
        dims = np.maximum(1, np.round((pts.max(0) - pts.min(0)) / h)).astype(int)
        way = np.array(s.wind) / max(np.linalg.norm(s.wind), 1e-9)
        across = (np.dot(np.abs(way), dims) + 0.5 * dims.max()) / Wind.SPEED
        moments = across * (3.2 + (min(s.iterations, 25) * 1.6 + 2.5) / 16)
        return grid, grid, float(np.prod(np.array(tunnel(dims, way)[1], float)) * moments / 1.2e9 + 0.15 * min(s.iterations, 25))
    count = min(grid, round(sum(solid_volume(o.data, world(o)) for o in design) / h ** 3))
    pace = getattr(s, "speed_gpu" if s.use_gpu else "speed_cpu", 1)
    return count, grid, step_seconds(s, count) * pace * s.iterations + 1 + 5e-6 * count


def plan_levels(s):
    """[(voxel size, steps, extra material)]. Big jobs find the shape with voxels twice the
    size and extra material, then only refine it at full detail."""
    grid = forecast_grid(s)
    check_size(s, grid)                                   # before the big-voxel stage, not after
    if not s.coarse or grid < 60_000 or s.iterations < 10:
        return [(s.voxel, s.iterations, 0.0)]
    first = round(0.4 * s.iterations)
    return [(2 * s.voxel, first, 1.0), (s.voxel, s.iterations - first, 0.5)]


@on_main
def forecast_grid(s):
    return forecast(s)[1]


def run(scene, more=0):
    """Generator that runs the whole job, yielding after each step.
    more = 0 starts from scratch; more = N continues the current part N steps;
    more = -1 only finishes it."""
    s = types.SimpleNamespace(**{k: getattr(scene.topo, k) for k in
        ("voxel", "amount", "min_radius", "iterations", "separate", "use_gpu", "density", "coarse", "goal", "heat", "heat_way",
         "conduct", "balance", "balance_loads", "balance_strength", "printable", "overhang")}, wind=tuple(scene.topo.wind))
    s.voxel, s.amount, s.min_radius = on_main(sizes)(scene.topo)
    s.limit = on_main(voxel_limit)(s, True)               # once: the run itself uses memory
    return timed(work_air(s, more) if s.goal == 'AIR' else finish_saved(s) if more < 0 else work(s, more), more)


def timed(steps, more):
    """Run the job, and note on the part how long it took to make, improvements included."""
    began = time.time()
    before = on_main(lambda: (in_scene(RESULT) or {}).get("topo_seconds", 0))() if more else 0
    yield from steps
    total = before + time.time() - began
    on_main(lambda: result_object().__setitem__("topo_seconds", total))()


def work_air(s, more):
    job = threading.current_thread()
    if not s.use_gpu:
        raise ValueError("Airflow needs the graphics card: tick Use graphics card")
    if np.linalg.norm(s.wind) < 1e-6:
        raise ValueError("Set a wind direction")
    check_size(s, forecast_grid(s))
    say("Setting up")
    saved, read = recall() if more else None, read_areas(s)
    prob, origin, h, holes = build_problem(s, read)
    x, done = (carry_over(saved[0], saved[1], prob, origin, h), saved[2]) if more else (None, 0)
    drag, bare, stopped, first = None, None, False, True
    if more >= 0:
        start = on_main(lambda: list(result_object().get("topo_air", ())))() if more else None
        if not more:
            keep_old_shape()
        steps = shape_air(s, prob, start, more or s.iterations, read)
        while True:
            try:
                settings, new, drag, bare = next(steps)
            except StopIteration:
                break
            except StopNow:
                if drag is None:
                    raise
                stopped = True
                break
            done += 1
            if new is not None:
                x = new
                if isinstance(job, Job):
                    job.latest = prob, x, origin, h, holes
                if first or on_main(lambda: bpy.context.scene.topo.live)():
                    show_result(prob, x, origin, h, holes, False)
                first = False
            progress(0.95 * done / (done + max(1, 12 - 0.5 * done)))   # it stops when nothing helps: usually 20 to 30
            say(f"Try {done}. Best so far: drag {drag / bare - 1:+.0%} against the bare object")
            yield
        done -= not stopped                               # the last one was only a measurement
        remember(prob, x, origin, h, done)
        on_main(lambda: result_object().__setitem__("topo_air", settings.tolist()))()
    word = f"{'Stopped' if stopped else 'Done'}, {done} tries"
    result = "" if drag is None else (f". Drag {drag / bare - 1:+.0%} against the bare object"
                                      f" (drag area {bare / 100:.3g} to {drag / 100:.3g} cm2)")
    if more < 0 or on_main(lambda: bpy.context.scene.topo.auto_finish)():
        if isinstance(job, Job):
            job.finishing = True
        show_result(prob, x, origin, h, holes, True)
        size = finished_volume()
        word += f". Finished part: {cm3(size)}, {grams(size * s.density)} with the object"
        short = f", drag {drag / bare - 1:+.0%}" if drag is not None else ""
        on_main(lambda: result_object().__setitem__("topo_note", grams(size * s.density) + short))()
    else:
        result += ". Not finished yet: run more tries or press Finish part"
    say(word + result)
    yield


def work(s, more):
    job = threading.current_thread()
    if more:
        grid, place, before = recall()
        plan = [(s.voxel, more, 0.0)]
    else:
        plan, before = plan_levels(s), 0
    end, it, stopped, x = before + sum(p[1] for p in plan), 0, False, None
    began, done, read, ahead, rough, kept = time.time(), before, None, None, None, False
    if len(plan) > 1:                                     # prepare the small voxels meanwhile
        read = read_areas(types.SimpleNamespace(**{**vars(s), "voxel": plan[0][0]}))
        fine = types.SimpleNamespace(**{**vars(s), "voxel": plan[1][0]})
    for level, (h, count, extra) in enumerate(plan):
        final = level == len(plan) - 1
        size = "" if len(plan) == 1 else f", {h:.3g} mm voxels"
        say(f"Setting up{size}" if level == 0 else f"Step {done} of {end}. Refining the voxels")
        try:
            if ahead:
                new = ahead.result()
                if s.use_gpu:
                    new[0].use_card()
            else:
                new = build_problem(types.SimpleNamespace(**{**vars(s), "voxel": h}), read)
        except ValueError:
            if final:
                raise
            end -= count                                  # too coarse for a small area: skip
            read = None
            continue
        except StopNow:
            if x is None:
                raise
            stopped = True
            break
        if not final:
            ahead, rough = BUILDER.submit(build_problem, fine, read, False), (new[0], h)
        old = x is not None and (prob.shape, prob.active, x, [*origin, new_h])
        if old and prob.balance and new[0].balance:       # keep leaning the same way
            new[0].balance.kept, new[0].balance.lean = prob.balance.kept, prob.balance.lean
            new[0].balance.pull = prob.balance.pull
        prob, origin, new_h, holes = new
        lean = on_main(lambda: result_object().get("topo_lean"))() if more and prob.balance else None
        if lean:                                          # carry on leaning as before
            b, v = prob.balance, np.array(lean[:])
            b.kept, b.lean, b.pull = v[:2], v[2:4], v[4:]
        if final and rough and s.use_gpu:                           # to measure the full block with, later
            rough[0].full_inverse = HELPER.submit(rough[0].coarse_inverse, np.ones(len(rough[0].solid)))
        if old:
            grid, place = np.zeros(old[0]), old[3]
            grid[old[1]] = old[2]
        start = carry_over(grid, place, prob, origin, h) if more or old else None
        steps = optimize(prob, s.amount * 1000 / h ** 3, max(1.01, s.min_radius / h), count, start, extra, 1.5 if old else 3.0)
        x = start
        while True:
            try:
                it, x, change = next(steps)
            except StopIteration:
                break
            except StopNow:
                if x is None:
                    raise
                stopped = True
                break
            done += 1
            if not more and not kept:                     # there is something new to put in its place
                keep_old_shape()
                kept = True
            if isinstance(job, Job):
                job.latest = prob, x, origin, h, holes
            if on_main(lambda: bpy.context.scene.topo.live)():
                show_result(prob, x, origin, h, holes, False)
            if done % 5 == 0:
                remember(prob, x, origin, h, done)
            progress(0.95 * (done - before) / max(1, end - before))
            say(f"Step {done} of up to {end}{size}")
            yield
        if stopped:
            break
        end -= count - it                                 # settled early
    h, it = new_h, done
    remember(prob, x, origin, h, done)
    if not stopped and not more and it >= 5:              # learn this computer's speed
        learn_pace(s, prob, (time.time() - began) / it)
    word = "Stopped" if stopped else "Done"
    if on_main(lambda: bpy.context.scene.topo.auto_finish)():
        finish(s, prob, x, origin, new_h, holes, f"{word}, {done} steps", rough)
    else:
        show_result(prob, x, origin, new_h, holes, False)
        say(f"{word}, {done} steps. Not finished yet: run more steps or press Finish part")


def finish(s, prob, x, origin, h, holes, word, rough=None):
    """Drop crumbs, cut the holes cleanly, and measure the part."""
    job = threading.current_thread()
    if isinstance(job, Job):
        job.finishing = True
    progress(0.97)
    say(f"{word}. Finishing the part...")
    note = ""
    if prob.printer:
        x, added, stuck = prob.printer.finish(x, prob.solid)
        note = (f". Prints without supports" + (f" ({added * h ** 3 / 1000:.1f} cm3 added to hold solid areas)" if added * h ** 3 >= 50 else "")
                if not stuck else ". STILL NEEDS SUPPORTS: some solid areas cannot be reached "
                f"at {prob.printer.degrees:.0f} degrees from the bed. "
                "Move them closer above the foot, or give more room below them")
    bend = prob.compliance(x, 0.1)
    loose = show_result(prob, x, origin, h, holes, True)
    size = finished_volume()
    text = f"{word}. Finished part: {cm3(size)}, {grams(size * s.density)} with solid areas"
    if rough:                                             # a full block needs no fine detail
        full = rough[0].compliance(None, 0.1) * h / rough[1]
    else:
        full = prob.compliance(None, 0.1)
    if prob.conduct:                                      # heat times temperature, over heat
        warm = bend / sum(f.sum() for f in prob.forces) / (prob.conduct * h)
        ends = (("The heat sources are" if len(on_main(role_objects)('LOAD')) else "The part is") + " on average {} degrees warmer than the cold side"
                if s.heat_way == 'DRAIN' else ("The cool spots are" if len(on_main(role_objects)('LOAD')) else "The part is")
                + " on average {} degrees cooler than the hot part")
        result = ends.format(f"{warm:.3g}") + f" (a solid block: {warm * full / bend:.3g})"
    else:
        result = f"{full / bend:.0%} as stiff as a solid block"
        if prob.balance:
            off = np.linalg.norm(prob.balance.outside((x >= 0.5).astype(np.float32))) * h
            result += (". Balanced: the centre of mass is above the foot" if off < 0.01 else
                       f". NOT BALANCED: the centre of mass is {off:.1f} mm outside the foot. Raise Balance strength "
                       "or Max steps, or give more room on the light side")
    short = f"{warm:.3g} degrees" if prob.conduct else f"{full / bend:.0%} stiff"
    on_main(lambda: result_object().__setitem__("topo_note", f"{grams(size * s.density)}, {short}"))()
    say(f"{text}. {result}{note}" + (
        f". NOT ATTACHED: {', '.join(loose)}. Raise Material, or remove what you do not need" if loose else ""))


def finish_saved(s):
    """Finish the shape kept on the part, as it is."""
    grid, place, steps = recall()
    say("Getting ready to finish the part")
    prob, origin, h, holes = build_problem(types.SimpleNamespace(**{**vars(s), "voxel": place[3]}))
    finish(s, prob, carry_over(grid, place, prob, origin, h), origin, h, holes, f"Done, {steps} steps")
    yield


# ------------------------------------------------------------------ interface

def view_changed(s, context):
    if s.id_data != bpy.context.scene:                    # another scene: it is put right when you go there
        return
    show_view()
    show_areas(s)
    for screen in bpy.data.screens:
        for space in (a.spaces.active for a in screen.areas if a.type == 'VIEW_3D'):
            space.shading.color_type = 'VERTEX' if s.view == 'STRESS' else 'OBJECT'


def fit_view(s):
    """Airflow has no stress to show, so it uses the smooth view."""
    if s.goal == 'AIR' and s.view == 'STRESS':
        s.was_stress, s.view = True, 'SMOOTH'
    elif s.goal != 'AIR' and s.was_stress:
        s.was_stress = False
        if s.view == 'SMOOTH':
            s.view = 'STRESS'


def goal_changed(s, context):
    if s.id_data != bpy.context.scene:                    # another scene, set from a script
        return
    for role in ('FIXED', 'LOAD'):                        # hot is red and cold is blue
        for o in role_objects(role):
            o.color = role_colour(s, role)
    fit_view(s)
    show_areas(s)
    update_clearances(s)
    redraw_views()


def match_shading(setup=False):
    """After switching scenes: show stress colours only where the Stress view is on. Scenes without
    a part or areas are left alone. With setup, also change the look a new file starts with."""
    for w in bpy.context.window_manager.windows:
        with bpy.context.temp_override(window=w, scene=w.scene):
            if not in_scene(RESULT) and not any(role_objects(r) for r in ROLES):
                continue
            show_areas(w.scene.topo)
        want = 'VERTEX' if w.scene.topo.view == 'STRESS' else 'OBJECT'
        for space in (a.spaces.active for a in w.screen.areas if a.type == 'VIEW_3D'):
            if space.shading.color_type != want and space.shading.color_type in ('VERTEX', 'OBJECT', 'MATERIAL')[:3 if setup else 2]:
                space.shading.color_type = want


def redraw_views():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == 'VIEW_3D':
                a.tag_redraw()


def auto_changed(s, context):
    """Switched off: carry on from the sizes that were chosen."""
    found = not s.auto and auto_sizes(s)
    if found:
        s.voxel, s.amount, s.min_radius = found
    redraw_views()


class TopoSettings(bpy.types.PropertyGroup):
    auto: BoolProperty(name="Choose sizes for me", default=True, update=auto_changed,
        description="Pick the voxel size, strut radius and amount of material to suit the design space, "
                    "however big it is. Untick to set them yourself")
    detail: EnumProperty(name="Detail", default='NORMAL', items=[
        ('DRAFT', "Draft", "A quick look: 50,000 voxels"),
        ('NORMAL', "Normal", "Good for most parts: 200,000 voxels"),
        ('FINE', "Fine", "Smoother, with finer detail, but slower: 1 million voxels")])
    fill: FloatProperty(name="Material", default=15, min=0.1, max=90, precision=2, step=10, subtype='PERCENTAGE',
        update=lambda self, context: redraw_views(),
        description="Material to spend on the struts, as a share of the design space. Fixed, load and Keep "
                    "solid areas come on top. Lower is lighter, higher is stiffer.")
    goal: EnumProperty(name="Goal", default='STIFF', update=lambda self, context: goal_changed(self, context), items=[
        ('STIFF', "Strong", "Carry the loads with as little bending as possible"),
        ('HEAT', "Heat", "Carry heat away through tree-like branches"),
        ('AIR', "Airflow", "Cover an object with a shape that slips through the air more easily")])
    balance: BoolProperty(name="Balance over the foot", default=False,
        description="Place the material so that the part's centre of mass is straight above the foot, so it "
                    "stands by itself. The foot is every fixed area, unless you mark some of them")
    balance_loads: BoolProperty(name="Count the loads' weight too", default=False,
        description="Treat downward forces as weights resting on the part, so it also balances while loaded. "
                    "Heavy loads far from the foot may be impossible to balance")
    printable: BoolProperty(name="Printable without supports", default=False,
        description="Only shapes a 3D printer can build upwards (Z) with nothing in the air: no overhang is "
                    "flatter than the steepness you set. With balancing on, the bed touches only the foot. Costs some stiffness")
    overhang: FloatProperty(name="Min. steepness", default=math.radians(45), min=math.radians(30),
        max=math.radians(80), subtype='ANGLE', precision=0, step=100,
        description="The flattest overhang your printer can manage, measured from the bed: 90 is straight up. Lower "
                    "gives the shape more freedom, higher prints more safely. Most printers manage 45")
    balance_strength: FloatProperty(name="Balance strength", default=0.5, min=0, max=1, subtype='FACTOR',
        description="How strongly the body may swell towards the light side, and how close to the middle of the foot the centre "
                    "of mass must be. Higher grows further out and stands more safely, but costs stiffness. "
                    "0 only shifts the material that is there, without growing extra weight")
    heat_way: EnumProperty(name="Heat goes", default='SPREAD', update=lambda self, context: goal_changed(self, context), items=[
        ('SPREAD', "Away from a hot part", "Like a chip cooler: the heat starts at the hot part and spreads out through the branches"),
        ('DRAIN', "To a cold side", "Like parts bolted to a cold plate: heat from the sources, or from everywhere, runs to the cold side")])
    heat: FloatProperty(name="Heat (W)", default=10, min=0.001, soft_max=1000,
        description="How much heat has to be carried. A laptop chip makes about 15 W, a desktop chip about 100 W. "
                    "It changes the temperatures, not the shape")
    show_force: BoolProperty(name="Force and wind arrows", default=True, update=lambda self, context: redraw_views(),
        description="Red arrows show which way each load pushes. In Airflow, blue arrows show the wind")
    show_material: BoolProperty(name="Material cube", default=False, update=lambda self, context: redraw_views(),
        description="A green cube holding exactly as much material as the part may use, to compare sizes")
    conduct: FloatProperty(name="Conductivity (W/mK)", default=200, min=0.01, soft_max=400,
        description="How well the material carries heat. Aluminium 200, copper 390, steel 45, PLA 0.13")
    wind: FloatVectorProperty(name="Wind", default=(1, 0, 0), size=3, update=lambda self, context: redraw_views(),
        description="The way the air moves, in world X, Y, Z. Only the direction counts")
    voxel: FloatProperty(name="Voxel size (mm)", default=4, min=0.02, soft_max=20,
        description="Smaller = finer detail. Halving it makes 8x the voxels")
    amount: FloatProperty(name="Material (cm3)", default=150, min=0.001, soft_max=10000, precision=2,
        update=lambda self, context: redraw_views(),
        description="Material to spend on the struts. Fixed, load and Keep solid areas come on top")
    density: FloatProperty(name="Density (g/cm3)", default=1.24, min=0.01, soft_max=20,
        description="How heavy your material is. Only used to show grams. PLA 1.24, PETG 1.27, ABS 1.04, aluminium 2.7, steel 7.85")
    min_radius: FloatProperty(name="Strut radius (mm)", default=6, min=0.1, soft_max=50,
        description="How thick the branches are. Larger = fewer, thicker struts. Keep it at 1.5x the voxel size or more")
    iterations: IntProperty(name="Max steps", default=60, min=1, max=500)
    separate: BoolProperty(name="Loads act one at a time", default=False,
        description="On: the part must resist each load on its own. Off: all push at once")
    more: IntProperty(name="Steps", default=20, min=1, max=500,
        description="How many extra steps to run from the current shape")
    fit_shape: EnumProperty(name="Fit shape", default='BOX', items=[
        ('BOX', "Box", "Smallest upright box around the loads and fixed areas"),
        ('HULL', "Convex hull", "Shrink-wrap around them: fewer voxels, but less room for deep struts")])
    margin: FloatProperty(name="Margin (mm)", default=0, min=0, soft_max=100,
        description="Extra space on every side when fitting the design space, wall side included")
    exact: BoolProperty(name="Keep exact loads and fixed", default=False,
        update=exact_changed,
        description="Join the original load and fixed shapes onto the part, so thin ones "
                    "survive big voxels. Flat planes have no thickness to add")
    use_gpu: BoolProperty(name="Use graphics card", default=True,
        description="Much faster. The processor is only used when this is unticked")
    coarse: BoolProperty(name="Start with bigger voxels", default=True,
        description="Find the shape with double-size voxels and extra material, then refine it. "
                    "Much faster. Off: full detail from the first step")
    view: EnumProperty(name="View", default='STRESS', update=view_changed, items=[
        ('SMOOTH', "Smoothed", "The real part, with its smooth surface"),
        ('VOXELS', "Voxels", "The raw blocks the solver works with. The real part is only hidden"),
        ('STRESS', "Stress", "The real part, coloured by stress: blue = none, red = most. Solid view only")])
    was_stress: BoolProperty()                             # airflow has no stress to show: go back to it after
    auto_finish: BoolProperty(name="Automatically finish part after run", default=True,
        description="Off: a run ends with its last step, so you can keep iterating. Press "
                    "Finish part when you like the shape")
    live: BoolProperty(name="Update shape every step", default=True,
        description="Off: the part only changes when the run ends or you press Update shape")
    speed_gpu: FloatProperty(default=1)                    # measured / typical step time
    speed_cpu: FloatProperty(default=1)
    status: StringProperty(default="Ready")


def give_role(ob, role):
    col, scene = role_collection(role, True), bpy.context.scene
    for c in list(ob.users_collection):
        c.objects.unlink(ob)
    col.objects.link(ob)
    ob.color, ob.hide_render = role_colour(scene.topo, role), True
    ob.display_type = 'WIRE' if role == 'DESIGN' else 'TEXTURED'
    show_areas(scene.topo)
    if not scene.topo.is_property_set("auto"):            # now saved, so this is a new-style scene
        scene.topo.auto, scene.topo.heat_way = scene.topo.auto, scene.topo.heat_way


def roomy():
    """In a file measured in metres, new things are as big as the cube it starts with."""
    return unit() >= 100


def new_shape(name, role, lo, hi, shape='BOX', path=(), thick=0):
    """A box, a ball, or a cylinder along X, Y or Z, between two corners given in Blender units.
    With a path of (x, z) points: a bent strip that thick, as wide as the corners are apart along Y."""
    lo, hi = Vector(lo), Vector(hi)
    me, bm = bpy.data.meshes.new(name), bmesh.new()
    if path:
        line = [Vector((x, 0, z)) for x, z in path]
        rows = []
        for i, p in enumerate(line):
            way = (line[min(i + 1, len(line) - 1)] - line[max(i - 1, 0)]).normalized()
            out = Vector((-way.z, 0, way.x)) * thick / 2
            rows.append([bm.verts.new(q) for q in (p - out + Vector((0, lo.y, 0)), p + out + Vector((0, lo.y, 0)),
                                                   p + out + Vector((0, hi.y, 0)), p - out + Vector((0, hi.y, 0)))])
        for a, b in zip(rows, rows[1:]):
            for i in range(4):
                bm.faces.new((a[i], a[(i + 1) % 4], b[(i + 1) % 4], b[i]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        lo = hi = Vector()
    elif shape == 'BALL':
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=0.5)
    elif shape in "XYZ":
        turn = Matrix.Rotation(math.pi / 2, 4, {'X': 'Y', 'Y': 'X', 'Z': 'Z'}[shape])
        bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=0.5, radius2=0.5, depth=1, matrix=turn)
    else:
        bmesh.ops.create_cube(bm, size=1)
    if not path:
        bmesh.ops.scale(bm, vec=hi - lo, verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = (lo + hi) / 2
    bpy.context.scene.collection.objects.link(ob)
    give_role(ob, role)
    return ob


def pick(context, ob):
    for o in context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    context.view_layer.objects.active = ob


def clear_the_view(context, show):
    """Hide the cube every new file starts with (it would swallow the part), and look at the design."""
    cube = context.scene.objects.get("Cube")
    if (cube and cube.type == 'MESH' and len(cube.data.vertices) == 8 and cube.matrix_world == Matrix()
            and max(abs(d - 2) for d in cube.dimensions) < 1e-5 and not cube.modifiers
            and not any(cube in role_objects(r) for r in ROLES)):
        cube.hide_set(True)
    context.view_layer.update()
    active = context.view_layer.objects.active
    pick(context, show)
    for area in context.screen.areas if context.screen and not bpy.app.background else ():
        if area.type == 'VIEW_3D':
            view = area.spaces.active.region_3d
            pts = np.array([show.matrix_world @ Vector(c) for c in show.bound_box])
            view.view_perspective = 'PERSP'
            view.view_location = Vector((pts.min(0) + pts.max(0)) / 2)
            view.view_distance = 3.2 * float(np.ptp(pts, axis=0).max())
    if active and active.visible_get():
        pick(context, active)


class TOPO_OT_area(bpy.types.Operator):
    """Mark an area"""
    bl_idname, bl_label = "topo.area", "Set Area"
    bl_options = {'REGISTER', 'UNDO'}
    role: EnumProperty(items=[(k, v[1], "") for k, v in ROLES.items()])
    selected: BoolProperty()

    @classmethod
    def description(cls, context, props):
        s = context.scene.topo
        word = role_word(s, props.role) or ROLES[props.role][1]
        return (f"Use the objects you have selected as: {word}" if props.selected else
                f"Add a box as: {word}. Move and scale it into place. It appears at the 3D cursor if you moved that"
                ) + f".\n{role_help(s, props.role)}"

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        label = role_word(context.scene.topo, self.role) or ROLES[self.role][1]
        if self.selected:
            objs = [o for o in context.selected_objects if o.type == 'MESH' and not same_name(o, RESULT)]
            if not objs:
                self.report({'WARNING'}, "Select a mesh object first")
                return {'CANCELLED'}
            for o in objs:
                give_role(o, self.role)
        else:
            design, at = role_objects('DESIGN'), context.scene.cursor.location.copy()
            if self.role == 'DESIGN' or not design:
                half = Vector((1, 1, 1)) * (0.02 if roomy() else 1 / unit()) * (50 if self.role == 'DESIGN' else 10)
            else:
                pts = np.array([o.matrix_world @ Vector(c) for o in design for c in o.bound_box])
                lo, hi = Vector(pts.min(0)), Vector(pts.max(0))
                side = max(hi - lo) * 0.15
                half = Vector((side, side, side)) / 2
                if self.role in ('FIXED', 'LOAD'):        # a pad on the floor, or on the top
                    half.z = min(half.z / 2, (hi.z - lo.z) / 4)
                if at.length < 1e-9:
                    # Somewhere useful: the middle first, then towards the corners.
                    x, y = ((0, 0), (1, 1), (-1, -1), (1, -1), (-1, 1))[len(role_objects(self.role)) % 5]
                    at, room = (lo + hi) / 2, (hi - lo) / 2 - half
                    at.x, at.y = at.x + x * 0.9 * max(room.x, 0), at.y + y * 0.9 * max(room.y, 0)
                    if self.role in ('FIXED', 'LOAD'):
                        at.z = lo.z + half.z if self.role == 'FIXED' else hi.z - half.z
            ob = new_shape(label, self.role, at - half, at + half)
            pick(context, ob)
            if self.role == 'DESIGN' and not design:
                clear_the_view(context, ob)
        context.view_layer.update()
        match_shading(True)                               # so each kind of area shows its colour
        return {'FINISHED'}


def ring_of_feet(n, far, size, high):
    at = [(far * math.cos(a), far * math.sin(a)) for a in (math.pi / 2 + i * 2 * math.pi / n for i in range(n))]
    return [('FIXED', f"Foot {i + 1}", (x - size, y - size, 0), (x + size, y + size, high), {'shape': 'Z'}) for i, (x, y) in enumerate(at)]


def arc(x, z, r, start, end, n=16):
    turn = [math.radians(start + (end - start) * i / n) for i in range(n + 1)]
    return [(x + r * math.cos(a), z + r * math.sin(a)) for a in turn]


# goal: {key: (name, tip, settings, [(role, name, corner, corner, extras)])}, in millimetres
ALUMINIUM = {'density': 2.7, 'conduct': 200}
EXAMPLES = {
    'STIFF': {
        'SHELF': ("Shelf bracket", "A shelf held to a wall by two screws, with room to reach them", {'fill': 10}, [
            ('DESIGN', "Design space", (0, -20, 0), (80, 20, 80), {}),
            ('FIXED', "Wall pad top", (0, -14, 58), (4, 14, 74), {}), ('FIXED', "Wall pad bottom", (0, -14, 4), (4, 14, 20), {}),
            *[(role, f"{name} {end}", (x0, -d, z - d), (x1, d, z + d), {'shape': 'X'}) for end, z in (("top", 66), ("bottom", 12))
              for role, name, d, x0, x1 in (('EMPTY', "Screw hole", 2.2, -4, 8), ('EMPTY', "Room for screwdriver", 5, 4, 84))],
            ('LOAD', "Shelf", (0, -20, 76), (80, 20, 80), {'to_force': (0, 0, -100)})]),
        'TABLE': ("Table", "A round tabletop on three feet", {'fill': 15}, [
            ('DESIGN', "Design space", (-45, -45, 0), (45, 45, 60), {'shape': 'Z'}), *ring_of_feet(3, 34, 6, 4),
            ('LOAD', "Tabletop", (-45, -45, 57), (45, 45, 60), {'shape': 'Z', 'to_force': (0, 0, -200)})]),
        'BRIDGE': ("Bridge", "A road between two banks, with room kept free for boats and traffic", {'fill': 5}, [
            ('DESIGN', "Design space", (-60, -15, 0), (60, 15, 50), {}),
            ('FIXED', "Left bank", (-60, -15, 0), (-53, 15, 4), {}), ('FIXED', "Right bank", (53, -15, 0), (60, 15, 4), {}),
            ('EMPTY', "Room for traffic", (-62, -10, 23), (62, 10, 52), {}), ('EMPTY', "Room for boats", (-32, -17, -2), (32, 17, 12), {}),
            ('LOAD', "Road", (-60, -15, 20), (60, 15, 23), {'to_force': (0, 0, -500)})]),
        'HOOK': ("Coat hook", "A hook with two screw holes. The coat hangs in the curve, and the tip stops it sliding off", {'fill': 6, 'separate': True}, [
            ('DESIGN', "Design space", (0, -12, 0), (58, 12, 104), {}),
            *[(role, f"{name} {end}", (x0, -d, z - d), (x1, d, z + d), {'shape': 'X'}) for end, z in (("top", 92), ("bottom", 12))
              for role, name, d, x0, x1 in (('FIXED', "Screw", 7, 0, 5), ('EMPTY', "Screw hole", 2.2, -4, 10), ('EMPTY', "Room for screwdriver", 5, 5, 66))],
            ('EMPTY', "Room for the coat", (19, -15, 27), (45, 15, 53), {'shape': 'Y'}),
            ('EMPTY', "Way in for the coat", (19, -15, 40), (45, 15, 108), {}),
            ('SOLID', "Back plate", (0, -6, 6), (4, 6, 98), {}),
            ('LOAD', "Pull on the tip", (47, -5.5, 58), (58, 5.5, 69), {'shape': 'BALL', 'to_force': (40, 0, -40)}),
            ('LOAD', "Coat", (0, -7, 0), (0, 7, 0), {'thick': 4, 'path': arc(32, 40, 15.2, 215, 325), 'to_force': (0, 0, -100)})]),
    },
    'HEAT': {
        'CHIP': ("Chip cooler", "A hot computer chip at the bottom. Branches spread its heat into the air above",
                 {'fill': 13, 'heat_way': 'SPREAD', 'heat': 20, **ALUMINIUM}, [
            ('DESIGN', "Design space", (-40, -40, 0), (40, 40, 50), {}), ('FIXED', "Hot chip", (-10, -10, 0), (10, 10, 3), {})]),
        'SNOWFLAKE': ("Snowflake", "A flat disc that spreads heat from a hot centre", {'fill': 28, 'heat_way': 'SPREAD', 'heat': 10, **ALUMINIUM}, [
            ('DESIGN', "Design space", (-50, -50, 0), (50, 50, 6), {'shape': 'Z'}), ('FIXED', "Hot centre", (-7, -7, 0), (7, 7, 6), {'shape': 'Z'})]),
        'PARTS': ("Three hot parts", "Three parts, each with its own heat, joined to one cold edge", {'fill': 25, 'heat_way': 'DRAIN', **ALUMINIUM}, [
            ('DESIGN', "Design space", (-60, -40, 0), (60, 40, 10), {}), ('FIXED', "Cold edge", (-60, -40, 0), (60, -36, 10), {}),
            *[('LOAD', name, (x - 7, y - 7, 0), (x + 7, y + 7, 10), {'shape': 'Z', 'to_heat': w})
              for name, w, x, y in (("Small part", 5, -40, 22), ("Medium part", 10, 0, 5), ("Hot part", 20, 38, 25))]]),
    },
    'AIR': {
        'BALL': ("Ball", "Turns a ball into a teardrop", {'fill': 10, 'wind': (1, 0, 0)}, [
            ('DESIGN', "Design space", (-50, -32, -32), (120, 32, 32), {}), ('SOLID', "Ball", (-20, -20, -20), (20, 20, 20), {'shape': 'BALL'})]),
        'POLE': ("Pole", "A round pole across the wind becomes a wing shape", {'fill': 30, 'wind': (1, 0, 0)}, [
            ('DESIGN', "Design space", (-28, -35, -16), (75, 35, 16), {}), ('SOLID', "Pole", (-11, -35, -11), (11, 35, 11), {'shape': 'Y'})]),
        'CAMERA': ("Camera box", "A box with a lens. The view in front of the lens stays clear", {'fill': 17, 'wind': (1, 0, 0)}, [
            ('DESIGN', "Design space", (-60, -32, -26), (130, 32, 26), {}), ('SOLID', "Camera", (-20, -24, -16), (20, 24, 16), {}),
            ('EMPTY', "Lens view", (-72, -7, -7), (-22, 7, 7), {'shape': 'X'})]),
    },
}


class TOPO_OT_example(bpy.types.Operator):
    """Set up a small example, ready to optimize"""
    bl_idname, bl_label = "topo.example", "Open Example"
    bl_options = {'REGISTER', 'UNDO'}
    kind: EnumProperty(items=[(k, v[0], v[1]) for group in EXAMPLES.values() for k, v in group.items()])

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and not TOPO_OT_run.busy

    @classmethod
    def description(cls, context, props):
        tip = next(g[props.kind][1] for g in EXAMPLES.values() if props.kind in g)
        used = any(role_objects(r) for r in ROLES)
        return tip + (".\nOpens in a new scene, so your own work stays as it is" if used else ".\nThen press Optimize")

    def execute(self, context):
        goal, (name, _, settings, shapes) = next((k, g[self.kind]) for k, g in EXAMPLES.items() if self.kind in g)
        if any(role_objects(r) for r in ROLES) or in_scene(RESULT):
            old, new = context.scene.unit_settings, bpy.data.scenes.new(name)
            for p in ("system", "scale_length", "length_unit"):
                setattr(new.unit_settings, p, getattr(old, p))
            context.window.scene = new
        # As big as the startup cube, or as listed (in mm) when the scene is set up in small units.
        corners = [c for role, _, lo, hi, _ in shapes if role == 'DESIGN' for c in (lo, hi)]
        k = 2 / max(b - a for a, b in zip(*corners)) if roomy() else 1 / unit()
        s, bigger = bpy.context.scene.topo, k * unit()
        s.goal = goal
        for p, v in settings.items():
            setattr(s, p, v * bigger if p == 'heat' else v)
        for role, title, lo, hi, extras in shapes:
            ob = new_shape(title, role, Vector(lo) * k, Vector(hi) * k, extras.get('shape', 'BOX'),
                           [(x * k, z * k) for x, z in extras.get('path', ())], extras.get('thick', 0) * k)
            if 'to_force' in extras:                      # ten times the load on the big ones
                ob.to_force = Vector(extras['to_force']) * (10 if roomy() else 1)
            if 'to_heat' in extras:
                ob.to_heat = extras['to_heat'] * bigger
        clear_the_view(bpy.context, role_objects('DESIGN')[0])
        pick(bpy.context, ob)                             # a load, if there is one: its force shows in the panel
        match_shading(True)
        s.status = "Example ready. Press Optimize to grow the part"
        return {'FINISHED'}


class TOPO_OT_past(bpy.types.Operator):
    """Earlier shapes"""
    bl_idname, bl_label = "topo.past", "Earlier Shape"
    bl_options = {'REGISTER', 'UNDO'}
    name: StringProperty()
    action: EnumProperty(items=[('SHOW', "Show", ""), ('DELETE', "Delete", ""), ('CLEAR', "Delete all", "")])

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and not TOPO_OT_run.busy

    @classmethod
    def description(cls, context, props):
        return {'SHOW': "Look at this shape instead of the newest one. Click again to go back",
                'DELETE': "Delete this earlier shape", 'CLEAR': "Delete every earlier shape in this scene"}[props.action]

    def execute(self, context):
        for o in history():
            if self.action == 'CLEAR' or o.name == self.name:
                if self.action == 'SHOW':
                    show_past(None if not o.hide_get() else o)
                    break
                if not o.hide_get():
                    show_past()
                bpy.data.meshes.remove(o.data)            # removes the object with it
        return {'FINISHED'}


class TOPO_OT_export(bpy.types.Operator):
    """Save the finished part as an STL file at its real size, for your 3D printing program"""
    bl_idname, bl_label = "topo.export", "Export for 3D printing"
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.stl", options={'HIDDEN'})
    check_existing: BoolProperty(default=True, options={'HIDDEN'})
    longest: FloatProperty(name="Longest side (mm)", default=0, min=0, precision=1,
        description="Change this to print the part larger or smaller. It is filled in with the real size")

    @staticmethod
    def shown():
        return next((o for o in history() if not o.hide_get()), None) or in_scene(RESULT)

    def draw(self, context):
        self.layout.prop(self, "longest")

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and not TOPO_OT_run.busy and in_scene(RESULT) is not None

    def invoke(self, context, event):
        self.longest = max(self.shown().dimensions) * unit()
        name = re.sub(r"[^\w -]", "", context.scene.name if context.scene.name != "Scene" else "") or "Optimized part"
        self.filepath = bpy.path.abspath("//" if bpy.data.filepath else "") + name + ".stl"
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        part, chosen, active = self.shown(), context.selected_objects, context.view_layer.objects.active
        hidden = part.hide_viewport, part.hide_get()
        part.hide_viewport = False                        # it is hidden in the Voxels view
        part.hide_set(False)
        pick(context, part)
        context.view_layer.update()
        real = max(part.dimensions) * unit()
        scale = unit() * (self.longest / real if self.longest and real else 1)
        path = bpy.path.ensure_ext(bpy.path.abspath(self.filepath), ".stl")
        try:                                              # printing programs read STL as millimetres
            secret, part.hide_render = part.hide_render, False    # the exporter skips what renders skip
            try:
                bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True, apply_modifiers=True,
                                      use_scene_unit=False, global_scale=scale)
            finally:
                part.hide_render = secret
        finally:
            size = part.dimensions * scale
            part.select_set(False)
            part.hide_set(hidden[1])
            part.hide_viewport = hidden[0]
            for o in chosen:
                o.select_set(True)
            context.view_layer.objects.active = active
        self.report({'INFO'}, f"Saved {path}: {' x '.join(f'{v:.4g}' for v in size)} mm")
        return {'FINISHED'}


def fitted_mesh(pts, shape, margin, voxel):
    """Smallest box or convex hull around pts, grown by margin on every side."""
    lo, hi = pts.min(0), pts.max(0)
    mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2 + margin, voxel / 2)
    if shape == 'BOX':
        pts = mid + (CORNERS * 2 - 1) * half
    else:
        # Half a voxel extra, so the stepped voxel edge does not nibble at the areas,
        # but never past the box: both shapes then use exactly the same voxel grid.
        ball = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                         if i or j or k], float)
        ball *= (margin + voxel / 2) / np.linalg.norm(ball, axis=1)[:, None]
        pts = (pts[:, None] + ball[None]).reshape(-1, 3)
        pts = np.clip(pts, mid - half, mid + half)
    bm = bmesh.new()
    for p in pts:
        bm.verts.new(p)
    out = bmesh.ops.convex_hull(bm, input=bm.verts)
    bmesh.ops.delete(bm, geom=list({v for k in ("geom_interior", "geom_unused") for v in out[k]
                                    if isinstance(v, bmesh.types.BMVert)}), context='VERTS')
    bmesh.ops.dissolve_limit(bm, angle_limit=0.001, verts=bm.verts, edges=bm.edges)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Design space")
    bm.to_mesh(me)
    bm.free()
    return me


def solid_volume(me, matrix=None):
    me.calc_loop_triangles()
    pts, tris = np.empty(3 * len(me.vertices), np.float32), np.empty(3 * len(me.loop_triangles), np.int32)
    me.vertices.foreach_get("co", pts)
    me.loop_triangles.foreach_get("vertices", tris)
    a, b, c = pts.reshape(-1, 3).astype(float)[tris.reshape(-1, 3)].transpose(1, 0, 2)
    size = abs(np.einsum('ij,ij->', a, np.cross(b, c))) / 6
    return size * abs(matrix.determinant()) if matrix else size


class TOPO_OT_fit(bpy.types.Operator):
    """Shrink the design space around every load and fixed area, plus the margin"""
    bl_idname, bl_label = "topo.fit", "Fit Design Space"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and not TOPO_OT_run.busy

    def execute(self, context):
        if not role_objects('LOAD') or not role_objects('FIXED'):
            self.report({'WARNING'}, "Add at least one load and one fixed area first")
            return {'CANCELLED'}
        design = role_objects('DESIGN')
        if len(design) > 1:
            self.report({'WARNING'}, "There are several design spaces: keep just one, then try again")
            return {'CANCELLED'}
        deps, pts = context.evaluated_depsgraph_get(), []
        for o in role_objects('LOAD') + role_objects('FIXED'):
            ev = o.evaluated_get(deps)                    # real corners, so rotation is exact
            place = world(o)
            pts += [place @ v.co for v in ev.to_mesh().vertices]
            ev.to_mesh_clear()
        s = context.scene.topo
        pts = np.array(pts)
        new = fitted_mesh(pts, s.fit_shape, s.margin, np.ptp(pts, axis=0).max() / 60 if s.auto else s.voxel)
        after = solid_volume(new)
        new.transform(Matrix.Scale(1 / unit(), 4))
        before = sum(solid_volume(o.data, world(o)) for o in design)
        if not design:
            active, chosen = context.view_layer.objects.active, context.selected_objects
            bpy.ops.topo.area(role='DESIGN', selected=False)
            design = role_objects('DESIGN')
            design[0].select_set(False)
            for o in chosen:
                o.select_set(True)
            context.view_layer.objects.active = active
        ob = design[0]
        old, ob.data = ob.data, new
        if not old.users:
            bpy.data.meshes.remove(old)
        ob.matrix_world.identity()
        self.report({'INFO'}, f"Design space {cm3(after / 1000)} (was {cm3(before / 1000)})")
        return {'FINISHED'}


class TOPO_OT_run(bpy.types.Operator):
    """Optimize the part, redrawing after every step. Press Esc to stop early"""
    bl_idname, bl_label = "topo.run", "Optimize"
    more: IntProperty(default=0, min=-1, options={'SKIP_SAVE'})
    busy, job = False, None

    @classmethod
    def poll(cls, context):
        return not TOPO_OT_run.busy

    def execute(self, context):                           # from scripts: all in one go
        try:
            for _ in run(context.scene, self.more):
                pass
        except ValueError as e:
            context.scene.topo.status = str(e)
            self.report({'ERROR'}, str(e))
            return {'FINISHED'}
        self.report({'INFO'}, context.scene.topo.status)
        return {'FINISHED'}

    def invoke(self, context, event):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        TOPO_OT_run.job = self.mine = Job(context.scene, self.more)
        TOPO_OT_run.busy, self.said = True, ""
        self.timer = context.window_manager.event_timer_add(0.005, window=context.window)
        context.window_manager.modal_handler_add(self)
        sys.setswitchinterval(0.0005)                     # threads take turns 10x as often
        self.mine.start()
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        job, s = self.mine, self.mine.scene.topo
        if event.type == 'ESC' and event.value == 'PRESS' and not job.finishing:
            job.stop = True
            s.status = "Stopping..."
        elif event.type != 'TIMER':
            return {'PASS_THROUGH'}                       # you can keep working while it runs
        job.serve(0.03)
        going = job.is_alive() or not job.tasks.empty()
        if not going:
            self.cancel(context)
            if job.error:
                s.status = job.error
            self.report({'ERROR'} if job.error and not job.stop else {'INFO'}, s.status)
        if s.status != self.said:
            self.said = s.status
            self.redraw(context)
        return {'RUNNING_MODAL'} if going else {'FINISHED'}

    def cancel(self, context):
        self.mine.dead = True
        sys.setswitchinterval(0.005)
        TOPO_OT_run.busy, TOPO_OT_run.job = False, None
        context.window_manager.event_timer_remove(self.timer)

    def redraw(self, context):
        for a in context.window.screen.areas:
            if a.type == 'VIEW_3D':
                a.tag_redraw()


class TOPO_OT_stop(bpy.types.Operator):
    """Stop here and finish the shape as it is now. The Esc key does the same"""
    bl_idname, bl_label = "topo.stop", "Stop"

    @classmethod
    def poll(cls, context):
        job = TOPO_OT_run.job
        return bool(job and not job.stop and not job.finishing)

    def execute(self, context):
        TOPO_OT_run.job.stop = True
        TOPO_OT_run.job.scene.topo.status = "Stopping..."
        return {'FINISHED'}


class TOPO_OT_show(bpy.types.Operator):
    """Show the shape as it is after the latest finished step"""
    bl_idname, bl_label = "topo.show", "Update shape"

    @classmethod
    def poll(cls, context):
        job = TOPO_OT_run.job
        return bool(job and job.latest and not job.finishing)

    def execute(self, context):
        with TOPO_OT_run.job.at_home():
            show_result(*TOPO_OT_run.job.latest, False)
        return {'FINISHED'}


class TOPO_OT_most(bpy.types.Operator):
    """Set the smallest voxel size that fits in the memory that is free right now. Finer detail, but slower"""
    bl_idname, bl_label = "topo.most_voxels", "Max voxels"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return bool(role_objects('DESIGN')) and not TOPO_OT_run.busy

    def execute(self, context):
        s = context.scene.topo
        limit = voxel_limit(s, True)
        pts = np.array([world(o) @ Vector(c) for o in role_objects('DESIGN') for c in o.bound_box])
        size = pts.max(0) - pts.min(0)
        h = float(max((np.prod(np.maximum(size, 1e-6)) / limit) ** (1 / 3), size.max() / 2000, 1e-4))
        while np.maximum(1, np.round(size / h)).prod() > 0.98 * limit:
            h *= 1.002
        if s.auto:                                        # carries on from the other sizes
            s.auto = False
        s.voxel = h
        self.report({'INFO'}, f"{int(np.maximum(1, np.round(size / s.voxel)).prod()):,} voxels of {s.voxel:.3g} mm")
        return {'FINISHED'}


def spell(secs):
    return (f"{secs:.1f} seconds" if secs < 60 else f"{int(secs // 60)} min {int(secs % 60)} s" if secs < 3600
            else f"{int(secs // 3600)} h {int(secs % 3600 // 60)} min")


def note(lay, context, text, icon='NONE'):
    """Small grey text, wrapped to the width of the sidebar."""
    room = max(18, int(context.region.width / (6.6 * context.preferences.system.ui_scale)) - 7 - 3 * (icon != 'NONE'))
    col, first = lay.column(align=True), True
    col.scale_y = 0.75
    for part in textwrap.wrap(text, room):
        col.label(text=part, icon=icon if first else 'BLANK1' if icon != 'NONE' else 'NONE')
        first = False


def section(lay, name, text, icon='NONE', closed=False):
    head, body = lay.panel("topo_" + name, default_closed=closed)
    head.label(text=text, icon=icon)
    return body


class TOPO_PT_panel(bpy.types.Panel):
    bl_label, bl_idname = "Topology Optimizer", "TOPO_PT_panel"
    bl_space_type, bl_region_type, bl_category = 'VIEW_3D', 'UI', "Topology"

    def draw(self, context):
        s, lay = context.scene.topo, self.layout
        used, part = any(role_objects(r) for r in ROLES), in_scene(RESULT)
        row = lay.row()
        row.scale_y = 1.2
        for goal, icon in (('STIFF', 'MODIFIER'), ('HEAT', 'LIGHT_SUN'), ('AIR', 'FORCE_WIND')):
            row.prop_enum(s, "goal", goal, icon=icon)
        note(lay, context, GOAL_HELP[s.goal])

        body = section(lay, "examples", "More examples", 'PRESET', True) if used else lay.box()
        if body:
            if not used:
                body.label(text="New here? Open an example", icon='LIGHT')
            col = body.column(align=True)
            for k, v in EXAMPLES[s.goal].items():
                col.operator("topo.example", text=v[0], icon='SCENE_DATA').kind = k
            note(body, context, "Each opens in its own new scene" if used else "Or make your own in 3 steps:")

        need = [r for r in {'STIFF': ('DESIGN', 'FIXED', 'LOAD'), 'HEAT': ('DESIGN', 'FIXED'), 'AIR': ('SOLID', 'DESIGN')}[s.goal]]
        loads = role_objects('LOAD')
        afloat = s.goal == 'STIFF' and loads and all(o.to_push in ('OUTSIDE', 'ALL') for o in loads)
        missing = [r for r in need if not role_objects(r) and not (r == 'FIXED' and afloat)]
        body = section(lay, "areas", "1. Mark the areas")
        if body:
            self.draw_areas(context, body, s, need, missing)
        body = section(lay, "material", "2. Choose the material")
        if body:
            self.draw_material(context, body, s)

        head, body = lay.panel("topo_go", default_closed=False)
        head.label(text="3. Grow the part")
        if body:
            if missing:
                word = role_word(s, missing[0])
                note(body, context, f"First add {'an' if word[0] in 'AEIOU' else 'a'} {word.lower()} in step 1", 'INFO')
            job = TOPO_OT_run.job
            col = body.column()
            col.scale_y = 1.6
            if job:
                col.progress(factor=job.progress, text="Finishing..." if job.finishing else f"{job.progress:.0%}")
                col.operator("topo.stop", icon='CANCEL')
            else:
                col.enabled = not missing
                col.operator("topo.run", text="Optimize", icon='PLAY')
            if not missing and not job:
                count, grid, secs = forecast(s)
                if grid > voxel_limit(s):
                    note(body, context, f"Too detailed: {grid / 1e6:.1f} million voxels, and there is room for "
                         f"{voxel_limit(s) / 1e6:.1f} million. Use a larger voxel size", 'ERROR')
                elif count:
                    note(body, context, "Takes up to " + (f"{secs:.0f} seconds" if secs < 90 else f"{secs / 60:.0f} minutes"
                         if secs < 5400 else f"{secs / 3600:.1f} hours"))
            if not s.live and TOPO_OT_run.busy:
                body.operator("topo.show", icon='FILE_REFRESH')
            if s.status != "Ready":
                note(body.box(), context, s.status)

        if part and "topo_density" in part:
            body = section(lay, "result", "Result")
            if body:
                self.draw_result(context, body, s, part)
        past = history()
        if past:
            body = section(lay, "history", f"Earlier shapes ({len(past)})", 'RECOVER_LAST', closed=True)
            if body:
                note(body, context, "Each Optimize keeps the shape before it. Click an eye to look at one")
                col = body.column(align=True)
                for o in past:
                    row, seen = col.row(align=True), not o.hide_get()
                    for action, icon in (('SHOW', 'HIDE_OFF' if seen else 'HIDE_ON'), (None, None), ('DELETE', 'X')):
                        if action is None:
                            row.prop(o, "name", text="")
                            continue
                        op = row.operator("topo.past", text="", icon=icon, depress=seen and action == 'SHOW')
                        op.name, op.action = o.name, action
                body.operator("topo.past", text="Delete all", icon='TRASH').action = 'CLEAR'
        body = section(lay, "display", "Show in the 3D view", 'RESTRICT_VIEW_OFF', closed=True)
        if body:
            if s.goal != 'HEAT':
                body.prop(s, "show_force", text="Wind arrows" if s.goal == 'AIR' else "Force arrows", icon='EMPTY_SINGLE_ARROW')
            body.prop(s, "show_material", icon='CUBE')

    def draw_areas(self, context, lay, s, need, missing):
        def area(lay, role):
            count, word = len(role_objects(role)), role_word(s, role)
            row = lay.split(factor=0.46, align=True)
            row.label(text=f"{word} ({count})" if count > 1 else word, icon='CHECKMARK' if count else 'LAYER_USED')
            row = row.row(align=True)
            for text, picked, icon in (("New", False, 'ADD'), ("Selected", True, 'NONE')):
                op = row.operator("topo.area", text=text, icon=icon)
                op.role, op.selected = role, picked
            if not count:
                note(lay, context, role_help(s, role), 'BLANK1')

        if s.goal == 'HEAT':
            lay.label(text="Where should the heat go?")
            col = lay.column(align=True)
            col.prop_enum(s, "heat_way", 'SPREAD', icon='FULLSCREEN_ENTER')
            col.prop_enum(s, "heat_way", 'DRAIN', icon='FULLSCREEN_EXIT')
        if missing:
            note(lay, context, "New adds a box for you to move and scale. Selected uses objects you already made.")
        for role in need:
            area(lay, role)
        if s.goal == 'AIR':
            lay.label(text="The wind blows towards")
            col = lay.column(align=True)
            for i, axis in enumerate("XYZ"):
                col.prop(s, "wind", index=i, text=axis)
        ob = context.object
        if s.goal != 'AIR' and ob and ob in role_objects('LOAD'):
            self.draw_load(context, lay.box(), s, ob)
        elif s.goal == 'STIFF' and role_objects('LOAD'):
            note(lay, context, "Click a load in the 3D view to set how hard it pushes", 'INFO')
        body = section(lay, "optional", "Optional areas", closed=True)
        if body:
            for role in ROLES:
                if role not in need and role_word(s, role):
                    area(body, role)
            if s.goal != 'AIR' and role_objects('LOAD') and role_objects('FIXED'):
                body.separator()
                body.label(text="Resize the design space to fit")
                body.row().prop(s, "fit_shape", expand=True)
                body.prop(s, "margin", slider=True)
                body.operator("topo.fit", text="Fit around the areas", icon='FULLSCREEN_EXIT')

    def draw_load(self, context, box, s, ob):
        box.label(text=ob.name, icon='OBJECT_DATA')
        if s.goal == 'HEAT':
            box.prop(ob, "to_heat")
            return
        box.prop(ob, "to_push", text="")
        if ob.to_push == 'WEIGHT':
            box.prop(ob, "to_density")
            note(box, context, weight_label(ob))
        elif ob.to_push == 'DIRECTION':
            box.label(text="Force in newtons")
            col = box.column(align=True)
            for i, axis in enumerate("XYZ"):
                col.prop(ob, "to_force", index=i, text=axis)
            note(box, context, "10 N is the weight of about 1 kg. A minus on Z pushes down")
        else:
            box.prop(ob, "to_pressure")
            note(box, context, "0.1 MPa is 1 bar, or 10 m of water"
                 + ("" if role_objects('FIXED') else ". Nothing is fixed, so it must push from all sides"))
        if ob.to_push in ('DIRECTION', 'WEIGHT'):
            box.prop(ob, "to_clear")

    def draw_material(self, context, lay, s):
        voxel, amount, radius = sizes(s)
        design = role_objects('DESIGN')
        if s.auto:
            lay.prop(s, "fill", slider=True)
            if design:
                note(lay, context, f"Up to {cm3(amount)} ({grams(amount * s.density)}), plus the solid areas")
            lay.label(text="Detail")
            lay.row().prop(s, "detail", expand=True)
        else:
            lay.prop(s, "amount")
            note(lay, context, f"Up to {grams(amount * s.density)}, plus the solid areas")
            row = lay.row(align=True)
            row.prop(s, "voxel")
            row.operator("topo.most_voxels", icon='MEMORY')
            if s.goal != 'AIR':
                lay.prop(s, "min_radius")
        if s.goal == 'HEAT':
            if not role_objects('LOAD'):
                lay.prop(s, "heat")
            lay.prop(s, "conduct")
        if s.goal == 'STIFF' and len(role_objects('LOAD')) > 1:
            lay.prop(s, "separate")
        if s.goal != 'AIR':
            lay.prop(s, "printable")
            if s.printable:
                lay.prop(s, "overhang", slider=True)
        if s.goal == 'STIFF':
            lay.prop(s, "balance")
            if s.balance:
                box = lay.box()
                box.prop(s, "balance_strength", slider=True)
                loads, feet = role_objects('LOAD'), role_objects('FIXED')
                own = sum(o.to_push == 'WEIGHT' for o in loads)
                if own < len(loads) or not own:
                    box.prop(s, "balance_loads")
                if own:
                    note(box, context, f"Includes {own} load{'s' if own > 1 else ''} by weight")
                if context.object in feet:
                    box.prop(context.object, "to_foot", text=f"'{context.object.name}' is a foot")
                feet = [o for o in feet if o.to_foot] or feet
                note(box, context, f"Stands on: {feet[0].name if len(feet) == 1 else f'{len(feet)} fixed areas'}" if feet
                     else "Add a fixed area for it to stand on")
        more = section(lay, "more_options", "Advanced", closed=True)
        if more:
            more.prop(s, "auto")
            if s.auto and design:
                note(more, context, f"Voxels {voxel:.3g} mm" + (f", struts {radius:.3g} mm" if s.goal != 'AIR' else ""))
            for p in ("density", "iterations", "exact", "use_gpu", "coarse", "live", "auto_finish"):
                if s.goal != 'AIR' or p not in ("use_gpu", "coarse"):
                    more.prop(s, p)
            if design:
                note(more, context, f"{forecast(s)[0]:,} voxels. Your computer has room for {voxel_limit(s) / 1e6:.1f} million")

    def draw_result(self, context, lay, s, part):
        heat, painted = s.goal == 'HEAT', "Stress" in part.data.color_attributes
        if "topo_seconds" in part and not TOPO_OT_run.busy:
            lay.label(text="Made in " + spell(part["topo_seconds"]), icon='TIME')
        row = lay.row(align=True)
        for v, text, icon in (('SMOOTH', "Smooth", 'MESH_UVSPHERE'), ('VOXELS', "Voxels", 'MESH_GRID'), ('STRESS', "Heat" if heat else "Stress", 'COLOR')):
            if v != 'STRESS' or s.goal != 'AIR':
                row.prop_enum(s, "view", v, text=text, icon=icon)
        if s.view == 'STRESS' and s.goal != 'AIR':
            top = f"{part.get('topo_stress', 0):.2g}"
            note(lay, context, "Press Finish part to work out the colours" if not painted else
                 f"Red is the hot part. Blue is {top} degrees cooler" if heat and part.get("topo_way") == 'HEAT' else
                 f"Blue is the cold side. Red is {top} degrees warmer" if heat else
                 f"Blue works least, red works hardest ({top} MPa or more)")
        if not part.get("topo_finished", True) or not painted and s.goal != 'AIR':
            lay.operator("topo.run", text="Finish part", icon='CHECKMARK').more = -1
        note(lay, context, "Not quite right yet? Keep going from here:")
        row = lay.row(align=True)
        row.prop(s, "more")
        row.operator("topo.run", text="Improve", icon='FF').more = s.more
        if part.get("topo_finished"):
            col = lay.column()
            col.scale_y = 1.2
            col.operator("topo.export", icon='EXPORT')
            note(lay, context, "Size " + " x ".join(f"{v * unit():.4g}" for v in part.dimensions) + " mm")


def draw_lines(lines, colour, width):
    if lines:
        sh = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
        sh.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        sh.uniform_float("lineWidth", width)
        sh.uniform_float("color", colour)
        batch_for_shader(sh, 'LINES', {"pos": lines}).draw(sh)


def material_cube(s):
    """Edges of a cube holding as much as Material, tucked in the design space's top corner."""
    pts = [o.matrix_world @ Vector(c) for o in role_objects('DESIGN') if o.visible_get() for c in o.bound_box]
    if not pts:
        return []
    top, side = Vector([max(p[a] for p in pts) for a in range(3)]), (sizes(s)[1] * 1000) ** (1 / 3) / unit()
    corners = [top - Vector(c) * side for c in CORNERS.tolist()]
    return [corners[k] for a in range(8) for b in (1, 2, 4) if not a & b for k in (a, a | b)]


def draw_arrows():
    """Red arrow at each load, pointing the way it pushes, and the green material cube."""
    lines, design = [], role_objects('DESIGN')
    size = max(design[0].dimensions) * 0.25 if design else 50 / unit()
    goal, show = bpy.context.scene.topo.goal, bpy.context.scene.topo.show_force

    def arrow(tip, d, size):
        side = d.orthogonal().normalized()
        lines.extend([tip - d * size, tip])
        for v in (side, -side, d.cross(side), -d.cross(side)):
            lines.extend([tip, tip - d * size * 0.25 + v * size * 0.12])

    for o in role_objects('LOAD') if goal == 'STIFF' and show else ():
        if not o.visible_get():
            continue
        if o.to_push in ('OUTSIDE', 'ALL'):               # a few dozen small ones, onto the faces
            turn, faces = o.matrix_world.to_3x3().inverted_safe().transposed(), o.data.polygons
            for f in faces[::max(1, len(faces) // 40)]:
                d, tip = -(turn @ f.normal).normalized(), o.matrix_world @ f.center
                if o.to_pressure and d.length:
                    arrow(tip if o.to_pressure > 0 else tip - d * size * 0.4, d if o.to_pressure > 0 else -d, size * 0.4)
        elif push_way(o).length:
            arrow(o.matrix_world @ (sum((Vector(c) for c in o.bound_box), Vector()) / 8), push_way(o).normalized(), size)
    part = in_scene(RESULT)
    if goal == 'STIFF' and bpy.context.scene.topo.balance and part and "topo_middle" in part:
        x, y, z, floor = part["topo_middle"]              # plumb line through the centre of mass
        mark = [Vector((x, y, z)), Vector((x, y, floor - size * 0.1))]
        for v in (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))):
            mark += [Vector((x, y, z)) - v * size * 0.1, Vector((x, y, z)) + v * size * 0.1]
        draw_lines(mark, (0.2, 1, 0.3, 1) if part.get("topo_balanced") else (1, 0.6, 0, 1), 3)
    if goal == 'AIR' and show and design and Vector(bpy.context.scene.topo.wind).length:
        d = Vector(bpy.context.scene.topo.wind).normalized()
        pts = [design[0].matrix_world @ Vector(c) for c in design[0].bound_box]
        mid, side = sum(pts, Vector()) / 8, d.orthogonal().normalized()
        front = mid + d * min((q - mid).dot(d) for q in pts)
        for v in (Vector(), side, -side, d.cross(side), -d.cross(side)):
            arrow(front + v * size * 0.6 - d * size * 0.1, d, size)
        draw_lines(lines, (0.2, 0.6, 1, 1), 3)
        lines = []
    draw_lines(lines, (1, 0.1, 0.05, 1), 4)
    if bpy.context.scene.topo.show_material:
        draw_lines(material_cube(bpy.context.scene.topo), (0.2, 0.9, 0.4, 1), 2)
    if draw_arrows.scene != bpy.context.scene.name:       # nothing may change while drawing
        draw_arrows.scene = bpy.context.scene.name
        bpy.app.timers.register(match_shading, first_interval=0)


draw_arrows.scene = ""


CLASSES = (TopoSettings, TOPO_OT_area, TOPO_OT_example, TOPO_OT_past, TOPO_OT_export, TOPO_OT_stop, TOPO_OT_fit, TOPO_OT_run, TOPO_OT_show, TOPO_OT_most, TOPO_PT_panel)


OBJECT_PROPS = ("to_force", "to_push", "to_pressure", "to_density", "to_foot", "to_heat", "to_clear")
drawing = []                                              # Blender forgets driver_namespace when a file opens


def clean_up():
    """Remove what this copy, or an older one that ran as a script, has registered."""
    names = bpy.app.driver_namespace
    old = names.pop("topo_arrows", None)
    for handle in {id(h): h for h in (old, *drawing) if h}.values():
        try:
            bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
        except ValueError:                                # already gone
            pass
    drawing.clear()
    for c in dict.fromkeys((*names.pop("topo_classes", ()), *CLASSES)):
        if getattr(c, "is_registered", False):
            bpy.utils.unregister_class(c)


def silence_old_scripts():
    """Older versions ran as a script inside the file. Blender forgets their handles when another file
    opens, yet keeps calling them: they drew a huge green cube, taking 1 unit for 1 mm."""
    for f in gc.get_objects():
        if (isinstance(f, types.FunctionType) and f.__name__ == "draw_arrows" and f is not draw_arrows
                and "TOPO_OT_run" in f.__globals__ and not f.__code__.co_freevars):
            f.__code__ = (lambda: None).__code__


def keep_old_sizes():
    """Scenes made before sizes were automatic keep the numbers they were saved with."""
    for scene in bpy.data.scenes:
        s = scene.topo
        if s.goal == 'AIR' and s.view == 'STRESS':
            s.was_stress, s.view = True, 'SMOOTH'
        made = any(same_name(c, ROLES['DESIGN'][0]) for c in scene.collection.children_recursive)
        if made and not s.is_property_set("auto") and s.goal == 'HEAT' and not s.is_property_set("heat_way"):
            loads = next((c for c in scene.collection.children_recursive if same_name(c, ROLES['LOAD'][0])), None)
            if loads and loads.all_objects:               # it had heat sources, so it had a cold side
                s.heat_way = 'DRAIN'
        if not s.is_property_set("auto") and (made or any(map(s.is_property_set, ("voxel", "amount", "min_radius")))):
            now = s.voxel, s.amount, s.min_radius
            s.auto = False
            s.voxel, s.amount, s.min_radius = now


@persistent
def file_opened(*_):
    """Older files carry the optimizer as a script that starts by itself: this one takes over."""
    names = bpy.app.driver_namespace
    if names.get("topo_classes", CLASSES) is not CLASSES or not all(c.is_registered for c in CLASSES):
        register()
    names["topo_classes"] = CLASSES
    if drawing:
        names["topo_arrows"] = drawing[0]
    silence_old_scripts()
    keep_old_sizes()
    draw_arrows.scene = ""                                # look at the shading of this file again


def unregister():
    if TOPO_OT_run.job:
        TOPO_OT_run.job.dead = True
    if file_opened in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(file_opened)
    clean_up()
    for owner, props in ((bpy.types.Scene, ("topo",)), (bpy.types.Object, OBJECT_PROPS)):
        for p in props:
            if hasattr(owner, p):
                delattr(owner, p)


def register():
    clean_up()
    silence_old_scripts()
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.app.driver_namespace["topo_classes"] = CLASSES
    bpy.types.Scene.topo = PointerProperty(type=TopoSettings)
    bpy.types.Object.to_force = FloatVectorProperty(name="Force", default=(0, 0, -100), size=3,
        update=clear_changed,
        description="Total push in newtons along world X, Y, Z. Negative Z is down")
    bpy.types.Object.to_push = EnumProperty(name="Push", default='DIRECTION', update=clear_changed, items=[
        ('DIRECTION', "One direction", "The whole force pushes one way"),
        ('WEIGHT', "Its own weight", "Gravity on this object: its volume x its density. Balancing counts it too"),
        ('OUTSIDE', "Pressure, outside", "Pushes straight onto every face that looks outwards, like deep water"),
        ('ALL', "Pressure, all faces", "Also on inner faces. For flat or open shapes, or the inside of a tank")])
    bpy.types.Object.to_pressure = FloatProperty(name="Pressure (MPa)", default=0.1, precision=3, update=clear_changed,
        description="Newtons per mm2. 0.1 is 1 bar, or 10 m of water. Negative pulls outwards")
    bpy.types.Object.to_density = FloatProperty(name="Density (g/cm3)", default=1.24, min=0.001, precision=2,
        description="What this object is made of. PLA plastic 1.24, water 1, wood 0.6, glass 2.5, "
                    "aluminium 2.7, steel 7.85. For a hollow object, use its average")
    bpy.types.Object.to_foot = BoolProperty(name="This is a foot", default=False,
        description="Balance over the marked fixed areas only. With none marked, all of them count")
    bpy.types.Object.to_heat = FloatProperty(name="Heat (W)", default=10, min=0, description="Total heat this area gives off")
    bpy.types.Object.to_clear = BoolProperty(name="Keep clear where force comes from", default=False,
        update=clear_changed,
        description="No material on the side the force comes from, such as above a shelf")
    if not bpy.app.background:
        drawing.append(bpy.types.SpaceView3D.draw_handler_add(draw_arrows, (), 'WINDOW', 'POST_VIEW'))
        bpy.app.driver_namespace["topo_arrows"] = drawing[0]
    if file_opened not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(file_opened)
    try:
        keep_old_sizes()
    except AttributeError:                                # Blender is still starting: just after
        bpy.app.timers.register(lambda: keep_old_sizes() if hasattr(bpy.types.Scene, "topo") else None, first_interval=0)


if __name__ == "__main__" or __name__.endswith(".py") or __name__ == "topology_optimizer":
    register()
