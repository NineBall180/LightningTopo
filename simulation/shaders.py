# SPDX-License-Identifier: GPL-3.0-or-later
"""The solver's compute shaders, one per small task"""
import re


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
