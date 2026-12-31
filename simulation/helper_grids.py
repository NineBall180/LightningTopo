# SPDX-License-Identifier: GPL-3.0-or-later
"""Compute shaders for the two helper grids, which let the solver get there in fewer turns"""


# Two helper grids: a middle one of a few voxels per block, and a coarse one that passes forces across the whole
# part at once. Down to both, solve, back up.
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
    SPREAD(at, size.x, slices[k * grid.y * grid.z + yz]) rm[id] = vec4(t, 0);
  }
}"""
GLSL_GATHER = """void main() {                             // from the middle grid (size) to the coarse one (grid)
  int id = int(gl_GlobalInvocationID.x), R = grid.w - 1; if (id >= grid.x * grid.y * grid.z) return;
  ivec3 c = ivec3(id / (grid.y * grid.z), (id / grid.z) % grid.y, id % grid.z) * grid.w; vec3 t = vec3(0);
  ivec3 low = max(c - R, ivec3(0)), high = min(c + R, size.xyz - 1);
  for (int i = low.x; i <= high.x; i++) for (int j = low.y; j <= high.y; j++) for (int k = low.z; k <= high.z; k++) {
    vec3 w = 1.0 - vec3(abs(ivec3(i, j, k) - c)) / float(grid.w);
    t += w.x * w.y * w.z * rm[(i * size.y + j) * size.z + k].xyz; }
  rc[id] = vec4(t, 0);
}"""
GLSL_WEIGH = """void main() {                              // how stiff each node of the middle grid is
  int id = int(gl_GlobalInvocationID.x), m = grid.w; if (id >= grid.x * grid.y * grid.z) return;
  ivec3 c = ivec3(id / (grid.y * grid.z), (id / grid.z) % grid.y, id % grid.z) * m; vec3 t = vec3(0);
  ivec3 low = max(c - m, ivec3(0)), high = min(c + m, size.xyz);
  for (int i = low.x; i < high.x; i++) for (int j = low.y; j < high.y; j++) for (int k = low.z; k < high.z; k++) {
    float e = E[(i * size.y + j) * size.z + k]; ivec3 o = ivec3(i, j, k) - c + m;
    if (e > 0.0) t += e * table[(o.x * 2 * m + o.y) * 2 * m + o.z].xyz; }
  im[id].xyz = im[id].w * vec3(t.x > 0.0 ? 1.0 / t.x : 0.0, t.y > 0.0 ? 1.0 / t.y : 0.0, t.z > 0.0 ? 1.0 / t.z : 0.0);
}"""
GLSL_BETWEEN = """
#define BETWEEN(at, READ) ivec3 c = at, m = c / grid.w; vec3 f = vec3(c % grid.w) / float(grid.w); vec4 t = vec4(0); \\
    for (int a = 0; a < 8; a++) { \\
      ivec3 e = ivec3(a >> 2, (a >> 1) & 1, a & 1), k = m + e; vec3 w = mix(1.0 - f, f, vec3(e)); \\
      if (all(lessThan(k, grid.xyz))) t += w.x * w.y * w.z * READ[(k.x * grid.y + k.y) * grid.z + k.z]; }
"""
GLSL_MIDDLE = GLSL_BETWEEN + """void main() {                             // the middle grid's answer, with the coarse one's added
  int n = int(gl_GlobalInvocationID.x); if (n >= size.w) return;
  BETWEEN(ivec3(n / (size.y * size.z), (n / size.z) % size.y, n % size.z), zc)
  zm[n] = vec4(im[n].xyz * rm[n].xyz + t.xyz, 0);
}"""
GLSL_COARSE = """void main() {
  int b = int(gl_GlobalInvocationID.x), n = grid.x * grid.y * grid.z; vec3 t = vec3(0);
  if (b >= n) return;
  for (int k = 0; k < n; k++) {
    int i = b * 3 * n + k; vec3 v = rc[k].xyz;
    t += vec3(dot(Ainv[i].xyz, v), dot(Ainv[i + n].xyz, v), dot(Ainv[i + 2 * n].xyz, v)); }
  zc[b] = vec4(t, 0);
}"""
# Gauss-Jordan: turns the coarse grid's matrix into its inverse, one coarse node per pass, from Ainv to spare.
GLSL_INVERT = """void main() {
  int id = int(gl_GlobalInvocationID.x), n = count, p = stage; if (id >= n * n) return;
  int i = id / n, j = id % n, at = i * 3 * n + j, across = p * 3 * n + j, down = i * 3 * n + p, mid = p * 3 * n + p;
  vec3 a = Ainv[mid].xyz, b = Ainv[mid + n].xyz, c = Ainv[mid + 2 * n].xyz;
  vec3 A = cross(b, c), B = cross(c, a), C = cross(a, b); float t = 1.0 / dot(a, A);
  vec3 q[3], r[3], o[3];
  for (int k = 0; k < 3; k++) { q[k] = t * vec3(A[k], B[k], C[k]); r[k] = Ainv[across + k * n].xyz; }
  for (int k = 0; k < 3; k++) {
    vec3 d = Ainv[down + k * n].xyz, l = d.x * q[0] + d.y * q[1] + d.z * q[2];
    if (i == p) o[k] = j == p ? q[k] : q[k].x * r[0] + q[k].y * r[1] + q[k].z * r[2];
    else o[k] = j == p ? -l : Ainv[at + k * n].xyz - (l.x * r[0] + l.y * r[1] + l.z * r[2]);
    spare[at + k * n] = vec4(o[k], 0); }
}"""
GLSL_UP = GLSL_BETWEEN + """void main() {                                 // z = corrected residual, and r.z, r.r
  int i = int(gl_GlobalInvocationID.x); vec2 s = vec2(0);
  if (i < count) {
    int n = int(list[i]);
    BETWEEN(ivec3(n / (size.y * size.z), (n / size.z) % size.y, n % size.z), zm)
    z[n] = inv[n] * r[n] + t * vec4(greaterThan(inv[n], vec4(0)));
    s = vec2(dot(z[n], r[n]), dot(r[n], r[n]));
  }
  part[gl_LocalInvocationIndex] = s; add_up();
}"""
