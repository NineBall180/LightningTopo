# SPDX-License-Identifier: GPL-3.0-or-later
"""Rewrites the shaders for Apple graphics (Metal), where a few things have to be done differently"""
import re
import gpu

from .shaders import GLSL_ADD_UP, GLSL_HALVE, GLSL_KEEP, GLSL_SETTLE, GLSL_SUM


# Blender's Metal has no memory that a work group can share ("part"), so its totals are made by teams of
# 32 threads that add up in one go. Every work group of 256 then leaves 8 numbers in "sums" and not 1.
TEAMS = 8
METAL_ADD_UP = """void add_up(vec2 mine) {
  vec2 t = simd_sum(mine); if (simd_is_first()) sums[gl_GlobalInvocationID.x / 32u] = t; }
"""
METAL_SETTLE = """  float t = simd_max(change); if (simd_is_first()) sums[gl_GlobalInvocationID.x / 32u] = vec2(t);
}"""
METAL_KEEP = """  if (c < 32) {
    float t = 0.0; for (int i = c; i < count * 8; i += 32) t = max(t, sums[i].x);
    t = simd_max(t); if (c == 0) P[2] = t; }
}"""
# These two run as a single team of 32.
METAL_SUM = """void main() {                               // totals -> step sizes
  vec2 t = vec2(0); for (int i = int(gl_LocalInvocationIndex); i < count * 8; i += 32) t += sums[i];
  t = simd_sum(t); if (!simd_is_first()) return;
  if (stage == 3) S[3] = t.y;
  else if (stage == 0) S[1] = t.x > 0.0 ? S[0] / t.x : 0.0;
  else { S[2] = (stage == 1 && S[0] > 0.0) ? t.x / S[0] : 0.0; S[0] = t.x; S[3] = t.y; }
}"""
METAL_HALVE = """void main() {                             // stage 0 begins the search, 1 narrows it
  float t = 0.0; for (int i = int(gl_LocalInvocationIndex); i < count * 8; i += 32) t += sums[i].x;
  t = simd_sum(t); if (!simd_is_first()) return;
  if (stage == 0) { P[0] = -100.0; P[1] = 100.0; P[2] = 0.0; return; }
  if (t > penal) P[0] = 0.5 * (P[0] + P[1]); else P[1] = 0.5 * (P[0] + P[1]);
}"""
ONE_TEAM = {GLSL_SUM: METAL_SUM, GLSL_HALVE: METAL_HALVE}
SWAPS = {GLSL_ADD_UP: METAL_ADD_UP,
         GLSL_SETTLE[GLSL_SETTLE.index("  part["):]: METAL_SETTLE,
         GLSL_KEEP[GLSL_KEEP.index("  if (c == 0)"):]: METAL_KEEP}
OUTER = "mat3 outerProduct(vec3 a, vec3 b) { return mat3(a * b.x, a * b.y, a * b.z); }\n"
# Metal shuffles sums around to save time, which cancels out the lost digits that "precise" is there to keep.
STRICT = "#pragma clang fp reassociate(off) contract(off)\n"


def on_metal():
    return gpu.platform.backend_type_get() == 'METAL'


def for_metal(source, local):
    """The same shader for Metal, and the size of its work groups."""
    if source in ONE_TEAM:
        return ONE_TEAM[source], 32
    for old, new in SWAPS.items():
        source = source.replace(old, new)
    source = re.sub(r"part\[gl_LocalInvocationIndex\] = (.+?); add_up\(\);", r"add_up(\1);", source)
    if "precise " in source:                              # must be the first thing inside main
        source = re.sub(r"(void main\(\) \{.*\n)", lambda m: m[1] + STRICT, source, count=1).replace("precise ", "")
    return (OUTER if "outerProduct(" in source else "") + source, local
