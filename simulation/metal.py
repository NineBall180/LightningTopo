# SPDX-License-Identifier: GPL-3.0-or-later
"""Rewrites the shaders for Apple graphics (Metal), where a few things have to be done differently"""
import re
import gpu

from .shaders import GLSL_ADD_UP, GLSL_KEEP, GLSL_SETTLE


# Blender's Metal has no memory that a work group can share ("part"), so its totals are made by teams of
# 32 threads that add up in one go. Every work group of 256 then leaves 8 numbers in "sums" and not 1.
METAL_ADD_UP = """void add_up(vec2 mine) {
  vec2 t = simd_sum(mine); if (simd_is_first()) sums[gl_GlobalInvocationID.x / 32u] = t; }
"""
METAL_SETTLE = """  float t = simd_max(change); if (simd_is_first()) sums[gl_GlobalInvocationID.x / 32u] = vec2(t);
}"""
METAL_KEEP = """  if (c < 32) {
    float t = 0.0; for (int i = c; i < count * 8; i += 32) t = max(t, sums[i].x);
    t = simd_max(t); if (c == 0) P[2] = t; }
}"""
SWAPS = {GLSL_ADD_UP: METAL_ADD_UP,
         GLSL_SETTLE[GLSL_SETTLE.index("  part["):]: METAL_SETTLE,
         GLSL_KEEP[GLSL_KEEP.index("  if (c == 0)"):]: METAL_KEEP}
OUTER = "mat3 outerProduct(vec3 a, vec3 b) { return mat3(a * b.x, a * b.y, a * b.z); }\n"


def on_metal():
    return gpu.platform.backend_type_get() == 'METAL'


def for_metal(source):
    """The same shader for Metal."""
    for old, new in SWAPS.items():
        source = source.replace(old, new)
    source = re.sub(r"part\[gl_LocalInvocationIndex\] = (.+?); add_up\(\);", r"add_up(\1);", source)
    return (OUTER if "outerProduct(" in source else "") + source
