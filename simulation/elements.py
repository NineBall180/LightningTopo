# SPDX-License-Identifier: GPL-3.0-or-later
"""One cube-shaped element: its stiffness, and how it conducts heat"""
import math
import numpy as np


E_MIN = 1e-6      # tiny stiffness for empty voxels, so the equations stay solvable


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
