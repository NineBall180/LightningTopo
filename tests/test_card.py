# SPDX-License-Identifier: GPL-3.0-or-later
"""The graphics card must find the same answers as the processor."""
import numpy as np
from helpers import part_of


def beam(shape, use_gpu, heat=0):
    """Held at one end and pushed down at the other, or warmed all over."""
    nodes = tuple(n + 1 for n in shape)
    fixed, force = np.zeros(nodes, bool), np.zeros((*nodes, 3))
    fixed[0] = True
    if heat:
        force[1:, ..., 0] = 1 / fixed.size
    else:
        force[-1, :, 0, 2] = -1 / nodes[1]
    prob = part_of("simulation.problem").Problem(np.ones(shape, bool), np.zeros(shape, bool), fixed.ravel(),
                                                 [force.ravel()], use_gpu, heat)
    if use_gpu:
        prob.use_card()
    return prob


def test_same_answer_as_the_processor():
    for heat in (0, 1.0):
        slow, fast = beam((30, 12, 16), False, heat), beam((30, 12, 16), True, heat)
        x = np.random.default_rng(0).uniform(0.02, 1, len(slow.solid)).astype(np.float32)
        assert np.isclose(slow.compliance(x), fast.compliance(x, 1e-3), rtol=1e-4)
        a, b = slow.stress(1.0), fast.stress(1.0)
        assert np.allclose(a, b, atol=0.002 * a.max())


def test_long_thin_part():
    """Only solvable when no digits get lost while adding up (see GLSL_ADOPT)."""
    slow, fast = beam((200, 8, 10), False), beam((200, 8, 10), True)
    assert np.isclose(slow.compliance(None), fast.compliance(None, 1e-5), rtol=1e-3)
