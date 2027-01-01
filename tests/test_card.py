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


def test_coarse_grid_is_inverted():
    """The card's inverse, against the processor's."""
    prob = beam((40, 12, 16), True)
    A = prob.coarse_matrix(np.random.default_rng(1).uniform(0.1, 1, len(prob.solid)))
    prob.gpu.send_matrix(prob.gpu.prepare(A))
    n = len(A) // 3
    found = np.frombuffer(prob.gpu.buf["Ainv"].read(), np.float32).reshape(3 * n, n, 4)[..., :3].reshape(3 * n, 3 * n)
    right = np.linalg.inv(A)
    assert np.allclose(found, right, atol=1e-3 * abs(right).max())


def test_reading_back():
    """The quick way, by a picture, must bring back every bit."""
    gpu, numbers = beam((4, 4, 4), True).gpu, np.random.default_rng(2).integers(0, 2 ** 32, 70_000, np.uint32)
    gpu.buf["bits"] = part_of("jobs").on_main(gpu.upload)(numbers)
    for count in (1, 2048, 2049, 70_000):
        assert (gpu.read_back("bits", count) == numbers[:count]).all(), count


def test_full_block_is_remembered():
    prob, other = beam((20, 6, 8), True), beam((20, 6, 9), True)
    first, second = prob.full_block(1e-3), other.full_block(1e-3)
    assert np.isclose(first, prob.compliance(None, 1e-3), rtol=1e-2) and not np.isclose(first, second, rtol=1e-2)
    other.compliance = None                               # must not be needed again
    assert other.full_block(1e-3) == second


def test_solves_after_very_wide_struts():
    """Smoothing very wide struts borrows a few of the solver's buffers. What it leaves there must not upset the next solve."""
    slow, fast = beam((40, 12, 16), False), beam((40, 12, 16), True)
    x = np.full(len(fast.solid), 0.3, np.float32)
    for step in range(3):
        x, _ = fast.gpu_step(x, 3.0, 9.0, 0.3 * len(x), step == 0)
    assert np.isclose(slow.compliance(x), fast.compliance(x, 1e-4), rtol=1e-3)
