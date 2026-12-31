# SPDX-License-Identifier: GPL-3.0-or-later
"""Airflow: the added nose and tail must lower the drag. The slowest test, at about half a minute, or three on an M1."""
import bpy
import numpy as np
from helpers import example, optimize, part_of, result
from test_examples import grow


def test_time_estimate_knows_when_tries_are_quick():
    """Wide objects are tried in bigger voxels: more detail can then take less time for each voxel."""
    forecast, s = part_of("forecast").forecast, example('BALL')
    (_, small, slow), s.detail = forecast(s), 'NORMAL'
    _, large, quick = forecast(s)
    assert large > 3 * small and quick < 1.5 * slow, (slow, quick)


def test_examples():
    grow('AIR')
    assert "drag -" in result()["topo_note"], result()["topo_note"]
    s = bpy.context.scene.topo
    guess, real = part_of("forecast").forecast(s)[2], result()["topo_seconds"]
    assert s.speed_air > 0 and 0.5 < guess / real < 3, (guess, real)


def test_tail_has_no_ripples():
    example('POLE', 'NORMAL')
    optimize()
    top = np.array([v.co for v in result().data.vertices])
    top = top[(abs(top[:, 1]) < 0.05) & (top[:, 2] > 0.04) & (top[:, 0] > 0.35)]
    x, _, z = top[np.argsort(top[:, 0])].T
    row = np.diff(x) > 0.005
    slopes = np.diff(z)[row] / np.diff(x)[row]
    assert len(slopes) > 10 and abs(np.diff(slopes)).mean() < 0.03, abs(np.diff(slopes)).mean()
