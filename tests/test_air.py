# SPDX-License-Identifier: GPL-3.0-or-later
"""Airflow: the added nose and tail must lower the drag. The slowest test, at about half a minute."""
from helpers import result
from test_examples import grow


def test_examples():
    grow('AIR')
    assert "drag -" in result()["topo_note"], result()["topo_note"]
