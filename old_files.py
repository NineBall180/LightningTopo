# SPDX-License-Identifier: GPL-3.0-or-later
"""Looks after files made with early versions, which carried the optimizer as a script"""
import gc, types
import bpy

from .scene.lookup import same_name
from .ui.overlay import draw_arrows
from .words import ROLES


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
