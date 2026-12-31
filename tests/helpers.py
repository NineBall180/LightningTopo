# SPDX-License-Identifier: GPL-3.0-or-later
"""Loads the extension from this folder, or uses it if it is installed, and shortcuts for tests."""
import importlib.util, pathlib, struct, sys
import bpy
import numpy as np

ROOT = pathlib.Path(__file__).parent.parent


def load():
    installed = next((m for name, m in list(sys.modules.items()) if name.endswith(".lightning_topo")), None)
    if installed:
        return installed
    spec = importlib.util.spec_from_file_location("lightning_topo", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = sys.modules["lightning_topo"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.register()
    return module


addon = load()


def close():
    if addon.__name__ == "lightning_topo":                # loaded by these tests, not by Blender
        addon.unregister()


def part_of(name):
    """A file of the extension, such as part_of("result.history")."""
    return sys.modules[f"{addon.__name__}.{name}"]


lookup, history = part_of("scene.lookup"), part_of("result.history")


def new_file(system='METRIC', scale=1.0):
    bpy.ops.wm.read_homefile(app_template="")
    units = bpy.context.scene.unit_settings
    units.system, units.scale_length = system, scale
    return bpy.context.scene.topo


def example(kind, detail='DRAFT'):
    bpy.ops.topo.example(kind=kind)
    s = bpy.context.scene.topo
    s.detail = detail
    return s


def result():
    return lookup.in_scene("Optimized Part")


def optimize(**options):
    bpy.ops.topo.run(**options)
    s = bpy.context.scene.topo
    assert s.status.startswith("Done"), s.status
    return s.status


def stl_size(path):
    data = pathlib.Path(path).read_bytes()
    count = struct.unpack("<I", data[80:84])[0]
    assert count, "the STL file is empty"
    pts = np.frombuffer(data[84:], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count)["v"].reshape(-1, 3)
    return pts.max(0) - pts.min(0)
