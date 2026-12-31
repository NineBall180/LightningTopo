# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs the tests inside Blender, on a machine with a graphics card:

    blender -b --factory-startup -P tests/run_tests.py -- examples history

Without names after the two dashes, every test file runs. It takes about two minutes."""
import importlib, pathlib, sys, time, traceback

here = pathlib.Path(__file__).parent
sys.path.insert(0, str(here))
import helpers

wanted = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
failed = 0
for name in wanted or sorted(f.stem[5:] for f in here.glob("test_*.py")):
    module = importlib.import_module("test_" + name)
    for title, test in [(k, v) for k, v in vars(module).items() if k.startswith("test_")]:
        began = time.time()
        try:
            helpers.new_file()
            test()
            print(f"PASS {name}.{title[5:]} ({time.time() - began:.1f} s)", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL {name}.{title[5:]}\n{traceback.format_exc()}", flush=True)
print(f"{failed} failed" if failed else "All passed", flush=True)
helpers.close()                                          # Blender crashes on the way out with these still open
if failed:
    sys.exit(1)
