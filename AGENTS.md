# AGENTS.md

LightningTopo is a topology optimization extension for Blender 5.3 or newer. It needs nothing but Blender itself (`bpy`, `gpu`, `numpy`).

## Commands

Run these from the repository's folder. `blender` is Blender's own program; on Windows it is usually
`C:\Program Files\Blender Foundation\Blender 5.3\blender.exe`.

```
blender -b --factory-startup -P tests/run_tests.py                    # all tests, about two minutes
blender -b --factory-startup -P tests/run_tests.py -- areas views     # only tests/test_areas.py and test_views.py
blender --command extension build                                     # makes the zip
blender --command extension validate lightning_topo-<version>.zip
blender -b --factory-startup -P docs/make_gifs.py                     # the README's GIFs
blender -b --factory-startup -P store/make_pictures.py                # the icon and wide picture
```

The tests need a graphics card. Always pass `--factory-startup`, so they never touch someone's own Blender settings.

## Where things are

| Path | What is in it |
| --- | --- |
| `run.py` | One run, from the marked areas to the finished part |
| `jobs.py` | The background thread and `@on_main` |
| `forecast.py` | Voxel count, time estimate, and the coarse-then-fine plan |
| `simulation/` | The math. `gpu_solver.py` drives the shaders in `shaders.py`; `helper_grids.py` holds those of its two bigger grids; on Macs `mac_solver.py` takes its place, with its own shaders, and `metal.py` rewrites the rest; `optimizer.py` moves the material |
| `scene/` | Finds the marked areas, picks sizes, and turns objects into voxels |
| `result/` | Turns voxels back into a mesh, with colors, views and history |
| `ui/` | Panel, buttons, settings, examples and drawing in the 3D view |
| `words.py` | Names and colors of the areas |
| `docs/`, `store/`, `tests/` | Not in the zip |

## Rules

- **Threads:** a run works in a background thread that may only do sums with numpy. Anything that uses `bpy` or `gpu`
  goes in a function marked `@on_main`. `tests/test_threads.py` fails if this is broken.
- **Units:** the math is in millimeters and newtons. Convert with `unit()` and `world()` from `scene/lookup.py`.
- **Drawing:** a job draws on a second thread, `draw()` in `jobs.py`, while the next step is solved. Read what it needs from the
  card first, as `fresh_stress()` does. Helper threads get at Blender through `helping(job)` and `@on_main`.
- **Reading from the card:** use `read_back()`. With Vulkan, reading a big buffer directly is 200 times slower.
- **Numpy:** Blender's numpy has no fast library behind it. Keep big matrix products and inverses on the card.
- **Finding objects:** look in the current scene with `role_objects()` and `in_scene()`, never in all of `bpy.data`.
- **Graphics card first:** never fall back to the processor by yourself. The user has to uncheck "Use graphics card".
- **Macs:** Blender's Metal has no `shared` memory, `precise` or `outerProduct`. `metal.py` replaces them, so a shader that
  adds up in a new way needs a Metal version there too. `tests/test_card.py` checks the answers.
  `MacSolver` must give the same parts as `GpuSolver`: when you change what a shader works out, change it in both. It reads
  and writes less memory, sends many turns at once, and inverts on the processor, where a Mac's numpy is fast.
- **Shader numbers:** pass plain `float` and `int` to the shaders. Blender refuses numpy's.
- **Old files:** scenes from earlier versions must still open. Keep the names of settings, `to_...` properties and collections.
- **Speed matters:** time a change before and after, in a real Blender window as well as in the background.

## Style

- Files of about 300 lines or less, each starting with the SPDX line and a one-line description.
- Text in the panel is for beginners: short, plain words, no jargon, no full stop at the end of a line.
- No minified or obfuscated code, no network access, no writing into the extension's own folder. Blender's
  [extension rules](https://extensions.blender.org/terms-of-service/) forbid them.

## Adding an example

Add it to `EXAMPLES` in `ui/examples.py`, in millimeters. The panel and `tests/test_examples.py` pick it up by themselves.

## Releasing

Raise `version` in `blender_manifest.toml`, run all the tests, build, and validate the zip. Keep `store/listing.md` true to what the
version does. `schema_version` belongs to Blender: leave it alone.
