# LightningTopo

A lightning-fast topology optimization extension for Blender.

Mark what is held still and what pushes on it, and it grows a light, organic part that carries the load.
The solver runs in compute shaders on your graphics card.

| Wall bracket | Heat sink | Airflow |
| --- | --- | --- |
| ![A wall bracket growing between a shelf and two wall pads](docs/bracket.gif) | ![A heat sink branching out from a hot chip](docs/heat-sink.gif) | ![A ball growing a tail that lowers its drag](docs/airflow.gif) |
| Blue works least, red works hardest | Red is hottest, blue is coolest | The arrows show the wind |

![A bowl that balances over a narrow foot, in Blender](store/preview-2.png)

## What it does

- **Strong:** parts that hold a load, such as brackets, hooks and tables. Optional balancing over a foot, and shapes that print without supports.
- **Heat:** branching shapes that carry heat away from a hot part, or to a cold side.
- **Airflow:** adds a nose and tail that lower an object's drag. Good for comparing shapes, not for exact drag numbers.
- Watch the shape grow, stop at any time, and improve it from where it stopped.
- Choose the strut radius: many thin struts, or a few thick ones.
- See it smooth, as voxels, or colored by stress. Put the stress colors in the part's material to render them.
- Every Optimize keeps the shape before it, in a history collection.
- Export to STL at the size you choose.

## Get started

1. Drag the extension's zip file into Blender.
2. In the 3D view, press **N** and open the **LightningTopo** tab.
3. Pick an example, then press **Optimize**.

For your own part, use **New** or **Selected** to mark the design space, the fixed areas and the loads.

## Requirements

Blender 5.3 or newer, and a graphics card with compute shaders. Tested on Windows with an NVIDIA RTX 2070,
and on macOS with an Apple M1. Linux and other graphics cards have not been tested yet.

Results are a design aid. Test a part before you trust it with anything that matters.

## Code

| Folder or file | What it does |
| --- | --- |
| `simulation/` | The math: solver, shaders, balance, printing without supports, wind tunnel |
| `scene/` | From Blender objects to voxels |
| `result/` | From densities back to a mesh, with its colors and history |
| `ui/` | Panel, buttons, settings, examples and viewport drawing |
| `run.py` | A run from start to finished part |
| `jobs.py` | The background thread that keeps Blender responsive |
| `old_files.py` | Looks after files made with early versions |
| `tests/` | Tests that run inside Blender |
| `docs/`, `store/` | Pictures, and what the extension's page needs |

Build the zip, or run the tests (they need a graphics card and take about two minutes):

```
blender --command extension build
blender -b --factory-startup -P tests/run_tests.py
```

Working on the code? Read [AGENTS.md](AGENTS.md) first.

## License

[GPL-3.0-or-later](LICENSE)
