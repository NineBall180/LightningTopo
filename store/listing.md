# Listing for extensions.blender.org

Tags, tagline, license, version and permissions come from `blender_manifest.toml`. The page itself needs:

| Field | File |
| --- | --- |
| Icon (256 x 256 PNG) | `icon.png` |
| Featured image | `featured.png` |
| Preview 1, "Bridge at 5% material, colored by stress" | `preview-1.png` |
| Preview 2, "A bowl that balances over a narrow foot" | `preview-2.png` |
| Preview 3, "A shelf bracket in 3 seconds, then a skeletal one in 9, in real time" | `preview-3.mp4` |
| Preview 4, "A heat sink grows from a hot chip, in real time" | `preview-4.mp4` |
| Preview 5, "A round pole becomes a wing with 35% less drag, in real time" | `preview-5.mp4` |

## Description (paste this)

LightningTopo grows light, organic parts. Mark what is held still and what pushes on it, press **Optimize**, and material moves to where it does the most work. The solver runs in compute shaders on your graphics card, and you watch the shape grow in the 3D view.

### Fast

A shelf bracket made of 256,000 voxels takes 3.9 seconds, with the shape growing on screen. That is over 150 times faster than Blendtopo 1.4.8, which works on the processor, on the same bracket and computer (Ryzen 7 3800X, RTX 2070).

### Three goals

- **Strong:** parts that hold a load, such as brackets, hooks, bridges and tables.
- **Heat:** branching shapes that carry heat away from a hot part, or to a cold side.
- **Airflow:** a nose and tail around an object that lower its drag. Use it to compare shapes, not for exact drag numbers.

### What you can do

- Start from one of 11 examples, or mark your own objects as the design space, fixed areas and loads.
- Keep areas solid, or keep them empty for screws and tools.
- Push with a force, with pressure on every face, or with an object's own weight.
- Choose the strut radius: many thin struts, or a few thick ones.
- Balance a part over its foot, so it stands by itself.
- Ask for a shape that 3D prints without supports.
- Stop at any time, and improve the shape from where it stopped.
- See it smooth, as voxels, or colored by stress. Put the stress colors in the part's material to render them.
- Go back to earlier shapes, which are kept in their own collection.
- Export the finished part as an STL file.

### Get started

1. In the 3D view, press **N** and open the **LightningTopo** tab.
2. Pick an example.
3. Press **Optimize**.

### Good to know

- It needs Blender 5.3 or newer and a graphics card with compute shaders. If your card can't run it, Strong and Heat also work without: uncheck **Use graphics card** under Advanced. That is much slower.
- Tested on Windows with an NVIDIA RTX 2070, and on macOS with an Apple M1. Linux, and AMD and Intel cards have not been tested yet, so reports are welcome.
- It saves only the STL file you ask for, and never goes online. On NVIDIA cards it runs the driver's own `nvidia-smi` tool to see how much memory is free.
- Results are a design aid. Test a part before you trust it with anything that matters.
