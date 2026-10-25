"""
Synthetic NAIP-style test map whose only important cells (NDVI <= 0.3) are four squares in the corners of the field.

    python maps/make_corner_map.py                          # map 200: 20 m squares, NDVI 0.12 inside, 0.55 outside
    python maps/make_corner_map.py --size 30 --id 201       # another variant

Writes csv/map_<id>_NAIP_grid_counts.csv in the format of the real NAIP maps (header x,y,count; 101 x 101 nodes at 1 m, x varying
fastest; the simulator keeps the nodes on its 2 m grid) and a preview image.
A square covers x < size or x > 100 - size, and the same for y, so --size 20 gives 10 x 10 simulator cells per corner.
"""
# --- repo root on sys.path (this file lives in a sub-package) ---
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))
# ---
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELD = 100


def corner_field(size, low, high, shape="corners", inner=24.0, outer=36.0):
    """(coords, values[101, 101]) with rows = y. shape: "corners" (four squares of side `size`), "ring" (a ring of radii inner..outer around the
    centre, the centre cut out) or "strips" (two full-height strips of width `size` at the left and right edges)."""
    coords = np.arange(0, FIELD + 1, 1.0)
    X, Y = np.meshgrid(coords, coords)
    if shape == "corners":
        inside = ((X < size) | (X > FIELD - size)) & ((Y < size) | (Y > FIELD - size))
    elif shape == "ring":
        radius = np.hypot(X - FIELD / 2, Y - FIELD / 2)
        inside = (radius >= inner) & (radius <= outer)
    elif shape == "strips":
        inside = (X < size) | (X > FIELD - size)
    else:
        raise ValueError(f"unknown shape {shape!r}")
    return coords, np.where(inside, low, high).astype(float)


def write_csv(path, coords, values):
    X, Y = np.meshgrid(coords, coords)
    rows = np.column_stack([X.ravel(), Y.ravel(), values.ravel()])        # x varies fastest, like the real maps
    np.savetxt(path, rows, delimiter=",", header="x,y,count", comments="", fmt=["%.1f", "%.1f", "%.8f"])


def preview(path, coords, values, description, threshold, start, map_id):
    fig, ax = plt.subplots(figsize=(6.4, 5.6), constrained_layout=True)
    im = ax.imshow(values, origin="lower", extent=(0, FIELD, 0, FIELD), cmap="RdYlGn", vmin=0.0, vmax=0.7, interpolation="nearest")
    ax.contour(coords, coords, values, levels=[threshold], colors="black", linewidths=1.4, linestyles="--")
    ax.plot(*start, marker="*", color="white", markeredgecolor="black", markersize=14, linestyle="none", label=f"start {start}")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Map {map_id} (NAIP format): important cells (NDVI < {threshold:g}) {description}")
    ax.title.set_fontsize(10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.colorbar(im, ax=ax, label="NDVI", shrink=0.85)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--id", type=int, default=200)
    p.add_argument("--shape", choices=("corners", "ring", "strips"), default="corners")
    p.add_argument("--size", type=float, default=20.0, help="corners: side of each square; strips: width of each strip (meters)")
    p.add_argument("--inner", type=float, default=24.0, help="ring: inner radius in meters")
    p.add_argument("--outer", type=float, default=36.0, help="ring: outer radius in meters")
    p.add_argument("--low", type=float, default=0.12, help="NDVI inside the squares (important)")
    p.add_argument("--high", type=float, default=0.55, help="NDVI everywhere else")
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--start", type=float, nargs=2, default=(50.0, 50.0), help="only used to mark the start in the preview")
    p.add_argument("--csv-dir", type=Path, default=ROOT / "csv")
    p.add_argument("--preview-dir", type=Path, default=None, help="default: Vizualization/corner_map_<id>")
    p.add_argument("--force", action="store_true", help="overwrite an existing map file")
    a = p.parse_args()

    out = a.csv_dir / f"map_{a.id}_NAIP_grid_counts.csv"
    if out.exists() and not a.force:
        raise SystemExit(f"{out} already exists; pass --force to overwrite it")
    coords, values = corner_field(a.size, a.low, a.high, a.shape, a.inner, a.outer)
    a.csv_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out, coords, values)
    description = {"corners": f"in the four {a.size:g} m corners", "ring": f"in a ring of radius {a.inner:g}-{a.outer:g} m (centre cut out)",
                   "strips": f"in two {a.size:g} m strips at the left and right edges"}[a.shape]
    image = (a.preview_dir or ROOT / "Vizualization" / f"corner_map_{a.id}") / f"map_{a.id}_NAIP_preview.png"
    preview(image, coords, values, description, a.threshold, tuple(a.start), a.id)
    important = int((values[::2, ::2] <= a.threshold).sum())
    print(f"wrote {out}\nwrote {image}\n{important} of {values[::2, ::2].size} simulator cells are important ({100 * important / values[::2, ::2].size:.1f}%)")


if __name__ == "__main__":
    main()
