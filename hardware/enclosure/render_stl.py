"""Render the enclosure STL files to the PNGs in renders/.

Run from the project root:
    python hardware/enclosure/render_stl.py

Needs numpy and matplotlib (pip install matplotlib). The STLs are stored in
print orientation (flat on the bed); they are rotated here so they stand as
they do when mounted on a wall.
"""
import pathlib
import struct

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
FILAMENT = np.array([0.18, 0.49, 0.36])
LIGHT = np.array([0.4, -0.6, 0.7]) / np.linalg.norm([0.4, -0.6, 0.7])


def load_stl(path):
    """Return an (n, 3, 3) array of triangles from a binary or ASCII STL."""
    data = pathlib.Path(path).read_bytes()
    count = struct.unpack("<I", data[80:84])[0] if len(data) >= 84 else 0
    if len(data) == 84 + 50 * count:
        record = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        return np.frombuffer(data[84:], dtype=record, count=count)["v"].astype(float)
    vertices = [
        [float(x) for x in line.split()[1:4]]
        for line in data.decode(errors="ignore").splitlines()
        if line.strip().startswith("vertex")
    ]
    return np.array(vertices).reshape(-1, 3, 3)


def render(stl, out, elev, azim, standing=False):
    tri = load_stl(HERE / stl)
    if standing:  # x stays width, print-bed z becomes depth, y becomes up
        tri = tri[..., [0, 2, 1]]

    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    shade = 0.35 + 0.65 * np.clip(np.abs(normals @ LIGHT), 0, 1)
    colors = np.clip(FILAMENT * shade[:, None] + 0.15 * shade[:, None], 0, 1)

    fig = plt.figure(figsize=(6, 6), dpi=150)
    ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Poly3DCollection(tri, facecolors=colors, edgecolors="none"))
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()

    out_path = HERE / "renders" / out
    out_path.parent.mkdir(exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"wrote {out_path.relative_to(HERE)}")


if __name__ == "__main__":
    render("SmartSort_housing.stl", "housing-front.png", elev=15, azim=-60, standing=True)
    render("SmartSort_housing.stl", "housing-back.png", elev=15, azim=120, standing=True)
    render("SmartSort_cover.stl", "cover.png", elev=15, azim=120, standing=True)
    render("SmartSort_wall_plate.stl", "wall-plate.png", elev=15, azim=-60, standing=True)
