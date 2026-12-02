"""Draw the convex solids in the Geomega test geometry used by create_response.ipynb."""
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial import ConvexHull


def _world_vertices(volume, root):
    """Transform ROOT's drawing mesh from this solid's local axes to world cm."""
    shape = volume.GetShape().GetRootShape()
    points = np.empty((shape.GetNmeshVertices(), 3), dtype=np.float64)
    shape.SetPoints(points.ravel())

    for point in points:
        world_point = volume.GetPositionInWorldVolume(root.MVector(*point))
        point[:] = [world_point.GetX(), world_point.GetY(), world_point.GetZ()]
    return points


def plot_mass_model(setup_path, selected_detector):
    """Render the four scintillators and the passive block from their loaded geometry."""
    import ROOT

    library = Path(os.environ["MEGALIB"]) / "lib/libMEGAlib.so"
    if ROOT.gSystem.Load(str(library)) < 0:
        raise RuntimeError(f"Unable to load {library}")
    ROOT.MGlobal().Initialize()
    geometry = ROOT.MDGeometryQuest()
    if not geometry.ScanSetupFile(str(setup_path)):
        raise ValueError(f"Unable to load {setup_path}")
    world = geometry.GetWorldVolume()

    fig = plt.figure(figsize=(10, 5.3), layout="constrained")
    oblique = fig.add_subplot(1, 2, 1, projection="3d", proj_type="ortho")
    plan = fig.add_subplot(1, 2, 2)
    elevation, azimuth = 25, -130
    el, az = np.deg2rad([elevation, azimuth])
    toward_viewer = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    light_direction = np.array([-1., -0.5, 1.]) / 1.5
    colors = {"selected": "#147066", "detector": "#72bdb1", "passive": "#cc8040"}
    faces, face_colors, vertices = [], [], []

    # All five solids in this setup are convex daughters of the vacuum world.
    for i in range(world.GetNDaughters()):
        volume = world.GetDaughterAt(i)
        points = _world_vertices(volume, ROOT)
        vertices.append(points)
        detector = str(volume.GetDetector().GetName()) if volume.IsDetectorVolume() else None
        if detector == selected_detector:
            color = colors["selected"]
        elif detector is not None:
            color = colors["detector"]
        else:
            color = colors["passive"]

        # The hull tessellates each cylinder or box. Shade by its outward normals.
        hull = ConvexHull(points)
        normals = hull.equations[:, :3]
        visible = normals @ toward_viewer > 0
        brightness = 0.77 + 0.23 * np.maximum(0, normals[visible] @ light_direction)
        faces.extend(points[hull.simplices[visible]])
        face_colors.extend(brightness[:, None] * to_rgb(color))

        # The top view uses the same world vertices and preserves the x/y scale.
        xy = points[:, :2]
        outline = xy[ConvexHull(xy).vertices]
        plan.add_patch(Polygon(outline, facecolor=color, edgecolor="#33423f"))
        center = (outline.min(axis=0) + outline.max(axis=0)) / 2
        if detector is not None:
            plan.text(*center, detector, ha="center", va="center", weight="bold",
                      color="white" if detector == selected_detector else "#163a35")
        else:
            plan.annotate(str(volume.GetMaterial().GetName()), xy=center,
                          xytext=(center[0] - 0.6, center[1] + 8), ha="center",
                          arrowprops={"arrowstyle": "-", "color": "#693a19"},
                          color="#693a19")

    # One collection depth-sorts faces across different volumes in the oblique view.
    oblique.add_collection3d(Poly3DCollection(faces, facecolors=face_colors, edgecolors=face_colors,
                                              linewidths=0.4))
    mins = np.vstack(vertices).min(axis=0) - 1
    maxs = np.vstack(vertices).max(axis=0) + 1
    oblique.set(xlim=(mins[0], maxs[0]), ylim=(mins[1], maxs[1]), zlim=(mins[2], maxs[2]),
                xlabel="X (cm)", ylabel="Y (cm)", title="Oblique view")
    oblique.text2D(0.035, 0.70, "Z (cm)", transform=oblique.transAxes, ha="left")
    oblique.set_box_aspect(maxs - mins, zoom=0.90)
    oblique.set(xticks=[-10, -5, 0, 5, 10], yticks=[-10, -5, 0, 5, 10], zticks=[-5, 0, 5])
    oblique.view_init(elev=elevation, azim=azimuth)
    plan.set(aspect="equal", xlabel="X (cm)", ylabel="Y (cm)", title="Viewed from +Z")
    plan.set_xlim(mins[0] - 1, maxs[0] + 2)
    plan.set_ylim(mins[1], maxs[1])
    plan.set_axisbelow(True)
    plan.grid(alpha=0.20)
    fig.legend(handles=[
        Patch(color=colors["selected"], label=f"{selected_detector} (CsI)"),
        Patch(color=colors["detector"], label="Other CsI detectors"),
        Patch(color=colors["passive"], label="Aluminium spacecraft block"),
    ], loc="outside lower center", ncols=3, frameon=False)
    return fig
