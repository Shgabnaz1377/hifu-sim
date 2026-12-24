"""Figures: the lesion contour sits on the cells it outlines."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from hifu_sim import PML, Grid
from hifu_sim.plotting import thermal_figure
from hifu_sim.solver import CWResult
from hifu_sim.thermal import ThermalResult


def _results(axisymmetric):
    grid = Grid(60, 40, 1e-4, axisymmetric=axisymmetric)
    z = np.zeros(grid.shape)
    cw = CWResult(grid, PML(5), 1e6, z, z, z, z, z, 1e-8, 1, 0.0, "numpy")
    dose = np.zeros(grid.shape)
    dose[20:30, 0:6] = 500.0  # x from 2.0 to 3.0 mm, y (or r) from 0 to 0.6 mm
    th = ThermalResult(np.zeros(2), np.full(2, 37.0), (0, 0), z + 37.0, z + 37.0, z + 37.0,
                       dose, 0.1, 1.0)
    return cw, th


@pytest.mark.parametrize("axisymmetric", [False, True])
def test_lesion_contour_sits_on_the_cells_it_outlines(axisymmetric):
    cw, th = _results(axisymmetric)
    fig = thermal_figure(cw, th)
    ax = fig.axes[0]
    contour = next(c for c in ax.collections if hasattr(c, "get_paths") and c.get_paths()
                   and type(c).__name__.endswith("ContourSet"))
    verts = np.concatenate([p.vertices for p in contour.get_paths() if len(p.vertices)])
    # 240 on the 0 -> 500 step lies 0.48 of a cell from the outer (0) centre
    edge_lo = 1.95 + 0.48 * 0.1
    edge_hi = 3.05 - 0.48 * 0.1
    assert verts[:, 0].min() == pytest.approx(edge_lo, abs=1e-9)
    assert verts[:, 0].max() == pytest.approx(edge_hi, abs=1e-9)
    if axisymmetric:  # mirrored about the axis
        assert verts[:, 1].min() == pytest.approx(-verts[:, 1].max(), abs=1e-9)
