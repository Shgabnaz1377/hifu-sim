"""The naive, NumPy and Numba kernels implement the same update."""

import warnings

import numpy as np
import pytest

from hifu_sim import PML, Grid, Medium, Simulation, kernels


def _random_medium(grid: Grid, seed: int = 1) -> Medium:
    rng = np.random.default_rng(seed)
    medium = Medium.uniform(grid, 1500.0, 1000.0, alpha=5.0)
    medium.sound_speed += rng.uniform(0, 1300, grid.shape)
    medium.density += rng.uniform(0, 850, grid.shape)
    medium.alpha += rng.uniform(0, 100, grid.shape)
    return medium


def _final_pressure(
    backend: str, shape=(64, 48), steps=40, order=2, axisymmetric=False, pml=8
) -> np.ndarray:
    grid = Grid(*shape, dx=1e-4, axisymmetric=axisymmetric)
    sim = Simulation(grid, _random_medium(grid), 1e6, pml=PML(pml), backend=backend,
                     order=order)
    sim.set_initial_pressure(np.random.default_rng(2).standard_normal(grid.shape))
    sim.run(steps)
    return sim.pressure


@pytest.mark.parametrize("axisymmetric", [False, True])
@pytest.mark.parametrize("order", [2, 4])
def test_naive_matches_numpy(order, axisymmetric):
    ref = _final_pressure("numpy", order=order, axisymmetric=axisymmetric)
    out = _final_pressure("naive", order=order, axisymmetric=axisymmetric)
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-12 * np.abs(ref).max())


@pytest.mark.parametrize("axisymmetric", [False, True])
@pytest.mark.parametrize("order", [2, 4])
def test_numba_matches_numpy(order, axisymmetric):
    pytest.importorskip("numba")
    kw = {"shape": (120, 90), "steps": 200, "order": order, "axisymmetric": axisymmetric}
    ref = _final_pressure("numpy", **kw)
    out = _final_pressure("numba", **kw)
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-10 * np.abs(ref).max())


def test_fourth_order_differs_from_second():
    a = _final_pressure("numpy", order=2)
    b = _final_pressure("numpy", order=4)
    assert np.abs(a - b).max() > 1e-3 * np.abs(a).max()


@pytest.mark.parametrize("order", [2, 4])
def test_tiny_grids(order):
    """Grids of 3 cells (the minimum) and 1-2 lateral cells step without errors."""
    for shape in [(3, 1), (3, 2), (5, 3)]:
        for backend in ("numpy", "naive"):
            out = _final_pressure(backend, shape=shape, steps=5, order=order, pml=0)
            assert np.all(np.isfinite(out))


def test_single_lateral_cell_grid():
    """ny == 1 (pure 1D) works and the lateral velocity stays zero."""
    grid = Grid(50, 1, dx=1e-4)
    sim = Simulation(grid, Medium.uniform(grid, 1500, 1000), 1e6, pml=PML(5, thickness_y=0),
                     backend="numpy")
    p0 = np.zeros(grid.shape)
    p0[25, 0] = 1.0
    sim.set_initial_pressure(p0)
    sim.run(10)
    assert np.all(sim.fields.uy == 0)
    assert np.abs(sim.pressure).max() > 0


def test_auto_backend_resolves():
    assert kernels.resolve_backend("auto") in ("numpy", "numba")
    assert kernels.resolve_backend("numpy") == "numpy"
    with pytest.raises(ValueError):
        kernels.resolve_backend("cuda")


def test_numba_request_falls_back_without_numba(monkeypatch):
    monkeypatch.setattr(kernels, "NUMBA_AVAILABLE", False)
    with pytest.warns(RuntimeWarning, match="falling back"):
        assert kernels.resolve_backend("numba") == "numpy"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert kernels.resolve_backend("auto") == "numpy"
