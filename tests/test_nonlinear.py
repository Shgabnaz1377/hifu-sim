"""Quadratic nonlinearity: plane-wave harmonics vs the Fubini solution, the linear
limit, kernel agreement and the steady-state peak pressures."""

import math

import numpy as np
import pytest

from hifu_sim import PML, Grid, Medium, Simulation, cw_waveform, plane_source

from .test_kernels import _random_medium

F0, C0, RHO, BETA = 1e6, 1500.0, 1000.0, 3.6


def bessel_j(n: int, x: float) -> float:
    """J_n(x) from Bessel's integral (trapezoidal rule, exact to ~1e-12 here)."""
    tau = np.linspace(0.0, math.pi, 2001)
    w = np.full(tau.size, tau[1] - tau[0])
    w[[0, -1]] *= 0.5
    return float(np.cos(n * tau - x * np.sin(tau)) @ w / math.pi)


def fubini(n: int, sigma: float) -> float:
    """Harmonic n of a plane sinusoid before shock: B_n = 2 J_n(n sigma) / (n sigma)."""
    return 2.0 * bessel_j(n, n * sigma) / (n * sigma)


def _plane_wave(p0: float, nonlinear: bool = True, dx: float = 2e-5):
    grid = Grid(round(0.047 / dx), 2, dx)
    medium = Medium.uniform(grid, C0, RHO, 0.0, nonlinearity=BETA)
    pml = round(0.8e-3 / dx)
    sim = Simulation(grid, medium, F0, pml=PML(pml, thickness_y=0), cfl=0.3,
                     backend="numpy", nonlinear=nonlinear)
    x0 = float(grid.x[pml + 5])
    sim.add_source(plane_source(grid, x0, p0, cw_waveform(F0, 3)))
    return grid, x0, sim.run_cw(harmonics=4)


@pytest.fixture(scope="module")
def fubini_run():
    p0 = 3e6
    x_shock = RHO * C0**3 / (BETA * 2 * math.pi * F0 * p0)  # 49.7 mm
    grid, x0, result = _plane_wave(p0)
    return grid, x0, result, p0, x_shock


@pytest.mark.parametrize("sigma", [0.2, 0.4, 0.6, 0.8])
def test_harmonics_match_fubini(fubini_run, sigma):
    grid, x0, result, p0, x_shock = fubini_run
    i = int(np.argmin(np.abs(grid.x - (x0 + sigma * x_shock))))
    s = (grid.x[i] - x0) / x_shock
    measured = result.harmonics[:, i, 0] / p0
    assert measured[0] == pytest.approx(fubini(1, s), rel=1e-3)
    assert measured[1] == pytest.approx(fubini(2, s), rel=3e-3)
    assert measured[2] == pytest.approx(fubini(3, s), rel=5e-3)
    assert measured[3] == pytest.approx(fubini(4, s), rel=2e-2)


def test_peaks_preserved_before_steep_fronts(fubini_run):
    """Lossless distortion shears the waveform but keeps its peaks at +-p0.

    (With the second-order stencil the steep front's dispersion made the peak positive
    pressure overshoot by 8 % at sigma = 0.6 on this grid; at fourth order it stays put.)
    """
    grid, x0, result, p0, x_shock = fubini_run
    i = int(np.argmin(np.abs(grid.x - (x0 + 0.7 * x_shock))))
    assert result.peak_positive[i, 0] == pytest.approx(p0, rel=2e-2)
    assert -result.peak_negative[i, 0] == pytest.approx(p0, rel=2e-2)
    # energy has moved into harmonics: the fundamental is below p0
    assert result.amplitude[i, 0] < 0.99 * p0


def test_under_resolved_harmonics_warn():
    with pytest.warns(RuntimeWarning, match="points per wavelength"):
        _plane_wave(3e6, dx=1.5e-4)


def test_small_amplitude_is_linear():
    _, _, lin = _plane_wave(1e3, nonlinear=False, dx=5e-5)
    _, _, nl = _plane_wave(1e3, nonlinear=True, dx=5e-5)
    sl = lin.interior
    np.testing.assert_allclose(nl.amplitude[sl], lin.amplitude[sl], rtol=1e-4, atol=1e-3)
    assert np.max(nl.harmonics[1][sl]) < 1e-3 * 1e3


def test_intensity_includes_harmonics(fubini_run):
    """<p^2> / (rho c) = sum_n |p_n|^2 / (2 rho c) (Parseval over whole periods)."""
    grid, x0, result, _, x_shock = fubini_run
    i = int(np.argmin(np.abs(grid.x - (x0 + 0.6 * x_shock))))
    parseval = np.sum(result.harmonics[:, i, 0] ** 2) / (2 * RHO * C0)
    assert result.intensity[i, 0] == pytest.approx(parseval, rel=5e-3)


def _final_nl_pressure(backend: str, steps: int = 60) -> np.ndarray:
    grid = Grid(64, 48, 1e-4)
    medium = _random_medium(grid)
    sim = Simulation(grid, medium, F0, pml=PML(8), backend=backend, nonlinear=True)
    sim.set_initial_pressure(2e7 * np.random.default_rng(2).standard_normal(grid.shape))
    sim.run(steps)
    return sim.pressure


def test_nonlinear_kernels_agree():
    ref = _final_nl_pressure("numpy")
    np.testing.assert_allclose(_final_nl_pressure("naive"), ref, rtol=0,
                               atol=1e-12 * np.abs(ref).max())
    # the nonlinear term really does something at these amplitudes
    grid = Grid(64, 48, 1e-4)
    lin = Simulation(grid, _random_medium(grid), F0, pml=PML(8), backend="numpy")
    lin.set_initial_pressure(2e7 * np.random.default_rng(2).standard_normal(grid.shape))
    lin.run(60)
    assert np.abs(lin.pressure - ref).max() > 1e-3 * np.abs(ref).max()


def test_nonlinear_numba_matches_numpy():
    pytest.importorskip("numba")
    ref = _final_nl_pressure("numpy")
    np.testing.assert_allclose(_final_nl_pressure("numba"), ref, rtol=0,
                               atol=1e-10 * np.abs(ref).max())


def test_material_nonlinearity():
    from hifu_sim import MATERIALS

    assert MATERIALS["water"].nonlinearity == pytest.approx(3.6)
    assert MATERIALS["fat"].nonlinearity > MATERIALS["soft_tissue"].nonlinearity
    grid = Grid(10, 10, 1e-4)
    medium = Medium.from_regions(grid, "soft_tissue", [], 1e6)
    np.testing.assert_allclose(medium.beta, 1 + 6.6 / 2)


def test_harmonics_argument_validated():
    grid = Grid(40, 2, 1e-4)
    sim = Simulation(grid, Medium.uniform(grid, C0, RHO), F0, pml=PML(5, thickness_y=0))
    sim.add_source(plane_source(grid, 1e-3, 1.0, cw_waveform(F0)))
    with pytest.raises(ValueError, match="harmonics"):
        sim.run_cw(harmonics=0)


def test_pressure_beyond_the_model_limit_is_an_error():
    """At p = rho c^2 / (2 beta) the nonlinear factor 1 / (1 - 2 beta p / (rho c^2)) is
    singular; a run that gets there must not return numbers."""
    g = Grid(200, 4, 1e-4)
    sim = Simulation(g, Medium.uniform(g, 1500.0, 1000.0), 1e6,
                     pml=PML(20, thickness_y=0), nonlinear=True, backend="numpy")
    sim.add_source(plane_source(g, 0.005, 1e9, cw_waveform(1e6, 1)))
    with pytest.raises(RuntimeError, match="breaks down"):
        sim.run_cw(t_end=4e-5)
