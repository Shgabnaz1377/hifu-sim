"""Power-law absorption (constant + bulk-viscosity split) and harmonic-aware heating."""

import math

import numpy as np
import pytest

from hifu_sim import PML, Grid, Medium, Simulation, cw_waveform, plane_source
from hifu_sim.solver import split_absorption

from .helpers import lock_in

C0, F0, ALPHA = 1500.0, 1e6, 20.0


def test_split_matches_power_law_at_f0_and_fit_harmonic():
    alpha = np.array([10.0, 10.0, 10.0])
    y = np.array([1.0, 1.5, 2.0])
    a0, a2 = split_absorption(alpha, y, "power_law", 3.0)
    np.testing.assert_allclose(a0 + a2, alpha)  # exact at f0
    np.testing.assert_allclose(a0 + 9 * a2, alpha * 3**y)  # exact at 3 f0
    np.testing.assert_allclose(a0[-1], 0.0, atol=1e-12)  # y = 2 is purely viscous
    c0, c2 = split_absorption(alpha, y, "constant")
    np.testing.assert_array_equal(c0, alpha)
    np.testing.assert_array_equal(c2, 0.0)


def _measured_alpha(y: float, harmonic: int, model: str = "power_law") -> tuple[float, float]:
    """Attenuation [Np/m] of a plane wave at ``harmonic * F0`` in a medium fitted at F0."""
    f = harmonic * F0
    dx = C0 / f / 20
    grid = Grid(round(0.03 / dx), 2, dx)
    medium = Medium.uniform(grid, C0, 1000.0, alpha=ALPHA, alpha_power=y)
    sim = Simulation(grid, medium, F0, pml=PML(30, thickness_y=0), backend="numpy",
                     absorption=model, dt=0.3 * dx / C0)
    sim.add_source(plane_source(grid, 5e-3, 1e3, cw_waveform(f, 3)))
    i1, i2 = grid.index_of(8e-3, 0.0)[0], grid.index_of(20e-3, 0.0)[0]
    idx = [np.ravel_multi_index((i, 0), grid.shape) for i in (i1, i2)]
    t_end = 3 / f + 1.3 * grid.size[0] / C0 + 6 / f
    t, traces = sim.record(math.ceil(t_end / sim.dt), idx)
    amps = lock_in(traces, t, f, 4)
    measured = -math.log(abs(amps[1]) / abs(amps[0])) / (grid.x[i2] - grid.x[i1])
    return measured, float(sim.alpha_at(f)[0, 0])


@pytest.mark.parametrize("harmonic", [1, 2, 3])
def test_tissue_like_power_law(harmonic):
    measured, model = _measured_alpha(1.1, harmonic)
    assert measured == pytest.approx(model, rel=1.5e-2)
    if harmonic in (1, 3):  # the fit points
        assert model == pytest.approx(ALPHA * harmonic**1.1, rel=1e-12)


@pytest.mark.parametrize("harmonic", [2, 4])
def test_water_like_square_law_at_every_frequency(harmonic):
    measured, model = _measured_alpha(2.0, harmonic)
    assert model == pytest.approx(ALPHA * harmonic**2, rel=1e-12)
    assert measured == pytest.approx(model, rel=2e-2)


def test_constant_model_attenuates_harmonics_like_the_fundamental():
    measured, model = _measured_alpha(1.1, 2, model="constant")
    assert model == ALPHA
    assert measured == pytest.approx(ALPHA, rel=1.5e-2)


def test_linear_heat_source_is_two_alpha_i():
    grid = Grid(300, 2, 1e-4)
    medium = Medium.uniform(grid, C0, 1000.0, alpha=ALPHA)
    sim = Simulation(grid, medium, F0, pml=PML(30, thickness_y=0), backend="numpy")
    sim.add_source(plane_source(grid, 4e-3, 1e3, cw_waveform(F0)))
    result = sim.run_cw()
    np.testing.assert_allclose(sim.heat_source(result), 2 * ALPHA * result.intensity,
                               rtol=1e-12)


def test_nonlinear_heat_equals_lost_acoustic_power():
    """Energy balance of a distorting, absorbed plane wave: the heat deposited between
    two planes equals the drop in acoustic intensity between them."""
    dx = 2.5e-5
    grid = Grid(round(0.04 / dx), 2, dx)
    medium = Medium.uniform(grid, C0, 1000.0, alpha=ALPHA, alpha_power=1.1, nonlinearity=3.6)
    sim = Simulation(grid, medium, F0, pml=PML(40, thickness_y=0), backend="numpy",
                     nonlinear=True, absorption="power_law")
    sim.add_source(plane_source(grid, 2e-3, 2e6, cw_waveform(F0, 3)))
    result = sim.run_cw(harmonics=6)
    q = sim.heat_source(result)[:, 0]
    i1, i2 = grid.index_of(10e-3, 0.0)[0], grid.index_of(30e-3, 0.0)[0]
    heat = float(np.sum(q[i1:i2]) * dx)
    lost = float(result.intensity[i1, 0] - result.intensity[i2, 0])
    assert heat == pytest.approx(lost, rel=2e-2)
    # harmonics add heating: more than 2 alpha(f0) I_1 alone
    linear_estimate = 2 * ALPHA * result.amplitude[i1:i2, 0] ** 2 / (2 * 1000.0 * C0)
    assert heat > 1.01 * float(np.sum(linear_estimate) * dx)


def test_unstable_viscosity_rejected():
    grid = Grid(50, 2, 1e-4)
    medium = Medium.uniform(grid, C0, 1000.0, alpha=1e7, alpha_power=2.0)
    with pytest.raises(ValueError, match="viscous"):
        Simulation(grid, medium, F0, pml=PML(5, thickness_y=0), absorption="power_law")


def test_unknown_model_rejected():
    grid = Grid(50, 2, 1e-4)
    with pytest.raises(ValueError, match="absorption"):
        Simulation(grid, Medium.uniform(grid, C0, 1000.0), F0, absorption="fractional")


@pytest.mark.parametrize("backend", ["naive", "numba"])
@pytest.mark.parametrize("axisymmetric", [False, True])
def test_viscous_backends_agree(backend, axisymmetric):
    if backend == "numba":
        pytest.importorskip("numba")
    out = {}
    for b in ("numpy", backend):
        grid = Grid(40, 30, 1e-4, axisymmetric=axisymmetric)
        rng = np.random.default_rng(3)
        medium = Medium.uniform(grid, C0, 1000.0, alpha=50.0, alpha_power=1.5)
        medium.density += rng.uniform(0, 500, grid.shape)
        sim = Simulation(grid, medium, F0, pml=PML(5), backend=b, absorption="power_law")
        sim.set_initial_pressure(rng.standard_normal(grid.shape))
        sim.run(30)
        out[b] = sim.pressure
    np.testing.assert_allclose(out[backend], out["numpy"], rtol=0,
                               atol=1e-11 * np.abs(out["numpy"]).max())
