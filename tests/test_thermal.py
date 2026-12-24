"""CEM43 thermal dose and the Pennes bioheat solver vs closed-form solutions."""

import dataclasses
import math

import numpy as np
import pytest

from hifu_sim import (
    BioheatSolver,
    Grid,
    Medium,
    absorbed_power_density,
    cem43,
    cem43_rate,
    kernels,
)
from hifu_sim.thermal import BLOOD_SPECIFIC_HEAT, UNLIMITED_DT


@pytest.mark.parametrize(
    ("temp", "expected"),
    [(43.0, 1.0), (44.0, 2.0), (46.0, 8.0), (42.0, 0.25), (41.0, 0.0625), (37.0, 0.25**6)],
)
def test_cem43_one_minute_at_constant_temperature(temp, expected):
    history = np.full(600, temp)  # 60 s sampled every 0.1 s
    assert float(cem43(history, dt=0.1)) == pytest.approx(expected, rel=1e-12)


def test_cem43_is_additive_and_vectorised():
    hist = np.concatenate([np.full(60, 44.0), np.full(120, 50.0)])  # 1 min @44, 2 min @50
    assert float(cem43(hist, 1.0)) == pytest.approx(2.0 + 2 * 2**7)
    stacked = np.stack([hist, np.full(180, 43.0)], axis=1)
    np.testing.assert_allclose(cem43(stacked, 1.0), [2.0 + 2 * 2**7, 3.0])


def test_cem43_rate_switches_base_at_43():
    np.testing.assert_allclose(cem43_rate([42.0, 43.0, 45.0]), [0.25, 1.0, 4.0])


def test_absorbed_power():
    assert float(absorbed_power_density(np.array(5.0), np.array(1e4))) == pytest.approx(1e5)


def _uniform_tissue(n=12, perfusion=0.0):
    grid = Grid(n, n, 1e-3)
    medium = Medium.homogeneous(grid, "soft_tissue")
    medium.perfusion[...] = perfusion
    return grid, medium


def test_pennes_uniform_heating_without_losses():
    grid, medium = _uniform_tissue()
    q = 2e5
    res = BioheatSolver(grid, medium).simulate(
        np.full(grid.shape, q), heating_time=10.0, dt=0.05, conduction=False
    )
    rho_c = medium.density[0, 0] * medium.specific_heat[0, 0]
    assert res.temperature_end_of_heating[5, 5] == pytest.approx(37.0 + q * 10.0 / rho_c)


def test_pennes_perfusion_exponential_approach():
    """dT/dt = (Q - w c_b (T - Ta)) / (rho C)  =>  T - Ta = Q/(w c_b) (1 - e^{-t/tau})."""
    grid, medium = _uniform_tissue(perfusion=2.0)
    q, dt, t_heat = 5e5, 0.01, 60.0
    res = BioheatSolver(grid, medium).simulate(
        np.full(grid.shape, q), heating_time=t_heat, dt=dt, conduction=False
    )
    w = 2.0 * BLOOD_SPECIFIC_HEAT
    rho_c = medium.density[0, 0] * medium.specific_heat[0, 0]
    expected = q / w * (1 - math.exp(-w * t_heat / rho_c))
    assert res.temperature_end_of_heating[3, 3] - 37.0 == pytest.approx(expected, rel=1e-3)


def test_heat_conduction_conserves_energy_and_spreads_as_diffusion():
    """A Gaussian hot spot keeps its heat and its variance grows as s0^2 + 2 kappa t."""
    grid = Grid(81, 81, 2e-4)
    medium = Medium.homogeneous(grid, "soft_tissue")
    medium.perfusion[...] = 0.0
    solver = BioheatSolver(grid, medium)
    xx, yy = grid.mesh()
    cx = cy = grid.x[40]
    s0 = 4 * grid.dx
    dt = solver.stable_dt()
    q = 1e8 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s0**2))
    t_cool = 1.0
    res = solver.simulate(q, heating_time=dt, cooling_time=t_cool, dt=dt)

    rho_c = medium.density[0, 0] * medium.specific_heat[0, 0]
    kappa = medium.thermal_conductivity[0, 0] / rho_c
    rise = res.temperature_final - 37.0
    deposited = q.sum() * res.heating_time * grid.dx**2
    stored = rho_c * rise.sum() * grid.dx**2
    assert stored == pytest.approx(deposited, rel=1e-2)

    var = (rise * (xx - cx) ** 2).sum() / rise.sum()
    elapsed = res.times[-1] - 0.5 * res.heating_time
    assert var == pytest.approx(s0**2 + 2 * kappa * elapsed, rel=3e-2)


def test_unstable_thermal_step_rejected():
    grid, medium = _uniform_tissue()
    solver = BioheatSolver(grid, medium)
    with pytest.raises(ValueError, match="stability"):
        solver.simulate(np.zeros(grid.shape), 1.0, dt=10 * solver.stable_dt())


def test_axisymmetric_conduction_matches_3d_gaussian():
    """On the (x, r) grid a Gaussian hot spot spreads as the 3D heat kernel:
    variance s0^2 + 2 kappa t per axis, peak scaled by (s0^2 / s^2)^(3/2), heat conserved."""
    grid = Grid(81, 50, 2e-4, axisymmetric=True)
    medium = Medium.homogeneous(grid, "soft_tissue")
    medium.perfusion[...] = 0.0
    solver = BioheatSolver(grid, medium)
    xx, rr = grid.mesh()
    cx = grid.x[40]
    s0 = 4 * grid.dx
    amp = 10.0
    rise0 = amp * np.exp(-((xx - cx) ** 2 + rr**2) / (2 * s0**2))
    t_cool = 1.0
    res = solver.simulate(
        np.zeros(grid.shape), heating_time=0.0, cooling_time=t_cool,
        initial_temperature=37.0 + rise0,
    )
    assert res.times[-1] == pytest.approx(t_cool, rel=1e-12)
    rho_c = medium.density[0, 0] * medium.specific_heat[0, 0]
    kappa = medium.thermal_conductivity[0, 0] / rho_c
    vol = grid.cell_volumes()
    rise = res.temperature_final - 37.0
    assert (rise * vol).sum() == pytest.approx((rise0 * vol).sum(), rel=1e-3)
    s2 = s0**2 + 2 * kappa * t_cool
    second_moment = (rise * vol * ((xx - cx) ** 2 + rr**2)).sum() / (rise * vol).sum()
    assert second_moment == pytest.approx(3 * s2, rel=1e-2)
    assert rise.max() == pytest.approx(amp * (s0**2 / s2) ** 1.5, rel=1e-2)


def test_heating_and_cooling_end_exactly_on_time():
    grid, medium = _uniform_tissue()
    q = 2e5
    res = BioheatSolver(grid, medium).simulate(
        np.full(grid.shape, q), heating_time=1.0, cooling_time=0.7, dt=0.3, conduction=False
    )
    assert res.heating_time == pytest.approx(1.0, rel=1e-12)
    assert res.times[-1] == pytest.approx(1.7, rel=1e-12)
    assert np.all(res.times[1:] > res.times[:-1])
    rho_c = medium.density[0, 0] * medium.specific_heat[0, 0]
    assert res.temperature_end_of_heating[5, 5] == pytest.approx(37.0 + q / rho_c)


@pytest.mark.parametrize(
    ("duty", "period", "dt"),
    [(0.3, None, 0.05), (0.25, 0.4, 0.05), (0.37, 0.23, 0.05), (0.5, 0.01, 0.03)],
)
def test_pulsed_heating_delivers_duty_cycle_times_energy(duty, period, dt):
    """Pulses that do not line up with the steps still deliver exactly Q times the on-time."""
    grid, medium = _uniform_tissue()
    q, t_heat = 2e5, 3.0
    res = BioheatSolver(grid, medium).simulate(
        np.full(grid.shape, q), heating_time=t_heat, dt=dt, conduction=False,
        duty_cycle=duty, pulse_period=period,
    )
    rho_c = medium.density[0, 0] * medium.specific_heat[0, 0]
    if period is None:
        on_time = duty * t_heat
    else:  # whole periods plus the on part of the last, partial one
        n_full = math.floor(t_heat / period)
        on_time = n_full * duty * period + min(t_heat - n_full * period, duty * period)
    expected = 37.0 + q * on_time / rho_c
    assert res.temperature_end_of_heating[5, 5] == pytest.approx(expected, rel=1e-9)


def test_pulses_produce_sawtooth_temperature():
    grid, medium = _uniform_tissue()
    q = 2e5
    res = BioheatSolver(grid, medium).simulate(
        np.full(grid.shape, q), heating_time=2.0, dt=0.01, conduction=False,
        duty_cycle=0.5, pulse_period=1.0,
    )
    rise = np.diff(res.probe_temperature)
    on = res.times[1:] - 1e-9
    heating_steps = (on % 1.0) < 0.5
    assert np.all(rise[heating_steps & (res.times[1:] <= 2.0)] > 0)
    assert np.allclose(rise[~heating_steps & (res.times[1:] <= 2.0)], 0.0)


def test_pulse_settings_validated():
    grid, medium = _uniform_tissue()
    solver = BioheatSolver(grid, medium)
    with pytest.raises(ValueError, match="duty_cycle"):
        solver.simulate(np.zeros(grid.shape), 1.0, duty_cycle=1.5)
    with pytest.raises(ValueError, match="pulse_period"):
        solver.simulate(np.zeros(grid.shape), 1.0, duty_cycle=0.5, pulse_period=0.0)
    with pytest.raises(ValueError, match="wrong shape"):
        solver.simulate(np.zeros(grid.shape), 1.0, initial_temperature=np.zeros((3, 3)))


@pytest.mark.skipif(not kernels.NUMBA_AVAILABLE, reason="numba not installed")
@pytest.mark.parametrize("axisymmetric", [False, True])
def test_numba_bioheat_matches_numpy(axisymmetric):
    grid = Grid(40, 30, 2e-4, axisymmetric=axisymmetric)
    medium = Medium.homogeneous(grid, "soft_tissue")
    medium.thermal_conductivity[25:, :] = 0.2  # a fat-like layer: interface fluxes
    medium.perfusion[:, 20:] = 0.0
    xx, yy = grid.mesh()
    q = 2e8 * np.exp(-((xx - grid.x[20]) ** 2 + (yy - grid.y[3]) ** 2) / (2 * (5 * grid.dx) ** 2))
    runs = {
        b: BioheatSolver(grid, medium, backend=b).simulate(
            q, heating_time=0.5, cooling_time=0.2, duty_cycle=0.6, pulse_period=0.1
        )
        for b in ("numpy", "numba")
    }
    a, b = runs["numpy"], runs["numba"]
    assert a.temperature_max.max() > 43.0  # the dose takes both branches of R
    for name in ("temperature_final", "temperature_max", "temperature_end_of_heating", "cem43"):
        np.testing.assert_allclose(getattr(b, name), getattr(a, name), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(b.probe_temperature, a.probe_temperature, rtol=1e-12)


def test_sonication_sequence_adds_up_and_matches_single():
    grid, medium = _uniform_tissue()
    solver = BioheatSolver(grid, medium)
    q1, q2 = np.full(grid.shape, 2e5), np.zeros(grid.shape)
    q2[5, 5] = 4e5
    res = solver.simulate_sequence(
        [(q1, 1.0), (np.zeros(grid.shape), 0.5), (q2, 0.7)], cooling_time=0.3, dt=0.2,
        conduction=False,
    )
    rho_c = medium.density[0, 0] * medium.specific_heat[0, 0]
    assert res.heating_time == pytest.approx(2.2)
    assert res.times[-1] == pytest.approx(2.5, rel=1e-12)
    assert np.all(np.diff(res.times) > 0)
    assert res.probe_index == (5, 5)  # largest total heat: 2e5*1 + 4e5*0.7
    assert res.temperature_final[5, 5] == pytest.approx(37.0 + (2e5 * 1.0 + 4e5 * 0.7) / rho_c)
    assert res.temperature_final[0, 0] == pytest.approx(37.0 + 2e5 / rho_c)

    one = solver.simulate(q1, heating_time=1.0, cooling_time=0.5)
    seq = solver.simulate_sequence([(q1, 1.0)], cooling_time=0.5)
    np.testing.assert_array_equal(one.temperature_final, seq.temperature_final)
    np.testing.assert_array_equal(one.cem43, seq.cem43)


def test_perfusion_shutdown_after_lethal_dose():
    """Perfusion holds the temperature at Ta + Q/(w c_b); once the dose passes the
    threshold the blood flow stops and the cell heats at Q/(rho C)."""
    grid, medium = _uniform_tissue(perfusion=200.0)  # strong flow: tau = rho C / w ~ 5 s
    w = 200.0 * BLOOD_SPECIFIC_HEAT
    q = w * 19.0  # plateau at 56 degC, where 240 CEM43 takes under 2 s
    solver = BioheatSolver(grid, medium)
    kwargs = dict(heating_time=30.0, dt=0.01, conduction=False)
    plain = solver.simulate(np.full(grid.shape, q), **kwargs)
    shut = solver.simulate(np.full(grid.shape, q), perfusion_shutdown=240.0, **kwargs)
    rho_c = medium.density[0, 0] * medium.specific_heat[0, 0]
    plateau = 37.0 + 19.0 * (1.0 - math.exp(-w * 30.0 / rho_c))
    assert plain.temperature_final[3, 3] == pytest.approx(plateau, rel=1e-3)
    slope = np.diff(shut.probe_temperature[-11:]) / 0.01
    np.testing.assert_allclose(slope, q / rho_c, rtol=1e-9)
    assert shut.temperature_final[3, 3] > plain.temperature_final[3, 3] + 10.0


@pytest.mark.skipif(not kernels.NUMBA_AVAILABLE, reason="numba not installed")
def test_numba_sequence_with_shutdown_matches_numpy():
    grid = Grid(30, 24, 2e-4, axisymmetric=True)
    medium = Medium.homogeneous(grid, "soft_tissue")
    xx, yy = grid.mesh()
    q1 = 3e8 * np.exp(-((xx - grid.x[12]) ** 2 + yy**2) / (2 * (4 * grid.dx) ** 2))
    q2 = 3e8 * np.exp(-((xx - grid.x[18]) ** 2 + yy**2) / (2 * (4 * grid.dx) ** 2))
    runs = [
        BioheatSolver(grid, medium, backend=b).simulate_sequence(
            [(q1, 0.4), (q2, 0.4)], cooling_time=0.2, perfusion_shutdown=240.0
        )
        for b in ("numpy", "numba")
    ]
    assert runs[0].cem43.max() > 240.0
    for name in ("temperature_final", "temperature_max", "cem43"):
        np.testing.assert_allclose(getattr(runs[1], name), getattr(runs[0], name), rtol=1e-11)


def test_sequence_validation():
    grid, medium = _uniform_tissue()
    solver = BioheatSolver(grid, medium)
    with pytest.raises(ValueError, match="at least one"):
        solver.simulate_sequence([])
    with pytest.raises(ValueError, match="non-negative"):
        solver.simulate_sequence([(np.zeros(grid.shape), -1.0)])


def test_continuing_a_run_reproduces_it_exactly():
    """Splitting heating in two, passing temperature and dose on, changes nothing."""
    grid = Grid(30, 24, 2e-4, axisymmetric=True)
    medium = Medium.homogeneous(grid, "soft_tissue")
    xx, yy = grid.mesh()
    q = 3e8 * np.exp(-((xx - grid.x[15]) ** 2 + yy**2) / (2 * (4 * grid.dx) ** 2))
    solver = BioheatSolver(grid, medium)
    dt = solver.stable_dt()
    kw = dict(dt=dt, perfusion_shutdown=240.0)
    whole = solver.simulate_sequence([(q, 40 * dt)], **kw)
    first = solver.simulate_sequence([(q, 25 * dt)], **kw)
    second = solver.simulate_sequence(
        [(q, 15 * dt)], initial_temperature=first.temperature_final,
        initial_dose=first.cem43, probe=whole.probe_index, **kw,
    )
    assert whole.cem43.max() > 240.0
    np.testing.assert_allclose(second.temperature_final, whole.temperature_final, rtol=1e-13)
    np.testing.assert_allclose(second.cem43, whole.cem43, rtol=1e-13)
    with pytest.raises(ValueError, match="dose map"):
        solver.simulate_sequence([(q, dt)], initial_dose=np.zeros((2, 2)))


@pytest.mark.parametrize("backend", ["numpy", "auto"])
def test_insulating_cells_heat_without_nan(backend):
    """Zero conductivity (an insulator) used to give 0/0 face conductivities."""
    g = Grid(10, 10, 1e-3)
    m = Medium.uniform(g, 1500.0, 1000.0)
    m.thermal_conductivity[:, :5] = 0.0
    q = np.zeros(g.shape)
    q[2, 2] = 1e6
    r = BioheatSolver(g, m, backend=backend).simulate(q, 1.0)
    assert np.all(np.isfinite(r.temperature_final))
    # an insulated, unperfused cell heats at q / (rho c)
    assert r.temperature_max[2, 2] - 37.0 == pytest.approx(1e6 / (1000.0 * 4180.0), rel=1e-12)


def test_no_conduction_and_no_perfusion_uses_a_finite_step():
    g = Grid(6, 6, 1e-3)
    m = Medium.uniform(g, 1500.0, 1000.0)
    m.thermal_conductivity[:] = 0.0
    bio = BioheatSolver(g, m)
    assert bio.stable_dt() == float("inf")
    r = bio.simulate(np.full(g.shape, 4.18e6), 2.0, cooling_time=1.0)
    assert r.dt == pytest.approx(UNLIMITED_DT)
    np.testing.assert_allclose(r.temperature_final, 39.0, rtol=1e-12)


def test_medium_rejects_bad_thermal_properties():
    g = Grid(6, 6, 1e-3)
    m = Medium.uniform(g, 1500.0, 1000.0)
    for name, value in (("thermal_conductivity", -1.0), ("perfusion", -1.0),
                        ("specific_heat", 0.0)):
        arrays = {name: np.full(g.shape, value)}
        with pytest.raises(ValueError):
            dataclasses.replace(m, **arrays)
