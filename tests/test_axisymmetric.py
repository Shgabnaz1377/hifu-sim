"""Axisymmetric (3D) mode: spherical spreading, a focused bowl vs O'Neil and the
Rayleigh integral, energy bookkeeping, and the cylindrical bioheat operator."""

import math

import numpy as np
import pytest

from hifu_sim import (
    PML,
    ArcTransducer,
    BioheatSolver,
    BowlTransducer,
    Grid,
    Medium,
    Simulation,
    cw_waveform,
    focal_metrics,
    oneil_on_axis,
    point_source,
    width_at_level,
)
from hifu_sim.analysis import focal_plane_profile, rayleigh_bowl

F0 = 1e6
C0 = 1500.0
DX = 1e-4  # 15 points per wavelength


# ------------------------------------------------------------------ point source
@pytest.fixture(scope="module")
def axis_point_source():
    # Second order: a single-cell source *on* the axis is the one case the fourth-order
    # stencil handles poorly (about 8 % weak), because its mirror ghosts are chosen to
    # be accurate for smooth fields; extended sources such as bowls are unaffected.
    grid = Grid(240, 120, DX, axisymmetric=True)
    sim = Simulation(grid, Medium.uniform(grid, C0, 1000.0), F0, pml=PML(20), backend="numpy",
                     order=2)
    i0 = 120
    sim.add_source(point_source(grid, (grid.x[i0], grid.y[0]), 1e3, cw_waveform(F0, 3)))
    return grid, i0, sim.run_cw()


@pytest.mark.parametrize(("di", "dj"), [(40, 0), (70, 0), (-60, 0), (0, 45), (0, 75), (35, 35)])
def test_point_source_spreads_spherically(axis_point_source, di, dj):
    """A source cell on the axis is a 3D monopole: |p| = k A dr^2 cos(k dx/2) / (2 r).

    The cell is the disc of volume pi dr^2 dx; it injects S = 2 c A cos(k dx/2) / dx
    (cos(k dx/2) is the second-order source response), and the free-space Green's
    function exp(ikr) / (4 pi r) gives the expression.
    """
    grid, i0, result = axis_point_source
    k = 2 * math.pi * F0 / C0
    i, j = i0 + di, dj
    r = math.hypot(grid.x[i] - grid.x[i0], grid.y[j] - grid.y[0])
    response = math.cos(k * DX / 2)
    expected = k * 1e3 * DX**2 / (2 * r) * response
    assert result.amplitude[i, j] == pytest.approx(expected, rel=0.03)


def test_point_source_decays_as_one_over_r(axis_point_source):
    _, i0, result = axis_point_source
    near, far = result.amplitude[i0 + 30, 0], result.amplitude[i0 + 90, 0]
    assert near / far == pytest.approx(3.0, rel=0.01)


# ------------------------------------------------------------------ energy
def _gaussian_on_axis(pml: PML) -> Simulation:
    grid = Grid(160, 80, DX, axisymmetric=True)
    sim = Simulation(grid, Medium.uniform(grid, C0, 1000.0), F0, pml=pml, backend="numpy")
    xx, rr = grid.mesh()
    s = 3 * DX
    sim.set_initial_pressure(1e3 * np.exp(-((xx - grid.size[0] / 2) ** 2 + rr**2) / (2 * s**2)))
    return sim


def test_energy_trapped_in_rigid_cylinder():
    sim = _gaussian_on_axis(PML(0))
    sim.step()
    e0 = sim.energy()
    sim.run(round(40e-6 / sim.dt))
    assert sim.energy() == pytest.approx(e0, rel=3e-2)


def test_energy_leaves_through_pml():
    sim = _gaussian_on_axis(PML(20))
    sim.step()
    e0 = sim.energy()
    sim.run(round(40e-6 / sim.dt))
    assert sim.energy() / e0 < 1e-4


def test_radial_velocity_vanishes_on_axis():
    sim = _gaussian_on_axis(PML(20))
    sim.run(50)
    assert np.all(sim.fields.uy[:, 0] == 0.0)
    assert np.all(sim.velocity_y[:, 0] == 0.0)
    assert np.abs(sim.velocity_y).max() > 0


# ------------------------------------------------------------------ focused bowl
RADIUS = 0.03
APERTURE_DEG = 60.0
FOCUS = (0.034, 0.0)


def _bowl_run(steer=(0.0, 0.0)):
    grid = Grid.from_size(0.040, 0.020, DX, axisymmetric=True)
    bowl = BowlTransducer(F0, radius=RADIUS, aperture_deg=APERTURE_DEG, focus=FOCUS,
                          amplitude=1e5, n_elements=8, steer=steer)
    sim = Simulation(grid, Medium.uniform(grid, C0, 1000.0), F0, pml=PML(20), backend="numpy")
    sim.add_source(bowl.to_source(grid, C0))
    result = sim.run_cw()
    return bowl, result, focal_metrics(result, bowl)


@pytest.fixture(scope="module")
def bowl():
    return _bowl_run()


def _axis_from_apex(result, bowl):
    return result.grid.x - (bowl.focus[0] - bowl.radius)


def test_bowl_peak_gain_matches_oneil(bowl):
    tr, result, m = bowl
    theory = oneil_on_axis(_axis_from_apex(result, tr), F0, RADIUS, tr.aperture_radius, C0)
    assert m["focal_gain"] == pytest.approx(theory.max(), rel=5e-3)
    # O'Neil's maximum sits just in front of the focus and is a little above k h
    assert theory.max() >= tr.focal_gain_estimate(C0)


def test_bowl_on_axis_profile_matches_oneil(bowl):
    """Whole on-axis curve from 8 mm in front of the bowl to the end of the domain."""
    tr, result, _ = bowl
    z = _axis_from_apex(result, tr)
    keep = (z > 0.008) & (np.arange(z.size) < result.grid.nx - 20)
    theory = oneil_on_axis(z[keep], F0, RADIUS, tr.aperture_radius, C0)
    sim = result.amplitude[keep, 0] / tr.amplitude
    err = np.abs(sim - theory) / theory.max()
    # Fourth order with sub-cell source placement: 0.25 % worst, 0.12 % on average. (The
    # second-order scheme's 0.7 % phase-speed error shifts the near-field fringes enough
    # to give 8 % and 3 % here.)
    assert err.max() < 0.01
    assert err.mean() < 0.004


def test_bowl_focal_plane_matches_rayleigh_integral(bowl):
    tr, result, m = bowl
    i, _ = result.grid.index_of(*FOCUS)
    r = result.grid.y[:30]
    theory = rayleigh_bowl(_axis_from_apex(result, tr)[i], r, F0, RADIUS, tr.aperture_radius, C0)
    sim = result.amplitude[i, :30] / tr.amplitude
    main_lobe = r < 1.2e-3
    np.testing.assert_allclose(sim[main_lobe], theory[main_lobe], rtol=5e-3)

    def width(profile):
        return width_at_level(np.concatenate([profile[::-1], profile]), DX)

    assert width(sim) == pytest.approx(width(theory), rel=5e-3)
    # focal_metrics measures at the (pre-focal) peak plane, where the spot is narrower
    assert m["fwhm_lateral_m"] < width(theory)


def test_paraxial_focal_profile_is_close_to_rayleigh():
    a = RADIUS * math.sin(math.radians(APERTURE_DEG / 2))
    r = np.linspace(0, 2e-3, 81)
    exact = rayleigh_bowl(RADIUS, r, F0, RADIUS, a, C0)
    approx = focal_plane_profile(r, F0, RADIUS, a, C0) * exact[0]
    np.testing.assert_allclose(approx, exact, atol=0.03 * exact[0])


def test_oneil_tends_to_kh_at_focus():
    a = 0.02
    h = 0.04 - math.sqrt(0.04**2 - a**2)
    k = 2 * math.pi * F0 / C0
    near = oneil_on_axis([0.04 - 1e-7, 0.04, 0.04 + 1e-7], F0, 0.04, a, C0)
    np.testing.assert_allclose(near, k * h, rtol=1e-5)


def test_oneil_matches_rayleigh_on_axis():
    a = 0.015
    z = np.linspace(0.005, 0.05, 19)
    np.testing.assert_allclose(
        rayleigh_bowl(z, 0.0, F0, 0.03, a, C0),
        oneil_on_axis(z, F0, 0.03, a, C0),
        atol=1e-3 * oneil_on_axis(0.03, F0, 0.03, a, C0),
    )


def test_bowl_focus_on_axis_and_slightly_in_front(bowl):
    _, _, m = bowl
    assert m["peak_y_m"] < DX
    assert -0.1 * RADIUS <= m["axial_offset_m"] <= DX


def test_annular_array_steers_along_axis(bowl):
    _, _, m0 = bowl
    _, _, m = _bowl_run(steer=(-3e-3, 0.0))
    assert m["peak_x_m"] - m0["peak_x_m"] == pytest.approx(-3e-3, abs=0.6e-3)
    assert m["peak_y_m"] < DX


def test_bowl_surface_and_power():
    tr = BowlTransducer(F0, radius=0.04, aperture_deg=60, focus=(0.045, 0.0), amplitude=1e5)
    assert tr.aperture_radius == pytest.approx(0.02)
    assert tr.surface_area == pytest.approx(2 * math.pi * 0.04 * tr.dome_height)
    assert tr.acoustic_power(C0, 1000.0) == pytest.approx(1e10 * tr.surface_area / 3e6)


def test_bowl_rasterisation_weights():
    grid = Grid.from_size(0.04, 0.02, DX, axisymmetric=True)
    tr = BowlTransducer(F0, radius=RADIUS, aperture_deg=APERTURE_DEG, focus=FOCUS, n_elements=5)
    src = tr.to_source(grid, C0)
    assert src.weights.sum() == pytest.approx(RADIUS * math.radians(30) / DX, rel=1e-3)
    assert set(np.unique(src.element_ids)) == set(range(5))


@pytest.mark.parametrize("spacing", [2e-4, 5e-4, 1e-3])
@pytest.mark.parametrize("aperture", [20.0, 60.0])
def test_bowl_rasterisation_covers_the_true_surface_area(spacing, aperture):
    """The cells' rings add up to the cap area 2 pi R h, however coarse the grid."""
    grid = Grid.from_size(0.04, 0.02, spacing, axisymmetric=True)
    tr = BowlTransducer(F0, radius=RADIUS, aperture_deg=aperture, focus=FOCUS)
    src = tr.to_source(grid, C0)
    _, j = np.unravel_index(src.indices, grid.shape)
    area = np.sum(src.weights * grid.dx * 2.0 * math.pi * grid.y[j])
    assert area == pytest.approx(tr.surface_area, rel=1e-5)


def test_geometry_mismatch_rejected():
    planar = Grid(100, 100, DX)
    axi = Grid(100, 100, DX, axisymmetric=True)
    bowl = BowlTransducer(F0, radius=0.004, aperture_deg=60, focus=(0.006, 0.0))
    arc = ArcTransducer(F0, radius=0.004, aperture_deg=60, focus=(0.006, 0.005))
    with pytest.raises(ValueError, match="axisymmetric"):
        bowl.to_source(planar, C0)
    with pytest.raises(ValueError, match="planar"):
        arc.to_source(axi, C0)
    with pytest.raises(ValueError, match="axis"):
        BowlTransducer(F0, radius=0.004, aperture_deg=60, focus=(0.006, 0.001))
    with pytest.raises(ValueError, match="axis"):
        BowlTransducer(F0, radius=0.004, aperture_deg=60, focus=(0.006, 0.0), steer=(0, 1e-3))


def test_axisymmetric_pml_only_at_outer_radius():
    grid = Grid(100, 60, DX, axisymmetric=True)
    sim = Simulation(grid, Medium.uniform(grid, C0, 1000.0), F0, pml=PML(20))
    assert np.all(sim.coefficients.apy[:, 0] == sim.coefficients.apy[50, 30])
    assert sim.coefficients.apy[50, -1] < sim.coefficients.apy[50, 0]


# ------------------------------------------------------------------ bioheat
def test_axisymmetric_heat_diffusion_conserves_heat_and_spreads_in_3d():
    grid = Grid(81, 41, 2e-4, axisymmetric=True)
    medium = Medium.homogeneous(grid, "soft_tissue")
    medium.perfusion[...] = 0.0
    solver = BioheatSolver(grid, medium)
    xx, rr = grid.mesh()
    cx, s0 = grid.x[40], 4 * grid.dx
    dt = solver.stable_dt()
    q = 1e8 * np.exp(-((xx - cx) ** 2 + rr**2) / (2 * s0**2))
    res = solver.simulate(q, heating_time=dt, cooling_time=1.0, dt=dt)

    vol = grid.cell_volumes()
    rho_c = medium.density[0, 0] * medium.specific_heat[0, 0]
    kappa = medium.thermal_conductivity[0, 0] / rho_c
    rise = res.temperature_final - 37.0
    deposited = (q * vol).sum() * res.heating_time
    assert (rho_c * rise * vol).sum() == pytest.approx(deposited, rel=1e-9)

    w = rise * vol / (rise * vol).sum()
    var = s0**2 + 2 * kappa * (res.times[-1] - 0.5 * res.heating_time)
    assert (w * (xx - cx) ** 2).sum() == pytest.approx(var, rel=2e-2)
    assert (w * rr**2).sum() == pytest.approx(2 * var, rel=2e-2)  # two transverse axes
