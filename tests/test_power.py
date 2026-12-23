"""Acoustic power: flux through planes, energy balance, and power-calibrated sources."""

import dataclasses

import numpy as np
import pytest

from hifu_sim import PML, ArcTransducer, BowlTransducer, Grid, Medium, Simulation
from hifu_sim.config import RunConfig, build

F0, C0, RHO0 = 0.5e6, 1500.0, 1000.0


def _bowl_run(material="soft_tissue"):
    grid = Grid.from_size(0.032, 0.016, 2e-4, axisymmetric=True)
    medium = Medium.homogeneous(grid, material, F0)
    bowl = BowlTransducer(
        frequency=F0, radius=0.020, aperture_deg=60, focus=(0.024, 0.0), amplitude=1e5,
        n_elements=8,
    )
    sim = Simulation(grid, medium, F0, pml=PML(15), backend="auto")
    c = float(medium.sound_speed[0, 0])
    sim.add_source(bowl.to_source(grid, c))
    res = sim.run_cw(record_periods=2)
    return sim, res, bowl, medium


def _absorbed(sim, res, x0, x1, r1):
    g = sim.grid
    q = sim.heat_source(res) * g.cell_volumes()
    i0, i1 = round(x0 / g.dx), round(x1 / g.dx)
    return float(q[i0:i1, : round(r1 / g.spacing_y)].sum())


def test_energy_balance_in_absorbing_tissue_axisymmetric():
    """Power in through one disc, minus out through another and the cylinder between
    them, equals the absorbed power 2 alpha I integrated over the volume."""
    sim, res, _, _ = _bowl_run()
    x0, x1, r1 = 0.008, 0.028, 0.013
    px, py = sim.power_flux([x0, x1], [r1], x_range=(x0, x1), y_range=(0.0, r1))
    net = px[0] - px[1] - py[0]
    absorbed = _absorbed(sim, res, x0, x1, r1)
    assert absorbed > 0.1 * px[0]  # a real test: tissue takes a good share
    assert net == pytest.approx(absorbed, rel=0.02)


def test_lossless_planes_carry_the_radiated_power():
    """In water the disc just in front of the bowl carries p0^2 S / (2 rho c)."""
    sim, _, bowl, medium = _bowl_run("water")
    c, rho = float(medium.sound_speed[0, 0]), float(medium.density[0, 0])
    px, _ = sim.power_flux([0.008])
    assert px[0] == pytest.approx(bowl.acoustic_power(c, rho), rel=0.03)


def test_energy_balance_planar_arc():
    grid = Grid.from_size(0.034, 0.030, 2e-4)
    medium = Medium.homogeneous(grid, "soft_tissue", F0)
    arc = ArcTransducer(
        frequency=F0, radius=0.020, aperture_deg=60, focus=(0.025, 0.015), amplitude=1e5,
        n_elements=16,
    )
    sim = Simulation(grid, medium, F0, pml=PML(15))
    sim.add_source(arc.to_source(grid, float(medium.sound_speed[0, 0])))
    res = sim.run_cw(record_periods=2)
    x0, x1, y0, y1 = 0.009, 0.030, 0.004, 0.026
    px, py = sim.power_flux([x0, x1], [y0, y1], x_range=(x0, x1), y_range=(y0, y1))
    net = px[0] - px[1] + py[0] - py[1]
    g = grid
    q = sim.heat_source(res) * g.cell_volumes()
    absorbed = float(
        q[round(x0 / g.dx): round(x1 / g.dx), round(y0 / g.dx): round(y1 / g.dx)].sum()
    )
    assert absorbed > 0.1 * px[0]
    assert net == pytest.approx(absorbed, rel=0.02)


def test_power_flux_rejects_planes_outside_the_grid():
    grid = Grid(20, 20, 1e-3)
    sim = Simulation(grid, Medium.homogeneous(grid, "water"), F0, pml=PML(4))
    with pytest.raises(ValueError, match="inside the grid"):
        sim.power_flux([0.0])
    with pytest.raises(ValueError, match="inside the grid"):
        sim.power_flux(y_planes=[0.0195])


@pytest.mark.parametrize("axisymmetric", [False, True])
def test_amplitude_for_power_inverts_acoustic_power(axisymmetric):
    kind = BowlTransducer if axisymmetric else ArcTransducer
    focus = (0.03, 0.0) if axisymmetric else (0.03, 0.02)
    tr = kind(frequency=1e6, radius=0.03, aperture_deg=60, focus=focus, amplitude=1.0)
    amp = tr.amplitude_for_power(12.5, C0, RHO0)
    tr = dataclasses.replace(tr, amplitude=amp)
    assert tr.acoustic_power(C0, RHO0) == pytest.approx(12.5, rel=1e-12)
    with pytest.raises(ValueError, match="positive"):
        tr.amplitude_for_power(0.0, C0, RHO0)


def _cfg(**source):
    base = {
        "grid": {"geometry": "axisymmetric", "size": [0.034, 0.016], "spacing": 2e-4},
        "pml": {"thickness": 12},
        "medium": {"background": "soft_tissue"},
        "source": {"frequency": 1e6, "radius": 0.025, "aperture_deg": 50, "n_elements": 8,
                   "focus": [0.029, 0.0], **source},
        "simulation": {"backend": "numpy"},
        "thermal": {"enabled": False},
    }
    return RunConfig.from_dict(base)


def test_config_power_sets_the_surface_pressure():
    setup = build(_cfg(power=20.0))
    assert setup.transducer.acoustic_power(setup.c0, setup.rho0) == pytest.approx(20.0, rel=1e-12)
    assert setup.c0 == pytest.approx(float(np.median(setup.medium.sound_speed)))
    with pytest.raises(ValueError, match="not both"):
        _cfg(power=20.0, amplitude=1e5)
