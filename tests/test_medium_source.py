"""Material maps, geometric regions and transducer geometry."""

import math

import numpy as np
import pytest

from hifu_sim import MATERIALS, PML, ArcTransducer, Grid, Medium, Region, Simulation
from hifu_sim.medium import db_cm_to_np_m


def test_db_to_neper_conversion():
    # 1 dB/cm = 100 dB/m = 100 / 8.686 Np/m
    assert db_cm_to_np_m(1.0) == pytest.approx(11.5129, rel=1e-4)


def test_power_law_attenuation():
    tissue = MATERIALS["soft_tissue"]
    a1 = tissue.alpha_np_per_m(1e6)
    a2 = tissue.alpha_np_per_m(2e6)
    assert a2 / a1 == pytest.approx(2**tissue.alpha_power)


def test_regions_paint_in_order():
    grid = Grid(100, 80, 1e-4)
    regions = [
        Region(kind="layer", material="soft_tissue", x_min=4e-3, x_max=1.0),
        Region(kind="circle", material="bone", center=(6e-3, 4e-3), radius=1e-3),
    ]
    medium = Medium.from_regions(grid, "water", regions, 1e6)
    assert medium.material_names == ["water", "soft_tissue", "bone"]
    i, j = grid.index_of(6e-3, 4e-3)
    assert medium.sound_speed[i, j] == MATERIALS["bone"].sound_speed
    assert medium.sound_speed[5, 5] == MATERIALS["water"].sound_speed
    assert medium.sound_speed[90, 5] == MATERIALS["soft_tissue"].sound_speed
    n_bone = int((medium.labels == 2).sum())
    assert n_bone == pytest.approx(math.pi * 10**2, rel=0.05)


def test_region_from_dict_validation():
    r = Region.from_dict({"kind": "circle", "material": "bone", "center": [1, 2], "radius": 3})
    assert r.center == (1.0, 2.0)
    with pytest.raises(ValueError):
        Region.from_dict({"kind": "hexagon", "material": "bone"})
    with pytest.raises(ValueError):
        Region.from_dict({"kind": "layer", "material": "bone", "thickness": 1})


def test_unknown_material():
    with pytest.raises(ValueError, match="unknown material"):
        Medium.homogeneous(Grid(10, 10, 1e-4), "unobtainium")


def test_arc_geometry_and_rasterisation():
    grid = Grid.from_size(0.04, 0.04, 1e-4)
    tr = ArcTransducer(1e6, radius=0.025, aperture_deg=60, focus=(0.03, 0.02))
    x, y, _ = tr.arc_points(50)
    np.testing.assert_allclose(np.hypot(x - 0.03, y - 0.02), 0.025)
    src = tr.to_source(grid, 1500.0)
    # weights add up to the arc length measured in cells
    assert src.weights.sum() == pytest.approx(tr.arc_length() / grid.dx, rel=1e-3)
    # no steering: only the sub-cell corrections, each within a cell diagonal's travel time
    assert np.all(src.delays >= 0) and np.all(src.delays <= math.sqrt(2) * grid.dx / 1500.0)
    np.testing.assert_allclose(tr.to_source(grid, 1500.0, subcell=False).delays, 0.0, atol=1e-15)
    assert set(np.unique(src.element_ids)) == set(range(tr.n_elements))


def test_steering_delays_equalise_arrival_times():
    c0 = 1500.0
    tr = ArcTransducer(1e6, radius=0.03, aperture_deg=70, focus=(0.04, 0.02), steer=(2e-3, 4e-3))
    ex, ey = tr.element_centres()
    tx, ty = tr.target
    arrival = tr.element_delays(c0) + np.hypot(ex - tx, ey - ty) / c0
    np.testing.assert_allclose(arrival, arrival[0], rtol=1e-12)
    assert tr.element_delays(c0).min() == 0.0


def test_source_outside_grid_or_in_pml_rejected():
    grid = Grid.from_size(0.02, 0.02, 1e-4)
    tr = ArcTransducer(1e6, radius=0.03, aperture_deg=60, focus=(0.015, 0.01))
    with pytest.raises(ValueError, match="outside"):
        tr.to_source(grid, 1500.0)
    small = ArcTransducer(1e6, radius=0.012, aperture_deg=60, focus=(0.0135, 0.01))
    sim = Simulation(grid, Medium.homogeneous(grid), 1e6, pml=PML(20))
    with pytest.raises(ValueError, match="PML"):
        sim.add_source(small.to_source(grid, 1500.0))


def test_invalid_transducer():
    with pytest.raises(ValueError):
        ArcTransducer(1e6, radius=0.03, aperture_deg=190, focus=(0, 0))


def test_water_sound_speed_matches_marczak_reference_values():
    from hifu_sim.medium import water_sound_speed

    # Marczak (1997) fit; Del Grosso & Mader (1972) give 1482.34 m/s at 20 degC
    assert float(water_sound_speed(20.0)) == pytest.approx(1482.34, abs=0.1)
    assert float(water_sound_speed(0.0)) == pytest.approx(1402.385)
    # pure water is fastest near 74 degC
    t = np.linspace(0.0, 95.0, 9501)
    assert t[np.argmax(water_sound_speed(t))] == pytest.approx(74.0, abs=1.0)
    # clipped to the fit's range
    assert float(water_sound_speed(120.0)) == float(water_sound_speed(95.0))


def test_sound_speed_at_temperature_per_material():
    from hifu_sim.medium import SOUND_SPEED_SLOPES, sound_speed_at_temperature, water_sound_speed

    g = Grid.from_size(0.004, 0.002, 1e-3)
    regions = [
        Region("layer", "soft_tissue", x_min=0.001, x_max=0.002),
        Region("layer", "fat", x_min=0.002, x_max=0.003),
    ]
    m = Medium.from_regions(g, "water", regions, 1e6)
    water, tissue, fat = (m.labels == m.material_names.index(n) for n in
                          ("water", "soft_tissue", "fat"))
    slope, _lo, hi = SOUND_SPEED_SLOPES["soft_tissue"]

    c = sound_speed_at_temperature(m, 45.0, 37.0)
    np.testing.assert_allclose(c[water], 1500.0 + water_sound_speed(45.0) - water_sound_speed(37.0))
    np.testing.assert_allclose(c[tissue], 1540.0 + slope * 8.0)
    np.testing.assert_allclose(c[fat], 1450.0)  # no built-in data: unchanged
    # beyond the measured range the tissue keeps its value at the end of it
    hot = sound_speed_at_temperature(m, 70.0, 37.0)
    np.testing.assert_allclose(hot[tissue], 1540.0 + slope * (hi - 37.0))
    # user slopes replace the built-in data and apply at every temperature
    user = sound_speed_at_temperature(m, 70.0, 37.0, {"fat": -2.0, "soft_tissue": 1.0})
    np.testing.assert_allclose(user[fat], 1450.0 - 66.0)
    np.testing.assert_allclose(user[tissue], 1540.0 + 33.0)
    # a temperature map works cell by cell
    temp = np.full(g.shape, 37.0)
    np.testing.assert_allclose(sound_speed_at_temperature(m, temp, 37.0), m.sound_speed)
