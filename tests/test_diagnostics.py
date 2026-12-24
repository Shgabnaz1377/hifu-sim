"""Run diagnostics: steady-state check, set-up warnings and thermal-lesion metrics."""

import math
import warnings

import numpy as np
import pytest

from hifu_sim import PML, Grid, Medium, Simulation, cw_waveform, plane_source
from hifu_sim.analysis import lesion_metrics
from hifu_sim.config import RunConfig, build, check_setup


def _plane_sim() -> Simulation:
    grid = Grid(300, 2, 1e-4)
    sim = Simulation(grid, Medium.uniform(grid, 1500.0, 1000.0), 1e6,
                     pml=PML(30, thickness_y=0), backend="numpy")
    sim.add_source(plane_source(grid, 4e-3, 1.0, cw_waveform(1e6)))
    return sim


def test_steady_run_reports_tiny_drift():
    sim = _plane_sim()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = sim.run_cw()
    assert result.extra["steady_state_change"] < 1e-3


def test_short_run_warns_not_steady():
    sim = _plane_sim()
    with pytest.warns(RuntimeWarning, match="steady state"):
        result = sim.run_cw(t_end=0.5 * sim.default_duration())
    assert result.extra["steady_state_change"] > 0.02


def test_single_record_period_skips_check():
    result = _plane_sim().run_cw(record_periods=1)
    assert "steady_state_change" not in result.extra


BASE = {
    "grid": {"size": [0.03, 0.024], "spacing": 1e-4},
    "source": {"radius": 0.02, "aperture_deg": 60, "focus": [0.024, 0.012], "n_elements": 8},
    "simulation": {"backend": "numpy"},
}


def _config(**sections):
    data = {k: dict(v) for k, v in BASE.items()}
    for key, value in sections.items():
        data[key] = {**data.get(key, {}), **value}
    return RunConfig.from_dict(data)


def test_good_setup_has_no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        setup = build(_config())
    assert check_setup(setup) == []


def test_coarse_grid_warns():
    with pytest.warns(UserWarning, match="points per wavelength"):
        build(_config(grid={"spacing": 3e-4}, pml={"thickness": 6}))


def test_second_order_needs_finer_grid():
    with pytest.warns(UserWarning, match="order-2"):
        build(_config(grid={"spacing": 1.5e-4}, pml={"thickness": 10}, simulation={"order": 2}))


@pytest.mark.filterwarnings("ignore:element pitch")
def test_target_in_pml_warns():
    with pytest.warns(UserWarning, match="target"):
        build(_config(source={"steer": [0.0, 0.0105]}))


def test_steering_coarse_array_warns_about_grating_lobes():
    with pytest.warns(UserWarning, match="grating lobes"):
        build(_config(source={"steer": [0.0, 0.002]}))


def test_lesion_metrics_planar():
    grid = Grid(50, 40, 1e-4)
    dose = np.zeros(grid.shape)
    dose[10:20, 5:9] = 500.0  # 10 x 4 cells
    m = lesion_metrics(grid, dose)
    assert m["lesion_length_m"] == pytest.approx(1e-3)
    assert m["lesion_width_m"] == pytest.approx(4e-4)
    assert m["lesion_area_m2"] == pytest.approx(40 * 1e-8)


def test_lesion_metrics_axisymmetric_is_a_volume():
    grid = Grid(50, 40, 1e-4, axisymmetric=True)
    dose = np.zeros(grid.shape)
    dose[10:20, 0:3] = 500.0  # cylinder: length 1 mm, radius 0.3 mm
    m = lesion_metrics(grid, dose)
    assert m["lesion_width_m"] == pytest.approx(6e-4)
    assert m["lesion_volume_m3"] == pytest.approx(math.pi * (3e-4) ** 2 * 1e-3)


def test_lesion_metrics_axisymmetric_ring_reports_outer_diameter():
    grid = Grid(50, 40, 1e-4, axisymmetric=True)
    dose = np.zeros(grid.shape)
    dose[10:20, 5:8] = 500.0  # ring between r = 0.5 and 0.8 mm
    m = lesion_metrics(grid, dose)
    assert m["lesion_width_m"] == pytest.approx(1.6e-3)
    assert m["lesion_volume_m3"] == pytest.approx(math.pi * (8e-4**2 - 5e-4**2) * 1e-3)


def test_no_lesion():
    m = lesion_metrics(Grid(10, 10, 1e-4), np.full((10, 10), 239.0))
    assert m == {"lesion_length_m": 0.0, "lesion_width_m": 0.0, "lesion_area_m2": 0.0}
