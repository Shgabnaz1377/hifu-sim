"""Finding the amplitude that meets a thermal target."""

import json
import math

import pytest
import yaml

from hifu_sim.analysis import lesion_metrics
from hifu_sim.cli import main
from hifu_sim.config import RunConfig, build, run, run_acoustics, run_thermal
from hifu_sim.planning import find_scale, plan

from .test_config_cli import TINY


def _cfg(**thermal):
    d = json.loads(json.dumps(TINY))
    d["thermal"].update(thermal)
    return RunConfig.from_dict(d)


def test_find_scale_on_a_known_function():
    s, _ = find_scale(lambda s: s**2, 2.0, rel_tol=1e-6)
    assert s == pytest.approx(math.sqrt(2.0), rel=1e-6)
    assert s**2 >= 2.0
    s, _ = find_scale(lambda s: s**2, 0.01, rel_tol=1e-6)  # bracket by halving
    assert s == pytest.approx(0.1, rel=1e-6)
    with pytest.raises(RuntimeError):
        find_scale(lambda s: 0.0, 1.0)


def test_planned_amplitude_reaches_the_peak_temperature(tmp_path):
    """Plan once, then run the full FDTD + bioheat chain at the planned amplitude:
    the heat really scales with the amplitude squared."""
    res = plan(_cfg(), "temperature_max_C", 45.0)
    assert res.achieved == pytest.approx(45.0, rel=1e-12)
    assert res.evaluations == 2
    d = json.loads(json.dumps(TINY))
    d["source"]["amplitude"] = res.amplitude_Pa
    check = run(RunConfig.from_dict(d), tmp_path, plots=False)
    assert check.metrics["temperature_max_C"] == pytest.approx(45.0, abs=1e-6)
    assert check.metrics["source_power_W"] == pytest.approx(res.power, rel=1e-12)


def test_lesion_length_plan_is_the_smallest_amplitude():
    cfg = _cfg(heating_time=2.0)
    res = plan(cfg, "lesion_length_m", 0.002, rel_tol=1e-3)
    assert res.achieved >= 0.002
    setup = build(cfg)
    acoustic, _, sources = run_acoustics(cfg, setup)
    below = run_thermal(cfg, setup, acoustic, sources, scale=res.scale / 1.002)
    m = lesion_metrics(setup.grid, below.cem43, region=acoustic.interior)
    assert m["lesion_length_m"] < 0.002


def test_plan_rejects_bad_requests():
    d = json.loads(json.dumps(TINY))
    d["simulation"]["nonlinear"] = True
    with pytest.raises(ValueError, match="linear acoustics"):
        plan(RunConfig.from_dict(d), "temperature_max_C", 50.0)
    with pytest.raises(ValueError, match="coagulation"):
        plan(_cfg(coagulation_absorption=2.0, feedback_interval=0.1), "temperature_max_C", 50.0)
    with pytest.raises(ValueError, match="thermal_lensing"):
        plan(_cfg(thermal_lensing=True, feedback_interval=0.1), "temperature_max_C", 50.0)
    with pytest.raises(ValueError, match="unknown target"):
        plan(_cfg(), "peak_pressure", 1.0)
    with pytest.raises(ValueError, match="exceed"):
        plan(_cfg(), "temperature_max_C", 36.0)


def test_cli_plan(tmp_path, capsys):
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(TINY), encoding="utf-8")
    assert main(["plan", str(cfg_path), "--tmax", "45", "-q"]) == 0
    out = capsys.readouterr().out
    assert "surface pressure" in out and "max temperature 45.00 degC" in out
    assert main(["plan", str(cfg_path), "--lesion-size", "0.05", "-q"]) == 0
    assert "lesion area 0.05 mm^2" in capsys.readouterr().out
