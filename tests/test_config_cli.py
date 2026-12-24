"""YAML configs and the command-line interface."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from hifu_sim.cli import main
from hifu_sim.config import RunConfig, build, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

TINY = {
    "name": "tiny",
    "grid": {"size": [0.017, 0.016], "spacing": 2.0e-4},
    "pml": {"thickness": 12},
    "medium": {
        "background": "water",
        "regions": [{"kind": "layer", "material": "soft_tissue", "x_min": 0.007, "x_max": 1.0}],
    },
    "source": {
        "frequency": 5.0e5, "amplitude": 3.0e5, "radius": 0.010, "aperture_deg": 60,
        "n_elements": 8, "focus": [0.0135, 0.008],
    },
    "simulation": {"cfl": 0.3, "record_cycles": 2, "backend": "numpy"},
    "thermal": {"enabled": True, "heating_time": 0.5, "cooling_time": 0.2},
}


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_example_configs_build(path):
    cfg = load_config(path)
    setup = build(cfg, backend="numpy")
    assert setup.grid.nx > 100
    assert setup.simulation.sources


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown"):
        RunConfig.from_dict({"grid": {"size": [0.01, 0.01], "spacnig": 1e-4}})
    with pytest.raises(ValueError, match="unknown top-level"):
        RunConfig.from_dict({"sauce": {}})


def test_cli_run_writes_outputs(tmp_path, capsys):
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(TINY), encoding="utf-8")
    out = tmp_path / "out"
    assert main(["run", str(cfg_path), "-o", str(out), "-q"]) == 0
    for name in ("tiny.npz", "tiny_metrics.json", "tiny_acoustic.png", "tiny_profiles.png",
                 "tiny_thermal.png"):
        assert (out / name).is_file(), name
    data = np.load(out / "tiny.npz")
    assert data["pressure_amplitude"].shape == data["sound_speed"].shape
    assert data["temperature_max"].max() > 37.0
    metrics = json.loads((out / "tiny_metrics.json").read_text())["metrics"]
    assert metrics["peak_amplitude_Pa"] > 3.0e5
    out_text = capsys.readouterr().out
    assert "peak |p|" in out_text
    assert "steady state" in out_text
    assert "lesion" in out_text


def test_cli_info(capsys):
    assert main(["info"]) == 0
    assert "soft_tissue" in capsys.readouterr().out


def test_cli_reports_bad_config(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("grid: {size: [0.01, 0.01], spacing: -1}\n", encoding="utf-8")
    assert main(["run", str(bad), "-o", str(tmp_path)]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_axisymmetric_bowl_run(tmp_path):
    cfg = {
        **TINY,
        "name": "tinybowl",
        "grid": {"geometry": "axisymmetric", "size": [0.017, 0.008], "spacing": 2.0e-4},
        "source": {**TINY["source"], "focus": [0.0135, 0.0], "n_elements": 4},
    }
    cfg_path = tmp_path / "bowl.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "out"
    assert main(["run", str(cfg_path), "-o", str(out), "-q"]) == 0
    data = np.load(out / "tinybowl.npz")
    assert bool(data["axisymmetric"])
    assert data["temperature_max"].max() > 37.0
    metrics = json.loads((out / "tinybowl_metrics.json").read_text())["metrics"]
    assert metrics["peak_y_m"] < 2.0e-4  # on the axis
    assert (out / "tinybowl_thermal.png").is_file()


def test_config_rejects_unknown_geometry():
    with pytest.raises(ValueError, match="geometry"):
        RunConfig.from_dict({"grid": {"geometry": "spherical"}})


def test_axisymmetric_config_needs_focus_on_axis():
    cfg = RunConfig.from_dict({"grid": {"geometry": "axisymmetric"}})  # default focus is off-axis
    with pytest.raises(ValueError, match="axis"):
        build(cfg, backend="numpy")


def test_cli_nonlinear_run_reports_harmonics(tmp_path, capsys):
    cfg = {**TINY, "name": "tinynl",
           "simulation": {**TINY["simulation"], "nonlinear": True, "harmonics": 3},
           "thermal": {"enabled": False}}
    cfg_path = tmp_path / "nl.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "out"
    assert main(["run", str(cfg_path), "-o", str(out), "-q", "--no-plots"]) == 0
    assert "harmonics at the peak" in capsys.readouterr().out
    data = np.load(out / "tinynl.npz")
    assert data["harmonic_amplitudes"].shape == (3, *data["sound_speed"].shape)
    metrics = json.loads((out / "tinynl_metrics.json").read_text())["metrics"]
    assert metrics["peak_asymmetry"] > 1.0
    assert 0 < metrics["harmonic2_at_peak_rel"] < 0.5


def test_duty_cycle_scales_temperature_rise(tmp_path):
    """Pennes is linear in Q, so time-averaged pulsing at duty D gives D times the rise."""
    from hifu_sim.config import run

    rises = {}
    for duty in (1.0, 0.4):
        d = json.loads(json.dumps(TINY))
        d["thermal"]["duty_cycle"] = duty
        out = run(RunConfig.from_dict(d), tmp_path / str(duty), plots=False)
        assert out.thermal is not None
        assert out.thermal.duty_cycle == duty
        rises[duty] = out.thermal.temperature_end_of_heating - 37.0
    np.testing.assert_allclose(rises[0.4], 0.4 * rises[1.0], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    ("key", "value", "match"), [("duty_cycle", 1.2, "duty_cycle"), ("pulse_period", -1.0, "pulse")]
)
def test_config_rejects_bad_pulsing(key, value, match):
    d = json.loads(json.dumps(TINY))
    d["thermal"][key] = value
    with pytest.raises(ValueError, match=match):
        RunConfig.from_dict(d)


def test_single_point_scan_equals_plain_run(tmp_path):
    from hifu_sim.config import run

    plain = run(RunConfig.from_dict(TINY), tmp_path / "plain", plots=False)
    d = json.loads(json.dumps(TINY))
    d["source"]["scan"] = [[0.0, 0.0]]
    scanned = run(RunConfig.from_dict(d), tmp_path / "scan", plots=False)
    assert plain.thermal is not None and scanned.thermal is not None
    np.testing.assert_allclose(scanned.thermal.cem43, plain.thermal.cem43, rtol=1e-12)
    np.testing.assert_allclose(scanned.acoustic.amplitude, plain.acoustic.amplitude, rtol=1e-12)


def test_cli_scan_run(tmp_path, capsys):
    d = json.loads(json.dumps(TINY))
    d["source"]["n_elements"] = 24  # pitch below half a wavelength: no grating-lobe warning
    d["source"]["scan"] = [[0.0, -0.001], [0.0, 0.0], [0.0, 0.001]]
    cfg_path = tmp_path / "scan.yaml"
    cfg_path.write_text(yaml.safe_dump(d), encoding="utf-8")
    out = tmp_path / "out"
    assert main(["run", str(cfg_path), "-o", str(out), "-q", "--no-plots"]) == 0
    assert "scan: 3 focus positions" in capsys.readouterr().out
    data = np.load(out / "tiny.npz")
    assert data["scan_heat_sources"].shape == (3, *data["pressure_amplitude"].shape)
    np.testing.assert_allclose(data["scan_offsets"], d["source"]["scan"])
    q = data["scan_heat_sources"]
    # mirror-image focus positions about the grid's centre line give mirrored fields
    np.testing.assert_allclose(q[0], q[2][:, ::-1], rtol=1e-6, atol=1e-9 * q.max())
    metrics = json.loads((out / "tiny_metrics.json").read_text())["metrics"]
    assert metrics["scan_points"] == 3
    assert metrics["scan0_peak_amplitude_Pa"] == pytest.approx(
        metrics["scan2_peak_amplitude_Pa"], rel=1e-6
    )


def test_scan_config_errors():
    d = json.loads(json.dumps(TINY))
    d["source"]["scan"] = [[0.0, 0.001]]
    d["source"]["steer"] = [0.0, 0.002]
    with pytest.raises(ValueError, match=r"replaces source\.steer"):
        RunConfig.from_dict(d)
    bowl = {
        "grid": {"geometry": "axisymmetric", "size": [0.034, 0.016], "spacing": 2e-4},
        "pml": {"thickness": 12},
        "source": {"frequency": 1e6, "radius": 0.025, "aperture_deg": 50, "n_elements": 8,
                   "focus": [0.029, 0.0], "scan": [[0.001, 0.0005]]},
        "simulation": {"backend": "numpy"},
    }
    with pytest.raises(ValueError, match="along the axis"):
        build(RunConfig.from_dict(bowl))


def test_config_round_trips_through_asdict():
    """A RunConfig turned back into a dict (as scripts do) rebuilds the same config."""
    from dataclasses import asdict

    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        cfg = load_config(path)
        again = RunConfig.from_dict(json.loads(json.dumps(asdict(cfg))))
        def norm(c):
            return json.loads(json.dumps(asdict(c)))

        assert norm(again) == norm(cfg), path.stem


def _hot(**thermal):
    d = json.loads(json.dumps(TINY))
    d["source"]["amplitude"] = 3.0e6
    d["thermal"].update(heating_time=2.0, **thermal)
    return RunConfig.from_dict(d)


def test_feedback_without_absorption_change_equals_plain_run(tmp_path):
    from hifu_sim.config import run

    plain = run(_hot(), tmp_path / "a", plots=False)
    fb = run(_hot(feedback_interval=0.25), tmp_path / "b", plots=False)
    assert fb.metrics["feedback_updates"] == 0
    for name in ("temperature_max", "cem43", "temperature_final", "probe_temperature", "times"):
        np.testing.assert_allclose(getattr(fb.thermal, name), getattr(plain.thermal, name),
                                   rtol=1e-13, atol=1e-13)


def test_coagulation_raises_absorption_and_heating(tmp_path):
    from hifu_sim.config import run

    plain = run(_hot(), tmp_path / "a", plots=False)
    coag = run(_hot(feedback_interval=0.25, coagulation_absorption=2.0), tmp_path / "b",
               plots=False)
    assert coag.metrics["feedback_updates"] >= 1
    # the coagulated region absorbs more: hotter, and it shadows the focus a little
    assert coag.metrics["temperature_max_C"] > plain.metrics["temperature_max_C"] + 5.0
    assert coag.metrics["final_peak_amplitude_Pa"] < plain.metrics["peak_amplitude_Pa"]
    assert coag.metrics["lesion_area_m2"] >= plain.metrics["lesion_area_m2"]


def test_cli_reports_feedback(tmp_path, capsys):
    d = json.loads(json.dumps(TINY))
    d["thermal"].update(feedback_interval=0.25, coagulation_absorption=2.0)
    cfg_path = tmp_path / "fb.yaml"
    cfg_path.write_text(yaml.safe_dump(d), encoding="utf-8")
    assert main(["run", str(cfg_path), "-o", str(tmp_path / "out"), "-q", "--no-plots"]) == 0
    assert "acoustic feedback: 0 acoustic updates" in capsys.readouterr().out


def test_feedback_config_errors():
    with pytest.raises(ValueError, match=r"needs thermal\.feedback_interval"):
        _hot(coagulation_absorption=2.0)
    with pytest.raises(ValueError, match="positive"):
        _hot(feedback_interval=0.0)
    with pytest.raises(ValueError, match="does not support"):
        _hot(feedback_interval=0.5, pulse_period=0.1, duty_cycle=0.5)


def test_boiling_warning(tmp_path):
    from hifu_sim.config import run

    d = json.loads(json.dumps(TINY))
    d["source"]["amplitude"] = 4.0e6
    d["thermal"]["heating_time"] = 3.0
    with pytest.warns(RuntimeWarning, match="boil"):
        run(RunConfig.from_dict(d), tmp_path, plots=False)


def test_thermal_lensing_without_heating_changes_nothing(tmp_path):
    from hifu_sim.config import run

    d = json.loads(json.dumps(TINY))
    d["source"]["amplitude"] = 1.0  # 1 Pa: no measurable heating
    d["thermal"].update(heating_time=1.0, feedback_interval=0.25)
    plain = run(RunConfig.from_dict(d), tmp_path / "a", plots=False)
    d["thermal"]["thermal_lensing"] = True
    lens = run(RunConfig.from_dict(d), tmp_path / "b", plots=False)
    assert lens.metrics["feedback_updates"] >= 1
    assert lens.metrics["sound_speed_change_max_m_s"] < 1e-6
    np.testing.assert_allclose(lens.thermal.temperature_max, plain.thermal.temperature_max,
                               rtol=1e-9, atol=1e-12)


def test_thermal_lensing_follows_the_temperature(tmp_path):
    from hifu_sim.config import run
    from hifu_sim.medium import sound_speed_at_temperature

    lens = run(_hot(feedback_interval=0.5, thermal_lensing=True), tmp_path, plots=False)
    data = np.load(tmp_path / f"{lens.config.name}.npz")
    heated = data["sound_speed_heated"]
    base = lens.setup.medium.sound_speed
    change = heated - base
    assert lens.metrics["sound_speed_change_max_m_s"] == pytest.approx(np.max(np.abs(change)))
    # heating only raises the speed of water and soft tissue below ~74 degC
    assert np.min(change) >= -1e-12
    assert np.max(change) > 0.5
    # the change is bounded by the hottest temperature reached
    tmax = float(np.max(lens.thermal.temperature_max))
    bound = sound_speed_at_temperature(lens.setup.medium, tmax, 37.0) - base
    assert np.all(change <= bound + 1e-9)


def test_thermal_lensing_config_errors():
    with pytest.raises(ValueError, match=r"thermal_lensing needs thermal\.feedback_interval"):
        _hot(thermal_lensing=True)
    with pytest.raises(ValueError, match=r"needs thermal\.thermal_lensing"):
        _hot(feedback_interval=0.5, sound_speed_slopes={"fat": -2.0})
    with pytest.raises(ValueError, match="unknown materials"):
        _hot(feedback_interval=0.5, thermal_lensing=True, sound_speed_slopes={"liver": 1.0})
    cfg = _hot(feedback_interval=0.5, thermal_lensing=True, sound_speed_slopes={"fat": -2})
    assert cfg.thermal.sound_speed_slopes == {"fat": -2.0}


def test_cli_reports_bad_yaml(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("grid: [unclosed\n", encoding="utf-8")
    assert main(["run", str(bad), "-o", str(tmp_path / "out"), "-q", "--no-plots"]) == 2
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("section", "values", "message"),
    [
        ("thermal", {"enabled": "no"}, "true or false"),
        ("simulation", {"nonlinear": "false"}, "true or false"),
        ("thermal", {"feedback_interval": 0.5, "thermal_lensing": "yes"}, "true or false"),
        ("simulation", {"record_cycles": 0}, "record_cycles"),
        ("simulation", {"harmonics": 0}, "harmonics"),
        ("thermal", {"heating_time": -1.0}, "heating_time"),
        ("thermal", {"cooling_time": -1.0}, "cooling_time"),
        ("medium", {"regions": {"kind": "layer"}}, "list of mappings"),
        ("medium", {"regions": [{"kind": "layer", "x_min": 0.01}]}, "needs a material"),
    ],
)
def test_config_values_checked(section, values, message):
    d = json.loads(json.dumps(TINY))
    d.setdefault(section, {}).update(values)
    with pytest.raises(ValueError, match=message):
        RunConfig.from_dict(d)


def test_null_amplitude_with_power_is_accepted():
    d = json.loads(json.dumps(TINY))
    d["source"].update(amplitude=None, power=10.0)
    assert RunConfig.from_dict(d).source.power == 10.0
