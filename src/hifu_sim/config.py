"""YAML run configuration and the end-to-end pipeline used by the CLI."""

from __future__ import annotations

import dataclasses
import json
import warnings
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .analysis import focal_metrics, lesion_metrics
from .grid import FloatArray, Grid
from .medium import MATERIALS, Medium, Region, sound_speed_at_temperature
from .pml import PML
from .solver import CWResult, Simulation
from .source import ArcTransducer, BowlTransducer
from .thermal import CEM43_THRESHOLD, BioheatSolver, ThermalResult

GEOMETRIES = ("planar", "axisymmetric")


def _take(d: dict[str, Any], section: str, allowed: set[str]) -> dict[str, Any]:
    raw = d.get(section) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"[{section}] must be a mapping")
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unknown keys in [{section}]: {sorted(unknown)}")
    return dict(raw)


@dataclass
class GridConfig:
    size: tuple[float, float] = (0.05, 0.044)
    spacing: float = 1e-4
    geometry: str = "planar"  # "planar" (2D arc) or "axisymmetric" (3D bowl)

    @property
    def axisymmetric(self) -> bool:
        return self.geometry == "axisymmetric"


@dataclass
class PMLConfig:
    thickness: int = 20
    order: int = 3
    reflection: float = 1e-5


@dataclass
class MediumConfig:
    background: str = "water"
    regions: list[Region] = field(default_factory=list)


@dataclass
class SourceConfig:
    frequency: float = 1e6
    amplitude: float = 1e5
    radius: float = 0.03
    aperture_deg: float = 70.0
    n_elements: int = 32
    focus: tuple[float, float] = (0.038, 0.022)
    steer: tuple[float, float] = (0.0, 0.0)
    ramp_cycles: float = 3.0
    power: float | None = None  # [W] (axisymmetric) or [W/m] (planar); sets the amplitude
    # steering offsets sonicated in turn, each for thermal.heating_time (empty: one point)
    scan: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class SolverConfig:
    cfl: float = 0.3
    record_cycles: int = 4
    backend: str = "auto"
    t_end: float | None = None
    nonlinear: bool = False
    harmonics: int = 1
    order: int = 4
    absorption: str = "auto"  # "constant", "power_law", or "auto" (power_law if nonlinear)

    @property
    def absorption_model(self) -> str:
        if self.absorption == "auto":
            return "power_law" if self.nonlinear else "constant"
        return self.absorption


@dataclass
class ThermalConfig:
    enabled: bool = True
    heating_time: float = 3.0
    cooling_time: float = 3.0
    initial_temperature: float = 37.0
    duty_cycle: float = 1.0
    pulse_period: float | None = None  # [s]; None with duty_cycle < 1 = time-averaged
    perfusion_shutdown: float | None = None  # CEM43 dose [min] that stops perfusion
    # attenuation multiplier for coagulated tissue (dose >= 240 CEM43); 1 = no change
    coagulation_absorption: float = 1.0
    feedback_interval: float | None = None  # [s] between acoustic updates while heating
    # sound speed follows the temperature at each acoustic update (needs feedback_interval)
    thermal_lensing: bool = False
    # material -> sound-speed slope [m/s/K], replacing the built-in data for that material
    sound_speed_slopes: dict[str, float] = field(default_factory=dict)


@dataclass
class RunConfig:
    name: str = "run"
    description: str = ""
    grid: GridConfig = field(default_factory=GridConfig)
    pml: PMLConfig = field(default_factory=PMLConfig)
    medium: MediumConfig = field(default_factory=MediumConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    simulation: SolverConfig = field(default_factory=SolverConfig)
    thermal: ThermalConfig = field(default_factory=ThermalConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunConfig:
        d = dict(data)
        top = {"name", "description", "grid", "pml", "medium", "source", "simulation", "thermal"}
        unknown = set(d) - top
        if unknown:
            raise ValueError(f"unknown top-level keys: {sorted(unknown)}")

        g = _take(d, "grid", {"size", "spacing", "geometry"})
        geometry = str(g.get("geometry", GridConfig.geometry))
        if geometry not in GEOMETRIES:
            raise ValueError(f"grid.geometry must be one of {GEOMETRIES}, got {geometry!r}")
        grid = GridConfig(
            size=_pair(g.get("size", GridConfig.size), "grid.size"),
            spacing=float(g.get("spacing", GridConfig.spacing)),
            geometry=geometry,
        )
        pml = PMLConfig(**_floatify(_take(d, "pml", {"thickness", "order", "reflection"})))
        pml.thickness, pml.order = int(pml.thickness), int(pml.order)

        m = _take(d, "medium", {"background", "regions"})
        medium = MediumConfig(
            background=str(m.get("background", "water")),
            regions=[Region.from_dict(r) for r in _regions(m.get("regions"))],
        )

        s = _take(
            d, "source",
            {"frequency", "amplitude", "radius", "aperture_deg", "n_elements", "focus", "steer",
             "ramp_cycles", "power", "scan"},
        )
        if s.get("scan") and any(float(v) != 0.0 for v in s.get("steer", (0.0, 0.0))):
            raise ValueError("source.scan replaces source.steer; give only one of them")
        if s.get("power") is not None and s.get("amplitude") is not None:
            raise ValueError("give either source.amplitude or source.power, not both")
        source = SourceConfig(
            frequency=float(s.get("frequency", SourceConfig.frequency)),
            amplitude=float(
                SourceConfig.amplitude if s.get("amplitude") is None else s["amplitude"]
            ),
            radius=float(s.get("radius", SourceConfig.radius)),
            aperture_deg=float(s.get("aperture_deg", SourceConfig.aperture_deg)),
            n_elements=int(s.get("n_elements", SourceConfig.n_elements)),
            focus=_pair(s.get("focus", SourceConfig.focus), "source.focus"),
            steer=_pair(s.get("steer", SourceConfig.steer), "source.steer"),
            ramp_cycles=float(s.get("ramp_cycles", SourceConfig.ramp_cycles)),
            power=None if s.get("power") is None else float(s["power"]),
            scan=[_pair(pt, "source.scan") for pt in (s.get("scan") or [])],
        )

        sim = _take(
            d, "simulation",
            {"cfl", "record_cycles", "backend", "t_end", "nonlinear", "harmonics", "order",
             "absorption"},
        )
        nonlinear = _bool(sim.get("nonlinear", False), "simulation.nonlinear")
        solver = SolverConfig(
            cfl=float(sim.get("cfl", SolverConfig.cfl)),
            record_cycles=int(sim.get("record_cycles", SolverConfig.record_cycles)),
            backend=str(sim.get("backend", SolverConfig.backend)),
            t_end=None if sim.get("t_end") is None else float(sim["t_end"]),
            nonlinear=nonlinear,
            harmonics=int(sim.get("harmonics", 3 if nonlinear else 1)),
            order=int(sim.get("order", SolverConfig.order)),
            absorption=str(sim.get("absorption", SolverConfig.absorption)),
        )

        if solver.record_cycles < 1:
            raise ValueError("simulation.record_cycles must be at least 1")
        if solver.harmonics < 1:
            raise ValueError("simulation.harmonics must be at least 1")
        th = _take(
            d,
            "thermal",
            {"enabled", "heating_time", "cooling_time", "initial_temperature", "duty_cycle",
             "pulse_period", "perfusion_shutdown", "coagulation_absorption",
             "feedback_interval", "thermal_lensing", "sound_speed_slopes"},
        )
        thermal = ThermalConfig(
            enabled=_bool(th.get("enabled", True), "thermal.enabled"),
            heating_time=float(th.get("heating_time", ThermalConfig.heating_time)),
            cooling_time=float(th.get("cooling_time", ThermalConfig.cooling_time)),
            initial_temperature=float(
                th.get("initial_temperature", ThermalConfig.initial_temperature)
            ),
            duty_cycle=float(th.get("duty_cycle", 1.0)),
            pulse_period=None if th.get("pulse_period") is None else float(th["pulse_period"]),
            perfusion_shutdown=(
                None if th.get("perfusion_shutdown") is None else float(th["perfusion_shutdown"])
            ),
            coagulation_absorption=float(th.get("coagulation_absorption", 1.0)),
            feedback_interval=(
                None if th.get("feedback_interval") is None else float(th["feedback_interval"])
            ),
            thermal_lensing=_bool(th.get("thermal_lensing", False), "thermal.thermal_lensing"),
            sound_speed_slopes={
                str(k): float(v) for k, v in (th.get("sound_speed_slopes") or {}).items()
            },
        )
        if thermal.heating_time < 0.0 or thermal.cooling_time < 0.0:
            raise ValueError("thermal.heating_time and thermal.cooling_time must be >= 0")
        if not 0.0 <= thermal.duty_cycle <= 1.0:
            raise ValueError("thermal.duty_cycle must be between 0 and 1")
        if thermal.pulse_period is not None and thermal.pulse_period <= 0.0:
            raise ValueError("thermal.pulse_period must be positive")
        if thermal.coagulation_absorption <= 0.0:
            raise ValueError("thermal.coagulation_absorption must be positive")
        if thermal.feedback_interval is not None:
            if thermal.feedback_interval <= 0.0:
                raise ValueError("thermal.feedback_interval must be positive")
            if source.scan or thermal.pulse_period is not None:
                raise ValueError("thermal.feedback_interval does not support source.scan or "
                                 "thermal.pulse_period yet")
        elif thermal.coagulation_absorption != 1.0:
            raise ValueError("thermal.coagulation_absorption needs thermal.feedback_interval")
        elif thermal.thermal_lensing:
            raise ValueError("thermal.thermal_lensing needs thermal.feedback_interval")
        if thermal.sound_speed_slopes:
            if not thermal.thermal_lensing:
                raise ValueError("thermal.sound_speed_slopes needs thermal.thermal_lensing")
            unknown_mats = set(thermal.sound_speed_slopes) - set(MATERIALS)
            if unknown_mats:
                raise ValueError(f"thermal.sound_speed_slopes: unknown materials "
                                 f"{sorted(unknown_mats)}")
        return cls(
            name=str(d.get("name", "run")),
            description=str(d.get("description", "")),
            grid=grid, pml=pml, medium=medium, source=source, simulation=solver, thermal=thermal,
        )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["medium"]["regions"] = [
            {k: v for k, v in asdict(r).items() if v not in (0.0, (0.0, 0.0))}
            for r in self.medium.regions
        ]
        return out


def _pair(value: Any, name: str) -> tuple[float, float]:
    try:
        a, b = value
        return (float(a), float(b))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a pair of numbers, got {value!r}") from None


def _regions(value: Any) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(r, Mapping) for r in value):
        raise ValueError("medium.regions must be a list of mappings")
    return value


def _bool(value: Any, name: str) -> bool:
    """A YAML boolean; strings such as "false" are refused rather than read as True."""
    if isinstance(value, bool):
        return value
    raise ValueError(f"{name} must be true or false, got {value!r}")


def _floatify(d: dict[str, Any]) -> dict[str, Any]:
    return {k: float(v) for k, v in d.items()}


def load_config(path: str | Path) -> RunConfig:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return RunConfig.from_dict(data)


@dataclass
class Setup:
    grid: Grid
    medium: Medium
    pml: PML
    transducer: ArcTransducer
    simulation: Simulation
    c0: float = 1500.0  # sound speed and density at the source [m/s], [kg/m^3]
    rho0: float = 1000.0
    scan: list[tuple[float, float]] = field(default_factory=list)  # steering offsets [m]


def _simulation(
    config: RunConfig, grid: Grid, medium: Medium, pml: PML, backend: str
) -> Simulation:
    return Simulation(
        grid, medium, config.source.frequency, pml=pml, cfl=config.simulation.cfl,
        backend=backend,
        nonlinear=config.simulation.nonlinear,
        order=config.simulation.order,
        absorption=config.simulation.absorption_model,
    )


def build(config: RunConfig, backend: str | None = None) -> Setup:
    """Instantiate grid, medium, transducer and solver from a configuration."""
    grid = Grid.from_size(
        *config.grid.size, config.grid.spacing, axisymmetric=config.grid.axisymmetric
    )
    f0 = config.source.frequency
    medium = Medium.from_regions(grid, config.medium.background, config.medium.regions, f0)
    pml = PML(config.pml.thickness, order=config.pml.order, reflection=config.pml.reflection)
    s = config.source
    kind = BowlTransducer if grid.axisymmetric else ArcTransducer
    transducer = kind(
        frequency=f0, radius=s.radius, aperture_deg=s.aperture_deg, focus=s.focus,
        amplitude=s.amplitude, n_elements=s.n_elements, steer=s.steer, ramp_cycles=s.ramp_cycles,
    )
    sim = _simulation(config, grid, medium, pml, backend or config.simulation.backend)
    i, j = np.unravel_index(transducer.to_source(grid, 1.0).indices, grid.shape)
    c0 = float(np.median(medium.sound_speed[i, j]))
    rho0 = float(np.median(medium.density[i, j]))
    if s.power is not None:
        transducer = dataclasses.replace(
            transducer, amplitude=transducer.amplitude_for_power(s.power, c0, rho0)
        )
    sim.add_source(transducer.to_source(grid, c0))
    if grid.axisymmetric and any(sy != 0.0 for _, sy in s.scan):
        raise ValueError("an axisymmetric bowl can only scan along the axis (y offsets = 0)")
    setup = Setup(grid, medium, pml, transducer, sim, c0, rho0, list(s.scan))
    for message in check_setup(setup):
        warnings.warn(message, UserWarning, stacklevel=2)
    return setup


#: Fewest grid points per wavelength (at the slowest sound speed) before a warning.
MIN_POINTS_PER_WAVELENGTH = {2: 12.0, 4: 6.0}


def check_setup(setup: Setup) -> list[str]:
    """Plausibility checks of a built set-up; returns human-readable warnings.

    * grid resolution against the stencil's needs (points per wavelength),
    * the steering target lying outside the grid or inside the PML,
    * element pitch above half a wavelength on a steered arc (grating lobes).
    """
    out: list[str] = []
    sim, grid, tr = setup.simulation, setup.grid, setup.transducer
    spacing = max(grid.dx, grid.spacing_y)
    ppw = setup.medium.c_min / (tr.frequency * spacing)
    need = MIN_POINTS_PER_WAVELENGTH[sim.order]
    if ppw < need:
        out.append(
            f"only {ppw:.1f} grid points per wavelength in the slowest material "
            f"(order-{sim.order} stencil wants at least {need:.0f}); reduce grid.spacing"
        )
    lx, ly = grid.size
    ax = setup.pml.nx_cells * grid.dx
    ay = setup.pml.ny_cells * grid.spacing_y
    y_lo = 0.0 if grid.axisymmetric else ay
    targets = [tr.target] + [
        (tr.focus[0] + sx, tr.focus[1] + sy) for sx, sy in setup.scan
    ]
    for tx, ty in targets:
        if not (ax <= tx <= lx - ax and y_lo <= ty <= ly - ay):
            out.append(
                f"the focus/steering target ({tx * 1e3:.1f}, {ty * 1e3:.1f}) mm lies outside "
                "the simulated region or inside the PML"
            )
    steered = any(s != 0.0 for s in tr.steer) or any(v != 0.0 for pt in setup.scan for v in pt)
    if not grid.axisymmetric and steered:
        pitch = tr.arc_length() / tr.n_elements
        half_wavelength = 0.5 * setup.medium.c_min / tr.frequency
        if pitch > half_wavelength:
            out.append(
                f"element pitch {pitch * 1e3:.2f} mm exceeds half a wavelength "
                f"({half_wavelength * 1e3:.2f} mm): steering can create grating lobes"
            )
    return out


@dataclass
class RunOutput:
    config: RunConfig
    setup: Setup
    acoustic: CWResult
    thermal: ThermalResult | None
    metrics: dict[str, float]
    files: list[Path]


def run_acoustics(
    config: RunConfig,
    setup: Setup,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[CWResult, dict[str, float], list[FloatArray]]:
    """CW acoustics of a built set-up: one run, or one per ``source.scan`` point.

    Returns the (first) acoustic result, its focal metrics and the heat source of every
    sonication.
    """

    def run_acoustic() -> CWResult:
        return setup.simulation.run_cw(
            t_end=config.simulation.t_end,
            record_periods=config.simulation.record_cycles,
            harmonics=config.simulation.harmonics,
            ramp_cycles=config.source.ramp_cycles,
            progress=progress,
        )

    sim = setup.simulation
    if not setup.scan:
        acoustic = run_acoustic()
        return acoustic, focal_metrics(acoustic, setup.transducer), [sim.heat_source(acoustic)]
    # one CW run per focus position; the first one is the reported acoustic field
    sources: list[FloatArray] = []
    peaks: dict[str, float] = {}
    for k, steer in enumerate(setup.scan):
        tr_k = dataclasses.replace(setup.transducer, steer=steer)
        sim.clear_sources()
        sim.add_source(tr_k.to_source(setup.grid, setup.c0))
        res_k = run_acoustic()
        if k == 0:
            acoustic, metrics = res_k, focal_metrics(res_k, tr_k)
        sources.append(sim.heat_source(res_k))
        peaks[f"scan{k}_peak_amplitude_Pa"] = float(np.max(res_k.amplitude[res_k.interior]))
    metrics.update(peaks)
    metrics["scan_points"] = float(len(setup.scan))
    return acoustic, metrics, sources


def run_thermal(
    config: RunConfig,
    setup: Setup,
    acoustic: CWResult,
    heat_sources: list[FloatArray],
    scale: float = 1.0,
) -> ThermalResult:
    """Bioheat step for the heat sources of :func:`run_acoustics`.

    The sources are limited to the region inside the PML and multiplied by ``scale``
    (for linear acoustics, ``scale = s`` is the heat of a run with amplitude
    ``sqrt(s)`` times larger).
    """
    bio = BioheatSolver(
        setup.grid, setup.medium, config.thermal.initial_temperature,
        backend=setup.simulation.backend,
    )
    sonications = []
    for q_k in heat_sources:
        qi = np.zeros_like(q_k)
        qi[acoustic.interior] = scale * q_k[acoustic.interior]
        sonications.append((qi, config.thermal.heating_time))
    return bio.simulate_sequence(
        sonications,
        cooling_time=config.thermal.cooling_time,
        initial_temperature=config.thermal.initial_temperature,
        duty_cycle=config.thermal.duty_cycle,
        pulse_period=config.thermal.pulse_period,
        perfusion_shutdown=config.thermal.perfusion_shutdown,
    )


def run_thermal_feedback(
    config: RunConfig,
    setup: Setup,
    acoustic: CWResult,
    heat_source: FloatArray,
    progress: Callable[[int, int], None] | None = None,
    info: dict[str, Any] | None = None,
) -> tuple[ThermalResult, CWResult, int]:
    """Bioheat step that re-computes the acoustic field as the tissue coagulates.

    Heating is split into parts of about ``thermal.feedback_interval`` seconds. After
    each part, cells whose dose has reached 240 CEM43 get their attenuation multiplied
    by ``thermal.coagulation_absorption`` and, if any cell changed, the CW field and its
    heat source are recomputed before heating continues from the current temperature
    and dose. Returns the thermal result, the last acoustic result and the number of
    acoustic updates. With a factor of 1 the result equals :func:`run_thermal`'s.

    With ``thermal.thermal_lensing`` every update also sets the sound speed from the
    current temperature (:func:`~hifu_sim.medium.sound_speed_at_temperature`). If ``info``
    is given, it receives ``sound_speed`` (the last map used) and
    ``sound_speed_change_max`` (the largest change from the unheated map, m/s).
    """
    th = config.thermal
    assert th.feedback_interval is not None
    bio = BioheatSolver(
        setup.grid, setup.medium, th.initial_temperature, backend=setup.simulation.backend
    )
    # the steps of an uninterrupted run, shared out over the parts
    n_steps = int(np.ceil(th.heating_time / bio.default_dt() - 1e-9))
    dt = th.heating_time / n_steps if n_steps else bio.default_dt()
    n_parts = max(1, min(n_steps, round(th.heating_time / th.feedback_interval)))
    bounds = np.linspace(0, n_steps, n_parts + 1).round().astype(int)
    probe = np.unravel_index(int(np.argmax(heat_source)), heat_source.shape)
    probe_ij = (int(probe[0]), int(probe[1]))

    alpha0 = setup.medium.alpha.copy()
    coagulated = np.zeros(setup.grid.shape, dtype=bool)
    temp: float | FloatArray = th.initial_temperature
    dose: FloatArray | None = None
    tmax: FloatArray | None = None
    times: list[FloatArray] = [np.zeros(1)]
    trace: list[FloatArray] = [np.array([th.initial_temperature])]
    q, current, updates, t_off = heat_source, acoustic, 0, 0.0
    speed_change = np.zeros(setup.grid.shape)
    last_speed = setup.medium.sound_speed

    def interior(qq: FloatArray) -> FloatArray:
        out = np.zeros_like(qq)
        out[acoustic.interior] = qq[acoustic.interior]
        return out

    def advance(src: FloatArray, steps: int, cooling: float) -> ThermalResult:
        nonlocal temp, dose, tmax, t_off
        r = bio.simulate_sequence(
            [(src, steps * dt)], cooling_time=cooling, initial_temperature=temp,
            initial_dose=dose, dt=dt if cooling == 0.0 else None, probe=probe_ij,
            duty_cycle=th.duty_cycle, perfusion_shutdown=th.perfusion_shutdown,
        )
        times.append(r.times[1:] + t_off)
        trace.append(r.probe_temperature[1:])
        t_off += float(r.times[-1])
        temp, dose = r.temperature_final, r.cem43
        tmax = r.temperature_max if tmax is None else np.maximum(tmax, r.temperature_max)
        return r

    for k in range(n_parts):
        advance(interior(q), int(bounds[k + 1] - bounds[k]), 0.0)
        assert dose is not None
        now = dose >= CEM43_THRESHOLD
        coag_changed = th.coagulation_absorption != 1.0 and bool(np.any(now != coagulated))
        if k < n_parts - 1 and (coag_changed or th.thermal_lensing):
            coagulated = now if th.coagulation_absorption != 1.0 else coagulated
            medium = dataclasses.replace(
                setup.medium, alpha=np.where(coagulated, th.coagulation_absorption, 1.0) * alpha0
            )
            if th.thermal_lensing:
                medium = dataclasses.replace(
                    medium,
                    sound_speed=sound_speed_at_temperature(
                        setup.medium, temp, th.initial_temperature, th.sound_speed_slopes
                    ),
                )
                last_speed = medium.sound_speed
                change = np.abs(last_speed - setup.medium.sound_speed)
                speed_change = np.maximum(speed_change, change)
            sim = _simulation(config, setup.grid, medium, setup.pml, setup.simulation.backend)
            sim.add_source(setup.transducer.to_source(setup.grid, setup.c0))
            current = sim.run_cw(
                t_end=config.simulation.t_end,
                record_periods=config.simulation.record_cycles,
                harmonics=config.simulation.harmonics,
                ramp_cycles=config.source.ramp_cycles,
                progress=progress,
            )
            q = sim.heat_source(current)
            updates += 1
    heat_end = np.array(temp, dtype=np.float64)
    final = advance(np.zeros(setup.grid.shape), 0, th.cooling_time)
    assert dose is not None and tmax is not None
    result = ThermalResult(
        times=np.concatenate(times),
        probe_temperature=np.concatenate(trace),
        probe_index=probe_ij,
        temperature_max=tmax,
        temperature_end_of_heating=heat_end,
        temperature_final=final.temperature_final,
        cem43=dose,
        dt=dt,
        heating_time=th.heating_time,
        duty_cycle=th.duty_cycle,
    )
    if info is not None:
        info["sound_speed"] = last_speed
        info["sound_speed_change_max"] = float(np.max(speed_change))
    return result, current, updates


def run(
    config: RunConfig,
    out_dir: str | Path,
    backend: str | None = None,
    plots: bool = True,
    thermal: bool | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> RunOutput:
    """Run acoustics (+ optional thermal) and write ``<name>.npz``, JSON metrics and PNGs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    setup = build(config, backend)
    acoustic, metrics, heat_sources = run_acoustics(config, setup, progress)
    scan_sources = heat_sources if setup.scan else []
    metrics["source_amplitude_Pa"] = setup.transducer.amplitude
    metrics["source_power_W"] = setup.transducer.acoustic_power(setup.c0, setup.rho0)

    do_thermal = config.thermal.enabled if thermal is None else thermal
    thermal_result: ThermalResult | None = None
    lensed_speed: FloatArray | None = None
    q = heat_sources[0]
    if do_thermal:
        if config.thermal.feedback_interval is not None:
            info: dict[str, Any] = {}
            thermal_result, final_acoustic, updates = run_thermal_feedback(
                config, setup, acoustic, heat_sources[0], progress, info
            )
            if config.thermal.thermal_lensing:
                metrics["sound_speed_change_max_m_s"] = info["sound_speed_change_max"]
                lensed_speed = info["sound_speed"]
            metrics["feedback_updates"] = float(updates)
            metrics["final_peak_amplitude_Pa"] = float(
                np.max(final_acoustic.amplitude[final_acoustic.interior])
            )
        else:
            thermal_result = run_thermal(config, setup, acoustic, heat_sources)
        metrics["temperature_max_C"] = float(np.max(thermal_result.temperature_max))
        if metrics["temperature_max_C"] >= 100.0:
            warnings.warn(
                f"the peak temperature reaches {metrics['temperature_max_C']:.0f} degC: tissue "
                "water would boil, which the model does not include; lower the power",
                RuntimeWarning,
                stacklevel=2,
            )
        metrics["cem43_max_min"] = float(np.max(thermal_result.cem43))
        metrics.update(lesion_metrics(setup.grid, thermal_result.cem43, region=acoustic.interior))
        metrics["thermal_dt_s"] = thermal_result.dt
        metrics["duty_cycle"] = config.thermal.duty_cycle

    files: list[Path] = []
    npz_path = out / f"{config.name}.npz"
    arrays: dict[str, Any] = {
        "x": setup.grid.x,
        "y": setup.grid.y,
        "sound_speed": setup.medium.sound_speed,
        "density": setup.medium.density,
        "alpha_np_per_m": setup.medium.alpha,
        "labels": setup.medium.labels,
        "pressure_amplitude": acoustic.amplitude,
        "pressure_phase": acoustic.phase,
        "peak_positive": acoustic.peak_positive,
        "peak_negative": acoustic.peak_negative,
        "intensity": acoustic.intensity,
        "heat_source": q,
        "pml_cells": np.array([setup.pml.nx_cells, setup.pml.ny_cells]),
        "axisymmetric": np.array(setup.grid.axisymmetric),
        "nonlinear": np.array(config.simulation.nonlinear),
    }
    if acoustic.harmonics is not None:
        arrays["harmonic_amplitudes"] = acoustic.harmonics
    if lensed_speed is not None:
        arrays["sound_speed_heated"] = lensed_speed
    if scan_sources:
        arrays["scan_offsets"] = np.array(setup.scan)
        arrays["scan_heat_sources"] = np.stack(scan_sources)
    if thermal_result is not None:
        arrays.update(
            temperature_max=thermal_result.temperature_max,
            cem43=thermal_result.cem43,
            probe_times=thermal_result.times,
            probe_temperature=thermal_result.probe_temperature,
        )
    np.savez_compressed(npz_path, **arrays)
    files.append(npz_path)

    meta_path = out / f"{config.name}_metrics.json"
    meta = {"config": config.to_dict(), "metrics": metrics,
            "material_names": setup.medium.material_names}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    files.append(meta_path)

    if plots:
        from .plotting import save_run_figures

        files.extend(save_run_figures(out, config.name, setup, acoustic, thermal_result))
    return RunOutput(config, setup, acoustic, thermal_result, metrics, files)
