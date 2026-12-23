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
from .medium import Medium, Region
from .pml import PML
from .solver import CWResult, Simulation
from .source import ArcTransducer, BowlTransducer
from .thermal import BioheatSolver, ThermalResult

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
            regions=[Region.from_dict(r) for r in (m.get("regions") or [])],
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
            amplitude=float(s.get("amplitude", SourceConfig.amplitude)),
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
        solver = SolverConfig(
            cfl=float(sim.get("cfl", SolverConfig.cfl)),
            record_cycles=int(sim.get("record_cycles", SolverConfig.record_cycles)),
            backend=str(sim.get("backend", SolverConfig.backend)),
            t_end=None if sim.get("t_end") is None else float(sim["t_end"]),
            nonlinear=bool(sim.get("nonlinear", False)),
            harmonics=int(sim.get("harmonics", 3 if sim.get("nonlinear") else 1)),
            order=int(sim.get("order", SolverConfig.order)),
            absorption=str(sim.get("absorption", SolverConfig.absorption)),
        )

        th = _take(
            d,
            "thermal",
            {"enabled", "heating_time", "cooling_time", "initial_temperature", "duty_cycle",
             "pulse_period", "perfusion_shutdown"},
        )
        thermal = ThermalConfig(
            enabled=bool(th.get("enabled", True)),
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
        )
        if not 0.0 <= thermal.duty_cycle <= 1.0:
            raise ValueError("thermal.duty_cycle must be between 0 and 1")
        if thermal.pulse_period is not None and thermal.pulse_period <= 0.0:
            raise ValueError("thermal.pulse_period must be positive")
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
    sim = Simulation(
        grid, medium, f0, pml=pml, cfl=config.simulation.cfl,
        backend=backend or config.simulation.backend,
        nonlinear=config.simulation.nonlinear,
        order=config.simulation.order,
        absorption=config.simulation.absorption_model,
    )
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
    q = heat_sources[0]
    if do_thermal:
        thermal_result = run_thermal(config, setup, acoustic, heat_sources)
        metrics["temperature_max_C"] = float(np.max(thermal_result.temperature_max))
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
