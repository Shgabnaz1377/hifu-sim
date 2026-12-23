"""Find the source amplitude that reaches a thermal target.

With linear acoustics the heat source scales with the square of the surface pressure,
``Q(s) = s Q(1)`` for an amplitude ``sqrt(s) A``, so one acoustic run serves every
amplitude and only the (fast) bioheat step is repeated. The Pennes equation is linear
in ``Q`` too when the tissue starts at the arterial temperature, so a peak-temperature
target is met in closed form; lesion targets depend on the CEM43 dose, which is not
linear, and are found by bisection on ``s``.

This is a numerical exercise on the model, not treatment planning.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .analysis import lesion_metrics
from .config import RunConfig, build, run_acoustics, run_thermal
from .thermal import ThermalResult

#: Targets understood by :func:`plan`, with their units.
TARGETS = {
    "temperature_max_C": "degC",
    "lesion_length_m": "m",
    "lesion_width_m": "m",
    "lesion_size": "m^3 (axisymmetric) or m^2 (planar)",
}


@dataclass
class PlanResult:
    target: str
    value: float  # requested value
    achieved: float  # value reached at the returned amplitude
    scale: float  # heat-source multiplier s
    amplitude_Pa: float  # surface pressure sqrt(s) * A
    power: float  # radiated power, W (bowl) or W/m (arc)
    evaluations: int  # bioheat runs used
    thermal: ThermalResult


def _measure(target: str, thermal: ThermalResult, grid: object, region: object) -> float:
    if target == "temperature_max_C":
        return float(np.max(thermal.temperature_max))
    m = lesion_metrics(grid, thermal.cem43, region=region)  # type: ignore[arg-type]
    if target == "lesion_size":
        return m.get("lesion_volume_m3", m.get("lesion_area_m2", 0.0))
    return m[target]


def find_scale(
    evaluate: Callable[[float], float],
    value: float,
    rel_tol: float = 1e-3,
    max_evaluations: int = 60,
) -> tuple[float, int]:
    """Smallest ``s > 0`` with ``evaluate(s) >= value`` for an increasing ``evaluate``.

    Brackets by doubling or halving from ``s = 1``, then bisects in ``log s`` until the
    bracket is narrower than ``rel_tol``. Returns ``(s, evaluations)``.
    """
    n = 0

    def f(s: float) -> float:
        nonlocal n
        n += 1
        if n > max_evaluations:
            raise RuntimeError("no amplitude reaches the target within the search limit")
        return evaluate(s)

    lo, hi = 1.0, 1.0
    if f(1.0) >= value:
        lo = 0.5
        while f(lo) >= value:
            hi, lo = lo, lo / 2.0
            if lo < 1e-12:
                raise RuntimeError("the target is reached at any amplitude")
    else:
        hi = 2.0
        while f(hi) < value:
            lo, hi = hi, hi * 2.0
            if hi > 1e12:
                raise RuntimeError("no amplitude reaches the target")
    while hi / lo > 1.0 + rel_tol:
        mid = math.sqrt(lo * hi)
        if f(mid) >= value:
            hi = mid
        else:
            lo = mid
    return hi, n


def plan(
    config: RunConfig,
    target: str,
    value: float,
    backend: str | None = None,
    progress: Callable[[int, int], None] | None = None,
    rel_tol: float = 1e-3,
) -> PlanResult:
    """Surface pressure at which the run described by ``config`` reaches ``target``.

    ``target`` is one of :data:`TARGETS`: the peak temperature, or the length, width or
    size of the 240 CEM43 lesion. Needs linear acoustics (``simulation.nonlinear: false``),
    because only then does the heat scale with the amplitude squared.
    """
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; choose from {sorted(TARGETS)}")
    if config.simulation.nonlinear:
        raise ValueError("planning needs linear acoustics: with nonlinear propagation the "
                         "heat does not scale with the amplitude squared")
    if config.thermal.coagulation_absorption != 1.0:
        raise ValueError("planning re-uses one acoustic field, so it cannot follow "
                         "thermal.coagulation_absorption; set it to 1")
    if config.thermal.thermal_lensing:
        raise ValueError("planning re-uses one acoustic field, so it cannot follow "
                         "thermal.thermal_lensing; turn it off")
    if value <= 0.0:
        raise ValueError("the target value must be positive")
    t0 = config.thermal.initial_temperature
    if target == "temperature_max_C" and value <= t0:
        raise ValueError(f"the target temperature must exceed the initial {t0:g} degC")
    setup = build(config, backend)
    acoustic, _, sources = run_acoustics(config, setup, progress)
    region = acoustic.interior
    results: dict[float, ThermalResult] = {}

    def evaluate(s: float) -> float:
        results[s] = run_thermal(config, setup, acoustic, sources, scale=s)
        return _measure(target, results[s], setup.grid, region)

    if target == "temperature_max_C" and config.thermal.perfusion_shutdown is None:
        # temperature rise is linear in Q: one run, then exact rescaling (checked)
        rise = evaluate(1.0) - t0
        if rise <= 0.0:
            raise RuntimeError("the source does not heat the tissue")
        scale = (value - t0) / rise
        evaluate(scale)
        evaluations = 2
    else:
        scale, evaluations = find_scale(evaluate, value, rel_tol=rel_tol)
    thermal = results[scale]
    tr = setup.transducer
    amplitude = tr.amplitude * math.sqrt(scale)
    power = tr.acoustic_power(setup.c0, setup.rho0) * scale
    return PlanResult(
        target=target,
        value=value,
        achieved=_measure(target, thermal, setup.grid, region),
        scale=scale,
        amplitude_Pa=amplitude,
        power=power,
        evaluations=evaluations,
        thermal=thermal,
    )
