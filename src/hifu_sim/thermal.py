"""Pennes bioheat equation and CEM43 thermal dose.

The temperature rise produced by the acoustic field is computed from

    rho C dT/dt = div(k grad T) - w_b c_b (T - T_a) + Q,      Q = 2 alpha I

where ``alpha`` is the amplitude attenuation [Np/m] and ``I`` the time-averaged
intensity, so ``Q`` [W/m^3] is the absorbed power density (Pennes, 1948). The thermal
dose is expressed in cumulative equivalent minutes at 43 degC (Sapareto & Dewey, 1984)

    CEM43 = sum_n  R^(43 - T_n) dt_n / 60,   R = 0.5 if T >= 43 else 0.25.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from . import kernels
from .grid import FloatArray, Grid
from .medium import Medium

#: Specific heat of blood [J/(kg K)].
BLOOD_SPECIFIC_HEAT = 3617.0

#: Time step [s] when neither conduction nor perfusion limits it; it keeps the CEM43
#: sum accurate while the temperature rises.
UNLIMITED_DT = 0.01

#: Commonly used lethal-dose threshold for soft tissue [min].
CEM43_THRESHOLD = 240.0


def absorbed_power_density(alpha: FloatArray, intensity: FloatArray) -> FloatArray:
    """Heat source ``Q = 2 alpha I`` [W/m^3] for amplitude attenuation ``alpha`` [Np/m]."""
    q: FloatArray = 2.0 * alpha * intensity
    return q


def cem43_rate(temperature: ArrayLike) -> FloatArray:
    """Dose rate ``R^(43 - T)`` in equivalent minutes per minute."""
    t = np.asarray(temperature, dtype=np.float64)
    r = np.where(t >= 43.0, 0.5, 0.25)
    rate: FloatArray = r ** (43.0 - t)
    return rate


def cem43(temperature_history: ArrayLike, dt: float) -> FloatArray:
    """Thermal dose [min] of a temperature history sampled every ``dt`` seconds.

    The first axis of ``temperature_history`` is time; the result has the remaining
    shape (a scalar array for a 1D history).
    """
    t = np.asarray(temperature_history, dtype=np.float64)
    dose: FloatArray = np.sum(cem43_rate(t), axis=0) * (dt / 60.0)
    return dose


@dataclass
class ThermalResult:
    times: FloatArray  # sample times [s]
    probe_temperature: FloatArray  # temperature at the probe cell vs time [degC]
    probe_index: tuple[int, int]
    temperature_max: FloatArray  # max temperature reached per cell [degC]
    temperature_end_of_heating: FloatArray
    temperature_final: FloatArray
    cem43: FloatArray  # accumulated thermal dose per cell [min]
    dt: float  # time step during heating [s] (cooling may use a slightly smaller one)
    heating_time: float
    duty_cycle: float = 1.0
    pulse_period: float | None = None


def pulse_on_time(t: float, duty_cycle: float, pulse_period: float | None) -> float:
    """Time the source has been on by time ``t`` for pulses starting at ``t = 0``.

    The source is on during ``[n P, n P + D P)`` for ``P = pulse_period`` and
    ``D = duty_cycle``; with ``pulse_period=None`` it is on all the time, scaled by
    ``duty_cycle`` (the time-averaged limit of fast pulsing).
    """
    if pulse_period is None:
        return duty_cycle * t
    n, rem = divmod(t, pulse_period)
    return n * duty_cycle * pulse_period + min(rem, duty_cycle * pulse_period)


def _harmonic_mean(a: FloatArray, b: FloatArray) -> FloatArray:
    """``2 a b / (a + b)``, zero where both are zero (an insulating face)."""
    total = a + b
    out: FloatArray = np.divide(
        2.0 * a * b, total, out=np.zeros_like(total), where=total > 0.0
    )
    return out


class BioheatSolver:
    """Explicit finite-volume solver for the Pennes equation on the acoustic grid.

    Conductivity at a face is the harmonic mean of its neighbours, which keeps the heat
    flux continuous across material interfaces. The outer boundary is held at the
    initial temperature (body core far from the focus). On an axisymmetric grid the
    radial flux is weighted by the face radius, so no heat crosses the axis ``r = 0``
    and the scheme conserves the volume integral ``sum rho C T 2 pi r dx dr``.
    """

    def __init__(
        self,
        grid: Grid,
        medium: Medium,
        arterial_temperature: float = 37.0,
        blood_specific_heat: float = BLOOD_SPECIFIC_HEAT,
        backend: str = "auto",
    ) -> None:
        self.grid = grid
        # "auto"/"numba": fused Numba step when installed; "numpy"/"naive": NumPy
        self.backend = kernels.resolve_backend(backend)
        self.medium = medium
        self.t_arterial = arterial_temperature
        self.rho_c = medium.density * medium.specific_heat
        self.perf = medium.perfusion * blood_specific_heat  # W/(m^3 K)
        k = medium.thermal_conductivity
        kp = np.pad(k, 1, mode="edge")
        self.kx = _harmonic_mean(kp[1:, 1:-1], kp[:-1, 1:-1])
        self.ky = _harmonic_mean(kp[1:-1, 1:], kp[1:-1, :-1])
        if grid.axisymmetric:
            # (1/r) d(r k dT/dr)/dr: weight face fluxes by r_f, divide by r_c later
            self.ky = self.ky * grid.y_faces[None, :]
            self._inv_r: FloatArray | None = 1.0 / grid.y[None, :]
        else:
            self._inv_r = None

    def stable_dt(self, safety: float = 0.9) -> float:
        dx, dy = self.grid.dx, self.grid.spacing_y
        k = self.medium.thermal_conductivity
        denom = 2.0 * k * (1.0 / dx**2 + 1.0 / dy**2) + self.perf
        limited = denom > 0.0
        if not np.any(limited):
            return float("inf")  # no conduction or perfusion: any step is stable
        return float(safety * np.min(self.rho_c[limited] / denom[limited]))

    def default_dt(self) -> float:
        """Step used when none is given: :meth:`stable_dt`, or
        :data:`UNLIMITED_DT` when nothing limits it (no conduction and no perfusion)."""
        dt = self.stable_dt()
        return dt if np.isfinite(dt) else UNLIMITED_DT

    def _rhs(
        self, temp: FloatArray, q: FloatArray, t_boundary: float,
        perf: FloatArray | None = None,
    ) -> FloatArray:
        dx, dy = self.grid.dx, self.grid.spacing_y
        tp = np.pad(temp, 1, mode="constant", constant_values=t_boundary)
        fx = self.kx * (tp[1:, 1:-1] - tp[:-1, 1:-1]) / dx  # flux on x faces (nx+1, ny)
        fy = self.ky * (tp[1:-1, 1:] - tp[1:-1, :-1]) / dy
        div_y = (fy[:, 1:] - fy[:, :-1]) / dy
        if self._inv_r is not None:
            div_y *= self._inv_r
        div = (fx[1:] - fx[:-1]) / dx + div_y
        perf = self.perf if perf is None else perf
        rhs: FloatArray = (div - perf * (temp - self.t_arterial) + q) / self.rho_c
        return rhs

    def simulate(
        self,
        heat_source: FloatArray,
        heating_time: float,
        cooling_time: float = 0.0,
        initial_temperature: float | FloatArray | None = None,
        dt: float | None = None,
        probe: tuple[int, int] | None = None,
        conduction: bool = True,
        duty_cycle: float = 1.0,
        pulse_period: float | None = None,
        perfusion_shutdown: float | None = None,
    ) -> ThermalResult:
        """Heat with ``heat_source`` [W/m^3] for ``heating_time`` s, then cool.

        ``probe`` is the cell whose temperature history is returned; by default the cell
        with the largest heat source. ``conduction=False`` drops the diffusion term
        (useful for analytic checks). ``initial_temperature`` is a scalar or a map; the
        outer boundary is held at the scalar value, or at the arterial temperature for a
        map.

        ``duty_cycle`` and ``pulse_period`` describe pulsed sonication: the source is on
        for ``duty_cycle * pulse_period`` at the start of every period. Each time step
        applies the source scaled by the fraction of the step it was on, so the delivered
        energy is exact even when the pulses are not a whole number of steps. The time
        step is shrunk slightly so heating and cooling end exactly on time.

        ``perfusion_shutdown`` (a dose in CEM43 minutes, e.g. 240) stops blood perfusion
        for good in every cell once its dose reaches that value, a simple model of the
        vascular shutdown seen in coagulated tissue.
        """
        return self.simulate_sequence(
            [(heat_source, heating_time)], cooling_time=cooling_time,
            initial_temperature=initial_temperature, dt=dt, probe=probe, conduction=conduction,
            duty_cycle=duty_cycle, pulse_period=pulse_period,
            perfusion_shutdown=perfusion_shutdown,
        )

    def simulate_sequence(
        self,
        sonications: Sequence[tuple[FloatArray, float]],
        cooling_time: float = 0.0,
        initial_temperature: float | FloatArray | None = None,
        dt: float | None = None,
        probe: tuple[int, int] | None = None,
        conduction: bool = True,
        duty_cycle: float = 1.0,
        pulse_period: float | None = None,
        perfusion_shutdown: float | None = None,
        initial_dose: FloatArray | None = None,
    ) -> ThermalResult:
        """Apply a sequence of ``(heat_source, duration)`` sonications, then cool.

        This models treating a volume by moving the focus from point to point (for
        example the heat sources of several steered CW runs) or a change of power during a
        treatment. A zero heat source gives a pause. Pulsing restarts with each
        sonication; ``heating_time`` in the result is the total duration of all of them.
        The default probe is the cell with the largest total heat. ``initial_dose``
        continues from an earlier run's CEM43 map (with ``initial_temperature`` set to its
        final temperature), so a treatment can be split into parts without changing the
        result. Other arguments as in :meth:`simulate`.
        """
        if not sonications:
            raise ValueError("give at least one sonication")
        for q_k, t_k in sonications:
            if q_k.shape != self.grid.shape:
                raise ValueError("heat source has the wrong shape")
            if t_k < 0.0:
                raise ValueError("sonication durations must be non-negative")
        if not 0.0 <= duty_cycle <= 1.0:
            raise ValueError("duty_cycle must be in [0, 1]")
        if pulse_period is not None and pulse_period <= 0.0:
            raise ValueError("pulse_period must be positive")
        if initial_temperature is None:
            temp = np.full(self.grid.shape, self.t_arterial, dtype=np.float64)
            t_boundary = self.t_arterial
        elif np.ndim(initial_temperature) == 0:
            t_boundary = float(initial_temperature)  # type: ignore[arg-type]
            temp = np.full(self.grid.shape, t_boundary, dtype=np.float64)
        else:
            temp = np.array(initial_temperature, dtype=np.float64)
            if temp.shape != self.grid.shape:
                raise ValueError("initial temperature map has the wrong shape")
            t_boundary = self.t_arterial
        dt = self.default_dt() if dt is None else dt
        if conduction and dt > self.stable_dt(safety=1.0):
            raise ValueError(f"thermal dt={dt:.3g} s exceeds the explicit stability limit")

        def plan(duration: float) -> tuple[int, float]:
            n = int(np.ceil(duration / dt - 1e-9))
            return n, (duration / n if n else dt)

        zero = np.zeros_like(temp)
        # (heat source, steps, step length, pulsed?)
        segments = [(q_k, *plan(t_k), True) for q_k, t_k in sonications]
        segments.append((zero, *plan(cooling_time), False))
        n_total = sum(seg[1] for seg in segments)
        n_heat = n_total - segments[-1][1]
        heating_time = float(sum(t_k for _, t_k in sonications))
        if probe is None:
            total = np.sum([q_k * t_k for q_k, t_k in sonications], axis=0)
            if not np.any(total):
                total = sonications[0][0]
            pi, pj = np.unravel_index(int(np.argmax(total)), total.shape)
            probe = (int(pi), int(pj))

        tmax = temp.copy()
        if initial_dose is None:
            dose = np.zeros(self.grid.shape)
        else:
            dose = np.array(initial_dose, dtype=np.float64)
            if dose.shape != self.grid.shape:
                raise ValueError("initial dose map has the wrong shape")
        times = np.empty(n_total + 1)
        trace = np.empty(n_total + 1)
        times[0], trace[0] = 0.0, temp[probe]
        t_heat_end = temp.copy()
        fused = kernels.bioheat_numba if self.backend == "numba" and conduction else None
        buf = np.empty_like(temp)
        inv_rho_c = 1.0 / self.rho_c
        inv_r = (
            np.ascontiguousarray(self._inv_r[0]) if self._inv_r is not None
            else np.ones(self.grid.ny)
        )
        inv_dx2 = 1.0 / self.grid.dx**2
        inv_dy2 = 1.0 / self.grid.spacing_y**2
        perf = self.perf.copy() if perfusion_shutdown is not None else self.perf
        if perfusion_shutdown is not None:
            perf[dose >= perfusion_shutdown] = 0.0
        t_start = 0.0
        n = 0
        for q_seg, n_seg, step, pulsed in segments:
            for m in range(n_seg):
                if pulsed:
                    frac = (
                        pulse_on_time((m + 1) * step, duty_cycle, pulse_period)
                        - pulse_on_time(m * step, duty_cycle, pulse_period)
                    ) / step
                    q = q_seg if frac == 1.0 else q_seg * frac
                else:
                    q = q_seg
                if fused is not None:
                    fused(temp, buf, q, self.kx, self.ky, inv_r, perf, inv_rho_c,
                          self.t_arterial, t_boundary, inv_dx2, inv_dy2, step, tmax, dose,
                          step / 60.0)
                    temp, buf = buf, temp
                else:
                    if conduction:
                        rhs = self._rhs(temp, q, t_boundary, perf)
                    else:
                        rhs = (q - perf * (temp - self.t_arterial)) / self.rho_c
                    temp = temp + step * rhs
                    np.maximum(tmax, temp, out=tmax)
                    dose += cem43_rate(temp) * (step / 60.0)
                if perfusion_shutdown is not None:
                    perf[dose >= perfusion_shutdown] = 0.0
                n += 1
                times[n] = t_start + (m + 1) * step
                trace[n] = temp[probe]
                if n == n_heat:
                    t_heat_end = temp.copy()
            t_start += n_seg * step
        return ThermalResult(
            times=times,
            probe_temperature=trace,
            probe_index=probe,
            temperature_max=tmax,
            temperature_end_of_heating=t_heat_end,
            temperature_final=temp,
            cem43=dose,
            dt=segments[0][2],
            heating_time=heating_time,
            duty_cycle=duty_cycle,
            pulse_period=pulse_period,
        )
