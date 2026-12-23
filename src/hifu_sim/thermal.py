"""Pennes bioheat equation and CEM43 thermal dose.

The temperature rise produced by the acoustic field is computed from

    rho C dT/dt = div(k grad T) - w_b c_b (T - T_a) + Q,      Q = 2 alpha I

where ``alpha`` is the amplitude attenuation [Np/m] and ``I`` the time-averaged
intensity, so ``Q`` [W/m^3] is the absorbed power density (Pennes, 1948). The thermal
dose is expressed in cumulative equivalent minutes at 43 degC (Sapareto & Dewey, 1984)

    CEM43 = sum_n  R^(43 - T_n) dt_n / 60,   R = 0.5 if T >= 43 else 0.25.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from . import kernels
from .grid import FloatArray, Grid
from .medium import Medium

#: Specific heat of blood [J/(kg K)].
BLOOD_SPECIFIC_HEAT = 3617.0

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
        self.kx = 2.0 * kp[1:, 1:-1] * kp[:-1, 1:-1] / (kp[1:, 1:-1] + kp[:-1, 1:-1])
        self.ky = 2.0 * kp[1:-1, 1:] * kp[1:-1, :-1] / (kp[1:-1, 1:] + kp[1:-1, :-1])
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
        return float(safety * np.min(self.rho_c / denom))

    def _rhs(self, temp: FloatArray, q: FloatArray, t_boundary: float) -> FloatArray:
        dx, dy = self.grid.dx, self.grid.spacing_y
        tp = np.pad(temp, 1, mode="constant", constant_values=t_boundary)
        fx = self.kx * (tp[1:, 1:-1] - tp[:-1, 1:-1]) / dx  # flux on x faces (nx+1, ny)
        fy = self.ky * (tp[1:-1, 1:] - tp[1:-1, :-1]) / dy
        div_y = (fy[:, 1:] - fy[:, :-1]) / dy
        if self._inv_r is not None:
            div_y *= self._inv_r
        div = (fx[1:] - fx[:-1]) / dx + div_y
        rhs: FloatArray = (div - self.perf * (temp - self.t_arterial) + q) / self.rho_c
        return rhs

    def simulate(
        self,
        heat_source: FloatArray,
        heating_time: float,
        cooling_time: float = 0.0,
        initial_temperature: float | None = None,
        dt: float | None = None,
        probe: tuple[int, int] | None = None,
        conduction: bool = True,
        duty_cycle: float = 1.0,
        pulse_period: float | None = None,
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
        """
        if heat_source.shape != self.grid.shape:
            raise ValueError("heat source has the wrong shape")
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
        dt = self.stable_dt() if dt is None else dt
        if conduction and dt > self.stable_dt(safety=1.0):
            raise ValueError(f"thermal dt={dt:.3g} s exceeds the explicit stability limit")
        n_heat = int(np.ceil(heating_time / dt - 1e-9))
        n_cool = int(np.ceil(cooling_time / dt - 1e-9))
        dt_heat = heating_time / n_heat if n_heat else dt
        dt_cool = cooling_time / n_cool if n_cool else dt
        if probe is None:
            pi, pj = np.unravel_index(int(np.argmax(heat_source)), heat_source.shape)
            probe = (int(pi), int(pj))

        tmax = temp.copy()
        dose = np.zeros(self.grid.shape)
        zero = np.zeros_like(temp)
        times = np.empty(n_heat + n_cool + 1)
        trace = np.empty(n_heat + n_cool + 1)
        times[0], trace[0] = 0.0, temp[probe]
        t_heat_end = temp.copy()
        fused = kernels.bioheat_numba if self.backend == "numba" else None
        buf = np.empty_like(temp)
        inv_rho_c = 1.0 / self.rho_c
        inv_r = (
            np.ascontiguousarray(self._inv_r[0]) if self._inv_r is not None
            else np.ones(self.grid.ny)
        )
        inv_dx2 = 1.0 / self.grid.dx**2
        inv_dy2 = 1.0 / self.grid.spacing_y**2
        t = 0.0
        for n in range(n_heat + n_cool):
            if n < n_heat:
                step = dt_heat
                t_next = (n + 1) * dt_heat
                frac = (
                    pulse_on_time(t_next, duty_cycle, pulse_period)
                    - pulse_on_time(t, duty_cycle, pulse_period)
                ) / step
                q = heat_source if frac == 1.0 else heat_source * frac
            else:
                step = dt_cool
                t_next = heating_time + (n + 1 - n_heat) * dt_cool
                q = zero
            if conduction and fused is not None:
                fused(temp, buf, q, self.kx, self.ky, inv_r, self.perf, inv_rho_c,
                      self.t_arterial, t_boundary, inv_dx2, inv_dy2, step, tmax, dose,
                      step / 60.0)
                temp, buf = buf, temp
            elif conduction:
                temp = temp + step * self._rhs(temp, q, t_boundary)
            else:
                temp = temp + step * (q - self.perf * (temp - self.t_arterial)) / self.rho_c
            if not (conduction and fused is not None):
                np.maximum(tmax, temp, out=tmax)
                dose += cem43_rate(temp) * (step / 60.0)
            t = t_next
            times[n + 1] = t
            trace[n + 1] = temp[probe]
            if n == n_heat - 1:
                t_heat_end = temp.copy()
        return ThermalResult(
            times=times,
            probe_temperature=trace,
            probe_index=probe,
            temperature_max=tmax,
            temperature_end_of_heating=t_heat_end,
            temperature_final=temp,
            cem43=dose,
            dt=dt_heat,
            heating_time=n_heat * dt_heat,
            duty_cycle=duty_cycle,
            pulse_period=pulse_period,
        )
