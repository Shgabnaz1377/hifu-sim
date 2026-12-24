"""Finite-difference time-domain solver for 2D linear acoustics.

Governing equations (lossy, heterogeneous)::

    rho du/dt = -grad p
    dp/dt     = -rho c^2 div u / (1 - 2 beta p / (rho c^2)) - eta p + S,    eta = 2 alpha c

The factor ``1 / (1 - 2 beta p / (rho c^2))`` is present only with ``nonlinear=True``;
it makes the local wave speed ``c (1 + beta p / (rho c^2))``, the quadratic
nonlinearity of the Westervelt equation for progressive waves (``beta = 1 + B/2A``).

On a staggered grid (pressure at cell centres, velocity on faces) with leapfrog time
stepping. The pressure is split into ``px + py`` so that a perfectly matched layer
with damping ``sigma_x(x)`` and ``sigma_y(y)`` can be applied per direction. Damping
terms are integrated semi-implicitly (Crank-Nicolson on the decay term), which is
unconditionally stable for any ``sigma`` or ``eta``.

On an axisymmetric grid (``Grid(axisymmetric=True)``) ``y`` is the radius ``r`` and the
divergence gains its cylindrical form ``du_x/dx + (1/r) d(r u_r)/dr``. The solver then
stores ``w = r u_r`` on the radial faces instead of ``u_r``; the velocity update for
``w`` is the Cartesian one with its coefficient multiplied by ``r`` (constant in time),
and the pressure update divides by the cell-centre radius. The same kernels therefore
serve both geometries, and ``w = 0`` on the face ``r = 0`` is exactly the symmetry
condition.
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from . import kernels
from .grid import FloatArray, Grid, cfl_limit, cfl_time_step
from .kernels import Coefficients, Fields, Workspace, get_step_function, resolve_backend
from .medium import Medium
from .pml import PML
from .source import PressureSource

ABSORPTION_MODELS = ("constant", "power_law")


def split_absorption(
    alpha: FloatArray, alpha_power: FloatArray | None, model: str, fit_harmonic: float = 3.0
) -> tuple[FloatArray, FloatArray]:
    """Split ``alpha(f0)`` into constant and ``f^2`` parts, ``(a0, a2)``.

    ``"constant"`` returns ``(alpha, 0)``. ``"power_law"`` matches
    ``alpha(f0) h^y`` at ``h = fit_harmonic`` with ``a0 + a2 h^2``:
    ``a2 = alpha (h^y - 1) / (h^2 - 1)``, ``a0 = alpha - a2`` (``y`` clipped to [0, 2]
    so that both stay non-negative).
    """
    if model == "constant" or alpha_power is None:
        return alpha.copy(), np.zeros_like(alpha)
    y = np.clip(alpha_power, 0.0, 2.0)
    h = float(fit_harmonic)
    a2 = alpha * (h**y - 1.0) / (h**2 - 1.0)
    return alpha - a2, a2


@dataclass
class _Viscous:
    zeta: FloatArray
    cx: FloatArray
    cy: FloatArray
    inv_dx: float
    inv_dy: FloatArray
    q: FloatArray
    tmp: FloatArray


@dataclass
class CWResult:
    """Steady-state (continuous-wave) field quantities on the full grid.

    ``amplitude`` and ``phase`` come from a lock-in (single-bin DFT) over whole periods
    at the drive frequency; ``peak_positive``/``peak_negative`` are the extreme
    pressures over the same recorded periods (steady state, so the start-up transient
    of the ramp does not count). ``intensity`` is the time-averaged
    plane-wave intensity ``<p^2> / (rho c)`` [W/m^2], averaged over the recorded periods
    and so including any harmonics (for a pure sinusoid it equals
    ``amplitude^2 / (2 rho c)``). ``harmonics[n - 1]`` is the amplitude at ``n f`` when
    :meth:`Simulation.run_cw` was asked for harmonics (``harmonics[0] == amplitude``).
    """

    grid: Grid
    pml: PML
    frequency: float
    amplitude: FloatArray
    phase: FloatArray
    peak_positive: FloatArray
    peak_negative: FloatArray
    intensity: FloatArray
    dt: float
    n_steps: int
    elapsed: float
    backend: str
    extra: dict[str, float] = field(default_factory=dict)
    harmonics: FloatArray | None = None

    @property
    def interior(self) -> tuple[slice, slice]:
        return self.pml.interior(self.grid.shape, self.grid.axisymmetric)

    def peak_location(self, mask: NDArray[np.bool_] | None = None) -> tuple[float, float]:
        """``(x, y)`` [m] of the largest amplitude outside the PML (and inside ``mask``)."""
        amp = np.zeros_like(self.amplitude)
        sl = self.interior
        amp[sl] = self.amplitude[sl]
        if mask is not None:
            amp = np.where(mask, amp, 0.0)
        i, j = np.unravel_index(int(np.argmax(amp)), amp.shape)
        return float(self.grid.x[i]), float(self.grid.y[j])


class Simulation:
    """Time-domain acoustic simulation on a 2D grid.

    Parameters
    ----------
    grid, medium:
        Geometry and property maps (``medium`` arrays must have ``grid.shape``).
    frequency:
        Reference frequency [Hz]. Used to snap ``dt`` to an integer number of steps
        per period (when ``dt`` is not given) and by :meth:`run_cw`. The attenuation
        map in ``medium`` should already be evaluated at this frequency.
    pml:
        Absorbing layer description; it occupies the outermost cells of the grid.
    cfl:
        Courant number ``c_max dt / dx``. Must be below ``1/sqrt(2)`` for ``dx == dy``.
    backend:
        ``"auto"``, ``"numpy"``, ``"numba"`` or ``"naive"``.
    order:
        Spatial order of the staggered differences, 4 (default) or 2. Fourth order
        reaches the phase accuracy of second order at 15 points per wavelength with
        only about 6, for about 1.2x (Numba) to 2x (NumPy) the work per cell.
    absorption:
        ``"constant"`` (default): one damping term ``eta = 2 alpha c`` with ``alpha``
        evaluated at ``frequency``, so every frequency is attenuated by the same Np/m.
        ``"power_law"``: the attenuation is split into that constant term plus a bulk
        viscosity, ``alpha(f) = a0 + a2 (f / f0)^2``, fitted to each cell's power law
        ``alpha(f0) (f / f0)^y`` exactly at ``f0`` and at ``absorption_fit_harmonic * f0``
        (``0 <= y <= 2``). It matters for nonlinear runs, where tissue absorbs the
        harmonics more strongly than the fundamental. ``y = 2`` (water) is reproduced at
        every frequency.
    nonlinear:
        Include quadratic nonlinearity with ``beta = medium.beta`` (``1 + B/2A``). Valid
        only up to shock formation: the second-order scheme has no shock capturing.
    """

    def __init__(
        self,
        grid: Grid,
        medium: Medium,
        frequency: float,
        pml: PML | None = None,
        cfl: float = 0.3,
        dt: float | None = None,
        backend: str = "auto",
        nonlinear: bool = False,
        order: int = 4,
        absorption: str = "constant",
        absorption_fit_harmonic: float = 3.0,
    ) -> None:
        if medium.sound_speed.shape != grid.shape:
            raise ValueError(
                f"medium shape {medium.sound_speed.shape} does not match grid {grid.shape}"
            )
        self.grid = grid
        self.medium = medium
        self.frequency = float(frequency)
        self.nonlinear = bool(nonlinear)
        if order not in (2, 4):
            raise ValueError(f"spatial order must be 2 or 4, got {order}")
        self.order = int(order)
        if absorption not in ABSORPTION_MODELS:
            raise ValueError(f"absorption must be one of {ABSORPTION_MODELS}, got {absorption!r}")
        if absorption_fit_harmonic <= 1.0:
            raise ValueError("absorption_fit_harmonic must be > 1")
        self.absorption = absorption
        self.alpha_const, self.alpha_visc = split_absorption(
            medium.alpha, medium.alpha_power, absorption, absorption_fit_harmonic
        )
        self.pml = pml if pml is not None else PML()
        ny_layers = 1 if grid.axisymmetric else 2
        if 2 * self.pml.nx_cells >= grid.nx or (
            self.pml.ny_cells > 0 and ny_layers * self.pml.ny_cells >= grid.ny
        ):
            raise ValueError("PML is thicker than half the grid")

        dy = grid.spacing_y
        if dt is None:
            self.dt = cfl_time_step(medium.c_max, grid.dx, cfl, dy, frequency, self.order)
        else:
            courant = medium.c_max * dt / grid.dx
            limit = cfl_limit(grid.dx, dy, self.order)
            if courant >= limit:
                raise ValueError(
                    f"dt={dt:.3e} s gives Courant number {courant:.3f} >= stability limit "
                    f"{limit:.3f}"
                )
            self.dt = float(dt)

        self.backend = resolve_backend(backend)
        self._step_fn = get_step_function(self.backend)
        self.coefficients = self._build_coefficients()
        self._viscous = self._build_viscous()
        self.fields = Fields.zeros(grid.nx, grid.ny)
        self._work = Workspace(grid.nx, grid.ny)
        self.sources: list[PressureSource] = []
        self._source_scale: list[FloatArray] = []
        self.n = 0

    # ------------------------------------------------------------------ setup
    def _build_coefficients(self) -> Coefficients:
        g, m, dt = self.grid, self.medium, self.dt
        dx, dy = g.dx, g.spacing_y
        c_ref = m.c_max
        sx_c = self.pml.profile(g.nx, self.pml.nx_cells, dx, c_ref, staggered=False)
        sx_f = self.pml.profile(g.nx, self.pml.nx_cells, dx, c_ref, staggered=True)[1:-1]
        low = not g.axisymmetric
        sy_c = self.pml.profile(g.ny, self.pml.ny_cells, dy, c_ref, staggered=False, low=low)
        sy_f = self.pml.profile(
            g.ny, self.pml.ny_cells, dy, c_ref, staggered=True, low=low
        )[1:-1]

        rho = m.density
        rho_fx = 0.5 * (rho[1:, :] + rho[:-1, :])
        rho_fy = 0.5 * (rho[:, 1:] + rho[:, :-1])
        bulk = rho * m.sound_speed**2
        eta = 2.0 * self.alpha_const * m.sound_speed

        def decay(sigma: FloatArray) -> tuple[FloatArray, FloatArray]:
            h = 0.5 * sigma * dt
            return (1.0 - h) / (1.0 + h), dt / (1.0 + h)

        a, b = decay(np.broadcast_to(sx_f[:, None], rho_fx.shape))
        aux, cux = a, b / (rho_fx * dx)
        a, b = decay(np.broadcast_to(sy_f[None, :], rho_fy.shape))
        auy, cuy = a, b / (rho_fy * dy)
        a, b = decay(sx_c[:, None] + eta)
        apx, cpx = a, b * bulk / dx
        a, b = decay(sy_c[None, :] + eta)
        apy, cpy = a, b * bulk / dy
        if g.axisymmetric:
            # w = r u_r on the radial faces; (1/r) d(w)/dr at the cell centres
            cuy = cuy * g.y_faces[None, 1:-1]
            cpy = cpy / g.y[None, :]

        def c64(arr: FloatArray) -> FloatArray:
            return np.ascontiguousarray(arr, dtype=np.float64)

        nl = c64(2.0 * m.beta / bulk) if self.nonlinear else None
        return Coefficients(
            aux=c64(aux), cux=c64(cux), auy=c64(auy), cuy=c64(cuy),
            apx=c64(apx), cpx=c64(cpx), apy=c64(apy), cpy=c64(cpy), nl=nl,
            order=self.order, y_low_sign=1.0 if g.axisymmetric else -1.0,
        )

    def _build_viscous(self) -> _Viscous | None:
        """Bulk-viscosity term ``rho du/dt += grad(zeta div u)`` for power-law absorption.

        A viscosity ``zeta`` attenuates plane waves by ``omega^2 zeta / (2 rho c^3)``, so
        ``zeta = 2 rho c^3 a2 / omega0^2`` gives ``a2 (f / f0)^2``. It is applied after
        each leapfrog step with a second-order stencil (operator splitting, explicit).
        """
        if not np.any(self.alpha_visc > 0):
            return None
        g, m, dt = self.grid, self.medium, self.dt
        omega0 = 2.0 * math.pi * self.frequency
        zeta = 2.0 * m.density * m.sound_speed**3 * self.alpha_visc / omega0**2
        nu = float(np.max(zeta / m.density))
        if dt * nu * 2.0 * (1.0 / g.dx**2 + 1.0 / g.spacing_y**2) > 1.0:
            raise ValueError(
                "the time step is too long for the explicit viscous absorption term; "
                "lower cfl or use absorption='constant'"
            )
        rho = m.density
        rho_fx = 0.5 * (rho[1:, :] + rho[:-1, :])
        rho_fy = 0.5 * (rho[:, 1:] + rho[:, :-1])
        cx = dt / (rho_fx * g.dx)
        cy = dt / (rho_fy * g.spacing_y)
        inv_dy = np.full((1, g.ny), 1.0 / g.spacing_y)
        if g.axisymmetric:
            cy = cy * g.y_faces[None, 1:-1]
            inv_dy = inv_dy / g.y[None, :]
        return _Viscous(
            zeta=np.ascontiguousarray(zeta), cx=cx, cy=cy, inv_dx=1.0 / g.dx, inv_dy=inv_dy,
            q=np.empty(g.shape), tmp=np.empty(g.shape),
        )

    def _apply_viscosity(self, v: _Viscous) -> None:
        f = self.fields
        if self.backend == "numba" and kernels.viscous_numba is not None:
            kernels.viscous_numba(f.ux, f.uy, v.zeta, v.cx, v.cy, v.inv_dx, v.inv_dy, v.q)
            return
        if self.backend == "naive":
            kernels._viscous_loops(f.ux, f.uy, v.zeta, v.cx, v.cy, v.inv_dx, v.inv_dy, v.q)
            return
        q, tmp = v.q, v.tmp
        np.subtract(f.ux[1:], f.ux[:-1], out=q)
        q *= v.inv_dx
        np.subtract(f.uy[:, 1:], f.uy[:, :-1], out=tmp)
        tmp *= v.inv_dy
        q += tmp
        q *= v.zeta
        if q.shape[0] > 1:
            f.ux[1:-1] += v.cx * (q[1:] - q[:-1])
        if q.shape[1] > 1:
            f.uy[:, 1:-1] += v.cy * (q[:, 1:] - q[:, :-1])

    def heat_source(self, result: CWResult) -> FloatArray:
        """Absorbed power density ``Q`` [W/m^3] of a CW result, harmonics included.

        ``Q = sum_n 2 alpha(n f0) I_n`` with ``I_n = |p_n|^2 / (2 rho c)`` and the
        attenuation the solver itself applied at ``n f0`` (see :meth:`alpha_at`), so the
        heat equals the acoustic power the run dissipated. Power in harmonics above the
        extracted ones (the rest of ``result.intensity``) is charged at the next
        harmonic. For a linear run this is ``2 alpha(f0) I``.
        """
        rho_c = self.medium.density * self.medium.sound_speed
        amps = result.harmonics if result.harmonics is not None else result.amplitude[None]
        q = np.zeros(self.grid.shape)
        resolved = np.zeros(self.grid.shape)
        for n in range(amps.shape[0]):
            i_n = amps[n] ** 2 / (2.0 * rho_c)
            q += 2.0 * self.alpha_at((n + 1) * self.frequency) * i_n
            resolved += i_n
        rest = np.maximum(result.intensity - resolved, 0.0)
        q += 2.0 * self.alpha_at((amps.shape[0] + 1) * self.frequency) * rest
        return q

    def alpha_at(self, frequency: float) -> FloatArray:
        """Attenuation [Np/m] per cell that the solver applies at ``frequency``."""
        ratio = (frequency / self.frequency) ** 2
        result: FloatArray = self.alpha_const + self.alpha_visc * ratio
        return result

    def add_source(self, source: PressureSource) -> None:
        """Register an additive pressure source. Its cells must lie outside the PML."""
        i, j = np.unravel_index(source.indices, self.grid.shape)
        ax, ay = self.pml.nx_cells, self.pml.ny_cells
        nx, ny = self.grid.shape
        ay_low = 0 if self.grid.axisymmetric else ay
        if np.any((i < ax) | (i >= nx - ax) | (j < ay_low) | (j >= ny - ay)):
            raise ValueError("source cells overlap the PML; move the source inwards")
        c = self.medium.sound_speed.ravel()[source.indices]
        # 1D jump condition p = S dx / (2c), times K'(k): a single-cell source on the
        # staggered grid radiates 1/K'(k) too much, where K(k) is the discrete
        # derivative's wavenumber (the residue of the discrete Green's function). K' is
        # cos(k dx/2) at second order (~2 % at 15 points per wavelength) and
        # 9/8 cos(k dx/2) - 1/8 cos(3 k dx/2) at fourth order.
        k_half = math.pi * self.frequency * self.grid.dx / c
        if self.order == 4:
            response = 9.0 / 8.0 * np.cos(k_half) - 1.0 / 8.0 * np.cos(3.0 * k_half)
        else:
            response = np.cos(k_half)
        self.sources.append(source)
        self._source_scale.append(2.0 * c / self.grid.dx * response)

    def clear_sources(self) -> None:
        """Remove all sources (for example to re-aim a steered transducer)."""
        self.sources.clear()
        self._source_scale.clear()

    def reset(self) -> None:
        self.fields = Fields.zeros(self.grid.nx, self.grid.ny)
        self.n = 0

    def set_initial_pressure(self, p0: FloatArray) -> None:
        """Initial-value problem: ``p(t=0) = p0``, ``u(t=-dt/2) = 0``."""
        if p0.shape != self.grid.shape:
            raise ValueError("initial pressure has the wrong shape")
        self.fields.px[...] = 0.5 * p0
        self.fields.py[...] = 0.5 * p0

    # ---------------------------------------------------------------- stepping
    @property
    def time(self) -> float:
        """Time of the current pressure field [s]."""
        return self.n * self.dt

    @property
    def pressure(self) -> FloatArray:
        return self.fields.pressure

    def step(self) -> None:
        self._step_fn(self.fields, self.coefficients, self._work)
        if self._viscous is not None:
            self._apply_viscosity(self._viscous)
        self.n += 1
        if self.sources:
            t_mid = (self.n - 0.5) * self.dt
            px = self.fields.px.reshape(-1)
            py = self.fields.py.reshape(-1)
            for src, scale in zip(self.sources, self._source_scale, strict=True):
                inc = (0.5 * self.dt) * src.rate(t_mid, scale)
                px[src.indices] += inc
                py[src.indices] += inc

    def run(self, n_steps: int, callback: Callable[[Simulation], None] | None = None) -> None:
        for _ in range(n_steps):
            self.step()
            if callback is not None:
                callback(self)

    @property
    def velocity_y(self) -> FloatArray:
        """Lateral (planar) or radial (axisymmetric) particle velocity on the y faces.

        In axisymmetric runs the solver stores ``r u_r``; this property divides by
        ``r`` (the value on the axis face is zero by symmetry).
        """
        uy = self.fields.uy
        if not self.grid.axisymmetric:
            return uy
        r = self.grid.y_faces
        out = np.zeros_like(uy)
        out[:, 1:] = uy[:, 1:] / r[None, 1:]
        return out

    def energy(self) -> float:
        """Total acoustic energy [J], per unit length in z for planar grids [J/m]."""
        m, f, g = self.medium, self.fields, self.grid
        p = f.pressure
        rho = m.density
        vol = g.cell_volumes()
        potential = np.sum(vol * p**2 / (2.0 * rho * m.sound_speed**2))
        rho_fx = 0.5 * (rho[1:, :] + rho[:-1, :])
        rho_fy = 0.5 * (rho[:, 1:] + rho[:, :-1])
        kinetic_x = 0.5 * np.sum(vol[1:, :] * rho_fx * f.ux[1:-1] ** 2)
        area = g.dx * g.spacing_y
        if g.axisymmetric:
            # (1/2) rho u_r^2 * 2 pi r dx dr with u_r = w / r
            r_f = g.y_faces[None, 1:-1]
            kinetic_y = np.pi * area * np.sum(rho_fy * f.uy[:, 1:-1] ** 2 / r_f)
        else:
            kinetic_y = 0.5 * area * np.sum(rho_fy * f.uy[:, 1:-1] ** 2)
        return float(potential + kinetic_x + kinetic_y)

    def record(self, n_steps: int, flat_indices: Sequence[int]) -> tuple[FloatArray, FloatArray]:
        """Run ``n_steps`` and return ``(t, traces)`` with ``traces[k, n]`` = p at point k."""
        idx = np.asarray(flat_indices, dtype=np.intp)
        traces = np.empty((idx.size, n_steps))
        t = np.empty(n_steps)
        for n in range(n_steps):
            self.step()
            t[n] = self.time
            traces[:, n] = self.fields.px.reshape(-1)[idx] + self.fields.py.reshape(-1)[idx]
        return t, traces

    def power_flux(
        self,
        x_planes: Sequence[float] = (),
        y_planes: Sequence[float] = (),
        periods: int = 2,
        x_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Time-averaged acoustic power [W] through planes ``x = const`` and ``y = const``.

        Continues the run for ``periods`` whole periods (call it after :meth:`run_cw`, once
        the field is steady) and averages the normal energy flux ``p u`` over each plane.
        ``x`` planes span ``y_range`` and ``y`` planes span ``x_range``; both default to the
        region inside the PML. On an axisymmetric grid an ``x`` plane is a disc
        (``2 pi r dr`` weights) and a ``y`` plane a cylinder of radius ``y``; on a planar grid
        the results are per unit length in z [W/m]. Each plane snaps to the nearest cell
        face; there ``p`` is interpolated from the four nearest cells (fourth order, so the
        flux carries no ``(k dx)^2`` bias) and the velocity is the mean of the two half-step
        values around the pressure time. Positive values flow towards +x or +y.

        Returns ``(power_x, power_y)``, one value per plane.
        """
        g = self.grid
        dy = g.spacing_y
        inner = self.pml.interior(g.shape, g.axisymmetric)

        def faces_of(planes: Sequence[float], h: float, n: int) -> NDArray[np.intp]:
            f = np.array([round(v / h) for v in planes], dtype=np.intp)
            if np.any(f < 2) or np.any(f > n - 2):
                raise ValueError("planes must lie at least two cells inside the grid")
            return f

        def span(rng: tuple[float, float] | None, h: float, default: slice) -> slice:
            if rng is None:
                return default
            return slice(round(rng[0] / h), round(rng[1] / h))

        fx = faces_of(x_planes, g.dx, g.nx)
        fy = faces_of(y_planes, dy, g.ny)
        sj = span(y_range, dy, inner[1])
        si = span(x_range, g.dx, inner[0])
        if g.axisymmetric:
            wx = (2.0 * math.pi * dy) * g.y[sj]  # disc rings
            wy = np.full(len(range(*si.indices(g.nx))), 2.0 * math.pi * g.dx)  # w = r u_r
        else:
            wx = np.full(len(range(*sj.indices(g.ny))), dy)
            wy = np.full(len(range(*si.indices(g.nx))), g.dx)

        def interp(p: FloatArray, f: NDArray[np.intp], axis: int) -> FloatArray:
            take = (lambda k: p[f + k]) if axis == 0 else (lambda k: p[:, f + k].T)
            out: FloatArray = (9.0 / 16.0) * (take(-1) + take(0)) - (1.0 / 16.0) * (
                take(-2) + take(1)
            )
            return out

        steps = periods * round(1.0 / (self.frequency * self.dt))
        acc_x = np.zeros(len(fx))
        acc_y = np.zeros(len(fy))
        f = self.fields
        ux_old = f.ux[fx][:, sj].copy()
        uy_old = f.uy[:, fy].T[:, si].copy()
        for _ in range(steps):
            p = f.px + f.py
            px_face = interp(p, fx, 0)[:, sj] if len(fx) else None
            py_face = interp(p, fy, 1)[:, si] if len(fy) else None
            self.step()
            ux_new = f.ux[fx][:, sj]
            uy_new = f.uy[:, fy].T[:, si]
            if px_face is not None:
                acc_x += (px_face * 0.5 * (ux_old + ux_new)) @ wx
            if py_face is not None:
                acc_y += (py_face * 0.5 * (uy_old + uy_new)) @ wy
            ux_old = ux_new.copy()
            uy_old = uy_new.copy()
        return acc_x / steps, acc_y / steps

    def default_duration(self, ramp_cycles: float = 3.0, record_periods: int = 4) -> float:
        """Run time long enough to reach steady state across the whole grid."""
        lx, ly = self.grid.size
        transit = math.hypot(lx, ly) / self.medium.c_min
        delay = max((s.max_delay for s in self.sources), default=0.0)
        periods = (ramp_cycles + record_periods) / self.frequency
        return periods + delay + 1.2 * transit

    def _check_harmonic_resolution(self, harmonic_amps: FloatArray) -> None:
        """Warn when a strong harmonic is under-resolved.

        The limit is 15 points per wavelength at that harmonic for the second-order
        stencil and 8 for the fourth-order one (where harmonics are then within ~2 %).

        An under-resolved harmonic travels at the wrong numerical phase speed, so it
        stops growing cumulatively: the run then *underestimates* the harmonics and the
        waveform distortion rather than failing visibly.
        """
        sl = self.pml.interior(self.grid.shape, self.grid.axisymmetric)
        fund = harmonic_amps[0][sl]
        strong = fund > 0.1 * float(np.max(fund))
        if not np.any(strong):
            return
        spacing = max(self.grid.dx, self.grid.spacing_y)
        for n in range(2, harmonic_amps.shape[0] + 1):
            ratio = float(np.max(harmonic_amps[n - 1][sl][strong] / fund[strong]))
            ppw = self.medium.c_min / (n * self.frequency * spacing)
            if ratio > 0.05 and ppw < (8.0 if self.order == 4 else 15.0):
                warnings.warn(
                    f"harmonic {n} reaches {100 * ratio:.0f} % of the fundamental but the "
                    f"grid has only {ppw:.1f} points per wavelength at {n} f0, so harmonics "
                    "and peak pressures are underestimated; refine the grid",
                    RuntimeWarning,
                    stacklevel=3,
                )
                return

    def run_cw(
        self,
        t_end: float | None = None,
        record_periods: int = 4,
        ramp_cycles: float = 3.0,
        progress: Callable[[int, int], None] | None = None,
        harmonics: int = 1,
    ) -> CWResult:
        """Run a continuous-wave simulation from rest and extract steady-state maps.

        ``harmonics > 1`` also extracts the amplitudes at ``2 f ... harmonics * f``
        (useful for nonlinear runs). The time step must resolve them: there should be
        at least about 4 steps per period of the highest harmonic.

        Steady state is checked by comparing the fundamental from the first and second
        halves of the recorded periods (``record_periods >= 2``). The largest change,
        relative to the peak amplitude, is stored in ``result.extra["steady_state_change"]``
        and a :class:`RuntimeWarning` is raised above 2 %: the run was too short (for
        example because of slow reverberation between strong reflectors), so pass a
        larger ``t_end``.
        """
        if harmonics < 1:
            raise ValueError("harmonics must be >= 1")
        if not self.sources:
            raise RuntimeError("add a source before calling run_cw()")
        self.reset()
        if t_end is None:
            t_end = self.default_duration(ramp_cycles, record_periods)
        steps_per_period = round(1.0 / (self.frequency * self.dt))
        n_record = record_periods * steps_per_period
        n_total = max(math.ceil(t_end / self.dt), n_record + 1)
        n_half = (record_periods // 2) * steps_per_period

        shape = self.grid.shape
        p = np.empty(shape)
        pmax = np.zeros(shape)
        pmin = np.zeros(shape)
        acc_re = np.zeros((harmonics, *shape))
        acc_im = np.zeros((harmonics, *shape))
        acc_sq = np.zeros(shape)
        half_re = np.zeros(shape)
        half_im = np.zeros(shape)
        omega = 2.0 * math.pi * self.frequency
        start = time.perf_counter()
        for n in range(n_total):
            self.step()
            if n >= n_total - n_record:
                np.add(self.fields.px, self.fields.py, out=p)
                np.maximum(pmax, p, out=pmax)
                np.minimum(pmin, p, out=pmin)
                phase = omega * self.time
                for h in range(harmonics):
                    acc_re[h] += math.cos((h + 1) * phase) * p
                    acc_im[h] -= math.sin((h + 1) * phase) * p
                acc_sq += p * p
                if n < n_total - n_record + n_half:
                    half_re += math.cos(phase) * p
                    half_im -= math.sin(phase) * p
            if progress is not None and (n % 200 == 0 or n == n_total - 1):
                progress(n + 1, n_total)
        elapsed = time.perf_counter() - start
        if not (np.all(np.isfinite(pmax)) and np.all(np.isfinite(pmin))):
            raise RuntimeError("the pressure field became non-finite; the run is unstable")
        nl = self.coefficients.nl
        if nl is not None and float(np.max(nl * pmax)) >= 1.0:
            raise RuntimeError(
                "the pressure reached rho c^2 / (2 beta), where the nonlinear model breaks "
                "down (the local sound speed would turn negative); lower the amplitude"
            )

        complex_amp = (acc_re + 1j * acc_im) * (2.0 / n_record)
        harmonic_amps = np.abs(complex_amp)
        if harmonics > 1:
            self._check_harmonic_resolution(harmonic_amps)
        amplitude = harmonic_amps[0]
        extra: dict[str, float] = {}
        if n_half > 0:
            first = np.hypot(half_re, half_im) * (2.0 / n_half)
            second = np.hypot(acc_re[0] - half_re, acc_im[0] - half_im) * (
                2.0 / (n_record - n_half)
            )
            sl = self.pml.interior(shape, self.grid.axisymmetric)
            peak = float(np.max(amplitude[sl]))
            if peak > 0:
                change = float(np.max(np.abs(second[sl] - first[sl]))) / peak
                extra["steady_state_change"] = change
                if change > 0.02:
                    warnings.warn(
                        f"the field is not in steady state: the amplitude still changes by "
                        f"{100 * change:.1f} % of the peak within the recorded periods; "
                        "increase t_end",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        mean_square = acc_sq / n_record
        intensity = mean_square / (self.medium.density * self.medium.sound_speed)
        return CWResult(
            grid=self.grid,
            pml=self.pml,
            frequency=self.frequency,
            amplitude=amplitude,
            phase=np.angle(complex_amp[0]),
            peak_positive=pmax,
            peak_negative=pmin,
            intensity=intensity,
            dt=self.dt,
            n_steps=n_total,
            elapsed=elapsed,
            backend=self.backend,
            extra=extra,
            harmonics=harmonic_amps if harmonics > 1 else None,
        )
