"""Acoustic sources: waveforms, generic additive pressure sources, arc transducers."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .grid import FloatArray, Grid

Waveform = Callable[[FloatArray], FloatArray]


def cw_waveform(frequency: float, ramp_cycles: float = 3.0) -> Waveform:
    """Continuous sine wave switched on with a raised-cosine ramp.

    ``s(t) = R(t) sin(2 pi f t)`` for ``t >= 0`` and zero before, where ``R`` rises from
    0 to 1 over ``ramp_cycles`` periods. The smooth start avoids exciting high
    wavenumbers the grid cannot resolve.
    """
    omega = 2.0 * math.pi * frequency
    t_ramp = ramp_cycles / frequency

    def s(t: FloatArray) -> FloatArray:
        t = np.asarray(t, dtype=np.float64)
        if t_ramp > 0:
            ramp = np.where(t < t_ramp, 0.5 * (1.0 - np.cos(np.pi * t / t_ramp)), 1.0)
        else:
            ramp = np.ones_like(t)
        out: FloatArray = np.where(t >= 0.0, ramp * np.sin(omega * t), 0.0)
        return out

    return s


def gaussian_pulse(frequency: float, cycles: float = 3.0) -> Waveform:
    """Gaussian-modulated sine pulse centred at ``t0 = 3 * width`` (starts near zero).

    ``width`` is chosen so the -6 dB duration is about ``cycles`` periods.
    """
    omega = 2.0 * math.pi * frequency
    width = cycles / (frequency * 2.355)
    t0 = 3.0 * width

    def s(t: FloatArray) -> FloatArray:
        t = np.asarray(t, dtype=np.float64)
        out: FloatArray = np.exp(-(((t - t0) / width) ** 2) / 2.0) * np.sin(omega * (t - t0))
        return out

    return s


@dataclass
class PressureSource:
    """Additive pressure (mass) source on a set of grid cells.

    The injected rate in cell ``n`` is ``S_n(t) = 2 c_n / dx * w_n * A * s(t - tau_n)``,
    which, for a straight row of cells with ``w_n = 1``, radiates a plane wave of
    pressure amplitude ``A`` to each side (1D jump condition ``p = S dx / (2c)``).
    ``weights`` correct for how much source line each cell represents. The solver also
    multiplies by ``cos(k dx / 2)`` to cancel the staggered grid's discrete source
    response at the drive frequency (see :meth:`Simulation.add_source`).
    """

    indices: NDArray[np.intp]  # flat indices into the (nx, ny) pressure array
    weights: FloatArray
    delays: FloatArray  # seconds
    amplitude: float  # Pa
    waveform: Waveform
    element_ids: NDArray[np.intp] | None = None

    def __post_init__(self) -> None:
        n = self.indices.size
        if self.weights.shape != (n,) or self.delays.shape != (n,):
            raise ValueError("indices, weights and delays must have the same length")
        if np.unique(self.indices).size != n:
            raise ValueError("source cell indices must be unique")

    def rate(self, t: float, scale: FloatArray) -> FloatArray:
        """Injection rate [Pa/s] per source cell at time ``t``.

        ``scale`` is the per-cell factor ``2 c / dx`` supplied by the solver.
        """
        result: FloatArray = scale * self.weights * self.amplitude * self.waveform(
            t - self.delays
        )
        return result

    @property
    def max_delay(self) -> float:
        return float(np.max(self.delays)) if self.delays.size else 0.0


def point_source(
    grid: Grid, position: tuple[float, float], amplitude: float, waveform: Waveform
) -> PressureSource:
    i, j = grid.index_of(*position)
    idx = np.array([np.ravel_multi_index((i, j), grid.shape)], dtype=np.intp)
    return PressureSource(idx, np.ones(1), np.zeros(1), amplitude, waveform)


def plane_source(
    grid: Grid, x: float, amplitude: float, waveform: Waveform
) -> PressureSource:
    """Source filling the full column of cells at axial position ``x``."""
    i, _ = grid.index_of(x, 0.0)
    idx = np.ravel_multi_index((np.full(grid.ny, i), np.arange(grid.ny)), grid.shape)
    n = grid.ny
    return PressureSource(idx.astype(np.intp), np.ones(n), np.zeros(n), amplitude, waveform)


@dataclass(frozen=True)
class ArcTransducer:
    """Cylindrically focused arc array (2D analogue of a spherical bowl).

    The arc has radius ``radius`` and is centred on the geometric ``focus``; it opens
    towards ``+x`` with a full aperture angle ``aperture_deg``. It is divided into
    ``n_elements`` equal-angle elements. With ``steer`` set, each element is delayed
    so that all wavefronts arrive at ``focus + steer`` simultaneously (phased-array
    steering); with no steering all delays are zero.
    """

    frequency: float
    radius: float
    aperture_deg: float
    focus: tuple[float, float]
    amplitude: float = 1e5
    n_elements: int = 32
    steer: tuple[float, float] = (0.0, 0.0)
    ramp_cycles: float = 3.0

    def __post_init__(self) -> None:
        if not 0 < self.aperture_deg < 180:
            raise ValueError("aperture_deg must be in (0, 180)")
        if self.radius <= 0 or self.frequency <= 0:
            raise ValueError("radius and frequency must be positive")
        if self.n_elements < 1:
            raise ValueError("n_elements must be >= 1")

    @property
    def half_angle(self) -> float:
        return math.radians(self.aperture_deg) / 2.0

    @property
    def _theta_min(self) -> float:
        """Smallest polar angle on the radiating surface (``-half_angle`` for the arc)."""
        return -self.half_angle

    def _check_grid(self, grid: Grid) -> None:
        if grid.axisymmetric:
            raise ValueError(
                "ArcTransducer needs a planar grid; use BowlTransducer on an axisymmetric grid"
            )

    @property
    def target(self) -> tuple[float, float]:
        return (self.focus[0] + self.steer[0], self.focus[1] + self.steer[1])

    def arc_points(self, n: int) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``n`` points ``(x, y, theta)`` evenly spaced in angle along the arc."""
        theta = np.linspace(self._theta_min, self.half_angle, n)
        x = self.focus[0] - self.radius * np.cos(theta)
        y = self.focus[1] + self.radius * np.sin(theta)
        return x, y, theta

    def element_centres(self) -> tuple[FloatArray, FloatArray]:
        edges = np.linspace(self._theta_min, self.half_angle, self.n_elements + 1)
        theta = 0.5 * (edges[1:] + edges[:-1])
        return (
            self.focus[0] - self.radius * np.cos(theta),
            self.focus[1] + self.radius * np.sin(theta),
        )

    def element_delays(self, c0: float) -> FloatArray:
        """Per-element firing delays [s] focusing on :attr:`target` in speed ``c0``."""
        ex, ey = self.element_centres()
        tx, ty = self.target
        dist = np.hypot(ex - tx, ey - ty)
        delays: FloatArray = (np.max(dist) - dist) / c0
        return delays

    def arc_length(self) -> float:
        """Length of the radiating curve in the simulation plane [m]."""
        return self.radius * (self.half_angle - self._theta_min)

    @property
    def radiating_size(self) -> float:
        """Arc length [m] (planar: power is per unit length in z); bowl: cap area [m^2]."""
        return self.arc_length()

    def acoustic_power(self, c0: float, rho0: float) -> float:
        """Radiated power ``p0^2 S / (2 rho0 c0)`` for surface pressure ``amplitude``.

        ``S`` is :attr:`radiating_size`, so the result is in W for a bowl and W/m for a
        planar arc. It assumes the surface is large compared with the wavelength (each patch
        radiates like a piston): FDTD runs of ``bowl_water.yaml`` measure 0.5 % less power
        crossing a plane just in front of the bowl.
        """
        return self.amplitude**2 * self.radiating_size / (2.0 * rho0 * c0)

    def amplitude_for_power(self, power: float, c0: float, rho0: float) -> float:
        """Surface pressure [Pa] that radiates ``power`` (W, or W/m for a planar arc)."""
        if power <= 0.0:
            raise ValueError("power must be positive")
        return math.sqrt(2.0 * rho0 * c0 * power / self.radiating_size)

    def to_source(self, grid: Grid, c0: float, subcell: bool = True) -> PressureSource:
        """Rasterise the arc onto ``grid``.

        The arc is sampled at the midpoints of pieces at most ``dx / 8`` long and each
        sample is assigned to the cell containing it. A cell's weight is the arc length
        it contains divided by ``dx``, so the total source strength per unit arc length
        is independent of how the staircase falls on the grid. On an axisymmetric grid
        each sample also counts ``y / y_c`` (its radius over the cell centre's), because
        it stands for a ring of area ``2 pi y ds`` while the cell is a ring of volume
        ``2 pi y_c dx dy``; the cells then add up to the bowl's true surface area.

        With ``subcell=True`` each cell also gets a small extra delay, the mean distance
        along the inward normal from its arc samples to the cell centre divided by
        ``c0``. The wave converging on the focus then leaves from the true arc rather
        than from the staircase: without it the up-to-half-cell position errors act
        like random phase errors and lower the focal gain by about
        ``(k dx)^2 / 24`` (0.7 % at 15 points per wavelength, 4.5 % at 6).
        """
        self._check_grid(grid)
        ds = min(grid.dx, grid.spacing_y) / 8.0
        # midpoint rule: n samples, each standing for an arc piece of length seg. (Sampling
        # the end points instead counted one piece too many, and an end point lying
        # exactly on a cell face made the staircase asymmetric about the arc's axis.)
        n = max(math.ceil(self.arc_length() / ds), 2)
        n += n % 2  # even, so that no sample sits on the arc's axis (theta = 0), which
        # is often a cell face
        dtheta = (self.half_angle - self._theta_min) / n
        theta = self._theta_min + (np.arange(n) + 0.5) * dtheta
        x = self.focus[0] - self.radius * np.cos(theta)
        y = self.focus[1] + self.radius * np.sin(theta)
        seg = self.arc_length() / n
        i = np.floor(x / grid.dx).astype(np.intp)
        j = np.floor(y / grid.spacing_y).astype(np.intp)
        if np.min(i) < 0 or np.min(j) < 0 or np.max(i) >= grid.nx or np.max(j) >= grid.ny:
            raise ValueError("transducer arc extends outside the computational grid")
        flat = np.ravel_multi_index((i, j), grid.shape)
        cells, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
        if grid.axisymmetric:
            # a sample stands for a ring of area 2 pi y seg, the cell for a volume
            # 2 pi y_c dx dr: weight by y / y_c so a ring near the axis is not overcounted
            ratio = y / ((j + 0.5) * grid.spacing_y)
            w_sum = np.zeros(cells.size)
            np.add.at(w_sum, inverse, ratio)
            per_cell = w_sum
        else:
            per_cell = counts.astype(np.float64)
        weights = per_cell * (seg / grid.dx)

        # element id of each cell: majority element of its samples (use mean angle)
        theta_sum = np.zeros(cells.size)
        np.add.at(theta_sum, inverse, theta)
        theta_cell = theta_sum / counts
        span = self.half_angle - self._theta_min
        elem = np.floor((theta_cell - self._theta_min) / span * self.n_elements).astype(np.intp)
        elem = np.clip(elem, 0, self.n_elements - 1)
        delays = self.element_delays(c0)[elem]
        if subcell:
            # inward normal of each sample points at the centre of curvature
            nx_, ny_ = np.cos(theta), -np.sin(theta)
            xc = (i + 0.5) * grid.dx
            yc = (j + 0.5) * grid.spacing_y
            offset = (xc - x) * nx_ + (yc - y) * ny_
            off_sum = np.zeros(cells.size)
            np.add.at(off_sum, inverse, offset)
            delays = delays + off_sum / counts / c0
            delays = delays - min(float(np.min(delays)), 0.0)
        return PressureSource(
            indices=cells.astype(np.intp),
            weights=weights.astype(np.float64),
            delays=delays.astype(np.float64),
            amplitude=self.amplitude,
            waveform=cw_waveform(self.frequency, self.ramp_cycles),
            element_ids=elem,
        )

    def focal_gain_estimate(self, c0: float) -> float:
        """Linear 2D focal pressure gain ``L / sqrt(lambda R)`` (Fresnel approximation).

        Obtained from the 2D Rayleigh integral with the large-argument form of the
        Hankel function: every element of arc length ``ds`` contributes
        ``p0 sqrt(k / (2 pi R)) ds`` in phase at the geometric focus.
        """
        wavelength = c0 / self.frequency
        return self.arc_length() / math.sqrt(wavelength * self.radius)


@dataclass(frozen=True)
class BowlTransducer(ArcTransducer):
    """Spherically focused bowl (3D), for axisymmetric grids.

    The bowl is the spherical cap of radius of curvature ``radius`` centred on the
    geometric ``focus``, which must lie on the symmetry axis (``focus[1] == 0``). It
    opens towards ``+x`` with full aperture angle ``aperture_deg``, so its aperture
    radius is ``a = radius * sin(aperture_deg / 2)``. In the meridional plane it is
    the arc ``0 <= theta <= aperture_deg / 2``; the axisymmetric solver sweeps it
    around the axis.

    ``n_elements`` divides the bowl into equal-angle annular rings. An annular array
    can only steer along the axis, so ``steer`` must be ``(dx, 0)``.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.focus[1] != 0.0:
            raise ValueError("a bowl's focus must lie on the symmetry axis (focus y = 0)")
        if self.steer[1] != 0.0:
            raise ValueError("an annular array can only steer along the axis (steer y = 0)")

    @property
    def _theta_min(self) -> float:
        return 0.0

    def _check_grid(self, grid: Grid) -> None:
        if not grid.axisymmetric:
            raise ValueError("BowlTransducer needs an axisymmetric grid (Grid(axisymmetric=True))")

    @property
    def aperture_radius(self) -> float:
        """Radius ``a`` of the bowl's rim circle [m]."""
        return self.radius * math.sin(self.half_angle)

    @property
    def dome_height(self) -> float:
        """Depth ``h = R - sqrt(R^2 - a^2)`` of the cap [m]."""
        return self.radius * (1.0 - math.cos(self.half_angle))

    @property
    def surface_area(self) -> float:
        """Area of the radiating cap, ``2 pi R h`` [m^2]."""
        return 2.0 * math.pi * self.radius * self.dome_height

    def focal_gain_estimate(self, c0: float) -> float:
        """O'Neil's linear pressure gain at the geometric focus, ``k h``."""
        return 2.0 * math.pi * self.frequency / c0 * self.dome_height

    @property
    def radiating_size(self) -> float:
        """Area of the radiating cap [m^2]."""
        return self.surface_area
