"""Computational grid and CFL time-step helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Grid:
    """Uniform 2D grid, planar or axisymmetric.

    ``x`` is the axial (propagation) direction and ``y`` the lateral one. Pressure
    lives at cell centres ``(x_i, y_j) = ((i + 1/2) dx, (j + 1/2) dy)``; the velocity
    components live on the cell faces normal to their direction (staggered grid).

    With ``axisymmetric=True`` the grid is a meridional half-plane of a 3D problem
    that is rotationally symmetric about the x axis: ``y`` is the radial distance
    ``r >= 0`` and the face ``y = 0`` is the symmetry axis. This models real 3D
    spherical bowls and annular arrays at the cost of a 2D run.
    """

    nx: int
    ny: int
    dx: float
    dy: float | None = None
    axisymmetric: bool = False

    def __post_init__(self) -> None:
        if self.nx < 3 or self.ny < 1:
            raise ValueError(f"grid too small: nx={self.nx}, ny={self.ny}")
        if self.dx <= 0 or (self.dy is not None and self.dy <= 0):
            raise ValueError("grid spacing must be positive")

    @property
    def spacing_y(self) -> float:
        return self.dx if self.dy is None else self.dy

    @property
    def shape(self) -> tuple[int, int]:
        return (self.nx, self.ny)

    @property
    def size(self) -> tuple[float, float]:
        """Physical extent ``(Lx, Ly)`` in metres."""
        return (self.nx * self.dx, self.ny * self.spacing_y)

    @property
    def x(self) -> FloatArray:
        """Cell-centre x coordinates [m]."""
        return np.asarray((np.arange(self.nx) + 0.5) * self.dx, dtype=np.float64)

    @property
    def y(self) -> FloatArray:
        """Cell-centre y coordinates [m]."""
        return np.asarray((np.arange(self.ny) + 0.5) * self.spacing_y, dtype=np.float64)

    def mesh(self) -> tuple[FloatArray, FloatArray]:
        """Return ``(X, Y)`` coordinate arrays of shape ``(nx, ny)``."""
        xx, yy = np.meshgrid(self.x, self.y, indexing="ij")
        return xx, yy

    @property
    def y_faces(self) -> FloatArray:
        """y (or r) coordinates of the ``ny + 1`` cell faces normal to y [m]."""
        return np.asarray(np.arange(self.ny + 1) * self.spacing_y, dtype=np.float64)

    def cell_volumes(self) -> FloatArray:
        """Volume of each cell, shape ``(nx, ny)``.

        Planar: area ``dx dy`` per unit length in z [m^2]. Axisymmetric: the annulus
        ``2 pi r dx dr`` [m^3].
        """
        area = self.dx * self.spacing_y
        if not self.axisymmetric:
            return np.full(self.shape, area)
        return np.broadcast_to(2.0 * np.pi * self.y * area, self.shape).copy()

    def index_of(self, x: float, y: float) -> tuple[int, int]:
        """Index of the cell containing point ``(x, y)``."""
        i = math.floor(x / self.dx)
        j = math.floor(y / self.spacing_y)
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            raise ValueError(f"point ({x:.4g}, {y:.4g}) m lies outside the grid")
        return i, j

    @classmethod
    def from_size(
        cls, size_x: float, size_y: float, spacing: float, axisymmetric: bool = False
    ) -> Grid:
        """Build a grid covering ``size_x`` by ``size_y`` metres (rounded up).

        For an axisymmetric grid ``size_y`` is the largest radius.
        """
        nx = math.ceil(size_x / spacing - 1e-9)
        ny = math.ceil(size_y / spacing - 1e-9)
        return cls(nx=nx, ny=ny, dx=spacing, axisymmetric=axisymmetric)


#: Sum of the absolute stencil weights of the staggered first derivative, by spatial order.
STENCIL_NORM = {2: 1.0, 4: 9.0 / 8.0 + 1.0 / 24.0}


def cfl_limit(dx: float, dy: float | None = None, order: int = 2) -> float:
    """Largest stable value of ``c_max * dt / dx`` for the staggered leapfrog scheme.

    The von Neumann condition in 2D is ``c dt sqrt(1/dx^2 + 1/dy^2) * s <= 1`` with
    ``s`` the stencil norm (1 for second order, 7/6 for fourth order), which for
    ``dx == dy`` gives ``1/sqrt(2)`` and ``6/(7 sqrt(2))``.
    """
    if order not in STENCIL_NORM:
        raise ValueError(f"spatial order must be 2 or 4, got {order}")
    dy = dx if dy is None else dy
    return 1.0 / (dx * math.sqrt(1.0 / dx**2 + 1.0 / dy**2) * STENCIL_NORM[order])


def cfl_time_step(
    c_max: float,
    dx: float,
    cfl: float = 0.3,
    dy: float | None = None,
    frequency: float | None = None,
    order: int = 2,
) -> float:
    """Time step from the Courant number ``cfl = c_max dt / dx``.

    If ``frequency`` is given, ``dt`` is reduced slightly so that one acoustic period
    holds an integer number of steps; this makes the lock-in (DFT) amplitude
    estimate over whole periods exact.
    """
    if c_max <= 0:
        raise ValueError("c_max must be positive")
    limit = cfl_limit(dx, dy, order)
    if not 0 < cfl < limit:
        raise ValueError(
            f"CFL number {cfl:.3f} is outside the stable range (0, {limit:.3f}) "
            f"of the order-{order} staggered leapfrog scheme"
        )
    dt = cfl * dx / c_max
    if frequency is not None:
        steps_per_period = math.ceil(1.0 / (frequency * dt))
        dt = 1.0 / (frequency * steps_per_period)
    return dt
