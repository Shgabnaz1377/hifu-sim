"""Time-stepping kernels for the staggered-grid split-field scheme.

Three interchangeable implementations of one leapfrog step are provided:

* :func:`step_naive`: explicit Python loops, the readable reference (slow).
* :func:`step_numpy`: fully vectorised NumPy with preallocated buffers, no
  temporaries in the hot loop.
* :func:`step_numba`: the loop version compiled with Numba and parallelised over
  rows with ``prange``. Only available when Numba is installed.

All three perform exactly the same floating-point operations in the same order, so
their results agree to round-off.

Each comes in a second-order (two-point) and a fourth-order (four-point, Levander 1988)
spatial variant. The fourth-order staggered derivative is::

    (df/dx)_{i+1/2} = [9/8 (f_{i+1} - f_i) - 1/24 (f_{i+2} - f_{i-1})] / dx

At the outer walls and the symmetry axis the missing points come from mirror images:
pressure is even about every boundary, the normal velocity is odd about a rigid wall,
and ``w = r u_r`` is even about the axis ``r = 0``.

Field layout for a grid of ``nx x ny`` cells::

    px, py : (nx, ny)      split pressure, p = px + py, at cell centres
    ux     : (nx + 1, ny)  x-velocity on x-faces; ux[0] and ux[-1] are rigid walls
    uy     : (nx, ny + 1)  y-velocity on y-faces; uy[:, 0] and uy[:, -1] are walls
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .grid import FloatArray

_numba: Any = None
try:  # pragma: no cover - exercised implicitly depending on the environment
    import numba
    from numba import njit, prange

    _numba = numba
    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    NUMBA_AVAILABLE = False


@dataclass
class Coefficients:
    """Precomputed update coefficients (all ``float64``, C-contiguous).

    Velocity: ``u <- a_u * u - c_u * (p[+] - p[-])``.
    Pressure: ``p_s <- a_p * p_s - c_p * (u[+] - u[-])`` for each split component ``s``.

    With ``nl`` set (nonlinear runs) the pressure increments are divided by
    ``1 - nl * p`` with ``nl = 2 beta / (rho c^2)``, i.e. the local bulk modulus grows
    with pressure and the wave speed becomes ``c (1 + beta p / (rho c^2))``.
    """

    aux: FloatArray  # (nx-1, ny)
    cux: FloatArray
    auy: FloatArray  # (nx, ny-1)
    cuy: FloatArray
    apx: FloatArray  # (nx, ny)
    cpx: FloatArray
    apy: FloatArray
    cpy: FloatArray
    nl: FloatArray | None = None  # (nx, ny), nonlinear runs only
    order: int = 2  # spatial order, 2 or 4
    # mirror sign of the normal velocity beyond the low-y boundary: -1 for a rigid wall,
    # +1 on the symmetry axis of an axisymmetric grid (w = r u_r is even there)
    y_low_sign: float = -1.0


@dataclass
class Fields:
    px: FloatArray
    py: FloatArray
    ux: FloatArray
    uy: FloatArray

    @classmethod
    def zeros(cls, nx: int, ny: int) -> Fields:
        return cls(
            px=np.zeros((nx, ny)),
            py=np.zeros((nx, ny)),
            ux=np.zeros((nx + 1, ny)),
            uy=np.zeros((nx, ny + 1)),
        )

    @property
    def pressure(self) -> FloatArray:
        return self.px + self.py


class Workspace:
    """Scratch buffers for :func:`step_numpy`."""

    def __init__(self, nx: int, ny: int) -> None:
        self.p = np.empty((nx, ny))
        self.gx = np.empty((nx - 1, ny))
        self.gy = np.empty((nx, max(ny - 1, 0)))
        self.div = np.empty((nx, ny))
        self.factor = np.empty((nx, ny))
        self.pad_p: FloatArray | None = None  # fourth-order buffers, allocated lazily
        self.pad_ux: FloatArray | None = None
        self.pad_uy: FloatArray | None = None

    def fourth_order_buffers(self, nx: int, ny: int) -> tuple[FloatArray, FloatArray, FloatArray]:
        if self.pad_p is None or self.pad_ux is None or self.pad_uy is None:
            self.pad_p = np.empty((nx + 2, ny + 2))
            self.pad_ux = np.empty((nx + 3, ny))
            self.pad_uy = np.empty((nx, ny + 3))
        return self.pad_p, self.pad_ux, self.pad_uy


StepFunction = Callable[[Fields, Coefficients, Workspace], None]


C1 = 9.0 / 8.0
C2 = 1.0 / 24.0


def _step_numpy4(f: Fields, k: Coefficients, w: Workspace) -> None:
    """Fourth-order variant of :func:`step_numpy` (mirror ghosts at the boundaries)."""
    nx, ny = f.px.shape
    pp, pu, pv = w.fourth_order_buffers(nx, ny)
    p = pp[1:-1, 1:-1]
    np.add(f.px, f.py, out=p)
    pp[0, 1:-1] = p[0]
    pp[-1, 1:-1] = p[-1]
    pp[1:-1, 0] = p[:, 0]
    pp[1:-1, -1] = p[:, -1]
    nl = k.nl
    if nl is not None:
        np.multiply(nl, p, out=w.factor)
        np.subtract(1.0, w.factor, out=w.factor)
        np.reciprocal(w.factor, out=w.factor)

    if nx > 1:
        gx = w.gx
        np.subtract(pp[2:-1, 1:-1], pp[1:-2, 1:-1], out=gx)
        gx *= C1
        gx -= C2 * (pp[3:, 1:-1] - pp[:-3, 1:-1])
        gx *= k.cux
        ux_in = f.ux[1:-1]
        ux_in *= k.aux
        ux_in -= gx
    if w.gy.shape[1] > 0:
        gy = w.gy
        np.subtract(pp[1:-1, 2:-1], pp[1:-1, 1:-2], out=gy)
        gy *= C1
        gy -= C2 * (pp[1:-1, 3:] - pp[1:-1, :-3])
        gy *= k.cuy
        uy_in = f.uy[:, 1:-1]
        uy_in *= k.auy
        uy_in -= gy

    d = w.div
    pu[1:-1] = f.ux
    pu[0] = -f.ux[1]
    pu[-1] = -f.ux[-2]
    np.subtract(pu[2:-1], pu[1:-2], out=d)
    d *= C1
    d -= C2 * (pu[3:] - pu[:-3])
    d *= k.cpx
    if nl is not None:
        d *= w.factor
    f.px *= k.apx
    f.px -= d

    pv[:, 1:-1] = f.uy
    pv[:, 0] = k.y_low_sign * f.uy[:, 1]
    pv[:, -1] = -f.uy[:, -2]
    np.subtract(pv[:, 2:-1], pv[:, 1:-2], out=d)
    d *= C1
    d -= C2 * (pv[:, 3:] - pv[:, :-3])
    d *= k.cpy
    if nl is not None:
        d *= w.factor
    f.py *= k.apy
    f.py -= d


def step_numpy(f: Fields, k: Coefficients, w: Workspace) -> None:
    """Advance velocity then pressure by one time step (vectorised, in place)."""
    if k.order == 4:
        _step_numpy4(f, k, w)
        return
    p = w.p
    np.add(f.px, f.py, out=p)
    nl = k.nl
    nonlinear = nl is not None
    if nl is not None:
        # 1 / (1 - nl p), from the pressure at the start of the step
        np.multiply(nl, p, out=w.factor)
        np.subtract(1.0, w.factor, out=w.factor)
        np.reciprocal(w.factor, out=w.factor)

    gx = w.gx
    np.subtract(p[1:], p[:-1], out=gx)
    gx *= k.cux
    ux_in = f.ux[1:-1]
    ux_in *= k.aux
    ux_in -= gx

    if w.gy.shape[1] > 0:
        gy = w.gy
        np.subtract(p[:, 1:], p[:, :-1], out=gy)
        gy *= k.cuy
        uy_in = f.uy[:, 1:-1]
        uy_in *= k.auy
        uy_in -= gy

    d = w.div
    np.subtract(f.ux[1:], f.ux[:-1], out=d)
    d *= k.cpx
    if nonlinear:
        d *= w.factor
    f.px *= k.apx
    f.px -= d

    np.subtract(f.uy[:, 1:], f.uy[:, :-1], out=d)
    d *= k.cpy
    if nonlinear:
        d *= w.factor
    f.py *= k.apy
    f.py -= d


def _step_loops(
    px: FloatArray,
    py: FloatArray,
    ux: FloatArray,
    uy: FloatArray,
    aux: FloatArray,
    cux: FloatArray,
    auy: FloatArray,
    cuy: FloatArray,
    apx: FloatArray,
    cpx: FloatArray,
    apy: FloatArray,
    cpy: FloatArray,
) -> None:
    nx, ny = px.shape
    for i in range(nx - 1):
        for j in range(ny):
            g = (px[i + 1, j] + py[i + 1, j]) - (px[i, j] + py[i, j])
            ux[i + 1, j] = ux[i + 1, j] * aux[i, j] - g * cux[i, j]
    for i in range(nx):
        for j in range(ny - 1):
            g = (px[i, j + 1] + py[i, j + 1]) - (px[i, j] + py[i, j])
            uy[i, j + 1] = uy[i, j + 1] * auy[i, j] - g * cuy[i, j]
    for i in range(nx):
        for j in range(ny):
            px[i, j] = px[i, j] * apx[i, j] - (ux[i + 1, j] - ux[i, j]) * cpx[i, j]
            py[i, j] = py[i, j] * apy[i, j] - (uy[i, j + 1] - uy[i, j]) * cpy[i, j]


def _step_loops_nl(
    px: FloatArray,
    py: FloatArray,
    ux: FloatArray,
    uy: FloatArray,
    aux: FloatArray,
    cux: FloatArray,
    auy: FloatArray,
    cuy: FloatArray,
    apx: FloatArray,
    cpx: FloatArray,
    apy: FloatArray,
    cpy: FloatArray,
    nl: FloatArray,
    factor: FloatArray,
) -> None:
    nx, ny = px.shape
    for i in range(nx):
        for j in range(ny):
            factor[i, j] = 1.0 / (1.0 - nl[i, j] * (px[i, j] + py[i, j]))
    for i in range(nx - 1):
        for j in range(ny):
            g = (px[i + 1, j] + py[i + 1, j]) - (px[i, j] + py[i, j])
            ux[i + 1, j] = ux[i + 1, j] * aux[i, j] - g * cux[i, j]
    for i in range(nx):
        for j in range(ny - 1):
            g = (px[i, j + 1] + py[i, j + 1]) - (px[i, j] + py[i, j])
            uy[i, j + 1] = uy[i, j + 1] * auy[i, j] - g * cuy[i, j]
    for i in range(nx):
        for j in range(ny):
            px[i, j] = px[i, j] * apx[i, j] - (ux[i + 1, j] - ux[i, j]) * cpx[i, j] * factor[i, j]
            py[i, j] = py[i, j] * apy[i, j] - (uy[i, j + 1] - uy[i, j]) * cpy[i, j] * factor[i, j]


_prange: Any = _numba.prange if NUMBA_AVAILABLE else range


def _step_loops4(
    px: FloatArray,
    py: FloatArray,
    ux: FloatArray,
    uy: FloatArray,
    aux: FloatArray,
    cux: FloatArray,
    auy: FloatArray,
    cuy: FloatArray,
    apx: FloatArray,
    cpx: FloatArray,
    apy: FloatArray,
    cpy: FloatArray,
    nl: FloatArray,
    factor: FloatArray,
    use_nl: bool,
    y_low_sign: float,
) -> None:
    """Fourth-order step with explicit loops; also compiled by Numba (``prange``)."""
    nx, ny = px.shape
    c1 = 9.0 / 8.0
    c2 = 1.0 / 24.0
    for i in _prange(nx):
        for j in range(ny):
            if use_nl:
                factor[i, j] = 1.0 / (1.0 - nl[i, j] * (px[i, j] + py[i, j]))
            else:
                factor[i, j] = 1.0
    # velocity on interior x faces: face i + 1 lies between cells i and i + 1
    for i in _prange(nx - 1):
        im = i - 1 if i >= 1 else 0  # mirror: p_{-1} = p_0
        ip = i + 2 if i + 2 < nx else nx - 1
        for j in range(ny):
            g = c1 * ((px[i + 1, j] + py[i + 1, j]) - (px[i, j] + py[i, j])) - c2 * (
                (px[ip, j] + py[ip, j]) - (px[im, j] + py[im, j])
            )
            ux[i + 1, j] = ux[i + 1, j] * aux[i, j] - g * cux[i, j]
    for i in _prange(nx):
        for j in range(ny - 1):
            jm = j - 1 if j >= 1 else 0
            jp = j + 2 if j + 2 < ny else ny - 1
            g = c1 * ((px[i, j + 1] + py[i, j + 1]) - (px[i, j] + py[i, j])) - c2 * (
                (px[i, jp] + py[i, jp]) - (px[i, jm] + py[i, jm])
            )
            uy[i, j + 1] = uy[i, j + 1] * auy[i, j] - g * cuy[i, j]
    for i in _prange(nx):
        for j in range(ny):
            um = ux[i - 1, j] if i >= 1 else -ux[1, j]
            up = ux[i + 2, j] if i + 2 <= nx else -ux[nx - 1, j]
            dx_ = c1 * (ux[i + 1, j] - ux[i, j]) - c2 * (up - um)
            vm = uy[i, j - 1] if j >= 1 else y_low_sign * uy[i, 1]
            vp = uy[i, j + 2] if j + 2 <= ny else -uy[i, ny - 1]
            dy_ = c1 * (uy[i, j + 1] - uy[i, j]) - c2 * (vp - vm)
            fij = factor[i, j]
            px[i, j] = px[i, j] * apx[i, j] - dx_ * cpx[i, j] * fij
            py[i, j] = py[i, j] * apy[i, j] - dy_ * cpy[i, j] * fij


def _call_loops4(fn: Callable[..., None], f: Fields, k: Coefficients, w: Workspace) -> None:
    nl = k.nl if k.nl is not None else w.factor
    fn(
        f.px, f.py, f.ux, f.uy, k.aux, k.cux, k.auy, k.cuy, k.apx, k.cpx, k.apy, k.cpy,
        nl, w.factor, k.nl is not None, float(k.y_low_sign),
    )


def step_naive(f: Fields, k: Coefficients, w: Workspace) -> None:
    """Reference implementation with explicit Python loops (for testing/benchmarks)."""
    if k.order == 4:
        _call_loops4(_step_loops4, f, k, w)
        return
    if k.nl is not None:
        _step_loops_nl(
            f.px, f.py, f.ux, f.uy, k.aux, k.cux, k.auy, k.cuy, k.apx, k.cpx, k.apy, k.cpy,
            k.nl, w.factor,
        )
        return
    _step_loops(
        f.px, f.py, f.ux, f.uy, k.aux, k.cux, k.auy, k.cuy, k.apx, k.cpx, k.apy, k.cpy
    )


if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=False, fastmath=False)  # type: ignore[misc]
    def _step_numba_impl(px, py, ux, uy, aux, cux, auy, cuy, apx, cpx, apy, cpy):  # type: ignore[no-untyped-def]
        nx, ny = px.shape
        for i in prange(nx - 1):
            for j in range(ny):
                g = (px[i + 1, j] + py[i + 1, j]) - (px[i, j] + py[i, j])
                ux[i + 1, j] = ux[i + 1, j] * aux[i, j] - g * cux[i, j]
        for i in prange(nx):
            for j in range(ny - 1):
                g = (px[i, j + 1] + py[i, j + 1]) - (px[i, j] + py[i, j])
                uy[i, j + 1] = uy[i, j + 1] * auy[i, j] - g * cuy[i, j]
        for i in prange(nx):
            for j in range(ny):
                px[i, j] = px[i, j] * apx[i, j] - (ux[i + 1, j] - ux[i, j]) * cpx[i, j]
                py[i, j] = py[i, j] * apy[i, j] - (uy[i, j + 1] - uy[i, j]) * cpy[i, j]


    @njit(parallel=True, cache=False, fastmath=False)  # type: ignore[misc]
    def _step_numba_nl_impl(px, py, ux, uy, aux, cux, auy, cuy, apx, cpx, apy, cpy, nl, factor):  # type: ignore[no-untyped-def]
        nx, ny = px.shape
        for i in prange(nx):
            for j in range(ny):
                factor[i, j] = 1.0 / (1.0 - nl[i, j] * (px[i, j] + py[i, j]))
        for i in prange(nx - 1):
            for j in range(ny):
                g = (px[i + 1, j] + py[i + 1, j]) - (px[i, j] + py[i, j])
                ux[i + 1, j] = ux[i + 1, j] * aux[i, j] - g * cux[i, j]
        for i in prange(nx):
            for j in range(ny - 1):
                g = (px[i, j + 1] + py[i, j + 1]) - (px[i, j] + py[i, j])
                uy[i, j + 1] = uy[i, j + 1] * auy[i, j] - g * cuy[i, j]
        for i in prange(nx):
            for j in range(ny):
                fij = factor[i, j]
                px[i, j] = px[i, j] * apx[i, j] - (ux[i + 1, j] - ux[i, j]) * cpx[i, j] * fij
                py[i, j] = py[i, j] * apy[i, j] - (uy[i, j + 1] - uy[i, j]) * cpy[i, j] * fij


    _step_numba4_impl = njit(parallel=True, cache=False, fastmath=False)(_step_loops4)


def step_numba(f: Fields, k: Coefficients, w: Workspace) -> None:
    """Numba-compiled, multithreaded version of :func:`step_naive`."""
    if not NUMBA_AVAILABLE:
        raise RuntimeError("numba is not installed; pip install 'hifu-sim[numba]'")
    if k.order == 4:
        _call_loops4(_step_numba4_impl, f, k, w)
        return
    if k.nl is not None:
        _step_numba_nl_impl(
            f.px, f.py, f.ux, f.uy, k.aux, k.cux, k.auy, k.cuy, k.apx, k.cpx, k.apy, k.cpy,
            k.nl, w.factor,
        )
        return
    _step_numba_impl(
        f.px, f.py, f.ux, f.uy, k.aux, k.cux, k.auy, k.cuy, k.apx, k.cpx, k.apy, k.cpy
    )


def _viscous_loops(
    ux: FloatArray,
    uy: FloatArray,
    zeta: FloatArray,
    cx: FloatArray,
    cy: FloatArray,
    inv_dx: float,
    inv_dy: FloatArray,
    q: FloatArray,
) -> None:
    """Bulk-viscosity update ``u += c * grad(zeta * div u)`` (second-order stencil)."""
    nx, ny = q.shape
    for i in _prange(nx):
        for j in range(ny):
            q[i, j] = zeta[i, j] * (
                (ux[i + 1, j] - ux[i, j]) * inv_dx + (uy[i, j + 1] - uy[i, j]) * inv_dy[0, j]
            )
    for i in _prange(nx - 1):
        for j in range(ny):
            ux[i + 1, j] += cx[i, j] * (q[i + 1, j] - q[i, j])
    for i in _prange(nx):
        for j in range(ny - 1):
            uy[i, j + 1] += cy[i, j] * (q[i, j + 1] - q[i, j])


viscous_numba: Callable[..., None] | None = None
if NUMBA_AVAILABLE:
    viscous_numba = njit(parallel=True, cache=False, fastmath=False)(_viscous_loops)


BACKENDS = ("auto", "numpy", "numba", "naive")


def _bioheat_loops(
    temp: np.ndarray,
    out: np.ndarray,
    q: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    inv_r: np.ndarray,
    perf: np.ndarray,
    inv_rho_c: np.ndarray,
    t_arterial: float,
    t_boundary: float,
    inv_dx2: float,
    inv_dy2: float,
    dt: float,
    tmax: np.ndarray,
    dose: np.ndarray,
    dose_scale: float,
) -> None:
    """One explicit Pennes step ``temp -> out`` fused with the running max and CEM43.

    Same discretisation as ``BioheatSolver._rhs``: face conductivities ``kx`` (nx+1, ny)
    and ``ky`` (nx, ny+1, already weighted by the face radius on an axisymmetric grid),
    ``inv_r`` the inverse cell radius (ones for planar), Dirichlet ``t_boundary`` outside.
    ``dose`` gains ``R^(43 - T) * dose_scale`` with ``R`` = 0.5 at or above 43 degC.
    """
    nx, ny = temp.shape
    log_half = math.log(0.5)
    log_quarter = math.log(0.25)
    for i in _prange(nx):
        for j in range(ny):
            t = temp[i, j]
            tw = temp[i - 1, j] if i > 0 else t_boundary
            te = temp[i + 1, j] if i < nx - 1 else t_boundary
            ts = temp[i, j - 1] if j > 0 else t_boundary
            tn = temp[i, j + 1] if j < ny - 1 else t_boundary
            div_x = (kx[i + 1, j] * (te - t) - kx[i, j] * (t - tw)) * inv_dx2
            div_y = (ky[i, j + 1] * (tn - t) - ky[i, j] * (t - ts)) * inv_dy2 * inv_r[j]
            new = t + dt * (div_x + div_y - perf[i, j] * (t - t_arterial) + q[i, j]) * (
                inv_rho_c[i, j]
            )
            out[i, j] = new
            if new > tmax[i, j]:
                tmax[i, j] = new
            lr = log_half if new >= 43.0 else log_quarter
            dose[i, j] += math.exp((43.0 - new) * lr) * dose_scale


bioheat_numba: Callable[..., None] | None = None
if NUMBA_AVAILABLE:
    bioheat_numba = njit(parallel=True, cache=False, fastmath=False)(_bioheat_loops)


def resolve_backend(name: str) -> str:
    """Map a requested backend to an available one.

    ``"auto"`` picks Numba when installed, else NumPy. Asking for ``"numba"`` without
    Numba installed falls back to NumPy with a :class:`RuntimeWarning`.
    """
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; choose from {BACKENDS}")
    if name == "auto":
        return "numba" if NUMBA_AVAILABLE else "numpy"
    if name == "numba" and not NUMBA_AVAILABLE:
        warnings.warn(
            "numba is not installed; falling back to the NumPy kernel",
            RuntimeWarning,
            stacklevel=2,
        )
        return "numpy"
    return name


def get_step_function(backend: str) -> StepFunction:
    resolved = resolve_backend(backend)
    return {"numpy": step_numpy, "numba": step_numba, "naive": step_naive}[resolved]


def numba_threads() -> int:
    """Number of threads Numba will use (0 if Numba is unavailable)."""
    if _numba is None:
        return 0
    return int(_numba.get_num_threads())
