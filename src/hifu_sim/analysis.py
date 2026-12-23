"""Post-processing helpers: focal metrics and beam widths."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .grid import FloatArray
from .thermal import CEM43_THRESHOLD

if TYPE_CHECKING:
    from .grid import Grid
    from .solver import CWResult
    from .source import ArcTransducer


def width_at_level(profile: FloatArray, spacing: float, level: float = 0.5) -> float:
    """Full width of the lobe containing the maximum of ``profile`` at ``level * max``.

    Crossings are located by linear interpolation. For a pressure profile,
    ``level=0.5`` gives the -6 dB width. Returns ``nan`` if the lobe touches an end.
    """
    prof = np.asarray(profile, dtype=np.float64)
    k = int(np.argmax(prof))
    thr = level * prof[k]
    left = k
    while left > 0 and prof[left - 1] >= thr:
        left -= 1
    right = k
    while right < prof.size - 1 and prof[right + 1] >= thr:
        right += 1
    if left == 0 or right == prof.size - 1:
        return float("nan")
    # interpolate the crossing between (left-1, left) and (right, right+1)
    xl = (left - 1) + (thr - prof[left - 1]) / (prof[left] - prof[left - 1])
    xr = right + (prof[right] - thr) / (prof[right] - prof[right + 1])
    return float((xr - xl) * spacing)


def oneil_on_axis(
    z: ArrayLike, frequency: float, radius: float, aperture_radius: float, c0: float
) -> FloatArray:
    """O'Neil's on-axis pressure magnitude ``|p(z)| / p0`` of a spherical bowl.

    ``z`` is measured along the axis from the bowl's apex (its deepest point) towards
    the focus at ``z = radius``; ``p0`` is the surface pressure ``rho c u0``. This is
    the exact on-axis value of the Rayleigh integral over the cap (O'Neil, 1949)::

        |p| / p0 = | 2 / (1 - z/R) * sin(k/2 (sqrt((z - h)^2 + a^2) - z)) |

    with ``h = R - sqrt(R^2 - a^2)``; it tends to ``k h`` at the focus.
    """
    zz = np.asarray(z, dtype=np.float64)
    k = 2.0 * np.pi * frequency / c0
    h = radius - np.sqrt(radius**2 - aperture_radius**2)
    path = np.sqrt((zz - h) ** 2 + aperture_radius**2) - zz
    denom = 1.0 - zz / radius
    near = np.abs(denom) < 1e-9
    safe = np.where(near, 1.0, denom)
    out = np.where(near, k * h, np.abs(2.0 * np.sin(0.5 * k * path) / safe))
    result: FloatArray = np.asarray(out, dtype=np.float64)
    return result


def focal_plane_profile(
    r: ArrayLike, frequency: float, radius: float, aperture_radius: float, c0: float
) -> FloatArray:
    """Normalised focal-plane profile ``|2 J1(v) / v|``, ``v = k a r / R``, of a bowl.

    This is the Fresnel (paraxial) approximation of the Rayleigh integral in the focal
    plane; the Bessel function is evaluated from its integral representation.
    """
    rr = np.asarray(r, dtype=np.float64)
    k = 2.0 * np.pi * frequency / c0
    v = k * aperture_radius * rr / radius
    tau = np.linspace(0.0, np.pi, 401)
    integrand = np.cos(tau[None, :] - v.reshape(-1, 1) * np.sin(tau[None, :]))
    weights = np.full(tau.size, tau[1] - tau[0])
    weights[[0, -1]] *= 0.5  # trapezoidal rule
    j1 = integrand @ weights / np.pi
    vv = v.reshape(-1)
    small = np.abs(vv) < 1e-12
    ratio = np.where(small, 1.0, 2.0 * j1 / np.where(small, 1.0, vv))
    result: FloatArray = np.abs(ratio).reshape(rr.shape)
    return result


def rayleigh_bowl(
    axial: ArrayLike,
    radial: ArrayLike,
    frequency: float,
    radius: float,
    aperture_radius: float,
    c0: float,
    n_theta: int = 240,
    n_phi: int = 480,
) -> FloatArray:
    """``|p| / p0`` of a spherical bowl from a direct quadrature of the Rayleigh integral.

    ``|p(x)| / p0 = (k / 2 pi) | integral exp(i k |x - x_s|) / |x - x_s| dS |`` over the
    cap, with ``p0 = rho c u0``. Field points are given by ``axial`` (distance from the
    apex along the axis, as in :func:`oneil_on_axis`) and ``radial`` (distance from the
    axis); the two are broadcast together. Midpoint rule in both angles; the defaults
    resolve caps up to a few tens of wavelengths across.
    """
    z = np.asarray(axial, dtype=np.float64)
    rr = np.asarray(radial, dtype=np.float64)
    z, rr = np.broadcast_arrays(z, rr)
    k = 2.0 * np.pi * frequency / c0
    half = np.arcsin(aperture_radius / radius)
    dth = half / n_theta
    dph = 2.0 * np.pi / n_phi
    th = (np.arange(n_theta) + 0.5) * dth
    ph = (np.arange(n_phi) + 0.5) * dph
    # surface points: apex at z = 0, centre of curvature at z = R
    sz = (radius * (1.0 - np.cos(th)))[:, None]
    sr = radius * np.sin(th)
    sx = (sr[:, None] * np.cos(ph)[None, :]).ravel()
    sy = (sr[:, None] * np.sin(ph)[None, :]).ravel()
    sz_flat = np.broadcast_to(sz, (n_theta, n_phi)).ravel()
    ds = (radius**2 * np.sin(th) * dth * dph)[:, None]
    ds_flat = np.broadcast_to(ds, (n_theta, n_phi)).ravel()
    out = np.empty(z.size)
    for n, (zn, rn) in enumerate(zip(z.ravel(), rr.ravel(), strict=True)):
        dist = np.sqrt((zn - sz_flat) ** 2 + (rn - sx) ** 2 + sy**2)
        out[n] = abs(np.sum(np.exp(1j * k * dist) / dist * ds_flat)) * k / (2.0 * np.pi)
    result: FloatArray = out.reshape(z.shape)
    return result


def focal_metrics(result: CWResult, transducer: ArcTransducer) -> dict[str, float]:
    """Summary numbers for a focused CW run (SI units unless the key says otherwise)."""
    g = result.grid
    fx, fy = result.peak_location()
    i, j = g.index_of(fx, fy)
    peak = float(result.amplitude[i, j])
    tx, ty = transducer.target
    m = {
        "peak_x_m": fx,
        "peak_y_m": fy,
        "target_x_m": tx,
        "target_y_m": ty,
        "axial_offset_m": fx - tx,
        "lateral_offset_m": fy - ty,
        "peak_amplitude_Pa": peak,
        "focal_gain": peak / transducer.amplitude,
        "peak_intensity_W_m2": float(result.intensity[i, j]),
        "peak_positive_Pa": float(np.max(result.peak_positive[result.interior])),
        "peak_negative_Pa": float(np.min(result.peak_negative[result.interior])),
        "fwhm_axial_m": width_at_level(result.amplitude[:, j], g.dx),
        "fwhm_lateral_m": _lateral_width(result, i),
        "peak_asymmetry": float(
            np.max(result.peak_positive[result.interior])
            / -np.min(result.peak_negative[result.interior])
        ),
        "dt_s": result.dt,
        "n_steps": float(result.n_steps),
        "elapsed_s": result.elapsed,
    }
    if result.harmonics is not None:
        for n in range(2, result.harmonics.shape[0] + 1):
            m[f"harmonic{n}_at_peak_rel"] = float(result.harmonics[n - 1, i, j] / peak)
    return m


def _lateral_width(result: CWResult, i: int) -> float:
    """-6 dB width across the beam at axial index ``i``.

    On an axisymmetric grid the radial profile is mirrored about the axis first, so
    the width is the full diameter of the focal spot.
    """
    profile = result.amplitude[i, :]
    if result.grid.axisymmetric:
        profile = np.concatenate([profile[::-1], profile])
    return width_at_level(profile, result.grid.spacing_y)


def lesion_metrics(
    grid: Grid,
    dose: FloatArray,
    threshold: float = CEM43_THRESHOLD,
    region: tuple[slice, slice] | None = None,
) -> dict[str, float]:
    """Size of the thermal lesion, the cells with ``dose >= threshold`` (CEM43 minutes).

    Returns the axial length and lateral width of the lesion's bounding box [m] (on an
    axisymmetric grid the width is the full diameter) and its size: ``lesion_area_m2``
    for planar grids (per unit length in z) or ``lesion_volume_m3`` for axisymmetric
    ones. All values are zero when no cell reaches the threshold. ``region`` limits the
    search, e.g. to the non-PML interior.
    """
    mask = np.asarray(dose) >= threshold
    if region is not None:
        limited = np.zeros_like(mask)
        limited[region] = mask[region]
        mask = limited
    size_key = "lesion_volume_m3" if grid.axisymmetric else "lesion_area_m2"
    if not np.any(mask):
        return {"lesion_length_m": 0.0, "lesion_width_m": 0.0, size_key: 0.0}
    ii, jj = np.nonzero(mask)
    length = float((ii.max() - ii.min() + 1) * grid.dx)
    if grid.axisymmetric:
        width = float(2 * (jj.max() + 1) * grid.spacing_y) if jj.min() == 0 else float(
            2 * (jj.max() - jj.min() + 1) * grid.spacing_y
        )
    else:
        width = float((jj.max() - jj.min() + 1) * grid.spacing_y)
    size = float(np.sum(grid.cell_volumes()[mask]))
    return {"lesion_length_m": length, "lesion_width_m": width, size_key: size}
