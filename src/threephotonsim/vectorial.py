"""Vectorial focusing of a polarised pupil field by an ideal aplanatic objective (Richards-Wolf / Debye-Wolf).

Conventions: right-handed (x, y, z), light toward +z, geometric focus at the origin, homogeneous immersion medium of
index n.  Pupil coordinates normalised to the aperture radius: rho in [0, 1], azimuth phi.  Sine condition
sin(theta) = (NA / n) rho.  The transverse pupil field E_in = (Ex, Ey) is split into a meridional component along
e_rho (mapped to e_p = (cos th cos phi, cos th sin phi, sin th)) and a sagittal component along e_phi (unchanged).
Field on the reference sphere: a = sqrt(cos th) [(E_in . e_rho) e_p + (E_in . e_phi) e_phi].
Debye-Wolf integral, polar quadrature (Gauss-Legendre in rho, trapezoid in phi):

    E(x, y, z) = C * int a / cos(th) * exp(i k0 [-NA rho (x cos phi + y sin phi) + n z cos th]) rho drho dphi

with C = k0 NA / (2 pi) * sqrt(2 / n).  Incident beams carry unit power over the unbounded pupil plane, so the
Poynting flux through any focal plane equals the fraction transmitted by the aperture.  Lengths at the focus in micrometres, wavelength in nm (vacuum).

The number of nodes follows from the points: far from the focus the integrand oscillates faster.  ``nr`` and ``nphi`` of the pupil are
lower limits; they are raised until the estimated error is below ``tolerance`` (see ``sampling``).  If that needs more than
``max_nodes``, ``SamplingError`` is raised instead of returning an inaccurate field.
References: B. Richards and E. Wolf, Proc. R. Soc. A 253, 358 (1959); M. Leutenegger et al., Opt. Express 14, 11277
(2006); L. Novotny and B. Hecht, Principles of Nano-Optics, ch. 3.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from .sampling import (MAX_NODES, SAFETY, SMALLEST_TOLERANCE, TOLERANCE, Sampling, SamplingError, SamplingWarning, angular_nodes, bessel_tail,
                       phase_content, radial_nodes)

POLARIZATIONS = ("x", "y", "circular", "radial", "azimuthal")
SAMPLING = ("adaptive", "fixed")
_CUT = 6.5                             # beam radii; the Gaussian amplitude outside is below 5e-19 of its maximum
_BLOCK = 2 ** 21                       # complex numbers in one temporary array (32 MB)
_GOLDEN = math.pi * (3 - math.sqrt(5))


@dataclass
class Pupil:
    NA: float
    n_medium: float
    wavelength_nm: float
    fill: float = 1.0                  # 1/e^2 beam radius / aperture radius (Gaussian); <= 0 means uniform
    polarization: str = "x"
    phase: Callable | None = None      # phase(rho, phi) -> radians
    nr: int = 64                       # radial and angular nodes: lower limits, or the exact numbers with sampling="fixed"
    nphi: int = 64
    meta: dict = field(default_factory=dict)
    sampling: str = "adaptive"         # "fixed" never adds nodes; it warns if the error is above the tolerance
    tolerance: float = TOLERANCE       # largest accepted error of the field, relative to Sampling.scale
    max_nodes: int = MAX_NODES         # budget for nr * nphi

    def __post_init__(self):
        if not 0 < self.NA < self.n_medium:
            raise ValueError("require 0 < NA < n_medium")
        if self.polarization not in POLARIZATIONS:
            raise ValueError(f"polarization must be one of {POLARIZATIONS}")
        if not self.wavelength_nm > 0:
            raise ValueError("wavelength must be positive")
        if not math.isfinite(self.fill):
            raise ValueError("fill must be finite")
        if self.sampling not in SAMPLING:
            raise ValueError(f"sampling must be one of {SAMPLING}")
        if self.nr < 1 or self.nphi < 1:
            raise ValueError("nr and nphi must be at least 1")
        if not SMALLEST_TOLERANCE <= self.tolerance < 1:
            raise ValueError(f"tolerance must be at least {SMALLEST_TOLERANCE:g} and below 1")


def _amplitude(p: Pupil, rho):
    """Incident amplitude normalised to unit power over the unbounded pupil plane (uniform: over the disk)."""
    if p.fill <= 0:
        base = np.ones_like(rho) / math.sqrt(math.pi)
        if p.polarization in ("radial", "azimuthal"):
            base = rho * math.sqrt(2 / math.pi)
        return base
    f = p.fill
    if p.polarization in ("radial", "azimuthal"):
        return (rho / f) * np.exp(-(rho / f) ** 2) * math.sqrt(4 / (math.pi * f * f))
    return np.exp(-(rho / f) ** 2) * math.sqrt(2 / (math.pi * f * f))


def _input_field(p: Pupil, rho, phi):
    a = _amplitude(p, rho)
    one = np.ones_like(rho)
    if p.polarization == "x":
        ex, ey = a * one, 0 * one
    elif p.polarization == "y":
        ex, ey = 0 * one, a * one
    elif p.polarization == "circular":
        ex, ey = a / math.sqrt(2), 1j * a / math.sqrt(2)
    elif p.polarization == "radial":
        ex, ey = a * np.cos(phi), a * np.sin(phi)
    else:
        ex, ey = -a * np.sin(phi), a * np.cos(phi)
    if p.phase is not None:
        ph = np.exp(1j * p.phase(rho, phi))
        ex, ey = ex * ph, ey * ph
    return ex.astype(complex), ey.astype(complex)


def _rho_max(p: Pupil) -> float:
    """Upper limit of the radial integral: the aperture, or less if a narrow beam does not reach it."""
    return min(1.0, _CUT * p.fill) if p.fill > 0 else 1.0


def _quadrature(p: Pupil, turn: float = 0.0):
    x, w = np.polynomial.legendre.leggauss(p.nr)
    half = 0.5 * _rho_max(p)
    rho = half * (x + 1.0)
    wr = half * w
    phi = 2 * math.pi * (np.arange(p.nphi) + turn) / p.nphi
    wphi = 2 * math.pi / p.nphi
    R, PHI = np.meshgrid(rho, phi, indexing="ij")
    W = (wr * rho)[:, None] * wphi * np.ones_like(R)
    return R.ravel(), PHI.ravel(), W.ravel()


def sphere_weights(p: Pupil, turn: float = 0.0):
    """Reference-sphere field components times quadrature weights / cos(theta) (shape 3 x M) and phase factors.

    Uses exactly ``p.nr`` x ``p.nphi`` nodes; ``turn`` rotates the angular nodes by this part of a step.
    """
    rho, phi, w = _quadrature(p, turn)
    s = (p.NA / p.n_medium) * rho
    c = np.sqrt(1 - s * s)
    ex, ey = _input_field(p, rho, phi)
    cp, sp = np.cos(phi), np.sin(phi)
    e_r = ex * cp + ey * sp
    e_f = -ex * sp + ey * cp
    apod = np.sqrt(c)
    ax = apod * (e_r * c * cp - e_f * sp)
    ay = apod * (e_r * c * sp + e_f * cp)
    az = apod * (e_r * s)
    k0 = 2 * math.pi / (p.wavelength_nm * 1e-3)       # 1/um
    C = k0 * p.NA / (2 * math.pi) * math.sqrt(2 / p.n_medium)
    A = C * np.vstack([ax, ay, az]) * (w / c)
    kx = -k0 * p.NA * rho * cp
    ky = -k0 * p.NA * rho * sp
    kz = k0 * p.n_medium * c
    return A, kx, ky, kz


def _points(A, kx, ky, kz, x, y, z, chunk: int = 2048):
    """Sum over all plane waves at N points; the temporary arrays stay below ``_BLOCK`` numbers."""
    out = np.zeros((3, x.size), complex)
    step = max(1, min(chunk, _BLOCK // min(kx.size, _BLOCK)))
    for i in range(0, x.size, step):
        s = slice(i, i + step)
        for j in range(0, kx.size, _BLOCK):
            q = slice(j, j + _BLOCK)
            ph = np.exp(1j * (np.outer(x[s], kx[q]) + np.outer(y[s], ky[q]) + np.outer(z[s], kz[q])))
            out[:, s] += (ph @ A[:, q].T).T
    return out


def _grid(A, k1, k2, a, b):
    """The same sum on a rectangular grid (3 x b.size x a.size): the exponential splits into one factor per axis."""
    out = np.zeros((3, b.size, a.size), complex)
    step = max(1, _BLOCK // max(a.size, b.size))
    for j in range(0, k1.size, step):
        q = slice(j, j + step)
        u, v = np.exp(1j * np.outer(k1[q], a)), np.exp(1j * np.outer(b, k2[q]))
        for i in range(3):
            out[i] += (v * A[i, q]) @ u
    return out


def _probe(p: Pupil, r: float, zs, turn: float = 0.0):
    """Field at test points: irregular directions on the outer circle, where the sampling is most demanding, and some inside."""
    f = np.array([1.0] * 8 + [0.93, 0.8, 0.6, 0.3]) if r > 0 else np.zeros(1)
    t = 0.37 + _GOLDEN * np.arange(f.size)
    x, y, z = np.tile(r * f * np.cos(t), len(zs)), np.tile(r * f * np.sin(t), len(zs)), np.repeat(zs, f.size)
    return _points(*sphere_weights(p, turn), x, y, z)


def _difference(E, F) -> float:
    return float(np.sqrt(np.sum(np.abs(E - F) ** 2, axis=0)).max())


def sampling_for(p: Pupil, x_um, y_um, z_um) -> Sampling:
    """Node counts for these points and the estimated error of the field, without calculating the field itself.

    Adaptive sampling raises ``SamplingError`` if the tolerance cannot be reached within ``p.max_nodes``.
    """
    x, y, z = (np.asarray(v, float) for v in (x_um, y_um, z_um))
    if not all(np.all(np.isfinite(v)) for v in (x, y, z)):
        raise ValueError("coordinates must be finite")
    if 0 in (x.size, y.size, z.size):
        raise ValueError("no points")
    r = float(np.hypot(x, y).max())
    z0, z1 = float(z.min()), float(z.max())
    zs = np.array(sorted({z0, 0.5 * (z0 + z1), z1}))
    k0, edge, tol = 2 * math.pi / (p.wavelength_nm * 1e-3), _rho_max(p), p.tolerance
    v = k0 * p.NA * edge * r
    m, change = (0, 0.0) if p.phase is None else phase_content(p.phase, edge, 0.01 * tol)
    unresolved, m = m is None, (m or 0) + 2                                     # two more harmonics from the polarisation
    sag = 1 - math.sqrt(1 - (p.NA * edge / p.n_medium) ** 2)
    nr, nphi, adaptive = p.nr, p.nphi, p.sampling == "adaptive"
    if adaptive:
        nr = max(nr, radial_nodes(v + k0 * p.n_medium * max(abs(z0), abs(z1)) * sag + change))
        nphi = max(nphi, angular_nodes(v, m, 0.1 * tol))
    hint = f"use a smaller range, a larger tolerance (now {tol:g}) or a larger max_nodes (now {p.max_nodes})"
    if unresolved:
        hint = "the pupil phase has steps or very fine structure in the azimuthal direction, so the integral converges slowly; " + hint
    path = v + k0 * p.n_medium * max(abs(z0), abs(z1)) + change
    rounding = 2.2e-16 * (50 + path)
    if adaptive and rounding > 0.5 * tol:
        raise SamplingError(f"phases of {path:.2g} rad leave a rounding error of {rounding:.1e}, too large for the tolerance {tol:g}: "
                            "use a smaller range or a larger tolerance")
    e_r = e_a = math.nan
    while True:
        if adaptive and nr * nphi > p.max_nodes:
            seen = "" if math.isnan(e_r) else f"; the last estimated error was {SAFETY * (e_r + e_a) + rounding:.1e}"
            raise SamplingError(f"the focal field within {r:.4g} um of the axis and z = {z0:.4g} to {z1:.4g} um needs at least "
                                f"{nr} x {nphi} quadrature nodes{seen}: {hint}")
        q = replace(p, nr=nr, nphi=nphi)
        base = _probe(q, r, zs)
        scale = float(np.sum(np.sqrt(np.sum(np.abs(sphere_weights(q)[0]) ** 2, axis=0))))
        e_r = _difference(base, _probe(replace(q, nr=math.ceil(1.6 * nr) + 7), r, zs)) / scale
        e_a = _difference(base, _probe(replace(q, nphi=math.ceil(1.25 * nphi) + 9), r, zs, 0.381966)) / scale
        s = Sampling(nr, nphi, tol, e_r, e_a, rounding, 1.0 if unresolved else min(1.0, 3 * bessel_tail(nphi - m, v)), scale, r, z0, z1, p.sampling)
        if s.converged:
            return s
        if not adaptive:
            warnings.warn(f"{nr} x {nphi} nodes give an estimated field error of {s.error:.1e} (tolerance {tol:g}) within {r:.4g} um of the "
                          f"axis and z = {z0:.4g} to {z1:.4g} um", SamplingWarning, stacklevel=3)
            return s
        if e_r > 0.05 * tol:
            nr = math.ceil(1.3 * nr) + 4
        if e_a > 0.05 * tol:
            nphi = 2 * math.ceil(0.65 * nphi + 4)


def field(p: Pupil, x_um, y_um, z_um, chunk: int = 2048, report: bool = False):
    """Complex E (3, N) at points (flattened inputs, micrometres); with ``report`` also the ``Sampling`` with the error estimate."""
    x, y, z = (np.asarray(v, float).ravel() for v in np.broadcast_arrays(x_um, y_um, z_um))
    if not x.size and not report:
        return np.empty((3, 0), complex)
    s = sampling_for(p, x, y, z)
    E = _points(*sphere_weights(replace(p, nr=s.nr, nphi=s.nphi)), x, y, z, chunk)
    return (E, s) if report else E


def intensity(E) -> np.ndarray:
    return np.sum(np.abs(E) ** 2, axis=0)


def psf_plane(p: Pupil, plane: str = "xy", half_width_um: float = 1.0, n: int = 65, offset_um: float = 0.0,
              axial_half_um: float | None = None, report: bool = False):
    """Intensity |E|^2 on an 'xy', 'xz' or 'yz' grid; returns (axis1, axis2, I[n2, n1], components dict).

    With ``report`` a fifth value follows: the ``Sampling`` with the error estimate, valid up to the corners of the grid.
    """
    a = np.linspace(-half_width_um, half_width_um, n)
    b = a if plane == "xy" else np.linspace(-(axial_half_um or 3 * half_width_um), axial_half_um or 3 * half_width_um, n)
    if plane not in ("xy", "xz", "yz"):
        raise ValueError("plane must be xy, xz or yz")
    first, second = plane
    ends = {"x": offset_um, "y": offset_um, "z": offset_um, first: [[a[0], a[-1]]], second: [[b[0]], [b[-1]]]}
    s = sampling_for(p, **{f"{k}_um": v for k, v in ends.items()})
    A, *k = sphere_weights(replace(p, nr=s.nr, nphi=s.nphi))
    k = dict(zip("xyz", k))
    if offset_um:
        A = A * np.exp(1j * offset_um * k[({"x", "y", "z"} - set(plane)).pop()])
    comps = {c: np.abs(E) ** 2 for c, E in zip("xyz", _grid(A, k[first], k[second], a, b))}
    out = a, b, comps["x"] + comps["y"] + comps["z"], comps
    return (*out, s) if report else out


def fwhm(coords, values) -> float:
    """Full width at half maximum of a single-peaked sampled profile (linear interpolation at the crossings)."""
    v = np.asarray(values, float)
    c = np.asarray(coords, float)
    i0 = int(np.argmax(v))
    half = v[i0] / 2.0
    left = i0
    while left > 0 and v[left] > half:
        left -= 1
    right = i0
    while right < v.size - 1 and v[right] > half:
        right += 1
    if v[left] > half or v[right] > half:
        return math.nan
    xl = c[left] + (half - v[left]) * (c[left + 1] - c[left]) / (v[left + 1] - v[left])
    xr = c[right - 1] + (half - v[right - 1]) * (c[right] - c[right - 1]) / (v[right] - v[right - 1])
    return float(xr - xl)


def central_width(coords, values, order: int = 1, peak: float = 0.0) -> float | None:
    """FWHM of values^order when the profile has a central maximum to measure, otherwise None.

    None is returned for a hollow focus (the centre is below half of the profile maximum), for a profile that holds only
    rounding errors compared with ``peak`` (the axis of an azimuthal beam) and for a half maximum outside the range.
    """
    v = np.asarray(values, float)
    if not v.max() > 1e-9 * peak or not (v[v.size // 2] / v.max()) ** order > 0.5:
        return None
    w = fwhm(coords, v ** order)
    return None if math.isnan(w) else w


def focal_widths(p: Pupil, orders=(1, 2, 3), lateral_um: float | None = None, axial_um: float | None = None,
                 n: int = 201) -> dict:
    """Lateral (x and y) and axial FWHM of the n-photon excitation PSF I^order; None where ``central_width`` finds none."""
    lam_um = p.wavelength_nm * 1e-3
    lat = lateral_um or 1.5 * lam_um / p.NA
    ax = axial_um or 4.0 * p.n_medium * lam_um / p.NA ** 2
    s = np.linspace(-lat, lat, n)
    zz = np.linspace(-ax, ax, n)
    Ix = intensity(field(p, s, 0.0, 0.0))
    Iy = intensity(field(p, 0.0, s, 0.0))
    Iz = intensity(field(p, 0.0, 0.0, zz))
    peak = float(max(Ix.max(), Iy.max(), Iz.max()))
    out = {}
    for o in orders:
        out[f"{o}P"] = {"fwhm_x_um": central_width(s, Ix, o, peak), "fwhm_y_um": central_width(s, Iy, o, peak),
                        "fwhm_z_um": central_width(zz, Iz, o, peak)}
    out["peak_intensity"] = float(intensity(field(p, 0.0, 0.0, 0.0))[0])
    return out


def paraxial_reference(NA: float, wavelength_nm: float, n_medium: float) -> dict:
    """Uniform-pupil scalar limits for checks: Airy FWHM 0.5145 lambda/NA, axial FWHM 1.7720 n lambda / NA^2."""
    lam_um = wavelength_nm * 1e-3
    return {"fwhm_lateral_um": 0.51446 * lam_um / NA, "fwhm_axial_um": 1.77204 * n_medium * lam_um / NA ** 2}
