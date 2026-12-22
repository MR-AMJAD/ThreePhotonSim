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
References: B. Richards and E. Wolf, Proc. R. Soc. A 253, 358 (1959); M. Leutenegger et al., Opt. Express 14, 11277
(2006); L. Novotny and B. Hecht, Principles of Nano-Optics, ch. 3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

POLARIZATIONS = ("x", "y", "circular", "radial", "azimuthal")


@dataclass
class Pupil:
    NA: float
    n_medium: float
    wavelength_nm: float
    fill: float = 1.0                  # 1/e^2 beam radius / aperture radius (Gaussian); <= 0 means uniform
    polarization: str = "x"
    phase: Callable | None = None      # phase(rho, phi) -> radians
    nr: int = 64
    nphi: int = 64
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if not 0 < self.NA < self.n_medium:
            raise ValueError("require 0 < NA < n_medium")
        if self.polarization not in POLARIZATIONS:
            raise ValueError(f"polarization must be one of {POLARIZATIONS}")
        if not self.wavelength_nm > 0:
            raise ValueError("wavelength must be positive")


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


def _quadrature(p: Pupil):
    x, w = np.polynomial.legendre.leggauss(p.nr)
    rho = 0.5 * (x + 1.0)
    wr = 0.5 * w
    phi = 2 * math.pi * np.arange(p.nphi) / p.nphi
    wphi = 2 * math.pi / p.nphi
    R, PHI = np.meshgrid(rho, phi, indexing="ij")
    W = (wr * rho)[:, None] * wphi * np.ones_like(R)
    return R.ravel(), PHI.ravel(), W.ravel()


def sphere_weights(p: Pupil):
    """Reference-sphere field components times quadrature weights / cos(theta) (shape 3 x M) and phase factors."""
    rho, phi, w = _quadrature(p)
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


def field(p: Pupil, x_um, y_um, z_um, chunk: int = 2048):
    """Complex E (3, N) at points (flattened inputs, micrometres)."""
    x, y, z = (np.asarray(v, float).ravel() for v in np.broadcast_arrays(x_um, y_um, z_um))
    A, kx, ky, kz = sphere_weights(p)
    out = np.empty((3, x.size), complex)
    for i in range(0, x.size, chunk):
        ph = np.exp(1j * (np.outer(x[i:i + chunk], kx) + np.outer(y[i:i + chunk], ky) + np.outer(z[i:i + chunk], kz)))
        out[:, i:i + chunk] = (ph @ A.T).T
    return out


def intensity(E) -> np.ndarray:
    return np.sum(np.abs(E) ** 2, axis=0)


def psf_plane(p: Pupil, plane: str = "xy", half_width_um: float = 1.0, n: int = 65, offset_um: float = 0.0,
              axial_half_um: float | None = None):
    """Intensity |E|^2 on an 'xy', 'xz' or 'yz' grid; returns (axis1, axis2, I[n2, n1], components dict)."""
    a = np.linspace(-half_width_um, half_width_um, n)
    b = a if plane == "xy" else np.linspace(-(axial_half_um or 3 * half_width_um), axial_half_um or 3 * half_width_um, n)
    A1, A2 = np.meshgrid(a, b)
    if plane == "xy":
        E = field(p, A1, A2, offset_um)
    elif plane == "xz":
        E = field(p, A1, offset_um, A2)
    elif plane == "yz":
        E = field(p, offset_um, A1, A2)
    else:
        raise ValueError("plane must be xy, xz or yz")
    comps = {k: (np.abs(E[i]) ** 2).reshape(A1.shape) for i, k in enumerate("xyz")}
    return a, b, intensity(E).reshape(A1.shape), comps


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
