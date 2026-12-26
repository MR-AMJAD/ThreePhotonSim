"""How many quadrature nodes a focus calculation needs, and how large its numerical error is.

Angular direction.  At radius r the integrand contains exp(-i v cos(phi - alpha)) with v = k0 NA r at the pupil edge.  Its harmonics
have the amplitudes J_m(v), which only become small for |m| > v.  The trapezoid rule with N nodes adds the harmonics of order N and
its multiples to the result (aliasing).  With M harmonics in the pupil field the error is therefore of the size of the sum of |J_m(v)|
over |m| >= N - M.  A fixed N fails suddenly once v approaches N.
Radial direction.  Gauss-Legendre nodes resolve an oscillation once there are more than about half as many nodes as radians of phase
half-range; the phase comes from the lateral position, the defocus and the aberration.

Both rules converge exponentially beyond these limits.  The node counts start from these estimates; the result is then compared with
finer rules, and the counts grow until the difference is below the tolerance.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

TOLERANCE = 1e-10                      # default accuracy of the field, relative to ``Sampling.scale``
SMALLEST_TOLERANCE = 1e-12             # rounding errors make smaller values meaningless
SAFETY = 4.0                           # differences between two rules can underestimate the error, above all for NA close to the index
MAX_NODES = 2 ** 20                    # default budget: product of radial and angular nodes


class SamplingError(ValueError):
    """The requested accuracy needs more nodes than the budget allows; no field is returned."""


class SamplingWarning(UserWarning):
    """A field was calculated with prescribed nodes although its estimated error exceeds the tolerance."""


@dataclass(frozen=True)
class Sampling:
    """Node counts used for a set of points and the estimated numerical error of the field there.

    Errors are relative to ``scale``: the field that all plane waves together would give if they were in phase.  No point of the focus
    can exceed it, and an unaberrated linearly polarised focus nearly reaches it.  ``field_error`` is the absolute value.
    """
    nr: int
    nphi: int
    tolerance: float
    radial_error: float                # change of the field with a finer radial rule
    angular_error: float               # change of the field with a finer, rotated angular rule
    rounding_error: float              # floating-point error of the phases, larger for long paths
    aliasing_estimate: float           # angular error expected from Bessel functions, without calculating a field
    scale: float
    radius_um: float                   # largest distance from the axis among the points
    z_min_um: float
    z_max_um: float
    mode: str

    @property
    def nodes(self) -> int:
        return self.nr * self.nphi

    @property
    def error(self) -> float:
        """Estimated error of the complex field / scale; the two quadrature errors carry a safety factor of four."""
        return SAFETY * (self.radial_error + self.angular_error) + self.rounding_error

    @property
    def field_error(self) -> float:
        return self.error * self.scale

    @property
    def converged(self) -> bool:
        return self.error <= self.tolerance

    def intensity_error(self, intensity, order: int = 1):
        """Largest error of |E|^(2 order) that is compatible with the error of the field, for intensities |E|^2."""
        a = np.sqrt(np.asarray(intensity, float))
        return (a + self.field_error) ** (2 * order) - a ** (2 * order)

    def as_dict(self) -> dict:
        return asdict(self) | {"nodes": self.nodes, "error": self.error, "field_error": self.field_error, "converged": self.converged}


def bessel_tail(order: float, v: float) -> float:
    """Upper bound of the sum of |J_m(v)| over |m| >= order (Kapteyn's inequality and a geometric series); infinite for order <= v."""
    if v <= 0:
        return 0.0 if order > 0 else 1.0
    if order <= v:
        return math.inf
    a = math.acosh(order / v)
    return 2.0 * math.exp(order * (math.tanh(a) - a)) / -math.expm1(-a)


def angular_nodes(v: float, harmonics: int, tolerance: float) -> int:
    """Smallest even number of equal steps for which the aliased harmonics stay below the tolerance."""
    lo, hi = 0, 16
    while bessel_tail(hi - harmonics, v) > tolerance:
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if bessel_tail(mid - harmonics, v) <= tolerance else (mid, hi)
    return hi + hi % 2


def radial_nodes(phase_range: float) -> int:
    """First estimate for Gauss-Legendre nodes over an integrand whose phase changes by ``phase_range`` radians."""
    w = 0.5 * phase_range
    return math.ceil(0.5 * w + 3.0 * w ** (1 / 3) + 12)


def phase_content(phase, rho_max: float, tolerance: float) -> tuple[int | None, float]:
    """Azimuthal harmonics in exp(i phase) above the tolerance, and the largest phase change along a radius.

    The first value is None if 4096 steps per turn do not resolve the phase, for example at a step in the pupil.
    """
    rho = np.linspace(0, rho_max, 257)[1:]
    angle = 2 * math.pi * (np.arange(16) + 0.3) / 16
    R, P = np.meshgrid(rho, angle, indexing="ij")
    change = float(np.abs(np.diff(_values(phase, R, P), axis=0)).sum(0).max())
    rings = np.linspace(0, rho_max, 25)[1:]
    for steps in (256, 1024, 4096):
        R, P = np.meshgrid(rings, 2 * math.pi * np.arange(steps) / steps, indexing="ij")
        c = np.abs(np.fft.fft(np.exp(1j * _values(phase, R, P)), axis=1)).max(0) / steps
        c = np.maximum(c[1:steps // 2], c[:steps // 2:-1])                       # orders 1 ... steps/2 - 1, both signs
        tail = np.cumsum(c[::-1])[::-1]
        if tail[3 * steps // 8] < max(tolerance, 1e-13 * steps):
            return int(np.count_nonzero(tail > max(tolerance, 1e-13 * steps))), change
    return None, change


def _values(phase, R, P):
    v = np.broadcast_to(np.asarray(phase(R.ravel(), P.ravel()), float), (R.size,)).reshape(R.shape)
    if not np.all(np.isfinite(v)):
        raise ValueError("the pupil phase is not finite everywhere in the aperture")
    return v
