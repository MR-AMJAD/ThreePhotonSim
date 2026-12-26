"""Accuracy of the focal field away from the focus: reference values, error estimates, budget and warnings."""
import math
import unittest
import warnings

import numpy as np
from opticalagent_core.zernike import phase_map

from threephotonsim import cli
from threephotonsim import vectorial as v
from threephotonsim.sampling import SamplingError, SamplingWarning, angular_nodes, bessel_tail

# NA, index, wavelength (um), fill, polarisation, x, y, z (um), Noll index, coefficient (rad), (Ex, Ey, Ez).
# One-dimensional integrals over the angle of incidence with Bessel functions (mpmath, 20 digits; the last two cases with scipy and
# a Bessel series of the aberration).  No angular quadrature is involved.
REFERENCE = (
    (0.95, 1.0, 1.03, 1.0, "x", 12.36, 0, 0, 0, 0,
     (1.7980888114299e-03+0.0000000000000e+00j, 0.0000000000000e+00-6.7006903975345e-31j, 0.0000000000000e+00-1.1227896182706e-03j)),
    (0.95, 1.0, 1.03, 1.0, "x", 7.0, 9.0, 0, 0, 0,
     (2.8826019166386e-03+3.4788528350025e-31j, -1.1007410799207e-03+6.1105564993829e-32j, -1.1621347738283e-30-2.9808032460474e-03j)),
    (0.95, 1.333, 1.7, 0.9, "circular", 20, 12, 15, 0, 0,
     (6.6874267514631e-04-8.2832798815954e-04j, 6.5771965995352e-04+9.9905424005970e-04j, -1.0947867674735e-03-2.7064737671343e-04j)),
    (1.4, 1.518, 0.78, 1.0, "radial", 9, 3, 2, 0, 0,
     (-6.7351325730514e-04-2.5194850937278e-03j, -2.2450441910171e-04-8.3982836457594e-04j, 3.4560524270548e-03+3.4025957381197e-03j)),
    (1.4, 1.518, 0.78, 1.0, "azimuthal", 0.02, 8, -2, 0, 0,
     (6.2886822251706e-03-8.2609776619341e-04j, -1.5721705562926e-05+2.0652444154835e-06j, 0.0000000000000e+00+0.0000000000000e+00j)),
    (0.8, 1.0, 1.03, 0, "y", 1, 0.5, 90, 0, 0,
     (6.6815037230987e-05+1.2607126064623e-04j, 7.2881755100726e-03+8.3919217565458e-03j, 9.0664753933595e-04-5.1162487326688e-04j)),
    (0.95, 1.333, 1.7, 0.05, "x", 40, 10, 100, 0, 0,
     (5.1535925382316e-07-1.4333802088277e-07j, 6.1229726231197e-10-7.2560095296424e-10j, -3.4313337060993e-08-5.3595078479499e-08j)),
    (0.95, 1.0, 1.03, 1.0, "x", 9, 5, 8, 11, 2.0,
     (-1.0538059192884e-02+3.6189112415902e-03j, 4.9501801035168e-03-3.6406957948826e-04j, 1.8111112343587e-02-2.6325891253490e-03j)),
    (0.95, 1.333, 1.3, 1.0, "x", 11, 6, 4, 8, 1.5,
     (3.5430785671098e-03+1.7646720342396e-03j, -4.1096247210110e-04-3.9311264299379e-04j, -3.5322931670568e-03-3.9420307320860e-03j)),
    (0.95, 1.333, 1.3, 1.0, "circular", 9, -7, 3, 6, 2.0,
     (-1.3838334003307e-03+1.3996156159458e-03j, -1.8150116790585e-03-1.1445621835649e-03j, 1.2936490457277e-03-4.0885592731616e-04j)),
)


def pupil(NA=0.95, n=1.333, wavelength_nm=1300.0, noll=0, rad=0.0, **k):
    return v.Pupil(NA, n, wavelength_nm, phase=(lambda r, t: phase_map({noll: rad}, r, t)) if noll else None, **k)


class Reference(unittest.TestCase):
    def test_field_far_from_the_focus(self):
        for NA, n, lam, fill, pol, x, y, z, noll, rad, ref in REFERENCE:
            with self.subTest(NA=NA, pol=pol, x=x, z=z, noll=noll):
                E, s = v.field(pupil(NA, n, 1e3 * lam, noll, rad, fill=fill, polarization=pol), x, y, z, report=True)
                error = np.abs(E[:, 0] - np.array(ref)).max()
                self.assertLess(error, 1e-11 * s.scale)
                self.assertLessEqual(error, s.field_error)
                self.assertTrue(s.converged)

    def test_64_nodes_were_not_enough(self):
        """The defect of version 0.9.0: false light of several percent, now reported when the node numbers are prescribed."""
        NA, n, lam, fill, pol, x, y, z, _, _, ref = REFERENCE[0]
        with self.assertWarns(SamplingWarning):
            E, s = v.field(pupil(NA, n, 1e3 * lam, fill=fill, polarization=pol, sampling="fixed"), x, y, z, report=True)
        error = np.abs(E[:, 0] - np.array(ref)).max()
        self.assertGreater(error, 0.01 * s.scale)
        self.assertLess(error, s.field_error)
        self.assertFalse(s.converged)


class Estimates(unittest.TestCase):
    def test_bessel_bound(self):
        """J_m(v) from its integral; the bound must hold and must not be far too large."""
        t = 2 * math.pi * np.arange(4096) / 4096
        for w in (0.5, 6.0, 40.0, 300.0):
            J = np.abs(np.fft.fft(np.exp(1j * w * np.sin(t)))) / 4096
            for order in (int(w) + 5, int(1.3 * w) + 8):
                tail = J[order:2048].sum() * 2
                self.assertGreaterEqual(bessel_tail(order, w) * (1 + 1e-6) + 1e-11, tail)
                self.assertLess(bessel_tail(order, w), 30 * tail + 1e-11)
        self.assertEqual(bessel_tail(5, 0), 0)
        self.assertEqual(bessel_tail(5, 6), math.inf)

    def test_angular_nodes_grow_with_the_radius(self):
        n = [angular_nodes(w, 2, 1e-11) for w in (0, 1, 10, 100, 1000)]
        self.assertEqual(n, sorted(n))
        self.assertGreater(n[-1], 1002)
        self.assertLess(n[-1], 1200)

    def test_estimate_covers_the_error_of_coarse_rules(self):
        rng = np.random.default_rng(5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SamplingWarning)
            for i in range(20):
                pol = v.POLARIZATIONS[i % 5]
                r, z = rng.uniform(1, 12), rng.uniform(-20, 20)
                a = np.linspace(0, 6, 25)
                k = dict(polarization=pol, noll=(0, 11, 8, 6)[i % 4], rad=1.0)
                E, s = v.field(pupil(nr=24, nphi=int(rng.integers(30, 60)), sampling="fixed", **k), r * np.cos(a), r * np.sin(a), z, report=True)
                F = v.field(pupil(**k), r * np.cos(a), r * np.sin(a), z)
                self.assertLess(v._difference(E, F), s.field_error)

    def test_intensity_error(self):
        p = pupil(nr=10, nphi=14, sampling="fixed")
        x = np.linspace(0, 2, 30)
        with self.assertWarns(SamplingWarning):
            E, s = v.field(p, x, 0.3, 0.5, report=True)
        exact, coarse = v.intensity(v.field(pupil(), x, 0.3, 0.5)), v.intensity(E)
        for order in (1, 3):
            self.assertTrue(np.all(np.abs(coarse ** order - exact ** order) <= s.intensity_error(coarse, order)))


class Adaptive(unittest.TestCase):
    def test_near_focus_keeps_the_nodes_of_0_9_0(self):
        p, x = pupil(), np.linspace(-2, 2, 9)
        E, s = v.field(p, x, 0.0, 1.0, report=True)
        self.assertEqual((s.nr, s.nphi), (64, 64))
        self.assertTrue(np.array_equal(E, v.field(pupil(sampling="fixed"), x, 0.0, 1.0)))

    def test_prescribed_numbers_are_lower_limits(self):
        s = v.sampling_for(pupil(nr=30, nphi=200), 5.0, 0.0, 0.0)
        self.assertGreaterEqual(s.nr, 30)
        self.assertEqual(s.nphi, 200)

    def test_polarised_dark_axis_stays_dark(self):
        for pol, dark in (("azimuthal", (0, 1, 2)), ("radial", (0, 1))):
            E, s = v.field(pupil(polarization=pol), 0.0, 0.0, np.linspace(-60, 60, 21), report=True)
            self.assertLess(np.abs(E[list(dark)]).max(), 1e-13 * s.scale)

    def test_narrow_beam(self):
        """A beam much smaller than the aperture focuses like an aperture-free Gaussian beam of the same angle."""
        fill, na, lam = 0.002, 0.95, 1.3
        w = lam / (math.pi * na * fill)                                        # waist radius; the axis carries 2 P / (pi w^2)
        E = v.field(pupil(fill=fill), [0.0, w], 0.0, 0.0)
        flux = v.intensity(E) * 1.333 / 2                                      # |E|^2 n / 2 is the flux density
        self.assertAlmostEqual(flux[0] * math.pi * w * w / 2, 1.0, places=4)
        self.assertAlmostEqual(flux[1] / flux[0], math.exp(-2), places=4)

    def test_grid_equals_points(self):
        for plane in ("xy", "xz", "yz"):
            for offset in (0.0, 1.7):
                p = pupil(noll=8, rad=1.0)
                a, b, I, comps, s = v.psf_plane(p, plane, 6.0, 15, offset, 9.0, report=True)
                A, B = np.meshgrid(a, b)
                x, y, z = {"xy": (A, B, offset), "xz": (A, offset, B), "yz": (offset, A, B)}[plane]
                self.assertTrue(np.allclose(I.ravel(), v.intensity(v.field(p, x, y, z)), rtol=0, atol=1e-10 * s.scale ** 2))
                self.assertTrue(s.converged)
                self.assertGreaterEqual(s.radius_um, 6.0)

    def test_budget_and_steps_in_the_pupil(self):
        with self.assertRaisesRegex(SamplingError, "quadrature nodes"):
            v.field(pupil(max_nodes=5000), 12.0, 0.0, 0.0)
        with self.assertRaisesRegex(SamplingError, "steps"):
            v.field(v.Pupil(0.95, 1.333, 1300.0, phase=lambda r, t: np.where(np.sin(t) > 0, 1.5, 0.0), max_nodes=2 ** 16), 1.0, 0.0, 0.0)
        with self.assertRaisesRegex(SamplingError, "rounding"):
            v.field(pupil(), 0.0, 0.0, 1e6)

    def test_invalid_input(self):
        for k in (dict(sampling="none"), dict(tolerance=0.0), dict(nr=0), dict(fill=math.nan)):
            with self.assertRaises(ValueError):
                pupil(**k)
        for x in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                v.field(pupil(), x, 0.0, 0.0)
        with self.assertRaises(ValueError):
            v.field(v.Pupil(0.95, 1.333, 1300.0, phase=lambda r, t: r * math.nan), 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            v.psf_plane(pupil(), "zx")
        self.assertEqual(v.field(pupil(), [], 0.0, 0.0).shape, (3, 0))


class Engine(unittest.TestCase):
    def test_sampling_engine(self):
        run = {s.name: s.run for s in cli.ENGINES}["focus_sampling"]
        x = dict(wavelength_nm=1030.0, NA=0.95, radius_um=12.36, axial_um=0.0, n_medium=1.0, pupil_fill=1.0, polarization="x",
                 aberration_rad={}, tolerance=1e-10, max_nodes=2 ** 20)
        r = run(x)
        self.assertTrue(r["converged"])
        self.assertGreater(r["nphi"], 96)
        with self.assertRaises(ValueError):
            run(x | {"radius_um": 1000.0})


if __name__ == "__main__":
    unittest.main()
