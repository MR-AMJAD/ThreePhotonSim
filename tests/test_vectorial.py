import unittest

import numpy as np
from opticalagent_core import zernike as z

from threephotonsim import vectorial as v


class Focus(unittest.TestCase):
    def test_low_na_matches_airy_and_axial_limit(self):
        p = v.Pupil(0.1, 1.0, 1000.0, fill=0.0, polarization="x", nr=48, nphi=48)
        w = v.focal_widths(p, orders=(1,), n=401)["1P"]
        ref = v.paraxial_reference(0.1, 1000.0, 1.0)
        self.assertLess(abs(w["fwhm_x_um"] / ref["fwhm_lateral_um"] - 1), 3e-3)
        self.assertLess(abs(w["fwhm_z_um"] / ref["fwhm_axial_um"] - 1), 3e-3)

    def test_multiphoton_narrows(self):
        p = v.Pupil(0.95, 1.333, 1700.0, fill=1.0, nr=48, nphi=48)
        w = v.focal_widths(p, orders=(1, 2, 3), n=161)
        self.assertGreater(w["1P"]["fwhm_x_um"], w["2P"]["fwhm_x_um"])
        self.assertGreater(w["2P"]["fwhm_x_um"], w["3P"]["fwhm_x_um"])
        # linear x polarisation at high NA elongates the spot along x
        self.assertGreater(w["1P"]["fwhm_x_um"], w["1P"]["fwhm_y_um"])

    def test_circular_is_symmetric_and_radial_has_axial_field(self):
        p = v.Pupil(0.95, 1.333, 1300.0, polarization="circular", nr=48, nphi=64)
        w = v.focal_widths(p, orders=(1,), n=161)["1P"]
        self.assertAlmostEqual(w["fwhm_x_um"], w["fwhm_y_um"], places=6)
        E = v.field(v.Pupil(0.95, 1.333, 1300.0, polarization="radial"), 0.0, 0.0, 0.0)
        Iz, It = abs(E[2, 0]) ** 2, abs(E[0, 0]) ** 2 + abs(E[1, 0]) ** 2
        self.assertGreater(Iz, 1e10 * It)

    def test_aberration_lowers_peak(self):
        base = v.Pupil(1.0, 1.333, 1300.0)
        aber = v.Pupil(1.0, 1.333, 1300.0, phase=lambda r, p: z.phase_map({11: 1.0}, r, p))
        i0 = v.intensity(v.field(base, 0, 0, 0))[0]
        i1 = v.intensity(v.field(aber, 0, 0, 0))[0]
        self.assertLess(i1, i0)

    def test_hollow_focus_has_no_width(self):
        """The axis of an azimuthal beam is dark: a width there would be calculated from rounding errors."""
        for w in (v.focal_widths(v.Pupil(0.95, 1.333, 1700.0, polarization="azimuthal")),
                  v.focal_widths(v.Pupil(0.6, 1.333, 1700.0, polarization="radial"))):
            for o in (1, 2, 3):
                self.assertIsNone(w[f"{o}P"]["fwhm_x_um"])
        dark = v.focal_widths(v.Pupil(0.95, 1.333, 1700.0, polarization="azimuthal"))
        self.assertTrue(all(dark[f"{o}P"]["fwhm_z_um"] is None for o in (1, 2, 3)))
        bright = v.focal_widths(v.Pupil(0.95, 1.333, 1700.0, polarization="radial"))
        self.assertGreater(bright["3P"]["fwhm_z_um"], 1.0)

    def test_planes(self):
        p = v.Pupil(0.8, 1.0, 1000.0, nr=32, nphi=32)
        for plane in ("xy", "xz", "yz"):
            a, b, I, comps = v.psf_plane(p, plane, 1.0, n=21)
            self.assertEqual(I.shape, (21, 21))
            self.assertTrue(np.allclose(I, comps["x"] + comps["y"] + comps["z"]))


class IndependentCheck(unittest.TestCase):
    def test_axis_matches_one_dimensional_integral(self):
        """x polarisation: after the azimuthal average only a radial integral is left on the axis."""
        na, n, lam, fill = 0.95, 1.333, 1.7, 0.9
        rho = (np.arange(20000) + 0.5) / 20000                     # midpoint rule, other nodes than the package
        s = na / n * rho
        c = np.sqrt(1 - s * s)
        amp = np.exp(-(rho / fill) ** 2) * np.sqrt(2 / (np.pi * fill ** 2))
        k0 = 2 * np.pi / lam
        const = k0 * na / (2 * np.pi) * np.sqrt(2 / n)
        z_um = np.array([0.0, 0.7, 2.0, 4.0])
        ref = [const * np.pi * np.mean(amp * np.sqrt(c) * (1 + c) / c * np.exp(1j * k0 * n * zz * c) * rho)
               for zz in z_um]
        E = v.field(v.Pupil(na, n, 1e3 * lam, fill=fill), 0.0, 0.0, z_um)
        self.assertTrue(np.allclose(E[0], ref, rtol=1e-6))
        self.assertLess(np.max(np.abs(E[1:])), 1e-9 * abs(ref[0]))

    def test_axial_phase_equals_displacement(self):
        """A pupil phase k0 n dz cos(theta) moves the focus by -dz."""
        na, n, lam, dz = 1.0, 1.333, 1300.0, 0.8
        k0 = 2 * np.pi / (lam * 1e-3)
        p = v.Pupil(na, n, lam, phase=lambda r, phi: k0 * n * dz * np.sqrt(1 - (na / n * r) ** 2))
        x = np.linspace(-0.5, 0.5, 5)
        moved = v.intensity(v.field(p, x, 0.0, -dz))
        self.assertTrue(np.allclose(moved, v.intensity(v.field(v.Pupil(na, n, lam), x, 0.0, 0.0)), rtol=1e-9))


if __name__ == "__main__":
    unittest.main()
