# ThreePhotonSim

**Predict the excitation volume and signal of a three-photon microscope, with polarisation, pupil fill and aberrations included.**

Public Preview 0.9.1 · MIT licence · Python 3.10 or newer · simulation only, no measured data

![Axial sections of the one-, two- and three-photon focus, and the signal left with spherical aberration](https://raw.githubusercontent.com/MR-AMJAD/ThreePhotonSim/main/docs/images/hero.png)

*Calculated with this package. Each map is scaled to its own maximum. With 0.5 rad RMS of spherical aberration less than half of the three-photon signal is left.*

* **Vectorial focusing** by a high-NA objective (Richards and Wolf), not a scalar approximation
* **One-, two- and three-photon** excitation profiles and their widths
* **Pupil fill** and five **polarisations**: linear along x or y, circular, radial, azimuthal
* **Aberrations** as Zernike modes, with the signal they cost

## Quick start

Install the release from PyPI in a virtual environment.

```bash
python -m pip install threephotonsim
```

To install from source instead, put this repository and [OpticalAgent](https://github.com/MR-AMJAD/OpticalAgent), which contains the
shared package `opticalagent-core`, side by side in one folder and run there:

```
python -m pip install ./OpticalAgent/packages/opticalagent-core ./ThreePhotonSim
python -m threephotonsim demo --out demo_report
```

The second command writes an illustrated report, `demo_report/REPORT.html`.

**Upgrading from 0.9.0:** update this repository, then run in the same environment

```
python -m pip install ./ThreePhotonSim
python -c "import threephotonsim; print(threephotonsim.__version__)"
```

which must print `0.9.1`. It also works with OpticalAgent 0.9.0. The [changelog](https://github.com/MR-AMJAD/ThreePhotonSim/blob/main/CHANGELOG.md) lists the few cases in which earlier results should be calculated again.

As a first example, calculate
the widths of the focus for one, two and three photons, and the three-photon signal left with 0.5 rad RMS of primary
spherical aberration:

```python
from opticalagent_core.zernike import phase_map
from threephotonsim.vectorial import Pupil, field, focal_widths, intensity

setup = dict(NA=0.95, n_medium=1.333, wavelength_nm=1700, fill=1.0)
for order, w in focal_widths(Pupil(**setup)).items():
    if order.endswith("P"):
        print(order, "x {fwhm_x_um:.3f}  y {fwhm_y_um:.3f}  z {fwhm_z_um:.3f} um".format(**w))

aberrated = Pupil(**setup, phase=lambda rho, phi: phase_map({11: 0.5}, rho, phi))
ratio = intensity(field(aberrated, 0, 0, 0))[0] / intensity(field(Pupil(**setup), 0, 0, 0))[0]
print(f"three-photon signal at the geometric focus: {ratio ** 3:.3f} of the unaberrated value")
```

```text
1P x 1.118  y 0.986  z 3.979 um
2P x 0.799  y 0.707  z 2.849 um
3P x 0.655  y 0.580  z 2.337 um
three-photon signal at the geometric focus: 0.457 of the unaberrated value
```

The x width exceeds the y width because the beam is polarised along x.

## Polarisation and pupil fill

![Focal-plane maps for four polarisations, and three-photon signal and axial width against pupil fill](https://raw.githubusercontent.com/MR-AMJAD/ThreePhotonSim/main/docs/images/pupil.png)

*"Axial part" is the share of the intensity in each map that belongs to the field component along the beam axis. Underfilling the pupil
keeps the power but widens the focus; overfilling loses power at the pupil edge. For this objective the three-photon signal at fixed
incident power is highest with a beam radius of about 0.9 pupil radii.*

## What aberration does to the focus

![Animation: the three-photon focus fades and stretches while spherical aberration grows from 0 to 1 rad RMS](https://raw.githubusercontent.com/MR-AMJAD/ThreePhotonSim/main/docs/images/aberration_sweep.png)

*Primary spherical aberration grows from 0 to 1 rad RMS. At 0.5 rad 46 % of the excitation is left at the planned focus, and refocusing
brings back almost nothing (47 %), because this Zernike mode already contains a balancing defocus. At 1 rad it is 4 %, or 6 % after refocusing
by 4.1 µm. The wavefront has to be corrected; moving the sample is not enough.*

## Accuracy far from the focus

![Focal plane with 64 fixed nodes and with adaptive nodes, and the field error against the distance from the axis](https://raw.githubusercontent.com/MR-AMJAD/ThreePhotonSim/main/docs/images/sampling.png)

*Left: version 0.9.0 with its fixed 64 x 64 quadrature nodes showed false light away from the axis. Middle: the same map now. Right: a fixed number
of nodes fails suddenly at a certain distance; the adaptive calculation stays near rounding error.*

The number of nodes follows from the region, and the calculation reports its numerical error:

```python
from threephotonsim.vectorial import Pupil, psf_plane

pupil = Pupil(NA=0.95, n_medium=1.0, wavelength_nm=1030)
x, y, image, parts, s = psf_plane(pupil, "xy", half_width_um=12, report=True)
print(f"{s.nr} x {s.nphi} nodes, error below {s.tolerance:.0e} of the largest possible field: {s.converged}")
```

```text
64 x 144 nodes, error below 1e-10 of the largest possible field: True
```

Most results of 0.9.0 stay valid, including the widths and peak values of ordinary beams. Calculate again: maps that reach beyond 7 λ/NA from the axis or
25 nλ/NA² from the focal plane, or beyond smaller distances with aberration or fewer than 64 nodes; pupil fills below 0.01; and aberrations above 3 rad RMS.
The [changelog](https://github.com/MR-AMJAD/ThreePhotonSim/blob/main/CHANGELOG.md) has the details.

## The engineering problem

In a three-photon microscope the signal follows the third power of the focal intensity. Resolution, sectioning and
signal therefore depend strongly on details that a scalar, low-NA formula ignores: polarisation, how far the beam fills
the pupil, and small aberrations. This package answers questions such as:

* How large is the excitation volume for this NA, wavelength and pupil fill?
* How much does linear polarisation stretch the focus?
* How much signal does a given amount of spherical aberration cost?

## More commands

```
python -m threephotonsim run vector_focus --set wavelength_nm=1300 NA=0.8 polarization=circular
python -m threephotonsim examples --out example_runs
```

`run` prints one result. `examples` writes result folders with inputs, outputs and SHA-256 hashes, which `verify` can check and recalculate.
Development installs, offline installation and the whole family are described in `docs/INSTALL.md` of the OpticalAgent repository.

## Mathematical foundations

The field near the focus is the Debye-Wolf integral over the reference sphere of an ideal aplanatic objective
(Richards and Wolf, 1959), with the sine condition $\sin\theta = (\mathrm{NA}/n)\,\rho$:

$$
\mathbf{E}(x,y,z) = C \int_0^{2\pi} \int_0^1 \frac{\mathbf{a}(\rho,\varphi)}{\cos\theta}\,
e^{\,i k_0 [\, n z \cos\theta - \mathrm{NA}\,\rho\,(x\cos\varphi + y\sin\varphi) ]}\, \rho \, d\rho \, d\varphi
$$

The vector $\mathbf{a}$ holds the pupil field after refraction: the radial component turns towards the axis, the
azimuthal component is unchanged, and $\sqrt{\cos\theta}$ conserves energy. Aberrations enter as a pupil phase in Noll's
Zernike polynomials, in radians RMS. The excitation of order $n$ is $S_n \propto |\mathbf{E}|^{2n}$. The integral uses
Gauss-Legendre nodes in $\rho$ and equal steps in $\varphi$.

At a distance $r$ from the axis the integrand holds the harmonics $J_m(v)$ with $v = k_0 \mathrm{NA}\, r$, which are only small for $|m| > v$. The
angular rule therefore needs more than $v$ steps, plus the harmonics of the aberration; the radial rule needs about a quarter of the phase
change along the radius. The package starts from these estimates, compares the result at the edge of the region with finer rules and
adds nodes until the difference is below the tolerance. `sampling.py` explains the details.

A focus without a central maximum has no width. For azimuthal polarisation, and for radial polarisation at lower NA,
`focal_widths` returns `None` instead of the width of one side of the ring.

## Validation evidence

| check | result |
|---|---|
| NA 0.1, uniform pupil, against the scalar limits (lateral 0.514 λ/NA, axial 1.772 nλ/NA²) | within 0.3 % |
| Field on the axis at NA 0.95 against a separate one-dimensional integral on other nodes | relative difference below 1e-6 |
| Pupil phase of an axial shift against the shifted focus | relative difference below 1e-9 |
| Field at ten points up to 40 µm from the axis and 100 µm from the focal plane against one-dimensional integrals with Bessel functions: NA 0.8 to 1.4, five polarisations, pupil fill 0.05, spherical aberration, coma, astigmatism | difference below 1e-11 of the largest possible field |
| Error estimate against the true error of deliberately coarse rules, 20 cases | the estimate is never too small |
| Widths and peak with 24 to 128 quadrature nodes | relative change below 1e-12 |
| Circular polarisation gives equal x and y widths; radial polarisation gives a purely axial field on the axis | passed |

These are checks against theory and against a second calculation. There is no comparison with a measured
point-spread function. All but the node series are part of the test suite.

## Known limitations

* Ideal aplanatic objective in one homogeneous medium: no cover glass, no index mismatch, no scattering and no absorption.
* The transmission loss of real objectives towards the pupil edge is not included.
* Signal is proportional to $I^n$: no saturation, no pulse length or dispersion, no fluorophore cross-section.
* The Debye approximation needs a large Fresnel number.
* The error estimate covers the numerical integration only, not these physical assumptions. It can miss structure in a user-defined pupil phase that is
  finer than the sampling; pupils with steps converge slowly and are usually refused.
* The default budget of about one million nodes reaches roughly 290 λ/NA from the axis. Widths are read by linear interpolation between samples.
* Widths describe the excitation only, not a detection path.

## Status

Version 0.9.1 was tested on Windows 11 with Python 3.12 and 3.13. The workflow in `.github/workflows` repeats the tests on Ubuntu and Windows with
Python 3.10 to 3.13; version 0.9.0 passed it, and the *Actions* tab shows the state of newer versions. macOS is not tested. The interface can still change before version 1.0.

## Tests

With the package installed, from this folder:

```
python -m unittest discover -s tests
```

The tests recalculate the stored results in `examples/results`, run the Python examples of this page and compare their
output with the text shown.

## Figures

The figures on this page are calculated, not drawn: `python docs/figures/readme_figures.py` makes them again with the installed package,
and `python docs/figures/animation.py` makes the animation. Both need matplotlib.

## The four repositories

| repository | what it does |
|---|---|
| [OpticalAgent](https://github.com/MR-AMJAD/OpticalAgent) | the application: requirement, selection, diagnosis, correction, verification, report |
| [ThreePhotonSim](https://github.com/MR-AMJAD/ThreePhotonSim) | vectorial focusing and multiphoton excitation |
| [WavefrontLab](https://github.com/MR-AMJAD/WavefrontLab) | aberrations, sensorless adaptive optics, modulator calibration |
| [OptoMechanicalDesigner](https://github.com/MR-AMJAD/OptoMechanicalDesigner) | lens mounts, clearances, CAD export, tolerance yield |

## References

* B. Richards and E. Wolf, Proc. R. Soc. Lond. A 253, 358-379 (1959). [doi:10.1098/rspa.1959.0200](https://doi.org/10.1098/rspa.1959.0200)
* L. Novotny and B. Hecht, *Principles of Nano-Optics*, 2nd ed. (Cambridge, 2012). [doi:10.1017/CBO9780511794193](https://doi.org/10.1017/CBO9780511794193)
* N. G. Horton et al., Nat. Photonics 7, 205-209 (2013). [doi:10.1038/nphoton.2012.336](https://doi.org/10.1038/nphoton.2012.336)

The full list is in [REFERENCES.md](https://github.com/MR-AMJAD/ThreePhotonSim/blob/main/REFERENCES.md), the dependencies are in [DEPENDENCIES.md](https://github.com/MR-AMJAD/ThreePhotonSim/blob/main/DEPENDENCIES.md).

## Licence

MIT. See [LICENSE](https://github.com/MR-AMJAD/ThreePhotonSim/blob/main/LICENSE).
