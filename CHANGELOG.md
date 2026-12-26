# Changelog

All notable changes are listed here. Versions follow [semantic versioning](https://semver.org); before 1.0 a change that breaks
callers raises the minor version.

## Unreleased

## 0.9.1

Maintenance release. It corrects the calculated focal field **far from the focus** and for a few extreme pupils. Results near the focus,
which include the usual widths and peak values, are the same as in 0.9.0. Existing calls work without changes.

### Affected calculation

`field` and `psf_plane` in `threephotonsim.vectorial` when they cover a wide region, and everything built on them. The numerical integration was at fault,
not the optical model.

### Limitation of 0.9.0

The integral over the pupil used a fixed number of nodes, 64 x 64 unless the caller chose another number. Far from the focus the integrand oscillates faster than these
nodes can follow, and the result then contained false light without a warning. At 12 λ/NA from the axis the field error reached 6 % of the peak field; for a radially
polarised beam it reached 16 % within 24 λ/NA.

### Which results to calculate again

Most earlier results stay valid. In this table λ is the vacuum wavelength and n the index of the medium; "no" means that the difference between the two versions
was below 2·10⁻⁶ of the peak field, or of the width, in the tested cases.

| result calculated with 0.9.0 | calculate again? |
|---|---|
| widths, peak values and signal loss, with pupil fill of at least 0.01 and at most 3 rad RMS of aberration | no |
| maps without aberration, within 7 λ/NA of the axis and 25 nλ/NA² of the focal plane, 64 nodes | no |
| the same with fewer nodes (`nr`, `nphi`, `quadrature`): within 5 λ/NA and 15 nλ/NA² with 48 nodes, 3 λ/NA and 15 nλ/NA² with 40 | no |
| maps with aberration, 64 nodes: up to 1 rad RMS within 5 λ/NA and 10 nλ/NA², up to 3 rad RMS within 1.5 λ/NA and 4 nλ/NA² | no |
| maps or fields that reach further than these limits | yes |
| more than 3 rad RMS of aberration, also near the focus; terms that vary around the pupil, such as trefoil, are the sensitive ones | yes |
| pupil fill below 0.01, also near the focus: 0.15 % error at a fill of 0.005, up to 14 % at 0.002 | yes |

For example, NA 0.95 in water at 1700 nm without aberration: maps up to 12 µm from the axis and 60 µm from the focal plane were correct. The focal-field view of
OpticalAgent 0.9.0 asks for 40 or 56 nodes. Its default ranges were correct with up to 1 rad RMS of aberration; calculate larger ranges and stronger aberrations again.

### Correction

* The number of nodes now follows from the positions, NA, wavelength, pupil fill and aberration. The result is compared with finer rules, and nodes are added
  until the estimated field error is below 1e-10 of the largest possible field.
* `nr`, `nphi` and the engine input `quadrature` are now lower limits. `sampling="fixed"` keeps exact numbers and issues a
  `SamplingWarning` if the error is above the tolerance.
* If the accuracy needs more nodes than `max_nodes`, `SamplingError` is raised instead of returning an inaccurate field.
* Beams much narrower than the aperture are integrated only where they carry light.

### Validation

* 27 selected and 300 random configurations were compared with separately written one-dimensional integrals: up to 100 λ/NA from the axis and
  150 nλ/NA² from the focal plane, NA up to 0.9999 n, five polarisations. The largest field error was 2.4e-12 of the largest possible field in the selected
  cases and 1.3e-11 of the brightest tested point in the random ones.
* The stored example results and the earlier README figures are reproduced unchanged.
* The checks are numerical. There is still no comparison with a measured point-spread function.

### Also new

* `sampling_for`, `field(..., report=True)` and `psf_plane(..., report=True)` return the node numbers and the estimated error; new engine
  `focus_sampling`.
* Maps are calculated with one factor per axis, which is faster and needs less memory. Points with NaN or infinite coordinates are refused.
* README: upgrade instructions; the statement on operating systems and Python versions follows the test results.

## 0.9.0 - Public Preview

First public release candidate. Earlier development versions were not published.

* Vectorial focusing (Richards-Wolf) for linear, circular, radial and azimuthal polarisation.
* One-, two- and three-photon excitation widths, pupil fill and primary aberrations.
* Reproducible result folders that can be verified and recalculated; illustrated demonstration report.
* Animation of the focus with growing spherical aberration.
* MIT licence.
