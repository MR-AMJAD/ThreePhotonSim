"""Illustrated report: focal intensity maps, n-photon widths and the effect of spherical aberration."""
from __future__ import annotations

from pathlib import Path

from opticalagent_core.figure import SEQUENTIAL, Figure, to_svg
from opticalagent_core.report import Svg, render
from opticalagent_core.zernike import phase_map

from . import __version__
from .vectorial import Pupil, field, focal_widths, intensity, psf_plane

SETUP = {"wavelength_nm": 1700.0, "NA": 0.95, "n_medium": 1.333, "fill": 1.0}


def pupil(polarization: str = "x", phase=None) -> Pupil:
    return Pupil(SETUP["NA"], SETUP["n_medium"], SETUP["wavelength_nm"], SETUP["fill"], polarization, phase, 48, 48)


def aberration_sweep(coefficients=(0.0, 0.25, 0.5, 0.75, 1.0)) -> dict:
    """Relative n-photon signal at the geometric focus against primary spherical aberration (Noll 11, radians RMS)."""
    peak = [float(intensity(field(pupil(phase=lambda r, p, c=c: phase_map({11: c}, r, p)), 0, 0, 0))[0])
            for c in coefficients]
    return {"coefficient_rad": list(coefficients),
            **{f"{n}P": [(v / peak[0]) ** n for v in peak] for n in (1, 2, 3)}}


def demo(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    a, _, plane, _ = psf_plane(pupil(), "xy", 1.5, 81)
    _, b, axial, _ = psf_plane(pupil(), "xz", 1.5, 81, axial_half_um=5.0)
    sections = [("Setup (synthetic reference)", dict(SETUP, polarization="x"))]
    for n in (1, 3):
        for name, img, half, label in (("xy", plane, 1.5, "y (um)"), ("xz", axial, float(b[-1]), "z (um)")):
            v = (img / img.max()) ** n
            sections.append((f"{n}-photon excitation, {name} plane", Svg(to_svg(Figure(
                f"{n}P relative excitation, {name}", "x (um)", label, equal=True, height=330.0,
                image={"z": v.tolist(), "x0": float(a[0]), "x1": float(a[-1]), "y0": -half, "y1": half, "lo": 0.0,
                       "hi": 1.0, "stops": SEQUENTIAL, "label": "I^n"})))))
    for pol in ("x", "circular", "radial"):
        sections.append((f"Full widths at half maximum, {pol} polarisation", focal_widths(pupil(pol), n=161)))
    sweep = aberration_sweep()
    c = sweep["coefficient_rad"]
    sections.append(("Signal loss from spherical aberration", Svg(to_svg(Figure(
        "Relative signal at the geometric focus", "primary spherical aberration (rad RMS)", "relative signal",
        series=[{"name": f"{n}P", "x": c, "y": sweep[f"{n}P"]} for n in (1, 2, 3)])))))
    path = out_dir / "REPORT.html"
    path.write_text(render("ThreePhotonSim demonstration", sections,
                           assumptions=["Synthetic objective and beam; no real instrument is described."],
                           validity=["ideal aplanatic objective", "homogeneous medium, no scattering",
                                     "signal proportional to I^n, no saturation"],
                           reproducibility={"command": "python -m threephotonsim demo", "package_version": __version__}),
                    encoding="utf-8", newline="\n")
    return path
