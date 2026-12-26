"""Typed engine of this package (inputs with units and defaults, plain-data outputs)."""
from __future__ import annotations

from opticalagent_core.registry import EngineSpec, optional, required
from opticalagent_core.runs import InputError
from opticalagent_core.zernike import phase_map

from .sampling import MAX_NODES, TOLERANCE, SamplingError
from .vectorial import Pupil, focal_widths, paraxial_reference, sampling_for


def _pupil(x: dict, **sampling) -> Pupil:
    ab = {int(k): float(v) for k, v in (x.get("aberration_rad") or {}).items()}
    phase = (lambda r, p: phase_map(ab, r, p)) if ab else None
    return Pupil(x["NA"], x["n_medium"], x["wavelength_nm"], fill=x["pupil_fill"], polarization=x["polarization"], phase=phase, **sampling)


def run_focus(x: dict) -> dict:
    """``quadrature`` is the smallest number of radial and angular nodes; more are used where the accuracy needs them."""
    try:
        out = focal_widths(_pupil(x, nr=x["quadrature"], nphi=x["quadrature"]), orders=tuple(x["orders"]))
    except SamplingError as e:
        raise InputError(str(e)) from e
    out["uniform_scalar_reference"] = paraxial_reference(x["NA"], x["wavelength_nm"], x["n_medium"])
    return out


VECTOR_FOCUS = EngineSpec("vector_focus", "Vectorial focus (Richards-Wolf) and n-photon PSF widths", run_focus,
            {"wavelength_nm": required("nm"), "NA": required(""), "n_medium": optional("", 1.333),
             "pupil_fill": optional("", 1.0), "polarization": optional("", "x"), "orders": optional("", [1, 2, 3]),
             "aberration_rad": optional("rad", {}), "quadrature": optional("", 64)},
            ("1P/2P/3P FWHM", "peak intensity"), ("ideal aplanatic objective", "homogeneous medium"),
            ("numpy",), "s", references=("Richards and Wolf, Proc. R. Soc. A 253, 358 (1959)",))


def run_sampling(x: dict) -> dict:
    """Node counts and error estimate for a region around the focus."""
    try:
        p = _pupil(x, tolerance=x["tolerance"], max_nodes=x["max_nodes"])
        return sampling_for(p, x["radius_um"], 0.0, [-x["axial_um"], x["axial_um"]]).as_dict()
    except ValueError as e:
        raise InputError(str(e)) from e


FOCUS_SAMPLING = EngineSpec("focus_sampling", "Quadrature nodes and numerical error for a region around the focus", run_sampling,
            {"wavelength_nm": required("nm"), "NA": required(""), "radius_um": required("um"), "axial_um": optional("um", 0.0),
             "n_medium": optional("", 1.333), "pupil_fill": optional("", 1.0), "polarization": optional("", "x"),
             "aberration_rad": optional("rad", {}), "tolerance": optional("", TOLERANCE), "max_nodes": optional("", MAX_NODES)},
            ("radial and angular nodes", "estimated field error"), ("numerical error only, not the error of the physical model",),
            ("numpy",), "s")


ENGINES = (VECTOR_FOCUS, FOCUS_SAMPLING)
