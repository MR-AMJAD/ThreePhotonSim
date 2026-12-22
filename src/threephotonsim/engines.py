"""Typed engine of this package (inputs with units and defaults, plain-data outputs)."""
from __future__ import annotations

from opticalagent_core.registry import EngineSpec, optional, required
from opticalagent_core.zernike import phase_map

from .vectorial import Pupil, focal_widths, paraxial_reference


def run_focus(x: dict) -> dict:
    ab = {int(k): float(v) for k, v in (x.get("aberration_rad") or {}).items()}
    phase = (lambda r, p: phase_map(ab, r, p)) if ab else None
    p = Pupil(x["NA"], x["n_medium"], x["wavelength_nm"], fill=x["pupil_fill"], polarization=x["polarization"],
              phase=phase, nr=x["quadrature"], nphi=x["quadrature"])
    out = focal_widths(p, orders=tuple(x["orders"]))
    out["uniform_scalar_reference"] = paraxial_reference(x["NA"], x["wavelength_nm"], x["n_medium"])
    return out


VECTOR_FOCUS = EngineSpec("vector_focus", "Vectorial focus (Richards-Wolf) and n-photon PSF widths", run_focus,
            {"wavelength_nm": required("nm"), "NA": required(""), "n_medium": optional("", 1.333),
             "pupil_fill": optional("", 1.0), "polarization": optional("", "x"), "orders": optional("", [1, 2, 3]),
             "aberration_rad": optional("rad", {}), "quadrature": optional("", 64)},
            ("1P/2P/3P FWHM", "peak intensity"), ("ideal aplanatic objective", "homogeneous medium"),
            ("numpy",), "s", references=("Richards and Wolf, Proc. R. Soc. A 253, 358 (1959)",))


ENGINES = (VECTOR_FOCUS,)
