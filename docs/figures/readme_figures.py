"""Figures of the README, calculated with the installed package.   python docs/figures/readme_figures.py   (needs matplotlib)"""
import warnings
from pathlib import Path

import numpy as np
from opticalagent_core.zernike import phase_map
from style import INK, MUTED, SERIES, figure, glow, save
from threephotonsim.sampling import SamplingWarning
from threephotonsim.vectorial import Pupil, field, focal_widths, intensity, psf_plane, sampling_for

OUT = Path(__file__).resolve().parents[1] / "images"
ACCENT = "#8f6bf2"
SETUP = dict(NA=0.95, n_medium=1.333, wavelength_nm=1700.0, fill=1.0)


def peak(**change):
    return float(intensity(field(Pupil(**(SETUP | change)), 0, 0, 0))[0])


def image(ax, a, b, v, title, note):
    ax.imshow(v, origin="lower", extent=(a[0], a[-1], b[0], b[-1]), cmap=glow(ACCENT), vmin=0, vmax=1, interpolation="bilinear")
    ax.set_title(title)
    ax.text(0.04, 0.03, note, transform=ax.transAxes, fontsize=9, color=INK, va="bottom")
    ax.set_xlabel("x (µm)")


def hero():
    fig = figure(5.4, "Three-photon focus of a high-NA objective",
                 "Vectorial Debye-Wolf calculation, NA 0.95 in water, 1700 nm, x-polarised Gaussian beam filling the pupil", ACCENT)
    grid = fig.add_gridspec(1, 4, left=0.06, right=0.975, top=0.79, bottom=0.115, wspace=0.32, width_ratios=[1, 1, 1, 2.1])
    a, b, i, _ = psf_plane(Pupil(**SETUP), "xz", 1.5, 201, axial_half_um=4.0)
    widths = focal_widths(Pupil(**SETUP))
    for k, name in enumerate(("One photon", "Two photons", "Three photons")):
        w = widths[f"{k + 1}P"]
        ax = fig.add_subplot(grid[k])
        image(ax, a, b, (i / i.max()) ** (k + 1), name, f"FWHM\nx {w['fwhm_x_um']:.2f} µm\nz {w['fwhm_z_um']:.2f} µm")
        ax.set_xticks([-1, 0, 1])
        if k == 0:
            ax.set_ylabel("z along the axis (µm)")
        else:
            ax.set_yticklabels([])
    ax = fig.add_subplot(grid[3])
    c = np.linspace(0, 1, 41)
    p = np.array([peak(phase=lambda r, t, c=v: phase_map({11: c}, r, t)) for v in c])
    p /= p[0]
    for n, color in zip((1, 2, 3), SERIES):
        ax.plot(c, p ** n, color=color)
        ax.annotate(f"{n}P", (c[30], p[30] ** n), xytext=(4, 4), textcoords="offset points", color=INK)
    ax.set(title="Signal left with spherical aberration", xlabel="primary spherical aberration (rad RMS)", xlim=(0, 1), ylim=(0, 1.03))
    ax.set_ylabel("signal at the geometric focus, relative")
    ax.grid()
    save(fig, OUT / "hero.png")


def pupil():
    fig = figure(5.9, "Polarisation and pupil fill", "Same objective and wavelength. Top: focal-plane intensity, each map scaled to its own maximum. "
                 "Bottom: Gaussian beam, x-polarised", ACCENT)
    top = fig.add_gridspec(1, 4, left=0.065, right=0.975, top=0.82, bottom=0.50, wspace=0.22)
    for k, (pol, name) in enumerate((("x", "Linear, along x"), ("circular", "Circular"), ("radial", "Radial"), ("azimuthal", "Azimuthal"))):
        a, b, i, parts = psf_plane(Pupil(**SETUP, polarization=pol), "xy", 1.5, 161)
        ax = fig.add_subplot(top[k])
        image(ax, a, b, i / i.max(), name, f"axial part: {parts['z'].sum() / i.sum():.0%}")
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        if k == 0:
            ax.set_ylabel("y (µm)")
    low = fig.add_gridspec(1, 2, left=0.065, right=0.975, top=0.37, bottom=0.095, wspace=0.18)
    fill = np.linspace(0.4, 1.6, 49)
    signal = np.array([peak(fill=f) for f in fill]) ** 3
    ax = fig.add_subplot(low[0])
    ax.plot(fill, signal / signal.max(), color=SERIES[0])
    k = int(signal.argmax())
    ax.plot(fill[k], 1, "o", color=INK, ms=7)
    ax.annotate(f"maximum near {fill[k]:.2f}", (fill[k], 1), xytext=(8, 4), textcoords="offset points")
    ax.set(title="Three-photon signal at the focus, fixed incident power", ylim=(0, 1.2), xlabel="beam radius / pupil radius", ylabel="relative signal")
    ax.grid()
    ax = fig.add_subplot(low[1])
    z = [focal_widths(Pupil(**(SETUP | {"fill": f})), orders=(3,))["3P"]["fwhm_z_um"] for f in fill]
    ax.plot(fill, z, color=SERIES[1])
    ax.set(title="Three-photon axial width", xlabel="beam radius / pupil radius", ylabel="FWHM along z (µm)", ylim=(0, None))
    ax.grid()
    save(fig, OUT / "pupil.png")


def sampling():
    fig = figure(4.6, "Accuracy far from the focus", "NA 0.95 in air, 1030 nm, x-polarised Gaussian beam. Intensity relative to the peak, logarithmic", ACCENT)
    maps = fig.add_gridspec(1, 3, left=0.06, right=0.60, top=0.79, bottom=0.12, wspace=0.12, width_ratios=[1, 1, 0.05])
    curves = fig.add_gridspec(1, 1, left=0.715, right=0.975, top=0.79, bottom=0.12)
    k = dict(NA=0.95, n_medium=1.0, wavelength_nm=1030.0, fill=1.0)
    exact, half = Pupil(**k), 12.0
    a, b, i, _, s = psf_plane(exact, "xy", half, 301, report=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SamplingWarning)
        fixed = psf_plane(Pupil(**k, sampling="fixed"), "xy", half, 301)[2]
        for j, (v, name, note) in enumerate(((fixed, "64 x 64 nodes (0.9.0)", "false light outside"), (i, f"{s.nr} x {s.nphi} nodes (now)", "correct"))):
            ax = fig.add_subplot(maps[j])
            m = ax.imshow(np.log10(np.maximum(v / i.max(), 1e-8)), origin="lower", extent=(-half, half, -half, half), cmap=glow(ACCENT), vmin=-7, vmax=0)
            ax.set(title=name, xlabel="x (µm)", xticks=[-10, 0, 10], yticks=[-10, 0, 10])
            ax.text(0.04, 0.03, note, transform=ax.transAxes, fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel("y (µm)")
            else:
                ax.set_yticklabels([])
        box = ax.get_position()
        bar = fig.colorbar(m, cax=fig.add_axes([box.x1 + 0.012, box.y0, 0.011, box.height]), ticks=[-6, -4, -2, 0])
        bar.ax.set_yticklabels(["$10^{-6}$", "$10^{-4}$", "$10^{-2}$", "1"])
        ax = fig.add_subplot(curves[0])
        r, t = np.linspace(0.5, 24, 95), 0.2 + 2.4 * np.arange(12)
        true = [field(exact, q * np.cos(t), q * np.sin(t), 0) for q in r]
        top = np.sqrt(i.max())
        for n, color in zip((40, 64, 96), SERIES):
            e = [np.abs(field(Pupil(**k, nr=n, nphi=n, sampling="fixed"), q * np.cos(t), q * np.sin(t), 0) - f).max() / top for q, f in zip(r, true)]
            ax.semilogy(r, np.maximum(e, 1e-16), color=color)
            ax.text({40: 4.5, 64: 7.5, 96: 12.7}[n], 10 ** {40: -7.8, 64: -9.8, 96: -11.8}[n], f"{n}", color=color, fontsize=11, fontweight="bold")
    e = [sampling_for(exact, q, 0, 0) for q in r]
    ax.semilogy(r, [q.field_error / top for q in e], color=INK, lw=1.4, ls=(0, (4, 3)))
    ax.text(23.5, 1e-13, "adaptive (estimate)", ha="right", va="bottom", fontsize=9)
    ax.text(0.3, 3, "fixed nodes: 40, 64, 96", fontsize=9, color=MUTED, va="center")
    ax.set(title="Error of the field / peak field", xlabel="distance from the axis (µm)", ylim=(1e-16, 30), xlim=(0, 24))
    ax.grid()
    save(fig, OUT / "sampling.png")


if __name__ == "__main__":
    hero()
    pupil()
    sampling()
