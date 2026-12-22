"""Animation for docs/DEMONSTRATION.md, calculated with the installed package.   python docs/figures/animation.py   (needs matplotlib)

The three-photon focus while primary spherical aberration grows.  All frames share one intensity scale.
"""
import numpy as np
from opticalagent_core.zernike import phase_map
from readme_figures import ACCENT, OUT, SETUP
from style import INK, MUTED, SERIES, animate, figure, glow, pixels
from threephotonsim.vectorial import Pupil, field, focal_widths, intensity, psf_plane

AMOUNTS = np.linspace(0, 1, 21)


def state(rms):
    p = Pupil(**SETUP, phase=lambda r, t: phase_map({11: rms}, r, t))
    a, b, i, _ = psf_plane(p, "xz", 1.5, 151, axial_half_um=6.0)
    z = np.linspace(-6, 6, 601)
    return dict(rms=rms, a=a, b=b, map=i ** 3, z=z, axis=intensity(field(p, 0, 0, z)) ** 3, centre=float(intensity(field(p, 0, 0, 0))[0]) ** 3)


def frame(states, k):
    s, top = states[k], states[0]["centre"]
    fig = figure(4.9, "Spherical aberration takes the three-photon signal away",
                 "Vectorial calculation, NA 0.95 in water, 1700 nm. The brightness scale is the same in every frame", ACCENT)
    grid = fig.add_gridspec(1, 3, left=0.065, right=0.975, top=0.79, bottom=0.12, wspace=0.30, width_ratios=[0.8, 1.2, 1.5])
    ax = fig.add_subplot(grid[0])
    ax.imshow((s["map"] / top) ** 0.5, origin="lower", extent=(s["a"][0], s["a"][-1], s["b"][0], s["b"][-1]), cmap=glow(ACCENT), vmin=0, vmax=1,
              interpolation="bilinear", aspect="auto")
    ax.set(title="Excitation (square root)", xlabel="x (µm)", ylabel="z along the axis (µm)", xticks=[-1, 0, 1])
    ax = fig.add_subplot(grid[1])
    ax.plot(states[0]["axis"] / top, states[0]["z"], color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.plot(s["axis"] / top, s["z"], color=SERIES[0])
    ax.set(title="On the axis", xlabel="excitation, relative", xlim=(0, 1.05), ylim=(-6, 6))
    ax.grid()
    ax.text(0.97, 0.04, "dashed: no aberration", transform=ax.transAxes, ha="right", fontsize=9, color=MUTED)
    ax = fig.add_subplot(grid[2])
    x = [q["rms"] for q in states]
    for key, value, color in (("at the planned focus", lambda q: q["centre"], SERIES[0]), ("at the best refocus", lambda q: q["axis"].max(), SERIES[1])):
        y = [value(q) / top for q in states]
        ax.plot(x, y, color=color, alpha=0.35, lw=1.5)
        ax.plot(x[:k + 1], y[:k + 1], color=color, label=key)
        ax.plot(x[k], y[k], "o", color=INK, ms=6)
    ax.set(title="Peak excitation left", xlabel="primary spherical aberration (rad RMS)", xlim=(0, 1), ylim=(0, 1.05))
    ax.grid()
    ax.legend(loc="lower left")
    ax.text(0.97, 0.95, f"{s['rms']:.2f} rad\n{s['centre'] / top:.0%} left", transform=ax.transAxes, ha="right", va="top", fontsize=13, fontweight="bold", linespacing=1.4)
    return pixels(fig)


if __name__ == "__main__":
    states = [state(c) for c in AMOUNTS]
    for q in (states[0], states[10], states[-1]):
        print(f"{q['rms']:.2f} rad: planned focus {q['centre'] / states[0]['centre']:.3f}, best refocus {q['axis'].max() / states[0]['centre']:.3f} at z = {q['z'][q['axis'].argmax()]:+.2f} um")
    animate([frame(states, k) for k in range(len(states))], [1.5] + [0.22] * (len(states) - 2) + [2.5], OUT / "aberration_sweep.png", colors=None)
