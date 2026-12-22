"""Shared look of the figures and animations (the same file in all four repositories).  Needs matplotlib, which brings Pillow."""
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE, PANEL, INK, MUTED, LINE = "#0f1820", "#16222c", "#f2f5f7", "#a3afb9", "#33434f"
SERIES = ("#338ced", "#e76624", "#00a888")
GOOD, BAD = "#0aac23", "#eb6263"
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#6aabf1", "#1b64be", "#2b3740", "#b9483f", "#f7a59d"])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.facecolor": PANEL, "axes.edgecolor": LINE, "axes.labelcolor": MUTED, "axes.titlecolor": INK, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.labelsize": 9.5, "grid.color": LINE, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "legend.fontsize": 9, "lines.linewidth": 2})


def glow(accent):
    """Sequential map in one hue: the surface at zero, almost white at one."""
    return LinearSegmentedColormap.from_list("glow", ["#0b1218", accent, "#ffffff"])


def figure(height, title, subtitle, accent, width=10.0):
    """Figure with the title block that all four repositories share; only the accent differs."""
    fig = plt.figure(figsize=(width, height))
    top = 1 - 0.16 / height
    fig.add_artist(plt.Rectangle((0.02, top - 0.52 / height), 0.005, 0.52 / height, color=accent, transform=fig.transFigure))
    fig.text(0.034, top, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.034, top - 0.34 / height, subtitle, fontsize=10, color=MUTED, va="top")
    return fig


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, metadata={"Software": None})
    plt.close(fig)
    print(path.name, path.stat().st_size)


def pixels(fig):
    """One frame of an animation: the figure as an RGB image."""
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return image


def animate(frames, seconds, path, colors=256):
    """Animated PNG that repeats.  ``frames`` are RGB images of one size; they share one palette, so that nothing flickers.  With
    ``colors=None`` they keep full colour, which smooth maps need."""
    if colors:
        pick = [frames[i] for i in sorted({round(k * (len(frames) - 1) / 7) for k in range(8)})]
        seen, count = np.unique(np.concatenate([np.asarray(f).reshape(-1, 3) for f in pick]), axis=0, return_counts=True)
        common = seen[np.argsort(-count)[:colors // 2]]                       # frequent colours stay exact, the rest shares what is left
        rest = Image.fromarray(seen[None]).quantize(colors - len(common), method=Image.Quantize.MEDIANCUT).getpalette()[:3 * (colors - len(common))]
        palette = Image.new("P", (1, 1))
        palette.putpalette(common.ravel().tolist() + rest)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, format="PNG", save_all=True, append_images=frames[1:], duration=[round(1000 * s) for s in seconds], loop=0, optimize=True)
    print(path.name, path.stat().st_size, f"{len(frames)} frames, {sum(seconds):.1f} s")
