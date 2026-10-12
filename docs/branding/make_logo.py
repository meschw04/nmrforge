"""The nmrforge logo: HSQC-style contours whose cross-peaks trace "nf".

Drawn without axes on a transparent background, so it can sit on any page,
slide or figure. Writes vector files (SVG, PDF) and PNGs at several sizes.

    python docs/branding/make_logo.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / "logo"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def stroke(a, b, n):
    return [(a[0] + (b[0] - a[0]) * k / (n - 1), a[1] + (b[1] - a[1]) * k / (n - 1)) for k in range(n)]


def letters():
    arch = [(2.85 + 1.15 * np.cos(th), 5.6 + 1.0 * np.sin(th)) for th in np.linspace(np.pi, 0, 7)]
    n_pts = stroke((1.7, 1.8), (1.7, 6.6), 7) + arch + stroke((4.0, 5.6), (4.0, 1.8), 6)
    hook = [(7.2 + 0.9 * np.cos(th), 7.0 + 0.9 * np.sin(th)) for th in np.linspace(np.pi, 0.25 * np.pi, 5)]
    f_pts = stroke((6.3, 1.8), (6.3, 7.0), 8) + hook + stroke((5.4, 5.3), (7.6, 5.3), 4)
    return n_pts, f_pts


def draw(ax, filled=False):
    """Contour lines for the full-size mark; solid filled contours for icons,
    where thin lines would vanish."""
    x, y = np.meshgrid(np.linspace(0.6, 8.8, 700), np.linspace(1.0, 8.6, 650))
    for pts, col in zip(letters(), (BLUE, ORANGE), strict=True):
        z = sum(np.exp(-((x - a) ** 2 + (y - b) ** 2) / 0.07) for a, b in pts)
        if filled:
            ax.contourf(x, y, z, levels=[0.3, z.max() + 1], colors=col)
        else:
            ax.contour(x, y, z, levels=[0.3, 0.7], colors=col, linewidths=[2.0, 3.0])
    ax.set_xlim(0.7, 8.7)
    ax.set_ylim(1.1, 8.5)
    ax.set_aspect("equal")
    ax.set_axis_off()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, inches in (("nmrforge_logo", 5.0), ("nmrforge_logo_small", 1.0)):
        fig = plt.figure(figsize=(inches, inches * 7.4 / 8.0))
        ax = fig.add_axes([0, 0, 1, 1])
        draw(ax, filled=name != "nmrforge_logo")
        if name == "nmrforge_logo":
            for ext in ("svg", "pdf"):
                fig.savefig(OUT / f"{name}.{ext}", transparent=True)
            for px in (2048, 1024, 512, 256):
                fig.savefig(OUT / f"nmrforge_logo_{px}.png", transparent=True, dpi=px / inches)
            # a filled version, for placements too small for the contour lines
            fig2 = plt.figure(figsize=(inches, inches * 7.4 / 8.0))
            draw(fig2.add_axes([0, 0, 1, 1]), filled=True)
            fig2.savefig(OUT / "nmrforge_logo_filled_1024.png", transparent=True, dpi=1024 / inches)
            fig2.savefig(OUT / "nmrforge_logo_filled.svg", transparent=True)
            plt.close(fig2)
        else:
            for px in (64, 32):
                fig.savefig(OUT / f"nmrforge_favicon_{px}.png", transparent=True, dpi=px / inches)
        plt.close(fig)
    print(f"written to {OUT}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
