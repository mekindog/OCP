"""
Poster section 1 - refractive-index profile of the fibre
Group J - Optical Communications project. Draft by Haiyi Li, 5 Dec 2026.
Run: python make_fig1_index_profile.py   (needs numpy, scipy, matplotlib; uses academic_style if found)
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import jv, kv, jn_zeros
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------
# Group plotting style: look for the academic_style folder in the
# parent folders (repository root). Fall back to plain matplotlib.
# ---------------------------------------------------------------
for parent in HERE.parents:
    if (parent / "academic_style").is_dir():
        sys.path.insert(0, str(parent))
        break
try:
    import academic_style as acs
    acs.use("report")                       # Computer Modern serif, as in the other poster figures
    BLUE, FOCAL, GREY = acs.COLORS["blue"], acs.COLORS["vermillion"], acs.COLORS["grey"]
except ModuleNotFoundError:
    print("academic_style not found: using default matplotlib style")
    BLUE, FOCAL, GREY = "#0072B2", "#D55E00", "#7F7F7F"

# Poster sizes: text is at least 24 pt when the figure is printed at its own size
plt.rcParams.update({"font.size": 26, "axes.labelsize": 26, "xtick.labelsize": 24,
                     "ytick.labelsize": 24, "legend.fontsize": 24, "lines.linewidth": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight",
                     "xtick.top": False, "ytick.right": False})   # ticks only on the drawn axes

# ---------------------------------------------------------------
# Fibre parameters for Group J (SI units)
# ---------------------------------------------------------------
n1, n2 = 1.52, 1.51          # core and cladding refractive indices
a = 5.5e-6                   # core radius (m)
lam0 = 1050e-9               # operating wavelength (m)
c = 299792458.0              # speed of light (m/s)
NA = np.sqrt(n1**2 - n2**2)  # numerical aperture

def V_of(lam):
    # Normalised frequency V = (2 pi / lam) * a * NA
    return 2*np.pi/lam * a * NA

V0 = V_of(lam0)              # V at 1050 nm (5.729)

# ---------------------------------------------------------------
# Poster section 1: step-index refractive-index profile
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.6, 3.3))
r = np.array([-20, -5.5, -5.5, 5.5, 5.5, 20])          # radial position (um)
n = np.array([n2, n2, n1, n1, n2, n2])                  # step profile
ax.plot(r, n, color="k")
ax.fill_between([-5.5, 5.5], n2, n1, color=BLUE, alpha=0.18, lw=0)   # shade the core
for xe in (-5.5, 5.5):                                   # guides down to the 2a arrow
    ax.plot([xe, xe], [1.5062, n2], color="0.5", lw=1, ls="--")
ax.annotate("", xy=(-5.5, 1.5068), xytext=(5.5, 1.5068), arrowprops=dict(arrowstyle="<->", lw=2))
ax.text(0, 1.5048, r"$2a = 11\,\mu$m", ha="center", va="top")
ax.text(0, 1.5207, r"$n_1$", ha="center", va="bottom")
ax.text(13, 1.5108, r"$n_2$", ha="center", va="bottom")
ax.set(xlim=(-20, 20), ylim=(1.501, 1.5255), xlabel=r"$r$ ($\mu$m)", ylabel=r"$n$")
ax.set_xticks([-15, 0, 15]); ax.set_yticks([1.51, 1.52])
fig.savefig(HERE / "Fig1_refractive_index_profile.png")
print("saved Fig1_refractive_index_profile.png")
