"""
Poster section 2 - effective indices of the guided LP modes at 1050 nm
Group J - Optical Communications project. Draft by Haiyi Li, 5 Dec 2026.
Run: python make_fig2_mode_neff.py   (needs numpy, scipy, matplotlib; uses academic_style if found)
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

def roots_LP(l, V):
    # All solutions pa of the LP characteristic equation (Lecture 3, p.13)
    #   J_l(pa) / [pa J_{l+1}(pa)] = K_l(qa) / [qa K_{l+1}(qa)],  qa = sqrt(V^2 - pa^2)
    # Each root lies between a cut-off (0 or a zero of J_{l-1}) and the next zero of J_l,
    # so each interval holds one root; Brent's method then refines it.
    f = lambda u: (jv(l, u)/(u*jv(l+1, u))
                   - kv(l, np.sqrt(V*V - u*u))/(np.sqrt(V*V - u*u)*kv(l+1, np.sqrt(V*V - u*u))))
    lower = np.concatenate(([0.0], jn_zeros(1, 9))) if l == 0 else jn_zeros(l-1, 10)
    out = []
    for lo, hi in zip(lower, jn_zeros(l, 10)):
        if lo >= V:                              # this and later modes are cut off
            break
        left, right = lo + 1e-9, min(hi, V) - 1e-9
        if left < right and f(left)*f(right) < 0:   # only solve if the sides cross
            out.append(brentq(f, left, right, xtol=1e-14))
    return out

def neff(lam, l, j):
    # Effective index of LP_lj at wavelength lam: n_eff^2 = n1^2 - (pa * lam / (2 pi a))^2
    u = roots_LP(l, V_of(lam))[j-1]
    return np.sqrt(n1**2 - (u*lam/(2*np.pi*a))**2)

# ---------------------------------------------------------------
# Poster section 2: effective index of every guided LP mode at 1050 nm
# ---------------------------------------------------------------
modes = []                                    # (name, n_eff)
for l in range(10):
    roots = roots_LP(l, V0)
    if not roots:                             # no modes for this l, so none for higher l
        break
    for j in range(1, len(roots) + 1):
        modes.append((f"LP{l}{j}", neff(lam0, l, j)))
modes.sort(key=lambda m: m[1])                # lowest n_eff at the bottom
for name, ne in modes[::-1]:
    print(f"{name}: n_eff = {ne:.6f}")

fig, ax = plt.subplots(figsize=(5.4, 3.4))
y = np.arange(len(modes))
cols = [FOCAL if m == "LP11" else BLUE for m, _ in modes]    # highlight the chosen mode
ax.hlines(y, n2, [ne for _, ne in modes], color="0.75", lw=2.5)
ax.scatter([ne for _, ne in modes], y, s=170, color=cols, zorder=3)
ax.set_yticks(y, [rf"LP$_{{{m[2:]}}}$" for m, _ in modes])
ax.axvline(n2, color="k", lw=1.2, ls=":"); ax.axvline(n1, color="k", lw=1.2, ls=":")
ax.set_xticks([1.51, 1.515, 1.52], [r"$n_2$", "1.515", r"$n_1$"])
ax.set(xlim=(1.5094, 1.5206), ylim=(-0.6, len(modes) - 0.4), xlabel=r"$n_\mathrm{eff}$")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", which="both", length=0)
fig.savefig(HERE / "Fig2_LP_mode_effective_index.png")
print("saved Fig2_LP_mode_effective_index.png")
