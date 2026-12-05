"""
Poster section 3 - modal cut-off (b versus V)
Group J - Optical Communications project. Draft by Haiyi Li, 5 Dec 2026.
Run: python make_fig3_cutoff.py   (needs numpy, scipy, matplotlib; uses academic_style if found)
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
# Poster section 3: b-V diagram showing where each LP mode is cut off
# ---------------------------------------------------------------
Vs = np.linspace(0.05, 7.2, 700)
modes = [("LP01",0,1),("LP11",1,1),("LP21",2,1),("LP02",0,2),("LP31",3,1),("LP12",1,2),("LP41",4,1)]
fig, ax = plt.subplots(figsize=(5.0, 3.4))
for name, l, j in modes:
    # b = 1 - (pa/V)^2, or NaN below the mode's cut-off
    b = [(lambda r: 1 - (r[j-1]/V)**2 if len(r) >= j else np.nan)(roots_LP(l, V)) for V in Vs]
    guided = name != "LP41"                   # LP41 is not guided at 1050 nm
    ax.plot(Vs, b, color=FOCAL if name == "LP11" else (BLUE if guided else GREY),
            lw=3.2 if name == "LP11" else 2.0, ls="-" if guided else "--")
ax.axvspan(0, jn_zeros(0, 1)[0], color="0.9", lw=0)        # single-mode region V < 2.405
ax.text(1.2, 0.9, "SM", ha="center", va="top", color="0.35")
ax.axvline(V0, color="k", ls=":", lw=1.6)                    # our fibre at 1050 nm
ax.text(V0, 1.04, "1050 nm", ha="center", va="bottom")
# name each curve at its right end (LP21 and LP02 share one label: their curves run close together)
ends = [("LP$_{01}$", 0.92, BLUE), ("LP$_{11}$", 0.79, FOCAL), ("LP$_{21}$, LP$_{02}$", 0.59, BLUE),
        ("LP$_{31}$", 0.42, BLUE), ("LP$_{12}$", 0.29, BLUE), ("LP$_{41}$", 0.15, GREY)]
for txt, yv, col in ends:
    ax.text(7.35, yv, txt, va="center", color=col)
ax.set(xlim=(0, 7.2), ylim=(0, 1.0), xlabel=r"$V$", ylabel=r"$b$")
ax.set_xticks([2, 4, 6]); ax.set_yticks([0, 0.5, 1])
# cut-off wavelengths for this fibre: lam_c = 2 pi a NA / V_c
for name, Vc in [("LP11", jn_zeros(0,1)[0]), ("LP21/LP02", jn_zeros(1,1)[0]), ("LP31", jn_zeros(2,1)[0]),
                 ("LP12", jn_zeros(0,2)[1]), ("LP41", jn_zeros(3,1)[0])]:
    print(f"{name}: V_c = {Vc:.3f}, cut-off wavelength = {2*np.pi*a*NA/Vc*1e9:.0f} nm")
fig.savefig(HERE / "Fig3_b_vs_V_mode_cutoff.png")
print("saved Fig3_b_vs_V_mode_cutoff.png")
