"""
Poster section 5 - waveguide dispersion of LP01 and LP11
Group J - Optical Communications project. Draft by Haiyi Li, 5 Dec 2026.
Run: python make_fig5_waveguide_dispersion.py   (needs numpy, scipy, matplotlib; uses academic_style if found)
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
# Poster section 5: waveguide dispersion of LP01 and LP11 (Lecture 6)
# ---------------------------------------------------------------
def Dw(lam, l, j, h=5e-9):
    # D_w = -(lam/c) d2n_eff/dlam2, central differences; n1, n2 fixed.
    # Result converted from s/m^2 to ps/(nm km) (factor 1e6).
    d2 = (neff(lam+h, l, j) - 2*neff(lam, l, j) + neff(lam-h, l, j)) / h**2
    return -lam/c * d2 * 1e6

L = np.linspace(950e-9, 1800e-9, 120)
D01 = np.array([Dw(x, 0, 1) for x in L])
D11 = np.array([Dw(x, 1, 1) for x in L])
zero = brentq(lambda x: Dw(x, 1, 1), 1300e-9, 1700e-9)      # where LP11's D_w crosses zero
print(f"D_w(LP11, 1050 nm) = {Dw(lam0, 1, 1):.2f} ps/(nm km); D_w(LP01) = {Dw(lam0, 0, 1):.2f}; zero at {zero*1e9:.0f} nm")

fig, ax = plt.subplots(figsize=(7.0, 4.3))
ax.axvspan(1260, 1360, color="0.9", lw=0); ax.axvspan(1530, 1565, color="0.9", lw=0)   # telecom O- and C-bands
ax.text(1310, -9.3, "O-band", ha="center", color="0.35")
ax.text(1548, -9.3, "C-band", ha="center", color="0.35")
ax.axhline(0, color="k", lw=0.8); ax.axvline(1050, color="k", ls=":", lw=1.6)
ax.plot(L*1e9, D01, color=BLUE)
ax.plot(L*1e9, D11, color=FOCAL, lw=3.2)
ax.plot(1050, Dw(lam0, 1, 1), "o", color=FOCAL, ms=10)
ax.text(1075, 7.6, "+7.07", color=FOCAL, va="bottom")
ax.text(1800, D01[-1] + 0.6, r"LP$_{01}$", ha="right", va="bottom", color=BLUE)
ax.text(1640, -6.3, r"LP$_{11}$", ha="right", va="center", color=FOCAL)
ax.set(xlim=(950, 1800), ylim=(-11, 11), xlabel=r"$\lambda$ (nm)",
       ylabel=r"$D_w$ (ps nm$^{-1}$ km$^{-1}$)")
ax.set_xticks([1050, 1310, 1550, 1800])
fig.savefig(HERE / "Fig5_waveguide_dispersion_LP01_LP11.png")
print("saved Fig5_waveguide_dispersion_LP01_LP11.png")
