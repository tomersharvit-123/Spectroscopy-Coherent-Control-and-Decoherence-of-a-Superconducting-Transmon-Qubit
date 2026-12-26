"""
Figures of the 1-2 spectroscopy part of the paper.
Reads the data of section 5 (folder ../SECTION5) and saves fig_f12_wide.pdf and fig_f12_fit.pdf here.
The fit is the same one as in PART 2 of section5.ipynb. The numbers of the table are printed.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import chi2

here = Path(__file__).resolve().parent
section5 = here.parent / "SECTION5"

# the figures are as wide as one column (3.4 inch), so the fonts keep their size in the paper
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "mathtext.fontset": "stixsans", "font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})


def show(name, value, err, unit=""):
    # two significant digits in the error, and the value to the same decimal place
    digits = max(0, 1 - int(np.floor(np.log10(err))))
    print(f"   {name} = {value:.{digits}f} +- {err:.{digits}f} {unit}")


def read_scan(name, sheet):
    # frequency in MHz, signal in 1e-5 a.u.
    scan = pd.read_excel(section5 / name, sheet_name=sheet)
    return [scan["freq_Hz"].to_numpy() / 1e6] + [scan[k].to_numpy() * 1e5 for k in ["I", "Q", "I_err", "Q_err"]]


# ---------- figure 1: wide scan, only to find the line, no fit ----------
wide = sorted(section5.glob("f12_wide_scan_*.xlsx"))[-1].name
fig, ax = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(3.4, 3.2), layout="constrained")
for a, sheet, text in zip(ax, ("two_pi", "one_pi", "no_pi"), ("two π pulses", "one π pulse", "no π pulses")):
    f, I, Q, I_err, Q_err = read_scan(wide, sheet)
    gap = np.argmax(np.diff(f)) + 1                       # nothing is measured near the LO, so the line is cut there
    a.plot(np.insert(f, gap, np.nan) / 1e3, np.insert(Q, gap, np.nan), "-", lw=0.7, color="tab:blue")
    a.text(0.02, 0.07, text, transform=a.transAxes)
    a.set_ylabel("Q [$10^{-5}$ a.u.]")
    if sheet != "no_pi":
        for letter, low, high in (("A", 4570, 4600), ("B", 4811, 4825)):
            near = np.flatnonzero((f > low) & (f < high))
            top = near[np.argmin(Q[near])]
            print(f"{text}, line {letter}: lowest point at {f[top]/1e3:.4f} GHz, Q = {Q[top]:.1f} (1e-5 a.u.)")
            a.annotate(letter, (f[top] / 1e3, Q[top]), xytext=(0, -3), textcoords="offset points", ha="center", va="top")
ax[0].set(ylim=(-62, -28), yticks=(-55, -45, -35))
ax[0].set_title("1-2 spectroscopy, wide scan")
ax[2].set_xlabel("Scan frequency [GHz]")
fig.savefig(here / "fig_f12_wide.pdf")


# ---------- figure 2: fit of the fine scan ----------
def line(f, f0, width, BI, BQ, AI, AQ):
    # one Lorentzian for I and Q, each with its own height and background
    L = 1 / (1 + (2 * (f - f0) / width)**2)
    return np.r_[BI + AI * L, BQ + AQ * L]


fine = sorted(section5.glob("f12_fine_scan_*.xlsx"))[-1].name
f0, f0_err = {}, {}
fig, ax = plt.subplots(3, 2, sharex="col", sharey="row", figsize=(3.4, 3.3), height_ratios=[2, 2, 1.2], layout="constrained")
for column, name, title in zip(ax.T, ("f12", "f01"), ("$f_{12}$ line", "$f_{01}$ line")):
    f, I, Q, I_err, Q_err = read_scan(fine, name)
    y, err = np.r_[I, Q], np.r_[I_err, Q_err]
    top = np.argmax(np.hypot(I - np.median(I), Q - np.median(Q)))
    start = [f[top], 0.5, np.median(I), np.median(Q), I[top] - np.median(I), Q[top] - np.median(Q)]
    p, cov = curve_fit(line, f, y, p0=start, sigma=err, absolute_sigma=True)
    p_err = np.sqrt(np.diag(cov))
    residual = (y - line(f, *p)) / err
    nu = len(y) - len(p)
    f0[name], f0_err[name] = p[0], p_err[0]

    print(f"fine scan, {name}")
    for k, unit in enumerate(("MHz", "MHz") + 4 * ("1e-5 a.u.",)):
        show(("f0", "FWHM", "B_I", "B_Q", "A_I", "A_Q")[k], p[k], p_err[k], unit)
    print(f"   chi2/nu = {np.sum(residual**2) / nu:.2f}, nu = {nu}, p = {chi2.sf(np.sum(residual**2), nu):.1g}")

    # only the region of the line is drawn, the fit uses all the points
    x = np.linspace(p[0] - 1.8, p[0] + 1.8, 1000)
    for i, (a, s, e) in enumerate(((column[0], I, I_err), (column[1], Q, Q_err))):
        a.errorbar(f, s, e, fmt=".", ms=3, elinewidth=0.5, color="tab:blue", label="data")
        a.plot(x, line(x, *p).reshape(2, -1)[i], "r", lw=1.1, zorder=3, label="fit")
        a.axvline(p[0], color="k", ls="--", lw=0.8, label="center (fit)")
    column[0].set_title(title, fontsize=8)
    column[2].plot(f, residual[:len(f)], ".", ms=3, color="tab:blue", label="I")
    column[2].plot(f, residual[len(f):], "x", ms=2.5, mew=0.6, color="tab:orange", label="Q")
    column[2].axhline(0, color="gray", lw=0.6)
    column[2].set(xticks=np.arange(np.ceil(x[0]), x[-1]), xlim=(x[0], x[-1]))

ax[0, 0].set(ylim=(-1.5, 17), yticks=(0, 5, 10, 15))
ax[0, 0].set_ylabel("I [$10^{-5}$ a.u.]")
ax[1, 0].set_ylabel("Q [$10^{-5}$ a.u.]")
ax[2, 0].set_ylabel("Residual [σ]")
ax[2, 0].set(ylim=(-5, 9), yticks=(-4, 0, 4))
ax[2, 1].legend(loc="upper right", ncol=2, frameon=False, handlelength=0.8, columnspacing=1, borderaxespad=0.1)
fig.supxlabel("Scan frequency [MHz]", fontsize=8)
fig.suptitle("1-2 spectroscopy, fine scan\n", fontsize=9)       # the empty line is for the legend
handles, labels = ax[0, 0].get_legend_handles_labels()
order = [labels.index(k) for k in ("data", "fit", "center (fit)")]
fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="upper center", bbox_to_anchor=(0.55, 0.96), ncol=3,
           frameon=False, handlelength=1.6)
fig.align_ylabels()
fig.savefig(here / "fig_f12_fit.pdf")


# ---------- anharmonicity and energies, divided by h ----------
def energies(f01, f12):
    E_C = f01 - f12                                       # = -alpha
    E_J = (f01 + E_C)**2 / (8 * E_C)
    return np.array([E_C, E_J, E_J / E_C])


values = energies(f0["f01"], f0["f12"])
errors = np.hypot(energies(f0["f01"] + f0_err["f01"], f0["f12"]) - values,
                  energies(f0["f01"], f0["f12"] + f0_err["f12"]) - values)
print("calculated from the fits")
show("alpha", -values[0], errors[0], "MHz")
for name, value, err, unit in zip(("E_C/h", "E_J/h", "E_J/E_C"), values, errors, ("MHz", "MHz", "")):
    show(name, value, err, unit)

saved = pd.read_excel(section5 / fine.replace("fine_scan", "results"))
mine = np.r_[f0["f12"], f0["f01"], values]
mine_err = np.r_[f0_err["f12"], f0_err["f01"], errors]
assert np.all(abs(mine - saved["value"]) < 0.01 * saved["error"]), "not the results of the notebook"
assert np.all(abs(mine_err / saved["error"] - 1) < 1e-2), "not the errors of the notebook"
