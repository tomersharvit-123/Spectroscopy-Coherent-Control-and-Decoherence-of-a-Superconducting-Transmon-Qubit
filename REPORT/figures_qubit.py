"""
Figures of the qubit spectroscopy part of the paper.
Reads the data of section 2 (folder ../SECTION2) and saves fig_qubit_wide.pdf and fig_qubit_fit.pdf here.
The fit is the same one as in PART 3 and PART 4 of SECTION2.ipynb. The numbers of the table are printed.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
from scipy.stats import chi2

here = Path(__file__).resolve().parent
section2 = here.parent / "SECTION2"

# the figures are as wide as one column (3.4 inch), so the fonts keep their size in the paper
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "mathtext.fontset": "stixsans", "font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})


def read_scan(name):
    # frequency in MHz, signal in 1e-5 a.u.
    scan = pd.read_excel(section2 / name, sheet_name="data")
    scan = scan[scan["IF_Hz"].abs() >= 10e6]              # nothing is measured near the LO
    return [scan["freq_Hz"].to_numpy() / 1e6] + [scan[k].to_numpy() * 1e5 for k in ["I", "Q", "I_err", "Q_err"]]


def line(f, fc, f0, width, BI, BQ, CI, CQ, AI, AQ):
    # one Lorentzian for I and Q, each with its own height and straight background
    L = 1 / (1 + (2 * (f - f0) / width)**2)
    return BI + CI * (f - fc) + AI * L, BQ + CQ * (f - fc) + AQ * L


def fit_line(f, I, Q, I_err, Q_err, half_window=12):
    # fit I and Q together, up to 12 MHz from the largest change of the signal
    n = max(5, int(2 / np.median(np.diff(f))) | 1)        # smoothing over 2 MHz, only to find the line
    dI, dQ = (s - np.median(s) for s in (savgol_filter(I, n, 2), savgol_filter(Q, n, 2)))
    top = np.argmax(np.hypot(dI, dQ))
    used = np.abs(f - f[top]) <= half_window
    x, y, err = f[used], np.r_[I[used], Q[used]], np.r_[I_err[used], Q_err[used]]
    fc = x.mean()
    model = lambda x, *p: np.r_[line(x, fc, *p)]
    p, cov = curve_fit(model, x, y, p0=[f[top], 3, np.median(I), np.median(Q), 0, 0, dI[top], dQ[top]],
                       sigma=err, absolute_sigma=True)
    residual = (y - model(x, *p)) / err
    nu = len(y) - len(p)
    height = np.hypot(p[6], p[7])
    slope = np.r_[np.zeros(6), p[6] / height, p[7] / height]
    return {"f": x, "fc": fc, "p": p, "err": np.sqrt(np.diag(cov)), "height": height,
            "height_err": np.sqrt(slope @ cov @ slope), "residual": residual.reshape(2, -1), "nu": nu,
            "chi2": np.sum(residual**2), "p_value": chi2.sf(np.sum(residual**2), nu)}


def print_line(name, r):
    print(f"{name}: f = {r['p'][0]/1e3:.6f} +- {r['err'][0]/1e3:.6f} GHz, FWHM = {r['p'][1]:.3f} +- {r['err'][1]:.3f} MHz, "
          f"height = {r['height']:.2f} +- {r['height_err']:.2f} (1e-5 a.u.), chi2/nu = {r['chi2']/r['nu']:.3f}, "
          f"nu = {r['nu']}, p = {r['p_value']:.2g}")


with open(section2 / "qubit_fit.json") as fp:
    saved = json.load(fp)
f_config = saved["f_q_config_Hz"] / 1e6

# ---------- figure 1: wide scan, only to find the line, no fit ----------
f, I, Q, I_err, Q_err = read_scan("qubit_spectroscopy_wide.xlsx")
fig, ax = plt.subplots(figsize=(3.4, 1.9), layout="constrained")
gap = np.argmax(np.diff(f)) + 1                           # nothing is measured near the LO, so the line is cut there
ax.plot(np.insert(f, gap, np.nan) / 1e3, np.insert(I, gap, np.nan), "-", lw=0.7, color="tab:blue", label="data")
ax.axvline(f_config / 1e3, color="k", ls=":", lw=0.9, label="config")
for number, low, high in (("1", 4750, 4775), ("2", 4850, 4900), ("3", 4925, 4955)):
    near = np.flatnonzero((f > low) & (f < high))
    top = near[np.argmax(np.hypot(I - np.median(I[near]), Q - np.median(Q[near]))[near])]
    print(f"line {number}: highest point at {f[top]/1e3:.5f} GHz, I = {I[top]:.2f}, Q = {Q[top]:.2f} (1e-5 a.u.)")
    ax.annotate(number, (f[top] / 1e3, I[near].max()), xytext=(0, 3), textcoords="offset points", ha="center")
ax.set_ylim(1.5, 18.5)
ax.set_xlabel("Drive frequency [GHz]")
ax.set_ylabel("I [$10^{-5}$ a.u.]")
ax.set_title("Qubit spectroscopy, wide scan", pad=20)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2, frameon=False, handlelength=1.6)
fig.savefig(here / "fig_qubit_wide.pdf")

# ---------- figure 2: fit of the fine scan ----------
f, I, Q, I_err, Q_err = fine = read_scan("qubit_spectroscopy_fine.xlsx")
r = fit_line(*fine)
f01, width = r["p"][:2]
print_line("fine scan", r)
for name, value, err in zip(["B_I", "B_Q", "C_I", "C_Q", "A_I", "A_Q"], r["p"][2:], r["err"][2:]):
    print(f"   {name} = {value:.5f} +- {err:.5f} (1e-5 a.u., C per MHz)")
print(f"   f01 - f_config = {f01 - f_config:.3f} MHz, chi2 = {r['chi2']:.1f}, points = {len(r['f'])}, f_c = {r['fc']/1e3:.6f} GHz")
assert abs(f01 - saved["f_q_Hz"] / 1e6) < 1e-4 and abs(width * 1e6 / saved["linewidth_FWHM_Hz"] - 1) < 1e-3, "not the fit of the notebook"

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(3.4, 3.3), height_ratios=[2, 2, 1.2], layout="constrained")
x = np.linspace(r["f"].min(), r["f"].max(), 1000)
for i, (a, y, err) in enumerate(((ax[0], I, I_err), (ax[1], Q, Q_err))):
    a.axvspan((f01 - width / 2) / 1e3, (f01 + width / 2) / 1e3, color="0.88", lw=0, label="FWHM")
    a.errorbar(f / 1e3, y, err, fmt=".", ms=3, elinewidth=0.5, color="tab:blue", label="data")
    a.plot(x / 1e3, line(x, r["fc"], *r["p"])[i], "r", lw=1.1, zorder=3, label="fit")
    a.axvline(f01 / 1e3, color="k", ls="--", lw=0.8, label="$f_{01}$ (fit)")
    a.set_ylabel(f"{'IQ'[i]} [$10^{{-5}}$ a.u.]")
handles, labels = ax[0].get_legend_handles_labels()
order = [labels.index(name) for name in ("data", "fit", "$f_{01}$ (fit)", "FWHM")]
ax[0].legend([handles[k] for k in order], [labels[k] for k in order], loc="lower center", bbox_to_anchor=(0.5, 0.97),
             ncol=4, frameon=False, handlelength=1.6, columnspacing=1.2)
ax[0].set_title("Qubit spectroscopy, fine scan", pad=20)
ax[2].plot(r["f"] / 1e3, r["residual"][0], ".", ms=3, color="tab:blue", label="I")
ax[2].plot(r["f"] / 1e3, r["residual"][1], "x", ms=2.5, mew=0.6, color="tab:orange", label="Q")
ax[2].axhline(0, color="gray", lw=0.6)
ax[2].set_ylim(-4, 6.5)
ax[2].legend(loc="upper right", ncol=2, frameon=False, handlelength=0.8, borderaxespad=0.1)
ax[2].set_ylabel("Residual [σ]")
ax[2].set_xlabel("Drive frequency [GHz]")
fig.align_ylabels()
fig.savefig(here / "fig_qubit_fit.pdf")
