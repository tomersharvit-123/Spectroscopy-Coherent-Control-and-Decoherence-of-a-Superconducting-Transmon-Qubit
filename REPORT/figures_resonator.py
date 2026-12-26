"""
Figures of the resonator part of the paper.
Reads the data of section 2 (folder ../SECTION2) and saves fig_feedline.pdf and fig_resonator_fit.pdf here.
The fit is the same one as in PART 2 of SECTION2.ipynb. The numbers of the two tables are printed.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

here = Path(__file__).resolve().parent
section2 = here.parent / "SECTION2"

# the figures are as wide as one column (3.4 inch), so the fonts keep their size in the paper
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "mathtext.fontset": "stixsans", "font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})

# ---------- figure 1: feedline sweep ----------
sweep = pd.read_excel(section2 / "feedline_sweep_wide.xlsx", sheet_name="data").sort_values("freq_Hz")
sweep = sweep[sweep["IF_Hz"].abs() >= 10e6]              # nothing is measured near the LO
found = pd.read_excel(section2 / "resonator_candidates.xlsx")
amp = pd.Series(20 * np.log10(np.hypot(sweep["I"], sweep["Q"])).to_numpy(), index=sweep["freq_Hz"].to_numpy())
power_err = 2 * np.sqrt((sweep["I"] * sweep["I_err"])**2 + (sweep["Q"] * sweep["Q_err"])**2
                        + 2 * sweep["I"] * sweep["Q"] * sweep["IQ_cov"])
amp_err = pd.Series((10 / np.log(10) * power_err / (sweep["I"]**2 + sweep["Q"]**2)).to_numpy(), index=amp.index)   # in dB

# depth of each dip: from the lower of the two levels next to it (up to 6 MHz away), as in the notebook
for _, res in found.iterrows():
    f_dip = res["freq_Hz"]
    sides = [amp[(amp.index >= f_dip - 6e6) & (amp.index < f_dip)], amp[(amp.index > f_dip) & (amp.index <= f_dip + 6e6)]]
    f_level = min((side.idxmax() for side in sides), key=lambda f: amp[f])
    depth, depth_err = amp[f_level] - amp[f_dip], np.hypot(amp_err[f_level], amp_err[f_dip])
    assert abs(depth - res["depth_dB"]) < 1e-6, "not the depth of the notebook"
    print(f"{res['config_qubit']}: dip at {res['freq_GHz']:.5f} GHz, depth {depth:.4f} +- {depth_err:.4f} dB, "
          f"{res['dist_from_config_MHz']:+.4f} MHz from the config ({res['f_config_GHz']:.6f} GHz)")

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(3.4, 3.6), layout="constrained")
for side in (sweep[sweep["IF_Hz"] < 0], sweep[sweep["IF_Hz"] > 0]):
    f = side["freq_Hz"].to_numpy() / 1e9
    phase = np.unwrap(np.arctan2(side["Q"], side["I"]))
    phase = phase - np.polyval(np.polyfit(f, phase, 1), f)   # remove the cable delay
    ax[0].plot(f, amp[side["freq_Hz"]], lw=0.6, color="tab:blue")
    ax[1].plot(f, phase, lw=0.6, color="tab:blue")
ax[0].lines[0].set_label("feedline sweep")
for i, res in found.iterrows():
    ours = res["config_qubit"] == "Q2"
    depth = amp[res["freq_Hz"]]
    ax[0].axvline(res["f_config_GHz"], color="gray", ls=":", lw=0.7, label="config" if i == 0 else None)
    ax[0].plot(res["freq_GHz"], depth, "*" if ours else "v", ms=8 if ours else 4, color="r" if ours else "k",
               label="Q2 resonator" if ours else "other resonators" if i == 0 else None)
    ax[0].annotate(res["config_qubit"], (res["freq_GHz"], depth), xytext=(0, -11), textcoords="offset points",
                   ha="center", bbox=dict(fc="w", ec="none", pad=0.5))
ax[0].set_ylim(-76, -61)
ax[0].set_yticks(range(-76, -61, 4))
ax[0].set_ylabel("Amplitude |I+iQ| [dB]")
ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False, handlelength=1.6)
ax[0].set_title("Resonators on the feedline", pad=32)
ax[1].set_ylabel("Phase [rad]")
ax[1].set_xlabel("Readout frequency [GHz]")
fig.align_ylabels()
fig.savefig(here / "fig_feedline.pdf")

# ---------- figure 2: fit of the Q2 resonator ----------
sweep = pd.read_excel(section2 / "resonator_fine_sweep.xlsx", sheet_name="data")
with open(section2 / "resonator_fit.json") as fp:
    saved = json.load(fp)
f = sweep["freq_Hz"].to_numpy()
I, Q = sweep["I"].to_numpy(), sweep["Q"].to_numpy()
power = I**2 + Q**2
power_err = 2 * np.sqrt((I * sweep["I_err"])**2 + (Q * sweep["Q_err"])**2 + 2 * I * Q * sweep["IQ_cov"]).to_numpy()
f_min = f[np.argmin(power)]
used = np.abs(f - f_min) <= saved["fit_half_window_Hz"]
level = np.median(np.r_[power[used][:10], power[used][-10:]])
x, y, y_err = (f - f_min) / 1e6, power / level, power_err / level      # x in MHz


def notch(x, x_r, kappa, ratio, phi, b0, b1, b2, T=2.0):
    # notch resonator on a parabola, averaged over the readout pulse (T in us, None = steady state)
    s = np.pi * kappa + 2j * np.pi * (x - x_r)
    R = np.pi * kappa / s
    if T is not None:
        R = R * (1 - (1 - np.exp(-s * T)) / (s * T))
    return (b0 + b1 * (x - x_r) + b2 * (x - x_r)**2) * np.abs(1 - ratio * np.exp(1j * phi) * R)**2


def steady(x, *p):
    return notch(x, *p, T=None)


p, cov = curve_fit(notch, x[used], y[used], p0=[0, 0.25, 0.8, 0.1, 1, 0, 0], sigma=y_err[used], absolute_sigma=True)
p_steady, _ = curve_fit(steady, x[used], y[used], p0=[0, 0.5, 0.4, 0.1, 1, 0, 0], sigma=y_err[used], absolute_sigma=True)
residual = (y[used] - notch(x[used], *p)) / y_err[used]
f_r, kappa = f_min + p[0] * 1e6, p[1] * 1e6
p_err = np.sqrt(np.diag(cov))
print(f"f_r = {f_r/1e9:.8f} +- {p_err[0]/1e3:.8f} GHz, chi2/nu = {np.sum(residual**2):.1f}/{used.sum()-7} = {np.sum(residual**2)/(used.sum()-7):.2f}")
for name, value, err in zip(["kappa/2pi [MHz]", "Q_L/|Q_c|", "phi [rad]", "b0", "b1 [1/MHz]", "b2 [1/MHz^2]"], p[1:], p_err[1:]):
    print(f"   {name} = {value:.6f} +- {err:.6f}")
assert abs(f_r - saved["f_r_Hz"]) < 5 and abs(kappa / saved["kappa_FWHM_Hz"] - 1) < 1e-3, "not the fit of the notebook"

GHz = lambda x: (f_min + x * 1e6) / 1e9
xx = np.linspace(x[used].min(), x[used].max(), 2000)
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(3.4, 3.1), height_ratios=[3, 1], layout="constrained")
ax[0].errorbar(GHz(x[used]), y[used], y_err[used], fmt=".", ms=4, elinewidth=0.6, color="tab:blue", label="data")
ax[0].plot(GHz(xx), notch(xx, *p), "r", lw=1.1, zorder=3, label="fit")
ax[0].plot(GHz(xx), steady(xx, *p_steady), "k-.", lw=0.8, zorder=3, label="no build-up")
ax[0].axvline(f_r / 1e9, color="r", ls="--", lw=0.8, label="$f_r$ (fit)")
ax[0].axvline(saved["f_config_Hz"] / 1e9, color="k", ls=":", lw=0.9, label="$f_r$ (config)")
ax[0].set_ylabel("Normalized |I+iQ|$^2$ [a.u.]")
ax[0].set_title("Fit of the Q2 readout resonator")
handles, labels = ax[0].get_legend_handles_labels()
ax[0].legend(handles[-1:] + handles[:-1], labels[-1:] + labels[:-1], loc="lower left", handlelength=1.8)   # data first
ax[1].plot(GHz(x[used]), residual, ".", ms=3, color="tab:blue")
ax[1].axhline(0, color="gray", lw=0.6)
ax[1].set_ylabel("Residual [σ]")
ax[1].set_xlabel("Readout frequency [GHz]")
fig.align_ylabels()
fig.savefig(here / "fig_resonator_fit.pdf")
