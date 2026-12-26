"""
Figures of the Rabi, state discrimination and pi pulse fidelity parts of the paper.
Reads the data of section 3 (folder ../SECTION3) and saves fig_rabi.pdf, fig_discrimination.pdf and fig_pi_train.pdf here.
The analysis is the same one as in SECTION3.ipynb. The numbers of the three tables are printed.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import chi2

here = Path(__file__).resolve().parent
section3 = here.parent / "SECTION3"

# the figures are as wide as one column (3.4 inch), so the fonts keep their size in the paper
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "mathtext.fontset": "stixsans", "font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
above = dict(loc="lower center", bbox_to_anchor=(0.5, 0.97), frameon=False, handlelength=1.6)   # legend above the axes


def show(name, value, err, unit=""):
    # two significant digits in the error, and the value to the same decimal place
    digits = max(0, 1 - int(np.floor(np.log10(err))))
    print(f"   {name} = {value:.{digits}f} +- {err:.{digits}f} {unit}")


def show_goodness(residual, n_parameters):
    nu, total = len(residual) - n_parameters, np.sum(residual**2)
    print(f"   chi2/nu = {total / nu:.2f}, p = {chi2.sf(total, nu):.2g}")


with open(section3 / "pi_pulse.json") as fp:
    pulse = json.load(fp)
with open(section3 / "discriminator.json") as fp:
    saved_line = json.load(fp)

# ---------- figure 1: Rabi oscillations ----------
scan = pd.read_excel(section3 / pulse["from_file"], sheet_name="data")
t = scan["duration_ns"].to_numpy() / 1e3                  # in us, so f_R is in MHz

# the points are on a line in the IQ plane, so project them on it and divide by the full range
z = (scan["I"] + 1j * scan["Q"]).to_numpy()
z = z - z.mean()
axis = np.exp(0.5j * np.angle(np.sum(z**2)))
signal = (z * np.conj(axis)).real
err = np.sqrt((axis.real * scan["I_err"])**2 + (axis.imag * scan["Q_err"])**2
              + 2 * axis.real * axis.imag * scan["IQ_cov"]).to_numpy()
y, y_err = signal / np.ptp(signal), err / np.ptp(signal)


def rabi(t, f_R, T_R, A, phi, C):
    return C + A * np.exp(-t / T_R) * np.cos(2 * np.pi * f_R * t + phi)


spectrum = np.abs(np.fft.rfft(y - y.mean(), 16 * len(y)))
f_start = np.fft.rfftfreq(16 * len(y), t[1] - t[0])[np.argmax(spectrum)]
p, cov = curve_fit(rabi, t, y, p0=[f_start, 10, -0.5, 0, 0], sigma=y_err, absolute_sigma=True, method="trf")
p_err = np.sqrt(np.diag(cov))
residual = (y - rabi(t, *p)) / y_err
f_R, T_R, A, phi, C = p
t_pi = 1e3 / (2 * f_R)                                    # ns


def amplitude(angle, length):
    # amplitude that gives this rotation in a pulse of this length (ns), f_R is proportional to the amplitude
    turn = 2 * np.pi * f_R * length / 1e3 + phi
    slope = np.array([2 * np.pi * length / 1e3, 0, 0, 1, 0])
    a = pulse["rabi_amp_scale"] * angle / turn
    return a, a / turn * np.sqrt(slope @ cov @ slope)


print("Rabi oscillations")
for name, value, error, unit in zip(["f_R", "T_R", "A", "phi_0", "C"], p, p_err, ["MHz", "us", "", "rad", ""]):
    show(name, value, error, unit)
show("t_pi", t_pi, t_pi * p_err[0] / f_R, "ns")
a_pi, a_half = amplitude(np.pi, pulse["duration_ns"]), amplitude(np.pi / 2, pulse["half_pi_duration_ns"])
show(f"amplitude of the pi pulse, {pulse['duration_ns']} ns", *a_pi)
show(f"amplitude of the pi/2 pulse, {pulse['half_pi_duration_ns']} ns", *a_half)
show_goodness(residual, len(p))
assert abs(f_R / pulse["f_R_MHz"] - 1) < 1e-7 and abs(a_pi[0] - pulse["amp_scale"]) < 1e-5, "not the fit of the notebook"

fig, ax = plt.subplots(3, 1, figsize=(3.4, 3.4), height_ratios=[2, 2, 1.1], layout="constrained")
first = t <= 0.5
x = np.linspace(0, 0.5, 1000)
data = ax[0].errorbar(t[first] * 1e3, y[first], y_err[first], fmt=".", ms=3.5, elinewidth=0.7, color="tab:blue", label="data")
fit, = ax[0].plot(x * 1e3, rabi(x, *p), "r", lw=1.1, label="fit")
pi_line = ax[0].axvline(t_pi, color="k", ls="--", lw=0.8, label=r"$t_\pi$ (fit)")
ax[0].set_xlabel("Pulse length [ns]", labelpad=1)
ax[1].errorbar(t, y, y_err, fmt=".", ms=2.2, elinewidth=0.4, color="tab:blue")
x = np.linspace(0, t[-1], 200)
for side in (A, -A):
    envelope, = ax[1].plot(x, C + side * np.exp(-x / T_R), "k-.", lw=0.9, zorder=3, label="envelope")
for a in ax[:2]:
    a.set_ylim(-0.62, 0.62)
    a.set_ylabel("Signal [a.u.]")
ax[1].tick_params(labelbottom=False)
ax[2].plot(t, residual, ".", ms=2.5, color="tab:blue")
ax[2].axhline(0, color="gray", lw=0.6)
ax[2].sharex(ax[1])
ax[2].set_ylabel("Residual [σ]")
ax[2].set_xlabel("Pulse length [µs]")
ax[0].legend(handles=[data, fit, pi_line, envelope], ncol=4, columnspacing=1.2, **above)
ax[0].set_title("Rabi oscillations", pad=20)
fig.align_ylabels()
fig.savefig(here / "fig_rabi.pdf")

# ---------- figure 2: state discrimination ----------
shots = pd.read_excel(section3 / saved_line["from_file"], sheet_name="data") * 1e5      # in 1e-5 a.u.
shots0, shots1 = (shots["I0"] + 1j * shots["Q0"]).to_numpy(), (shots["I1"] + 1j * shots["Q1"]).to_numpy()
n_shots = len(shots0)


def project(z, z0, z1):
    # 0 is the center of |0> and 1 is the center of |1>
    return ((z - z0) * np.conj(z1 - z0)).real / abs(z1 - z0)**2


def separate(shots0, shots1):
    # try a threshold between every two neighboring shots and take the one with the highest readout fidelity
    z0, z1 = shots0.mean(), shots1.mean()
    x0, x1 = np.sort(project(shots0, z0, z1)), np.sort(project(shots1, z0, z1))
    x = np.sort(np.r_[x0, x1])
    x = (x[1:] + x[:-1]) / 2
    x_th = x[np.argmax(np.searchsorted(x0, x) / len(x0) - np.searchsorted(x1, x) / len(x1))]
    P00, P11 = np.mean(x0 <= x_th), np.mean(x1 > x_th)
    # the separation line I = m Q + b
    on_line, m = z0 + x_th * (z1 - z0), -(z1 - z0).imag / (z1 - z0).real
    return x_th, m, on_line.real - m * on_line.imag, P00, P11


z0, z1 = shots0.mean(), shots1.mean()
x_th, m, b, P00, P11 = line = separate(shots0, shots1)
rng = np.random.default_rng(1)                            # the same random shots as in the notebook
again = [separate(shots0[rng.integers(0, n_shots, n_shots)], shots1[rng.integers(0, n_shots, n_shots)]) for _ in range(200)]
line_err = np.std(again, axis=0, ddof=1)
F_RO, F_RO_err = (P00 + P11) / 2, np.sqrt((P00 * (1 - P00) + P11 * (1 - P11)) / n_shots) / 2

print("state discrimination")
for name, values in (("I_0", shots0.real), ("Q_0", shots0.imag), ("I_1", shots1.real), ("Q_1", shots1.imag)):
    show(name, values.mean(), values.std(ddof=1) / np.sqrt(n_shots), "1e-5 a.u.")
for name, value, error, unit in zip(["x_th", "m", "b", "P(0|0)", "P(1|1)"], line, line_err, ["", "", "1e-5 a.u.", "", ""]):
    show(name, value, error, unit)
show("F_RO", F_RO, F_RO_err)
assert abs(F_RO - saved_line["F_RO"]) < 1e-9 and abs(m + np.tan(saved_line["angle_rad"])) < 1e-9, "not the line of the notebook"

fig, (ax, below) = plt.subplots(2, 1, figsize=(3.4, 3.7), height_ratios=[2.6, 1], layout="constrained")
both, colors = np.r_[shots0, shots1], np.repeat(["tab:blue", "tab:orange"], n_shots)
order = rng.permutation(2 * n_shots)                      # random order, so one cloud does not hide the other
ax.scatter(both[order].real, both[order].imag, s=2.2, c=colors[order], alpha=0.4, linewidths=0, rasterized=True)
for color, name, place in (("tab:blue", r"$|0\rangle$", (-22, -17)), ("tab:orange", r"$|1\rangle$", (42, -62))):
    ax.plot([], [], ".", ms=7, color=color, label=f"prepared {name}")     # a bigger point for the legend
    ax.text(*place, name, fontsize=10, ha="center", va="center")
Q_line = np.array([-74, -10])
ax.plot(m * Q_line + b, Q_line, "k--", lw=1, label="separation line")
ax.plot([z0.real, z1.real], [z0.imag, z1.imag], "k+", ms=8, mew=1.4, label="centers")
ax.set_aspect("equal")
ax.set(xlim=(-37, 61), ylim=(-74, -10), xticks=range(-20, 41, 20), yticks=range(-60, -19, 20))
ax.set_xlabel("I [$10^{-5}$ a.u.]", labelpad=1)
ax.set_ylabel("Q [$10^{-5}$ a.u.]")
bins = np.linspace(-1.5, 2.5, 81)
below.hist(project(shots0, z0, z1), bins, histtype="stepfilled", color="tab:blue", alpha=0.45)
below.hist(project(shots1, z0, z1), bins, histtype="step", color="tab:orange", lw=1.2)
below.axvline(x_th, color="k", ls="--", lw=1)
below.text(x_th + 0.06, 760, r"$x_{\rm th}$", va="center")
below.set(xlim=(-1.4, 2.4), ylim=(0, 880), yticks=(0, 400, 800))
below.set_xlabel("Projected signal x [a.u.]", labelpad=1)
below.set_ylabel("Shots")
fig.align_ylabels()
fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False, handlelength=2, borderpad=0,
           title="State discrimination", title_fontsize=9)
fig.savefig(here / "fig_discrimination.pdf", dpi=600)

# ---------- figure 3: fidelity of the pi pulse ----------
train = pd.read_excel(sorted(section3.glob("pi_train_2*.xlsx"))[-1], sheet_name="data")
N, P1, P1_err = (train[k].to_numpy(dtype=float) for k in ("N", "P1", "P1_err"))


def repeated(N, p, A, C):
    return C + A * (-1.0)**N * p**N


(p, A, C), cov = curve_fit(repeated, N, P1, p0=[0.995, -0.4, 0.5], sigma=P1_err, absolute_sigma=True, method="trf")
p_err, A_err, C_err = np.sqrt(np.diag(cov))
residual = (P1 - repeated(N, p, A, C)) / P1_err
print("pi pulse fidelity")
show("p", p, p_err)
show("A", A, A_err)
show("C", C, C_err)
show("F_avg", (1 + p) / 2, p_err / 2)
show("1 - F_avg", 100 * (1 - p) / 2, 100 * p_err / 2, "%")
show_goodness(residual, 3)
saved = pd.read_excel(sorted(section3.glob("pi_train_fit_*.xlsx"))[-1], sheet_name="results").set_index("quantity")["value"]
assert abs(p - saved["p (contrast kept per pulse)"]) < 1e-7, "not the fit of the notebook"

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(3.4, 2.7), height_ratios=[3, 1.1], layout="constrained")
x = np.linspace(0, N[-1], 300)
points = []
for some, sign, marker, color, name in ((N % 2 == 0, 1, "o", "tab:blue", "even N"), (N % 2 == 1, -1, "s", "tab:orange", "odd N")):
    points.append(ax[0].errorbar(N[some], P1[some], P1_err[some], fmt=marker, ms=2.8, elinewidth=0.6, color=color, label=name))
    fit, = ax[0].plot(x, C + sign * A * p**x, "r", lw=1.1, zorder=3, label="fit")
    ax[1].plot(N[some], residual[some], marker, ms=2.4, color=color)
ax[0].legend(handles=[*points, fit], ncol=3, **above)
ax[0].set_ylim(0, 1)
ax[0].set_ylabel("$P_1$ [fraction of shots]")
ax[0].set_title(r"$\pi$ pulse fidelity", pad=20)
ax[1].axhline(0, color="gray", lw=0.6)
ax[1].set(ylim=(-5.5, 4.5), yticks=(-4, 0, 4))
ax[1].set_ylabel("Residual [σ]")
ax[1].set_xlabel(r"Number of $\pi$ pulses N")
fig.align_ylabels()
fig.savefig(here / "fig_pi_train.pdf")
