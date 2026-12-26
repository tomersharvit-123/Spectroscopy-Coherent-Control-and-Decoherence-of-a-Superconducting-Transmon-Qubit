"""
Figures of the relaxation time, Ramsey and echo parts of the paper.
Reads the data of section 4 (folder ../SECTION4) and saves fig_t1.pdf, fig_ramsey.pdf and fig_echo.pdf here.
The analysis is the same one as in SECTION4.ipynb. The numbers of the tables are printed.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import chi2

here = Path(__file__).resolve().parent
section4 = here.parent / "SECTION4"

# the figures are as wide as one column (3.4 inch), so the fonts keep their size in the paper
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "mathtext.fontset": "stixsans", "font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
above = dict(loc="lower center", bbox_to_anchor=(0.5, 0.97), frameon=False, handlelength=1.6)   # legend above the axes


def show(name, value, err, unit=""):
    # two significant digits in the error, and the value to the same decimal place
    digits = max(0, 1 - int(np.floor(np.log10(err))))
    print(f"   {name} = {value:.{digits}f} +- {err:.{digits}f} {unit}")


def population(points, z0, z1):
    # project the points on the line from |0> to |1>: |0> is at 0 and |1> is at 1
    d = (z1 - z0) / abs(z1 - z0)**2
    P = ((points["I"] + 1j * points["Q"] - z0) * np.conj(d)).to_numpy().real
    err = np.sqrt((d.real * points["I_err"])**2 + (d.imag * points["Q_err"])**2
                  + 2 * d.real * d.imag * points["IQ_cov"]).to_numpy()
    return P, err


# ---------- figure 1: relaxation time T1 ----------
with open(section4 / "t1_result.json") as fp:
    saved = json.load(fp)
scan = pd.read_excel(section4 / saved["from_file"], sheet_name="data")
tau = scan["tau_ns"].to_numpy() / 1e3                     # us

# centers of |0> and |1> from the state discrimination (section 3)
centers = pd.read_excel(sorted(section4.glob("discrimination_*.xlsx"))[-1]).set_index("quantity")
(I0, I0_err), (Q0, Q0_err), (I1, I1_err), (Q1, Q1_err) = (
    centers.loc[f"centre |{s}>, {q}", ["value", "error"]].astype(float) for s in "01" for q in "IQ")
z0, z1 = I0 + 1j * Q0, I1 + 1j * Q1
P, P_err = population(scan, z0, z1)
d = (z1 - z0) / abs(z1 - z0)**2
err0, err1 = np.hypot(d.real * I0_err, d.imag * Q0_err), np.hypot(d.real * I1_err, d.imag * Q1_err)


def decay(tau, T1, A, C):
    return C + A * np.exp(-tau / T1)


(T1, A, C), cov = curve_fit(decay, tau, P, p0=[20, 1, 0], sigma=P_err, absolute_sigma=True)
residual = (P - decay(tau, T1, A, C)) / P_err
nu = len(tau) - 3
chi2_red = np.sum(residual**2) / nu
T1_err, A_err, C_err = np.sqrt(np.diag(cov) * chi2_red)
# an error of the centers moves and stretches all the points together, so it changes A and C but not T1
A_err = np.sqrt(A_err**2 + A**2 * (err0**2 + err1**2))
C_err = np.sqrt(C_err**2 + (1 - C)**2 * err0**2 + C**2 * err1**2)

print("relaxation time")
show("T1", saved["T1_us"], saved["T1_err_us"], "us")      # as printed in the notebook, compared with this fit below
show("A", A, A_err)
show("C", C, C_err)
print(f"   chi2/nu = {chi2_red:.2f}, p = {chi2.sf(chi2_red * nu, nu):.2g}")
assert abs(T1 / saved["T1_us"] - 1) < 1e-5 and abs(T1_err / saved["T1_err_us"] - 1) < 1e-4, "not the fit of the notebook"

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(3.4, 2.7), height_ratios=[3, 1.1], layout="constrained")
x = np.linspace(0, tau[-1], 400)
for level in (0, 1):
    center = ax[0].axhline(level, color="k", ls=":", lw=0.9, label=r"centers of $|0\rangle$, $|1\rangle$")
data = ax[0].errorbar(tau, P, P_err, fmt=".", ms=3.5, elinewidth=0.7, color="tab:blue", label="data")
fit, = ax[0].plot(x, decay(x, T1, A, C), "r", lw=1.1, zorder=3, label="fit")
ax[0].legend(handles=[data, fit, center], ncol=3, **above)
ax[0].set(ylim=(-0.08, 1.08), yticks=(0, 0.5, 1))
ax[0].set_ylabel(r"$P_1$ [population of $|1\rangle$]")
ax[0].set_title("Energy relaxation", pad=20)
ax[1].plot(tau, residual, ".", ms=3.5, color="tab:blue")
ax[1].axhline(0, color="gray", lw=0.6)
ax[1].set(ylim=(-4, 4), yticks=(-3, 0, 3))
ax[1].set_ylabel("Residual [σ]")
ax[1].set_xlabel("Delay τ [µs]")
fig.align_ylabels()
fig.savefig(here / "fig_t1.pdf")

# ---------- figure 2: Ramsey, T2* ----------
with open(section4 / "t2star_result.json") as fp:
    saved = json.load(fp)
scan = pd.read_excel(section4 / saved["from_file"], sheet_name="data")
settings = pd.read_excel(section4 / saved["from_file"], sheet_name="settings").set_index("parameter")["value"]
tau = scan["tau_ns"].to_numpy() / 1e3                     # us
P, P_err = population(scan, z0, z1)                       # the same centers as in T1


def ramsey(tau, A, T_exp, T_G, df, phi, C):
    # Eq. (ramsey) with an exponential and a Gaussian part in the envelope
    return C + A * np.exp(-tau / T_exp - (tau / T_G)**2) * np.cos(2 * np.pi * df * tau + phi)


longest = 10 * tau[-1]                                    # upper limit of T_exp and T_G in the fit
p, cov = curve_fit(ramsey, tau, P, p0=[0.5, 1.6, 1.6, 2.4, 0, 0.5], sigma=P_err, absolute_sigma=False, maxfev=20000,
                   bounds=([0, 0, 0, 0, -np.pi, -1], [2, longest, longest, np.inf, np.pi, 2]))
A, T_exp, T_G, df, phi, C = p
A_err, _, T_G_err, df_err, phi_err, C_err = np.sqrt(np.diag(cov))
residual = (P - ramsey(tau, *p)) / P_err
nu = len(tau) - len(p)
chi2_min = np.sum(residual**2)

# T2*: the envelope is 1/e, T2*/T_exp + (T2*/T_G)^2 = 1
T2s = 2 / (1 / T_exp + np.sqrt(1 / T_exp**2 + 4 / T_G**2))
slope = np.array([T2s / T_exp**2, 2 * T2s**2 / T_G**3]) / (1 / T_exp + 2 * T2s / T_G**2)
T2s_err = np.sqrt(slope @ cov[1:3, 1:3] @ slope)
# the errors of the centers change only A and C
A_err = np.sqrt(A_err**2 + A**2 * (err0**2 + err1**2))
C_err = np.sqrt(C_err**2 + (1 - C)**2 * err0**2 + C**2 * err1**2)

# lowest T_exp that still fits (95 %): chi2 grows by 2.71 when the other parameters are free
for T_low in np.arange(30, 1, -0.1):
    q, _ = curve_fit(lambda tau, A, *rest: ramsey(tau, A, T_low, *rest), tau, P, p0=[A, T_G, df, phi, C], sigma=P_err)
    if np.sum(((P - ramsey(tau, q[0], T_low, *q[1:])) / P_err)**2) - chi2_min > 2.71:
        break

# qubit frequency: the drive was above the qubit
with open(section4 / "qubit_fit.json") as fp:
    f01_err = json.load(fp)["f_q_err_Hz"]
f01, detuning = float(settings["f_qubit_Hz"]), float(settings["drive_detuning_Hz"])
f_q = f01 + detuning - df * 1e6

print("Ramsey")
show("|delta f|", df, df_err, "MHz")
print(f"   T_exp > {T_low:.1f} us (95 %)")
show("T_G", T_G, T_G_err, "us")
show("A", A, A_err)
show("phi_0", phi, phi_err, "rad")
show("C", C, C_err)
show("T2*", T2s, T2s_err, "us")
show("f_q", f_q / 1e9, df_err / 1e3, "GHz")
show("f_q - f_01", (f_q - f01) / 1e3, np.hypot(f01_err / 1e3, df_err * 1e3), "kHz")
print(f"   chi2/nu = {chi2_min / nu:.2f}, p = {chi2.sf(chi2_min, nu):.2g}")
assert abs(T2s / saved["T2star_us"] - 1) < 1e-4 and abs(T2s_err / saved["T2star_err_us"] - 1) < 1e-2, "not the fit of the notebook"
assert abs(f_q - saved["f_qubit_ramsey_Hz"]) < 10, "not the frequency of the notebook"

# the same fit with only the exponential envelope of Eq. (ramsey)
q, _ = curve_fit(lambda tau, A, T, df, phi, C: ramsey(tau, A, T, np.inf, df, phi, C), tau, P, p0=[A, T2s, df, phi, C], sigma=P_err)
print(f"   only exponential: chi2/nu = {np.sum(((P - ramsey(tau, q[0], q[1], np.inf, *q[2:])) / P_err)**2) / (nu + 1):.2f}")

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(3.4, 2.7), height_ratios=[3, 1.1], layout="constrained")
x = np.linspace(0, tau[-1], 3000)
data = ax[0].errorbar(tau, P, P_err, fmt=".", ms=3, elinewidth=0.6, color="tab:blue", label="data")
fit, = ax[0].plot(x, ramsey(x, *p), "r", lw=0.8, zorder=3, label="fit")
for side in (A, -A):
    envelope, = ax[0].plot(x, C + side * np.exp(-x / T_exp - (x / T_G)**2), "k--", lw=0.8, zorder=3, label="envelope")
ax[0].legend(handles=[data, fit, envelope], ncol=3, **above)
ax[0].set(ylim=(-0.12, 1.12), yticks=(0, 0.5, 1))
ax[0].set_ylabel(r"$P_1$ [population of $|1\rangle$]")
ax[0].set_title("Ramsey oscillations", pad=20)
ax[1].plot(tau, residual, ".", ms=2.5, color="tab:blue")
ax[1].axhline(0, color="gray", lw=0.6)
ax[1].set(ylim=(-4, 4), yticks=(-3, 0, 3))
ax[1].set_ylabel("Residual [σ]")
ax[1].set_xlabel("Free evolution time τ [µs]")
fig.align_ylabels()
fig.savefig(here / "fig_ramsey.pdf")

# ---------- figure 3: echo, T2 ----------
with open(section4 / "t2_result.json") as fp:
    saved = json.load(fp)
scan = pd.read_excel(section4 / saved["from_file"], sheet_name="data")
tau = scan["tau_ns"].to_numpy() / 1e3                     # us, the waits before and after the pi pulse together
P, P_err = population(scan, z0, z1)                       # the same centers as in T1

# Eq. (echo) has the same form as T1, but here P goes up, so A is negative
(T2, A, C), cov = curve_fit(decay, tau, P, p0=[10, -0.5, 0.5], sigma=P_err, absolute_sigma=True)
residual = (P - decay(tau, T2, A, C)) / P_err
nu = len(tau) - 3
chi2_red = np.sum(residual**2) / nu
T2_err, A_err, C_err = np.sqrt(np.diag(cov) * chi2_red)
# the errors of the centers change only A and C
A_err = np.sqrt(A_err**2 + A**2 * (err0**2 + err1**2))
C_err = np.sqrt(C_err**2 + (1 - C)**2 * err0**2 + C**2 * err1**2)

print("echo")
show("T2", T2, T2_err, "us")
show("A", A, A_err)
show("C", C, C_err)
print(f"   chi2/nu = {chi2_red:.2f}, p = {chi2.sf(chi2_red * nu, nu):.2g}")
assert abs(T2 / saved["T2_us"] - 1) < 1e-5 and abs(T2_err / saved["T2_err_us"] - 1) < 1e-4, "not the fit of the notebook"

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(3.4, 2.7), height_ratios=[3, 1.1], layout="constrained")
x = np.linspace(0, tau[-1], 400)
for level in (0, 0.5):
    ideal = ax[0].axhline(level, color="k", ls=":", lw=0.9, label="ideal start and end")
data = ax[0].errorbar(tau, P, P_err, fmt=".", ms=3.5, elinewidth=0.7, color="tab:blue", label="data")
fit, = ax[0].plot(x, decay(x, T2, A, C), "r", lw=1.1, zorder=3, label="fit")
ax[0].legend(handles=[data, fit, ideal], ncol=3, **above)
ax[0].set(ylim=(-0.1, 0.6), yticks=(0, 0.25, 0.5))
ax[0].set_ylabel(r"$P_1$ [population of $|1\rangle$]")
ax[0].set_title("Hahn echo", pad=20)
ax[1].plot(tau, residual, ".", ms=3.5, color="tab:blue")
ax[1].axhline(0, color="gray", lw=0.6)
ax[1].set(ylim=(-4, 4), yticks=(-3, 0, 3))
ax[1].set_ylabel("Residual [σ]")
ax[1].set_xlabel("Free evolution time τ [µs]")
fig.align_ylabels()
fig.savefig(here / "fig_echo.pdf")
