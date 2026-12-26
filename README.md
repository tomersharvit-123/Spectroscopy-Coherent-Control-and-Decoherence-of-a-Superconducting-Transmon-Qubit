# Spectroscopy, Coherent Control, and Decoherence of a Superconducting Transmon Qubit

## Abstract

We measured a superconducting transmon qubit (Q2) on the `qolab` quantum computer of the Israeli Quantum Computing Center (IQCC). We found its readout resonator and its frequency, calibrated a π pulse with Rabi oscillations, and checked how well we can read the state and how good the pulse is. Then we measured T1, T2\* and T2 (echo), and the transition from state 1 to state 2. This repository has the notebooks that ran the measurements and analyzed them, the data we measured, and the scripts that make the figures of the paper.

## How to run

The code uses Python 3.12 with numpy, pandas, openpyxl, scipy and matplotlib. The notebooks also use qm-qua, qualang-tools and iqcc-cloud-client. Download the whole repository and keep the folders as they are.

**To make the figures of the paper,** run the scripts in `REPORT`, for example `python REPORT/figures_qubit.py`. The figures are saved in `REPORT` as PDF files, and the results of the fits are printed. A few numbers in the tables, like the quality factors of the resonator, are printed only by the notebooks.

**To run the analysis in the notebooks,** run only the analysis cells. They read the data files and don't connect to the quantum computer.
- Sections 3 and 4: every analysis cell runs by itself.
- Section 5: run the imports cell first.
- Section 2: run the first three code cells first. The second one connects to IQCC and may show an error without a key. This is fine, go on to the next cell.

**To measure again,** you need an IQCC key. Write it instead of `"KEY"` in the cell that has `token = "KEY"` (in section 2, `api_token = "KEY"`). Run the sections in order, and copy the results that the next sections need to their folders.

In the file names below, `<...>` is the date and time of the measurement.

## Main folder

- `config_qolab.py`: settings of the control system of `qolab` (ports, pulses, frequencies). All four sections use it.

## REPORT: figures of the paper

| Script | Description | Inputs | Outputs |
|---|---|---|---|
| `figures_resonator.py` | Draws the scan of the feedline and fits the resonator of Q2 | from `SECTION2`: `feedline_sweep_wide.xlsx`, `resonator_candidates.xlsx`, `resonator_fine_sweep.xlsx`, `resonator_fit.json` | `fig_feedline.pdf`, `fig_resonator_fit.pdf` |
| `figures_qubit.py` | Draws the wide scan of the qubit and fits the line of the qubit | from `SECTION2`: `qubit_spectroscopy_wide.xlsx`, `qubit_spectroscopy_fine.xlsx`, `qubit_fit.json` | `fig_qubit_wide.pdf`, `fig_qubit_fit.pdf` |
| `figures_section3.py` | Fits the Rabi oscillations, separates states 0 and 1, and fits the train of π pulses | from `SECTION3`: `rabi_time_sweep_<...>.xlsx`, `pi_pulse.json`, `single_shots_<...>.xlsx`, `discriminator.json`, `pi_train_<...>.xlsx`, `pi_train_fit_<...>.xlsx` | `fig_rabi.pdf`, `fig_discrimination.pdf`, `fig_pi_train.pdf` |
| `figures_section4.py` | Fits the T1, Ramsey and echo measurements | from `SECTION4`: `t1_sweep_<...>.xlsx`, `ramsey_sweep_<...>.xlsx`, `echo_sweep_<...>.xlsx`, `discrimination_<...>.xlsx`, `t1_result.json`, `t2star_result.json`, `t2_result.json`, `qubit_fit.json` | `fig_t1.pdf`, `fig_ramsey.pdf`, `fig_echo.pdf` |
| `figures_section5.py` | Draws the wide scan of the 1-2 transition and fits the 1-2 and 0-1 lines | from `SECTION5`: `f12_wide_scan_<...>.xlsx`, `f12_fine_scan_<...>.xlsx`, `f12_results_<...>.xlsx` | `fig_f12_wide.pdf`, `fig_f12_fit.pdf` |

## SECTION2: readout resonator and qubit spectroscopy

`SECTION2.ipynb`
- **Description:** finds the readout resonators, fits the one of Q2, and then finds and fits the line of the qubit.
- **Inputs:** `config_qolab.py`. The analysis cells read the data files below.
- **Outputs:** the files below, a summary table (`section2_summary.xlsx`) and a picture of each analysis (PNG).

| Data file | What is in it |
|---|---|
| `feedline_sweep_wide.xlsx` | measurement: wide scan of the readout frequency |
| `resonator_candidates.xlsx` | the resonators we found, and the qubit of each one |
| `chosen_resonator.json` | the resonator of Q2 |
| `resonator_fine_sweep.xlsx` | measurement: fine scan around the resonator of Q2 |
| `resonator_fit.json` | results of the resonator fit |
| `calibrated_params.json` | the readout frequency for all the next measurements |
| `qubit_spectroscopy_wide.xlsx` | measurement: wide scan of the drive frequency |
| `qubit_peak.json` | the line we chose in the wide scan |
| `qubit_spectroscopy_fine.xlsx` | measurement: fine scan around this line |
| `qubit_fit.json` | the qubit frequency and linewidth |

## SECTION3: Rabi oscillations, state discrimination and π pulse fidelity

`SECTION3.ipynb`
- **Description:** calibrates the π pulse with Rabi oscillations, finds the line that separates states 0 and 1, and measures the fidelity of the π pulse with a train of pulses.
- **Inputs:** `config_qolab.py`, `calibrated_params.json` and `qubit_fit.json`. The analysis cells read the data files below.
- **Outputs:** the other files below, tables of the results (`rabi_analysis_<...>.xlsx`, `discrimination_<...>.xlsx`) and a picture of each analysis (PNG).

| Data file | What is in it |
|---|---|
| `calibrated_params.json`, `qubit_fit.json` | the readout and qubit frequencies, copied from section 2 |
| `rabi_time_sweep_<...>.xlsx` | measurement: Rabi oscillations |
| `pi_pulse.json` | length and amplitude of the π and π/2 pulses |
| `single_shots_<...>.xlsx` | measurement: 10,000 single shots of each state |
| `discriminator.json` | the line that separates the two states |
| `pi_train_<...>.xlsx` | measurement: up to 150 π pulses in a row |
| `pi_train_fit_<...>.xlsx` | results of the fit of the π pulse train |

## SECTION4: T1, T2\* and T2 (echo)

`SECTION4.ipynb`
- **Description:** measures T1, T2\* (Ramsey) and T2 (echo), and compares them with each other and with the length of the π pulse.
- **Inputs:** `config_qolab.py`, `calibrated_params.json`, `qubit_fit.json`, `pi_pulse.json`, `rabi_analysis_<...>.xlsx` and `discrimination_<...>.xlsx`. The analysis cells also read the measurements below.
- **Outputs:** the measurement and result files below, tables of the results (`t1_analysis_<...>.xlsx`, `ramsey_analysis_<...>.xlsx`, `echo_analysis_<...>.xlsx`, `timescales_<...>.xlsx`) and a picture of each analysis (PNG).

`echo_oscillation_fit.ipynb`
- **Description:** fits the echo again with a small oscillation added, to see how much T2 changes. It uses the echo of the paper and two earlier echo measurements.
- **Inputs:** the three `echo_analysis_<...>.xlsx` files.
- **Outputs:** `echo_oscillation_fit.png`.

| Data file | What is in it |
|---|---|
| `calibrated_params.json`, `qubit_fit.json` | the readout and qubit frequencies, copied from section 2 |
| `pi_pulse.json` | the π and π/2 pulses, copied from section 3 |
| `rabi_analysis_<...>.xlsx` | results of the Rabi fit, copied from section 3 |
| `discrimination_<...>.xlsx` | the centers of states 0 and 1, copied from section 3 |
| `t1_sweep_<...>.xlsx` | measurement: T1 |
| `ramsey_sweep_<...>.xlsx` | measurement: Ramsey |
| `echo_sweep_<...>.xlsx` | measurement: echo |
| `t1_result.json`, `t2star_result.json`, `t2_result.json` | T1, T2\* and T2 with their errors |
| `echo_analysis_<...>.xlsx` | results of the echo fit, one file for each of the three echo measurements |

## SECTION5: spectroscopy of the 1-2 transition

`section5.ipynb`
- **Description:** finds the transition from state 1 to state 2, and calculates the anharmonicity, E_C and E_J.
- **Inputs:** `config_qolab.py`, `calibrated_params.json`, `qubit_fit.json` and `pi_pulse.json`. The analysis cells read the measurements below.
- **Outputs:** the scans and the results below, and a picture of each analysis (PNG).

| Data file | What is in it |
|---|---|
| `calibrated_params.json`, `qubit_fit.json` | the readout and qubit frequencies, copied from section 2 |
| `pi_pulse.json` | the π pulse, copied from section 3 |
| `f12_wide_scan_<...>.xlsx` | measurement: wide scan to find the 1-2 line |
| `f12_fine_scan_<...>.xlsx` | measurement: fine scan around the 1-2 and 0-1 lines |
| `f12_results_<...>.xlsx` | the two frequencies, E_C and E_J |
| `pi_amp_test_<...>.xlsx` | measurement: test of the amplitude of the π pulse for this section |
