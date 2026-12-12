# ROAM-Care

Code for the paper **"ROAM-Care: Conformal Outage-Aware Contextual Bandit Radio Selection for Seamless Multi-Protocol
Connectivity of Ambulatory Patients"**.

ROAM-Care chooses among BLE, Thread, LoRaWAN and NB-IoT (seven radio/power-setting arms) for a body-worn sensor. A
neural-linear Thompson-sampling selector picks the arm. It may only choose radios whose split-conformal upper bound on
the 30-s outage fraction stays within a clinical budget beta. Radio changes are made make-before-break.

All results in the paper come from replaying measured traces with synthetic pedestrian mobility. No hardware prototype
was used.

## Files (single flat folder)

| File | Purpose |
|---|---|
| `radios.py` | Radio constants, arms, LoRa time on air, NB-IoT repetitions, packet energy, PER model |
| `traces.py` | Loads the measured traces (LoRaWAN Antwerp, NB-IoT Oslo/Rome, UCI BLE); falls back to synthetic models if they are missing |
| `prep_nbiot.py` | Converts the NB-IoT drive-test spreadsheets to `data/nbiot_serving.csv` |
| `env.py` | Route generator: home, street, clinic, optional return; indoor 2.4 GHz model, shadowing, body blockage, basement |
| `sim.py` | Second-by-second simulator: probes, context features, traffic, switching (MBB/BBM), energy accounting, window cost |
| `conformal.py` | Gradient-boosted quantile regressors and split / Mondrian conformal outage bounds |
| `policies.py` | RSSI-threshold, LinUCB, DQN, neural-linear TS, ROAM-Care, Conformal+priority, fixed NB-IoT |
| `run_experiments.py` | One seed: routes, bounds, coverage, all policies, beta / threshold sweeps, timing |
| `sens_alpha.py` | Sensitivity of ROAM-Care and Conformal+priority to alpha |
| `calib_size.py` | Coverage against the number of calibration routes |
| `trace_example.py` | Records one example route for the trace figure |
| `aggregate.py` | Means, 95% t intervals, Holm-corrected Wilcoxon tests, Cliff's delta, paired bootstrap, coverage, sweeps |
| `make_extra.py` | Data-derived summary values used in the text |
| `figures.py` | All result figures (grayscale) |
| `results_summary.json`, `extra.json` | Aggregated results of the five seeds used in the paper |
| `fig_*.png` | Figures of the paper |

## Data

Download the public datasets into a folder named `data/` next to the scripts. Or set `ROAM_DATA` to another location.

* NB-IoT drive tests (De Nardis et al.), Zenodo, doi:10.5281/zenodo.7674299. Unzip `NB-IoT_dataset.zip` into
  `data/`, then run `python prep_nbiot.py`.
* LoRaWAN Antwerp 2019 (Aernouts et al.), Zenodo, doi:10.5281/zenodo.3904158. Place
  `lorawan_antwerp_2019_dataset.csv` in `data/`.
* UCI BLE RSSI dataset 586, doi:10.24432/C5B62T. Unzip it anywhere under `data/`; the file `raw_rssi.csv` is found
  recursively.

## Reproduce

```bash
pip install -r requirements.txt
python prep_nbiot.py
for s in 0 1 2 3 4; do python run_experiments.py $s out; done   # about 10-15 min per seed on one core
python sens_alpha.py 0 1 2
python calib_size.py 0 1
python trace_example.py
python aggregate.py out
python make_extra.py
python figures.py
```

Main settings: alpha = 0.2, beta = 0.2, eta = 0.5, switching penalty 0.1 and confirmation over 2 decisions. They were
chosen on a separate pilot seed. Each seed uses 200 training, 100 calibration and 150 test routes.

## Results

These are the five-seed means; see `results_summary.json`.

* ROAM-Care: outage 0.438% of route time, 10.7 switches/h, 26.6 mJ per delivered report.
* RSSI-threshold: outage 0.947%, 15.4 switches/h, 18.3 mJ.
* Conformal+priority (same filter, fixed cheapest-first order): outage 0.471%, 18.1 mJ.
* Joint coverage of the conformal bounds at alpha = 0.2: 0.934 (nominal 0.8).

## Citation and availability

Release v.0.0.1: https://github.com/research2441-tech/ROAM-Care_code
