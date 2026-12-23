# Neural-GPS

**Noise-Robust and Coverage-Aware Causal Bayesian Decoding of Hippocampal Place-Cell Ensembles During Spatial Navigation**

Ali Taghizadeh — Department of Mathematics and Computer Science, Amirkabir University of Technology (Tehran Polytechnic)  
Contact: `alitaghi8308@gmail.com`

> 📄 **Full methodology, derivations, and discussion:** **[Read the complete manuscript →](paper/journal/Manuscript.pdf)**

---

## Overview

This repository provides the code, experimental outputs, and LaTeX manuscript for a three-stage study of **strictly causal** spatial decoding from hippocampal CA1 place-cell ensembles under two practical constraints of closed-loop neural interfaces:

1. **Unmodeled background spikes:** Exact Poisson Bayesian filters suffer posterior jumps and overconfidence under unexpected spikes. We evaluate an online **Dead-Zone Gated Noise-Robust Likelihood (NR-Bayes)**—in both global and per-unit forms—that stays inactive on clean data and requires **zero retraining**.
2. **Limited neuron budgets:** Marginal spatial-information ranking (Skaggs) selects redundant cells with overlapping fields. We evaluate **Submodular Fisher-Information (SFI)** coverage-aware neuron selection across aggressive pruning budgets.

The pipeline spans three stages:

- **Stage I (`src/phase1_simulation.py`):** 10-seed 2D synthetic place-cell benchmark diagnosing drift, pruning, and unmodeled-noise failure modes under known ground truth.
- **Stage II (`src/phase2_real_ca1.py`):** Causal decoding, SFI pruning, and homogeneous noise benchmarks on real rat CA1 recordings (`DANDI:000044`, 4 rats, 229 pyramidal units) against causal Ridge, MLP, Kalman, GRU, and Naive Bayes baselines.
- **Stage III (`src/phase3_ablation.py`):** Fixed-floor likelihood ablations, $\kappa$-sensitivity sweeps, 95% HPD uncertainty calibration under noise, and heterogeneous channel contamination (20% and 40% corrupted units).

---

## Key Results (`DANDI:000044`, $n = 4$ Rats)

### Clean & Homogeneous Noise Decoding (Zero Retraining)

| Decoder | Clean RMSE (cm) | Clean Median (cm) | Clean 95% HPD | 2 Hz Noise RMSE | 5 Hz Noise RMSE (HPD) | 10 Hz Noise RMSE (HPD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NR-Bayes (Dead-Zone, $\kappa=1.5$)** | 51.91 | 17.87 | 91.0% | **59.43** | **64.16** (**93.0%**) | **67.77** (**94.0%**) |
| **Std-Bayes (Exact Poisson)** | 51.23 | **16.02** | **91.1%** | 67.81 | 75.89 (55.8%) | 79.62 (34.4%) |
| **Causal MLP** | **50.45** | 25.12 | — | 75.29 | 87.22 | 102.57 |
| **Causal Ridge** | 55.88 | 38.86 | — | 63.75 | 77.52 | 94.54 |
| **Causal Kalman** | 57.51 | 35.51 | — | 67.70 | 87.22 | 101.85 |
| **Causal GRU** | 58.02 | 34.61 | — | 72.53 | 84.44 | 92.79 |

### Heterogeneous Channel Contamination (Localized Noise)

| Corrupted Units | Noise Rate | NR-Bayes (Per-Unit) RMSE / HPD | NR-Bayes (Global) RMSE / HPD | Std-Bayes RMSE / HPD | Causal MLP RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **20%** | 10 Hz | **55.58 cm** / **93.3%** | 64.90 cm / 85.7% | 73.31 cm / 65.4% | — |
| **20%** | 20 Hz | **54.31 cm** / **94.2%** | 75.57 cm / 71.7% | 80.49 cm / 39.7% | 103.02 cm |
| **40%** | 10 Hz | **59.64 cm** / **92.6%** | 70.47 cm / 84.8% | 76.81 cm / 54.4% | — |
| **40%** | 20 Hz | **58.51 cm** / **94.4%** | 79.12 cm / 76.3% | 86.70 cm / 28.4% | 110.43 cm |

- **Fixed-Floor Ablation:** Static floors perform well only when matched to the true noise rate and degrade severely on mismatched or clean data (e.g., Fixed 5.0 Hz on clean data: `70.60 cm` RMSE, `83.5%` HPD).
- **SFI Pruning:** Coverage-aware selection improves worst-case spatial Fisher information (6–10× on the 2D arena) and lowers median error under strong pruning (`23.37` vs. `28.77 cm` at 40% units), while trading off slightly higher RMSE (`63.90` vs. `58.89 cm` at 20%).

---

## Repository Structure

```text
Neural-GPS/
├── README.md
├── requirements.txt
├── src/
│   ├── phase1_simulation.py     # Stage I: 10-seed 2D synthetic benchmark
│   ├── phase2_real_ca1.py       # Stage II: Real CA1 (DANDI:000044) benchmarks
│   └── phase3_ablation.py       # Stage III: Ablations, HPD coverage & localized noise
├── outputs/
│   ├── phase1_sim/              # Stage I figures and metrics
│   ├── phase2_real/             # Stage II figures and logs
│   └── phase3/                  # Stage III figures and audit reports
└── paper/
    ├── neural_gps.tex
    ├── references.bib
    └── journal/
        ├── Manuscript.tex       # Final manuscript source
        ├── references.bib       # Verified BibTeX bibliography
        └── fig*.pdf             # Vector publication figures    
```
        

---

## Dataset

Real electrophysiology experiments use the public **Grosmark & Buzsáki** rat CA1 dataset ([DANDI:000044](https://www.google.com/search?q=https%3A%2F%2Fdandiarchive.org%2Fdandiset%2F000044), version `0.210812.1516`), evaluating four independent sessions (229 pyramidal units total) under a strict 70/30 chronological split (`0.05 s` bins):

- **1D linear track:** `Buddy-06272013` (45 units), `Cicero-09012014` (45 units), `Gatsby-08022013` (51 units)
- **2D circular arena:** `Achilles-11012013` (88 units)

Download via the DANDI CLI:

```bash
pip install dandi
dandi download https://dandiarchive.org/dandiset/000044/0.210812.1516
```

---

## Usage

### Setup

```bash
git clone https://github.com/alitkbbl/Neural-GPS.git
cd Neural-GPS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Experiments

```bash
python3 src/phase1_simulation.py
python3 src/phase2_real_ca1.py
python3 src/phase3_ablation.py
```

### Compile Manuscript

```bash
cd paper/journal
pdflatex Manuscript.tex && bibtex Manuscript && pdflatex Manuscript.tex && pdflatex Manuscript.tex
```

---

## Citation

```bibtex
@misc{taghizadeh2026neuralgps,
  title  = {Noise-Robust and Coverage-Aware Causal Bayesian Decoding of Hippocampal Place-Cell Ensembles During Spatial Navigation},
  author = {Taghizadeh, Ali},
  year   = {2026},
  url    = {https://github.com/alitkbbl/Neural-GPS}
}
```

When using the real hippocampal recordings, please also cite Grosmark & Buzsáki (2016, *Science*, 351:1440–1443) and `DANDI:000044` (v0.210812.1516).

---

## Contact

Ali Taghizadeh — `alitaghi8308@gmail.com`
