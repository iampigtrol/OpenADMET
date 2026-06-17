<div align="center">

# 🧪 OpenADMET

**Molecular Property Prediction with GNNs, Gradient Boosting & Bayesian Optimisation**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

</div>

---

## 📖 Overview

**OpenADMET** is a cheminformatics pipeline for predicting **ADMET** (Absorption, Distribution,
Metabolism, Excretion, Toxicity) molecular properties from chemical structures.

The project benchmarks and ensembles three complementary modelling families:

| Approach | Algorithm | Tuning |
|---|---|---|
| **Gradient Boosting** | XGBoost · LightGBM · CatBoost | Optuna (Bayesian HPO) |
| **Graph Neural Networks** | PyTorch Geometric | Manual / Grid |
| **Ensemble** | Voting Regressor (multi-task) | — |

Molecular features are computed with **RDKit** (Morgan fingerprints, physicochemical descriptors).

---

## 🗂️ Repository Structure

```
OpenADMET/
├── data/
│   ├── raw/                    # Input CSVs (train / test-blinded) — not versioned
│   └── predictions/            # Model output CSVs — not versioned
│
├── models/
│   ├── baseline/               # Default hyperparameters & initial results
│   ├── tuned/                  # Post-HPO artefacts (Grid / Manual)
│   ├── optuna/                 # Optuna study outputs (Bayesian HPO)
│   └── gnn/                    # GNN weights & evaluation results
│
├── notebooks/
│   ├── 01_baseline_exploration.ipynb   # Initial EDA + baseline GB models
│   ├── 02_correlated_training.ipynb    # Correlated multi-target training
│   ├── 03_same_parameters.ipynb        # Shared-parameter multi-task study
│   ├── optuna/
│   │   ├── 04_optuna_solo_tuning.ipynb     # Single-target Optuna HPO
│   │   └── 05_optuna_multi_tuning.ipynb    # Multi-target Optuna HPO
│   └── gnn/
│       ├── 06_gnn_training_v1.ipynb    # GCN baseline
│       └── 07_gnn_training_v2.ipynb    # GCN improved architecture
│
└── src/
    ├── features/
    │   └── molecular_features.py   # Morgan FP + physicochemical descriptors
    ├── models/
    │   ├── gradient_boosting.py    # XGB / LGBM / CatBoost unified wrapper
    │   └── gnn.py                  # PyTorch Geometric GCN architecture
    └── utils/
        └── paths.py                # Dynamic project-root resolution (pathlib)
```

---

## ⚙️ Tech Stack

| Layer | Library |
|---|---|
| **Cheminformatics** | RDKit |
| **ML Framework** | Scikit-learn, XGBoost, LightGBM, CatBoost |
| **Deep Learning** | PyTorch, PyTorch Geometric |
| **HPO** | Optuna |
| **Data** | Pandas, NumPy |
| **Dev environment** | JupyterLab, Black, isort |

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/OpenADMET.git
cd OpenADMET
```

### 2. Create the environment
```bash
# With Conda (recommended)
conda env create -f environment.yml
conda activate openadmet

# Or with pip
pip install -r requirements.txt
```

### 3. Place your data
```
data/raw/expansion_data_train.csv
data/raw/expansion_data_test_blinded.csv
```

> ⚠️ Raw data and model artefacts are excluded from version control (`.gitignore`).
> Use [DVC](https://dvc.org/) or [Git LFS](https://git-lfs.com/) for large-file tracking.

### 4. Run the notebooks in order
```bash
jupyter lab notebooks/01_baseline_exploration.ipynb
```

### 5. Use the path helper in any notebook
```python
# Cell 0 — always paste this at the top of every notebook
import sys
from pathlib import Path
sys.path.insert(0, str(Path().resolve().parent.parent))  # reach project root

from src.utils.paths import ROOT, DATA_DIR, MODEL_DIR, PRED_DIR

import pandas as pd
df_train = pd.read_csv(DATA_DIR / "expansion_data_train.csv")
```

---

## 📊 Results Summary

| Model | RMSE (Binding) | RMSE (Clearance) | Notes |
|---|---|---|---|
| Baseline GB | — | — | Default hyperparameters |
| Tuned GB (Optuna) | — | — | 100-trial Bayesian HPO |
| GNN v1 | — | — | GCN, 3 layers, global mean pool |
| GNN v2 | — | — | Improved architecture |
| Voting Ensemble | — | — | Best single submission |

---

## 🔬 Experiment Tracking

Hyperparameter search is managed by **Optuna**. Each study is persisted as a `.pkl`
artefact under `models/optuna/`. To inspect a study:

```python
import pickle

with open("models/optuna/best_params_optuna.pkl", "rb") as f:
    params = pickle.load(f)
print(params)
```

> For experiment logging at scale, consider integrating [MLflow](https://mlflow.org/)
> or [Weights & Biases](https://wandb.ai/).

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch (`git checkout -b feat/scaffold-split`)
3. Commit with [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`)
4. Push and open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
