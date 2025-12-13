# PhaseOrderingPrediction - Done As part of Project Work 

Predicting phase-separation morphologies in fluids near phase transitions using machine learning 

Project repository:
https://github.com/achays/PhaseOrderingPrediction

Related project (solar cell simulator mentioned in the report):
https://github.com/achays/SolarCellSimulatorApp

---

## Overview

This repository contains code, data loaders and notebooks to explore and predict phase-separation morphologies that form during phase transitions in fluids. Instead of running expensive microscopic simulations (e.g., lattice Boltzmann, molecular dynamics), we use supervised machine learning classifiers to learn phase diagrams and decision boundaries that map control parameters to morphological classes.

The target problem in this work:
- Predict the 2D phase (morphology) of a fluid sample as a function of two control parameters (v, vt) where vt relates to a moving cooling source and v is another control parameter. The morphological classes include:
  - stripe-rightward
  - stripe-leftward
  - stripe-vertical
  - moon
  - circle

We treat the task as a 5-class classification problem and explore multiple ML models to obtain decision boundaries and visualize phase diagrams.

---

## Motivation

Phase transitions and phase separation are fundamental in condensed matter physics and have applications in nanotechnology, oil extraction, colloids, drug delivery and many other areas. Simulating phase separation at microscopic scales is computationally expensive. Using ML approaches to predict morphological outcomes can reduce computational cost and provide tools for rapid exploration of parameter space and experimental design.

This project explores how well ML classifiers (k-NN, SVM, Random Forest, XGBoost, MLP, Naive Bayes, etc.) can learn and reproduce phase diagrams from sampled points and how different hyperparameters affect decision boundaries.

---

## Contents of this repository

- data/                    — sample input files (coordinate pairs for each class) (if present)
- notebooks/               — Jupyter notebooks used for experiments and visualizations
- scripts/                 — command-line scripts to train models, evaluate and visualize results
- models/                  — saved model artifacts (optional)
- results/                 — generated decision-boundary plots and images
- README.md                — this file

(Actual folder names may differ; check repository root for exact layout.)

---

## Data format

Input data for each morphological class is expected as a plain text or CSV file containing 2D coordinate points (v, vt). Typical format:

- Two columns: first column `v`, second column `vt` (whitespace- or comma-separated)
- Optional header line (loader will try to skip a header if present)
- Each file corresponds to one class; the loader assigns the class label according to filename or a mapping provided in code

Example (v vt):
0.12 0.05
0.15 0.07
...

The training pipeline concatenates points from all class files into:
- X: N x 2 array of features (v, vt)
- y: N vector of integer class labels

---

## Models implemented / explored

The repository contains implementations and experiment notebooks for the following classifiers:

- k-Nearest Neighbors (kNN) — tune k and distance metric (euclidean, manhattan)
- Support Vector Classifier (SVC) — kernels (rbf, linear, poly), C parameter; RBF often gives smooth boundaries
- Random Forest (RF) — vary tree depth and number of estimators
- Gradient Boosting (XGBoost) — tune max depth and number of estimators
- Multi-Layer Perceptron (MLP) — vary hidden layer sizes and activation (relu, tanh, logistic)
- Naive Bayes (GaussianNB / BernoulliNB) — vary smoothing/alpha
- Decision Trees — single-tree baselines

For each model we:
- Train on the supplied labeled (v, vt) points
- Create a dense 2D grid over the parameter domain (e.g., v ∈ [0, 2], vt ∈ [0, 1])
- Predict classes over the grid
- Plot decision regions together with training points to visualize learned phase diagrams

---

## Example usage

1) Create a Python virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

If there's no requirements.txt, typical dependencies are:
- numpy
- scipy
- pandas
- scikit-learn
- matplotlib
- seaborn
- xgboost
- jupyterlab (optional)

2) Load data and run a notebook:
Open the main analysis notebook in `notebooks/` (e.g., `notebooks/phase_classification.ipynb`) and run cells to load data, train models and produce decision-boundary plots.

3) Command-line (example script):
If present, run a training script like:

```bash
python scripts/train_and_plot.py --data-dir data/ --model knn --k 1 --metric euclidean --out-dir results/
```

This script (example semantics) would:
- Read files from `data/` (mapping from filenames to class labels may be in the script)
- Train the specified model
- Generate a grid and predict classes
- Save plotted decision-boundary PNG(s) in `results/`

Adjust arguments for different models and hyperparameters (see script help).

---

## Reproducing figures in the report

The experiments in the accompanying report changed hyperparameters for each model to study their effects on decision boundaries:

- kNN: explored k and metrics (manhattan, euclidean). Found k=1 and Manhattan/Euclidean performed well.
- SVC: tried kernels {linear, rbf, poly} and C ∈ {0.1, 1, 10, 100}. RBF gave the smoothest boundaries in many cases.
- Random Forest: varied max depth and number of estimators; increasing depth and trees produced more complex partitions.
- XGBoost: varied max depth and number of trees; decision maps were sometimes less smooth than SVC.
- MLP: varied hidden layer sizes and activations; ReLU often performed well.
- Naive Bayes: tested smoothing and alpha; often less informative for this task.

To reproduce the decision-boundary plots:
- Ensure your data files for each class are available under `data/`
- Run the corresponding notebook cell or script that trains a model and uses a dense grid (e.g., dx = 0.01) to generate predictions and visualizations
- Output images are saved to `results/` (e.g., `knn_decision_boundaries.png`, `svc_rbf_C1.png`)

---

## Notes and implementation details

- Data loaders attempt to skip header lines and malformed rows. Each file should contain at least a few points per class.
- Grid domain used in experiments: v ∈ [0, 2], vt ∈ [0, 1] (adjustable)
- Visualization uses matplotlib with alpha blending and distinct colors/markers per class
- When using tree-based models, decision boundaries are piecewise-constant and may appear jagged. SVM (with RBF) produces smoother boundaries but may be less locally accurate in sparse regions.
- The pipeline is intentionally modular to allow swapping models and tuning hyperparameters easily.

---

## Results and conclusions (summary from experiments)

- Random Forests, k-NN and Gradient Boosting were interesting and often captured complex partitions well.
- SVM with RBF kernel produced the smoothest boundaries but could be ambiguous in some parameter regions.
- MLP with ReLU and tuned hidden layers offered a reasonable balance of smoothness and local detail.
- Naive Bayes produced poor/uninformative boundaries for this task.
- Overall, ML models can reproduce phase diagrams and provide a fast alternative to heavy microscopic simulation for exploratory studies.

---

## How to contribute

- Add new datasets (real or simulated) in `data/` and update loaders accordingly.
- Add parameter sweep notebooks or scripts to automate hyperparameter grids and generate summary figures.
- Improve data validation and standardize file naming / metadata (e.g., include JSON manifest mapping filenames to class labels).
- Add unit tests for loaders and core training utilities.

If you want to contribute, please open an issue or submit a pull request on this repository. Contact: GitHub user `achays`.

---

## References

- Standard ML libraries and documentation (scikit-learn, XGBoost)
- Background material on phase separation and phase ordering in condensed matter physics

---

## License

If you would like this project to be open-source, consider adding a LICENSE file (MIT or similar). If no license file is present, the repository currently has no explicit license.

---

If you want, I can:
- generate a requirements.txt from the notebooks,
- add example scripts for training and visualization,
- create a CONTRIBUTING.md and LICENSE file,
- or produce a short quickstart notebook that runs one model end-to-end (data → train → plot).

Tell me which of the above you'd like next and I will add it to the repo or show content here.
