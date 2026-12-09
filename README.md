# Dirtify

**Dirtify** is a Python tool suite for systematically evaluating the sensitivity of machine learning models to data quality errors. It implements the **Error Sensitivity Profile (ESP)** framework, which quantifies how model performance changes as data corruption increases — revealing whether a model degrades gracefully, collapses abruptly, or even improves under certain error types.


## What is ESP?

The **Error Sensitivity Profile** characterises the relationship between data corruption and model performance through three complementary components:

| Component | Description |
|-----------|-------------|
| **EPC** — Error Performance Correlation | Global linear trend between corruption level and performance |
| **AEPC** — Area under the Error–Performance Curve | Cumulative deviation from baseline across all corruption levels |
| **Slope vector** | Local regime structure: thresholds, turning points, saturation effects |

A positive AEPC means corruption *improves* model performance relative to the clean baseline — a counterintuitive but empirically documented phenomenon. A negative AEPC indicates degradation.

![ESP canonical representation](canonical_profile_aepc.jpg)

---

## Architecture

Dirtify consists of three loosely coupled tools:

```
┌─────────────────┐     JSON config     ┌─────────────────┐     results     ┌──────────────────┐
│   Configurator  │ ─────────────────▶  │     Trainer     │ ──────────────▶ │   ESP Builder    │
│                 │                     │                 │                 │                  │
│ Define error    │                     │ Inject errors   │                 │ Compute EPC,     │
│ strategy via    │                     │ via PuckTrick   │                 │ AEPC, slopes     │
│ wizard UI       │                     │ Train models    │                 │ Plot & cluster   │
│                 │                     │ via scikit-learn│                 │ ESP curves       │
└─────────────────┘                     └─────────────────┘                 └──────────────────┘
```

Data corruption is injected via [PuckTrick](https://github.com/andreamaurino/pucktrick), which supports five error types:

| Error type | Mechanism |
|------------|-----------|
| **Outlier** | Values replaced by $\bar{X} \pm 3\sigma$ boundaries (3-sigma method) |
| **Missing** | Values replaced by NaN (MCAR) |
| **Duplicate** | Rows copied and appended to training partition |
| **Noise** | Values randomly distorted within feature range |
| **Labels**| Swapping values

---

## Installation

```bash
git clone https://github.com/andeamaurino/dirtify.git
cd dirtify
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Python 3.11 is required.** The following package versions are pinned for compatibility:

```
scikit-learn==1.3.2
imbalanced-learn==0.11.0
pycaret==3.3.2
hdbscan==0.8.33
```

---

## Quick Start

### Step 1 — Configure your experiment

Choose or Save the dataset into the datasetRoot directory
Run the Configurator to define which dataset, task, models, error types, and features to analyse:

```bash
python Configurator.py
```

This produces a JSON configuration file (e.g., `./json/config_mydata.json`) that specifies the full experimental grid.

### Step 2 — Generate the dirty datasets

```bash
python generate_dirty.py --config ./json/config_mydata.json --runs 20
```

For each run the clean dataset is split once into train/test (`test_size=0.2`, `random_state=run`, or the `testset` named in the JSON). The test set is saved once per run and stays clean. Errors are injected only into the training set, one level after another (pucktrick `extended` mode), with a fixed seed per run and experiment. The result is laid out like this:

```
dirty/mydata/manifest.json
dirty/mydata/run_00/train.csv            # clean baseline
dirty/mydata/run_00/test.csv             # shared by every experiment of the run
dirty/mydata/run_00/<errorType>/<feature>/p020.csv, p040.csv, ...
```

### Step 3 — Run the experiments

```bash
python run_experiments.py dirty/mydata ./json/config_mydata.json --workers 8
```

This trains every model on the clean baseline and on each saved dirty dataset, evaluates it on the run's test set, and writes `./experiments/experiments_mydata.csv`. Progress is checkpointed for each experiment and level, so you can resume an interrupted job by launching it again. The JSON must be the same one used in Step 2; otherwise the tool stops.

The legacy `python Trainer.py ./json/config_mydata.json` still injects errors and trains in a single step.

### Step 4 — Compute and visualise the ESP

```bash
python ESP_Builder.py --experiments ./experiments/experiments_mydata.csv --metric F1_Macro --aepc 0.05
```

Use `--recompute` to ignore cached curves in `CurveData/`. Cached curves are recomputed automatically when the experiments CSV is newer. Use `--original` to give the clean dataset path for RMSE.

This produces:
- A CSV with significant ESP scenarios (filtered by Wilcoxon + BY-FDR + |AEPC| > threshold)
- ESP canonical plots for each significant scenario
- A cluster plot of ESP curve shapes


## Supported Models
### Classification (via PyCaret)
 
| Label | Model |
|-------|-------|
| SVM | SVM — Linear Kernel |
| ET | Extra Trees Classifier |
| RF | Random Forest Classifier |
| KN | K Neighbors Classifier |
| LDA | Linear Discriminant Analysis |
| MLP | Multilayer Perceptron Classifier |
| LR | Logistic Regression |
| NB | Naive Bayes |
| DT | Decision Tree Classifier |
| QDA | Quadratic Discriminant Analysis |
| SGD | Stochastic Gradient Descent Classifier |
| RC | Ridge Classifier |
| ADA | AdaBoost |
| XG | XGBoost |
 
### Clustering (via scikit-learn)
 
| Label | Model |
|-------|-------|
| KM | K-Means |
| HDB | HDBSCAN |
| GMM | Gaussian Mixture Model |
| BIRCH | BIRCH |
| HR | Hierarchical Clustering (Ward linkage) |
 

## List of selected features for ADBIS paper
The selected features per dataset are as follows:
### SatImage
top-4: F12attr, F24attr, Fattr, B14attr; middle-3 A13attr, Aattr, A19attr; bottom-3 C9attr, F30attr, Cattr. 
### Optdigits 
top-6 Attribute64, Attribute8, Attribute43, Attribute63, Attribute47, Attribute55; middle-3 Attribute30, Attribute35, Attribute4; bottom-3 Attribute24, Attribute25, Attribute17. 
(Note: bottom stratum omitted from Optdigits due to near-zero Laplacian Score variance; top stratum extended to 6 accordingly.) 
### DryBean
top-2 Area, ShapeFactor2; middle-2 Eccentricity, ShapeFactor1; bottom-3 Roundness, Extent, ShapeFactor4. 
### PenDigit 
top-4 Attribute14, Attribute8, Attribute16, Attribute6; middle-2 Attribute4, Attribute7; bottom-3 Attribute3, Attribute2, Attribute13.


## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Contact

Andrea Maurino — [andrea.maurino@unimib.it](mailto:andrea.maurino@unimib.it)  
Università degli Studi di Milano-Bicocca, Dipartimento di Informatica, Sistemistica e Comunicazione


