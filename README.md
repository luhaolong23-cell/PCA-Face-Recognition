# PCA Face Recognition Project

This repository packages an Olivetti faces PCA experiment into a small, repeatable project that can be run from the command line.

## What the project does

- Loads the Olivetti faces dataset from `scikit-learn`
- Standardizes the training split before PCA
- Compares multiple PCA dimensions
- Benchmarks four classifiers on the same PCA features:
  - `DecisionTree`
  - `RandomForest`
  - `LinearSVM`
  - `RBFSVM`
- Optionally runs `GridSearchCV` on the reference PCA dimension
- Saves plots, reports, summary data, and the best model artifact

## Repository layout

```text
.
├── pca_face_recognition_project.py
├── requirements.txt
└── notebooks/
    ├── olivetti_pca_exploration.ipynb
    └── olivetti_pca_variance_notes.ipynb
```

## Requirements

- Python 3.10+
- Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

Default run:

```bash
python pca_face_recognition_project.py
```

Run with custom PCA dimensions:

```bash
python pca_face_recognition_project.py --components 10 20 40 60 80 100 120 150 180
```

Run parameter tuning:

```bash
python pca_face_recognition_project.py --run-grid-search
```

Use the best RBF SVM result as the detailed evaluation reference dimension:

```bash
python pca_face_recognition_project.py --reference-strategy best_rbf
```

Reduce grid-search cost:

```bash
python pca_face_recognition_project.py --run-grid-search --grid-search-cv 3
```

## Generated outputs

The script writes generated files to `outputs/` by default:

- `component_sweep_results.csv`
- `grid_search_results.csv` when tuning is enabled
- `summary.json`
- `figures/`
- `reports/`
- `models/best_model.joblib`

These generated artifacts are intentionally ignored by Git.

## Notes

- The notebooks in `notebooks/` are exploratory companions to the main script.
- The repository does not commit caches, checkpoints, or generated experiment outputs.
