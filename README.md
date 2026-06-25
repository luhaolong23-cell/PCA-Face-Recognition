# PCA Face Recognition Project

This repository packages an Olivetti faces PCA experiment into a small, repeatable project that can be run from the command line.

It compares how different PCA dimensions affect face-recognition performance on the Olivetti faces dataset and saves plots, reports, and model artifacts for later review.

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
├── assets/
│   ├── accuracy_vs_components.png
│   └── top_eigenfaces.png
├── examples/
│   └── summary_smoke.json
├── notebooks/
│   ├── olivetti_pca_exploration.ipynb
│   └── olivetti_pca_variance_notes.ipynb
├── pca_face_recognition_project.py
├── requirements.txt
└── README.md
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

## Example results

The repository includes a lightweight smoke-run summary in [examples/summary_smoke.json](examples/summary_smoke.json).

From that sample run:

- The dataset contains `400` images from `40` people.
- Reaching `95%` cumulative explained variance required `110` principal components.
- The best model in the small component sweep was `RBFSVM` at `20` components with `0.95` test accuracy.
- The best detailed evaluation result was `LinearSVM` at `110` components with `0.975` test accuracy.

### Accuracy vs. PCA components

![Accuracy vs PCA components](assets/accuracy_vs_components.png)

### Top eigenfaces

![Top eigenfaces](assets/top_eigenfaces.png)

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
- The committed `assets/` and `examples/` files are curated samples for GitHub display, not the full experiment output.
- The repository does not commit caches, checkpoints, or generated experiment outputs.
