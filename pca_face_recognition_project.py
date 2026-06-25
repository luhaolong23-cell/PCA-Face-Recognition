#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class ExperimentConfig:
    components: tuple[int, ...]
    variance_levels: tuple[float, ...]
    test_size: float
    random_state: int
    reference_strategy: str
    run_grid_search: bool
    grid_search_cv: int
    grid_search_n_jobs: int
    grid_search_verbose: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a PCA face recognition project with model and dimension comparisons."
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory used to save figures, reports, and the best model.",
    )
    parser.add_argument(
        "--components",
        nargs="+",
        type=int,
        default=[10, 20, 40, 60, 80, 100, 120, 150],
        help="PCA component counts used for comparison experiments.",
    )
    parser.add_argument(
        "--variance-levels",
        nargs="+",
        type=float,
        default=[0.80, 0.90, 0.95, 0.99],
        help="Explained variance targets used to interpret the cumulative variance curve.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of the dataset reserved for testing.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible splits and models.",
    )
    parser.add_argument(
        "--reference-strategy",
        choices=["variance_95", "best_rbf"],
        default="variance_95",
        help="How to choose the detailed-evaluation PCA dimension.",
    )
    parser.add_argument(
        "--run-grid-search",
        action="store_true",
        help="Run GridSearchCV for selected models on the reference PCA dimension.",
    )
    parser.add_argument(
        "--grid-search-cv",
        type=int,
        default=5,
        help="Number of folds used by GridSearchCV.",
    )
    parser.add_argument(
        "--grid-search-n-jobs",
        type=int,
        default=-1,
        help="Number of parallel jobs used by GridSearchCV.",
    )
    parser.add_argument(
        "--grid-search-verbose",
        type=int,
        default=0,
        help="Verbosity level passed to GridSearchCV.",
    )
    return parser.parse_args()


def load_dataset(random_state: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dataset = fetch_olivetti_faces(shuffle=True, random_state=random_state)
    return dataset.data, dataset.target, dataset.images


def build_models(random_state: int) -> dict[str, BaseEstimator]:
    return {
        "DecisionTree": DecisionTreeClassifier(
            max_depth=20, min_samples_leaf=2, random_state=random_state
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=random_state
        ),
        "LinearSVM": LinearSVC(
            C=1.0, dual=False, max_iter=10000, random_state=random_state
        ),
        "RBFSVM": SVC(kernel="rbf", C=10.0, gamma="scale", random_state=random_state),
    }


def build_tuning_search_spaces(
    random_state: int,
) -> dict[str, tuple[BaseEstimator, dict[str, list[int | float | str | None]]]]:
    return {
        "DecisionTree": (
            DecisionTreeClassifier(random_state=random_state),
            {
                "max_depth": [10, 20, 30, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=random_state, n_jobs=-1),
            {
                "n_estimators": [100, 300],
                "max_depth": [None, 20, 40],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
            },
        ),
        "LinearSVM": (
            LinearSVC(dual=False, max_iter=50000, random_state=random_state),
            {
                "C": [0.1, 1.0, 10.0, 100.0],
            },
        ),
        "RBFSVM": (
            SVC(kernel="rbf", random_state=random_state),
            {
                "C": [0.1, 1.0, 10.0, 100.0],
                "gamma": ["scale", 0.001, 0.01, 0.1],
            },
        ),
    }


def ensure_output_dirs(output_dir: Path) -> dict[str, Path]:
    paths = {
        "root": output_dir,
        "figures": output_dir / "figures",
        "reports": output_dir / "reports",
        "models": output_dir / "models",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def save_dataset_samples(images: np.ndarray, labels: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i], cmap="gray")
        ax.set_title(f"Person {labels[i]}")
        ax.axis("off")
    fig.suptitle("Olivetti Face Samples")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_cumulative_variance_plot(
    cumulative_variance: np.ndarray,
    variance_to_components: dict[str, int],
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(1, len(cumulative_variance) + 1), cumulative_variance, linewidth=2)
    for level_str, component_count in variance_to_components.items():
        level = float(level_str)
        ax.axhline(level, linestyle="--", alpha=0.6)
        ax.axvline(component_count, linestyle="--", alpha=0.6)
        ax.text(
            component_count + 2,
            min(level + 0.01, 1.0),
            f"{int(level * 100)}% -> {component_count}",
            fontsize=9,
        )
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA cumulative explained variance")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_eigenfaces_plot(pca_full: PCA, image_shape: tuple[int, int], path: Path) -> None:
    eigenfaces = pca_full.components_[:16].reshape(-1, *image_shape)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        face = eigenfaces[i]
        face = (face - face.min()) / (face.max() - face.min() + 1e-12)
        ax.imshow(face, cmap="gray")
        ax.set_title(f"PC {i + 1}")
        ax.axis("off")
    fig.suptitle("Top 16 eigenfaces")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_reconstruction_plot(
    X_train_scaled: np.ndarray,
    sample_scaled: np.ndarray,
    scaler: StandardScaler,
    component_counts: tuple[int, ...],
    image_shape: tuple[int, int],
    random_state: int,
    path: Path,
) -> None:
    n_cols = len(component_counts) + 1
    fig, axes = plt.subplots(1, n_cols, figsize=(3 * n_cols, 3))
    sample_original = scaler.inverse_transform(sample_scaled.reshape(1, -1)).reshape(
        image_shape
    )
    axes[0].imshow(sample_original, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")

    for i, n_components in enumerate(component_counts, start=1):
        pca = PCA(n_components=n_components, random_state=random_state)
        pca.fit(X_train_scaled)
        sample_projected = pca.transform(sample_scaled.reshape(1, -1))
        reconstructed_scaled = pca.inverse_transform(sample_projected)
        reconstructed = scaler.inverse_transform(reconstructed_scaled).reshape(image_shape)
        axes[i].imshow(reconstructed, cmap="gray")
        axes[i].set_title(f"Reconstruct\nn={n_components}")
        axes[i].axis("off")

    fig.suptitle("Single-image PCA reconstruction")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_component_sweep(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    components: tuple[int, ...],
    random_state: int,
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []

    for n_components in components:
        pca = PCA(n_components=n_components, random_state=random_state)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)
        explained_variance = float(np.sum(pca.explained_variance_ratio_))

        for model_name, model in build_models(random_state).items():
            start = perf_counter()
            model.fit(X_train_pca, y_train)
            train_seconds = perf_counter() - start

            start = perf_counter()
            predictions = model.predict(X_test_pca)
            predict_seconds = perf_counter() - start

            rows.append(
                {
                    "model": model_name,
                    "n_components": n_components,
                    "explained_variance": explained_variance,
                    "accuracy": float(accuracy_score(y_test, predictions)),
                    "train_seconds": train_seconds,
                    "predict_seconds": predict_seconds,
                }
            )

    return rows


def save_results_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    fieldnames = [
        "model",
        "n_components",
        "explained_variance",
        "accuracy",
        "train_seconds",
        "predict_seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_grid_search_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    fieldnames = [
        "model",
        "n_components",
        "best_cv_accuracy",
        "test_accuracy",
        "search_seconds",
        "best_params",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_accuracy_plot(rows: list[dict[str, float | int | str]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    grouped: dict[str, list[dict[str, float | int | str]]] = {}
    for row in rows:
        grouped.setdefault(str(row["model"]), []).append(row)

    for model_name, model_rows in grouped.items():
        model_rows = sorted(model_rows, key=lambda item: int(item["n_components"]))
        ax.plot(
            [int(item["n_components"]) for item in model_rows],
            [float(item["accuracy"]) for item in model_rows],
            marker="o",
            linewidth=2,
            label=model_name,
        )

    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy vs. PCA dimension")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_runtime_plot(rows: list[dict[str, float | int | str]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    grouped: dict[str, list[dict[str, float | int | str]]] = {}
    for row in rows:
        grouped.setdefault(str(row["model"]), []).append(row)

    for model_name, model_rows in grouped.items():
        model_rows = sorted(model_rows, key=lambda item: int(item["n_components"]))
        x_values = [int(item["n_components"]) for item in model_rows]
        train_values = [float(item["train_seconds"]) for item in model_rows]
        predict_values = [float(item["predict_seconds"]) for item in model_rows]
        axes[0].plot(x_values, train_values, marker="o", linewidth=2, label=model_name)
        axes[1].plot(x_values, predict_values, marker="o", linewidth=2, label=model_name)

    axes[0].set_title("Training time vs. PCA dimension")
    axes[1].set_title("Prediction time vs. PCA dimension")
    for ax in axes:
        ax.set_xlabel("Number of principal components")
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Seconds")
    axes[1].set_ylabel("Seconds")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def choose_reference_components(
    config: ExperimentConfig,
    rows: list[dict[str, float | int | str]],
    variance_to_components: dict[str, int],
) -> int:
    if config.reference_strategy == "best_rbf":
        rbf_rows = [row for row in rows if row["model"] == "RBFSVM"]
        best_row = max(rbf_rows, key=lambda item: float(item["accuracy"]))
        return int(best_row["n_components"])
    closest_key = min(variance_to_components, key=lambda item: abs(float(item) - 0.95))
    return int(variance_to_components[closest_key])


def evaluate_models_in_detail(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    n_components: int,
    random_state: int,
    figures_dir: Path,
    reports_dir: Path,
) -> tuple[dict[str, float | int | str], PCA, BaseEstimator]:
    pca = PCA(n_components=n_components, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    best_summary: dict[str, float | int | str] | None = None
    best_model: BaseEstimator | None = None

    for model_name, model in build_models(random_state).items():
        model.fit(X_train_pca, y_train)
        predictions = model.predict(X_test_pca)
        accuracy = float(accuracy_score(y_test, predictions))

        report_path = reports_dir / f"classification_report_{model_name}.txt"
        report = classification_report(y_test, predictions, zero_division=0)
        report_path.write_text(report, encoding="utf-8")

        fig, ax = plt.subplots(figsize=(10, 8))
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            ax=ax,
            cmap="Blues",
            colorbar=False,
            xticks_rotation="vertical",
            include_values=False,
        )
        ax.set_title(f"Confusion matrix: {model_name} @ n={n_components}")
        fig.tight_layout()
        fig.savefig(
            figures_dir / f"confusion_matrix_{model_name}.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)

        summary = {
            "model": model_name,
            "n_components": n_components,
            "accuracy": accuracy,
        }

        if best_summary is None or accuracy > float(best_summary["accuracy"]):
            best_summary = summary
            best_model = model

    assert best_summary is not None
    assert best_model is not None
    return best_summary, pca, best_model


def run_grid_searches(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    n_components: int,
    config: ExperimentConfig,
    figures_dir: Path,
    reports_dir: Path,
) -> tuple[list[dict[str, float | int | str]], dict[str, float | int | str] | None, PCA, BaseEstimator | None]:
    pca = PCA(n_components=n_components, random_state=config.random_state)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    rows: list[dict[str, float | int | str]] = []
    best_summary: dict[str, float | int | str] | None = None
    best_model: BaseEstimator | None = None

    for model_name, (estimator, param_grid) in build_tuning_search_spaces(
        config.random_state
    ).items():
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=config.grid_search_cv,
            scoring="accuracy",
            n_jobs=config.grid_search_n_jobs,
            verbose=config.grid_search_verbose,
        )

        start = perf_counter()
        search.fit(X_train_pca, y_train)
        search_seconds = perf_counter() - start

        best_estimator = search.best_estimator_
        predictions = best_estimator.predict(X_test_pca)
        test_accuracy = float(accuracy_score(y_test, predictions))

        report = classification_report(y_test, predictions, zero_division=0)
        report_path = reports_dir / f"grid_search_report_{model_name}.txt"
        report_path.write_text(report, encoding="utf-8")

        fig, ax = plt.subplots(figsize=(10, 8))
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            ax=ax,
            cmap="Blues",
            colorbar=False,
            xticks_rotation="vertical",
            include_values=False,
        )
        ax.set_title(f"GridSearch tuned {model_name} @ n={n_components}")
        fig.tight_layout()
        fig.savefig(
            figures_dir / f"grid_search_confusion_matrix_{model_name}.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)

        row = {
            "model": model_name,
            "n_components": n_components,
            "best_cv_accuracy": float(search.best_score_),
            "test_accuracy": test_accuracy,
            "search_seconds": search_seconds,
            "best_params": json.dumps(search.best_params_, sort_keys=True),
        }
        rows.append(row)

        if best_summary is None or test_accuracy > float(best_summary["test_accuracy"]):
            best_summary = row
            best_model = best_estimator

    return rows, best_summary, pca, best_model


def save_summary_json(
    config: ExperimentConfig,
    sample_count: int,
    feature_count: int,
    class_count: int,
    variance_to_components: dict[str, int],
    best_component_row: dict[str, float | int | str],
    best_detail_row: dict[str, float | int | str],
    best_grid_search_row: dict[str, float | int | str] | None,
    output_path: Path,
) -> None:
    payload = {
        "config": {
            "components": list(config.components),
            "variance_levels": list(config.variance_levels),
            "test_size": config.test_size,
            "random_state": config.random_state,
            "reference_strategy": config.reference_strategy,
        },
        "dataset": {
            "samples": sample_count,
            "features": feature_count,
            "classes": class_count,
        },
        "variance_to_components": variance_to_components,
        "best_component_sweep_result": best_component_row,
        "best_detailed_model": best_detail_row,
        "best_grid_search_model": best_grid_search_row,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        components=tuple(sorted(set(args.components))),
        variance_levels=tuple(sorted(set(args.variance_levels))),
        test_size=args.test_size,
        random_state=args.random_state,
        reference_strategy=args.reference_strategy,
        run_grid_search=args.run_grid_search,
        grid_search_cv=args.grid_search_cv,
        grid_search_n_jobs=args.grid_search_n_jobs,
        grid_search_verbose=args.grid_search_verbose,
    )
    output_paths = ensure_output_dirs(Path(args.output_dir))

    X, y, images = load_dataset(config.random_state)
    image_shape = images.shape[1:]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        stratify=y,
        random_state=config.random_state,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca_full = PCA(random_state=config.random_state)
    pca_full.fit(X_train_scaled)
    cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
    variance_to_components = {
        f"{level:.2f}": int(np.argmax(cumulative_variance >= level) + 1)
        for level in config.variance_levels
    }

    save_dataset_samples(images, y, output_paths["figures"] / "dataset_samples.png")
    save_cumulative_variance_plot(
        cumulative_variance,
        variance_to_components,
        output_paths["figures"] / "cumulative_variance.png",
    )
    save_eigenfaces_plot(
        pca_full,
        image_shape,
        output_paths["figures"] / "top_eigenfaces.png",
    )

    rows = run_component_sweep(
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        config.components,
        config.random_state,
    )
    save_results_csv(rows, output_paths["root"] / "component_sweep_results.csv")
    save_accuracy_plot(rows, output_paths["figures"] / "accuracy_vs_components.png")
    save_runtime_plot(rows, output_paths["figures"] / "runtime_vs_components.png")

    best_component_row = max(rows, key=lambda item: float(item["accuracy"]))
    reference_components = choose_reference_components(
        config,
        rows,
        variance_to_components,
    )

    best_detail_row, reference_pca, best_model = evaluate_models_in_detail(
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        reference_components,
        config.random_state,
        output_paths["figures"],
        output_paths["reports"],
    )

    best_grid_search_row: dict[str, float | int | str] | None = None
    if config.run_grid_search:
        grid_rows, best_grid_search_row, tuned_pca, tuned_model = run_grid_searches(
            X_train_scaled,
            X_test_scaled,
            y_train,
            y_test,
            reference_components,
            config,
            output_paths["figures"],
            output_paths["reports"],
        )
        save_grid_search_csv(rows=grid_rows, path=output_paths["root"] / "grid_search_results.csv")

        if (
            best_grid_search_row is not None
            and tuned_model is not None
            and float(best_grid_search_row["test_accuracy"]) > float(best_detail_row["accuracy"])
        ):
            reference_pca = tuned_pca
            best_model = tuned_model

    reconstruction_components = tuple(
        sorted(
            {
                config.components[0],
                config.components[len(config.components) // 2],
                reference_components,
            }
        )
    )
    save_reconstruction_plot(
        X_train_scaled,
        X_train_scaled[0],
        scaler,
        reconstruction_components,
        image_shape,
        config.random_state,
        output_paths["figures"] / "reconstruction_examples.png",
    )

    model_payload = {
        "scaler": scaler,
        "pca": reference_pca,
        "model": best_model,
        "image_shape": image_shape,
        "class_labels": np.unique(y),
    }
    joblib.dump(model_payload, output_paths["models"] / "best_model.joblib")

    save_summary_json(
        config,
        sample_count=X.shape[0],
        feature_count=X.shape[1],
        class_count=len(np.unique(y)),
        variance_to_components=variance_to_components,
        best_component_row=best_component_row,
        best_detail_row=best_detail_row,
        best_grid_search_row=best_grid_search_row,
        output_path=output_paths["root"] / "summary.json",
    )

    print("Finished PCA face recognition project run.")
    print(f"Output directory: {output_paths['root'].resolve()}")
    print(
        "Best component sweep result: "
        f"{best_component_row['model']} @ n={best_component_row['n_components']} "
        f"accuracy={best_component_row['accuracy']:.4f}"
    )
    print(
        "Best detailed model: "
        f"{best_detail_row['model']} @ n={best_detail_row['n_components']} "
        f"accuracy={best_detail_row['accuracy']:.4f}"
    )
    if best_grid_search_row is not None:
        print(
            "Best grid-search model: "
            f"{best_grid_search_row['model']} @ n={best_grid_search_row['n_components']} "
            f"cv={best_grid_search_row['best_cv_accuracy']:.4f} "
            f"test={best_grid_search_row['test_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
