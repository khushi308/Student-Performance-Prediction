"""Train, evaluate, and save the best student performance model."""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from preprocess import FEATURES, build_preprocessor, get_train_test_data

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
OUTPUT_DIR = ROOT / "outputs"


def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    return {
        "MAE": mean_absolute_error(y_test, preds),
        "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
        "R2": r2_score(y_test, preds),
    }


def plot_actual_vs_predicted(y_test, preds, name: str) -> None:
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, preds, alpha=0.6)
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    plt.plot(lims, lims, "r--", label="Perfect prediction")
    plt.xlabel("Actual Marks")
    plt.ylabel("Predicted Marks")
    plt.title(f"Actual vs Predicted ({name})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()


def plot_feature_importance(pipeline, name: str) -> None:
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    else:
        return
    plt.figure(figsize=(6, 4))
    plt.barh(FEATURES, importances)
    plt.xlabel("Importance")
    plt.title(f"Feature Importance ({name})")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    plt.close()


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    X_train, X_test, y_train, y_test = get_train_test_data()

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    results = []
    pipelines = {}

    for name, model in candidates.items():
        pipe = Pipeline(
            steps=[("preprocess", build_preprocessor()), ("model", model)]
        )
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2").mean()
        pipe.fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)
        metrics.update({"Model": name, "CV_R2": cv_r2})
        results.append(metrics)
        pipelines[name] = pipe

    results_df = (
        pd.DataFrame(results)
        .set_index("Model")
        .sort_values("R2", ascending=False)
        .round(4)
    )
    print("\n=== Model Comparison ===")
    print(results_df)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv")

    best_name = results_df.index[0]
    best_pipe = pipelines[best_name]
    print(f"\nBest model: {best_name}")

    joblib.dump(best_pipe, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    plot_actual_vs_predicted(y_test, best_pipe.predict(X_test), best_name)
    plot_feature_importance(best_pipe, best_name)
    print(f"Plots saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()