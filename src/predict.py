"""Predict final marks for a new student using the saved model."""
import argparse
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"


def main():
    parser = argparse.ArgumentParser(description="Predict student final marks")
    parser.add_argument("--study_hours", type=float, required=True)
    parser.add_argument("--attendance", type=float, required=True)
    parser.add_argument("--previous_marks", type=float, required=True)
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit("Model not found. Run `python src/train.py` first.")

    model = joblib.load(MODEL_PATH)
    student = pd.DataFrame(
        [
            {
                "study_hours": args.study_hours,
                "attendance": args.attendance,
                "previous_marks": args.previous_marks,
            }
        ]
    )
    prediction = float(model.predict(student)[0])
    prediction = max(0, min(100, prediction))
    print(f"Predicted final marks: {prediction:.2f} / 100")


if __name__ == "__main__":
    main()