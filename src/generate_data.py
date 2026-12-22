"""Generate a synthetic student performance dataset."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "students.csv"


def generate(n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    study_hours = rng.uniform(1, 10, n_samples).round(1)
    attendance = rng.uniform(50, 100, n_samples).round(1)
    previous_marks = rng.normal(65, 15, n_samples).clip(20, 100).round(1)
    noise = rng.normal(0, 5, n_samples)

    final_marks = (
        0.5 * previous_marks
        + 2.5 * study_hours
        + 0.2 * attendance
        + noise
    ).clip(0, 100).round(1)

    df = pd.DataFrame(
        {
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_marks": previous_marks,
            "final_marks": final_marks,
        }
    )

    # Add a few missing values so preprocessing has something to handle
    for col in ["study_hours", "attendance", "previous_marks"]:
        idx = rng.choice(df.index, size=int(0.02 * n_samples), replace=False)
        df.loc[idx, col] = np.nan

    return df


if __name__ == "__main__":
    df = generate()
    DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Dataset saved to {DATA_PATH} with shape {df.shape}")