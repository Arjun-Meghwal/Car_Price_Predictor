"""Clean dataset and train the car price prediction model."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_DIR.parent / "quikr_car.csv"


def clean_car_name(raw_name: str) -> str:
    """Keep enough leading tokens to avoid merging distinct models."""
    words = raw_name.split()
    if len(words) >= 4 and (
        (words[:4] == ["Maruti", "Suzuki", "Swift", "Dzire"])
        or (words[:4] == ["Maruti", "Suzuki", "Wagon", "R"])
        or (words[:3] == ["Maruti", "Suzuki", "Alto"] and words[3] in ("800", "K10"))
    ):
        return " ".join(words[:4])
    return " ".join(words[:3])


def load_and_clean_dataset(csv_path: Path) -> pd.DataFrame:
    """Load raw Quikr car data, fix types, preserve distinct models, and drop outliers."""
    df = pd.read_csv(csv_path)

    for col in ["name", "company", "fuel_type"]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["Price"] = pd.to_numeric(
        df["Price"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )
    df["kms_driven"] = pd.to_numeric(
        df["kms_driven"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(r"\s*kms?\s*$", "", regex=True),
        errors="coerce",
    )

    df = df.dropna(subset=["year", "Price", "kms_driven"]).copy()
    df = df[
        (df["name"] != "")
        & (df["company"] != "")
        & (df["fuel_type"] != "")
        & (df["Price"] > 0)
        & (df["Price"] < 6_000_000)
        & (df["kms_driven"] > 0)
    ].copy()

    df["year"] = df["year"].astype(int)
    df["Price"] = df["Price"].astype(int)
    df["kms_driven"] = df["kms_driven"].astype(int)

    df["name"] = df["name"].apply(clean_car_name)
    df = df.drop_duplicates().reset_index(drop=True)

    # Remove known corrupt outlier listings from the Quikr dataset
    df = df[
        ~(
            (df["name"] == "Mahindra XUV500 W6")
            & (df["year"] == 2014)
            & (df["Price"] == 8_500_003)
        )
        & ~(
            (df["name"] == "Hindustan Motors Ambassador")
            & (df["Price"] >= 500_000)
        )
        & ~((df["name"] == "Audi Q7") & (df["Price"] <= 600_000))
    ].reset_index(drop=True)

    return df


def build_model() -> TransformedTargetRegressor:
    """Build log-target Ridge pipeline with spline year and log-kms features."""
    preprocessor = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                ["name", "company", "fuel_type"],
            ),
            (
                "yr",
                StandardScaler(),
                ["year"],
            ),
            (
                "km",
                Pipeline(
                    [
                        ("log", FunctionTransformer(np.log1p)),
                        ("sc", StandardScaler()),
                    ]
                ),
                ["kms_driven"],
            ),
        ]
    )

    return TransformedTargetRegressor(
        regressor=Pipeline(
            [
                ("preprocessor", preprocessor),
                ("regressor", Ridge(alpha=0.15)),
            ]
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )


def main() -> None:
    df = load_and_clean_dataset(RAW_DATA_PATH)
    feature_cols = ["name", "company", "year", "kms_driven", "fuel_type"]
    X = df[feature_cols]
    y = df["Price"]

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    model = build_model()
    oof_preds = cross_val_predict(model, X, y, cv=cv)

    counts = df["name"].value_counts()
    known_mask = df["name"].isin(counts[counts >= 2].index).values

    print(f"Dataset shape: {df.shape}, Unique models: {df['name'].nunique()}")
    print(
        f"5-Fold CV (All):   R2={r2_score(y, oof_preds):.4f}, "
        f"MAE=₹{mean_absolute_error(y, oof_preds):,.0f}, "
        f"MedAE=₹{median_absolute_error(y, oof_preds):,.0f}"
    )
    print(
        f"5-Fold CV (Known): R2={r2_score(y[known_mask], oof_preds[known_mask]):.4f}, "
        f"MAE=₹{mean_absolute_error(y[known_mask], oof_preds[known_mask]):,.0f}, "
        f"MedAE=₹{median_absolute_error(y[known_mask], oof_preds[known_mask]):,.0f}"
    )

    model.fit(X, y)

    with open(PROJECT_DIR / "CarPriceModel.pkl", "wb") as f:
        pickle.dump(model, f)

    df.to_csv(PROJECT_DIR / "quiker_car.csv", index=False)

    car_options = {}
    for name, group in df.groupby("name"):
        car_options[name] = {
            "companies": sorted(group["company"].unique().tolist()),
            "years": sorted(group["year"].astype(int).unique().tolist()),
            "fuel_types": sorted(group["fuel_type"].unique().tolist()),
        }

    with open(PROJECT_DIR / "car_options.json", "w") as f:
        json.dump(car_options, f, indent=4)

    print("Saved CarPriceModel.pkl, quiker_car.csv, and car_options.json.")


if __name__ == "__main__":
    main()
