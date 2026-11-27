
from datetime import datetime
from flask import Flask, render_template, request, jsonify
import pandas as pd
import pickle
import json

from pathlib import Path

app = Flask(__name__)

# =====================================
# 1. PROJECT PATH
# =====================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "CarPriceModel.pkl"
DATA_PATH = BASE_DIR / "quiker_car.csv"
OPTIONS_PATH = BASE_DIR / "car_options.json"


# =====================================
# 2. LOAD MODEL
# =====================================

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)


# =====================================
# 3. LOAD DATASET
# =====================================

car_data = pd.read_csv(DATA_PATH)

for col in ["name", "company", "fuel_type"]:
    car_data[col] = (
        car_data[col]
        .fillna("")
        .astype(str)
        .str.strip()
    )

car_data["year"] = pd.to_numeric(
    car_data["year"], errors="coerce"
)

car_data["Price"] = pd.to_numeric(
    car_data["Price"], errors="coerce"
)

car_data["kms_driven"] = pd.to_numeric(
    car_data["kms_driven"], errors="coerce"
)

car_data = car_data.dropna(
    subset=[
        "name",
        "company",
        "year",
        "Price",
        "kms_driven",
        "fuel_type"
    ]
).copy()

car_data = car_data[
    (car_data["Price"] > 0) &
    (car_data["kms_driven"] > 0)
].copy()

car_data["year"] = car_data["year"].astype(int)
car_data["kms_driven"] = car_data["kms_driven"].astype(int)
DATASET_REFERENCE_YEAR = int(car_data["year"].max())


# =====================================
# 4. LOAD CAR OPTIONS
# =====================================

with open(OPTIONS_PATH, "r") as file:
    car_options = json.load(file)


# =====================================
# 5. CAR CATALOG
# =====================================

car_catalog = (
    car_data[["name", "company"]]
    .drop_duplicates()
    .sort_values("name")
)


# =====================================
# 6. HOME PAGE
# =====================================

@app.route("/")
def home():
    return render_template("index.html")


# =====================================
# 7. CAR SUGGESTIONS API
# =====================================

@app.route("/api/car-suggestions")
def car_suggestions():

    query = request.args.get("q", "").strip().lower()

    if not query:
        return jsonify([])

    matches = car_catalog[
        car_catalog["name"].str.lower().str.contains(
            query,
            regex=False
        )
    ]["name"].drop_duplicates().head(10).tolist()

    return jsonify(matches)


# =====================================
# 8. CAR DETAILS API
# =====================================

@app.route("/api/car-details")
def car_details():

    name = request.args.get("name", "").strip()

    matching = car_catalog[
        car_catalog["name"].str.lower() == name.lower()
    ]

    if matching.empty:
        return jsonify({
            "companies": [],
            "years": [],
            "fuel_types": []
        })

    actual_name = matching.iloc[0]["name"]

    options = car_options.get(actual_name)

    if not options:
        return jsonify({
            "companies": [],
            "years": [],
            "fuel_types": []
        })

    # Return full purchase year range: from earliest manufacturing year → current year
    current_year = datetime.now().year
    min_year = min(options["years"])
    purchase_years = list(range(min_year, current_year + 1))

    return jsonify({
        "companies": options["companies"],
        "years": purchase_years,
        "fuel_types": options["fuel_types"]
    })


# =====================================
# 9. PRICE PREDICTION
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    name = request.form.get("name", "").strip()
    company = request.form.get("company", "").strip()
    year = request.form.get("year", "").strip()
    kms_driven = request.form.get("kms_driven", "").strip()
    fuel_type = request.form.get("fuel_type", "").strip()

    selected = {
        "selected_name": name,
        "selected_company": company,
        "selected_year": year,
        "selected_kms": kms_driven,
        "selected_fuel": fuel_type
    }

    try:

        current_year = datetime.now().year

        # Check empty fields
        if not all([
            name,
            company,
            year,
            kms_driven,
            fuel_type
        ]):
            raise ValueError("Please fill all car details.")

        # Validate car name
        matching = car_catalog[
            car_catalog["name"].str.lower() == name.lower()
        ]

        if matching.empty:
            raise ValueError("Invalid car model selected.")

        actual_name = matching.iloc[0]["name"]

        # Validate company
        valid_companies = matching["company"].tolist()

        actual_company = next(
            (
                c for c in valid_companies
                if c.lower() == company.lower()
            ),
            None
        )

        if actual_company is None:
            raise ValueError("Invalid company selected.")

        # Convert numerical values
        year = int(year)
        kms_driven = int(kms_driven)

        if year < 1900 or year > current_year:
            raise ValueError(f"Purchase year must be between 1900 and {current_year}.")

        if kms_driven <= 0:
            raise ValueError("Please enter valid kilometers.")

        # Validate car options
        options = car_options[actual_name]
        min_year = min(options["years"])

        if year < min_year or year > current_year:
            raise ValueError(f"Purchase year must be between {min_year} and {current_year}.")

        actual_fuel = next(
            (
                f for f in options["fuel_types"]
                if f.lower() == fuel_type.lower()
            ),
            None
        )

        if actual_fuel is None:
            raise ValueError("Invalid fuel type.")

        # Adjust purchase year for dataset age gap so model sees correct car age.
        # Model trained on ~2019 data: shift year back so it reflects true age in current year.
        years_owned = max(0, current_year - year)
        year_shift = max(0, current_year - DATASET_REFERENCE_YEAR)
        effective_year = year - year_shift  # e.g. 2009 - 7 = 2002 → model sees 17-yr-old car

        # Create input DataFrame
        input_data = pd.DataFrame([{
            "name": actual_name,
            "company": actual_company,
            "year": effective_year,
            "kms_driven": kms_driven,
            "fuel_type": actual_fuel
        }])

        # Predict price
        prediction = float(model.predict(input_data)[0])

        if not pd.notna(prediction) or prediction <= 0:
            raise ValueError("Invalid prediction generated.")

        # Display result
        return render_template(
            "index.html",
            prediction=f"₹ {prediction:,.0f}",
            prediction_note=f"Current resale value in {current_year} · Owned for {years_owned} year(s)",
            **selected
        )

    except (ValueError, TypeError) as error:

        return render_template(
            "index.html",
            error=str(error),
            **selected
        )

    except Exception as error:

        app.logger.exception("Prediction error")

        return render_template(
            "index.html",
            error="Prediction failed. Please check the input and model files.",
            **selected
        )


# =====================================
# 10. RUN FLASK APPLICATION
# =====================================

if __name__ == "__main__":
    app.run(debug=True, port=5000)
