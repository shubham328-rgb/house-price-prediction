"""House price estimator. Run with: streamlit run app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

TARGET = "sale_price_usd"
LABELS = {
    "square_feet": "Floor area (sq ft)",
    "bedrooms": "Bedrooms",
    "bathrooms": "Bathrooms",
    "age_years": "Age (years)",
    "lot_size_sqft": "Lot size (sq ft)",
    "distance_to_city_center_miles": "Distance to city centre (miles)",
    "school_rating": "School rating (1-10)",
    "crime_rate_per_1000": "Crimes per 1,000 residents",
    "garage_spaces": "Garage spaces",
    "neighborhood_quality_index": "Neighbourhood quality (20-98)",
}


@st.cache_resource
def load():
    df = pd.read_csv(Path(__file__).parent / "housing_prices_regression.csv").drop_duplicates()
    X, y = df[list(LABELS)], df[TARGET]
    # Model and alpha chosen in compare_models.py
    model = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                          StandardScaler(), Ridge(alpha=1))
    pred = cross_val_predict(model, X, y, cv=KFold(5, shuffle=True, random_state=42))
    low, high = np.percentile(y - pred, [5, 95])
    return model.fit(X, y), X, low, high


model, X, low, high = load()

st.title("House price estimator")
st.write("Enter a property's details to estimate its sale price.")

values = {}
columns = st.columns(2)
for i, (name, label) in enumerate(LABELS.items()):
    col = X[name]
    whole = pd.api.types.is_integer_dtype(col)
    cast = int if whole else float
    values[name] = columns[i % 2].number_input(
        label, min_value=cast(col.min()), max_value=cast(col.max()), value=cast(col.median()),
        step=1 if whole else 0.1, key=name)

price = float(model.predict(pd.DataFrame([values])[list(LABELS)])[0])
st.metric("Estimated price", f"${price:,.0f}")
st.write(f"Likely range: ${max(0, price + low):,.0f} to ${price + high:,.0f} "
         "(covers 90% of prices in cross-validation).")
st.caption("Trained on the 6,000-row practice dataset in this repository. "
           "Not a valuation of any real property.")
