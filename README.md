# House Price Prediction — Multiple Linear Regression

Predicting residential sale price from 10 property and neighbourhood features using multiple linear regression, built with the standard Python data stack.

## Dataset

`housing_prices_regression.csv` — 6,000 rows, 11 columns, no missing values.

| Feature | Description |
|---|---|
| `square_feet` | Interior floor area |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `age_years` | Age of the property in years |
| `lot_size_sqft` | Lot area |
| `distance_to_city_center_miles` | Distance to city centre |
| `school_rating` | Local school rating (0–10) |
| `crime_rate_per_1000` | Reported crimes per 1,000 residents |
| `garage_spaces` | Garage capacity |
| `neighborhood_quality_index` | Composite neighbourhood score (0–100) |
| **`sale_price_usd`** | **Target** — sale price in USD |

## Approach

1. **EDA** — distribution plots (`histplot` with KDE) and boxplots for every feature, plus a full correlation heatmap.
2. **Cleaning** — duplicate removal and null checks.
3. **Feature scaling** — `StandardScaler`, fitted on the training set only; the target stays in dollars so error metrics stay interpretable.
4. **Correlation analysis** — Pearson coefficient of each feature against sale price, ranked.
5. **Modelling** — 80/20 train-test split (`random_state=42`), `LinearRegression` from scikit-learn.
6. **Evaluation** — R², adjusted R², MAE, MSE, and an actual-vs-predicted scatter plot.

## Results

| Metric | Value |
|---|---|
| R² | 0.9640 |
| Adjusted R² | 0.9637 |
| MAE | $41,365 |
| MSE | 2.936 × 10⁹ |
| RMSE | ≈ $54,185 |

The model explains roughly 96% of the variance in sale price, with a mean absolute error of about $41K.

## Model comparison

`compare_models.py` compares six models using 5-fold cross-validation on the training set, then scores the winner once on the held-out test set.

| Model | CV MAE | CV R² |
|---|---|---|
| **Ridge, squares and interactions** | **$25,415** | **0.9870** |
| Gradient Boosting | $28,945 | 0.9813 |
| Random Forest | $31,592 | 0.9779 |
| Ridge | $40,855 | 0.9631 |
| Linear Regression | $40,867 | 0.9631 |
| Linear Regression, log price | $52,445 | 0.8571 |

On the test set, MAE fell from $41,365 to **$25,052** (39.4% lower) and R² rose from 0.9640 to **0.9881**. The 95% bootstrap interval for the improvement is $14,439 to $18,301.

Floor area and neighbourhood quality matter most. Errors are about $25,000 in every price band, so they are proportionally larger for cheap homes (9.1%) than expensive ones (2.6%). Full results are in `MODEL_COMPARISON.md`.

## Price estimator app

```bash
streamlit run app.py
```

Enter a property's details to get an estimate with a 90% range.

## Limitations

The dataset's origin is not documented, and its patterns look generated rather than collected (for example, floor area is unrelated to neighbourhood quality). Treat the scores as practice results, not as evidence about a real housing market.

## Tech stack

`python` · `pandas` · `numpy` · `matplotlib` · `seaborn` · `scikit-learn` · `scipy` · `streamlit`

## Running it

```bash
git clone https://github.com/shubham328-rgb/house-price-prediction.git
cd house-price-prediction
pip install -r requirements.txt
jupyter notebook house_price_regression.ipynb
```

The notebook reads `housing_prices_regression.csv` from the repository root, so it runs end to end after cloning.

## Roadmap

- Test the approach on a documented, real housing dataset
- Residual diagnostics: normality, constant variance, and VIF for multicollinearity
