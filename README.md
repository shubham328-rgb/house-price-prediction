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
3. **Feature scaling** — `StandardScaler` applied to the 10 predictors; the target is left in dollars so error metrics stay interpretable.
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

The model explains roughly 96% of the variance in sale price, with a mean absolute error of about $41K. The near-identical R² and adjusted R² indicate that all ten predictors are pulling their weight — no meaningful penalty for model complexity.

## Tech stack

`python` · `pandas` · `numpy` · `matplotlib` · `seaborn` · `scikit-learn` · `scipy`

## Running it

```bash
git clone https://github.com/<your-username>/house-price-prediction.git
cd house-price-prediction
pip install -r requirements.txt
jupyter notebook house_price_regression.ipynb
```

The notebook reads `housing_prices_regression.csv` from the repository root, so it runs end to end after cloning.

## Roadmap

- Move preprocessing into a `sklearn.Pipeline` with `ColumnTransformer` so scaling is fit on training folds only
- k-fold cross-validation in place of a single split
- Residual diagnostics — normality, homoscedasticity, and VIF for multicollinearity
- Regularised baselines (Ridge, Lasso) and a gradient-boosted comparison (LightGBM / XGBoost)
- Coefficient interpretation table converting standardised weights back to dollars per unit
