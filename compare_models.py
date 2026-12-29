"""Compare models for house price prediction.

Splits the data first, chooses a model using 5-fold cross-validation on the
training set only, then scores it once on the held-out test set.

    python compare_models.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

HERE = Path(__file__).parent
TARGET = "sale_price_usd"
SEED = 42

df = pd.read_csv(HERE / "housing_prices_regression.csv").drop_duplicates()
X, y = df.drop(columns=TARGET), df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
cv = KFold(5, shuffle=True, random_state=SEED)


def tuned(model, grid):
    search = GridSearchCV(model, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    return search.fit(X_train, y_train)


# Scaling sits inside each pipeline, so every fold learns it from its own training part.
poly = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge())
searches = {
    "Ridge": tuned(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": [0.1, 1, 10, 100]}),
    "Ridge, squares and interactions": tuned(poly, {"ridge__alpha": [0.1, 1, 10, 100]}),
    "Random Forest": tuned(RandomForestRegressor(n_estimators=300, random_state=SEED),
                           {"max_features": [0.5, 1.0], "min_samples_leaf": [1, 3]}),
    "Gradient Boosting": tuned(HistGradientBoostingRegressor(random_state=SEED),
                               {"learning_rate": [0.05, 0.1], "max_iter": [300, 600],
                                "max_leaf_nodes": [7, 15]}),
}
models = {
    "Mean price (baseline)": DummyRegressor(),
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Linear Regression, log price": TransformedTargetRegressor(
        make_pipeline(StandardScaler(), LinearRegression()), func=np.log, inverse_func=np.exp),
    **{name: s.best_estimator_ for name, s in searches.items()},
}

rows, fold_mae = [], {}
for name, model in models.items():
    s = cross_validate(model, X_train, y_train, cv=cv, n_jobs=-1,
                       scoring={"mae": "neg_mean_absolute_error", "r2": "r2"})
    fold_mae[name] = -s["test_mae"]
    rows.append({"model": name, "cv_mae": -s["test_mae"].mean(), "cv_mae_std": s["test_mae"].std(ddof=1),
                 "cv_r2": s["test_r2"].mean()})
table = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
best = table.loc[0, "model"]

# The test set is used only here.
def test_scores(model):
    pred = model.fit(X_train, y_train).predict(X_test)
    return pred, {"mae": mean_absolute_error(y_test, pred), "rmse": root_mean_squared_error(y_test, pred),
                  "r2": r2_score(y_test, pred)}

pred_lin, lin = test_scores(models["Linear Regression"])
pred_best, top = test_scores(models[best])

# Bootstrap interval for the drop in MAE compared with linear regression.
gain = np.abs(y_test - pred_lin).to_numpy() - np.abs(y_test - pred_best).to_numpy()
rng = np.random.default_rng(SEED)
boot = [rng.choice(gain, gain.size).mean() for _ in range(5000)]
low, high = np.percentile(boot, [2.5, 97.5])

imp = permutation_importance(models[best], X_test, y_test, n_repeats=20, random_state=SEED,
                             scoring="neg_mean_absolute_error")
importance = pd.Series(imp.importances_mean, X.columns).sort_values(ascending=False)

band = pd.qcut(y_test, 4, labels=["Lowest 25%", "25-50%", "50-75%", "Highest 25%"])
errors = pd.DataFrame({"band": band, "abs_error": np.abs(y_test - pred_best),
                       "pct_error": 100 * np.abs(y_test - pred_best) / y_test}
                      ).groupby("band", observed=True).mean()

md = ["# Model comparison\n", "5-fold cross-validation on the training set (4,800 rows):\n",
      "| Model | CV MAE | Std across folds | CV R² |", "|---|---|---|---|"]
md += [f"| {r.model} | ${r.cv_mae:,.0f} | ${r.cv_mae_std:,.0f} | {r.cv_r2:.4f} |" for r in table.itertuples()]
md += [f"\nSelected: **{best}**\n", "Held-out test set (1,200 rows), used once:\n",
       "| Model | MAE | RMSE | R² |", "|---|---|---|---|",
       f"| Linear Regression | ${lin['mae']:,.0f} | ${lin['rmse']:,.0f} | {lin['r2']:.4f} |",
       f"| {best} | ${top['mae']:,.0f} | ${top['rmse']:,.0f} | {top['r2']:.4f} |",
       f"\nMAE fell by {100 * (1 - top['mae'] / lin['mae']):.1f}% "
       f"(${gain.mean():,.0f}; 95% bootstrap interval ${low:,.0f} to ${high:,.0f}).\n",
       "Tuned settings:\n"]
md += [f"- {n}: `{s.best_params_}`" for n, s in searches.items()]
md += ["\nError by price band (selected model):\n", "| Price band | MAE | Mean % error |", "|---|---|---|"]
md += [f"| {i} | ${r.abs_error:,.0f} | {r.pct_error:.1f}% |" for i, r in errors.iterrows()]
md += ["\nPermutation importance (rise in test MAE when a feature is shuffled):\n", "| Feature | MAE rise |", "|---|---|"]
md += [f"| {k} | ${v:,.0f} |" for k, v in importance.items()]
(HERE / "MODEL_COMPARISON.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
