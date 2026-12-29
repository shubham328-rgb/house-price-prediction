# Model comparison

5-fold cross-validation on the training set (4,800 rows):

| Model | CV MAE | Std across folds | CV R² |
|---|---|---|---|
| Ridge, squares and interactions | $25,415 | $346 | 0.9870 |
| Gradient Boosting | $28,945 | $823 | 0.9813 |
| Random Forest | $31,592 | $583 | 0.9779 |
| Ridge | $40,855 | $544 | 0.9631 |
| Linear Regression | $40,867 | $536 | 0.9631 |
| Linear Regression, log price | $52,445 | $3,772 | 0.8571 |
| Mean price (baseline) | $218,262 | $2,500 | -0.0013 |

Selected: **Ridge, squares and interactions**

Held-out test set (1,200 rows), used once:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | $41,365 | $54,185 | 0.9640 |
| Ridge, squares and interactions | $25,052 | $31,116 | 0.9881 |

MAE fell by 39.4% ($16,313; 95% bootstrap interval $14,439 to $18,301).

Tuned settings:

- Ridge: `{'ridge__alpha': 10}`
- Ridge, squares and interactions: `{'ridge__alpha': 1}`
- Random Forest: `{'max_features': 0.5, 'min_samples_leaf': 1}`
- Gradient Boosting: `{'learning_rate': 0.05, 'max_iter': 600, 'max_leaf_nodes': 7}`

Error by price band (selected model):

| Price band | MAE | Mean % error |
|---|---|---|
| Lowest 25% | $25,515 | 9.1% |
| 25-50% | $24,510 | 5.0% |
| 50-75% | $24,789 | 3.7% |
| Highest 25% | $25,394 | 2.6% |

Permutation importance (rise in test MAE when a feature is shuffled):

| Feature | MAE rise |
|---|---|
| square_feet | $190,892 |
| neighborhood_quality_index | $107,928 |
| school_rating | $12,197 |
| distance_to_city_center_miles | $9,347 |
| age_years | $9,013 |
| bathrooms | $5,527 |
| crime_rate_per_1000 | $4,683 |
| lot_size_sqft | $2,165 |
| garage_spaces | $1,960 |
| bedrooms | $1,905 |
