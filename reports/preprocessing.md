# ChurnIQ — Preprocessing decisions

## Data and target

`src/preprocessing.py` reads the original CSV and converts `TotalCharges` with `pandas.to_numeric(errors="coerce")`. Blank or invalid values remain `NaN`; the source file is never rewritten. `Churn` is kept as the `Yes`/`No` target. `customerID` is removed because it identifies records rather than describing customer characteristics and should not be used as a model feature.

## Missing values

The completed EDA found 11 missing `TotalCharges` records. All 11 have tenure 0 and are labeled `Churn=No`; the observed tenure relationship is useful context, but does not establish why charges are blank or what their true values should be. To avoid silently assuming zero charges or removing these customers, the numerical pipeline imputes the median learned from training rows and adds a missingness indicator. The categorical pipeline imputes its training-set most frequent value.

## Transformations and leakage prevention

The 80/20 split is stratified by `Churn` and uses random seed 42. The split happens before fitting preprocessing. Numeric features (including `SeniorCitizen`) are median-imputed and standardized; categorical features are most-frequent-imputed and one-hot encoded with unseen test-time categories ignored. A scikit-learn `Pipeline` wraps the `ColumnTransformer`. Its `fit_transform` is called only on `X_train`; `X_test` receives `transform` only. No estimator is trained in this milestone.

Run `.venv\Scripts\python.exe -m src.preprocessing` from the project root to verify the split and save the fitted preprocessing artifact under the ignored `models/` folder. This artifact supports reproducibility of this split; when model training begins, preprocessing should also be fitted as part of the estimator's end-to-end training pipeline on its training data.
