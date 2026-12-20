# SHAP explanation outputs

These files explain the saved Gradient Boosting pipeline; the model was not retrained or modified.

Install the project's current dependencies with `.venv\Scripts\python.exe -m pip install -r requirements.txt`, then regenerate these outputs from the project root with `.venv\Scripts\python.exe -m src.explainability`.

SHAP values in these outputs are on the fitted classifier's raw log-odds output scale. They are additive contributions to that model output, not percentage-point changes in churn probability. The individual customer probability and actual dataset label are recorded separately in `individual_explanations.csv`.

One-hot encoded columns are combined by source feature for the original-feature ranking and individual waterfall plots. The transformed-feature ranking retains the individual encoded columns. Positive SHAP contributions move the model output toward Churn=Yes; negative contributions move it away. These describe model behavior and do not establish causal reasons for churn.

## Top global features by mean absolute grouped SHAP

| Rank | Feature | Mean absolute grouped SHAP |
|---:|---|---:|
| 1 | Contract | 0.667628 |
| 2 | tenure | 0.345612 |
| 3 | InternetService | 0.232949 |
| 4 | OnlineSecurity | 0.227928 |
| 5 | TotalCharges | 0.204019 |
| 6 | TechSupport | 0.176840 |
| 7 | PaymentMethod | 0.137939 |
| 8 | MonthlyCharges | 0.137374 |
| 9 | MultipleLines | 0.136794 |
| 10 | PaperlessBilling | 0.106760 |

## Files

- `shap_explanation_summary.json`: model, sample, method, additivity check, findings, and limitations.
- `global_feature_importance.csv`: importance aggregated to original feature names.
- `transformed_feature_importance.csv`: importance for individual numeric/one-hot columns.
- `individual_explanations.csv`: actual labels, predicted churn probabilities, original feature values, and grouped SHAP contributions.
- `../figures/shap/`: summary, bar, and individual waterfall charts.
