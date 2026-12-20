# ChurnIQ — Model Evaluation

## Evaluation protocol

- Held-out evaluation used the deterministic stratified test split: 1409 rows; seed 42.
- Test labels were not modified. Raw test features were passed directly to each saved fitted pipeline; its embedded preprocessor handled transformation.
- Test metrics use each classifier's default `predict` decisions. The test set was not used to select a model or threshold.
- Positive class for precision, recall, F1, reports, and confusion matrices is `Churn=Yes`.

## Test-set results

| Model | Accuracy | Precision (Yes) | Recall (Yes) | F1 (Yes) | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7388 | 0.5052 | 0.7834 | 0.6143 | 0.8418 | 0.6331 |
| Decision Tree | 0.7289 | 0.4932 | 0.7701 | 0.6013 | 0.7989 | 0.6024 |
| Random Forest | 0.7835 | 0.5844 | 0.6390 | 0.6105 | 0.8336 | 0.6326 |
| Gradient Boosting | 0.7466 | 0.5149 | 0.7834 | 0.6214 | 0.8431 | 0.6574 |

## Metric leaders

- **Accuracy:** Random Forest (0.7835).
- **Precision:** Random Forest (0.5844).
- **Recall:** Logistic Regression (0.7834).
- **F1 (precision/recall balance):** Gradient Boosting (0.6214).
- **ROC-AUC:** Gradient Boosting (0.8431).
- **Average precision:** Gradient Boosting (0.6574).

## Threshold analysis

Thresholds were explored only with out-of-fold probability predictions generated from training rows. Candidate models were chosen from the saved training cross-validation F1 results; no test-set result informed candidate selection or threshold choice. For a transparent baseline, the reported candidate threshold maximizes pooled out-of-fold F1 over thresholds 0.10–0.90 (ties prefer the value nearest 0.50). This treats precision and recall symmetrically; it is not a business-optimal threshold without churn-contact costs, intervention capacity, and the relative costs of false positives and false negatives. Held-out test results above remain at each model's default `predict` threshold and are not retuned.

| Candidate | OOF-selected threshold | OOF precision | OOF recall | OOF F1 | False positives | False negatives |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.55 | 0.5500 | 0.7512 | 0.6350 | 919 | 372 |
| Logistic Regression | 0.60 | 0.5709 | 0.7191 | 0.6365 | 808 | 420 |
| Random Forest | 0.45 | 0.5641 | 0.6977 | 0.6238 | 806 | 452 |

Raising a threshold generally reduces positive classifications and false positives, but may increase false negatives and miss customers who would churn; lowering it generally increases recall and intervention volume, with more false positives. A false positive is a predicted churner who is labeled `No`; a false negative is a missed churner labeled `Yes` in the data.

## Overfitting and limitations

- **Logistic Regression:** in-sample training F1=0.6344, training CV mean F1=0.6288, gap=0.0056; no large training-F1/CV-F1 gap by this simple check.
- **Decision Tree:** in-sample training F1=0.6884, training CV mean F1=0.5852, gap=0.1031; a notable apparent fit gap.
- **Random Forest:** in-sample training F1=0.8820, training CV mean F1=0.6196, gap=0.2624; a notable apparent fit gap.
- **Gradient Boosting:** in-sample training F1=0.6722, training CV mean F1=0.6318, gap=0.0403; no large training-F1/CV-F1 gap by this simple check.

This gap check is descriptive, not a formal overfitting test. The sample is a static snapshot from a fictional telecom context; it does not demonstrate causal drivers or validate performance over a future time horizon. Metrics depend on this single stratified split, and threshold performance may change under different prevalence, intervention costs, or customer populations. Cross-validation and threshold estimation used only training rows; final independent evaluation uses the held-out test split. Probability calibration has not been assessed.

## Generated figures

- [Model Comparison](../reports/figures/model_comparison.png)
- [Roc Curves](../reports/figures/roc_curves.png)
- [Precision Recall Curves](../reports/figures/precision_recall_curves.png)
- [Consolidated Model Performance](../reports/figures/consolidated_model_performance.png)
- [Threshold Analysis](../reports/figures/threshold_analysis.png)
- [Confusion matrix — Logistic Regression](../reports/figures/confusion_matrix_logistic_regression.png)
- [Confusion matrix — Decision Tree](../reports/figures/confusion_matrix_decision_tree.png)
- [Confusion matrix — Random Forest](../reports/figures/confusion_matrix_random_forest.png)
- [Confusion matrix — Gradient Boosting](../reports/figures/confusion_matrix_gradient_boosting.png)
