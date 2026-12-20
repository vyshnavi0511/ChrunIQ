# ChurnIQ — Model Improvement

## Data quality audit

- Source rows/columns: 7,043/21; exact duplicates: 0; duplicate IDs: 0.
- Blank source TotalCharges values: 11; all 11 occur at tenure 0 and are `Churn=No`; all rows were retained.
- IQR flags (not removed): {'tenure': 0, 'MonthlyCharges': 0, 'TotalCharges': 0}. Binary `SeniorCitizen` IQR flags are not treated as invalid outliers.

## Training-only model selection

- Selection used 5-fold stratified CV on the original 5,634 training rows only. The original 1,409-row test split was held out until the selected pipeline and threshold were frozen.
- Selected: **gradient_boosting**, engineered features=True, CV F1=0.6335 ± 0.0193, class handling=balanced sample weights.
- Selected probability threshold: **0.575**, chosen from training-only OOF probabilities by F1. The default 0.50 threshold is also reported.

| CV family / feature set | Best CV F1 ± SD | Precision | Recall | Average precision | Imbalance method |
|---|---:|---:|---:|---:|---|
| Logistic Regression / original | 0.6294 ± 0.0210 | 0.5202 | 0.7973 | 0.6595 | balanced class weights |
| Logistic Regression / engineered | 0.6289 ± 0.0215 | 0.5195 | 0.7973 | 0.6587 | balanced class weights |
| Gradient Boosting / original | 0.6322 ± 0.0203 | 0.5206 | 0.8054 | 0.6672 | balanced sample weights |
| Gradient Boosting / engineered | 0.6335 ± 0.0193 | 0.5207 | 0.8094 | 0.6660 | balanced sample weights |

The selected configuration's mean CV F1 differs from the original baseline Gradient Boosting CV F1 (0.6318) by +0.0017. This is small relative to fold-to-fold variation and is not, by itself, evidence of a robust model gain.

## Final held-out test results

| Model / threshold | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|
| Original Gradient Boosting (0.50) | 0.5149 | 0.7834 | 0.6214 | 0.8431 | 0.6574 |
| Selected model (0.50) | 0.5077 | 0.7968 | 0.6202 | 0.8448 | 0.6576 |
| Selected model (OOF 0.575) | 0.5527 | 0.7567 | 0.6388 | 0.8448 | 0.6576 |

## Paired test bootstrap comparison

- **precision:** delta=+0.0377, 95% paired bootstrap CI [+0.0223, +0.0533], includes zero=False.
- **recall:** delta=-0.0272, 95% paired bootstrap CI [-0.0487, -0.0075], includes zero=False.
- **f1:** delta=+0.0172, 95% paired bootstrap CI [+0.0018, +0.0329], includes zero=False.
- **roc_auc:** delta=+0.0016, 95% paired bootstrap CI [-0.0026, +0.0062], includes zero=True.
- **average_precision:** delta=-0.0000, 95% paired bootstrap CI [-0.0127, +0.0149], includes zero=True.

On this test split, the OOF-threshold model changed precision by +3.78 percentage points, recall by -2.67 points, and F1 by +1.74 points. It produced -47 false positives and +10 false negatives versus the baseline at 0.50. The F1 interval narrowly excludes zero, while ROC-AUC and average-precision intervals include zero. These paired bootstrap intervals are conditional on this selected model and fixed split and do not account for model-selection uncertainty. The observed F1 gain is modest and largely reflects a different precision/recall operating point; practical value depends on the costs of false-positive outreach, missed churners, and intervention capacity. The F1-optimized threshold does not encode those business costs.

## Feature-engineering rationale

- **active_service_count:** Count of service columns explicitly marked Yes. Summarizes breadth of subscribed services without using account ID or churn.
- **has_internet_service:** 1 if InternetService is DSL or Fiber optic; otherwise 0. Separates internet service presence from the nominal service type.
- **average_total_charge_per_tenure_month:** TotalCharges divided by tenure; undefined for zero tenure or missing charges. Summarizes average historical billed amount per tenure month; missing cases remain for pipeline imputation.

## Clustering investigation

- **all_current_features:** sampled silhouette=0.2441; mean 80%-subsample silhouette=0.2353 (SD 0.0064); mean pairwise ARI=0.9936; sizes={'0': 2498, '1': 1214, '2': 1922}.
- **smaller_tenure_charges_contract_internet:** sampled silhouette=0.3718; mean 80%-subsample silhouette=0.3711 (SD 0.0066); mean pairwise ARI=0.9947; sizes={'0': 3693, '1': 1933, '2': 8}.
- The smaller feature set has the higher silhouette, but its smallest cluster contains only 8 training customers. The higher score does not necessarily imply a more useful segmentation; cluster size and domain interpretability also matter.

## Limitations

This is a static sample from a fictional telecom context, not a longitudinal churn cohort. No model result establishes causal reasons or guarantees future behavior. A single held-out split limits precision of performance estimates. Outlier flags are descriptive and were not used to remove valid rows. K-Means stability depends on preprocessing and feature choices; cluster profiles are exploratory and not objective customer categories.
