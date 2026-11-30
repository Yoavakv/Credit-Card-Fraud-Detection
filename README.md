# Credit Card Fraud Detection

**Yoav Akirav** · Academic project, Introduction to Artificial Intelligence

A binary classification project exploring how logistic regression can flag rare fraudulent credit card transactions. The focus is the trade-off between missed fraud and false alerts, rather than maximizing accuracy alone.

## Highlights

- 10,000 transactions, eight predictive features and a binary target; 151 fraud cases (1.51%).
- Stratified 80/20 train/test split (`random_state=42`).
- Leakage-safe preprocessing with `ColumnTransformer` and `Pipeline`: numeric standardization, one-hot encoding of merchant category and exclusion of transaction IDs.
- Comparison of a majority-class baseline, standard logistic regression and class-weighted logistic regression.
- Evaluation with fraud-class precision, recall, F1, average precision and ROC-AUC.

## Results

Recomputed on the supplied dataset using a fixed holdout of 2,000 transactions (30 fraud cases). All metrics below use the corrected pipeline.

| Model | Accuracy | Fraud precision | Fraud recall | Fraud F1 | Average precision | Fraud caught | False alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority baseline | 98.50% | 0.00% | 0.00% | 0.00% | 0.0150 | 0/30 | 0 |
| Logistic regression | 99.15% | 78.26% | 60.00% | 67.92% | 0.8161 | 18/30 | 5 |
| Balanced logistic regression | 95.75% | 25.66% | 96.67% | 40.56% | 0.7327 | 29/30 | 84 |

Class weighting raises fraud recall from 60% to 96.67% at the default threshold, while increasing false alerts from 5 to 84. The unweighted model has higher fraud F1 and average precision; the balanced model is a useful high-recall alternative, not a universally superior model. The majority baseline achieves 98.5% test accuracy but detects no fraud.

![Confusion matrices](results/confusion_matrix.png)

![Precision-recall comparison](results/precision_recall_curve.png)

## Dataset

The course report identifies Kaggle as the source. The likely matching dataset is [Credit Card Fraud Detection Dataset by Arif Miah (miadul)](https://www.kaggle.com/datasets/miadul/credit-card-fraud-detection-dataset). The file name, schema and file size match the supplied CSV; the exact upstream file hash and redistribution terms were not independently verified. The dataset is described as synthetic in the available dataset metadata. Do not interpret this project as analysis of verified real bank transactions.

Download the CSV and place it in the repository root as `credit_card_fraud_10k.csv` (remove any download suffix such as `(1)`). The original course CSV is deliberately excluded from this repository. The local file used to reproduce the results contained 10,000 rows, 10 columns and 151 positive labels; its SHA-256 is `d126e2a01c7717ea49881f1b1e1889ce2abfc0098b8433bf5878423122ae2fb5`. A different file version may produce different results.

## Run locally

Tested using Python 3.13.5. From the repository root:

```bash
python -m venv .venv
```

Activate the environment: on Windows PowerShell use `.venv\Scripts\Activate.ps1`; on macOS/Linux use `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
jupyter notebook fraud_detection.ipynb
```

Select the Python environment and run all cells from top to bottom. The notebook recreates the figures and CSV in `results/`. The saved notebook outputs can be viewed without downloading the data.

## Files

- [fraud_detection.ipynb](fraud_detection.ipynb): executable analysis and model evaluation.
- [technical_report.pdf](technical_report.pdf): concise English technical report.
- [results/model_comparison.csv](results/model_comparison.csv): recomputed test metrics.
- [results/class_distribution.png](results/class_distribution.png): class imbalance.
- `results/`: also contains the confusion matrices and precision-recall curves shown above.
- `requirements.txt` and `.gitignore`: environment and repository hygiene.

## Limitations and portfolio revision

The original course notebook fitted scaling before splitting the data. This revision moves all fitted transformations inside the training pipeline, preserves the original logistic-regression approach, and adds a baseline, an unweighted comparison and additional evaluation. The original report's 100% recall is replaced by the recomputed 96.67% recall. Only 30 fraud examples are present in the holdout, and no independent external or temporal validation is available. No threshold was optimized on the test set. Real deployment would require a validated cost model, representative data, probability calibration where appropriate, and operational monitoring.
