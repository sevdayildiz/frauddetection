# Credit Card Fraud Detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sevdayildiz/frauddetection/blob/main/fraudDetection.ipynb)

Code for my MSc dissertation, **"The Role of Data Science in Credit Card Fraud Detection"** (MSc International Business with Data Analytics, Ulster University).

The project compares four classification models on a highly imbalanced set of credit card transactions. Fraud makes up roughly 0.4% of the data, so the main question is how to judge the models when accuracy alone is misleading.

## Data

Anonymised credit card transactions in the format of the public ULB credit card fraud dataset:

- `Time`, `Amount`
- `V1`–`V28`: PCA-transformed features (the original features are confidential)
- `Class`: 1 = fraud, 0 = legitimate

The dataset is not included in this repository. To run the notebook, upload `creditcard.csv` to the Colab session.

## Approach

1. **Exploration:** class balance, missing values (`missingno`) and a correlation heatmap.
2. **Cleaning:** missing values filled with `SimpleImputer`.
3. **Models (scikit-learn):** Logistic Regression, k-Nearest Neighbours, Decision Tree and an MLP (neural network) classifier.
4. **Evaluation:** a 70/30 train/test split, comparing **fraud-class precision, recall and F1** alongside overall accuracy and the confusion matrix.

## Results

Test set: 13,100 transactions, 48 of them fraudulent.

| Model | Accuracy | Fraud precision | Fraud recall | Fraud F1 |
|---|---|---|---|---|
| **Decision Tree** | 99.89% | **0.90** | 0.77 | **0.83** |
| MLP Classifier | 99.77% | 0.66 | **0.79** | 0.72 |
| Logistic Regression | 99.75% | 0.69 | 0.56 | 0.62 |
| k-Nearest Neighbours | 99.63% | 0.00 | 0.00 | 0.00 |

## Key takeaways

- **Accuracy is the wrong metric for fraud.** kNN scored 99.6% accuracy while catching *none* of the 48 fraudulent transactions. With fraud this rare, a model that always says "legitimate" looks almost perfect. Precision, recall and F1 on the fraud class tell the real story.
- **Decision Tree gave the best balance** of precision and recall. MLP caught slightly more fraud (higher recall) but raised more false alarms.
- **The trade-off depends on the business.** Missing a fraud (false negative) and blocking a genuine customer (false positive) have different costs. The model and its threshold should be chosen with that in mind.

## Next steps suggested in the dissertation

- Unsupervised anomaly detection (Isolation Forest, One-Class SVM) to catch new fraud patterns that labelled data doesn't cover yet.
- Resampling or class weighting for the imbalanced classes.
- Real-time scoring of transactions in e-commerce payment flows.

## Tech

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Plotly, Google Colab.
