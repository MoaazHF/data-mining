# Data Mining Project

This project applies three core data mining techniques to real-world datasets: **classification**, **regression** and **association rule mining**. Each task is a self-contained notebook that covers the full process, from raw data to evaluated predictions.

| Task | Problem | Dataset | Best result |
| --- | --- | --- | --- |
| [Classification](#1-customer-churn-prediction) | Will a customer leave the service? | Telco Customer Churn | F1 **0.623**, ROC-AUC **0.834** |
| [Regression](#2-car-price-prediction) | What is a used car worth? | CarDekho Vehicle Dataset | R² **0.918** |
| [Association rules](#3-product-recommendation-system) | Which products are bought together? | Online Retail (UCI) | Hit rate **13.6%** (baseline 3.5%) |

## Contents

1. [Customer Churn Prediction](#1-customer-churn-prediction)
2. [Car Price Prediction](#2-car-price-prediction)
3. [Product Recommendation System](#3-product-recommendation-system)
4. [Getting Started](#getting-started)
5. [Project Structure](#project-structure)
6. [Team](#team)

---

## 1. Customer Churn Prediction

**Notebook:** [`1_classification.ipynb`](notebooks/1_classification.ipynb) · [Open in Colab](https://colab.research.google.com/github/MoaazHF/data-mining/blob/main/notebooks/1_classification.ipynb)

The dataset describes 7,043 telecom customers, of whom 26.5% left the service.

**Method**

- Missing `TotalCharges` values belong to new customers with no bill yet, so they are filled with 0.
- The data is split 80/20, keeping the same churn rate in both parts.
- One pipeline applies scaling, one-hot encoding, selection of the 15 best features and SMOTE, on training data only.
- Four models are compared using 5-fold cross-validation and the held-out test set.

**Test results**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** | 0.741 | 0.508 | 0.807 | **0.623** | 0.834 |
| Logistic Regression | 0.739 | 0.505 | 0.797 | 0.618 | 0.834 |
| Naive Bayes | 0.624 | 0.405 | 0.890 | 0.557 | 0.813 |
| KNN | 0.721 | 0.479 | 0.580 | 0.525 | 0.741 |

F1 and ROC-AUC are the main metrics, because always predicting "no churn" would already reach 73.5% accuracy.

![Confusion matrices of the four churn models](report/figures/churn_confusion_matrices.png)

<p align="center"><img src="report/figures/churn_roc_curves.png" alt="ROC curves of the four churn models" width="460"></p>

**Findings**

- Random Forest and Logistic Regression perform almost equally. Logistic Regression is the default for new predictions because it is simpler to explain.
- Churn is highest among customers with month-to-month contracts (42.7%, against 2.8% for two-year contracts), fiber optic internet and electronic check payment.

---

## 2. Car Price Prediction

**Notebook:** [`2_regression.ipynb`](notebooks/2_regression.ipynb) · [Open in Colab](https://colab.research.google.com/github/MoaazHF/data-mining/blob/main/notebooks/2_regression.ipynb)

The dataset contains 8,128 used-car listings. After cleaning, 6,905 remain.

**Method**

- Text values such as `23.4 kmpl` and `1248 CC` are converted to numbers, and impossible zeros are treated as missing.
- Outliers are detected with the IQR rule. Expensive cars are kept because they are genuine listings, and the models (except Simple Linear) are trained on log(price) to handle the skew.
- Imputation, scaling, encoding and selection of the 30 best features are fitted on training data only.
- Five models are compared on an 80/20 split with 5-fold cross-validation.

**Test results**

| Model | RMSE | MAE | R² (test) | R² (5-fold CV) |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest** | **134,434** | **75,344** | **0.918** | **0.883** |
| Decision Tree | 152,384 | 85,720 | 0.895 | 0.866 |
| Polynomial (degree 2) | 182,655 | 93,669 | 0.849 | −4.276 |
| Multiple Linear | 189,349 | 95,960 | 0.838 | 0.873 |
| Simple Linear | 353,771 | 223,248 | 0.433 | 0.480 |

The negative polynomial score comes from a single fold. It contains a hybrid Volvo listed at 10 million, which the model prices at about 97 million. The other four folds score about 0.9.

![Actual and predicted prices for the five regression models](report/figures/cars_actual_vs_predicted.png)

<p align="center"><img src="report/figures/cars_feature_importance.png" alt="Feature importance in the Random Forest price model" width="560"></p>

**Findings**

- Manufacturing year and engine power are the strongest predictors of price.
- Errors grow for expensive cars, because the dataset has few of them.

---

## 3. Product Recommendation System

**Notebook:** [`3_association.ipynb`](notebooks/3_association.ipynb) · [Open in Colab](https://colab.research.google.com/github/MoaazHF/data-mining/blob/main/notebooks/3_association.ipynb)

The dataset contains 541,909 rows from an online gift shop. The analysis uses the United Kingdom: 18,081 invoices and 4,024 products.

**Method**

- Cancelled invoices, returns, duplicates and non-product rows such as postage are removed.
- Frequent itemsets are found with FP-Growth, and rules are kept when their lift is above 1.
- The minimum support (0.01) is chosen on a separate validation set. The final model has 3,554 rules.
- To evaluate, one item is hidden from each test invoice, and the system has 5 suggestions to find it. The result is averaged over 3 runs.

**Test results**

| Method | Hit rate |
| --- | ---: |
| **Association rules** | **13.6%** |
| Always suggest the most popular products | 3.5% |

**Examples of strong rules**

| If the customer buys | Recommend | Support | Confidence | Lift |
| --- | --- | ---: | ---: | ---: |
| Herb Marker Mint, Herb Marker Thyme | Herb Marker Basil | 0.010 | 0.907 | 71.3 |
| Jam Jar with Green Lid | Jam Jar with Pink Lid | 0.010 | 0.725 | 49.9 |
| Regency Sugar Bowl Green | Regency Milk Jug Pink | 0.012 | 0.766 | 47.5 |
| Small Chocolates Pink Bowl | Small Marshmallows Pink Bowl | 0.011 | 0.797 | 34.1 |

<p align="center"><img src="report/figures/association_hit_rate.png" alt="Recommendation results and hit rate compared with the baseline" width="760"></p>

![Top 10 association rules by lift](report/figures/association_top_rules.png)

**Findings**

- The rules are almost four times better than suggesting popular products.
- The strongest rules link products from the same set, which makes them good candidates for bundles.
- About 12% of test invoices receive no recommendation, because none of their items match a rule.

---

## Getting Started

**Run locally** (Python 3.10 or later; on Windows, activate with `.venv\Scripts\activate`)

```bash
git clone https://github.com/MoaazHF/data-mining.git
cd data-mining
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

**Run in Google Colab:** use the "Open in Colab" link of any task, then select **Runtime → Run all**. The first cell installs everything.

**Predict new values:** each notebook has a function for this in section D.

| Function | Returns |
| --- | --- |
| `predict_new_customer(customer)` | `Churn` or `No Churn` |
| `predict_price(car)` | Estimated resale price |
| `recommend(items, rules)` | Up to 5 suggested products |

**Reproducibility:** all random steps use fixed seeds. Small differences can appear between library versions.

## Project Structure

```text
data-mining/
├── data/
│   ├── churn.csv               Original churn data
│   ├── cleaned_churn.csv       Created by notebook 1
│   ├── cars.csv                Original car data
│   └── cleaned_cars.csv        Created by notebook 2
├── notebooks/
│   ├── 1_classification.ipynb
│   ├── 2_regression.ipynb
│   └── 3_association.ipynb
├── report/figures/             Figures used in this README
├── requirements.txt
└── README.md
```

**Data sources**

- [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle)
- [Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho), file `Car details v3.csv` (Kaggle)
- [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (UCI). The notebook downloads it automatically, so an internet connection is required.

## Team

| Task | Members |
| --- | --- |
| Customer Churn Prediction | Sama, Nagham, Mariam |
| Car Price Prediction | Mostafa, Hazem |
| Product Recommendation System | Marwan, Moaaz |
