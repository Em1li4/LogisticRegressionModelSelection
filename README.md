# Logistic Regression Model Selection: Airbnb Superhost Prediction

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A hands-on Machine Learning workflow exploring model evaluation, hyperparameter tuning, feature selection, and deployment persistence for Logistic Regression classification.

---

## 📌 Overview

This project demonstrates step 5 of the Machine Learning Life Cycle (Evaluation and Deployment) applied to an Airbnb listings dataset (`airbnbData_train.csv`). The objective is to predict whether an Airbnb host qualifies as a **Superhost** (`host_is_superhost`) using a binary classification framework.

The workflow compares a baseline default Logistic Regression model against an optimized model tuned using `GridSearchCV` across different inverse regularization strengths ($C$), accompanied by visual evaluation (ROC-AUC & Precision-Recall curves) and feature selection.

---

## 🎯 ML Workflow Steps

1. **Problem Definition & Data Ingestion**: Load the preprocessed Airbnb dataset (`airbnbData_train.csv`) containing one-hot encoded categorical variables, scaled numerical values, and imputed missing values.
2. **Dataset Partitioning**: Extract feature matrix $X$ and binary label vector $y$ (`host_is_superhost`), followed by a 70/30 train/test split.
3. **Baseline Modeling**: Fit a default `scikit-learn` `LogisticRegression` model ($C=1.0$) and calculate accuracy and confusion matrix metrics.
4. **Hyperparameter Tuning**: Perform `GridSearchCV` over a range of values for $C$ to find the optimal regularization strength.
5. **Optimized Model Training & Evaluation**: Train and evaluate the model using the optimal $C$ value.
6. **Diagnostic Curve Visualization**: Plot and compare Precision-Recall curves and Receiver Operating Characteristic (ROC) curves with computed AUC scores.
7. **Feature Selection**: Identify top influential features based on Logistic Regression coefficient magnitude.
8. **Model Persistence**: Serialize and save the final best model to `proyecto_model_best.pkl` using `pickle` / `joblib` for future inference.

---

## 📁 Repository Structure

```text
Logistic-Regression-Model-Selection/
├── airbnbData_train.csv                      # Preprocessed Airbnb listing dataset
├── ModelSelectionForLogisticRegression.ipynb # Main Jupyter notebook containing the full ML pipeline
├── proyecto_model_best.pkl                   # Persistent best-performing trained model file
└── README.md                                 # Project documentation
```

---

## 💻 Tech Stack & Dependencies

- **Language**: Python 3.8+
- **Data Manipulation**: `pandas`, `numpy`
- **Machine Learning**: `scikit-learn` (`LogisticRegression`, `GridSearchCV`, `train_test_split`, `metrics`)
- **Visualization**: `matplotlib`, `seaborn`
- **Model Serialization**: `pickle` / `joblib`

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/Em1li4/Logistic-Regression-Model-Selection.git
cd Logistic-Regression-Model-Selection
```

### 2. Install Dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 3. Run the Notebook
Open and execute `ModelSelectionForLogisticRegression.ipynb` in your preferred environment:

```bash
jupyter notebook ModelSelectionForLogisticRegression.ipynb
```

---

## 📊 Summary of Notebook Tasks

| Task # | Task Description | Key Scikit-Learn Functionality |
| :---: | :--- | :--- |
| **1–3** | Data Loading & Train/Test Split | `pd.read_csv()`, `train_test_split()` |
| **4** | Default Model Evaluation | `LogisticRegression(C=1.0)`, `accuracy_score()` |
| **5–6** | Grid Search Tuning ($C$) | `GridSearchCV()`, `best_params_` |
| **7** | Precision-Recall Curve Plotting | `precision_recall_curve()`, `matplotlib.pyplot` |
| **8** | ROC Curve & AUC Evaluation | `roc_curve()`, `auc()` |
| **9** | Feature Selection Analysis | `model.coef_` ranking |
| **10** | Save Model Artifact | `pickle.dump()` $\rightarrow$ `proyecto_model_best.pkl` |

---

## 📄 License

This project is available under the [MIT License](LICENSE).
