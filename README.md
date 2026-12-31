# Decision Tree Evaluation and Classification

## 1. Project Overview

This project implements a Decision Tree Classification model
using the built-in Wine dataset from Scikit-learn.

The main objective is to compare different tree depths and
identify a suitable model based on validation performance.

## 2. Dataset

- Dataset: Wine Dataset
- Source: Scikit-learn built-in dataset
- Total samples: 178
- Features: 13
- Classes: 3

No external dataset download is required.

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## 4. Implementation

1. Load the Wine dataset.
2. Perform stratified training, validation and testing splits.
3. Train Decision Trees with depths 1, 3 and 5.
4. Compare training and validation accuracy.
5. Perform hyperparameter tuning using GridSearchCV.
6. Select the best configuration using macro F1.
7. Evaluate the selected model on test data.
8. Generate a confusion matrix.
9. Calculate regression metrics using a numerical example.

## 5. Model Evaluation

The project evaluates models using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix

## 6. Regression Metrics

A small numerical example is used to calculate:

- MAE
- MSE
- RMSE

## 7. Testing

Automated tests cover:

- Dataset loading
- Stratified splitting
- Model prediction
- Confusion matrix
- Regression MAE
- Empty input handling

## 8. Observations

- Different tree depths produce different model complexities.
- Training and validation scores help identify overfitting.
- Macro F1 evaluates performance across all three classes.
- The final test set is kept separate from hyperparameter tuning.
- The observed test Macro F1 was 1.0, with no classification errors.

## 9. Limitations

The Wine dataset is small and has only three classes.
Performance on this dataset may not represent performance
on larger real-world datasets.

## 10. Execution Instructions

### Create virtual environment

python -m venv venv

### Activate environment (Windows PowerShell)

.\venv\Scripts\Activate.ps1

### Install dependencies

pip install -r requirements.txt

### Run classification

python decision_tree_evaluation.py

### Run regression metrics

python regression_metrics.py

### Run automated tests

python -m unittest test_decision_tree.py -v