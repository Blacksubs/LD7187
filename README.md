# Breast Cancer Classification with Ensemble Learning

This project compares several classification models using scikit-learn's built-in Wisconsin breast cancer dataset. It is intended for learning and experimentation, not for medical diagnosis.

## What the script does

[`WEEK 10_1.py`](./WEEK%2010_1.py) loads the dataset, splits it into training and test sets, trains four models, and evaluates their test-set predictions:

- Decision Tree
- Bagging with decision trees
- AdaBoost with decision-tree stumps
- Gradient Boosting

The split uses 80% of the data for training and 20% for testing, with stratification and a fixed random seed for repeatability. The script reports accuracy, precision, recall, F1 score, ROC-AUC, and classification reports. It also displays confusion-matrix heatmaps and a model-metrics comparison chart.

In the dataset, the target classes are **malignant** and **benign**. These model results are educational examples and should not be used to make healthcare decisions.

## Requirements

- Python 3
- NumPy
- pandas
- Matplotlib
- seaborn
- scikit-learn

Install the required packages:

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn
```

## Run

From the project directory:

```bash
python "WEEK 10_1.py"
```

The script prints model evaluation results in the terminal and opens plots in separate windows. Close each plot window to continue through the remaining figures.
