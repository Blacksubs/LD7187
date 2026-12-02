import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

decision_tree = DecisionTreeClassifier(
    max_depth=5,
    random_state=42,
)

bagging_model = BaggingClassifier(
    estimator=DecisionTreeClassifier(
        max_depth=5,
        random_state=42,
    ),
    n_estimators=100,
    max_samples=0.8,
    bootstrap=True,
    n_jobs=-1,
    random_state=42,
)

adaboost_model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(
        max_depth=1,
        random_state=42,
    ),
    n_estimators=100,
    random_state=42,
)

gradient_boosting_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
)

models = {
    "Decision Tree": decision_tree,
    "Bagging": bagging_model,
    "AdaBoost": adaboost_model,
    "Gradient Boosting": gradient_boosting_model,
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    results.append(
        {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob),
        }
    )

    print("\n" + "=" * 40)
    print(name)
    print("=" * 40)
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Malignant", "Benign"],
        yticklabels=["Malignant", "Benign"],
    )
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()
    plt.close()

results_df = pd.DataFrame(results)
print("\nModel comparison:")
print(results_df.to_string(index=False))

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC",
]

results_plot = results_df.set_index("Model")[metrics]

results_plot.plot(
    kind="bar",
    figsize=(12, 6),
    ylim=(0, 1.05),
    rot=15,
)

plt.title("Performance Comparison: Ensemble Learning")
plt.ylabel("Performance Score")
plt.xlabel("Machine Learning Algorithms")
plt.legend(loc="lower right")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
 
for ax, (name, model) in zip(axes.flatten(), models.items()):
 
    y_pred = model.predict(X_test)
 
    cm = confusion_matrix(y_test, y_pred)
 
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=data.target_names,
        yticklabels=data.target_names
    )
 
    ax.set_title(name)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
 
plt.tight_layout()
plt.show()
for name, model in models.items():
 
    print("\n", "=" * 55)
    print("MODEL:", name)
    print("=" * 55)
 
    y_pred = model.predict(X_test)
 
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=data.target_names
        )
    )
