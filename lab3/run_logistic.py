import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from linear_models import (ClassificationInput,
                           train_logistic_classifier,
                           compare_classical_models)

from sklearn.metrics import (roc_auc_score,
                             accuracy_score,
                             precision_score,
                             recall_score,f1_score)


data = pd.read_csv("german.csv", sep=";")

y = data["Creditability"]
X = data.drop("Creditability", axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


input_data = ClassificationInput(
    train_features=X_train,
    train_target=y_train,
    test_features=X_test,
    test_target=y_test
)
result = train_logistic_classifier(input_data)

print("First loss:", result.loss_history[0])
print("Last loss:", result.loss_history[-1])
print("First probabilities:", result.probabilities[:5])
print("First predictions:", result.predictions[:5])


roc_auc = roc_auc_score(y_test, result.probabilities)
accuracy = accuracy_score(y_test, result.predictions)
precision = precision_score(y_test, result.predictions, zero_division=0)
recall = recall_score(y_test, result.predictions, zero_division=0)
f1 = f1_score(y_test, result.predictions, zero_division=0)

print("ROC-AUC:", roc_auc)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)


baseline = compare_classical_models(input_data)
print("Baseline:", baseline)